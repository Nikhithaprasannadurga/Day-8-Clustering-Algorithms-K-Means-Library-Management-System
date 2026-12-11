
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import joblib

FEATURES = ["books_borrowed", "visits_per_month", "late_returns", "avg_rating"]


def load_config(config_path="config.json"):
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open(encoding="utf-8") as f:
        config = json.load(f)
    required = {"data_path", "output_dir", "min_clusters", "max_clusters", "random_state", "n_init"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"Missing config keys: {sorted(missing)}")
    if config["min_clusters"] < 2 or config["max_clusters"] < config["min_clusters"]:
        raise ValueError("Cluster range must satisfy 2 <= min_clusters <= max_clusters.")
    return config


def load_customer_data(csv_path):
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Customer data file not found: {path}")
    df = pd.read_csv(path)
    required = {"customer_id", *FEATURES}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Customer dataset is empty.")
    if df["customer_id"].isna().any() or df["customer_id"].duplicated().any():
        raise ValueError("customer_id must be present and unique.")
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[FEATURES].isna().any().any():
        raise ValueError("Feature columns must contain numeric, non-missing values.")
    if (df[FEATURES] < 0).any().any():
        raise ValueError("Feature values cannot be negative.")
    return df


def choose_cluster_count(X, min_k=2, max_k=6, random_state=42, n_init=10):
    n_samples = len(X)
    upper = min(max_k, n_samples - 1)
    if n_samples < 3 or min_k > upper:
        raise ValueError("At least 3 customer records are required for silhouette-based clustering.")
    scores = {}
    for k in range(min_k, upper + 1):
        labels = KMeans(n_clusters=k, random_state=random_state, n_init=n_init).fit_predict(X)
        if len(set(labels)) < 2 or len(set(labels)) >= n_samples:
            continue
        scores[k] = float(silhouette_score(X, labels))
    if not scores:
        raise ValueError("Could not calculate a valid silhouette score for the configured cluster range.")
    return max(scores, key=scores.get), scores


def run_clustering(config_path="config.json"):
    config = load_config(config_path)
    df = load_customer_data(config["data_path"])
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURES])
    best_k, scores = choose_cluster_count(
        X, config["min_clusters"], config["max_clusters"],
        config["random_state"], config["n_init"]
    )

    model = KMeans(n_clusters=best_k, random_state=config["random_state"], n_init=config["n_init"])
    df["cluster"] = model.fit_predict(X)
    df.to_csv(output_dir / "customer_clusters.csv", index=False)
    joblib.dump({"scaler": scaler, "model": model, "features": FEATURES},
                output_dir / "library_clustering_model.joblib")

    plt.figure(figsize=(8, 5))
    plt.plot(list(scores.keys()), list(scores.values()), marker="o")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette score")
    plt.title("Silhouette Analysis - Library Customer Segments")
    plt.xticks(list(scores.keys()))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "silhouette_plot.png", dpi=150)
    plt.close()

    summary = df.groupby("cluster")[FEATURES].mean().round(2)
    summary.to_csv(output_dir / "cluster_summary.csv")
    print(f"Best number of clusters: {best_k}")
    print(f"Silhouette scores: {scores}")
    print(f"Outputs saved in: {output_dir.resolve()}")
    print("\\nCluster profile (feature averages):")
    print(summary)
    return best_k, scores, df


if __name__ == "__main__":
    run_clustering()
