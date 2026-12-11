
import pandas as pd
import pytest
from src.clustering import load_customer_data, choose_cluster_count, FEATURES


def test_load_customer_data_valid(tmp_path):
    df = pd.DataFrame({
        "customer_id": ["C1", "C2", "C3"],
        "books_borrowed": [2, 5, 8],
        "visits_per_month": [1, 3, 5],
        "late_returns": [0, 1, 0],
        "avg_rating": [3.0, 4.0, 5.0]
    })
    path = tmp_path / "valid.csv"
    df.to_csv(path, index=False)
    loaded = load_customer_data(path)
    assert list(loaded.columns) == list(df.columns)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_customer_data("does_not_exist.csv")


def test_missing_column(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"customer_id": ["C1"], "books_borrowed": [2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_customer_data(path)


def test_duplicate_customer_id(tmp_path):
    data = {c: [1, 2] for c in FEATURES}
    data["customer_id"] = ["C1", "C1"]
    path = tmp_path / "duplicate.csv"
    pd.DataFrame(data).to_csv(path, index=False)
    with pytest.raises(ValueError, match="unique"):
        load_customer_data(path)


def test_invalid_negative_feature(tmp_path):
    data = {c: [1, 2] for c in FEATURES}
    data["books_borrowed"] = [-1, 2]
    data["customer_id"] = ["C1", "C2"]
    path = tmp_path / "negative.csv"
    pd.DataFrame(data).to_csv(path, index=False)
    with pytest.raises(ValueError, match="negative"):
        load_customer_data(path)


def test_silhouette_cluster_selection():
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(n_samples=60, centers=3, random_state=7)
    best_k, scores = choose_cluster_count(X, min_k=2, max_k=5)
    assert best_k in scores
    assert 2 <= best_k <= 5


def test_too_few_records():
    with pytest.raises(ValueError, match="At least 3"):
        choose_cluster_count([[0, 0], [1, 1]], min_k=2, max_k=3)
