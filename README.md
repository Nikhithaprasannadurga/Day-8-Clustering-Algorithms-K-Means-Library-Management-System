# Library Management System – K-Means Customer Clustering

## Project description
This project segments library customers using K-Means clustering. It uses borrowing frequency, monthly library visits, late returns, and average book rating as customer-behaviour features. StandardScaler normalizes the feature scales. The silhouette score is calculated for each configured value of k, and the k with the highest valid score is selected.

## Features
- Customer segmentation using K-Means.
- Silhouette score comparison and plot to choose cluster count.
- Input validation for missing files/columns, empty data, duplicate IDs, non-numeric/missing values, and negative values.
- Saves customer labels, cluster profiles, plot, and trained model.
- Configuration stored in `config.json`, not hard-coded in Python.
- Pytest unit and edge-case tests.
- GitHub Actions runs tests automatically on every push and pull request.

## Dataset columns
`customer_id`, `books_borrowed`, `visits_per_month`, `late_returns`, `avg_rating`.

The included CSV is synthetic sample data. Replace it with appropriately anonymized real library data before real use.

## Run on Windows PowerShell
```powershell
cd path\to\library_management_clustering
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.clustering
python -m pytest -v
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again.

## Outputs
The `outputs` folder is created when the script runs:
- `customer_clusters.csv` – each customer and assigned cluster.
- `cluster_summary.csv` – average feature values per cluster.
- `silhouette_plot.png` – silhouette score against k.
- `library_clustering_model.joblib` – fitted scaler and K-Means model.

## GitHub Actions
Push this folder to a GitHub repository. The workflow in `.github/workflows/tests.yml` installs dependencies and runs `pytest` on every push and pull request. A green workflow means the automated tests passed.

## Design notes
- Scale numeric features because K-Means uses distance.
- Exclude `customer_id` from model features; it is an identifier, not behaviour.
- Silhouette score ranges from -1 to 1; higher is generally better separated.
- The best k is selected only among valid candidates. Small datasets may not support the configured range.
- Clusters are behavioural groups, not personal labels. Review cluster profiles before making library service decisions.

## Error handling and limitations
The program stops with a clear error if the file or required columns are missing, records are invalid, or there are too few records for silhouette analysis. K-Means is sensitive to scaling, outliers, and random initialization; review results and consider domain knowledge alongside silhouette score.
