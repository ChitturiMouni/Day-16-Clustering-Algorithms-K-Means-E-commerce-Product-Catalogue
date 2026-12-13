# Day 16 — E-commerce Customer Segmentation using K-Means

## Overview
Segment e-commerce customers by purchasing behaviour using K-Means. Features are annual spend, orders per year, average order value, and days since last order. Silhouette scores guide the choice of cluster count.

## One-command run
Install once: `python -m pip install -r requirements.txt`
Run the pipeline: `python -m src.pipeline`

The included CSV contains 20,000 reproducible synthetic customer records. Regenerate it with `python -m src.generate_data --records 20000`.

## Outputs
- `reports/customer_segments.csv` — each customer with a cluster label.
- `reports/cluster_profile.csv` — average original feature values by cluster.
- `reports/silhouette_scores.png` — silhouette score plot for candidate k values.
- `reports/run_metrics.json` — record count, selected k, scores, and measured elapsed seconds.

## Tests and CI
Run `python -m pytest -q`. GitHub Actions runs tests on every push and pull request and performs a dependency vulnerability audit with pip-audit.

## Data checks
Required columns, unique customer IDs, numeric/non-missing/finite values, and non-negative customer metrics are validated before clustering.

## Configuration
Edit `config.json` to adjust file paths, k range, silhouette sample size (default 5,000), random seed, K-Means iterations, and initializations.

## Design and trade-offs
StandardScaler prevents large-scale variables from dominating distances. Silhouette scoring is computed on a reproducible sample for runtime control, while the final model is fit on all rows. Sampling can miss rare patterns. K-Means is fast and interpretable but is sensitive to outliers and works best for compact, roughly spherical groups. Cluster profiles are summarized in original units.

## Performance target
The project includes 20,000 records and processes the full dataset in the final fit. Actual end-to-end runtime is measured on each run and saved to `reports/run_metrics.json`; it depends on hardware and environment.

## Security and limitations
No secrets or network services are required. Do not commit identifiable customer data; use authorized anonymized data. The bundled dataset is synthetic, not real store data. Clusters are exploratory behavioural groups and should be reviewed before business use.
