# Design Notes
- Validate input columns, IDs, data types, missing values, finite values, and non-negative metrics.
- Standardize four behavioural features before Euclidean-distance clustering.
- Compare configured k values using silhouette scores; choose the highest.
- Fit the selected model on the complete dataset, not only the silhouette sample.
- Store labels, cluster averages, plot, and elapsed runtime under reports/.
- Silhouette sample default is 5,000 to balance score estimation and runtime.
- Synthetic data supports repeatable testing; real deployment requires authorized, anonymized customer data.
