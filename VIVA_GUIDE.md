# Viva Guide — Credit Portfolio Segmentation and Risk Pattern Analysis

## Objective
Use unsupervised learning to group borrowers with similar financial, credit, employment and loan characteristics, then compare historical default outcomes across the discovered segments.

## End-to-end workflow
1. `config.py`: defines project paths, default row limit, cluster count and random seed.
2. `analysis_core.py`: loads and cleans data, imputes missing values, caps outliers, scales numeric fields, encodes categories and runs clustering.
3. K-Means creates the primary borrower segments.
4. Hierarchical Ward and DBSCAN are compared on a reproducible sample.
5. Silhouette, Calinski-Harabasz and Davies-Bouldin metrics assess cluster structure.
6. PCA and t-SNE visualize borrower patterns; UMAP is optional.
7. Historical default rates are calculated after clustering. Default is not a clustering feature.
8. `app.py` presents the analysis in Streamlit.
9. `run_analysis.py` exports cleaned data, cluster labels, profiles, metrics, charts and model objects.
10. `generate_deliverables.py` creates result-based reports and a presentation.

## Key preprocessing
- Normalize column aliases and remove exact duplicates.
- Parse issue date and derive issue year.
- Convert numeric fields and cap extreme values at 1st/99th percentiles.
- Median-impute numeric fields and scale with StandardScaler.
- Impute categorical fields and apply OneHotEncoder.
- Exclude identifiers and Default from clustering features.

## Algorithms
- **K-Means:** partitions records into a selected number of groups.
- **Hierarchical (Ward):** merges records/groups using a variance-minimizing linkage.
- **DBSCAN:** identifies dense regions and marks isolated records as noise (-1).

## Metrics
- Silhouette: higher is generally better.
- Calinski-Harabasz: higher is generally better.
- Davies-Bouldin: lower is generally better.
- Also inspect cluster sizes, profiles, PCA variance and business interpretability.

## Important limitations
- Confirm Default coding before interpreting default rates.
- Cluster IDs are arbitrary, not risk grades.
- Hierarchical and DBSCAN comparisons use a sample.
- DBSCAN noise points are not confirmed fraud.
- This is segmentation, not supervised default prediction.
- Do not use cluster membership alone for individual lending decisions.
