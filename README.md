# Credit Portfolio Segmentation and Risk Pattern Analysis

A complete, reproducible Python project aligned with the supplied 9-page GUVI/HCL project brief.

## Important: add the real dataset
The brief names the source as `loans_granting_model_dataset` in CSV format. The actual dataset file was not included with the project-code uploads. Place the authorized original CSV at:

`data/dataset.csv`

A header-only template is supplied at `data/dataset_template.csv`. It is **not** real data and must not be used to report project results.

The code recognizes common aliases. Required fields:
- Annual income: `revenue` / `annual_income` / `income`
- Debt-to-income ratio: `dti_n` / `dti`
- Loan amount: `loan_amnt` / `loan_amount`
- FICO / credit score: `fico_n` / `fico` / `credit_score`

Optional fields include `experience_c`, `emp_length`, `purpose`, `home_ownership_n`, `addr_state`, `issue_d`, and `Default`.

## Included project capabilities
- Data loading, column normalization, duplicate removal and data-quality summary.
- Numeric conversion and 1st/99th percentile outlier capping.
- Numeric median imputation and StandardScaler.
- Categorical imputation and OneHotEncoder.
- EDA summaries, distributions, missing-value and correlation outputs.
- K-Means borrower segmentation.
- Hierarchical (Ward) and DBSCAN comparison on a reproducible subset.
- Silhouette, Calinski-Harabasz and Davies-Bouldin metrics.
- PCA, t-SNE and optional UMAP visualizations.
- Cluster profiling using income, DTI, loan amount, FICO and available default outcomes.
- Post-clustering historical default comparison; Default is excluded from clustering.
- DBSCAN sample noise-point review.
- Geographic and issue-year analysis when those fields exist.
- Streamlit dashboard and downloadable results.
- Automated DOCX reports and PPTX presentation generated from actual run results.

## Windows setup (PowerShell)
Open the terminal in this project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run the analysis
```powershell
python run_analysis.py
```

Optional arguments:
```powershell
python run_analysis.py --data data/dataset.csv --max-rows 30000 --clusters 4
```

## Run the dashboard
```powershell
python -m streamlit run app.py
```

## Output files
`outputs/`
- `cleaned_dataset.csv` — cleaned data before cluster labels are added.
- `borrowers_with_clusters.csv` — analysed rows with K-Means cluster labels and DBSCAN sample flags.
- `cluster_profiles.csv` — segment size and average financial/credit characteristics.
- `clustering_comparison.csv` — algorithm metrics.
- `pca_coordinates.csv`, `tsne_coordinates.csv`, optional `umap_coordinates.csv`.
- `anomaly_records.csv` — DBSCAN noise records from the evaluated sample only.
- `eda_numeric_summary.csv`, `eda_missing_values.csv`, `eda_correlation.csv`.
- `geographic_summary.csv` and `yearly_portfolio_trend.csv` when source fields exist.
- `run_summary.json`.

`visualizations/`
- Feature distributions, correlation heatmap, PCA/t-SNE/UMAP charts and default-rate chart where available.

`reports/` (created after successful analysis)
- `EDA_Report.docx`
- `Clustering_Analysis_Report.docx`
- `Default_Pattern_Analysis.docx`
- `Business_Insights_Report.docx`
- `Final_Project_Report.docx`
- `Final_Project_Presentation.pptx`

## Methodology notes and responsible use
- `Default` and identifiers are not clustering inputs. Default is used only after cluster assignment.
- The implementation assumes binary Default coding of 1=default and 0=non-default. Verify this against the original dataset documentation before interpreting rates.
- Hierarchical clustering and DBSCAN are evaluated on a reproducible subset for runtime control.
- DBSCAN noise points are potential unusual records, not confirmed fraud or default.
- Cluster IDs are arbitrary labels. Interpret profiles rather than assuming Cluster 0 is high or low risk.
- This is unsupervised segmentation, not supervised default prediction and not an individual lending decision tool.
- Do not publish borrower-level data or sensitive outputs to a public GitHub repository. The source dataset is excluded by `.gitignore`.

## GitHub
Commit code and documentation. Keep the licensed/private source dataset and borrower-level output files out of public repositories.


## CSV deliverables and data-change explanation
- `data/dataset.csv`: untouched original source dataset.
- `outputs/cleaned_dataset_full.csv`: full cleaned dataset after duplicate checks, date derivation, numeric conversion/outlier capping and categorical missing-value labels.
- `outputs/cleaned_dataset.csv`: the 30,000-row reproducible analysis sample exported by the modelling run.
- `outputs/csv_change_log_how_and_why.csv`: step-by-step explanation of what changed and why.
- `outputs/dataset_cleaning_summary.csv`: key counts from the original and cleaned datasets.
- `outputs/missing_values_summary.csv`: missing-value counts before and after cleaning.
- `outputs/outlier_capping_thresholds.csv`: actual 1st/99th percentile thresholds used for numeric fields.

The original `Default` column is preserved. In this Lending Club file, its observed values are 0 and 1; the project treats 1 as default and 0 as non-default, and excludes it from clustering features. Verify this interpretation against the dataset/course documentation before presenting risk conclusions.
