# Final Deliverables Checklist

This package was generated from the supplied original Lending Club CSV on 2026-11-28.

## Included
- Original source: `data/dataset.csv` (preserved)
- Full cleaned CSV: `outputs/cleaned_dataset_full.csv`
- 30,000-row reproducible analysis sample: `outputs/cleaned_dataset.csv`
- Change explanation: `outputs/csv_change_log_how_and_why.csv`
- Cleaning summary, missing-value summary and outlier thresholds
- K-Means borrower assignments and cluster profiles
- K-Means / Hierarchical / DBSCAN comparison
- PCA, t-SNE and UMAP coordinates (UMAP if installed)
- DBSCAN anomaly records
- Geographic and yearly summaries
- Streamlit dashboard, source code, Word reports and PowerPoint presentation
- Viva guide and data dictionary

## Reproducibility
Run from this folder:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_analysis.py --data data/dataset.csv --max-rows 30000 --clusters 4
python -m streamlit run app.py
```

## Interpretation safeguards
- `Default` is excluded from clustering and used only after cluster assignment.
- Current dataset values are 0 and 1; implementation assumes 1=default and 0=non-default. Confirm this against the official dataset documentation.
- DBSCAN and Hierarchical are evaluated on a reproducible 2,500-row subset.
- DBSCAN noise means density-based outlier candidate, not confirmed fraud or default.
- Cluster IDs are arbitrary and do not constitute credit-risk grades.
