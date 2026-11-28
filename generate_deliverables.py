"""Generate result-based reports and a final presentation after run_analysis.py."""
from pathlib import Path
import json
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.util import Inches as PptInches, Pt as PptPt


def _add_table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Shading Accent 1"
    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = str(value)
    for row in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = str(value)
    doc.add_paragraph()


def generate_reports(summary, result, output_dir, report_dir, visual_dir):
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    profile = result["profile"].copy()
    comparison = result["comparison"].copy()
    data = result["data"]

    # EDA report
    eda = Document()
    eda.add_heading("Exploratory Data Analysis Report", 0)
    eda.add_paragraph("Project: Credit Portfolio Segmentation and Risk Pattern Analysis")
    eda.add_paragraph(f"Rows analysed: {len(data):,}")
    eda.add_paragraph("This report is generated from the supplied dataset at execution time.")
    eda.add_heading("Numeric summary", level=1)
    _add_table(eda, ["Feature", "Mean", "Median", "Std Dev", "Missing"],
        [[c, round(data[c].mean(), 3), round(data[c].median(), 3),
          round(data[c].std(), 3), int(data[c].isna().sum())]
         for c in ["revenue", "dti_n", "loan_amnt", "fico_n"]])
    eda.add_heading("Missing values in source data", level=1)
    missing = summary["data_info"].get("missing_values_before_cleaning", {})
    _add_table(eda, ["Column", "Missing values"],
               [[k, v] for k, v in missing.items() if int(v) > 0] or [["None", 0]])
    eda.add_paragraph("Interpretation should be based on the generated tables and charts. No unsupported claims about individual borrowers should be made.")
    eda.save(report_dir / "EDA_Report.docx")

    # Clustering and profiling report
    cl = Document()
    cl.add_heading("Clustering Analysis and Cluster Profiling Report", 0)
    cl.add_paragraph(f"Rows analysed: {len(data):,}; K-Means clusters: {data['Cluster'].nunique()}")
    cl.add_heading("Cluster profiles", level=1)
    cols = [c for c in ["Cluster", "Borrowers", "Average_Annual_Income", "Average_DTI",
                        "Average_Loan_Amount", "Average_FICO", "Historical_Default_Rate_Pct"] if c in profile]
    _add_table(cl, cols, profile[cols].round(3).values.tolist())
    cl.add_heading("Algorithm comparison", level=1)
    _add_table(cl, list(comparison.columns), comparison.fillna("N/A").round(4).values.tolist())
    cl.add_paragraph(f"PCA explained variance (two components): {result['pca_explained_variance']:.3f}")
    cl.add_paragraph("Hierarchical clustering and DBSCAN are evaluated on a reproducible subset to control computation. Compare metrics with this sample-size limitation in mind.")
    cl.save(report_dir / "Clustering_Analysis_Report.docx")

    # Default pattern analysis
    risk = Document()
    risk.add_heading("Historical Default Pattern Analysis", 0)
    risk.add_paragraph("Default was excluded from clustering and used only after cluster labels were assigned.")
    if "Historical_Default_Rate_Pct" in profile.columns:
        _add_table(risk, ["Cluster", "Borrowers", "Default records", "Historical default rate (%)"],
            profile[["Cluster", "Borrowers", "Default_Records", "Historical_Default_Rate_Pct"]].fillna("N/A").round(3).values.tolist())
        risk.add_paragraph("Confirm the source dataset's Default encoding. The implementation assumes 1=default and 0=non-default for binary values.")
    else:
        risk.add_paragraph("A usable binary Default field was not detected; rates could not be calculated.")
    risk.add_paragraph("These are historical descriptive comparisons and do not establish causality or justify individual credit decisions.")
    risk.save(report_dir / "Default_Pattern_Analysis.docx")

    # Business insights, data-driven but cautious
    biz = Document()
    biz.add_heading("Business Insights and Recommendations", 0)
    biz.add_paragraph("Use the cluster profile table to compare borrower characteristics. Cluster numbers are arbitrary and should not be labelled high/low risk without evidence.")
    for _, row in profile.iterrows():
        line = (f"Cluster {int(row['Cluster'])}: {int(row['Borrowers'])} borrowers; "
                f"average income {row['Average_Annual_Income']:.2f}; "
                f"average DTI {row['Average_DTI']:.3f}; "
                f"average loan amount {row['Average_Loan_Amount']:.2f}; "
                f"average FICO {row['Average_FICO']:.1f}.")
        if "Historical_Default_Rate_Pct" in profile.columns and pd.notna(row.get("Historical_Default_Rate_Pct")):
            line += f" Historical default rate: {row['Historical_Default_Rate_Pct']:.2f}%."
        biz.add_paragraph(line, style="List Bullet")
    biz.add_heading("Recommendations for interpretation", level=1)
    for item in [
        "Compare cluster sizes and financial profiles before naming borrower segments.",
        "Use historical default rates as descriptive evidence only and validate Default coding.",
        "Review DBSCAN noise points as unusual records for further investigation, not as confirmed fraud.",
        "Use geography and issue-year summaries to identify portfolio concentration and temporal patterns where those fields exist.",
        "Protect borrower privacy and do not make individual lending decisions from cluster membership alone."
    ]:
        biz.add_paragraph(item, style="List Bullet")
    biz.save(report_dir / "Business_Insights_Report.docx")

    # Combined project report
    final = Document()
    final.add_heading("Credit Portfolio Segmentation and Risk Pattern Analysis", 0)
    final.add_paragraph("Final project report — generated from the actual analysis run")
    final.add_heading("Objective and methodology", level=1)
    final.add_paragraph("The project applies unsupervised learning to group borrowers with similar financial, credit, employment and loan characteristics, then compares historical default outcomes across discovered segments.")
    final.add_paragraph("The workflow includes data quality checks, duplicate removal, numeric outlier capping, missing-value imputation, scaling, categorical encoding, K-Means segmentation, Hierarchical and DBSCAN comparison, dimensionality reduction, cluster profiling and post-clustering default analysis.")
    final.add_heading("Run summary", level=1)
    _add_table(final, ["Item", "Value"], [
        ["Original rows", summary["data_info"].get("original_rows")],
        ["Rows analysed", summary["rows_analysed"]],
        ["Duplicates removed", summary["data_info"].get("duplicates_removed_before_sampling")],
        ["Encoded feature count", summary["data_info"].get("feature_count_after_encoding")],
        ["PCA variance (2 components)", round(summary["pca_explained_variance_2_components"], 4)],
        ["UMAP status", summary["umap_status"]]
    ])
    final.add_heading("Cluster profiles", level=1)
    _add_table(final, cols, profile[cols].round(3).values.tolist())
    final.add_heading("Algorithm comparison", level=1)
    _add_table(final, list(comparison.columns), comparison.fillna("N/A").round(4).values.tolist())
    final.add_heading("Limitations and responsible use", level=1)
    final.add_paragraph("The project is an exploratory segmentation exercise, not a supervised default prediction model. Cluster labels are arbitrary. Default coding must be confirmed against the source dataset. DBSCAN is run on a sample, and its noise points are candidates for investigation only. Results should not be used as individual credit decisions.")
    final.save(report_dir / "Final_Project_Report.docx")

    # Final presentation
    prs = Presentation()
    prs.slide_width = PptInches(13.333)
    prs.slide_height = PptInches(7.5)
    def slide(title, bullets):
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = title
        tf = s.placeholders[1].text_frame
        tf.clear()
        for i, text in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = str(text)
            p.level = 0
            p.font.size = PptPt(22)
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = "Credit Portfolio Segmentation"
    s.placeholders[1].text = "Risk Pattern Analysis | GUVI / HCL Project"
    slide("Problem Statement", [
        "Borrowers have different financial, credit, employment and loan characteristics.",
        "Use unsupervised learning to discover meaningful borrower segments.",
        "Compare historical default patterns after clustering."
    ])
    slide("Dataset and Preprocessing", [
        f"Rows analysed: {len(data):,}",
        "Remove duplicates and standardize columns.",
        "Handle missing values, cap numeric extremes, scale numeric features.",
        "One-hot encode categorical variables; exclude identifiers and Default from clustering."
    ])
    slide("Machine Learning Methodology", [
        "K-Means: primary borrower segmentation.",
        "Agglomerative Hierarchical Clustering: comparison.",
        "DBSCAN: density-based groups and potential noise points.",
        "Evaluate using Silhouette, Calinski-Harabasz and Davies-Bouldin."
    ])
    slide("Dimensionality Reduction", [
        f"PCA two-component explained variance: {result['pca_explained_variance']:.1%}",
        "t-SNE: visualize local neighbourhood patterns.",
        f"UMAP: {result['umap_note']}"
    ])
    slide("Cluster Profiles", [
        f"Number of discovered K-Means segments: {data['Cluster'].nunique()}",
        "Compare borrower count, income, DTI, loan amount and FICO by cluster.",
        "Cluster IDs are arbitrary; interpret using measured characteristics."
    ])
    slide("Historical Default Patterns", [
        "Default is excluded from clustering features.",
        "Compare historical default rates only after cluster assignment.",
        "Confirm source coding; rates are descriptive, not causal."
    ])
    slide("Dashboard and Deliverables", [
        "Streamlit dashboard: EDA, cluster profiles, risk patterns and algorithm comparison.",
        "Exports: cleaned data, cluster assignments, profiles, metrics and visualizations.",
        "Reports and this presentation are generated from the actual analysis run."
    ])
    slide("Limitations and Conclusion", [
        "DBSCAN and Hierarchical comparison use a sample for runtime control.",
        "Noise points are investigation candidates, not confirmed fraud.",
        "Protect borrower privacy; do not use cluster membership as an individual lending decision."
    ])
    prs.save(report_dir / "Final_Project_Presentation.pptx")
