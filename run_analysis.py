"""Run the complete analysis and export reproducible project artifacts."""
import argparse
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import DATA_PATH, OUTPUT_DIR, MODEL_DIR, REPORT_DIR, VISUAL_DIR, DEFAULT_MAX_ROWS, DEFAULT_CLUSTERS, RANDOM_STATE
from analysis_core import load_and_prepare_data, run_clustering


def main():
    parser = argparse.ArgumentParser(description="Credit portfolio segmentation")
    parser.add_argument("--data", default=str(DATA_PATH), help="Path to the original CSV dataset")
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    parser.add_argument("--clusters", type=int, default=DEFAULT_CLUSTERS)
    args = parser.parse_args()

    for folder in [OUTPUT_DIR, MODEL_DIR, REPORT_DIR, VISUAL_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

    print("1/5 Loading and preparing the original dataset...")
    df, X, preprocessor, info = load_and_prepare_data(args.data, args.max_rows, RANDOM_STATE)
    print(f"Prepared {len(df):,} records; encoded feature count: {X.shape[1]}")

    # Explicit cleaned-data export before cluster labels are added.
    cleaned = df.drop(columns=["Default_numeric"], errors="ignore").copy()
    cleaned.to_csv(OUTPUT_DIR / "cleaned_dataset.csv", index=False)

    print("2/5 Running clustering, evaluation and dimensionality reduction...")
    result = run_clustering(df, X, args.clusters, RANDOM_STATE)

    exports = {
        "borrowers_with_clusters.csv": result["data"],
        "cluster_profiles.csv": result["profile"],
        "clustering_comparison.csv": result["comparison"],
        "pca_coordinates.csv": result["pca"],
        "tsne_coordinates.csv": result["tsne"],
        "anomaly_records.csv": result["data"].loc[result["data"].get("Anomaly_Flag", pd.Series(False, index=result["data"].index))].copy()
    }
    for name, frame in exports.items():
        frame.to_csv(OUTPUT_DIR / name, index=False)

    if result["umap"] is not None:
        result["umap"].to_csv(OUTPUT_DIR / "umap_coordinates.csv", index=False)

    # Geography and time summaries are generated only when corresponding fields exist.
    if "addr_state" in result["data"].columns:
        geo = result["data"].groupby("addr_state").agg(
            Borrowers=("addr_state", "size"),
            Average_Loan_Amount=("loan_amnt", "mean"),
            Average_FICO=("fico_n", "mean")
        ).reset_index().sort_values("Borrowers", ascending=False)
        geo.to_csv(OUTPUT_DIR / "geographic_summary.csv", index=False)

    if "issue_year" in result["data"].columns and result["data"]["issue_year"].notna().any():
        yearly = result["data"].groupby("issue_year").agg(
            Borrowers=("issue_year", "size"),
            Average_Loan_Amount=("loan_amnt", "mean"),
            Average_Income=("revenue", "mean")
        ).reset_index().sort_values("issue_year")
        yearly.to_csv(OUTPUT_DIR / "yearly_portfolio_trend.csv", index=False)

    # EDA tables.
    numeric = cleaned.select_dtypes(include="number")
    numeric.describe().T.to_csv(OUTPUT_DIR / "eda_numeric_summary.csv")
    cleaned.isna().sum().rename("Missing_Count").to_csv(OUTPUT_DIR / "eda_missing_values.csv")
    corr = numeric.corr(numeric_only=True)
    corr.to_csv(OUTPUT_DIR / "eda_correlation.csv")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Numeric feature correlation heatmap")
    fig.tight_layout()
    fig.savefig(VISUAL_DIR / "correlation_heatmap.png", dpi=160)
    plt.close(fig)

    print("3/5 Saving charts...")
    for col in ["revenue", "dti_n", "loan_amnt", "fico_n"]:
        fig, ax = plt.subplots(figsize=(7, 4))
        cleaned[col].dropna().hist(bins=30, ax=ax)
        ax.set(title=f"Distribution of {col}", xlabel=col, ylabel="Borrower count")
        fig.tight_layout()
        fig.savefig(VISUAL_DIR / f"{col}_distribution.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    for cluster in sorted(result["pca"]["Cluster"].unique()):
        part = result["pca"][result["pca"]["Cluster"] == cluster]
        ax.scatter(part["PCA1"], part["PCA2"], s=8, alpha=.45, label=f"Cluster {cluster}")
    ax.set(title="Borrower segments — PCA projection", xlabel="PCA 1", ylabel="PCA 2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(VISUAL_DIR / "pca_clusters.png", dpi=160)
    plt.close(fig)

    if not result["tsne"].empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        for cluster in sorted(result["tsne"]["Cluster"].unique()):
            part = result["tsne"][result["tsne"]["Cluster"] == cluster]
            ax.scatter(part["tSNE1"], part["tSNE2"], s=8, alpha=.5, label=f"Cluster {cluster}")
        ax.set(title="Borrower segments — t-SNE projection", xlabel="t-SNE 1", ylabel="t-SNE 2")
        ax.legend()
        fig.tight_layout()
        fig.savefig(VISUAL_DIR / "tsne_clusters.png", dpi=160)
        plt.close(fig)

    if result["umap"] is not None:
        fig, ax = plt.subplots(figsize=(8, 5))
        for cluster in sorted(result["umap"]["Cluster"].unique()):
            part = result["umap"][result["umap"]["Cluster"] == cluster]
            ax.scatter(part["UMAP1"], part["UMAP2"], s=8, alpha=.5, label=f"Cluster {cluster}")
        ax.set(title="Borrower segments — UMAP projection", xlabel="UMAP 1", ylabel="UMAP 2")
        ax.legend()
        fig.tight_layout()
        fig.savefig(VISUAL_DIR / "umap_clusters.png", dpi=160)
        plt.close(fig)

    if "Historical_Default_Rate_Pct" in result["profile"].columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(result["profile"]["Cluster"].astype(str), result["profile"]["Historical_Default_Rate_Pct"])
        ax.set(title="Historical default rate by cluster", xlabel="Cluster", ylabel="Default rate (%)")
        fig.tight_layout()
        fig.savefig(VISUAL_DIR / "default_rate_by_cluster.png", dpi=160)
        plt.close(fig)

    summary = {
        "data_info": info,
        "kmeans_metrics": result["metrics"],
        "pca_explained_variance_2_components": result["pca_explained_variance"],
        "umap_status": result["umap_note"],
        "rows_analysed": len(result["data"]),
        "cluster_count": int(result["data"]["Cluster"].nunique()),
        "anomaly_method_note": "DBSCAN comparison is sample-based in this implementation; anomaly flags are only valid for records actually scored by DBSCAN.",
        "default_coding_note": "Confirm source dataset coding before interpreting Default_numeric. Assumption: 1=default, 0=non-default."
    }
    (OUTPUT_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    joblib.dump(result["model"], MODEL_DIR / "kmeans_model.joblib")
    joblib.dump(preprocessor, MODEL_DIR / "preprocessor.joblib")

    print("4/5 Writing reports...")
    from generate_deliverables import generate_reports
    generate_reports(summary, result, OUTPUT_DIR, REPORT_DIR, VISUAL_DIR)

    print("5/5 Complete.")
    print("Cleaned data:", OUTPUT_DIR / "cleaned_dataset.csv")
    print("Dashboard: python -m streamlit run app.py")
    print("Reports:", REPORT_DIR)


if __name__ == "__main__":
    main()
