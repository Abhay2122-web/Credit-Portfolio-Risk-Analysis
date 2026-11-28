"""Interactive Streamlit dashboard for Credit Portfolio Segmentation and Risk Pattern Analysis."""
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from config import DATA_PATH, DEFAULT_MAX_ROWS, DEFAULT_CLUSTERS, RANDOM_STATE
from analysis_core import load_and_prepare_data, run_clustering

st.set_page_config(page_title="Credit Portfolio Risk Dashboard", page_icon="📊", layout="wide")
st.title("Credit Portfolio Segmentation and Risk Pattern Analysis")
st.caption("Borrower segmentation • Historical default patterns • Portfolio insights")

with st.sidebar:
    st.header("Analysis settings")
    st.caption(f"Dataset: {DATA_PATH}")
    max_rows = st.slider("Maximum rows", 1000, 50000, DEFAULT_MAX_ROWS, 1000)
    n_clusters = st.slider("K-Means clusters", 2, 10, DEFAULT_CLUSTERS)
    run = st.button("Run / refresh analysis", type="primary", use_container_width=True)
    st.info("Default is excluded from clustering and used only after cluster assignment.")

if "analysis" not in st.session_state:
    st.session_state.analysis = None
if run or st.session_state.analysis is None:
    try:
        with st.spinner("Preparing data and running analysis..."):
            df, X, preprocessor, info = load_and_prepare_data(DATA_PATH, max_rows, RANDOM_STATE)
            st.session_state.analysis = run_clustering(df, X, n_clusters, RANDOM_STATE)
            st.session_state.info = info
            st.session_state.settings = (max_rows, n_clusters)
    except Exception as exc:
        st.error(f"Analysis could not run: {exc}")
        st.info("Place the original assignment CSV at data/dataset.csv. Check the required columns in DATA_DICTIONARY.md.")
        st.stop()

if st.session_state.settings != (max_rows, n_clusters):
    st.warning("You changed the settings. Click Run / refresh analysis to apply them.")

r = st.session_state.analysis
df, profile, info = r["data"], r["profile"], st.session_state.info

tabs = st.tabs([
    "Overview & EDA", "Cluster profiles", "Default patterns",
    "Algorithm comparison", "PCA / t-SNE / UMAP",
    "Anomaly review", "Geography & trends", "Download results"
])

with tabs[0]:
    st.subheader("Data preparation")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows analysed", f"{info['rows_analysed']:,}")
    c2.metric("Duplicates removed", f"{info['duplicates_removed_before_sampling']:,}")
    c3.metric("Encoded features", f"{info['feature_count_after_encoding']:,}")
    c4.metric("K-Means silhouette", f"{r['metrics']['silhouette']:.3f}" if pd.notna(r["metrics"]["silhouette"]) else "N/A")
    st.write("Numeric features:", ", ".join(info["numeric_features"]))
    st.write("Categorical features:", ", ".join(info["categorical_features"]))
    st.subheader("Missing values in source data")
    missing = pd.Series(info["missing_values_before_cleaning"], name="Missing values")
    st.dataframe(missing[missing > 0].sort_values(ascending=False).to_frame(), use_container_width=True)
    st.subheader("Feature distributions")
    cols = st.columns(4)
    for col, field in zip(cols, ["revenue", "dti_n", "loan_amnt", "fico_n"]):
        with col:
            fig, ax = plt.subplots(figsize=(4, 3))
            df[field].dropna().hist(bins=25, ax=ax)
            ax.set_title(field)
            st.pyplot(fig)
            plt.close(fig)
    st.subheader("Numeric summary")
    st.dataframe(df[["revenue", "dti_n", "loan_amnt", "fico_n"]].describe().T, use_container_width=True)

with tabs[1]:
    st.subheader("Borrower cluster profiles")
    st.dataframe(profile, use_container_width=True)
    st.caption("Cluster numbers are arbitrary labels; interpret groups using their measured characteristics.")
    fig, ax = plt.subplots(figsize=(9, 5))
    for cluster in sorted(r["pca"]["Cluster"].unique()):
        part = r["pca"][r["pca"]["Cluster"] == cluster]
        ax.scatter(part["PCA1"], part["PCA2"], s=8, alpha=.45, label=f"Cluster {cluster}")
    ax.set_xlabel("PCA 1"); ax.set_ylabel("PCA 2"); ax.legend()
    st.pyplot(fig); plt.close(fig)
    st.metric("Variance retained by first two PCA components", f"{r['pca_explained_variance']:.1%}")

with tabs[2]:
    st.subheader("Historical default rate by cluster")
    if "Historical_Default_Rate_Pct" in profile.columns and profile["Historical_Default_Rate_Pct"].notna().any():
        default_cols = [c for c in ["Cluster", "Borrowers", "Known_Status_Records",
                        "Default_Records", "Non_Default_Records",
                        "Unknown_Default_Records", "Historical_Default_Rate_Pct"] if c in profile.columns]
        st.dataframe(profile[default_cols], use_container_width=True)
        st.bar_chart(profile.set_index("Cluster")["Historical_Default_Rate_Pct"])
        st.warning("Verify the source dataset's Default coding. The current mapping assumes 1=default and 0=non-default.")
    else:
        st.warning("No usable binary Default outcome was detected. Default-rate analysis is unavailable.")
    st.caption("These are historical descriptive comparisons, not causal conclusions or individual credit decisions.")

with tabs[3]:
    st.subheader("Clustering algorithm comparison")
    st.dataframe(r["comparison"], use_container_width=True)
    st.markdown("""
    - **Silhouette:** higher is generally better.
    - **Calinski–Harabasz:** higher is generally better.
    - **Davies–Bouldin:** lower is generally better.
    - Hierarchical and DBSCAN comparisons use a reproducible subset for runtime control.
    """)

with tabs[4]:
    st.subheader("PCA")
    st.write(f"Two-component explained variance: {r['pca_explained_variance']:.1%}")
    st.subheader("t-SNE")
    if not r["tsne"].empty:
        st.scatter_chart(r["tsne"], x="tSNE1", y="tSNE2", color="Cluster")
    else:
        st.info("Not enough records for t-SNE.")
    st.subheader("UMAP")
    if r["umap"] is not None:
        st.scatter_chart(r["umap"], x="UMAP1", y="UMAP2", color="Cluster")
    else:
        st.info(r["umap_note"])

with tabs[5]:
    st.subheader("Potential unusual borrower profiles")
    st.info("DBSCAN noise points are candidates for further review. They are not automatically fraud or default cases.")
    st.dataframe(r["comparison"].loc[r["comparison"]["Algorithm"] == "DBSCAN"], use_container_width=True)
    st.write("DBSCAN is evaluated on a subset in this implementation. Inspect the sample-level noise points in the exported anomaly records if generated.")

with tabs[6]:
    st.subheader("Geographic portfolio analysis")
    if "addr_state" in df.columns:
        geo = df.groupby("addr_state").agg(
            Borrowers=("addr_state", "size"),
            Average_Loan_Amount=("loan_amnt", "mean"),
            Average_FICO=("fico_n", "mean")
        ).sort_values("Borrowers", ascending=False)
        st.dataframe(geo, use_container_width=True)
        st.bar_chart(geo["Borrowers"])
    else:
        st.info("No state/geographic field was found in the dataset.")
    st.subheader("Portfolio trend monitoring")
    if "issue_year" in df.columns and df["issue_year"].notna().any():
        yearly = df.groupby("issue_year").agg(
            Borrowers=("issue_year", "size"),
            Average_Loan_Amount=("loan_amnt", "mean"),
            Average_Income=("revenue", "mean")
        ).sort_index()
        st.dataframe(yearly, use_container_width=True)
        st.line_chart(yearly[["Borrowers", "Average_Loan_Amount"]])
    else:
        st.info("No usable issue date was found.")

with tabs[7]:
    st.subheader("Download analysis tables")
    downloads = {
        "Cleaned dataset": (df.drop(columns=["Default_numeric"], errors="ignore"), "cleaned_dataset.csv"),
        "Borrowers with clusters": (df, "borrowers_with_clusters.csv"),
        "Cluster profiles": (profile, "cluster_profiles.csv"),
        "Algorithm comparison": (r["comparison"], "clustering_comparison.csv"),
        "PCA coordinates": (r["pca"], "pca_coordinates.csv"),
        "t-SNE coordinates": (r["tsne"], "tsne_coordinates.csv"),
        "UMAP coordinates": (r["umap"], "umap_coordinates.csv"),
        "Anomaly records": (df[df["Anomaly_Flag"] == True], "anomaly_records.csv"),
    }
    for label, (frame, filename) in downloads.items():
        if frame is not None:
            st.download_button(label, frame.to_csv(index=False).encode("utf-8"), filename, "text/csv")
