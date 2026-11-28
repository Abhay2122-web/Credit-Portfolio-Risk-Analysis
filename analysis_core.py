"""Reusable data preparation, clustering, evaluation and dimensionality reduction."""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score
)

ALIASES = {
    "revenue": ["revenue", "annual_income", "annual income", "income"],
    "dti_n": ["dti_n", "dti", "debt_to_income", "debt-to-income ratio"],
    "loan_amnt": ["loan_amnt", "loan_amount", "loan amount"],
    "fico_n": ["fico_n", "fico", "credit_score", "credit score"],
    "experience_c": ["experience_c", "experience", "employment_length_years"],
    "emp_length": ["emp_length", "employment_length", "employment length"],
    "purpose": ["purpose", "loan_purpose", "loan purpose"],
    "home_ownership_n": ["home_ownership_n", "home_ownership", "home ownership"],
    "addr_state": ["addr_state", "state", "geography", "region"],
    "issue_d": ["issue_d", "issue_date", "loan_issue_date", "loan issue date"],
    "Default": ["default", "default_status", "default status"]
}
REQUIRED = ["revenue", "dti_n", "loan_amnt", "fico_n"]
NUMERIC_CANDIDATES = ["revenue", "dti_n", "loan_amnt", "fico_n", "experience_c", "issue_year"]
CATEGORICAL_CANDIDATES = ["emp_length", "purpose", "home_ownership_n", "addr_state"]


def standardize_columns(df):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    rename = {}
    for target, alternatives in ALIASES.items():
        for candidate in alternatives:
            if candidate.lower() in lookup:
                rename[lookup[candidate.lower()]] = target
                break
    return df.rename(columns=rename)


def load_and_prepare_data(csv_path, max_rows=30000, random_state=42):
    """Load original CSV, normalize columns, sample reproducibly, and clean in memory."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}. Put the original dataset at data/dataset.csv or pass its path with --data."
        )
    raw = pd.read_csv(csv_path, low_memory=False)
    original_rows = len(raw)
    duplicate_count = int(raw.duplicated().sum())
    df = standardize_columns(raw).drop_duplicates().copy()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(
            "Required fields missing: " + ", ".join(missing) +
            ". Expected income, DTI, loan amount and FICO fields."
        )
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=random_state)
    df = df.reset_index(drop=True)

    if "Default" not in df:
        df["Default"] = np.nan

    if "issue_d" in df:
        # Lending Club issue dates commonly look like Dec-2015.
        parsed = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
        fallback = pd.to_datetime(df["issue_d"], errors="coerce")
        df["issue_year"] = parsed.fillna(fallback).dt.year
    else:
        df["issue_year"] = np.nan

    numeric_cols = [
        c for c in NUMERIC_CANDIDATES
        if c in df.columns and (c == "issue_year" or pd.to_numeric(df[c], errors="coerce").notna().any())
    ]
    categorical_cols = [c for c in CATEGORICAL_CANDIDATES if c in df.columns]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        valid = df[col].dropna()
        if len(valid) > 1:
            low, high = valid.quantile([0.01, 0.99])
            df[col] = df[col].clip(low, high)

    for col in categorical_cols:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()
        df[col] = df[col].replace("", "Unknown")

    # Default is intentionally excluded from model features.
    feature_numeric = [c for c in numeric_cols if c != "Default"]
    feature_categorical = categorical_cols
    if not feature_numeric and not feature_categorical:
        raise ValueError("No usable clustering features were found.")

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=10))
    ])
    transformers = []
    if feature_numeric:
        transformers.append(("numeric", numeric_pipe, feature_numeric))
    if feature_categorical:
        transformers.append(("categorical", categorical_pipe, feature_categorical))
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    X = preprocessor.fit_transform(df)
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)

    # Numeric 0/1 outcome for post-clustering analysis only.
    df["Default_numeric"] = pd.to_numeric(df["Default"], errors="coerce")
    # Accommodate common textual binary labels if needed.
    mapping = {
        "1": 1, "yes": 1, "true": 1, "default": 1, "charged off": 1,
        "charged-off": 1, "late": 1,
        "0": 0, "no": 0, "false": 0, "fully paid": 0, "paid": 0, "current": 0
    }
    text_default = df["Default"].astype(str).str.strip().str.lower().map(mapping)
    df["Default_numeric"] = df["Default_numeric"].where(
        df["Default_numeric"].isin([0, 1]), text_default
    )

    info = {
        "original_rows": original_rows,
        "rows_analysed": len(df),
        "duplicates_removed_before_sampling": duplicate_count,
        "rows_after_deduplication": int(original_rows - duplicate_count),
        "missing_values_before_cleaning": raw.isna().sum().to_dict(),
        "numeric_features": feature_numeric,
        "categorical_features": feature_categorical,
        "feature_count_after_encoding": X.shape[1],
        "default_available": bool(df["Default_numeric"].notna().any())
    }
    return df, X, preprocessor, info


def _safe_metrics(X, labels):
    labels = np.asarray(labels)
    unique = set(labels)
    if -1 in unique:
        mask = labels != -1
        X_eval, y_eval = X[mask], labels[mask]
    else:
        X_eval, y_eval = X, labels
    if len(set(y_eval)) < 2 or len(y_eval) <= len(set(y_eval)):
        return {"silhouette": np.nan, "calinski_harabasz": np.nan,
                "davies_bouldin": np.nan}
    try:
        return {
            "silhouette": float(silhouette_score(
                X_eval, y_eval, sample_size=min(2000, len(y_eval)),
                random_state=42
            )),
            "calinski_harabasz": float(calinski_harabasz_score(X_eval, y_eval)),
            "davies_bouldin": float(davies_bouldin_score(X_eval, y_eval))
        }
    except Exception:
        return {"silhouette": np.nan, "calinski_harabasz": np.nan,
                "davies_bouldin": np.nan}


def run_clustering(df, X, n_clusters=4, random_state=42):
    if len(df) < n_clusters:
        raise ValueError(f"At least {n_clusters} rows are required.")
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X)
    result = df.copy()
    result["Cluster"] = labels
    metrics = _safe_metrics(X, labels)

    profile_aggs = {
        "Borrowers": ("Cluster", "size"),
        "Average_Annual_Income": ("revenue", "mean"),
        "Average_DTI": ("dti_n", "mean"),
        "Average_Loan_Amount": ("loan_amnt", "mean"),
        "Average_FICO": ("fico_n", "mean")
    }
    profile = result.groupby("Cluster").agg(**profile_aggs).reset_index()
    # Default is an outcome for post-clustering description only; it is never a feature.
    # Count actual positive outcomes separately from all known outcomes.
    default_profile = result.groupby("Cluster")["Default_numeric"].agg(
        Known_Status_Records="count",
        Default_Records=lambda s: int((s == 1).sum()),
        Non_Default_Records=lambda s: int((s == 0).sum()),
        Historical_Default_Rate="mean"
    ).reset_index()
    profile = profile.merge(default_profile, on="Cluster", how="left")
    profile["Unknown_Default_Records"] = (
        profile["Borrowers"] - profile["Known_Status_Records"]
    ).clip(lower=0)
    profile["Historical_Default_Rate_Pct"] = profile["Historical_Default_Rate"] * 100

    # Compare alternative algorithms on a reproducible subset to limit RAM/runtime.
    rng = np.random.RandomState(random_state)
    n_compare = min(2500, len(result))
    idx = rng.choice(len(result), n_compare, replace=False)
    Xs = X[idx]
    dbscan_labels = None
    dbscan_sample_indices = idx
    comparison_rows = [{
        "Algorithm": "K-Means",
        "Rows_Evaluated": len(result),
        "Clusters_Excluding_Noise": n_clusters,
        "Noise_Points": 0,
        **metrics
    }]

    if n_compare >= 4:
        try:
            h_labels = AgglomerativeClustering(
                n_clusters=n_clusters, linkage="ward"
            ).fit_predict(Xs)
            comparison_rows.append({
                "Algorithm": "Hierarchical (Ward)",
                "Rows_Evaluated": n_compare,
                "Clusters_Excluding_Noise": len(set(h_labels)),
                "Noise_Points": 0,
                **_safe_metrics(Xs, h_labels)
            })
        except Exception as exc:
            comparison_rows.append({
                "Algorithm": "Hierarchical (Ward)", "Rows_Evaluated": n_compare,
                "Clusters_Excluding_Noise": np.nan, "Noise_Points": 0,
                "silhouette": np.nan, "calinski_harabasz": np.nan,
                "davies_bouldin": np.nan, "Note": str(exc)[:150]
            })

        # DBSCAN works on a PCA representation of the same clustering features.
        pca_for_db = PCA(n_components=min(10, Xs.shape[1], Xs.shape[0]-1),
                         random_state=random_state)
        X_reduced = pca_for_db.fit_transform(Xs)
        db_labels = DBSCAN(eps=2.5, min_samples=10).fit_predict(X_reduced)
        dbscan_labels = db_labels
        db_metrics = _safe_metrics(X_reduced, db_labels)
        comparison_rows.append({
            "Algorithm": "DBSCAN",
            "Rows_Evaluated": n_compare,
            "Clusters_Excluding_Noise": len(set(db_labels) - {-1}),
            "Noise_Points": int((db_labels == -1).sum()),
            **db_metrics
        })
    comparison = pd.DataFrame(comparison_rows)
    # Only rows in the DBSCAN evaluation sample receive a sample-level noise flag.
    result["DBSCAN_Sample_Evaluated"] = False
    result["DBSCAN_Label_Sample"] = np.nan
    # Nullable flags distinguish "not evaluated" from "evaluated and not noise".
    result["Anomaly_Flag"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    if dbscan_labels is not None:
        result.loc[dbscan_sample_indices, "DBSCAN_Sample_Evaluated"] = True
        result.loc[dbscan_sample_indices, "DBSCAN_Label_Sample"] = dbscan_labels
        result.loc[dbscan_sample_indices, "Anomaly_Flag"] = (dbscan_labels == -1)

    if X.shape[1] < 2:
        raise ValueError("At least two encoded feature columns are needed for 2D PCA.")
    pca = PCA(n_components=2, random_state=random_state)
    pca_coords = pca.fit_transform(X)
    pca_df = pd.DataFrame({
        "PCA1": pca_coords[:, 0], "PCA2": pca_coords[:, 1],
        "Cluster": labels
    })
    explained = float(pca.explained_variance_ratio_.sum())

    # t-SNE on a small subset: it is for visualization, not model training.
    n_tsne = min(1500, len(result))
    tsne_idx = rng.choice(len(result), n_tsne, replace=False)
    if n_tsne >= 6:
        tsne_coords = TSNE(
            n_components=2, random_state=random_state,
            perplexity=min(30, max(2, (n_tsne - 1) // 3)),
            init="pca", learning_rate="auto"
        ).fit_transform(X[tsne_idx])
        tsne_df = pd.DataFrame({
            "tSNE1": tsne_coords[:, 0], "tSNE2": tsne_coords[:, 1],
            "Cluster": labels[tsne_idx]
        })
    else:
        tsne_df = pd.DataFrame(columns=["tSNE1", "tSNE2", "Cluster"])

    # UMAP is optional; the dashboard/report remains usable if not installed.
    umap_df = None
    umap_note = "UMAP not run. Install umap-learn to enable it."
    try:
        import umap
        n_umap = min(5000, len(result))
        umap_idx = rng.choice(len(result), n_umap, replace=False)
        umap_coords = umap.UMAP(
            n_components=2, random_state=random_state,
            n_neighbors=15, min_dist=0.1
        ).fit_transform(X[umap_idx])
        umap_df = pd.DataFrame({
            "UMAP1": umap_coords[:, 0], "UMAP2": umap_coords[:, 1],
            "Cluster": labels[umap_idx]
        })
        umap_note = "UMAP completed."
    except ImportError:
        pass
    except Exception as exc:
        umap_note = f"UMAP could not run: {exc}"

    return {
        "data": result, "profile": profile, "comparison": comparison,
        "metrics": metrics, "pca": pca_df, "pca_explained_variance": explained,
        "tsne": tsne_df, "umap": umap_df, "umap_note": umap_note,
        "model": kmeans
    }
