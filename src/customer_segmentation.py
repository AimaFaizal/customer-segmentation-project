"""Reproducible customer segmentation analysis for the repository dataset.

Run from the repository root:
    python src/customer_segmentation.py --n-clusters 4 --lookalikes 100

The dataset is synthetic. Outputs are exploratory and are not a production
customer-scoring or conversion-prediction model.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "customer_segmentation_dataset.csv"
DEFAULT_OUTPUT = ROOT / "outputs"
FEATURES = [
    "Annual_Income",
    "Spending_Score",
    "Credit_Score",
    "Online_Activity",
]
REQUIRED_COLUMNS = [
    "CustomerID",
    "Age",
    "Gender",
    "Tenure",
    *FEATURES,
]


def load_data(path: Path) -> pd.DataFrame:
    """Load the CSV and perform basic structural and value checks."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run the script from any directory; "
            "the default path is resolved relative to the repository."
        )

    df = pd.read_csv(path)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df.empty:
        raise ValueError("The dataset contains no rows.")

    if df["CustomerID"].duplicated().any():
        raise ValueError("CustomerID contains duplicate values.")

    missing = df[REQUIRED_COLUMNS].isna().sum()
    if missing.any():
        raise ValueError(
            "Missing values found in required columns:\n"
            + missing[missing > 0].to_string()
        )

    for column in FEATURES:
        df[column] = pd.to_numeric(df[column], errors="raise")
        if not np.isfinite(df[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} contains non-finite values.")

    if "True_Segment" in df.columns and df["True_Segment"].isna().any():
        raise ValueError("True_Segment contains missing values.")

    # These checks describe the observed scale of this supplied dataset;
    # they are not universal business or credit-scoring rules.
    observed_bounds = {
        "Spending_Score": (1, 100),
        "Credit_Score": (300, 850),
        "Online_Activity": (1, 5),
    }
    for column, (lower, upper) in observed_bounds.items():
        outside = ~df[column].between(lower, upper)
        if outside.any():
            raise ValueError(
                f"{column} has {int(outside.sum())} values outside the "
                f"dataset's documented observed range [{lower}, {upper}]."
            )

    return df


def evaluate_cluster_counts(
    scaled_features: np.ndarray, candidates: range
) -> pd.DataFrame:
    """Compare candidate k values using inertia and silhouette score."""
    records = []
    for k in candidates:
        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=20,
            random_state=42,
        )
        labels = model.fit_predict(scaled_features)
        records.append(
            {
                "n_clusters": k,
                "inertia": float(model.inertia_),
                "silhouette_score": float(
                    silhouette_score(scaled_features, labels)
                ),
            }
        )
    return pd.DataFrame(records)


def create_plots(
    df: pd.DataFrame,
    scaled_features: np.ndarray,
    labels: np.ndarray,
    evaluation: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save simple exploratory and clustering charts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, column in zip(axes.flat, FEATURES):
        axis.hist(df[column], bins=30, edgecolor="white")
        axis.set_title(column.replace("_", " "))
        axis.set_xlabel(column)
        axis.set_ylabel("Frequency")
    fig.suptitle("Feature distributions")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_distributions.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(
        evaluation["n_clusters"], evaluation["inertia"], marker="o"
    )
    axes[0].set_title("K-Means inertia")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(
        evaluation["n_clusters"],
        evaluation["silhouette_score"],
        marker="o",
    )
    axes[1].set_title("Silhouette score")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Mean silhouette score")
    fig.tight_layout()
    fig.savefig(output_dir / "cluster_count_comparison.png", dpi=160)
    plt.close(fig)

    plot_df = df.copy()
    plot_df["Cluster"] = labels.astype(str)
    fig, ax = plt.subplots(figsize=(8, 6))
    for cluster in sorted(plot_df["Cluster"].unique()):
        subset = plot_df[plot_df["Cluster"] == cluster]
        ax.scatter(
            subset["Annual_Income"],
            subset["Spending_Score"],
            s=16,
            alpha=0.55,
            label=f"Cluster {cluster}",
        )
    ax.set_title("Clusters: annual income vs spending score")
    ax.set_xlabel("Annual income (dataset currency units)")
    ax.set_ylabel("Spending score")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "cluster_scatter.png", dpi=160)
    plt.close(fig)


def run_analysis(
    data_path: Path,
    output_dir: Path,
    n_clusters: int,
    lookalike_count: int,
) -> dict[str, float | int | str]:
    if not 2 <= n_clusters <= 8:
        raise ValueError("n_clusters must be between 2 and 8.")
    if lookalike_count < 0:
        raise ValueError("lookalike_count cannot be negative.")

    if not 2 <= n_clusters <= 8:
        raise ValueError("n_clusters must be between 2 and 8.")
    if lookalike_count < 0:
        raise ValueError("lookalike_count cannot be negative.")

    df = load_data(data_path)
    X = df[FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    evaluation = evaluate_cluster_counts(X_scaled, range(2, 9))
    selected = evaluation.loc[evaluation["n_clusters"] == n_clusters]

    # Keep k explicit and configurable. The silhouette score is evidence for
    # comparison, not an automatic declaration of the 'correct' number of
    # customer segments.
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=20,
        random_state=42,
    )
    labels = model.fit_predict(X_scaled)

    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation.to_csv(output_dir / "cluster_count_evaluation.csv", index=False)

    clustered = df.copy()
    clustered["Cluster"] = labels
    clustered.to_csv(output_dir / "segmented_customers.csv", index=False)

    profiles = (
        clustered.groupby("Cluster")[FEATURES]
        .agg(["count", "mean", "median", "std"])
        .round(2)
    )
    profiles.to_csv(output_dir / "cluster_profiles.csv")

    cluster_sizes = (
        clustered["Cluster"]
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="customer_count")
    )
    cluster_sizes["customer_share"] = (
        cluster_sizes["customer_count"] / len(clustered)
    ).round(4)
    cluster_sizes.to_csv(output_dir / "cluster_sizes.csv", index=False)

    cluster_sizes = (
        clustered["Cluster"]
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="customer_count")
    )
    cluster_sizes["customer_share"] = (
        cluster_sizes["customer_count"] / len(clustered)
    ).round(4)
    cluster_sizes.to_csv(output_dir / "cluster_sizes.csv", index=False)

    metrics: dict[str, float | int | str] = {
        "rows": int(len(df)),
        "selected_k": int(n_clusters),
        "selected_silhouette": float(selected.iloc[0]["silhouette_score"]),
        "selected_inertia": float(selected.iloc[0]["inertia"]),
    }

    # True_Segment is deliberately excluded from model fitting. If present,
    # use it only for a post-hoc comparison against the supplied synthetic
    # labels. This does not establish real-world segment validity.
    if "True_Segment" in df.columns:
        metrics["adjusted_rand_index_vs_synthetic_labels"] = float(
            adjusted_rand_score(df["True_Segment"], labels)
        )
        metrics["normalized_mutual_info_vs_synthetic_labels"] = float(
            normalized_mutual_info_score(df["True_Segment"], labels)
        )
        pd.crosstab(
            df["True_Segment"],
            clustered["Cluster"],
            normalize="index",
        ).round(4).to_csv(output_dir / "synthetic_label_cluster_comparison.csv")
        pd.crosstab(
            df["True_Segment"],
            clustered["Cluster"],
            normalize="index",
        ).round(4).to_csv(output_dir / "synthetic_label_cluster_comparison.csv")

    # Optional nearest-centroid illustration. The reference label is used
    # only after clustering to define an illustrative cohort. The resulting
    # list is not a propensity score, conversion prediction, or activation
    # recommendation.
    lookalike_path = output_dir / "nearest_reference_candidates.csv"
    if "True_Segment" in df.columns and "Premium-Loyalists" in set(
        df["True_Segment"]
    ):
        reference_mask = df["True_Segment"].eq("Premium-Loyalists").to_numpy()
        reference_centroid = X_scaled[reference_mask].mean(axis=0)
        distances = np.linalg.norm(X_scaled - reference_centroid, axis=1)

        candidates = df.loc[~reference_mask].copy()
        candidates["distance_to_reference_centroid"] = distances[~reference_mask]
        candidates = candidates.nsmallest(
            lookalike_count, "distance_to_reference_centroid"
        )
        candidates.to_csv(lookalike_path, index=False)
        metrics["nearest_reference_candidates"] = int(len(candidates))

    create_plots(df, X_scaled, labels, evaluation, output_dir)

    summary = pd.Series(metrics, name="value")
    summary.to_csv(output_dir / "run_summary.csv", header=True)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run exploratory customer segmentation on the repository dataset."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--n-clusters",
        type=int,
        default=4,
        help="Number of clusters to fit (2-8). Default: 4 for comparison with the original project.",
    )
    parser.add_argument(
        "--lookalikes",
        type=int,
        default=100,
        help="Number of nearest non-reference records to export for illustration.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = run_analysis(
        data_path=args.data,
        output_dir=args.output_dir,
        n_clusters=args.n_clusters,
        lookalike_count=args.lookalikes,
    )
    print("Analysis completed.")
    for key, value in results.items():
        print(f"{key}: {value}")
