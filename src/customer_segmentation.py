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
from sklearn.preprocessing import RobustScaler, StandardScaler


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

    # These checks describe this supplied dataset, not universal standards.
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
    if scaled_features.ndim != 2 or len(scaled_features) < 3:
        raise ValueError("At least three observations are required.")
    records = []
    for k in candidates:
        if k < 2 or k >= len(scaled_features):
            raise ValueError("Each candidate k must be >= 2 and < row count.")
        model = KMeans(
            n_clusters=k, init="k-means++", n_init=20, random_state=42
        )
        labels = model.fit_predict(scaled_features)
        if len(np.unique(labels)) < 2:
            raise ValueError(f"K-Means produced fewer than two clusters for k={k}.")
        records.append({
            "n_clusters": k,
            "inertia": float(model.inertia_),
            "silhouette_score": float(silhouette_score(scaled_features, labels)),
        })
    return pd.DataFrame(records)


def audit_features(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Summarise feature distributions and boundary concentration."""
    records = []
    for column in FEATURES:
        values = df[column].astype(float)
        lower, upper = float(values.min()), float(values.max())
        records.append({
            "feature": column,
            "count": int(values.count()),
            "unique_values": int(values.nunique()),
            "minimum": lower,
            "q1": float(values.quantile(0.25)),
            "median": float(values.median()),
            "q3": float(values.quantile(0.75)),
            "maximum": upper,
            "share_at_minimum": float(values.eq(lower).mean()),
            "share_at_maximum": float(values.eq(upper).mean()),
        })
    result = pd.DataFrame(records)
    result.to_csv(output_dir / "feature_audit.csv", index=False)
    return result


def evaluate_scaling_sensitivity(X: pd.DataFrame, n_clusters: int) -> pd.DataFrame:
    """Compare standard and robust scaling without treating either as best."""
    records = []
    fitted_labels = {}
    for name, scaler in [
        ("StandardScaler", StandardScaler()),
        ("RobustScaler", RobustScaler()),
    ]:
        transformed = scaler.fit_transform(X)
        model = KMeans(
            n_clusters=n_clusters, init="k-means++", n_init=20, random_state=42
        )
        labels = model.fit_predict(transformed)
        sizes = pd.Series(labels).value_counts().sort_index()
        records.append({
            "scaler": name,
            "silhouette_score": float(silhouette_score(transformed, labels)),
            "smallest_cluster_size": int(sizes.min()),
            "largest_cluster_size": int(sizes.max()),
            "cluster_sizes": ";".join(str(int(v)) for v in sizes.values),
        })
        fitted_labels[name] = labels
    records.append({
        "scaler": "partition_agreement",
        "silhouette_score": np.nan,
        "smallest_cluster_size": np.nan,
        "largest_cluster_size": np.nan,
        "cluster_sizes": (
            "ARI(StandardScaler,RobustScaler)="
            + f"{adjusted_rand_score(fitted_labels['StandardScaler'], fitted_labels['RobustScaler']):.4f}"
        ),
    })
    return pd.DataFrame(records)


def assess_seed_stability(X_scaled: np.ndarray, n_clusters: int) -> dict[str, float | int]:
    """Measure agreement between K-Means partitions across fixed random seeds."""
    seeds = [0, 7, 21, 42, 84]
    partitions = []
    for seed in seeds:
        model = KMeans(
            n_clusters=n_clusters, init="k-means++", n_init=20, random_state=seed
        )
        partitions.append(model.fit_predict(X_scaled))
    scores = [
        adjusted_rand_score(partitions[i], partitions[j])
        for i in range(len(partitions))
        for j in range(i + 1, len(partitions))
    ]
    return {
        "seed_runs": len(seeds),
        "mean_pairwise_ari": float(np.mean(scores)),
        "minimum_pairwise_ari": float(np.min(scores)),
    }


def create_plots(
    df: pd.DataFrame,
    labels: np.ndarray,
    evaluation: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save exploratory feature and clustering charts."""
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
    axes[0].plot(evaluation["n_clusters"], evaluation["inertia"], marker="o")
    axes[0].set_title("K-Means inertia")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[1].plot(
        evaluation["n_clusters"], evaluation["silhouette_score"], marker="o"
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
            subset["Annual_Income"], subset["Spending_Score"],
            s=16, alpha=0.55, label=f"Cluster {cluster}"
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

    df = load_data(data_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    X = df[FEATURES].copy()
    X_scaled = StandardScaler().fit_transform(X)

    audit_features(df, output_dir)
    scaling_sensitivity = evaluate_scaling_sensitivity(X, n_clusters)
    scaling_sensitivity.to_csv(
        output_dir / "scaling_sensitivity.csv", index=False
    )
    stability = assess_seed_stability(X_scaled, n_clusters)

    evaluation = evaluate_cluster_counts(X_scaled, range(2, 9))
    selected = evaluation.loc[evaluation["n_clusters"] == n_clusters]

    # k remains explicit and configurable; the silhouette score is one
    # diagnostic, not proof of a uniquely correct segmentation.
    model = KMeans(
        n_clusters=n_clusters, init="k-means++", n_init=20, random_state=42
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
        clustered["Cluster"].value_counts().sort_index()
        .rename_axis("Cluster").reset_index(name="customer_count")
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
        "mean_pairwise_seed_ari": float(stability["mean_pairwise_ari"]),
        "minimum_pairwise_seed_ari": float(stability["minimum_pairwise_ari"]),
    }

    # The supplied label is excluded from fitting and used only post hoc.
    if "True_Segment" in df.columns:
        metrics["adjusted_rand_index_vs_synthetic_labels"] = float(
            adjusted_rand_score(df["True_Segment"], labels)
        )
        metrics["normalized_mutual_info_vs_synthetic_labels"] = float(
            normalized_mutual_info_score(df["True_Segment"], labels)
        )
        pd.crosstab(
            df["True_Segment"], clustered["Cluster"], normalize="index"
        ).round(4).to_csv(
            output_dir / "synthetic_label_cluster_comparison.csv"
        )

    # This is nearest-centroid similarity to a supplied synthetic cohort,
    # not a propensity score, conversion prediction, or activation list.
    if "True_Segment" in df.columns and "Premium-Loyalists" in set(df["True_Segment"]):
        reference_mask = df["True_Segment"].eq("Premium-Loyalists").to_numpy()
        reference_centroid = X_scaled[reference_mask].mean(axis=0)
        distances = np.linalg.norm(X_scaled - reference_centroid, axis=1)
        candidates = df.loc[~reference_mask].copy()
        candidates["distance_to_reference_centroid"] = distances[~reference_mask]
        candidates = candidates.nsmallest(
            lookalike_count, "distance_to_reference_centroid"
        )
        candidates.to_csv(output_dir / "nearest_reference_candidates.csv", index=False)
        metrics["nearest_reference_candidates"] = int(len(candidates))

    create_plots(df, labels, evaluation, output_dir)
    pd.Series(metrics, name="value").to_csv(
        output_dir / "run_summary.csv", header=True
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run exploratory customer segmentation on the repository dataset."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--n-clusters", type=int, default=4,
        help="Number of clusters to fit (2-8). Default: 4 for comparison with the original project."
    )
    parser.add_argument(
        "--lookalikes", type=int, default=100,
        help="Number of nearest non-reference records to export for illustration."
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
