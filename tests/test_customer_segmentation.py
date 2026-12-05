"""Tests for the customer segmentation workflow."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.customer_segmentation import (
    FEATURES,
    assess_seed_stability,
    evaluate_cluster_counts,
    evaluate_scaling_sensitivity,
    load_data,
)


def test_load_data_rejects_duplicate_customer_ids(tmp_path: Path) -> None:
    data = pd.DataFrame({
        "CustomerID": [1, 1],
        "Age": [30, 40],
        "Gender": ["F", "M"],
        "Tenure": [12, 24],
        "Annual_Income": [30000, 40000],
        "Spending_Score": [50, 60],
        "Credit_Score": [650, 700],
        "Online_Activity": [3, 4],
    })
    path = tmp_path / "duplicate.csv"
    data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="duplicate"):
        load_data(path)


def test_load_data_rejects_non_finite_feature_values(tmp_path: Path) -> None:
    data = pd.DataFrame({
        "CustomerID": [1, 2],
        "Age": [30, 40],
        "Gender": ["F", "M"],
        "Tenure": [12, 24],
        "Annual_Income": [30000, np.inf],
        "Spending_Score": [50, 60],
        "Credit_Score": [650, 700],
        "Online_Activity": [3, 4],
    })
    path = tmp_path / "non_finite.csv"
    data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="finite"):
        load_data(path)


def test_load_data_rejects_missing_required_values(tmp_path: Path) -> None:
    data = pd.DataFrame({
        "CustomerID": [1, 2],
        "Age": [30, 40],
        "Gender": ["F", "M"],
        "Tenure": [12, 24],
        "Annual_Income": [30000, 40000],
        "Spending_Score": [50, np.nan],
        "Credit_Score": [650, 700],
        "Online_Activity": [3, 4],
    })
    path = tmp_path / "missing.csv"
    data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Missing values"):
        load_data(path)


def test_evaluation_returns_requested_cluster_counts() -> None:
    rng = np.random.default_rng(7)
    groups = [
        rng.normal(loc=centre, scale=0.15, size=(20, 2))
        for centre in (-3, 0, 3)
    ]
    X = np.vstack(groups)

    result = evaluate_cluster_counts(X, range(2, 5))

    assert result["n_clusters"].tolist() == [2, 3, 4]
    assert result["silhouette_score"].between(-1, 1).all()
    assert result["inertia"].ge(0).all()



def test_scaling_sensitivity_compares_both_scalers() -> None:
    rng = np.random.default_rng(12)
    X = pd.DataFrame(
        np.vstack([
            rng.normal(loc=-2, scale=0.2, size=(30, 2)),
            rng.normal(loc=2, scale=0.2, size=(30, 2)),
        ]),
        columns=["feature_a", "feature_b"],
    )

    result = evaluate_scaling_sensitivity(X, n_clusters=2)

    assert result["scaler"].tolist() == [
        "StandardScaler", "RobustScaler", "partition_agreement"
    ]
    assert result.loc[:1, "silhouette_score"].between(-1, 1).all()


def test_seed_stability_returns_valid_ari_range() -> None:
    rng = np.random.default_rng(21)
    X = np.vstack([
        rng.normal(loc=-2, scale=0.2, size=(30, 2)),
        rng.normal(loc=2, scale=0.2, size=(30, 2)),
    ])

    result = assess_seed_stability(X, n_clusters=2)

    assert result["seed_runs"] == 5
    assert -1 <= result["mean_pairwise_ari"] <= 1
    assert -1 <= result["minimum_pairwise_ari"] <= 1
