"""Run Part A cleaning, train-only outlier flagging, imputation, and QA queries."""
from __future__ import annotations
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import math
import numpy as np
import pandas as pd
from src.cleaning import (
    clean_orders,
    flag_outliers,
    impute_train_test,
    record_split,
    write_validation_results,
)


def stratified_split(frame: pd.DataFrame, test_size: float = 0.20, seed: int = 42):
    """Create a deterministic stratified split using NumPy only."""
    rng = np.random.RandomState(seed)
    labels, counts = np.unique(frame["cancelled"].to_numpy(), return_counts=True)
    n_test = math.ceil(len(frame) * test_size)
    ideal = counts * (n_test / len(frame))
    allocation = np.floor(ideal).astype(int)
    remainder = n_test - int(allocation.sum())
    fractions = ideal - allocation
    tie_break = rng.random_sample(len(labels))
    order = np.lexsort((tie_break, -fractions))
    for index in order[:remainder]:
        allocation[index] += 1

    test_positions = []
    train_positions = []
    y = frame["cancelled"].to_numpy()
    for label, n_class_test in zip(labels, allocation):
        positions = np.flatnonzero(y == label)
        positions = rng.permutation(positions)
        test_positions.extend(positions[:n_class_test].tolist())
        train_positions.extend(positions[n_class_test:].tolist())
    train_positions = rng.permutation(np.asarray(train_positions, dtype=int))
    test_positions = rng.permutation(np.asarray(test_positions, dtype=int))
    return frame.iloc[train_positions].copy(), frame.iloc[test_positions].copy()


def main() -> None:
    raw = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""],
    )
    cleaned = clean_orders(raw)
    expected_cities = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}

    assert not cleaned.duplicated().any(), "Exact duplicates remain."
    assert set(cleaned["city"].dropna().unique()) == expected_cities
    assert cleaned["items"].ge(1).all(), "An impossible item count remains."
    assert cleaned["distance_km"].dropna().gt(0).all(), "A non-positive distance remains."
    assert cleaned["order_ts"].notna().all(), "An order timestamp failed to parse."
    lower = pd.Timestamp("2026-01-01 00:00")
    upper = pd.Timestamp("2026-04-30 23:59")
    assert cleaned["order_ts"].between(lower, upper, inclusive="both").all()
    assert pd.api.types.is_numeric_dtype(cleaned["order_value_inr"])
    assert len(cleaned) == 11_960, f"Expected 11,960 clean rows, got {len(cleaned):,}."

    train, test = stratified_split(cleaned, test_size=0.20, seed=42)
    record_split(train, test)
    train, test = flag_outliers(train, test)
    Path("data").mkdir(parents=True, exist_ok=True)
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)

    train_imputed, test_imputed = impute_train_test(train, test)
    train_imputed.to_csv("data/train_imputed.csv", index=False)
    test_imputed.to_csv("data/test_imputed.csv", index=False)

    anomaly_truth = pd.read_csv("data/anomaly_truth.csv")
    retained_anomaly_ids = set(cleaned["order_id"]).intersection(
        set(anomaly_truth["order_id"])
    )
    raw_by_id = raw.drop_duplicates("order_id", keep="first").set_index("order_id")
    cleaned_by_id = cleaned.set_index("order_id")
    retained_sorted = sorted(retained_anomaly_ids)
    original_items = raw_by_id.loc[retained_sorted, "items"].sort_index()
    cleaned_items = cleaned_by_id.loc[retained_sorted, "items"].sort_index()
    pd.testing.assert_series_equal(
        cleaned_items, original_items, check_names=False, check_dtype=False
    )
    original_values = pd.to_numeric(
        raw_by_id.loc[retained_sorted, "order_value_inr"]
        .astype("string")
        .str.replace(r"[^0-9.\-]", "", regex=True),
        errors="raise",
    ).sort_index()
    cleaned_values = cleaned_by_id.loc[retained_sorted, "order_value_inr"].sort_index()
    np.testing.assert_allclose(cleaned_values.to_numpy(), original_values.to_numpy())

    missing_after_clean = cleaned[
        ["distance_km", "prep_time_min", "rider_load", "weather"]
    ].isna().sum()
    missing_after_impute = int(
        train_imputed.isna().sum().sum() + test_imputed.isna().sum().sum()
    )
    checks = [
        ("Raw order rows", f"{len(raw):,}"),
        ("Cleaned order rows", f"{len(cleaned):,}"),
        ("Duplicate rows after cleaning", f"{int(cleaned.duplicated().sum()):,}"),
        ("Standardized city values", ", ".join(sorted(cleaned["city"].unique()))),
        (
            "Parsed timestamp range",
            f"{cleaned['order_ts'].min()} through {cleaned['order_ts'].max()}",
        ),
        ("Timestamp parse failures", f"{int(cleaned['order_ts'].isna().sum()):,}"),
        ("order_value_inr dtype", str(cleaned["order_value_inr"].dtype)),
        ("Rows with items == 0 after cleaning", f"{int(cleaned['items'].eq(0).sum()):,}"),
        (
            "Rows with negative distance after cleaning",
            f"{int(cleaned['distance_km'].lt(0).sum()):,}",
        ),
        ("Missing cells after cleaning by audited column", str(missing_after_clean.to_dict())),
        ("Train/test row counts", f"{len(train):,} / {len(test):,}"),
        (
            "Value outlier flags (train/test)",
            f"{int(train['is_value_outlier'].sum()):,} / "
            f"{int(test['is_value_outlier'].sum()):,}",
        ),
        (
            "Anomaly-truth IDs retained after cleaning",
            f"{len(retained_anomaly_ids):,} / {len(anomaly_truth):,}",
        ),
        ("Retained anomaly items and INR values unchanged", "yes"),
        ("Rows with items > 6 after cleaning", f"{int(cleaned['items'].gt(6).sum()):,}"),
        (
            "Rows with value >= INR 14,000 after cleaning",
            f"{int(cleaned['order_value_inr'].ge(14_000).sum()):,}",
        ),
        ("Missing cells after imputation (train + test)", f"{missing_after_impute:,}"),
    ]
    write_validation_results(checks)
    for label, result in checks:
        print(f"{label}: {result}")
    print("Part A cleaning, split, outlier, imputation, and QA assertions passed.")


if __name__ == "__main__":
    main()