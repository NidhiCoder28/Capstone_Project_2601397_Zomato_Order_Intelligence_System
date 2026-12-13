"""Part C Step 3: order-level anomaly detection.

Reusable preparation, Isolation Forest, and evaluation functions are exposed for Step 4.
This script reads the cleaned, pre-imputation Part A train/test splits and does not
modify source datasets or remove flagged orders.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORT_PATH = ROOT / "reports" / "partC_customer_intelligence.md"
ID_COLUMN = "order_id"
FEATURE_COLUMNS = (
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
)
EXPECTED_ORDER_COUNT = 11_960
REPORT_HEADING = "## Task 3: Order anomaly detection"


def load_clean_orders(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Combine the pre-imputation, cleaned Part A train/test rows without dropping orders."""
    paths = (data_dir / "train.csv", data_dir / "test.csv")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required Part A split is missing: {path}")

    train = pd.read_csv(paths[0])
    test = pd.read_csv(paths[1])
    required = {ID_COLUMN, *FEATURE_COLUMNS}
    for label, frame in (("train", train), ("test", test)):
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"{label}.csv is missing required columns: {missing}")
        if frame[ID_COLUMN].isna().any() or frame[ID_COLUMN].duplicated().any():
            raise ValueError(f"{label}.csv has missing or duplicate order_id values")

    orders = pd.concat((train, test), ignore_index=True, sort=False)
    if len(orders) != EXPECTED_ORDER_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_ORDER_COUNT} combined orders; found {len(orders)}"
        )
    if orders[ID_COLUMN].isna().any() or orders[ID_COLUMN].duplicated().any():
        raise AssertionError("Combined train/test order IDs are missing or not unique")
    if orders[ID_COLUMN].nunique() != EXPECTED_ORDER_COUNT:
        raise AssertionError("Combined data must contain 11,960 unique order_ids")
    return orders


def prepare_anomaly_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Median-impute exactly the required numeric features, fitting on combined rows."""
    missing = sorted(set(FEATURE_COLUMNS).difference(orders.columns))
    if missing:
        raise ValueError(f"Orders are missing anomaly features: {missing}")
    numeric = orders.loc[:, FEATURE_COLUMNS].apply(pd.to_numeric, errors="raise")
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    values = imputer.fit_transform(numeric)
    features = pd.DataFrame(values, columns=FEATURE_COLUMNS, index=orders.index)
    if features.shape != (len(orders), len(FEATURE_COLUMNS)):
        raise AssertionError("Imputation changed the required feature shape")
    if features.isna().any().any():
        raise AssertionError("Missing values remain after combined-data imputation")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise AssertionError("Anomaly features contain non-finite values after imputation")
    return features


def z_score_flags(order_values: Iterable[float], threshold: float = 3.0) -> np.ndarray:
    """Flag absolute population z-scores strictly greater than the fixed threshold."""
    values = np.asarray(order_values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("order_value_inr must be a finite one-dimensional array")
    std = float(values.std(ddof=0))
    if std == 0.0:
        return np.zeros(values.size, dtype=bool)
    z = (values - float(values.mean())) / std
    return np.abs(z) > threshold


def iqr_flags(order_values: Iterable[float]) -> np.ndarray:
    """Flag order_value_inr beyond the standard 1.5-IQR fences."""
    values = np.asarray(order_values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("order_value_inr must be a finite one-dimensional array")
    q1, q3 = np.quantile(values, [0.25, 0.75])
    spread = q3 - q1
    return (values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)


def fit_isolation_forest(features: pd.DataFrame) -> tuple[IsolationForest, np.ndarray]:
    """Fit the fixed Isolation Forest configuration and return True for flagged rows."""
    if tuple(features.columns) != FEATURE_COLUMNS:
        raise ValueError(f"Isolation Forest feature order must be {FEATURE_COLUMNS}")
    model = IsolationForest(contamination=0.01, random_state=42)
    predictions = model.fit_predict(features.loc[:, FEATURE_COLUMNS])
    return model, predictions == -1


def load_and_validate_truth(
    truth_path: Path, order_ids: Iterable[object]
) -> set[object]:
    """Load truth labels only for evaluation and require complete order-ID coverage."""
    if not truth_path.is_file():
        raise FileNotFoundError(f"Required anomaly truth file is missing: {truth_path}")
    truth = pd.read_csv(truth_path)
    if list(truth.columns) != [ID_COLUMN]:
        raise ValueError(
            f"anomaly_truth.csv must have exactly one column named {ID_COLUMN!r}"
        )
    if truth[ID_COLUMN].isna().any() or truth[ID_COLUMN].duplicated().any():
        raise ValueError("anomaly_truth.csv has missing or duplicate order IDs")
    truth_ids = set(truth[ID_COLUMN].tolist())
    retained_ids = set(order_ids)
    uncovered = truth_ids.difference(retained_ids)
    if uncovered:
        examples = list(uncovered)[:5]
        raise AssertionError(
            f"{len(uncovered)} truth order_ids are not in retained cleaned orders; "
            f"examples: {examples}"
        )
    if not truth_ids:
        raise AssertionError("anomaly_truth.csv contains no truth IDs")
    return truth_ids


def safe_divide(numerator: int, denominator: int) -> float:
    """Return zero when a metric denominator is zero."""
    return float(numerator / denominator) if denominator else 0.0


def evaluate_flags(
    order_ids: Iterable[object],
    flags: Iterable[bool],
    truth_ids: set[object],
) -> dict[str, int | float]:
    """Evaluate one boolean anomaly vector against truth, with confusion-count checks."""
    ids = list(order_ids)
    flagged = np.asarray(list(flags), dtype=bool)
    if len(ids) != len(flagged) or len(set(ids)) != len(ids):
        raise ValueError("IDs and flags must align, and IDs must be unique")
    truth = np.fromiter((order_id in truth_ids for order_id in ids), dtype=bool, count=len(ids))
    tp = int(np.count_nonzero(flagged & truth))
    fp = int(np.count_nonzero(flagged & ~truth))
    fn = int(np.count_nonzero(~flagged & truth))
    tn = int(np.count_nonzero(~flagged & ~truth))
    flagged_count = int(np.count_nonzero(flagged))
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = safe_divide(2 * precision * recall, precision + recall)
    if flagged_count != tp + fp or len(ids) != tp + fp + fn + tn:
        raise AssertionError("Confusion counts do not reconcile")
    if not np.isclose(precision, safe_divide(tp, flagged_count), rtol=0.0, atol=1e-15):
        raise AssertionError("Precision formula check failed")
    if not np.isclose(recall, safe_divide(tp, len(truth_ids)), rtol=0.0, atol=1e-15):
        raise AssertionError("Recall formula check failed")
    return {
        "flagged": flagged_count,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _markdown_table(results: dict[str, dict[str, int | float]]) -> str:
    columns = ("Method", "Flagged", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1")
    lines = [
        "| " + " | ".join(columns) + " |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, metrics in results.items():
        lines.append(
            "| "
            + " | ".join(
                (
                    method,
                    str(metrics["flagged"]),
                    str(metrics["tp"]),
                    str(metrics["fp"]),
                    str(metrics["fn"]),
                    str(metrics["tn"]),
                    f'{metrics["precision"]:.6f}',
                    f'{metrics["recall"]:.6f}',
                    f'{metrics["f1"]:.6f}',
                )
            )
            + " |"
        )
    return "\n".join(lines)


def append_report(results: dict[str, dict[str, int | float]], row_count: int) -> None:
    """Append Step 3 once, preserving all existing report sections."""
    if not REPORT_PATH.is_file():
        raise FileNotFoundError(f"Required report is missing: {REPORT_PATH}")
    existing = REPORT_PATH.read_text(encoding="utf-8")
    if REPORT_HEADING in existing:
        raise FileExistsError(
            "Step 3 report section already exists; refusing to duplicate or overwrite it."
        )
    section = (
        f"\n\n{REPORT_HEADING}\n\n"
        f"Evaluated {row_count} retained cleaned orders after combining the pre-imputation "
        "train/test splits. The five required numeric features were median-imputed once "
        "using the combined data. Truth labels were loaded only after all methods were fit "
        "and used for evaluation. No orders or outlier baskets were removed.\n\n"
        "Z-score flags use |population z| > 3 on order_value_inr; IQR flags use the "
        "standard 1.5-IQR fences; Isolation Forest uses contamination=0.01, "
        "random_state=42, and exactly items, order_value_inr, distance_km, "
        "prep_time_min, rider_load.\n\n"
        + _markdown_table(results)
        + "\n"
    )
    REPORT_PATH.write_text(existing.rstrip() + section, encoding="utf-8")

def run_step3() -> dict[str, dict[str, int | float]]:
    orders = load_clean_orders()
    features = prepare_anomaly_features(orders)

    values = features["order_value_inr"].to_numpy(dtype=float)
    z_flags = z_score_flags(values)
    iqr = iqr_flags(values)
    _, forest_flags = fit_isolation_forest(features)

    # Truth is intentionally read only after every method has produced its flags.
    truth_ids = load_and_validate_truth(DATA_DIR / "anomaly_truth.csv", orders[ID_COLUMN])
    results = {
        "Z-score (|z| > 3)": evaluate_flags(orders[ID_COLUMN], z_flags, truth_ids),
        "IQR (1.5 × IQR)": evaluate_flags(orders[ID_COLUMN], iqr, truth_ids),
        "Isolation Forest": evaluate_flags(orders[ID_COLUMN], forest_flags, truth_ids),
    }

    append_report(results, len(orders))

    print(f"Combined retained orders: {len(orders)}; unique IDs: {orders[ID_COLUMN].nunique()}")
    print(_markdown_table(results))
    print("Validation: PASS (IDs, coverage, finite/imputed features, confusion counts, formulas)")
    print(f"Report updated: {REPORT_PATH}")
    return results


if __name__ == "__main__":
    run_step3()
