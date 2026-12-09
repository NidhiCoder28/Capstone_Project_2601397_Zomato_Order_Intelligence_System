"""Part C Step 4: Isolation Forest contamination sensitivity.

Reuses Step 3 data preparation, feature order, truth alignment, and evaluation
functions. This file does not run when imported by another script.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from partC_anomaly_detection_step3 import (
    DATA_DIR,
    EXPECTED_ORDER_COUNT,
    FEATURE_COLUMNS,
    ID_COLUMN,
    load_and_validate_truth,
    load_clean_orders,
    prepare_anomaly_features,
    evaluate_flags,
)


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "partC_customer_intelligence.md"
PART_A_REPORT_PATH = ROOT / "reports" / "partA_data_audit.md"
CONTAMINATIONS = (0.005, 0.01, 0.02)
EXPECTED_TRUTH_COUNT = 120
REPORT_HEADING = "## Task 4: Anomaly contamination sensitivity"
EXPECTED_STEP3_01 = {
    "flagged": 120,
    "tp": 119,
    "fp": 1,
    "fn": 1,
    "tn": 11839,
}
EXPECTED_STEP3_METRICS = 0.991667


def load_part_a_order_value_skewness(
    report_path: Path = PART_A_REPORT_PATH,
) -> dict[str, float | int]:
    """Read the reported raw/log1p order-value skewness from the Part A audit."""
    if not report_path.is_file():
        raise FileNotFoundError(f"Required Part A report is missing: {report_path}")
    text = report_path.read_text(encoding="utf-8-sig")
    if "### Skewness before and after log1p" not in text:
        raise ValueError("Part A skewness table was not found")
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and cells[0] == "order_value_inr":
            if len(cells) != 4:
                raise ValueError("Part A order_value_inr skewness row has unexpected columns")
            return {
                "before_log1p": float(cells[1]),
                "after_log1p": float(cells[2]),
                "training_rows": int(cells[3].replace(",", "")),
            }
    raise ValueError("Part A order_value_inr skewness row was not found")


def fit_isolation_forest_at_contamination(
    features: pd.DataFrame, contamination: float
) -> np.ndarray:
    """Fit the unchanged Step 3 Isolation Forest with one requested contamination."""
    if tuple(features.columns) != FEATURE_COLUMNS:
        raise ValueError(f"Feature order must match Step 3: {FEATURE_COLUMNS}")
    if contamination not in CONTAMINATIONS:
        raise ValueError(f"Unsupported sensitivity value: {contamination}")
    model = IsolationForest(contamination=contamination, random_state=42)
    return model.fit_predict(features.loc[:, FEATURE_COLUMNS]) == -1


def validate_metrics(
    metrics: dict[str, int | float], order_count: int, truth_count: int
) -> None:
    """Check confusion totals and precision, recall, and F1 formulas."""
    tp, fp = int(metrics["tp"]), int(metrics["fp"])
    fn, tn = int(metrics["fn"]), int(metrics["tn"])
    if int(metrics["flagged"]) != tp + fp:
        raise AssertionError("Flagged count does not equal TP + FP")
    if tp + fp + fn + tn != order_count:
        raise AssertionError("Confusion counts do not equal the retained order count")
    if tp + fn != truth_count:
        raise AssertionError("Positive confusion counts do not equal truth count")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    for name, expected in (("precision", precision), ("recall", recall), ("f1", f1)):
        actual = float(metrics[name])
        if not np.isfinite(actual) or not np.isclose(actual, expected, rtol=0.0, atol=1e-12):
            raise AssertionError(f"{name} formula check failed")


def _format_results(results: dict[str, dict[str, int | float]]) -> str:
    header = "| Contamination | Flagged | TP | FP | FN | TN | Precision | Recall | F1 |"
    separator = "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    rows = [header, separator]
    for contamination, metrics in results.items():
        rows.append(
            f'| {contamination} | {metrics["flagged"]} | {metrics["tp"]} | '
            f'{metrics["fp"]} | {metrics["fn"]} | {metrics["tn"]} | '
            f'{metrics["precision"]:.6f} | {metrics["recall"]:.6f} | {metrics["f1"]:.6f} |'
        )
    return "\n".join(rows)


def _distribution_evidence(
    values: np.ndarray, truth_mask: np.ndarray
) -> dict[str, float]:
    """Summarize full-data versus normal-only value moments after all model fits."""
    normal = values[~truth_mask]
    anomalies = values[truth_mask]
    return {
        "all_mean": float(values.mean()),
        "all_std": float(values.std(ddof=0)),
        "all_median": float(np.median(values)),
        "normal_mean": float(normal.mean()),
        "normal_std": float(normal.std(ddof=0)),
        "normal_max": float(normal.max()),
        "anomaly_min": float(anomalies.min()),
        "anomaly_max": float(anomalies.max()),
        "ranges_overlap": float(
            anomalies.min() <= normal.max() and anomalies.max() >= normal.min()
        ),
    }


def _append_report(
    results: dict[str, dict[str, int | float]],
    skewness: dict[str, float | int],
    evidence: dict[str, float],
    order_count: int,
) -> None:
    """Append Step 4 once, preserving all existing report sections byte-for-byte."""
    if not REPORT_PATH.is_file():
        raise FileNotFoundError(f"Required customer intelligence report is missing: {REPORT_PATH}")
    existing = REPORT_PATH.read_text(encoding="utf-8")
    if REPORT_HEADING in existing:
        raise FileExistsError(
            "Step 4 report section already exists; refusing to duplicate or overwrite it."
        )
    table = _format_results(results)
    evidence_text = (
        "Previously verified Step 3 Z-score F1 remains 1.000000. Part A order_value_inr "
        f"skewness was {skewness['before_log1p']:.6f} before log1p and "
        f"{skewness['after_log1p']:.6f} after log1p (n={skewness['training_rows']:,}). "
        f"On these {order_count:,} cleaned orders, all-order mean/SD were "
        f"{evidence['all_mean']:.3f}/{evidence['all_std']:.3f}, versus normal-only "
        f"mean/SD {evidence['normal_mean']:.3f}/{evidence['normal_std']:.3f}; "
        f"normal maximum was INR {evidence['normal_max']:.2f}, while the lowest "
        f"truth-anomaly value was INR {evidence['anomaly_min']:.2f}. "
        f"Value ranges overlap: {bool(evidence['ranges_overlap'])}. "
        "These are observed synthetic-data diagnostics; final method interpretation is reserved for the user."
    )
    if len(evidence_text.split()) > 120:
        raise AssertionError("Recommendation evidence exceeds the 120-word limit")
    section = (
        f"\n\n{REPORT_HEADING}\n\n"
        f"Reused Step 3 combined-data preparation and retained {order_count:,} orders. "
        "The five Step 3 features and combined median imputation were reused. "
        "Truth IDs were loaded after all three Isolation Forest fits; labels were used "
        "only for evaluation and post-fit distribution evidence. Each fit used "
        "random_state=42 with other Isolation Forest parameters unchanged.\n\n"
        f"{table}\n\n"
        "Step 3 Z-score result retained unchanged: F1=1.000000.\n\n"
        "Evidence for the user's deployment recommendation (not a final recommendation):\n\n"
        f"{evidence_text}\n"
    )
    newline = "\r\n" if "\r\n" in existing else "\n"
    with REPORT_PATH.open("a", encoding="utf-8", newline="") as report:
        report.write(section.replace("\n", newline))


def run_step4() -> dict[str, dict[str, int | float]]:
    orders = load_clean_orders(DATA_DIR)
    if len(orders) != EXPECTED_ORDER_COUNT or orders[ID_COLUMN].nunique() != EXPECTED_ORDER_COUNT:
        raise AssertionError("Expected exactly 11,960 retained orders with unique IDs")
    features = prepare_anomaly_features(orders)
    if tuple(features.columns) != FEATURE_COLUMNS:
        raise AssertionError("Step 3 feature order was not preserved")
    feature_values = features.loc[:, FEATURE_COLUMNS].to_numpy(dtype=float)
    if features.isna().any().any() or not np.isfinite(feature_values).all():
        raise AssertionError("Step 3 preprocessing did not produce finite, complete features")

    # Fit all feature-only models before loading truth labels.
    predictions = {
        contamination: fit_isolation_forest_at_contamination(features, contamination)
        for contamination in CONTAMINATIONS
    }

    truth_ids = load_and_validate_truth(DATA_DIR / "anomaly_truth.csv", orders[ID_COLUMN])
    if len(truth_ids) != EXPECTED_TRUTH_COUNT:
        raise AssertionError(f"Expected {EXPECTED_TRUTH_COUNT} ground-truth anomalies")
    results = {
        str(contamination): evaluate_flags(orders[ID_COLUMN], flags, truth_ids)
        for contamination, flags in predictions.items()
    }
    for metrics in results.values():
        validate_metrics(metrics, len(orders), len(truth_ids))

    baseline = results["0.01"]
    for name, expected in EXPECTED_STEP3_01.items():
        if int(baseline[name]) != expected:
            raise AssertionError(
                f"0.01 failed Step 3 reproduction for {name}: "
                f"expected {expected}, received {baseline[name]}"
            )
    for name in ("precision", "recall", "f1"):
        if not np.isclose(
            float(baseline[name]), EXPECTED_STEP3_METRICS, rtol=0.0, atol=1e-6
        ):
            raise AssertionError(f"0.01 failed Step 3 reproduction for {name}")

    skewness = load_part_a_order_value_skewness()
    truth_mask = np.fromiter(
        (order_id in truth_ids for order_id in orders[ID_COLUMN]),
        dtype=bool,
        count=len(orders),
    )
    values = features["order_value_inr"].to_numpy(dtype=float)
    evidence = _distribution_evidence(values, truth_mask)
    if not all(np.isfinite(value) for value in evidence.values()):
        raise AssertionError("Distribution evidence contains non-finite values")

    _append_report(results, skewness, evidence, len(orders))
    print(_format_results(results))
    print(
        "Part A order_value_inr skewness: "
        f"before log1p={skewness['before_log1p']:.6f}, "
        f"after={skewness['after_log1p']:.6f} "
        f"(training rows={skewness['training_rows']})"
    )
    print(
        "Mean/SD evidence: "
        f"all={evidence['all_mean']:.3f}/{evidence['all_std']:.3f}; "
        f"normal-only={evidence['normal_mean']:.3f}/{evidence['normal_std']:.3f}; "
        f"normal max={evidence['normal_max']:.2f}; anomaly min={evidence['anomaly_min']:.2f}; "
        f"ranges_overlap={bool(evidence['ranges_overlap'])}"
    )
    print("Validation: PASS (IDs, truth count, feature values, formulas, 0.01 Step 3 parity, truth isolation)")
    print(f"Report updated: {REPORT_PATH}")
    return results


if __name__ == "__main__":
    try:
        run_step4()
    except Exception as exc:
        print(f"Validation: FAIL ({exc})")
        raise