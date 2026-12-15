"""Manual Part E6 responsible-AI calculations; no fitting or test-threshold tuning."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlops.monitoring import LOG_FIELD_ALLOWLIST  # noqa: E402
from src.features import RAW_FEATURE_COLUMNS  # noqa: E402

CANCEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
TEST_PATH = ROOT / "data" / "test.csv"
TRAIN_PATH = ROOT / "data" / "train.csv"
ETA_PATH = ROOT / "models" / "eta_pipeline.joblib"
APPROVED_THRESHOLD = 0.12
LOW_MEDIUM_BOUNDARY = 0.12
MEDIUM_HIGH_BOUNDARY = 0.20
FALSE_NEGATIVE_COST_INR = 120
FALSE_POSITIVE_COST_INR = 15
EXPECTED_CANCEL_SHA256 = "d592031f5e6b00c6d6bbc1e13fe55d26fe725795212144f4175c9c52db37ed1c"
EXPECTED_ETA_SHA256 = "cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627"
EXPECTED_TRAIN_SHA256 = "d978abb41d0d52fada4fa8eadde7bc6c518dc391cf766c077ce9de2e666fa504"
EXPECTED_TEST_SHA256 = "b3f2da37dc8922a4b93f6df3cf394449e87d044396dd9d93127a654fac8ef772"
EXPECTED_CITIES = ("Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune")
EXPECTED_OVERALL = {"tn": 1981, "fp": 254, "fn": 102, "tp": 55}
EXPECTED_AP = 0.19578728111694055

CSV_FILES = (
    "restaurants.csv", "customers.csv", "orders.csv", "anomaly_truth.csv",
    "interactions.csv", "tickets.csv",
)
JSON_FILES = ("help_center.json", "golden_set.json")

# Explicit labels and rationale are required for every current schema path.
PRIVACY_CLASSIFICATIONS: dict[tuple[str, str], tuple[str, str]] = {}

def _classify(file_name: str, fields: list[str], classification: str, rationale: str) -> None:
    for field in fields:
        PRIVACY_CLASSIFICATIONS[(file_name, field)] = (classification, rationale)

_classify("restaurants.csv", ["restaurant_id"], "direct identifier", "Stable business-entity key permits linkage to restaurant records.")
_classify("restaurants.csv", ["cuisine", "rating", "avg_prep_min", "price_tier"], "non-identifying", "Business attributes do not identify a person by themselves.")
_classify("customers.csv", ["customer_id"], "direct identifier", "Persistent customer key directly links behavior to a customer profile.")
_classify("customers.csv", ["city", "monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"], "quasi-identifier", "Behavior/location attributes can distinguish or link a customer when combined.")
_classify("orders.csv", ["order_id"], "direct identifier", "Unique order key supports record linkage and can join other datasets.")
_classify("orders.csv", ["customer_id", "restaurant_id"], "direct identifier", "Stable customer or business keys enable cross-record linkage.")
_classify("orders.csv", ["order_ts", "city", "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "delivery_time_min", "cancelled", "refund_issued"], "quasi-identifier", "Order-level context/outcomes can narrow identity when combined with external or linked records.")
_classify("orders.csv", ["weather", "payment_mode", "promo_used"], "non-identifying", "Low-cardinality transaction/context attributes are not identifying in isolation.")
_classify("anomaly_truth.csv", ["order_id"], "direct identifier", "Links anomaly labels directly to an order record.")
_classify("interactions.csv", ["user_id"], "direct identifier", "Persistent user key links multiple preference records to one user.")
_classify("interactions.csv", ["restaurant_id"], "direct identifier", "Stable business-entity key permits linkage to restaurant records.")
_classify("interactions.csv", ["rating"], "quasi-identifier", "A preference value can contribute to linkage when combined with user/restaurant history.")
_classify("tickets.csv", ["ticket_id"], "direct identifier", "Unique support-case key supports linkage to a customer or case history.")
_classify("tickets.csv", ["text"], "quasi-identifier", "Free text can contain identifying details or personal information.")
_classify("tickets.csv", ["category"], "non-identifying", "Broad support category does not identify a person by itself.")
_classify("help_center.json", ["$[].doc_id"], "direct identifier", "Stable document key enables linkage to a policy record, not a person.")
_classify("help_center.json", ["$[].text"], "quasi-identifier", "Free text should be checked for accidentally embedded identifying or personal details.")
_classify("golden_set.json", ["$[].expected_doc_id"], "direct identifier", "Links an evaluation question to a specific policy document.")
_classify("golden_set.json", ["$[].question"], "quasi-identifier", "Free-text questions can contain identifying details when sourced from users.")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def _fmt(value: float | None, digits: int = 6) -> str:
    return "N/A (zero denominator)" if value is None else f"{value:.{digits}f}"


def _counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel().tolist()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _city_fairness(test: pd.DataFrame, probabilities: np.ndarray, threshold: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    truth = test["cancelled"].to_numpy(dtype="int64")
    predicted = (probabilities >= threshold).astype("int64")
    rows: list[dict[str, Any]] = []
    for city in EXPECTED_CITIES:
        mask = test["city"].eq(city).to_numpy()
        if not mask.any():
            raise ValueError(f"Expected city {city!r} has no test orders.")
        counts = _counts(truth[mask], predicted[mask])
        n = int(mask.sum())
        positive = counts["tp"] + counts["fn"]
        negative = counts["tn"] + counts["fp"]
        selected = counts["tp"] + counts["fp"]
        row = {
            "city": city,
            "n": n,
            "actual_positive": positive,
            "actual_negative": negative,
            **counts,
            "selection_rate": _rate(selected, n),
            "tpr": _rate(counts["tp"], positive),
            "fpr": _rate(counts["fp"], negative),
            "precision": _rate(counts["tp"], selected),
        }
        rows.append(row)
    if sum(row["n"] for row in rows) != len(test):
        raise AssertionError("Five-city sample sizes do not sum to the test-set size.")
    total_counts = {key: sum(row[key] for row in rows) for key in ("tn", "fp", "fn", "tp")}
    overall = _counts(truth, predicted)
    if total_counts != overall:
        raise AssertionError(f"City confusion counts do not reconcile: cities={total_counts}, overall={overall}.")

    def spread(key: str) -> float | None:
        values = [row[key] for row in rows]
        if any(value is None for value in values):
            return None
        return float(max(values) - min(values))

    selections = [row["selection_rate"] for row in rows]
    selection_ratio = None
    if all(value is not None for value in selections) and max(selections) > 0:
        selection_ratio = float(min(selections) / max(selections))
    measures = {
        "demographic_parity_difference": spread("selection_rate"),
        "equal_opportunity_difference": spread("tpr"),
        "selection_ratio": selection_ratio,
        "selection_ratio_below_0_80": selection_ratio is not None and selection_ratio < 0.80,
    }
    for row in rows:
        for key in ("selection_rate", "tpr", "fpr", "precision"):
            value = row[key]
            if value is not None and (not math.isfinite(value) or not 0.0 <= value <= 1.0):
                raise AssertionError(f"Invalid {key} for {row['city']}: {value}")
    return rows, measures


def _oversight_bands(test: pd.DataFrame, probabilities: np.ndarray, threshold: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    y = test["cancelled"].to_numpy(dtype="int64")
    band_masks = (
        ("Low risk", probabilities < LOW_MEDIUM_BOUNDARY, "No action"),
        ("Medium risk", (probabilities >= LOW_MEDIUM_BOUNDARY) & (probabilities < MEDIUM_HIGH_BOUNDARY), "Proactive confirmation message"),
        ("High risk", probabilities >= MEDIUM_HIGH_BOUNDARY, "Human support call"),
    )
    rows: list[dict[str, Any]] = []
    n = len(test)
    for name, mask, action in band_masks:
        count = int(mask.sum())
        positive = int(y[mask].sum())
        negative = count - positive
        current_binary_prediction = probabilities[mask] >= threshold
        fn = int(((y[mask] == 1) & ~current_binary_prediction).sum())
        fp = int(((y[mask] == 0) & current_binary_prediction).sum())
        classification_cost = fn * FALSE_NEGATIVE_COST_INR + fp * FALSE_POSITIVE_COST_INR
        rows.append({
            "band": name,
            "n": count,
            "expected_per_1000": count / n * 1000.0,
            "cancelled": positive,
            "not_cancelled": negative,
            "cancellation_rate": _rate(positive, count),
            "action": action,
            "current_binary_fn": fn,
            "current_binary_fp": fp,
            "current_binary_error_cost_inr": classification_cost,
            "current_binary_error_cost_per_1000_inr": classification_cost / n * 1000.0,
            "intervention_cost": "Not measured; no operational cost/effectiveness assumed",
        })
    if sum(row["n"] for row in rows) != n:
        raise AssertionError("Oversight bands do not exhaustively partition the test set.")
    raw_volume_sum = sum(row["expected_per_1000"] for row in rows)
    if not math.isclose(raw_volume_sum, 1000.0, rel_tol=0.0, abs_tol=1e-10):
        raise AssertionError(f"Expected band volumes do not sum to 1000 before rounding: {raw_volume_sum}.")
    overall_counts = _counts(y, (probabilities >= threshold).astype("int64"))
    allocated_error_cost = sum(row["current_binary_error_cost_inr"] for row in rows)
    expected_error_cost = overall_counts["fn"] * FALSE_NEGATIVE_COST_INR + overall_counts["fp"] * FALSE_POSITIVE_COST_INR
    if allocated_error_cost != expected_error_cost:
        raise AssertionError("Band-level classification error costs do not reconcile with the deployed binary policy.")
    evidence = {
        "low_medium_boundary": LOW_MEDIUM_BOUNDARY,
        "medium_high_boundary": MEDIUM_HIGH_BOUNDARY,
        "lower_boundary_evidence": "0.12 is the saved training-OOF minimum-cost threshold (INR 6043.582776 per 1000).",
        "upper_boundary_evidence": "0.20 is an evaluated training-OOF sweep candidate: FN=486, FP=356, cost=INR 6653.428094/1000, versus 0.12 FN=355, FP=1015, cost=INR 6043.582776/1000.",
        "existing_binary_policy_cost_per_1000_inr": expected_error_cost / n * 1000.0,
        "operational_costs_known": False,
        "test_labels_used_to_choose_boundaries": False,
    }
    return rows, evidence


def _json_key_paths(value: Any, path: str = "$") -> set[str]:
    paths: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            paths.add(child_path)
            paths.update(_json_key_paths(child, child_path))
    elif isinstance(value, list):
        for child in value:
            paths.update(_json_key_paths(child, path + "[]"))
    return paths


def privacy_schema_table() -> tuple[list[dict[str, str]], int]:
    rows: list[dict[str, str]] = []
    observed_keys: set[tuple[str, str]] = set()
    data_dir = ROOT / "data"
    for file_name in CSV_FILES:
        path = data_dir / file_name
        columns = list(pd.read_csv(path, nrows=0).columns)
        for column in columns:
            key = (file_name, column)
            if key not in PRIVACY_CLASSIFICATIONS:
                raise ValueError(f"Privacy classification is missing for actual schema field {key}.")
            classification, rationale = PRIVACY_CLASSIFICATIONS[key]
            observed_keys.add(key)
            rows.append({"file": file_name, "field": column, "classification": classification, "rationale": rationale})
    for file_name in JSON_FILES:
        path = data_dir / file_name
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        for field in sorted(_json_key_paths(obj)):
            key = (file_name, field)
            if key not in PRIVACY_CLASSIFICATIONS:
                raise ValueError(f"Privacy classification is missing for actual JSON path {key}.")
            classification, rationale = PRIVACY_CLASSIFICATIONS[key]
            observed_keys.add(key)
            rows.append({"file": file_name, "field": field, "classification": classification, "rationale": rationale})
    extra = set(PRIVACY_CLASSIFICATIONS).difference(observed_keys)
    if extra:
        raise ValueError(f"Privacy classification contains paths absent from actual schemas: {sorted(extra)}")
    return rows, len(observed_keys)


def _print_fairness(rows: list[dict[str, Any]], measures: dict[str, Any]) -> None:
    print("City fairness at saved threshold 0.12 (rates calculated unrounded):")
    print("| City | n | Actual + | Actual - | TP | FP | TN | FN | Selection rate | TPR | FPR | Precision |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        print(
            f"| {row['city']} | {row['n']} | {row['actual_positive']} | {row['actual_negative']} | "
            f"{row['tp']} | {row['fp']} | {row['tn']} | {row['fn']} | "
            f"{_fmt(row['selection_rate'])} | {_fmt(row['tpr'])} | {_fmt(row['fpr'])} | {_fmt(row['precision'])} |"
        )
    print("Fairness measures:")
    print(f"- Demographic parity difference: {_fmt(measures['demographic_parity_difference'])}")
    print(f"- Equal-opportunity difference: {_fmt(measures['equal_opportunity_difference'])}")
    print(f"- Selection ratio: {_fmt(measures['selection_ratio'])}; below 0.80 flag={measures['selection_ratio_below_0_80']}")
    positives = [(row["city"], row["actual_positive"]) for row in rows]
    print("- Actual positive counts by city: " + ", ".join(f"{city}={count}" for city, count in positives))
    selected = [row for row in rows if row["selection_rate"] is not None]
    if selected:
        lo = min(selected, key=lambda row: row["selection_rate"])
        hi = max(selected, key=lambda row: row["selection_rate"])
        print(f"- Selection-rate spread: {lo['city']}={lo['selection_rate']:.6f} to {hi['city']}={hi['selection_rate']:.6f}.")
    tpr_rows = [row for row in rows if row["tpr"] is not None]
    if tpr_rows:
        lo_tpr = min(tpr_rows, key=lambda row: row["tpr"])
        hi_tpr = max(tpr_rows, key=lambda row: row["tpr"])
        print(f"- TPR spread: {lo_tpr['city']}={lo_tpr['tpr']:.6f} to {hi_tpr['city']}={hi_tpr['tpr']:.6f}.")
    print("Interpretation: these descriptive group rates do not establish or rule out discrimination; small positive counts make city TPR estimates uncertain.")
    print("Mitigation proposal for approval: use only non-punitive, consistently available human-reviewed outreach, and monitor city error rates before considering model or policy changes; trade-off is added support workload and no guarantee of equalized outcomes.")


def _print_bands(rows: list[dict[str, Any]], evidence: dict[str, Any]) -> None:
    print("\nProposed oversight bands (review only; deployed binary threshold remains 0.12):")
    print("- Low: p < 0.12; Medium: 0.12 <= p < 0.20; High: p >= 0.20.")
    print(f"- Boundary evidence: {evidence['lower_boundary_evidence']} {evidence['upper_boundary_evidence']}")
    print("| Band | n | Expected / 1000 | Cancelled | Not cancelled | Cancellation rate | Action | Existing binary FN | Existing binary FP | Error-cost contribution (INR) | Error cost / 1000 (INR) | Operational cost |")
    print("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|")
    for row in rows:
        print(
            f"| {row['band']} | {row['n']} | {row['expected_per_1000']:.6f} | {row['cancelled']} | {row['not_cancelled']} | "
            f"{_fmt(row['cancellation_rate'])} | {row['action']} | {row['current_binary_fn']} | {row['current_binary_fp']} | "
            f"{row['current_binary_error_cost_inr']} | {row['current_binary_error_cost_per_1000_inr']:.6f} | Not measured |"
        )
    print(f"Existing binary policy observed classification cost: INR {evidence['existing_binary_policy_cost_per_1000_inr']:.6f} / 1,000; this is not an intervention-cost estimate.")
    print("Operational costs, intervention effectiveness, savings and ROI are unknown and are not inferred.")


def _print_privacy(rows: list[dict[str, str]]) -> None:
    print("\nPrivacy classification (schema only; no record values printed):")
    print("| File | Column / JSON path | Classification | Rationale |")
    print("|---|---|---|---|")
    for row in rows:
        print(f"| {row['file']} | {row['field']} | {row['classification']} | {row['rationale']} |")
    print("Pseudonymisation replaces direct identifiers with linkable tokens; anonymisation irreversibly removes linkage so individuals are no longer reasonably identifiable.")
    print("Privacy policy wording proposed for approval: Store no customer or order identifiers in prediction logs. Keep only the E4 allow-listed timestamp, model version, endpoint, prediction, confidence and latency fields; this reduces linkage/re-identification risk but limits per-order debugging and traceability.")


def run() -> None:
    state_path = ROOT / "PROJECT_STATE.md"
    state_text = state_path.read_text(encoding="utf-8-sig")
    if "Part E E5 — Drift Detection (PASS)" not in state_text:
        raise ValueError("PROJECT_STATE.md does not record E1–E5 closure.")
    paths = (TRAIN_PATH, TEST_PATH, CANCEL_PATH, THRESHOLD_PATH, ETA_PATH)
    before_hashes = {str(path): sha256_file(path) for path in paths}
    expected_hashes = {
        str(TRAIN_PATH): EXPECTED_TRAIN_SHA256,
        str(TEST_PATH): EXPECTED_TEST_SHA256,
        str(CANCEL_PATH): EXPECTED_CANCEL_SHA256,
        str(ETA_PATH): EXPECTED_ETA_SHA256,
    }
    for path, expected in expected_hashes.items():
        if before_hashes[path] != expected:
            raise ValueError(f"Verified artifact identity mismatch for {path}: {before_hashes[path]}.")

    threshold_record = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    threshold = float(threshold_record["threshold"])
    if threshold != APPROVED_THRESHOLD or threshold_record.get("selected_model") != "Logistic regression (default)":
        raise ValueError("Saved cancellation model/threshold does not match verified Part B Stage 2 evidence.")
    if int(threshold_record.get("false_negative_cost_inr", -1)) != FALSE_NEGATIVE_COST_INR or int(threshold_record.get("false_positive_cost_inr", -1)) != FALSE_POSITIVE_COST_INR:
        raise ValueError("Saved Stage 2 cost assumptions do not match the verified FN=120 / FP=15 INR rule.")
    oof_cost = float(threshold_record["training_oof_cost_inr_per_1000"])
    if not math.isclose(oof_cost, 6043.582775919733, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"Saved training OOF threshold cost disagrees with Part B evidence: {oof_cost}.")
    grid = threshold_record.get("threshold_grid", {})
    if grid != {"start": 0.05, "stop": 0.95, "step": 0.01, "count": 91}:
        raise ValueError(f"Unexpected saved threshold sweep definition: {grid}.")

    test = pd.read_csv(TEST_PATH)
    required = set(RAW_FEATURE_COLUMNS) | {"order_id", "cancelled", "city"}
    missing = required.difference(test.columns)
    if missing:
        raise ValueError(f"Held-out test data missing columns: {sorted(missing)}")
    if len(test) != 2392 or test["order_id"].isna().any() or test["order_id"].duplicated().any():
        raise ValueError("Held-out test order identity/row-count validation failed.")
    if set(test["city"].dropna().unique()) != set(EXPECTED_CITIES):
        raise ValueError("The held-out test data does not contain exactly the five expected cities.")
    if test["cancelled"].isna().any() or not set(test["cancelled"].unique()).issubset({0, 1}):
        raise ValueError("Held-out labels must be complete binary values.")

    # No complete validated per-order probability artifact exists; load once and predict once.
    pipeline = joblib.load(CANCEL_PATH)
    estimator = pipeline.named_steps["model"]
    classes = list(estimator.classes_)
    if 1 not in classes:
        raise ValueError("Selected cancellation pipeline has no positive class 1.")
    positive_index = classes.index(1)
    probabilities_matrix = pipeline.predict_proba(test.loc[:, list(RAW_FEATURE_COLUMNS)])
    if probabilities_matrix.shape != (len(test), len(classes)):
        raise ValueError(f"Unexpected prediction shape: {probabilities_matrix.shape}.")
    probabilities = np.asarray(probabilities_matrix[:, positive_index], dtype="float64")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Saved pipeline returned invalid cancellation probabilities.")

    truth = test["cancelled"].to_numpy(dtype="int64")
    predicted = (probabilities >= threshold).astype("int64")
    overall_counts = _counts(truth, predicted)
    if overall_counts != EXPECTED_OVERALL:
        raise AssertionError(f"Overall confusion counts differ from verified Part B: {overall_counts}.")
    ap = float(average_precision_score(truth, probabilities))
    if not math.isclose(ap, EXPECTED_AP, rel_tol=0.0, abs_tol=1e-9):
        raise AssertionError(f"Overall average precision differs from verified Part B: {ap}.")
    overall_precision = _rate(overall_counts["tp"], overall_counts["tp"] + overall_counts["fp"])
    overall_recall = _rate(overall_counts["tp"], overall_counts["tp"] + overall_counts["fn"])
    overall_accuracy = (overall_counts["tp"] + overall_counts["tn"]) / len(test)
    binary_cost = overall_counts["fn"] * FALSE_NEGATIVE_COST_INR + overall_counts["fp"] * FALSE_POSITIVE_COST_INR
    city_rows, fairness = _city_fairness(test, probabilities, threshold)
    band_rows, band_evidence = _oversight_bands(test, probabilities, threshold)

    privacy_rows, privacy_count = privacy_schema_table()
    if privacy_count != len(PRIVACY_CLASSIFICATIONS):
        raise AssertionError("Privacy schema coverage did not include every actual field/key path.")
    forbidden_log_fields = {"order_id", "customer_id", "restaurant_id", "user_id", "ticket_id"}
    if forbidden_log_fields.intersection(LOG_FIELD_ALLOWLIST):
        raise AssertionError("E4 logging allow-list contains a customer/order identifier.")

    after_hashes = {str(path): sha256_file(path) for path in paths}
    if before_hashes != after_hashes:
        raise AssertionError("A saved model, threshold, or source dataset changed during E6.")

    expected_privacy_rows = 38
    if privacy_count != expected_privacy_rows:
        raise AssertionError(f"Expected 38 schema paths across the eight files; found {privacy_count}.")
    source_checks = {
        "saved threshold equals Stage 2 0.12": threshold == APPROVED_THRESHOLD,
        "overall confusion matches Part B": overall_counts == EXPECTED_OVERALL,
        "overall AP matches Part B": math.isclose(ap, EXPECTED_AP, rel_tol=0.0, abs_tol=1e-9),
        "five-city fairness rows reconcile": sum(row["n"] for row in city_rows) == len(test),
        "complete privacy schema coverage": privacy_count == expected_privacy_rows,
        "E4 logging excludes customer/order IDs": not forbidden_log_fields.intersection(LOG_FIELD_ALLOWLIST),
        "three oversight bands partition test": sum(row["n"] for row in band_rows) == len(test),
        "band expected volumes sum to 1000": math.isclose(sum(row["expected_per_1000"] for row in band_rows), 1000.0, rel_tol=0.0, abs_tol=1e-10),
        "saved model/threshold/data unchanged": before_hashes == after_hashes,
    }

    print("E1-E5 closure: PASS (PROJECT_STATE records E1-E5 complete).")
    print(f"Model: Logistic regression (default); artifact SHA-256={before_hashes[str(CANCEL_PATH)]}")
    print(f"ETA artifact SHA-256={before_hashes[str(ETA_PATH)]}; Part B card evidence: Lasso alpha=0.021544346900318846, baseline RMSE=14.534280865, final RMSE=5.967334423, MAE=4.556, R2=0.8314, RMSE reduction=58.943036%.")
    print("ETA city and distance-band metrics will be copied from verified Part B tables into the model card; no ETA model is loaded.")
    print("No validated complete test-probability artifact was found in the targeted model inventory; one saved cancellation pipeline inference pass is used for all E6 metrics.")
    print(f"Saved threshold={threshold:.2f}; cost rule FN=INR {FALSE_NEGATIVE_COST_INR}, FP=INR {FALSE_POSITIVE_COST_INR}; threshold chosen from training OOF probabilities, not test labels.")
    print(f"Overall test: n={len(test)}, positives={int(truth.sum())}, negatives={int(len(test)-truth.sum())}, AP={ap:.12f}, TP={overall_counts['tp']}, FP={overall_counts['fp']}, TN={overall_counts['tn']}, FN={overall_counts['fn']}, precision={overall_precision:.6f}, recall={overall_recall:.6f}, accuracy={overall_accuracy:.6f}.")
    print(f"Existing binary classification cost={binary_cost} INR total; {binary_cost/len(test)*1000.0:.6f} INR / 1,000 orders (not the cost of the three-band intervention proposal).")
    _print_fairness(city_rows, fairness)
    _print_privacy(privacy_rows)
    _print_bands(band_rows, band_evidence)
    print("\nProposed policy decision: keep E4 logging free of customer/order IDs; approval requested for the exact privacy wording above.")
    print("Documentation readiness: ETA card evidence is reused; cancellation city metrics and proposed oversight volumes are now available for the two model cards and decision/risk register. Draft/final documentation is deferred until the requested policy approvals.")
    print("Computational checks:")
    for name, passed in source_checks.items():
        print(f"- {'PASS' if passed else 'FAIL'}: {name}")
    if not all(source_checks.values()):
        raise AssertionError("One or more E6 computational checks failed.")
    print("Computational E6 validation: PASS; fairness interpretation, mitigation, privacy wording, and oversight bands require user approval before documentation finalization.")


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        print(f"Computational E6 validation: FAIL ({type(exc).__name__}: {exc})", flush=True)
        raise SystemExit(1) from exc


