"""Part E E3: independent release gates over the existing fitted pipelines.

The 5% minority-share threshold is configurable because it is a general
screening default and may need to be relaxed for naturally rare events; the
binary-label and both-class requirements remain mandatory.

Run from the repository root. This module loads saved artifacts only: it does
not fit models, refit preprocessing, or recompute saved restaurant frequencies.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import RAW_FEATURE_COLUMNS  # noqa: E402

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
ETA_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"

TARGET_ETA = "delivery_time_min"
TARGET_CANCEL = "cancelled"
EXPECTED_RAW_FEATURE_COUNT = len(RAW_FEATURE_COLUMNS)  # established source schema: 9
EXPECTED_TRANSFORMED_FEATURE_COUNT = 29  # verified Stage 2 dense training shape
DEFAULT_MINORITY_SHARE = 0.05

# Historical Part B values are rounded as published in the verified report/table.
HISTORICAL_ETA_BASELINE_RMSE = 14.534
HISTORICAL_ETA_TEST_RMSE = 5.967
HISTORICAL_CANCEL_TEST_AP = 0.195787
HISTORICAL_ETA_TOLERANCE = 0.00051
HISTORICAL_AP_TOLERANCE = 0.000001


@dataclass
class Check:
    name: str
    passed: bool
    actual: Any
    required: Any
    reason: str


@dataclass
class Gate:
    name: str
    checks: list[Check]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(item.passed for item in self.checks)


@dataclass
class Predictions:
    eta: Any = None
    cancel_probability: Any = None
    cancel_probability_matrix: Any = None
    cancel_class_index: int | None = None


def _check(name: str, passed: bool, actual: Any, required: Any, reason: str) -> Check:
    return Check(name=name, passed=bool(passed), actual=actual, required=required, reason=reason)


def _dense_matrix(value: Any) -> np.ndarray:
    if hasattr(value, "toarray"):
        value = value.toarray()
    return np.asarray(value)


def _all_finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(np.asarray(value)).all())
    except (TypeError, ValueError):
        return False


def _is_binary_labels(values: pd.Series) -> tuple[bool, np.ndarray]:
    numeric = pd.to_numeric(values, errors="coerce")
    array = numeric.to_numpy(dtype=float)
    valid = (
        array.size > 0
        and np.isfinite(array).all()
        and np.isin(array, [0.0, 1.0]).all()
        and set(np.unique(array).tolist()) == {0.0, 1.0}
    )
    return bool(valid), array


def _transformed_training_matrix(
    pipeline: Any, raw_features: pd.DataFrame
) -> tuple[np.ndarray, list[str], int | None]:
    if not hasattr(pipeline, "named_steps"):
        raise TypeError("Saved artifact is not a fitted sklearn Pipeline.")
    if "model" not in pipeline.named_steps or "preprocess" not in pipeline.named_steps:
        raise KeyError("Saved pipeline lacks the established preprocess/model steps.")
    transformed = pipeline[:-1].transform(raw_features)
    matrix = _dense_matrix(transformed)
    names = [str(value) for value in pipeline.named_steps["preprocess"].get_feature_names_out()]
    model_width = getattr(pipeline.named_steps["model"], "n_features_in_", None)
    return matrix, names, int(model_width) if model_width is not None else None


def data_quality_gate(
    training: pd.DataFrame,
    eta_pipeline: Any,
    cancel_pipeline: Any,
    min_minority_share: float,
    *,
    simulate_failure: bool = False,
) -> Gate:
    checks: list[Check] = []
    gate_data = training.copy(deep=True)
    if simulate_failure:
        if "items" not in gate_data.columns or not pd.api.types.is_numeric_dtype(gate_data["items"]):
            checks.append(_check(
                "simulation.constant_numeric_feature",
                False,
                "items is absent or not numeric",
                "one numeric RAW_FEATURE_COLUMNS field set constant in memory",
                "Could not create the requested in-memory constant-feature demonstration.",
            ))
        else:
            original_unique_items = int(gate_data["items"].nunique(dropna=False))
            if original_unique_items < 2:
                checks.append(_check(
                    "simulation.constant_numeric_feature",
                    False,
                    {"original_items_unique": original_unique_items},
                    "a varying numeric raw feature made constant in memory",
                    "The selected items feature was already constant; no genuine change could be simulated.",
                ))
            else:
                gate_data.loc[:, "items"] = 1
                checks.append(_check(
                    "simulation.constant_numeric_feature",
                    True,
                    {
                        "feature": "items",
                        "original_unique_values": original_unique_items,
                        "simulated_value": 1,
                    },
                    "original CSV and saved artifacts unchanged",
                    "The deliberate failure is limited to the data-quality input copy.",
                ))

    available = [name for name in RAW_FEATURE_COLUMNS if name in gate_data.columns]
    missing_features = [name for name in RAW_FEATURE_COLUMNS if name not in gate_data.columns]
    checks.append(_check(
        "data.raw_feature_schema",
        not missing_features and len(available) == EXPECTED_RAW_FEATURE_COUNT,
        {"actual_count": len(available), "missing": missing_features},
        {"expected_count": EXPECTED_RAW_FEATURE_COUNT, "source": "src.features.RAW_FEATURE_COLUMNS"},
        "Raw model inputs match the established allow-list; IDs, targets, and excluded outcome/leakage columns are omitted."
        if not missing_features and len(available) == EXPECTED_RAW_FEATURE_COUNT
        else "Required established raw model feature columns are missing or the schema width differs.",
    ))

    target_present = TARGET_CANCEL in gate_data.columns
    labels_valid = False
    y_train = np.array([], dtype=float)
    if target_present:
        labels_valid, y_train = _is_binary_labels(gate_data[TARGET_CANCEL])
    checks.append(_check(
        "data.cancelled_target",
        target_present and labels_valid,
        (
            {"rows": int(len(y_train)), "classes": sorted(np.unique(y_train).tolist())}
            if target_present and y_train.size
            else "missing or empty"
        ),
        "nonmissing binary labels with both classes {0, 1}",
        "Cancellation target is valid and contains both classes."
        if target_present and labels_valid
        else "Cancellation target is missing, invalid, empty, or lacks one binary class.",
    ))

    minority_share = None
    if target_present and labels_valid:
        counts = np.bincount(y_train.astype(int), minlength=2)
        minority_share = float(counts.min() / counts.sum()) if counts.sum() else None
    checks.append(_check(
        "data.minority_class_share",
        minority_share is not None and minority_share >= min_minority_share,
        minority_share,
        f">= {min_minority_share:.6f}",
        "Minority share meets the configured floor."
        if minority_share is not None and minority_share >= min_minority_share
        else "Minority share is below the configured floor or cannot be calculated.",
    ))

    if len(gate_data) == 0:
        checks.append(_check(
            "data.nonempty_training_set", False, 0, "> 0",
            "Training data is empty; preprocessing cannot be assessed.",
        ))
        return Gate("Data-quality", checks)

    if missing_features:
        for label in ("ETA", "cancellation"):
            checks.append(_check(
                f"data.{label.lower()}_preprocessing",
                False,
                {"missing_raw_features": missing_features},
                f"{EXPECTED_TRANSFORMED_FEATURE_COUNT} established transformed features",
                "Cannot apply the saved fitted preprocessing because raw model features are missing.",
            ))
        return Gate("Data-quality", checks)

    raw_x = gate_data.loc[:, list(RAW_FEATURE_COLUMNS)].copy()
    for label, pipeline in (("ETA", eta_pipeline), ("cancellation", cancel_pipeline)):
        try:
            matrix, feature_names, saved_model_width = _transformed_training_matrix(pipeline, raw_x)
            shape_ok = matrix.ndim == 2
            actual_width = int(matrix.shape[1]) if shape_ok else None
            name_width = len(feature_names)
            count_ok = (
                shape_ok
                and actual_width == EXPECTED_TRANSFORMED_FEATURE_COUNT
                and actual_width == saved_model_width
                and name_width == actual_width
            )
            checks.append(_check(
                f"data.{label.lower()}_feature_count",
                count_ok,
                {
                    "shape": list(matrix.shape),
                    "feature_names": name_width,
                    "saved_model_n_features_in": saved_model_width,
                },
                {
                    "transformed_count": EXPECTED_TRANSFORMED_FEATURE_COUNT,
                    "source": "verified Stage 2 dense shape and fitted model schema",
                },
                "Transformed feature width matches the fitted model and established training schema."
                if count_ok
                else "Transformed feature count disagrees with the established schema or saved model.",
            ))

            no_nan = shape_ok and not np.isnan(matrix).any()
            checks.append(_check(
                f"data.{label.lower()}_post_imputation_missing",
                no_nan,
                {"nan_count": int(np.isnan(matrix).sum()) if shape_ok else "malformed matrix"},
                "0 missing values after saved fitted preprocessing",
                "Saved preprocessing produced no missing model inputs."
                if no_nan
                else "Missing values remain after the saved preprocessing pipeline.",
            ))

            all_finite = shape_ok and np.isfinite(matrix).all()
            checks.append(_check(
                f"data.{label.lower()}_post_imputation_finite",
                all_finite,
                bool(all_finite),
                "all transformed model inputs finite",
                "Transformed model inputs are finite."
                if all_finite
                else "Transformed model inputs contain nonfinite values or have malformed shape.",
            ))

            if shape_ok and matrix.shape[0] > 0 and matrix.shape[1] > 0:
                constant_mask = np.all(matrix == matrix[0:1, :], axis=0)
                constant_names = [
                    feature_names[index] if index < len(feature_names) else f"feature_{index}"
                    for index in np.flatnonzero(constant_mask).tolist()
                ]
            else:
                constant_names = ["unable_to_assess"]
            checks.append(_check(
                f"data.{label.lower()}_constant_features",
                constant_names == [],
                constant_names,
                "no constant transformed model-input features",
                "No constant model-input features were found."
                if not constant_names
                else "Constant model-input feature(s) detected: " + ", ".join(constant_names),
            ))
        except Exception as exc:
            checks.append(_check(
                f"data.{label.lower()}_preprocessing",
                False,
                f"{type(exc).__name__}: {exc}",
                "saved fitted preprocessing transforms training features",
                "Saved preprocessing could not transform the established training inputs.",
            ))

    return Gate("Data-quality", checks)


def model_gate(
    training: pd.DataFrame,
    test: pd.DataFrame,
    eta_pipeline: Any,
    cancel_pipeline: Any,
    threshold: float,
) -> tuple[Gate, Predictions, dict[str, float | None]]:
    checks: list[Check] = []
    predictions = Predictions()
    metrics: dict[str, float | None] = {
        "eta_baseline_rmse": None,
        "eta_rmse": None,
        "cancel_test_positive_rate": None,
        "cancel_average_precision": None,
    }

    test_rows = len(test)
    checks.append(_check(
        "model.test_set_nonempty",
        test_rows > 0,
        test_rows,
        "> 0 held-out rows from data/test.csv",
        "Held-out test data is nonempty." if test_rows else "Held-out test data is empty.",
    ))

    missing_raw = [name for name in RAW_FEATURE_COLUMNS if name not in test.columns]
    if missing_raw:
        checks.append(_check(
            "model.test_feature_schema", False, missing_raw,
            list(RAW_FEATURE_COLUMNS),
            "Held-out test set is missing established raw model features.",
        ))
        return Gate("Model", checks), predictions, metrics

    x_test = test.loc[:, list(RAW_FEATURE_COLUMNS)].copy()

    eta_valid = False
    y_eta = np.array([], dtype=float)
    if TARGET_ETA in test.columns and TARGET_ETA in training.columns:
        y_eta = pd.to_numeric(test[TARGET_ETA], errors="coerce").to_numpy(dtype=float)
        train_eta = pd.to_numeric(training[TARGET_ETA], errors="coerce").to_numpy(dtype=float)
        eta_valid = (
            y_eta.size == test_rows
            and train_eta.size > 0
            and np.isfinite(y_eta).all()
            and np.isfinite(train_eta).all()
        )
    if not eta_valid:
        checks.append(_check(
            "model.eta_targets",
            False,
            {"test_target": TARGET_ETA in test.columns, "training_target": TARGET_ETA in training.columns},
            "finite nonempty ETA train/test targets",
            "ETA target is missing, empty, or nonfinite.",
        ))
    else:
        baseline_rmse = float(np.sqrt(mean_squared_error(
            y_eta, np.full(test_rows, float(np.mean(train_eta)), dtype=float)
        )))
        metrics["eta_baseline_rmse"] = baseline_rmse
        required_eta_rmse = 0.70 * baseline_rmse
        try:
            eta_raw = eta_pipeline.predict(x_test)
            predictions.eta = np.asarray(eta_raw)
            eta_shape_ok = predictions.eta.ndim == 1 and predictions.eta.size == test_rows
            eta_finite = eta_shape_ok and _all_finite(predictions.eta)
            if eta_finite:
                eta_rmse = float(np.sqrt(mean_squared_error(y_eta, predictions.eta.astype(float))))
                metrics["eta_rmse"] = eta_rmse
            else:
                eta_rmse = None
            checks.append(_check(
                "model.eta_rmse",
                eta_rmse is not None and eta_rmse <= required_eta_rmse,
                eta_rmse if eta_rmse is not None else {
                    "shape": list(predictions.eta.shape),
                    "finite": bool(eta_finite),
                },
                f"RMSE <= 0.70 x baseline ({required_eta_rmse:.6f} minutes)",
                "Saved ETA pipeline meets the baseline-relative RMSE gate."
                if eta_rmse is not None and eta_rmse <= required_eta_rmse
                else "ETA predictions are malformed/nonfinite or RMSE exceeds the required limit.",
            ))
        except Exception as exc:
            checks.append(_check(
                "model.eta_rmse", False, f"{type(exc).__name__}: {exc}",
                f"RMSE <= {required_eta_rmse:.6f} minutes",
                "Saved ETA pipeline prediction or metric calculation failed.",
            ))

    cancel_targets_valid = False
    y_cancel = np.array([], dtype=float)
    if TARGET_CANCEL in test.columns:
        y_cancel = pd.to_numeric(test[TARGET_CANCEL], errors="coerce").to_numpy(dtype=float)
        cancel_targets_valid = (
            y_cancel.size == test_rows
            and y_cancel.size > 0
            and np.isfinite(y_cancel).all()
            and np.isin(y_cancel, [0.0, 1.0]).all()
            and set(np.unique(y_cancel).tolist()) == {0.0, 1.0}
        )
    checks.append(_check(
        "model.cancel_test_labels",
        cancel_targets_valid,
        {"rows": int(y_cancel.size), "classes": sorted(np.unique(y_cancel).tolist()) if y_cancel.size else []},
        "finite binary labels with both classes in data/test.csv",
        "Held-out cancellation labels are usable for average precision."
        if cancel_targets_valid
        else "Held-out cancellation labels are missing, invalid, or do not contain both classes.",
    ))

    try:
        probability_matrix = np.asarray(cancel_pipeline.predict_proba(x_test))
        predictions.cancel_probability_matrix = probability_matrix
        model_step = cancel_pipeline.named_steps["model"]
        classes = np.asarray(model_step.classes_)
        class_positions = np.flatnonzero(classes == 1)
        class_index = int(class_positions[0]) if class_positions.size == 1 else None
        predictions.cancel_class_index = class_index

        binary_class_schema = np.array_equal(classes, np.asarray([0, 1]))
        matrix_shape_ok = (
            probability_matrix.ndim == 2
            and probability_matrix.shape[0] == test_rows
            and probability_matrix.shape[1] == 2
            and classes.size == 2
            and class_index is not None
            and binary_class_schema
        )
        checks.append(_check(
            "model.cancel_probability_shape",
            matrix_shape_ok,
            list(probability_matrix.shape),
            f"({test_rows}, {classes.size}) with class 1 present",
            "Probability output matches held-out rows and fitted class schema."
            if matrix_shape_ok
            else "Cancellation probability output is empty or malformed.",
        ))

        probabilities_finite = matrix_shape_ok and _all_finite(probability_matrix)
        checks.append(_check(
            "model.cancel_probabilities_no_nan",
            probabilities_finite,
            {
                "nan_count": int(np.isnan(probability_matrix).sum()) if probability_matrix.ndim == 2 else "malformed",
                "finite": bool(probabilities_finite),
            },
            "no NaN or infinite cancellation probabilities",
            "Cancellation probabilities are finite."
            if probabilities_finite
            else "Cancellation probabilities contain NaN/infinity or malformed output.",
        ))

        if matrix_shape_ok:
            predictions.cancel_probability = probability_matrix[:, class_index]
        if cancel_targets_valid and probabilities_finite and predictions.cancel_probability is not None:
            positive_rate = float(np.mean(y_cancel == 1.0))
            pr_auc = float(average_precision_score(y_cancel.astype(int), predictions.cancel_probability))
            metrics["cancel_test_positive_rate"] = positive_rate
            metrics["cancel_average_precision"] = pr_auc
            minimum_ap = 2.0 * positive_rate
            checks.append(_check(
                "model.cancel_average_precision",
                math.isfinite(pr_auc) and pr_auc >= minimum_ap,
                pr_auc,
                f"average precision >= 2 x test positive rate ({minimum_ap:.6f})",
                "Saved cancellation pipeline meets the held-out PR-AUC gate using average precision."
                if math.isfinite(pr_auc) and pr_auc >= minimum_ap
                else "Held-out average precision is below twice the test positive rate.",
            ))
        else:
            checks.append(_check(
                "model.cancel_average_precision", False, None,
                "average precision >= 2 x test positive rate",
                "Cannot calculate PR-AUC because labels or probabilities are invalid.",
            ))
    except Exception as exc:
        checks.append(_check(
            "model.cancel_probabilities_no_nan", False,
            f"{type(exc).__name__}: {exc}",
            "valid saved predict_proba output",
            "Saved cancellation pipeline prediction failed.",
        ))
        checks.append(_check(
            "model.cancel_average_precision", False, None,
            "average precision >= 2 x test positive rate",
            "Cannot calculate PR-AUC because cancellation prediction failed.",
        ))

    return Gate("Model", checks), predictions, metrics


def output_gate(predictions: Predictions, expected_rows: int, threshold: float) -> Gate:
    checks: list[Check] = []
    threshold_valid = math.isfinite(threshold) and 0.0 <= threshold <= 1.0
    checks.append(_check(
        "output.saved_threshold_valid",
        threshold_valid,
        threshold,
        "finite saved threshold in [0, 1]",
        "Saved cancellation threshold is valid."
        if threshold_valid
        else "Saved cancellation threshold is missing, nonfinite, or outside [0, 1].",
    ))
    eta = None if predictions.eta is None else np.asarray(predictions.eta)
    eta_shape_ok = eta is not None and eta.ndim == 1 and eta.size == expected_rows and eta.size > 0
    checks.append(_check(
        "output.eta_shape",
        eta_shape_ok,
        None if eta is None else list(eta.shape),
        f"nonempty vector with {expected_rows} rows",
        "ETA prediction output has the required shape."
        if eta_shape_ok
        else "ETA prediction output is empty or malformed.",
    ))
    eta_finite = bool(eta_shape_ok and _all_finite(eta))
    checks.append(_check(
        "output.eta_finite",
        eta_finite,
        eta_finite,
        "all ETA predictions finite",
        "ETA predictions are finite." if eta_finite else "ETA predictions contain nonfinite values.",
    ))
    eta_positive = bool(eta_finite and np.all(eta.astype(float) > 0.0))
    checks.append(_check(
        "output.eta_strictly_positive",
        eta_positive,
        float(np.min(eta.astype(float))) if eta_finite else None,
        "> 0 minutes for every prediction",
        "Every ETA prediction is strictly positive."
        if eta_positive
        else "At least one ETA prediction is not strictly positive.",
    ))

    probability_matrix = (
        None
        if predictions.cancel_probability_matrix is None
        else np.asarray(predictions.cancel_probability_matrix)
    )
    probs_shape_ok = (
        probability_matrix is not None
        and probability_matrix.ndim == 2
        and probability_matrix.shape[0] == expected_rows
        and probability_matrix.shape[1] == 2
        and expected_rows > 0
        and predictions.cancel_class_index is not None
        and 0 <= predictions.cancel_class_index < probability_matrix.shape[1]
    )
    checks.append(_check(
        "output.cancel_probability_shape",
        probs_shape_ok,
        None if probability_matrix is None else list(probability_matrix.shape),
        f"nonempty probability matrix with {expected_rows} rows and binary classes",
        "Cancellation probability output has the required shape."
        if probs_shape_ok
        else "Cancellation probability output is empty or malformed.",
    ))
    probs_finite = bool(probs_shape_ok and _all_finite(probability_matrix))
    checks.append(_check(
        "output.cancel_probability_finite",
        probs_finite,
        probs_finite,
        "all probabilities finite",
        "Cancellation probabilities are finite."
        if probs_finite
        else "Cancellation probabilities contain NaN/infinity.",
    ))

    if probs_finite and threshold_valid:
        selected = probability_matrix[:, predictions.cancel_class_index]
        labels = (selected >= threshold).astype(int)
        labels_binary = labels.size == expected_rows and set(np.unique(labels).tolist()).issubset({0, 1})
        checks.append(_check(
            "output.cancel_labels_binary",
            labels_binary,
            {
                "rows": int(labels.size),
                "classes": sorted(np.unique(labels).tolist()),
                "threshold": threshold,
            },
            "labels are only 0 or 1 from saved threshold",
            "Cancellation labels are binary and use the saved deployment threshold."
            if labels_binary
            else "Cancellation labels are empty, malformed, or outside {0, 1}.",
        ))
    else:
        checks.append(_check(
            "output.cancel_labels_binary", False, None,
            "labels are only 0 or 1 from a valid saved threshold",
            "Cannot derive valid cancellation labels from the saved threshold/probabilities.",
        ))
    return Gate("Output", checks)


def _print_gate(gate: Gate) -> None:
    for item in gate.checks:
        state = "PASS" if item.passed else "FAIL"
        actual = json.dumps(item.actual, ensure_ascii=False, sort_keys=True, default=str)
        required = json.dumps(item.required, ensure_ascii=False, sort_keys=True, default=str)
        print(
            f"[{state}] {gate.name}.{item.name} | actual={actual} | "
            f"required={required} | reason={item.reason}",
            flush=True,
        )
    print(f"{gate.name.upper()} GATE: {'PASS' if gate.passed else 'FAIL'}", flush=True)


def _historical_comparison(label: str, actual: float | None, expected: float, tolerance: float) -> None:
    if actual is None or not math.isfinite(actual):
        print(f"HISTORICAL COMPARISON: {label} DISCREPANCY; metric unavailable.", flush=True)
        return
    delta = actual - expected
    status = "MATCH" if abs(delta) <= tolerance else "DISCREPANCY"
    print(
        f"HISTORICAL COMPARISON: {label} {status}; current={actual:.9f}, "
        f"reported={expected:.9f}, delta={delta:+.9f}, tolerance={tolerance:.9f}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Part E E3 release gates with saved artifacts only.")
    parser.add_argument(
        "--min-minority-share",
        type=float,
        default=DEFAULT_MINORITY_SHARE,
        help="Minimum minority class share (default 0.05); configurable for naturally rare events.",
    )
    parser.add_argument(
        "--simulate-failure",
        action="store_true",
        help="Set numeric model input items to a constant in an in-memory training copy only.",
    )
    args = parser.parse_args()

    if not math.isfinite(args.min_minority_share) or not 0.0 < args.min_minority_share <= 0.5:
        print("[FAIL] configuration.min_minority_share | expected a finite value in (0, 0.5].", flush=True)
        return 1

    required_paths = (TRAIN_PATH, TEST_PATH, ETA_PATH, CANCEL_PATH, THRESHOLD_PATH)
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        print(f"[FAIL] artifacts.required | missing={json.dumps(missing)}", flush=True)
        return 1

    try:
        training = pd.read_csv(TRAIN_PATH)
        test = pd.read_csv(TEST_PATH)
        eta_pipeline = joblib.load(ETA_PATH)
        cancel_pipeline = joblib.load(CANCEL_PATH)
        threshold_record = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
        threshold = float(threshold_record["threshold"])
    except Exception as exc:
        print(
            f"[FAIL] artifacts.load_once | {type(exc).__name__}: {exc}",
            flush=True,
        )
        return 1

    print(
        f"Loaded saved ETA and cancellation pipelines once each; no fitting or preprocessing refit. "
        f"Raw feature schema={EXPECTED_RAW_FEATURE_COUNT}; expected transformed features="
        f"{EXPECTED_TRANSFORMED_FEATURE_COUNT}; saved cancellation threshold={threshold:.8g}.",
        flush=True,
    )
    print(
        f"Historical references: ETA training-mean baseline test RMSE={HISTORICAL_ETA_BASELINE_RMSE:.3f}; "
        f"selected ETA test RMSE={HISTORICAL_ETA_TEST_RMSE:.3f}; "
        f"cancellation test average precision={HISTORICAL_CANCEL_TEST_AP:.6f}.",
        flush=True,
    )

    data_gate = data_quality_gate(
        training, eta_pipeline, cancel_pipeline, args.min_minority_share,
        simulate_failure=args.simulate_failure,
    )
    model_gate_result, predictions, metrics = model_gate(
        training, test, eta_pipeline, cancel_pipeline, threshold,
    )
    output_gate_result = output_gate(predictions, len(test), threshold)

    _print_gate(data_gate)
    _print_gate(model_gate_result)
    _print_gate(output_gate_result)

    _historical_comparison(
        "ETA baseline test RMSE",
        metrics["eta_baseline_rmse"],
        HISTORICAL_ETA_BASELINE_RMSE,
        HISTORICAL_ETA_TOLERANCE,
    )
    _historical_comparison(
        "ETA selected test RMSE",
        metrics["eta_rmse"],
        HISTORICAL_ETA_TEST_RMSE,
        HISTORICAL_ETA_TOLERANCE,
    )
    _historical_comparison(
        "Cancellation test average precision",
        metrics["cancel_average_precision"],
        HISTORICAL_CANCEL_TEST_AP,
        HISTORICAL_AP_TOLERANCE,
    )

    all_passed = data_gate.passed and model_gate_result.passed and output_gate_result.passed
    print(f"OVERALL RELEASE GATES: {'PASS' if all_passed else 'FAIL'}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())