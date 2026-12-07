"""Tune and report the Stage 2 cancellation threshold (Task 14).

Run from any directory with the project environment:
    python scripts/partB_cancel_risk_business_cost_threshold_tuning_step14.py

Threshold selection uses out-of-fold probabilities from data/train.csv only.
The test split is read only after the threshold is fixed and is used only for
the requested reporting metrics. The script saves the selected threshold JSON
and replaces only the Task 14 section of the Stage 2 report.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.eta import make_eta_pipeline  # noqa: E402

TARGET = "cancelled"
FALSE_NEGATIVE_COST_INR = 120
FALSE_POSITIVE_COST_INR = 15


def cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, np.ndarray]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    cost = (
        FALSE_NEGATIVE_COST_INR * fn + FALSE_POSITIVE_COST_INR * fp
    ) / len(y_true) * 1000.0
    return float(cost), matrix


def replace_task_section(report_text: str, section: str) -> str:
    marker = "## Task 14: Threshold tuning by business cost"
    start = report_text.find(marker)
    if start < 0:
        return report_text.rstrip() + "\n\n" + section.rstrip() + "\n"
    following = re.search(r"(?m)^## Task \d+:", report_text[start + len(marker) :])
    end = start + len(marker) + following.start() if following else len(report_text)
    return report_text[:start] + section.rstrip() + "\n\n" + report_text[end:].lstrip("\n")


def format_table(rows: list[tuple]) -> str:
    lines = [
        "| Threshold | False negatives | False positives | Cost (INR / 1,000 orders) |",
        "|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {threshold:.2f} | {fn} | {fp} | {cost:.6f} |"
        for threshold, fn, fp, cost in rows
    )
    return "\n".join(lines)


def metric_values(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int | list]:
    cost, matrix = cost_per_1000(y_true, y_pred)
    return {
        "cost_inr_per_1000": cost,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "tn": int(matrix[0, 0]),
        "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]),
        "tp": int(matrix[1, 1]),
    }


def main() -> None:
    train = pd.read_csv(ROOT / "data" / "train.csv")
    y_train = train[TARGET].astype(int).to_numpy()
    X_train = train.drop(columns=[TARGET])
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    # This is the Step 12 winner by mean cross-validated PR-AUC.
    chosen_name = "Logistic regression (default)"
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    shared_folds = list(cv.split(X_train, y_train))
    chosen_oof_model = make_eta_pipeline(
        LogisticRegression(), freq_counts, linear_family=True
    )
    oof_probability = cross_val_predict(
        chosen_oof_model,
        X_train,
        y_train,
        cv=shared_folds,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    if len(oof_probability) != len(y_train) or not np.isfinite(oof_probability).all():
        raise AssertionError("Training OOF probabilities are missing or non-finite.")

    thresholds = np.round(np.arange(5, 96, dtype=int) / 100.0, 2)
    sweep_rows: list[tuple[float, int, int, float]] = []
    sweep_costs = []
    for threshold in thresholds:
        prediction = (oof_probability >= threshold).astype(int)
        cost, matrix = cost_per_1000(y_train, prediction)
        tn, fp, fn, tp = matrix.ravel()
        sweep_rows.append((float(threshold), int(fn), int(fp), cost))
        sweep_costs.append(cost)
    best_index = int(np.argmin(sweep_costs))  # sorted thresholds: ties choose lower threshold
    selected_threshold = float(thresholds[best_index])
    selected_oof = metric_values(y_train, (oof_probability >= selected_threshold).astype(int))

    # Threshold is now fixed. Only now load test.csv, fit the chosen model on
    # all training rows, and report test metrics without adjusting the cutoff.
    test = pd.read_csv(ROOT / "data" / "test.csv")
    y_test = test[TARGET].astype(int).to_numpy()
    X_test = test.drop(columns=[TARGET])
    final_model = make_eta_pipeline(
        LogisticRegression(), freq_counts, linear_family=True
    ).fit(X_train, y_train)
    test_probability = final_model.predict_proba(X_test)[:, 1]
    test_at_selected = metric_values(y_test, (test_probability >= selected_threshold).astype(int))
    test_at_half = metric_values(y_test, (test_probability >= 0.5).astype(int))

    threshold_record = {
        "threshold": selected_threshold,
        "selected_model": chosen_name,
        "selection_method": "minimum expected cost over training out-of-fold probabilities",
        "training_cv": {"n_splits": 5, "stratified": True, "shuffle": True, "random_state": 42},
        "training_oof_cost_inr_per_1000": selected_oof["cost_inr_per_1000"],
        "false_negative_cost_inr": FALSE_NEGATIVE_COST_INR,
        "false_positive_cost_inr": FALSE_POSITIVE_COST_INR,
        "threshold_grid": {"start": 0.05, "stop": 0.95, "step": 0.01, "count": len(thresholds)},
        "exact_tie_rule": "lowest threshold",
    }
    model_dir = ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "cancel_threshold.json").write_text(
        json.dumps(threshold_record, indent=2) + "\n", encoding="utf-8"
    )

    def confusion_text(matrix: list[list[int]]) -> str:
        return f"[[{matrix[0][0]}, {matrix[0][1]}],\n [{matrix[1][0]}, {matrix[1][1]}]]"

    section = f"""## Task 14: Threshold tuning by business cost

The selected Step 12 approach is **{chosen_name}**. Its probabilities for every training order were generated out of fold with five stratified folds (`shuffle=True`, `random_state=42`), reusing the Step 12 fold construction. The test set was not used to choose the threshold. For each of the 91 thresholds from 0.05 through 0.95, predictions use `probability >= threshold`; expected cost per 1,000 orders is `(120 × FN + 15 × FP) / number of orders × 1,000`. Exact cost ties are resolved by taking the lowest threshold.

| Selected threshold | Training OOF cost (INR / 1,000 orders) |
|---:|---:|
| {selected_threshold:.2f} | {selected_oof['cost_inr_per_1000']:.6f} |

Training out-of-fold cost sweep:

{format_table(sweep_rows)}

After fixing the threshold, the selected pipeline was fitted on the full training split and evaluated on the test split. Test results are reporting figures only.

| Test cutoff | Cost (INR / 1,000 orders) | Recall | Precision | Confusion matrix `[[TN, FP], [FN, TP]]` |
|---:|---:|---:|---:|---|
| Selected {selected_threshold:.2f} | {test_at_selected['cost_inr_per_1000']:.6f} | {test_at_selected['recall']:.6f} | {test_at_selected['precision']:.6f} | `{confusion_text(test_at_selected['confusion_matrix'])}` |
| 0.50 | {test_at_half['cost_inr_per_1000']:.6f} | {test_at_half['recall']:.6f} | {test_at_half['precision']:.6f} | `{confusion_text(test_at_half['confusion_matrix'])}` |

The selected threshold and its training-only selection details are saved in `models/cancel_threshold.json`. No threshold was selected or changed using test results.
"""
    report_path = ROOT / "reports" / "partB_cancel_risk.md"
    report = report_path.read_text(encoding="utf-8")
    report_path.write_text(replace_task_section(report, section), encoding="utf-8")

    print(f"Selected model: {chosen_name}")
    print(f"Threshold candidates: {len(thresholds)} ({thresholds[0]:.2f} to {thresholds[-1]:.2f}, step .01)")
    print(f"Selected threshold={selected_threshold:.2f}; training OOF cost={selected_oof['cost_inr_per_1000']:.6f} INR/1000")
    print(f"Test at selected threshold: {test_at_selected}")
    print(f"Test at 0.50: {test_at_half}")
    print(f"Saved {model_dir / 'cancel_threshold.json'} and updated Task 14 in {report_path}")


if __name__ == "__main__":
    main()
