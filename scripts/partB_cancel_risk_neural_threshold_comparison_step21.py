"""Task 21: validation threshold selection and held-out model comparison."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TARGET = "cancelled"
FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def dense_float32(values):
    if sparse.issparse(values):
        values = values.toarray()
    result = np.asarray(values, dtype=np.float32)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError("Expected finite dense features.")
    return result


def cost_counts(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(fn), int(fp), int(tn), int(tp)


def metrics_at_threshold(y_true, probabilities, threshold):
    y_pred = (probabilities >= threshold).astype(np.int64)
    fn, fp, tn, tp = cost_counts(y_true, y_pred)
    n = len(y_true)
    return {
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "tp": tp,
        "cost_per_1000": 1000.0 * (
            FALSE_NEGATIVE_COST * fn + FALSE_POSITIVE_COST * fp
        ) / n,
        "n": n,
    }


def replace_task_section(report, section):
    match = re.search(r"(?m)^## Task 21:[^\n]*", report)
    if match is None:
        return report.rstrip() + "\n\n" + section.rstrip() + "\n"
    next_heading = re.search(r"(?m)^## Task \d+:", report[match.end():])
    end = match.end() + next_heading.start() if next_heading else len(report)
    return report[:match.start()] + section.rstrip() + "\n\n" + report[end:].lstrip("\n")


def main():
    from src.models.neural_challenger import CancelRiskMLP

    # Read the persisted Step 19 split and Step 20 model; preserve both artifacts.
    split_path = ROOT / "models" / "cancel_risk_neural_challenger_step19.pt"
    split = torch.load(split_path, map_location="cpu", weights_only=False)
    train_idx = np.asarray(split["train_indices"], dtype=np.int64)
    val_idx = np.asarray(split["validation_indices"], dtype=np.int64)

    # Load only training rows before the validation threshold has been selected.
    train = pd.read_csv(ROOT / "data" / "train.csv")
    y_train = train[TARGET].astype(np.int64).to_numpy()
    pipeline = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    if [name for name, _ in pipeline.steps] != ["features", "preprocess", "model"]:
        raise ValueError("Unexpected Stage 2 cancellation pipeline structure.")
    preprocessor = pipeline[:-1]
    feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
    X_train = dense_float32(preprocessor.transform(train.drop(columns=[TARGET])))
    if X_train.shape[1] != len(feature_names) or X_train.shape[1] != int(split["input_features"]):
        raise AssertionError("Task 20 feature count/order does not match the saved preprocessing.")

    neural = CancelRiskMLP(X_train.shape[1])
    neural.load_state_dict(torch.load(
        ROOT / "models" / "cancel_mlp.pt", map_location="cpu", weights_only=True
    ))
    neural.eval()
    with torch.no_grad():
        validation_logits = neural(torch.from_numpy(X_train[val_idx])).cpu()
        validation_probabilities = torch.sigmoid(validation_logits).numpy().ravel()

    y_validation = y_train[val_idx]
    candidates = []
    for threshold in THRESHOLDS:
        predicted = (validation_probabilities >= threshold).astype(np.int64)
        fn, fp, _, _ = cost_counts(y_validation, predicted)
        raw_cost = FALSE_NEGATIVE_COST * fn + FALSE_POSITIVE_COST * fp
        candidates.append((raw_cost, float(threshold), fn, fp))
    # Tuple ordering implements the existing lowest-threshold exact-tie rule.
    validation_cost, neural_threshold, val_fn, val_fp = min(candidates)

    # Test data is opened only after the neural threshold is fixed.
    test = pd.read_csv(ROOT / "data" / "test.csv")
    y_test = test[TARGET].astype(np.int64).to_numpy()
    X_test_raw = test.drop(columns=[TARGET])
    stage2_threshold = float(json.loads(
        (ROOT / "models" / "cancel_threshold.json").read_text(encoding="utf-8")
    )["threshold"])

    stage2_probabilities = pipeline.predict_proba(X_test_raw)[:, 1]
    X_test = dense_float32(preprocessor.transform(X_test_raw))
    if X_test.shape[1] != X_train.shape[1]:
        raise AssertionError("Test feature count differs from the preserved feature order.")
    with torch.no_grad():
        neural_test_logits = neural(torch.from_numpy(X_test)).cpu()
        neural_test_probabilities = torch.sigmoid(neural_test_logits).numpy().ravel()

    stage2_metrics = metrics_at_threshold(y_test, stage2_probabilities, stage2_threshold)
    neural_metrics = metrics_at_threshold(y_test, neural_test_probabilities, neural_threshold)
    if stage2_metrics["n"] != neural_metrics["n"]:
        raise AssertionError("Model comparisons do not use identical test orders.")

    table = [
        "| Model | Threshold | PR-AUC | Recall | Precision | Accuracy | FN | FP | Cost INR/1,000 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| Stage 2 classifier | {stage2_threshold:.2f} | "
            f"{stage2_metrics['pr_auc']:.6f} | {stage2_metrics['recall']:.6f} | "
            f"{stage2_metrics['precision']:.6f} | {stage2_metrics['accuracy']:.6f} | "
            f"{stage2_metrics['fn']} | {stage2_metrics['fp']} | "
            f"{stage2_metrics['cost_per_1000']:.6f} |"
        ),
        (
            f"| Neural challenger | {neural_threshold:.2f} | "
            f"{neural_metrics['pr_auc']:.6f} | {neural_metrics['recall']:.6f} | "
            f"{neural_metrics['precision']:.6f} | {neural_metrics['accuracy']:.6f} | "
            f"{neural_metrics['fn']} | {neural_metrics['fp']} | "
            f"{neural_metrics['cost_per_1000']:.6f} |"
        ),
    ]

    if neural_metrics["cost_per_1000"] < stage2_metrics["cost_per_1000"]:
        recommendation = "Neural challenger"
    else:
        recommendation = "Stage 2 classifier"
    evidence = (
        f"Recommendation: {recommendation} is the operating choice under the stated "
        f"FN/FP cost rule. On the same {stage2_metrics['n']:,} test orders, Stage 2 "
        f"accuracy/PR-AUC were {stage2_metrics['accuracy']:.4f}/"
        f"{stage2_metrics['pr_auc']:.4f}, while neural accuracy/PR-AUC were "
        f"{neural_metrics['accuracy']:.4f}/{neural_metrics['pr_auc']:.4f}. "
        f"At thresholds {stage2_threshold:.2f} and {neural_threshold:.2f}, costs "
        f"were INR {stage2_metrics['cost_per_1000']:.2f} and "
        f"INR {neural_metrics['cost_per_1000']:.2f} per 1,000 orders. The Stage 2 "
        f"classifier is more interpretable through its fitted coefficients; the MLP's "
        f"nonlinear layers are less transparent. Accuracy is secondary because "
        f"cancellations are the minority class."
    )
    if len(evidence.split()) > 150:
        raise AssertionError("Recommendation evidence exceeds 150 words.")

    report_path = ROOT / "reports" / "partB_neural_challenger.md"
    report = report_path.read_text(encoding="utf-8")
    section = f"""## Task 21: Validation threshold and held-out comparison

The neural threshold was selected only from Step 19 validation predictions using the existing cost rule: FN=INR {FALSE_NEGATIVE_COST}, FP=INR {FALSE_POSITIVE_COST}, thresholds 0.05–0.95 in 0.01 increments. The validation-selected neural threshold was {neural_threshold:.2f} (validation FN={val_fn}, FP={val_fp}). The saved Stage 2 threshold remained {stage2_threshold:.2f}; its file was read only.

Both models were evaluated on the same {stage2_metrics['n']:,} held-out test orders. The Stage 2 model used its saved classifier and fitted preprocessing; the neural model used the verified Step 20 checkpoint and the same preprocessing/feature order. Test data was accessed only after the neural threshold was fixed. Cost per 1,000 orders = 1000 × (120 × FN + 15 × FP) / N.

{chr(10).join(table)}

{evidence}
"""
    report_path.write_text(replace_task_section(report, section), encoding="utf-8")

    print(f"Validation-selected neural threshold: {neural_threshold:.2f}")
    print(f"Stage 2 saved threshold (unchanged): {stage2_threshold:.2f}")
    print(f"Test comparison table: {table[0]}")
    print(table[2])
    print(table[3])
    print(f"Recommendation ({len(evidence.split())} words): {evidence}")
    print(f"Updated report: {report_path}")


if __name__ == "__main__":
    main()
