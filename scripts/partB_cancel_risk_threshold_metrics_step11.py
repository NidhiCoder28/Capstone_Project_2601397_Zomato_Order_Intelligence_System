"""Run Stage 2 Task 11 logistic-regression checks and update that report section.

Run from any directory with the project environment:
    python scripts/partB_cancel_risk_threshold_metrics_step11.py

Fits only the requested default and class-weighted diagnostic models. It does
not save either fitted model; it writes the resulting Task 11 section into the
Stage 2 report while preserving the other task sections.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.eta import make_eta_pipeline  # noqa: E402

TARGET = "cancelled"
THRESHOLD = 0.5


def calculate_and_verify(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Calculate metrics from confusion cells and assert sklearn agreement."""
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    precision_hand = tp / (tp + fp) if tp + fp else 0.0
    recall_hand = tp / (tp + fn) if tp + fn else 0.0
    f1_hand = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    manual = np.array([precision_hand, recall_hand, f1_hand], dtype=float)
    library = np.array(
        [
            precision_score(y_true, y_pred, zero_division=0),
            recall_score(y_true, y_pred, zero_division=0),
            f1_score(y_true, y_pred, zero_division=0),
        ],
        dtype=float,
    )
    np.testing.assert_allclose(manual, library, rtol=0, atol=1e-15)
    return matrix, {
        "precision": float(manual[0]),
        "recall": float(manual[1]),
        "f1": float(manual[2]),
    }


def fmt_matrix(matrix: np.ndarray) -> str:
    tn, fp, fn, tp = matrix.ravel()
    return f"[[{tn}, {fp}],\n [{fn}, {tp}]]"


def fmt_metrics(metrics: dict[str, float]) -> str:
    return (
        f"precision **{metrics['precision']:.6f}**, "
        f"recall **{metrics['recall']:.6f}**, "
        f"F1 **{metrics['f1']:.6f}**"
    )


def replace_task_section(report_text: str, new_section: str) -> str:
    """Replace Task 11 without deleting any later task sections."""
    marker = "## Task 11: Logistic regression"
    start = report_text.find(marker)
    if start < 0:
        if not report_text.endswith("\n"):
            report_text += "\n"
        return report_text + "\n" + new_section.rstrip() + "\n"
    next_heading = re.search(r"(?m)^## Task \d+:", report_text[start + len(marker) :])
    if next_heading:
        end = start + len(marker) + next_heading.start()
        return report_text[:start] + new_section.rstrip() + "\n\n" + report_text[end:]
    return report_text[:start] + new_section.rstrip() + "\n"


def main() -> None:
    data_dir = ROOT / "data"
    report_path = ROOT / "reports" / "partB_cancel_risk.md"
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")

    y_train = train[TARGET].astype(int).to_numpy()
    y_test = test[TARGET].astype(int).to_numpy()
    X_train = train.drop(columns=[TARGET])
    X_test = test.drop(columns=[TARGET])
    # Frequency counts are learned from the Part A training split only.
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    model_specs = [
        ("Default", LogisticRegression()),
        ("Class-weighted", LogisticRegression(class_weight="balanced")),
    ]
    results: dict[str, dict] = {}
    for label, estimator in model_specs:
        pipeline = make_eta_pipeline(estimator, freq_counts, linear_family=True)
        pipeline.fit(X_train, y_train)
        probability = pipeline.predict_proba(X_test)[:, 1]
        prediction = (probability >= THRESHOLD).astype(int)
        matrix, metrics = calculate_and_verify(y_test, prediction)
        results[label] = {
            "matrix": matrix,
            "metrics": metrics,
            "probability": probability,
            "prediction": prediction,
        }

    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    sample = test.head(5)
    sample_table = [
        "| Order ID | Actual cancelled | Default probability | Default class at 0.5 | Balanced probability | Balanced class at 0.5 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for i, row in sample.reset_index(drop=True).iterrows():
        dflt, balanced = results["Default"], results["Class-weighted"]
        sample_table.append(
            f"| {row['order_id']} | {int(y_test[i])} | "
            f"{dflt['probability'][i]:.6f} | {int(dflt['prediction'][i])} | "
            f"{balanced['probability'][i]:.6f} | {int(balanced['prediction'][i])} |"
        )

    default = results["Default"]
    weighted = results["Class-weighted"]
    section = f"""## Task 11: Logistic regression

Both classifiers use the leak-free Stage 1 feature construction and the fixed Part A split. The first uses scikit-learn's default `LogisticRegression()` settings. The second uses `LogisticRegression(class_weight=\"balanced\")`, which weights classes inversely to their frequencies; the learned class weights are **{weights[0]:.6f}** for class 0 and **{weights[1]:.6f}** for class 1. All other estimator settings are left at their defaults. Test metrics below are reporting figures at threshold 0.5, not model-selection results.

Confusion matrices use rows for actual classes `[0, 1]` and columns for predicted classes `[0, 1]`:

**Default logistic regression**

```text
{fmt_matrix(default['matrix'])}
```

At threshold 0.5, {fmt_metrics(default['metrics'])}. The default classifier flags only {int(default['matrix'][0,1] + default['matrix'][1,1])} orders; it finds {int(default['matrix'][1,1])} of {int(default['matrix'][1].sum())} cancellations and misses {int(default['matrix'][1,0])}.

**Class-weighted logistic regression**

```text
{fmt_matrix(weighted['matrix'])}
```

At threshold 0.5, {fmt_metrics(weighted['metrics'])}. Class weighting finds {int(weighted['matrix'][1,1])} of {int(weighted['matrix'][1].sum())} cancellations and misses {int(weighted['matrix'][1,0])}, while producing {int(weighted['matrix'][0,1])} false positives.

For each model, precision, recall, and F1 were calculated directly from the confusion-matrix cells and asserted equal to scikit-learn's metric functions. The executable check is in `scripts/partB_cancel_risk_threshold_metrics_step11.py`:

```python
tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
precision_hand = tp / (tp + fp) if tp + fp else 0.0
recall_hand = tp / (tp + fn) if tp + fn else 0.0
f1_hand = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
library_metrics = [
    precision_score(y_true, y_pred, zero_division=0),
    recall_score(y_true, y_pred, zero_division=0),
    f1_score(y_true, y_pred, zero_division=0),
]
assert np.allclose(
    [precision_hand, recall_hand, f1_hand], library_metrics, rtol=0, atol=1e-15
)
```

The assertion passed for both fitted models. The table compares class predictions with probabilities: probabilities are continuous scores, while the class is 1 only when the score reaches 0.5.

{chr(10).join(sample_table)}
"""
    old_report = report_path.read_text(encoding="utf-8") if report_path.exists() else "# Part B Stage 2 — Cancellation-risk classification\n"
    report_path.write_text(replace_task_section(old_report, section), encoding="utf-8")

    for label, result in results.items():
        print(f"{label} confusion matrix [[TN, FP], [FN, TP]]: {result['matrix'].tolist()}")
        print(f"{label} {result['metrics']}; manual assertion passed.")
    print("Five-order probability/class comparison and Task 11 report section updated.")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
