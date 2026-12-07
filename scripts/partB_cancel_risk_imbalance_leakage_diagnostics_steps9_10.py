"""Reproduce Stage 2 Tasks 9-10 and refresh those report sections.

Run from any directory with the project environment:
    python scripts/partB_cancel_risk_imbalance_leakage_diagnostics_steps9_10.py

Task 9 computes split imbalance diagnostics. Task 10 fits exactly one plain
logistic regression with the two deliberate post-order leakage features and
reports its test ROC-AUC. That score is diagnostic only; no model is saved or
selected from test performance. Later models must use leak-free features.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import build_features  # noqa: E402

TARGET = "cancelled"


def build_leakage_demo_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Add only the two deliberate post-order fields to Stage 1 features."""
    features = build_features(df, freq_counts)
    features["refund_issued"] = pd.to_numeric(df["refund_issued"], errors="coerce").to_numpy()
    features["delivery_time_min"] = pd.to_numeric(
        df["delivery_time_min"], errors="coerce"
    ).to_numpy()
    return features


def replace_task_section(report: str, task_number: int, section: str) -> str:
    marker = f"## Task {task_number}:"
    match = re.search(rf"(?m)^{re.escape(marker)}[^\n]*", report)
    if match is None:
        if not report.endswith("\n"):
            report += "\n"
        return report + "\n" + section.rstrip() + "\n"
    following = re.search(r"(?m)^## Task \d+:", report[match.end() :])
    end = match.end() + following.start() if following else len(report)
    return report[: match.start()] + section.rstrip() + "\n\n" + report[end:]


def leakage_register(train: pd.DataFrame) -> str:
    decisions = {
        "order_id": "Exclude: unique row identifier with no reusable order-time signal.",
        "customer_id": "Exclude: customer identity is unnecessary for the order-time model and may not generalize to new customers.",
        "restaurant_id": "Use through the Stage 1 training-only restaurant-frequency feature; unseen IDs map to zero.",
        "order_ts": "Use only to derive order hour, peak-hour, and cyclical hour features.",
        "city": "Use: known when the order is placed.",
        "items": "Use: order contents are known at checkout.",
        "order_value_inr": "Use: order value is known when the order is submitted.",
        "distance_km": "Use: delivery distance is available from the order destination and restaurant location.",
        "prep_time_min": "Exclude: this is the recorded preparation duration, not a pre-order preparation-time estimate; it is only known after preparation is complete.",
        "rider_load": "Exclude: this is the recorded realized rider workload, not an order-time workload snapshot; it is unavailable when the order is placed.",
        "weather": "Use: weather at order time is an available predictor in this dataset.",
        "payment_mode": "Use: the selected payment method is available when the order is submitted.",
        "promo_used": "Use: promotion use is known at checkout.",
        "delivery_time_min": "Exclude: actual delivery duration is observed only after delivery and would leak post-order information.",
        "cancelled": "Target only: 1 is the positive class; never use it as an input feature.",
        "refund_issued": "Exclude: refund status is a post-order decision or outcome and is unavailable at order time.",
        "is_value_outlier": "Exclude: Part A audit flag, not a serving-time business feature.",
    }
    rows = ["| `orders.csv` column | Stage 2 decision and reason |", "|---|---|"]
    for column in train.columns:
        reason = decisions.get(column, "Review availability and leakage risk before using this field.")
        rows.append(f"| `{column}` | {reason} |")
    return "\n".join(rows)


def main() -> None:
    data = ROOT / "data"
    train = pd.read_csv(data / "train.csv")
    test = pd.read_csv(data / "test.csv")

    # Task 9: all imbalance baselines are derived directly from each split.
    counts = {}
    for label, frame in (("Training", train), ("Test", test)):
        y = frame[TARGET].astype(int)
        negatives, positives, total = int((y == 0).sum()), int((y == 1).sum()), len(y)
        counts[label] = {
            "negative": negatives,
            "positive": positives,
            "total": total,
            "positive_rate": positives / total,
            "dummy_accuracy": negatives / total,
        }
    rows = [
        "| Split | Not cancelled (0) | Cancelled (1) | Total | Positive rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in ("Training", "Test"):
        row = counts[label]
        rows.append(
            f"| {label} | {row['negative']:,} | {row['positive']:,} | "
            f"{row['total']:,} | {row['positive_rate']:.4%} |"
        )
    task9 = f"""## Task 9: Framing and imbalance diagnostics

The positive class is `cancelled = 1`; the negative class is `cancelled = 0`.

{chr(10).join(rows)}

A dummy classifier that always predicts “not cancelled” has training accuracy **{counts['Training']['dummy_accuracy']:.4%}** and test accuracy **{counts['Test']['dummy_accuracy']:.4%}**, while it identifies none of the cancelled orders. The no-skill precision-recall baseline equals the positive-class rate: **{counts['Training']['positive_rate']:.4f}** on training and **{counts['Test']['positive_rate']:.4f}** on test.

Accuracy is a poor headline metric because the majority class makes a model that misses every cancellation appear over 93% accurate, while ROC-AUC can look strong even when precision among the rare cancellation alerts is low. Precision-recall AUC is preferred because it focuses on precision and recall for the cancellation class, and its no-skill baseline makes the effect of the rare positive rate clear.
"""

    # Task 10: one plain LogisticRegression fit. Leakage variables are added
    # after the leak-free feature builder and are never saved or selected.
    y_train = train[TARGET].astype(int)
    y_test = test[TARGET].astype(int)
    X_train = train.drop(columns=[TARGET])
    X_test = test.drop(columns=[TARGET])
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric, make_column_selector(dtype_include=np.number)),
            ("categorical", categorical, make_column_selector(dtype_include=object)),
        ],
        remainder="drop",
    )
    leakage_model = Pipeline(
        [
            (
                "features",
                FunctionTransformer(
                    build_leakage_demo_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocess", preprocess),
            ("model", LogisticRegression()),
        ]
    )
    leakage_model.fit(X_train, y_train)
    leakage_auc = float(roc_auc_score(y_test, leakage_model.predict_proba(X_test)[:, 1]))

    task10 = f"""## Task 10: Leakage audit with evidence

A single plain `LogisticRegression()` was fit on the training split using the Stage 1 feature construction plus `refund_issued` and actual `delivery_time_min`. Its test ROC-AUC was **{leakage_auc:.6f}**. This is a leakage demonstration only: test data was used only to report this requested diagnostic figure, not to select the leak-free model or its settings.

Both fields must be excluded from an order-time prediction. `refund_issued` records a later refund decision or outcome and is not known when an order is placed. `delivery_time_min` is the actual delivery duration, which exists only after delivery; using it would give the classifier hindsight about the order's eventual outcome. The high diagnostic ROC-AUC is consistent with these post-order fields carrying information that would not be available to an operating order-time model.

The following leakage register defines inputs for the remaining Stage 2 modelling. `build_features(df, freq_counts)` supplies the same leak-free Stage 1 serving features; post-order fields and audit-only columns are not passed to later models.

{leakage_register(train)}
"""
    report_path = ROOT / "reports" / "partB_cancel_risk.md"
    report = report_path.read_text(encoding="utf-8")
    report = replace_task_section(report, 9, task9)
    report = replace_task_section(report, 10, task10)
    report_path.write_text(report, encoding="utf-8")

    print("Task 9 class counts and baselines:")
    for label, row in counts.items():
        print(
            f"{label}: n={row['total']}, not_cancelled={row['negative']}, "
            f"cancelled={row['positive']}, positive_rate={row['positive_rate']:.6%}, "
            f"never_cancelled_accuracy={row['dummy_accuracy']:.6%}"
        )
    print(f"Task 10 one-fit leakage diagnostic test ROC-AUC={leakage_auc:.6f}")
    print(f"Updated only Task 9 and Task 10 sections in {report_path}")


if __name__ == "__main__":
    main()
