"""Compare Stage 2 cancellation models with identical stratified CV folds.

Run from any directory with the project environment:
    python scripts/partB_cancel_risk_model_comparison_step12.py

Only data/train.csv is loaded. SMOTE runs inside the imbalanced-learn pipeline,
so each CV fit resamples its training fold only; validation folds are untouched.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.eta import make_eta_pipeline  # noqa: E402

TARGET = "cancelled"
SCORING = {
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}


def replace_task_section(report_text: str, new_section: str) -> str:
    """Replace Task 12 while preserving Tasks 9-11 and any later sections."""
    marker = "## Task 12: Resampling inside the validation loop"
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
    train = pd.read_csv(ROOT / "data" / "train.csv")
    y = train[TARGET].astype(int)
    X = train.drop(columns=[TARGET])
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    negative_count = int((y == 0).sum())
    positive_count = int((y == 1).sum())
    scale_pos_weight = negative_count / positive_count

    # Materialize one fold list and pass that exact list to every comparison.
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    shared_folds = list(splitter.split(X, y))
    if len(shared_folds) != 5:
        raise AssertionError("Expected exactly five shared stratified folds.")

    def pipeline(estimator, linear_family: bool):
        return make_eta_pipeline(estimator, freq_counts, linear_family=linear_family)

    # Construct the SMOTE estimator with the imbalanced-learn Pipeline, placing
    # the sampler after fold-fitted feature engineering and preprocessing.
    smote_base = pipeline(LogisticRegression(), linear_family=True)
    smote_pipeline = ImbalancedPipeline(
        [
            *smote_base.steps[:-1],
            ("sampler", SMOTE(random_state=42)),
            ("model", LogisticRegression()),
        ]
    )

    approaches = [
        ("Logistic regression (default)", pipeline(LogisticRegression(), True)),
        (
            "Logistic regression (class_weight=balanced)",
            pipeline(LogisticRegression(class_weight="balanced"), True),
        ),
        ("Logistic regression (SMOTE in-fold)", smote_pipeline),
        (
            "Random forest (class_weight=balanced)",
            pipeline(
                RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1),
                False,
            ),
        ),
        (
            "XGBoost (scale_pos_weight)",
            pipeline(
                XGBClassifier(
                    scale_pos_weight=scale_pos_weight,
                    random_state=42,
                    n_jobs=1,
                    eval_metric="logloss",
                ),
                False,
            ),
        ),
    ]

    fold_results: dict[str, dict[str, np.ndarray]] = {}
    summary_rows = []
    for name, estimator in approaches:
        result = cross_validate(
            estimator,
            X,
            y,
            cv=shared_folds,
            scoring=SCORING,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        values = {metric: result[f"test_{metric}"] for metric in SCORING}
        fold_results[name] = values
        summary_rows.append(
            {
                "approach": name,
                "mean_precision": float(np.mean(values["precision"])),
                "mean_recall": float(np.mean(values["recall"])),
                "mean_F1": float(np.mean(values["f1"])),
                "mean_PR_AUC": float(np.mean(values["pr_auc"])),
                "PR_AUC_fold_SD": float(np.std(values["pr_auc"], ddof=1)),
                "mean_ROC_AUC": float(np.mean(values["roc_auc"])),
            }
        )

    summary = pd.DataFrame(summary_rows).sort_values(
        "mean_PR_AUC", ascending=False, kind="stable"
    ).reset_index(drop=True)
    best, second = summary.iloc[0], summary.iloc[1]
    gap = float(best["mean_PR_AUC"] - second["mean_PR_AUC"])
    comparison_sd = float(max(best["PR_AUC_fold_SD"], second["PR_AUC_fold_SD"]))
    near_tie = gap < comparison_sd
    best_name = str(best["approach"])

    def markdown_table(frame: pd.DataFrame) -> str:
        lines = [
            "| " + " | ".join(map(str, frame.columns)) + " |",
            "| " + " | ".join(["---"] * len(frame.columns)) + " |",
        ]
        for row in frame.itertuples(index=False, name=None):
            formatted = [f"{value:.6f}" if isinstance(value, (float, np.floating)) else str(value) for value in row]
            lines.append("| " + " | ".join(formatted) + " |")
        return "\n".join(lines)

    per_fold_rows = []
    for name, _ in approaches:
        for fold_number, value in enumerate(fold_results[name]["pr_auc"], start=1):
            per_fold_rows.append({"approach": name, "fold": fold_number, "PR_AUC": float(value)})
    per_fold = pd.DataFrame(per_fold_rows)

    section = f"""## Task 12: Resampling inside the validation loop

All five approaches were scored on the same five stratified folds (`shuffle=True`, `random_state=42`) of `data/train.csv`. This comparison did not load or score `data/test.csv`. Precision, recall, and F1 use each estimator's class predictions at its default 0.5 probability threshold. PR-AUC is reported as average precision. The table reports fold means and the sample standard deviation (ddof=1) across folds for PR-AUC.

SMOTE is placed after fold-fitted feature construction and preprocessing in an `imblearn.pipeline.Pipeline`. Its `fit_resample` therefore sees only each training fold; validation folds are transformed and scored without resampling. The logistic-regression pipelines use `drop="first"`; tree pipelines use full one-hot encoding. XGBoost uses the training-label ratio `scale_pos_weight = n_negative / n_positive = {scale_pos_weight:.6f}` ({negative_count} / {positive_count}).

{markdown_table(summary)}

Best by the specified mean cross-validated PR-AUC: **{best_name}** (mean **{best['mean_PR_AUC']:.6f}**). The runner-up is **{second['approach']}** (mean **{second['mean_PR_AUC']:.6f}**). Their mean difference is **{gap:.6f}**; the larger of their fold PR-AUC standard deviations is **{comparison_sd:.6f}**. The difference is {'less' if near_tie else 'not less'} than one fold standard deviation, so this is {'a near-tie' if near_tie else 'not a near-tie'}; the best approach is still selected by the stated mean-PR-AUC criterion.

Per-fold PR-AUC values:

{markdown_table(per_fold)}
"""
    report_path = ROOT / "reports" / "partB_cancel_risk.md"
    old_report = report_path.read_text(encoding="utf-8") if report_path.exists() else "# Part B Stage 2 — Cancellation-risk classification\n"
    report_path.write_text(replace_task_section(old_report, section), encoding="utf-8")

    print(f"Shared folds: {len(shared_folds)} stratified folds, shuffle=True, random_state=42")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"Best by mean PR-AUC: {best_name}; runner-up gap={gap:.6f}; near_tie={near_tie}")
    print(f"Report updated: {report_path}")


if __name__ == "__main__":
    main()
