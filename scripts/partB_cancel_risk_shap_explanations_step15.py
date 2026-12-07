"""Generate Stage 2 Task 15 SHAP explanations for the XGBoost candidate.

Run from any directory with the project environment:
    python scripts/partB_cancel_risk_shap_explanations_step15.py

XGBoost is fit on data/train.csv only. Global mean-absolute SHAP importance is
computed on training rows; the three requested local explanations are for
selected test rows. The test set is not used to select or tune a model.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.eta import make_eta_pipeline  # noqa: E402

TARGET = "cancelled"


def matrix_for_shap(matrix):
    """SHAP and feature names are more reliable with a dense numeric matrix."""
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def positive_class_values(explanation) -> np.ndarray:
    values = np.asarray(explanation.values)
    if values.ndim == 3:
        if values.shape[-1] != 2:
            raise ValueError(f"Unexpected SHAP output shape: {values.shape}")
        values = values[:, :, 1]
    if values.ndim != 2:
        raise ValueError(f"Expected a 2D binary-class SHAP matrix, got {values.shape}")
    return values


def base_value_for(explanation, row: int) -> float:
    bases = np.asarray(explanation.base_values)
    if bases.ndim == 0:
        return float(bases)
    if bases.ndim == 1:
        return float(bases[row])
    if bases.ndim == 2:
        return float(bases[row, 1] if bases.shape[1] == 2 else bases[row, 0])
    raise ValueError(f"Unexpected SHAP base-value shape: {bases.shape}")


def replace_task_section(report_text: str, section: str) -> str:
    marker = "## Task 15: Explanation with SHAP"
    start = report_text.find(marker)
    if start < 0:
        return report_text.rstrip() + "\n\n" + section.rstrip() + "\n"
    next_heading = re.search(r"(?m)^## Task \d+:", report_text[start + len(marker) :])
    end = start + len(marker) + next_heading.start() if next_heading else len(report_text)
    return report_text[:start] + section.rstrip() + "\n\n" + report_text[end:].lstrip("\n")


def main() -> None:
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    y_train = train[TARGET].astype(int).to_numpy()
    X_train = train.drop(columns=[TARGET])
    X_test = test.drop(columns=[TARGET])
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    n_negative = int((y_train == 0).sum())
    n_positive = int((y_train == 1).sum())
    scale_pos_weight = n_negative / n_positive
    estimator = XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=1,
        eval_metric="logloss",
    )
    pipeline = make_eta_pipeline(estimator, freq_counts, linear_family=False)
    pipeline.fit(X_train, y_train)

    feature_step = pipeline.named_steps["features"]
    preprocessing = pipeline.named_steps["preprocess"]
    xgb_model = pipeline.named_steps["model"]
    train_features = matrix_for_shap(
        preprocessing.transform(feature_step.transform(X_train))
    )
    test_features = matrix_for_shap(
        preprocessing.transform(feature_step.transform(X_test))
    )
    feature_names = preprocessing.get_feature_names_out().astype(str)
    if train_features.shape[1] != len(feature_names):
        raise AssertionError("Transformed feature names do not match the matrix width.")

    explainer = shap.TreeExplainer(xgb_model)
    train_explanation = explainer(train_features)
    train_shap = positive_class_values(train_explanation)
    if train_shap.shape != train_features.shape:
        raise AssertionError("Training SHAP values do not align with transformed features.")
    global_importance = np.mean(np.abs(train_shap), axis=0)
    order = np.argsort(-global_importance, kind="stable")[:5]

    test_probability = pipeline.predict_proba(X_test)[:, 1]
    if not np.isfinite(test_probability).all():
        raise AssertionError("XGBoost produced non-finite test probabilities.")
    median_probability = float(np.median(test_probability))
    selected_rows = [
        ("Highest predicted risk", int(np.argmax(test_probability))),
        ("Nearest to median predicted risk", int(np.argmin(np.abs(test_probability - median_probability)))),
        ("Lowest predicted risk", int(np.argmin(test_probability))),
    ]

    # SHAP for the test rows is explanatory only; it does not change model choice.
    local_explanation = explainer(test_features)
    local_shap = positive_class_values(local_explanation)
    raw_margin = np.asarray(xgb_model.predict(test_features, output_margin=True)).reshape(-1)
    if len(raw_margin) != len(test):
        raise AssertionError("XGBoost raw margins do not align with test rows.")

    global_lines = [
        "| Rank | Feature | Mean absolute SHAP value (log-odds) |",
        "|---:|---|---:|",
    ]
    for rank, column in enumerate(order, start=1):
        global_lines.append(
            f"| {rank} | `{feature_names[column]}` | {global_importance[column]:.8f} |"
        )

    local_sections = []
    for description, row in selected_rows:
        values = local_shap[row]
        base = base_value_for(local_explanation, row)
        reconstructed_margin = base + float(values.sum())
        difference = abs(reconstructed_margin - float(raw_margin[row]))
        if difference > 1e-4:
            raise AssertionError(
                f"SHAP additivity failed for test row {row}: {difference:.8g} > 1e-4"
            )
        top = np.argsort(-np.abs(values), kind="stable")[:3]
        contribution_rows = []
        for column in top:
            value = float(values[column])
            contribution_rows.append(
                f"| `{feature_names[column]}` | {value:+.8f} | "
                f"{'raises' if value > 0 else 'lowers' if value < 0 else 'does not shift'} the model log-odds |"
            )
        ups = [feature_names[c] for c in top if values[c] > 0]
        downs = [feature_names[c] for c in top if values[c] < 0]
        order_id = test.iloc[row]["order_id"] if "order_id" in test.columns else row
        risk = float(test_probability[row])
        if ups and downs:
            movement = f"`{', '.join(ups)}` push the score upward while `{', '.join(downs)}` pull it downward"
        elif ups:
            movement = f"`{', '.join(ups)}` push the score upward"
        elif downs:
            movement = f"`{', '.join(downs)}` pull the score downward"
        else:
            movement = "the three largest feature contributions are near zero"
        if description.startswith("Highest"):
            action = "Operations could prioritize a confirmation call for review."
        elif description.startswith("Nearest"):
            action = "This order is near the model's middle risk level, so it is not an extreme-risk case."
        else:
            action = "This order is a lower-priority case for proactive confirmation based on this model."
        sentence = (
            f"The model assigns this order a {risk:.1%} cancellation risk; {movement}, "
            f"so {action.lower()}"
        )
        local_sections.append(
            f"### {description}\n\n"
            f"Test order `{order_id}` has predicted cancellation risk **{risk:.6f}** "
            f"(median test risk **{median_probability:.6f}**). The SHAP base value is "
            f"**{base:+.8f} log-odds**; its full SHAP sum reconstructs raw margin "
            f"**{raw_margin[row]:+.8f}** with absolute difference **{difference:.2e}**.\n\n"
            "| Top feature contribution | SHAP contribution (log-odds) | Direction |\n"
            "|---|---:|---|\n"
            + "\n".join(contribution_rows)
            + f"\n\n{sentence}."
        )

    section = f"""## Task 15: Explanation with SHAP

Step 12 selected default logistic regression by mean cross-validated PR-AUC, so XGBoost was fitted separately for this task as the required tree-based explainer. It used the Step 12 XGBoost settings and the training-label ratio `scale_pos_weight = n_negative / n_positive = {scale_pos_weight:.8f}` ({n_negative} / {n_positive}); it was fit on `data/train.csv` only. No model settings or thresholds were selected with test data. The global ranking below uses mean absolute SHAP values across training rows; the three local explanations use only the requested test orders. SHAP values and the base value are in raw log-odds units for the cancelled class, not probabilities. These are model explanations, not evidence that a feature causes cancellation.

| Rank | Feature | Mean absolute SHAP value (log-odds) |
|---:|---|---:|
{chr(10).join(global_lines[2:])}

The TreeExplainer additivity check for each displayed order uses **all transformed features**: base value plus the full SHAP sum must equal `XGBClassifier.predict(..., output_margin=True)` within `1e-4`. The table lists only the three largest absolute contributions for readability.

{chr(10).join(local_sections)}
"""
    report_path = ROOT / "reports" / "partB_cancel_risk.md"
    old = report_path.read_text(encoding="utf-8")
    report_path.write_text(replace_task_section(old, section), encoding="utf-8")

    print(f"Training rows explained globally: {len(train)}")
    print(f"SHAP top five: {[(str(feature_names[c]), float(global_importance[c])) for c in order]}")
    for description, row in selected_rows:
        print(
            f"{description}: order_id={test.iloc[row].get('order_id', row)}, "
            f"risk={test_probability[row]:.6f}, margin={raw_margin[row]:.8f}, "
            f"additivity_abs_error={abs(base_value_for(local_explanation, row) + local_shap[row].sum() - raw_margin[row]):.3e}"
        )
    print(f"Updated report: {report_path}")


if __name__ == "__main__":
    main()
