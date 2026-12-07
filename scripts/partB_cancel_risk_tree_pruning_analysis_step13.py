"""Reproduce Stage 2 Task 13 tree/pruning analysis and update its report section.

Run from any directory with the project environment:
    python scripts/partB_cancel_risk_tree_pruning_analysis_step13.py

Pruning is selected by stratified cross-validation on data/train.csv only.
data/test.csv is loaded only for the requested final reporting metrics.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.eta import make_eta_pipeline  # noqa: E402

TARGET = "cancelled"


def replace_task_section(report_text: str, section: str) -> str:
    """Replace Task 13 while preserving all other task sections."""
    marker = "## Task 13: Interpretable tree and pruning"
    start = report_text.find(marker)
    if start < 0:
        return report_text.rstrip() + "\n\n" + section.rstrip() + "\n"
    following = re.search(r"(?m)^## Task \d+:", report_text[start + len(marker) :])
    end = start + len(marker) + following.start() if following else len(report_text)
    return report_text[:start] + section.rstrip() + "\n\n" + report_text[end:].lstrip("\n")


def main() -> None:
    train = pd.read_csv(ROOT / "data" / "train.csv")
    y_train = train[TARGET].astype(int)
    X_train = train.drop(columns=[TARGET])
    # No-target frequency counts are learned from the Part A training split.
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    # Choose pruning settings on the training split only; reuse identical folds
    # for each candidate configuration.
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(splitter.split(X_train, y_train))
    candidates = [(depth, leaf) for depth in (3, 4, 5, 6, 8) for leaf in (10, 20, 40)]
    cv_rows = []
    for depth, leaf in candidates:
        candidate = make_eta_pipeline(
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=depth,
                min_samples_leaf=leaf,
                random_state=42,
            ),
            freq_counts,
            linear_family=False,
        )
        scores = cross_val_score(
            candidate,
            X_train,
            y_train,
            cv=folds,
            scoring="average_precision",
            n_jobs=1,
            error_score="raise",
        )
        cv_rows.append(
            {
                "max_depth": depth,
                "min_samples_leaf": leaf,
                "mean_CV_PR_AUC": float(scores.mean()),
                "fold_PR_AUC_SD": float(scores.std(ddof=1)),
            }
        )
    cv_table = pd.DataFrame(cv_rows).sort_values(
        ["mean_CV_PR_AUC", "max_depth", "min_samples_leaf"],
        ascending=[False, True, True],
        kind="stable",
    ).reset_index(drop=True)
    best_depth = int(cv_table.iloc[0]["max_depth"])
    best_leaf = int(cv_table.iloc[0]["min_samples_leaf"])
    best_cv_ap = float(cv_table.iloc[0]["mean_CV_PR_AUC"])

    # No growth limits on this reference tree: max_depth=None and leaf size 1.
    unpruned = make_eta_pipeline(
        DecisionTreeClassifier(criterion="gini", max_depth=None, min_samples_leaf=1, random_state=42),
        freq_counts,
        linear_family=False,
    ).fit(X_train, y_train)
    pruned = make_eta_pipeline(
        DecisionTreeClassifier(
            criterion="gini",
            max_depth=best_depth,
            min_samples_leaf=best_leaf,
            random_state=42,
        ),
        freq_counts,
        linear_family=False,
    ).fit(X_train, y_train)

    train_unpruned_ap = float(average_precision_score(y_train, unpruned.predict_proba(X_train)[:, 1]))
    train_pruned_ap = float(average_precision_score(y_train, pruned.predict_proba(X_train)[:, 1]))

    # Root Gini is calculated independently from the training class counts.
    class_counts = y_train.value_counts().reindex([0, 1], fill_value=0).to_numpy(dtype=float)
    class_proportions = class_counts / class_counts.sum()
    gini_hand = float(1.0 - np.square(class_proportions).sum())
    gini_unpruned = float(unpruned.named_steps["model"].tree_.impurity[0])
    gini_pruned = float(pruned.named_steps["model"].tree_.impurity[0])
    np.testing.assert_allclose(gini_hand, gini_unpruned, rtol=0, atol=1e-9)
    np.testing.assert_allclose(gini_hand, gini_pruned, rtol=0, atol=1e-9)

    tree_features = pruned.named_steps["features"].transform(X_train)
    feature_names = pruned.named_steps["preprocess"].get_feature_names_out(
        input_features=tree_features.columns
    )
    rules = export_text(
        pruned.named_steps["model"],
        feature_names=list(feature_names),
        max_depth=4,
        decimals=3,
    )

    # Test data is first loaded after pruning configuration and final training fits.
    test = pd.read_csv(ROOT / "data" / "test.csv")
    y_test = test[TARGET].astype(int)
    X_test = test.drop(columns=[TARGET])
    test_unpruned_ap = float(average_precision_score(y_test, unpruned.predict_proba(X_test)[:, 1]))
    test_pruned_ap = float(average_precision_score(y_test, pruned.predict_proba(X_test)[:, 1]))
    unpruned_gap = train_unpruned_ap - test_unpruned_ap
    pruned_gap = train_pruned_ap - test_pruned_ap
    gap_change = pruned_gap - unpruned_gap

    def table(frame: pd.DataFrame) -> str:
        lines = [
            "| " + " | ".join(map(str, frame.columns)) + " |",
            "| " + " | ".join(["---"] * len(frame.columns)) + " |",
        ]
        for row in frame.itertuples(index=False, name=None):
            cells = [f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    cv_results = pd.DataFrame(cv_rows).sort_values(
        ["max_depth", "min_samples_leaf"], kind="stable"
    ).reset_index(drop=True)
    section = f"""## Task 13: Interpretable tree and pruning

The unpruned reference is a Gini decision tree with no depth or leaf-size restriction (`max_depth=None`, `min_samples_leaf=1`). The pruned tree uses `max_depth={best_depth}` and `min_samples_leaf={best_leaf}`, selected by mean average precision (PR-AUC) over five stratified folds of `data/train.csv` (`shuffle=True`, `random_state=42`). The test set was not used to select these settings; it was read only after selection for the requested test PR-AUC figures.

| Tree | Training PR-AUC | Test PR-AUC | Train–test gap |
|---|---:|---:|---:|
| Unpruned | {train_unpruned_ap:.6f} | {test_unpruned_ap:.6f} | {unpruned_gap:.6f} |
| Pruned | {train_pruned_ap:.6f} | {test_pruned_ap:.6f} | {pruned_gap:.6f} |

The train–test PR-AUC gap {'decreased' if gap_change < 0 else 'increased' if gap_change > 0 else 'did not change'} by **{abs(gap_change):.6f}** after pruning.

The training root has class counts {int(class_counts[0])} for class 0 and {int(class_counts[1])} for class 1, giving proportions {class_proportions[0]:.8f} and {class_proportions[1]:.8f}. By hand, root Gini is `1 - sum(p_k**2)` = **{gini_hand:.12f}**. The library root impurities are **{gini_unpruned:.12f}** (unpruned) and **{gini_pruned:.12f}** (pruned); both `assert_allclose` checks passed with absolute tolerance 1e-9.

The shared preprocessing pipeline scales numeric inputs before fitting the tree, so numeric thresholds in the printed rules are standardized values (in standard-deviation units), not raw kilometres, INR, or minutes; one-hot indicators remain 0/1.

Pruned tree rules (exported to a maximum depth of 4):

```text
{rules.rstrip()}
```

Training-only pruning candidate results:

{table(cv_results)}
"""
    report_path = ROOT / "reports" / "partB_cancel_risk.md"
    report = report_path.read_text(encoding="utf-8")
    report_path.write_text(replace_task_section(report, section), encoding="utf-8")

    print(f"Selected pruning settings: max_depth={best_depth}, min_samples_leaf={best_leaf}, CV PR-AUC={best_cv_ap:.6f}")
    print(f"Unpruned train/test PR-AUC: {train_unpruned_ap:.6f}/{test_unpruned_ap:.6f}; gap={unpruned_gap:.6f}")
    print(f"Pruned train/test PR-AUC: {train_pruned_ap:.6f}/{test_pruned_ap:.6f}; gap={pruned_gap:.6f}; gap_change={gap_change:.6f}")
    print(f"Root Gini hand={gini_hand:.12f}; unpruned={gini_unpruned:.12f}; pruned={gini_pruned:.12f}; assertions=PASS")
    print("Pruned rules (max_depth=4):")
    print(rules)
    print(f"Updated only Task 13 in {report_path}")


if __name__ == "__main__":
    main()
