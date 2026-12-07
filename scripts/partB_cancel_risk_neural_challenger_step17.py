"""Prepare Stage 2 dense arrays and verify Step 17 model parameter counts."""
from __future__ import annotations
import re
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.neural_challenger import CancelRiskMLP, parameter_count_formula  # noqa: E402

TARGET = "cancelled"

def dense_float32(values) -> np.ndarray:
    if sparse.issparse(values):
        values = values.toarray()
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Preprocessed features must be a finite two-dimensional matrix.")
    return array

def replace_task_section(report: str, section: str) -> str:
    match = re.search(r"(?m)^## Task 17:[^\n]*", report)
    if match is None:
        return report.rstrip() + "\n\n" + section.rstrip() + "\n"
    next_heading = re.search(r"(?m)^## Task \d+:", report[match.end():])
    end = match.end() + next_heading.start() if next_heading else len(report)
    return report[:match.start()] + section.rstrip() + "\n\n" + report[end:].lstrip("\n")

def main() -> None:
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    if TARGET not in train or TARGET not in test:
        raise ValueError("Both Stage 2 splits must contain the cancellation target.")
    X_train = train.drop(columns=[TARGET])
    X_test = test.drop(columns=[TARGET])

    pipeline_path = ROOT / "models" / "cancel_pipeline.joblib"
    stage2_pipeline = joblib.load(pipeline_path)
    expected_steps = ["features", "preprocess", "model"]
    if not hasattr(stage2_pipeline, "steps") or [name for name, _ in stage2_pipeline.steps] != expected_steps:
        raise ValueError("Saved Stage 2 cancellation pipeline has an unexpected structure.")

    # Apply already-fitted Stage 2 feature engineering and preprocessing, without refitting.
    fitted_preprocessing = stage2_pipeline[:-1]
    X_train_dense = dense_float32(fitted_preprocessing.transform(X_train))
    X_test_dense = dense_float32(fitted_preprocessing.transform(X_test))
    if X_train_dense.shape[1] != X_test_dense.shape[1]:
        raise AssertionError("Train and test feature counts differ.")

    input_features = int(X_train_dense.shape[1])
    model = CancelRiskMLP(input_features)
    formula_count = parameter_count_formula(input_features)
    pytorch_count = sum(p.numel() for p in model.parameters())
    assert formula_count == pytorch_count, (
        f"Parameter-count mismatch: formula={formula_count}, PyTorch={pytorch_count}"
    )

    linear_count = (input_features * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
    batch_norm_count = 2 * 64 + 2 * 32
    section = f"""## Task 17: PyTorch cancellation challenger architecture

The train and test splits were loaded from data/train.csv and data/test.csv. The saved Stage 2 cancellation pipeline (models/cancel_pipeline.joblib) supplied its already-fitted feature builder and preprocessing steps; these steps were not refitted. Both transformed splits were converted to dense float32 arrays.

| Dense split | Rows | Preprocessed features |
|---|---:|---:|
| Training | {X_train_dense.shape[0]} | {X_train_dense.shape[1]} |
| Test | {X_test_dense.shape[0]} | {X_test_dense.shape[1]} |

CancelRiskMLP subclasses torch.nn.Module. Its architecture is input ({input_features}) -> Linear(64) -> BatchNorm1d(64) -> ReLU -> Linear(32) -> BatchNorm1d(32) -> ReLU -> Linear(1). The output is one logit. Every linear layer uses He/Kaiming initialization; linear biases are initialized to zero.

Parameter count by formula: linear weights and biases = ({input_features} x 64 + 64) + (64 x 32 + 32) + (32 x 1 + 1) = {linear_count}; BatchNorm scale and shift = 2 x 64 + 2 x 32 = {batch_norm_count}; total = {formula_count}.

Parameter count by PyTorch: sum(p.numel() for p in model.parameters()) = {pytorch_count}. The required equality assertion passed: {formula_count} = {pytorch_count}.
"""
    report_path = ROOT / "reports" / "partB_neural_challenger.md"
    current = report_path.read_text(encoding="utf-8") if report_path.exists() else "# Part B - Neural-network challenger\n"
    report_path.write_text(replace_task_section(current, section), encoding="utf-8")

    print(f"Stage 2 train dense shape: {X_train_dense.shape}")
    print(f"Stage 2 test dense shape: {X_test_dense.shape}")
    print(f"Input features: {input_features}")
    print(f"Parameter count by formula: {formula_count}")
    print(f"Parameter count by PyTorch: {pytorch_count}")
    print(f"Equality assertion passed: {formula_count == pytorch_count}")
    print(f"Updated report: {report_path}")

if __name__ == "__main__":
    main()
