"""Step 18: train the cancellation challenger with weighted BCE and Adam."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.neural_challenger import CancelRiskMLP  # noqa: E402

TARGET = "cancelled"
SEED = 42
EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 0.001


def dense_float32(values) -> np.ndarray:
    if sparse.issparse(values):
        values = values.toarray()
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Preprocessed features must be finite two-dimensional arrays.")
    return array


def replace_task_section(report: str, section: str) -> str:
    match = re.search(r"(?m)^## Task 18:[^\n]*", report)
    if match is None:
        return report.rstrip() + "\n\n" + section.rstrip() + "\n"
    next_heading = re.search(r"(?m)^## Task \d+:", report[match.end():])
    end = match.end() + next_heading.start() if next_heading else len(report)
    return report[:match.start()] + section.rstrip() + "\n\n" + report[end:].lstrip("\n")


def main() -> None:
    torch.manual_seed(SEED)
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    if TARGET not in train or TARGET not in test:
        raise ValueError("Both Stage 2 splits must contain the cancellation target.")

    y_train_np = train[TARGET].astype(np.float32).to_numpy().reshape(-1, 1)
    X_train_raw = train.drop(columns=[TARGET])
    X_test_raw = test.drop(columns=[TARGET])

    stage2_pipeline = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    if [name for name, _ in stage2_pipeline.steps] != ["features", "preprocess", "model"]:
        raise ValueError("Saved Stage 2 cancellation pipeline has an unexpected structure.")
    fitted_preprocessing = stage2_pipeline[:-1]
    X_train_np = dense_float32(fitted_preprocessing.transform(X_train_raw))
    X_test_np = dense_float32(fitted_preprocessing.transform(X_test_raw))
    if X_train_np.shape[1] != X_test_np.shape[1]:
        raise AssertionError("Train and test feature counts differ.")

    negatives = int((y_train_np == 0).sum())
    positives = int((y_train_np == 1).sum())
    if positives == 0:
        raise ValueError("Positive training examples are required for positive-class weighting.")
    positive_weight = negatives / positives

    model = CancelRiskMLP(int(X_train_np.shape[1]))
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([positive_weight], dtype=torch.float32)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    X_train = torch.from_numpy(X_train_np)
    y_train = torch.from_numpy(y_train_np)
    shuffle_generator = torch.Generator().manual_seed(SEED)
    epoch_losses: list[float] = []
    optimizer_updates = 0

    model.train()
    for _ in range(EPOCHS):
        permutation = torch.randperm(len(X_train), generator=shuffle_generator)
        weighted_loss_total = 0.0
        for start in range(0, len(X_train), BATCH_SIZE):
            indices = permutation[start:start + BATCH_SIZE]
            batch_x = X_train[indices]
            batch_y = y_train[indices]
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            if not torch.isfinite(loss):
                raise AssertionError("Training loss became non-finite.")
            loss.backward()
            optimizer.step()
            optimizer_updates += 1
            weighted_loss_total += loss.item() * len(indices)
        epoch_losses.append(weighted_loss_total / len(X_train))

    model.eval()
    report_path = ROOT / "reports" / "partB_neural_challenger.md"
    report = report_path.read_text(encoding="utf-8")
    section = f"""## Task 18: Class-weighted binary loss and Adam training

The Stage 2 train/test splits and the already-fitted feature builder and preprocessor from models/cancel_pipeline.joblib were reused; preprocessing was not refitted. Dense float32 feature shapes were training {X_train_np.shape} and test {X_test_np.shape}. Test features were transformed for split parity and were not used in training.

The training labels contain {negatives:,} non-cancelled orders and {positives:,} cancelled orders. The positive-class weight was derived from training labels only: negatives / positives = {negatives} / {positives} = {positive_weight:.6f}.

The network returns a single logit. Training used torch.nn.BCEWithLogitsLoss(pos_weight={positive_weight:.6f}), which applies sigmoid internally, and torch.optim.Adam with learning rate {LEARNING_RATE}. Reproducible training settings were seed {SEED}, {EPOCHS} epochs, and batch size {BATCH_SIZE}. The optimizer performed {optimizer_updates:,} parameter updates. Final-epoch weighted training loss was {epoch_losses[-1]:.6f}. No test labels or test metrics were used for fitting.
"""
    report_path.write_text(replace_task_section(report, section), encoding="utf-8")

    print(f"Stage 2 train dense shape: {X_train_np.shape}")
    print(f"Stage 2 test dense shape: {X_test_np.shape}")
    print(f"Training class counts: negative={negatives}, positive={positives}")
    print(f"Positive-class weight (negative/positive): {positive_weight:.6f}")
    print(f"Loss: {type(criterion).__name__}")
    print(f"Optimizer: {type(optimizer).__name__}; learning_rate={LEARNING_RATE}")
    print(f"Training: epochs={EPOCHS}, batch_size={BATCH_SIZE}, seed={SEED}")
    print(f"Optimizer updates: {optimizer_updates}")
    print(f"Final epoch weighted training loss: {epoch_losses[-1]:.6f}")
    print(f"Updated report: {report_path}")


if __name__ == "__main__":
    main()
