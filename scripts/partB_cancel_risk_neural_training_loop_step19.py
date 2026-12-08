"""Step 19: train with mini-batches and evaluate on a stratified validation holdout."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import partB_cancel_risk_neural_training_setup_step18 as step18  # noqa: E402
from src.models.neural_challenger import CancelRiskMLP  # noqa: E402

TARGET = "cancelled"
VALIDATION_FRACTION = 0.20
BATCH_SIZE = 256
SEED = step18.SEED
EPOCHS = step18.EPOCHS
LEARNING_RATE = step18.LEARNING_RATE


def dense_float32(values) -> np.ndarray:
    if sparse.issparse(values):
        values = values.toarray()
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Preprocessed features must be finite two-dimensional arrays.")
    return array


def replace_task_section(report: str, section: str) -> str:
    match = re.search(r"(?m)^## Task 19:[^\n]*", report)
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

    y = train[TARGET].astype(np.int64).to_numpy()
    X_raw = train.drop(columns=[TARGET])
    X_test_raw = test.drop(columns=[TARGET])

    stage2_pipeline = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    if [name for name, _ in stage2_pipeline.steps] != ["features", "preprocess", "model"]:
        raise ValueError("Saved Stage 2 cancellation pipeline has an unexpected structure.")
    fitted_preprocessing = stage2_pipeline[:-1]
    X = dense_float32(fitted_preprocessing.transform(X_raw))
    X_test = dense_float32(fitted_preprocessing.transform(X_test_raw))
    if X.shape[1] != X_test.shape[1]:
        raise AssertionError("Stage 2 train and test feature counts differ.")

    all_indices = np.arange(len(y))
    train_indices, validation_indices = train_test_split(
        all_indices,
        test_size=VALIDATION_FRACTION,
        stratify=y,
        random_state=SEED,
    )
    X_fit = torch.from_numpy(X[train_indices])
    y_fit = torch.from_numpy(y[train_indices].astype(np.float32).reshape(-1, 1))
    X_validation = torch.from_numpy(X[validation_indices])
    y_validation = torch.from_numpy(y[validation_indices].astype(np.float32).reshape(-1, 1))

    fit_negatives = int((y[train_indices] == 0).sum())
    fit_positives = int((y[train_indices] == 1).sum())
    validation_negatives = int((y[validation_indices] == 0).sum())
    validation_positives = int((y[validation_indices] == 1).sum())
    if fit_positives == 0:
        raise ValueError("Training partition needs positive cancellation examples.")
    positive_weight = fit_negatives / fit_positives

    train_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        TensorDataset(X_fit, y_fit),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_generator,
    )
    validation_loader = DataLoader(
        TensorDataset(X_validation, y_validation),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # Fresh Step 17 initialization: Step 18's full-training run is not reused,
    # because it has already seen rows that belong to this validation holdout.
    model = CancelRiskMLP(int(X.shape[1]))
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([positive_weight], dtype=torch.float32)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    epoch_train_losses: list[float] = []
    optimizer_updates = 0
    for _ in range(EPOCHS):
        model.train()
        loss_total = 0.0
        rows_seen = 0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            if not torch.isfinite(loss):
                raise AssertionError("Training loss became non-finite.")
            loss.backward()
            optimizer.step()
            optimizer_updates += 1
            loss_total += loss.item() * len(batch_x)
            rows_seen += len(batch_x)
        epoch_train_losses.append(loss_total / rows_seen)

    model.eval()
    validation_loss_total = 0.0
    validation_rows_seen = 0
    with torch.no_grad():
        for batch_x, batch_y in validation_loader:
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            if not torch.isfinite(loss):
                raise AssertionError("Validation loss became non-finite.")
            validation_loss_total += loss.item() * len(batch_x)
            validation_rows_seen += len(batch_x)
    validation_loss = validation_loss_total / validation_rows_seen

    checkpoint_path = ROOT / "models" / "cancel_risk_neural_challenger_step19.pt"
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "input_features": int(X.shape[1]),
        "positive_weight": float(positive_weight),
        "validation_loss": float(validation_loss),
        "epoch_train_losses": epoch_train_losses,
        "train_indices": train_indices.tolist(),
        "validation_indices": validation_indices.tolist(),
        "config": {
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "validation_fraction": VALIDATION_FRACTION,
        },
    }
    torch.save(checkpoint, checkpoint_path)

    report_path = ROOT / "reports" / "partB_neural_challenger.md"
    report = report_path.read_text(encoding="utf-8")
    section = f"""## Task 19: Mini-batch training and validation

Step 17's dense Stage 2 features were regenerated with the already-fitted Stage 2 preprocessing. Their shapes are training {X.shape} and held-out test {X_test.shape}; preprocessing was not refitted. Step 18's loss and Adam settings were reused. Its trained weights were not reused because that run saw the full training set, including rows assigned to this validation holdout; a fresh Step 17 model was initialized for this leakage-safe validation run.

A stratified split of the Stage 2 training rows used test_size={VALIDATION_FRACTION:.2f} and random_state={SEED}: model-fit rows={len(train_indices):,} (class 0={fit_negatives:,}, class 1={fit_positives:,}); validation rows={len(validation_indices):,} (class 0={validation_negatives:,}, class 1={validation_positives:,}). The positive-class weight was computed from the model-fit partition only: {fit_negatives} / {fit_positives} = {positive_weight:.6f}.

The training DataLoader used batch_size={BATCH_SIZE} and shuffle=True. Each batch followed the required order: optimizer.zero_grad(), forward pass, loss calculation, backward pass, optimizer.step(). Step 18's {EPOCHS}-epoch schedule, Adam learning rate {LEARNING_RATE}, and weighted BCEWithLogitsLoss were reused. Total optimizer updates: {optimizer_updates:,}; final epoch weighted training loss: {epoch_train_losses[-1]:.6f}.

Validation used a DataLoader with shuffle=False. The model was set to evaluation mode and validation ran inside torch.no_grad(), with no optimizer updates. Weighted validation BCE loss: {validation_loss:.6f}. The Stage 2 test split was not used for fitting or validation.

The trained model state, optimizer state, split indices, weighting value, and configuration were saved to models/cancel_risk_neural_challenger_step19.pt for the next stage.
"""
    report_path.write_text(replace_task_section(report, section), encoding="utf-8")

    print(f"Dense Stage 2 train/test shapes: {X.shape} / {X_test.shape}")
    print(
        f"Fit split: n={len(train_indices)}, class0={fit_negatives}, "
        f"class1={fit_positives}; validation: n={len(validation_indices)}, "
        f"class0={validation_negatives}, class1={validation_positives}"
    )
    print(f"Positive weight from fit split: {positive_weight:.6f}")
    print(f"Training DataLoader: batch_size={BATCH_SIZE}, shuffle=True")
    print(f"Validation DataLoader: batch_size={BATCH_SIZE}, shuffle=False")
    print(f"Epochs={EPOCHS}; Adam learning_rate={LEARNING_RATE}; updates={optimizer_updates}")
    print(f"Final training loss={epoch_train_losses[-1]:.6f}")
    print(f"Weighted validation BCE loss (no gradients)={validation_loss:.6f}")
    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Updated report: {report_path}")


if __name__ == "__main__":
    main()
