"""Task 20 early stopping and checkpoint parity workflow."""
from __future__ import annotations

import copy
import hashlib
import re
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MAX_EPOCHS = 60
SCHEDULER_PATIENCE = 3
EARLY_STOPPING_PATIENCE = 8


def dense_float32(values):
    if sparse.issparse(values):
        values = values.toarray()
    result = np.asarray(values, dtype=np.float32)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError("Expected finite dense feature matrix.")
    return result


def update_report(report, section):
    match = re.search(r"(?m)^## Task 20:[^\n]*", report)
    if match is None:
        return report.rstrip() + "\n\n" + section.rstrip() + "\n"
    next_heading = re.search(r"(?m)^## Task \d+:", report[match.end():])
    end = match.end() + next_heading.start() if next_heading else len(report)
    return report[:match.start()] + section.rstrip() + "\n\n" + report[end:].lstrip("\n")


def main():
    from src.models.neural_challenger import CancelRiskMLP

    split_path = ROOT / "models" / "cancel_risk_neural_challenger_step19.pt"
    split = torch.load(split_path, map_location="cpu", weights_only=False)
    cfg = split["config"]
    seed = int(cfg["seed"])
    batch_size = int(cfg["batch_size"])
    learning_rate = float(cfg["learning_rate"])
    train_idx = np.asarray(split["train_indices"], dtype=np.int64)
    val_idx = np.asarray(split["validation_indices"], dtype=np.int64)

    torch.manual_seed(seed)
    train = pd.read_csv(ROOT / "data" / "train.csv")
    y = train["cancelled"].astype(np.int64).to_numpy()
    pipeline = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    if [name for name, _ in pipeline.steps] != ["features", "preprocess", "model"]:
        raise ValueError("Unexpected Stage 2 pipeline structure.")
    X = dense_float32(pipeline[:-1].transform(train.drop(columns=["cancelled"])))
    feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
    if len(feature_names) != X.shape[1] or X.shape[1] != int(split["input_features"]):
        raise AssertionError("Feature order/count differs from Step 19.")
    if set(train_idx).intersection(val_idx) or len(train_idx) + len(val_idx) != len(y):
        raise AssertionError("Step 19 split indices are invalid.")

    fit_y = y[train_idx]
    val_y = y[val_idx]
    pos_weight = float((fit_y == 0).sum() / (fit_y == 1).sum())
    if not np.isclose(pos_weight, float(split["positive_weight"]), rtol=0, atol=1e-12):
        raise AssertionError("Step 19 positive-class weight changed.")

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X[train_idx]),
            torch.from_numpy(fit_y.astype(np.float32).reshape(-1, 1)),
        ),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X[val_idx]),
            torch.from_numpy(val_y.astype(np.float32).reshape(-1, 1)),
        ),
        batch_size=batch_size,
        shuffle=False,
    )

    model = CancelRiskMLP(X.shape[1])
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=SCHEDULER_PATIENCE
    )

    rows = []
    best_score = float("-inf")
    best_epoch = 0
    best_state = None
    stale = 0
    lr_changes = []
    stop_reason = "Reached max_epochs=60."

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        epoch_lr = float(optimizer.param_groups[0]["lr"])
        loss_sum = 0.0
        seen = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(xb)
            seen += len(xb)
        train_loss = loss_sum / seen

        model.eval()
        scores = []
        labels = []
        with torch.no_grad():
            for xb, yb in val_loader:
                scores.append(torch.sigmoid(model(xb)).cpu())
                labels.append(yb.cpu())
        probabilities = torch.cat(scores).numpy().ravel()
        labels = torch.cat(labels).numpy().ravel()
        pr_auc = float(average_precision_score(labels, probabilities))
        rows.append((epoch, train_loss, pr_auc, epoch_lr))

        improved = pr_auc > best_score
        if improved:
            best_score = pr_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1

        lr_before = float(optimizer.param_groups[0]["lr"])
        scheduler.step(pr_auc)
        lr_after = float(optimizer.param_groups[0]["lr"])
        if lr_after < lr_before:
            lr_changes.append((epoch, lr_before, lr_after))
        if stale >= EARLY_STOPPING_PATIENCE:
            stop_reason = (
                "Early stopping: validation PR-AUC did not improve for "
                f"{EARLY_STOPPING_PATIENCE} consecutive epochs."
            )
            break

    if best_state is None:
        raise AssertionError("No best model weights were retained.")
    model.load_state_dict(best_state)
    model.eval()
    val_x = torch.from_numpy(X[val_idx])
    with torch.no_grad():
        captured = model(val_x).cpu()

    output_path = ROOT / "models" / "cancel_mlp.pt"
    torch.save(model.state_dict(), output_path)
    fresh = CancelRiskMLP(X.shape[1])
    fresh.load_state_dict(torch.load(output_path, map_location="cpu", weights_only=True))
    fresh.eval()
    with torch.no_grad():
        reloaded = fresh(val_x).cpu()
    max_diff = float((captured - reloaded).abs().max().item())
    parity = torch.allclose(captured, reloaded, atol=1e-6, rtol=0)
    assert parity, f"Reloaded validation logits differ; max abs diff={max_diff:.9g}"

    lr_text = (
        "; ".join(f"after epoch {e}: {old:.8g} -> {new:.8g}" for e, old, new in lr_changes)
        if lr_changes else "No learning-rate reductions occurred."
    )
    feature_order_hash = hashlib.sha256("\n".join(str(name) for name in feature_names).encode("utf-8")).hexdigest()
    table = [
        "| Epoch | Training loss | Validation PR-AUC | Learning rate used |",
        "|---:|---:|---:|---:|",
    ]
    table += [f"| {e} | {loss:.6f} | {ap:.6f} | {lr:.8g} |" for e, loss, ap, lr in rows]
    report_path = ROOT / "reports" / "partB_neural_challenger.md"
    report = report_path.read_text(encoding="utf-8")
    section = f"""## Task 20: Scheduler and early stopping

Task 20 reused the Stage 2 fitted preprocessing and Step 19 split indices. Only data/train.csv was read; test data was not accessed. The same Step 17 feature order was verified ({X.shape[1]} features). A fresh model was initialized so monitoring starts at epoch 1.

ReduceLROnPlateau settings: mode=max, factor=0.5, patience=3. Early stopping monitors validation PR-AUC with patience=8; maximum epochs=60. Learning rates below are those used during each epoch. LR changes: {lr_text}

Best epoch: {best_epoch}; best validation PR-AUC: {best_score:.6f}; epochs completed: {len(rows)}. Stopping reason: {stop_reason}

| Epoch | Training loss | Validation PR-AUC | Learning rate used |
|---:|---:|---:|---:|
{chr(10).join(table[2:])}

Best weights were restored before capturing validation logits in eval mode with gradients disabled. The state_dict was saved to models/cancel_mlp.pt, reloaded into a fresh identical model, and parity was asserted with atol=1e-6, rtol=0. Maximum absolute logit difference: {max_diff:.9g}; assertion passed: {parity}.

The fitted preprocessing and Step 19 split checkpoint remain unchanged for Step 21. Ordered feature-name SHA-256: {feature_order_hash}.
"""
    report_path.write_text(update_report(report, section), encoding="utf-8")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation PR-AUC: {best_score:.6f}")
    print(f"Epochs completed: {len(rows)}")
    print(f"Learning-rate changes: {lr_text}")
    print(f"Stopping reason: {stop_reason}")
    print(f"Saved checkpoint: {output_path}")
    print(f"Maximum logits difference: {max_diff:.9g}")
    print(f"Reload assertion passed: {parity}")
    print(f"Updated report: {report_path}")


if __name__ == "__main__":
    main()
