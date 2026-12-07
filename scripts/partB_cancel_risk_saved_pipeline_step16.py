"""Fit and validate the selected Stage 2 cancellation pipeline (Task 16).

Run from any directory with the project environment:
    python scripts/partB_cancel_risk_saved_pipeline_step16.py

The selected Step 12 model is default logistic regression. The saved threshold
is kept in models/cancel_threshold.json and applies to this pipeline.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import build_features  # noqa: E402
from src.models.eta import make_eta_pipeline  # noqa: E402

TARGET = "cancelled"
MAX_SIZE_BYTES = 25 * 1024 * 1024


def replace_task_section(report_text: str, section: str) -> str:
    marker = "## Task 16: Saved cancellation pipeline"
    start = report_text.find(marker)
    if start < 0:
        return report_text.rstrip() + "\n\n" + section.rstrip() + "\n"
    next_heading = re.search(r"(?m)^## Task \d+:", report_text[start + len(marker) :])
    end = start + len(marker) + next_heading.start() if next_heading else len(report_text)
    return report_text[:start] + section.rstrip() + "\n\n" + report_text[end:].lstrip("\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    y_train = train[TARGET].astype(int).to_numpy()
    X_train = train.drop(columns=[TARGET])
    X_test = test.drop(columns=[TARGET])
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    threshold_path = ROOT / "models" / "cancel_threshold.json"
    threshold_record = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold = float(threshold_record["threshold"])
    expected_model = "Logistic regression (default)"
    if threshold_record.get("selected_model") != expected_model:
        raise AssertionError("Saved threshold does not belong to the selected default logistic model.")

    pipeline = make_eta_pipeline(LogisticRegression(), freq_counts, linear_family=True)
    pipeline.fit(X_train, y_train)
    feature_step = pipeline.steps[0][1]
    if not isinstance(feature_step, FunctionTransformer) or feature_step.func is not build_features:
        raise AssertionError("build_features is not the first fitted pipeline step.")
    if feature_step.kw_args.get("freq_counts") != freq_counts:
        raise AssertionError("Saved pipeline does not contain the training-only restaurant counts.")

    model_path = ROOT / "models" / "cancel_pipeline.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    size_bytes = model_path.stat().st_size
    if size_bytes >= MAX_SIZE_BYTES:
        raise AssertionError(f"Cancellation pipeline is {size_bytes} bytes, not under 25 MB.")

    # Loading and prediction smoke check follows the same repo-root import setup
    # a user gets by running this script from a clean checkout.
    loaded = joblib.load(model_path)
    sample = X_test.head(5).copy()
    probability = loaded.predict_proba(sample)[:, 1]
    if len(probability) != 5 or not np.isfinite(probability).all():
        raise AssertionError("Reloaded cancellation pipeline did not predict five finite rows.")
    prediction = (probability >= threshold).astype(int)
    sample_ids = test["order_id"].head(5).tolist() if "order_id" in test.columns else list(range(5))
    artifact_hash = sha256_file(model_path)

    prediction_lines = [
        "| Test order ID | Predicted cancellation probability | Class at saved threshold "
        f"({threshold:.2f}) |",
        "|---:|---:|---:|",
    ]
    prediction_lines.extend(
        f"| {order_id} | {prob:.6f} | {label} |"
        for order_id, prob, label in zip(sample_ids, probability, prediction)
    )
    section = f"""## Task 16: Saved cancellation pipeline

The final Stage 2 pipeline uses **{expected_model}**, the model selected by Step 12 mean cross-validated PR-AUC and used to select the Step 14 operating threshold. XGBoost was fitted separately for Step 15 explanations; it was not substituted for the selected model. The pipeline was refit on all **{len(train):,} training rows** only. Its first step is the Stage 1 `FunctionTransformer(build_features, kw_args={{"freq_counts": ...}})`; the following preprocessing and logistic-regression steps are fitted on training data. The training-derived restaurant-frequency mapping is stored inside the pipeline. The operating threshold remains separately stored in `models/cancel_threshold.json` and is **{threshold:.2f}**.

The saved artifact is `models/cancel_pipeline.joblib`, compressed with joblib level 3. Its size is **{size_bytes:,} bytes ({size_bytes / (1024 * 1024):.4f} MiB)**, below the 25 MB limit. SHA-256: `{artifact_hash}`. The runner reloaded the artifact and verified it returns five finite test probabilities.

| Test order ID | Predicted cancellation probability | Class at saved threshold ({threshold:.2f}) |
|---:|---:|---:|
{chr(10).join(prediction_lines[2:])}

To reproduce this artifact and smoke check from the repository root, run `python scripts/partB_cancel_risk_saved_pipeline_step16.py` with the pinned project environment.
"""
    report_path = ROOT / "reports" / "partB_cancel_risk.md"
    old = report_path.read_text(encoding="utf-8")
    report_path.write_text(replace_task_section(old, section), encoding="utf-8")

    print(f"Saved and reloaded {model_path}")
    print(f"Size: {size_bytes:,} bytes; SHA-256: {artifact_hash}")
    print("Five test probabilities:")
    for order_id, prob, label in zip(sample_ids, probability, prediction):
        print(f"  order_id={order_id}, probability={prob:.6f}, class_at_{threshold:.2f}={label}")
    print(f"Updated report: {report_path}")


if __name__ == "__main__":
    main()
