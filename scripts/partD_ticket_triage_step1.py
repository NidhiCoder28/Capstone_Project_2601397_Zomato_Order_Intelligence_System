"""Part D Step 1: prompt-based triage evaluation using local Qwen."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.triage import (  # noqa: E402
    ALLOWED_CATEGORIES,
    MODEL_ID,
    TriageOutputError,
    backend_description,
    classify_ticket,
)


DATA_PATH = ROOT / "data" / "tickets.csv"
PROMPTS_DIR = ROOT / "prompts"
REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"
RESULT_PATH = ROOT / "models" / "partD_ticket_triage_step1_results.json"
EVALUATION_SIZE = 100
SAMPLE_SEED = 42
EXPECTED_COLUMNS = ("ticket_id", "text", "category")
STEP1_HEADING = "## Step 1: Prompt-engineered ticket triage"


def load_tickets() -> pd.DataFrame:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Required ticket data is missing: {DATA_PATH}")
    tickets = pd.read_csv(DATA_PATH)
    if tuple(tickets.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Expected ticket columns {EXPECTED_COLUMNS}; found {tuple(tickets.columns)}")
    if tickets.isna().any().any():
        raise ValueError("tickets.csv contains missing values")
    if tickets["ticket_id"].duplicated().any():
        raise ValueError("tickets.csv contains duplicate ticket IDs")
    actual_categories = set(tickets["category"].astype(str))
    if actual_categories != set(ALLOWED_CATEGORIES):
        raise AssertionError(
            f"Dataset categories differ from the prompt labels: {sorted(actual_categories)}"
        )
    return tickets


def select_evaluation_and_examples(
    tickets: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    evaluation = tickets.sample(EVALUATION_SIZE, random_state=SAMPLE_SEED).copy()
    if len(evaluation) != EVALUATION_SIZE:
        raise AssertionError("Evaluation sample must contain exactly 100 tickets")
    evaluation_texts = set(evaluation["text"].astype(str).tolist())

    # Only non-evaluation rows and their labels are used to select worked examples.
    non_evaluation = tickets.loc[
        ~tickets["text"].astype(str).isin(evaluation_texts),
        ["ticket_id", "text", "category"],
    ].sort_values("ticket_id", kind="mergesort")

    examples: list[dict[str, str]] = []
    selected_texts: set[str] = set()
    for category in ALLOWED_CATEGORIES:
        candidates = non_evaluation.loc[non_evaluation["category"] == category]
        chosen = None
        for row in candidates.itertuples(index=False):
            text = str(row.text)
            if text not in evaluation_texts and text not in selected_texts:
                chosen = {"text": text, "category": category}
                break
        if chosen is None:
            raise AssertionError(f"No non-overlapping example available for {category}")
        examples.append(chosen)
        selected_texts.add(chosen["text"])

    example_categories = {example["category"] for example in examples}
    overlap = selected_texts.intersection(evaluation_texts)
    if len(examples) != 6 or example_categories != set(ALLOWED_CATEGORIES):
        raise AssertionError("Few-shot examples must cover each of the six categories once")
    if overlap:
        raise AssertionError("Few-shot example text overlaps evaluation ticket text")
    return evaluation.reset_index(drop=True), examples


def _example_block(examples: list[dict[str, str]]) -> str:
    return "\n\n".join(
        f'Example {index}:\nTicket text: {example["text"]}\nCorrect category: {example["category"]}'
        for index, example in enumerate(examples, start=1)
    )


def render_prompt(
    template: str,
    ticket_text: str,
    examples: list[dict[str, str]] | None = None,
) -> str:
    prompt = template
    if "{{few_shot_examples}}" in prompt:
        if examples is None:
            raise ValueError("Few-shot prompt requires selected examples")
        prompt = prompt.replace("{{few_shot_examples}}", _example_block(examples))
    prompt = prompt.replace("{{ticket_text}}", ticket_text)
    if "{{ticket_text}}" in prompt or "{{few_shot_examples}}" in prompt:
        raise AssertionError("Prompt template contains an unresolved placeholder")
    return prompt


def evaluate_prompt(
    evaluation: pd.DataFrame,
    template: str,
    examples: list[dict[str, str]] | None,
) -> dict[str, Any]:
    predictions: list[str | None] = []
    per_ticket: list[dict[str, Any]] = []
    invalid_errors: Counter[str] = Counter()
    invalid_count = 0
    for row in evaluation.itertuples(index=False):
        prompt = render_prompt(template, str(row.text), examples)
        try:
            prediction = classify_ticket(str(row.text), prompt)
        except TriageOutputError as exc:
            prediction = None
            invalid_count += 1
            invalid_errors.update(exc.error_types)
        predictions.append(prediction)
        per_ticket.append({
            "ticket_id": str(row.ticket_id),
            "expected": str(row.category),
            "prediction": prediction,
            "valid": prediction is not None,
        })

    actual = evaluation["category"].astype(str).tolist()
    matrix = np.zeros((len(ALLOWED_CATEGORIES), len(ALLOWED_CATEGORIES)), dtype=int)
    category_index = {category: index for index, category in enumerate(ALLOWED_CATEGORIES)}
    correct = 0
    for truth, prediction in zip(actual, predictions):
        if prediction is None:
            continue
        matrix[category_index[truth], category_index[prediction]] += 1
        if prediction == truth:
            correct += 1

    support = {
        category: sum(label == category for label in actual)
        for category in ALLOWED_CATEGORIES
    }
    class_metrics: dict[str, dict[str, float | int]] = {}
    for index, category in enumerate(ALLOWED_CATEGORIES):
        true_positive = int(matrix[index, index])
        predicted_count = int(matrix[:, index].sum())
        actual_count = support[category]
        precision = true_positive / predicted_count if predicted_count else 0.0
        # Actual support includes invalid predictions, so invalids count as misses.
        recall = true_positive / actual_count if actual_count else 0.0
        class_metrics[category] = {
            "precision": precision,
            "recall": recall,
            "support": actual_count,
        }

    total = len(evaluation)
    accuracy = correct / total
    invalid_rate = invalid_count / total
    if invalid_count + len([prediction for prediction in predictions if prediction is not None]) != total:
        raise AssertionError("Valid plus invalid predictions do not equal 100")
    if int(matrix.sum()) + invalid_count != total:
        raise AssertionError("Confusion matrix plus invalid outputs do not equal 100")
    if not math.isclose(accuracy, correct / 100, rel_tol=0.0, abs_tol=1e-12):
        raise AssertionError("Accuracy denominator must be all 100 tickets")
    metric_values = [accuracy, invalid_rate]
    for result in class_metrics.values():
        metric_values.extend((float(result["precision"]), float(result["recall"])))
    if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in metric_values):
        raise AssertionError("A reported metric is outside [0, 1] or non-finite")
    return {
        "predictions": predictions,
        "per_ticket": per_ticket,
        "ticket_ids": evaluation["ticket_id"].tolist(),
        "invalid_count": invalid_count,
        "invalid_rate": invalid_rate,
        "invalid_errors": dict(invalid_errors),
        "correct": correct,
        "accuracy": accuracy,
        "matrix": matrix,
        "class_metrics": class_metrics,
        "valid_count": total - invalid_count,
    }


def _markdown_confusion(title: str, matrix: np.ndarray) -> str:
    header = "| Actual \\\\ Predicted | " + " | ".join(ALLOWED_CATEGORIES) + " |"
    separator = "|" + "---|" * (len(ALLOWED_CATEGORIES) + 1)
    rows = [f"### {title}", "", header, separator]
    for category, values in zip(ALLOWED_CATEGORIES, matrix):
        rows.append("| " + category + " | " + " | ".join(str(int(value)) for value in values) + " |")
    return "\n".join(rows)


def _render_report(
    evaluation: pd.DataFrame,
    examples: list[dict[str, str]],
    zero_result: dict[str, Any],
    few_result: dict[str, Any],
    smoke_category: str,
) -> str:
    zero_delta = (few_result["accuracy"] - zero_result["accuracy"]) * 100
    invalid_delta = (few_result["invalid_rate"] - zero_result["invalid_rate"]) * 100
    lines = [
        STEP1_HEADING,
        "",
        f"Backend: {backend_description()}. Model ID: {MODEL_ID}.",
        f"Evaluation sample: {len(evaluation)} tickets from tickets.sample(100, random_state={SAMPLE_SEED}); both prompts used the same ticket IDs in the same order.",
        f"Few-shot examples: {len(examples)}; category coverage: {', '.join(example['category'] for example in examples)}; exact-text overlap with evaluation: 0 (assertion passed).",
        "Smoke test: passed strict JSON validation before the 200 evaluation inferences; one ticket at a time; no retries.",
        f"Smoke test category: {smoke_category}. Decoding: greedy, do_sample=False, max_new_tokens=64; tokenizer/model loaded once on CPU from cached local files.",
        "",
        "| Prompt | Correct | Accuracy (n=100) | Invalid outputs | Invalid rate | Invalid error types |",
        "|---|---:|---:|---:|---:|---|",
        f'| Zero-shot | {zero_result["correct"]} | {zero_result["accuracy"]:.4f} | {zero_result["invalid_count"]} | {zero_result["invalid_rate"]:.4f} | {zero_result["invalid_errors"]} |',
        f'| Few-shot | {few_result["correct"]} | {few_result["accuracy"]:.4f} | {few_result["invalid_count"]} | {few_result["invalid_rate"]:.4f} | {few_result["invalid_errors"]} |',
        "",
        f"Evidence for personal interpretation (no conclusion supplied): few-shot minus zero-shot accuracy = {zero_delta:+.2f} percentage points; invalid-rate change = {invalid_delta:+.2f} percentage points.",
        "",
        "| Category | Zero-shot precision | Zero-shot recall | Few-shot precision | Few-shot recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for category in ALLOWED_CATEGORIES:
        zero = zero_result["class_metrics"][category]
        few = few_result["class_metrics"][category]
        lines.append(
            f'| {category} | {zero["precision"]:.4f} | {zero["recall"]:.4f} | '
            f'{few["precision"]:.4f} | {few["recall"]:.4f} |'
        )
    lines.extend(
        [
            "",
            _markdown_confusion("Zero-shot confusion matrix (valid predictions only)", zero_result["matrix"]),
            "",
            _markdown_confusion("Few-shot confusion matrix (valid predictions only)", few_result["matrix"]),
            "",
            "Verification: PASS. For each prompt, valid + invalid predictions = 100; confusion-matrix sum + invalid = 100; accuracy uses 100 as denominator; per-class recall uses all actual tickets of that class, including invalid outputs as misses; all metrics are finite and within [0, 1].",
            f"Report generated from actual model outputs. Invalid outputs remain incorrect and are not repaired or retried.",
        ]
    )
    return "\n".join(lines)


def update_report(section: str) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = ""
    if REPORT_PATH.exists():
        with REPORT_PATH.open("r", encoding="utf-8", newline="") as handle:
            existing = handle.read()
    matches = list(re.finditer(r"(?m)^## Step 1: Prompt-engineered ticket triage\s*$", existing))
    if len(matches) > 1:
        raise ValueError("Report contains duplicate Step 1 sections; refusing to rewrite")
    if matches:
        start = matches[0].start()
        next_heading = re.search(r"(?m)^## ", existing[matches[0].end():])
        end = matches[0].end() + next_heading.start() if next_heading else len(existing)
        updated = existing[:start] + section.rstrip() + "\n\n" + existing[end:].lstrip("\r\n")
    else:
        updated = existing.rstrip() + "\n\n" + section.rstrip() + "\n"
    with REPORT_PATH.open("w", encoding="utf-8", newline="") as handle:
        handle.write(updated)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_evaluation_artifact(evaluation, examples, zero_result, few_result, smoke_category) -> Path:
    sample = [
        {"ticket_id": str(row.ticket_id), "expected": str(row.category)}
        for row in evaluation.itertuples(index=False)
    ]
    sample_sha = hashlib.sha256(
        json.dumps(sample, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    def result_record(result):
        return {
            "accuracy": float(result["accuracy"]),
            "correct": int(result["correct"]),
            "invalid_count": int(result["invalid_count"]),
            "invalid_rate": float(result["invalid_rate"]),
            "invalid_errors": result["invalid_errors"],
            "valid_count": int(result["valid_count"]),
            "category_order": list(ALLOWED_CATEGORIES),
            "per_class_metrics": result["class_metrics"],
            "confusion_matrix": np.asarray(result["matrix"], dtype=int).tolist(),
            "per_ticket_predictions": result["per_ticket"],
        }

    payload = {
        "schema_version": 1,
        "step": "Part D Step 1 ticket triage",
        "model_id": MODEL_ID,
        "backend": backend_description(),
        "decoding": {"do_sample": False, "max_new_tokens": 64, "device": "cpu", "dtype": "float32"},
        "sample": {
            "size": EVALUATION_SIZE,
            "random_state": SAMPLE_SEED,
            "ticket_ids_in_order": [row["ticket_id"] for row in sample],
            "sha256": sample_sha,
        },
        "few_shot_examples": examples,
        "smoke_test_category": smoke_category,
        "prompts_sha256": {
            "zero_shot": _sha256_file(PROMPTS_DIR / "triage_zero_shot.txt"),
            "few_shot": _sha256_file(PROMPTS_DIR / "triage_few_shot.txt"),
        },
        "source_sha256": {
            "tickets_csv": _sha256_file(DATA_PATH),
            "script": _sha256_file(Path(__file__).resolve()),
        },
        "zero_shot": result_record(zero_result),
        "few_shot": result_record(few_result),
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = RESULT_PATH.with_suffix(RESULT_PATH.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(RESULT_PATH)
    return RESULT_PATH

def run() -> None:
    tickets = load_tickets()
    evaluation, examples = select_evaluation_and_examples(tickets)
    evaluation_ids = evaluation["ticket_id"].tolist()
    evaluation_texts = set(evaluation["text"].astype(str).tolist())
    example_texts = {example["text"] for example in examples}
    if len(evaluation_ids) != 100 or len(set(evaluation_ids)) != 100:
        raise AssertionError("Evaluation sample IDs must be 100 unique tickets")
    if len(examples) != 6 or set(example["category"] for example in examples) != set(ALLOWED_CATEGORIES):
        raise AssertionError("Few-shot examples must cover all six labels exactly once")
    if evaluation_texts.intersection(example_texts):
        raise AssertionError("Few-shot text overlaps the evaluation sample")

    zero_template = (PROMPTS_DIR / "triage_zero_shot.txt").read_text(encoding="utf-8")
    few_template = (PROMPTS_DIR / "triage_few_shot.txt").read_text(encoding="utf-8")
    # A separate synthetic string checks JSON generation only; it is excluded from evaluation.
    smoke_text = "My last payment was charged twice for the same order."
    smoke_prompt = render_prompt(zero_template, smoke_text)
    smoke_category = classify_ticket(smoke_text, smoke_prompt)

    zero_result = evaluate_prompt(evaluation, zero_template, None)
    few_result = evaluate_prompt(evaluation, few_template, examples)
    if len(zero_result["predictions"]) != 100 or len(few_result["predictions"]) != 100:
        raise AssertionError("Both prompt evaluations must contain 100 predictions")
    if zero_result["ticket_ids"] != evaluation_ids or few_result["ticket_ids"] != evaluation_ids:
        raise AssertionError("Zero-shot and few-shot evaluations do not share identical ticket IDs/order")

    artifact_path = save_evaluation_artifact(evaluation, examples, zero_result, few_result, smoke_category)
    section = _render_report(evaluation, examples, zero_result, few_result, smoke_category)
    update_report(section)
    print(f"Backend: {backend_description()}")
    print("Smoke test: PASS; 200-ticket evaluation follows using the same loaded model.")
    print(
        f"Zero-shot accuracy={zero_result['accuracy']:.4f}; invalid={zero_result['invalid_count']}/100 "
        f"({zero_result['invalid_rate']:.4f})"
    )
    print(
        f"Few-shot accuracy={few_result['accuracy']:.4f}; invalid={few_result['invalid_count']}/100 "
        f"({few_result['invalid_rate']:.4f})"
    )
    print(f"Few-shot example categories: {', '.join(example['category'] for example in examples)}; text overlap=0")
    print("Validation: PASS")
    print(f"Saved per-ticket prediction artifact: {artifact_path}")
    print(f"Report updated: {REPORT_PATH}")


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        print(f"Validation: FAIL ({exc})")
        raise

