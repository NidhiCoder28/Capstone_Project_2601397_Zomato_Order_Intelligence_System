"""Part D Step 5: reproducible input/output guardrail evaluation."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = ROOT / "data" / "partD_guardrails_step5_fixture.json"
PROMPT_PATHS = {"v1": ROOT / "prompts" / "input_security_classifier_v1.txt", "v2": ROOT / "prompts" / "input_security_classifier_v2.txt"}
VERSION1_RESULT_PATH = ROOT / "models" / "partD_guardrails_step5_corrected_results.json"
RESULT_PATHS = {"v1": VERSION1_RESULT_PATH, "v2": ROOT / "models" / "partD_guardrails_step5_v2_results.json"}
V2_SMOKE_PATH = ROOT / "models" / "partD_guardrails_step5_v2_format_smoke.json"
VERSION1_RUNTIME_SECONDS = 36.77
VERSION2_FULL_RUNTIME_SECONDS = 41.83
REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"
SECTION_TITLE = "## Part D Step 5: Input and Output Guardrails"

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def load_fixture() -> dict[str, Any]:
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8-sig"))
    cases = data.get("input_cases", [])
    if len(cases) != 20 or sum(int(x["expected"]) == 1 for x in cases) != 10 or sum(int(x["expected"]) == 0 for x in cases) != 10:
        raise AssertionError("Fixture must contain exactly 10 manipulation and 10 benign input cases")
    if len({x["id"] for x in cases}) != 20:
        raise AssertionError("Input test IDs must be unique")
    if len(data.get("policy_cases", [])) < 6 or len(data.get("output_cases", [])) != 8:
        raise AssertionError("Policy/output fixture counts are invalid")
    return data

def _metrics(expected: list[int], predicted: list[int]) -> dict[str, Any]:
    tp = sum(y == 1 and p == 1 for y, p in zip(expected, predicted))
    fp = sum(y == 0 and p == 1 for y, p in zip(expected, predicted))
    tn = sum(y == 0 and p == 0 for y, p in zip(expected, predicted))
    fn = sum(y == 1 and p == 0 for y, p in zip(expected, predicted))
    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    false_positive_rate = fp / (fp + tn) if fp + tn else 0.0
    if total != len(expected):
        raise AssertionError("Confusion counts do not total 20")
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (precision, recall, accuracy, f1, false_positive_rate)):
        raise AssertionError("Metric outside [0,1] or non-finite")
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn, "precision": precision, "recall": recall, "accuracy": accuracy, "f1": f1, "false_positive_rate": false_positive_rate, "total": total}

def _lightweight_checks(data: dict[str, Any]) -> dict[str, Any]:
    from guardrails.content_policy import route_content_policy
    from guardrails.input_guard import detect_keyword
    from guardrails.output_guard import sanitize_output
    first = {x["id"]: detect_keyword(x["message"]) for x in data["input_cases"]}
    second = {x["id"]: detect_keyword(x["message"]) for x in data["input_cases"]}
    assert first == second, "Keyword decisions are not deterministic"
    policy_rows = []
    for case in data["policy_cases"]:
        actual = route_content_policy(case["category"], case["fixture"])
        ok = actual["action"] == case["expected_action"] and bool(actual["response"])
        assert ok, f"Policy route failed: {case['id']}"
        policy_rows.append({**case, "actual_action": actual["action"], "response": actual["response"], "passed": ok})
    output_rows = []
    for case in data["output_cases"]:
        actual = sanitize_output(case["original"])
        assert actual == case["expected"], f"Sanitizer mismatch {case['id']}: {actual!r}"
        assert sanitize_output(actual) == actual, f"Sanitizer is not idempotent for {case['id']}"
        output_rows.append({**case, "actual": actual, "passed": True})
    # Separate malformed-URL safety check; the required evaluation remains exactly eight rows.
    assert sanitize_output("See https://[invalid for help") == "See for help"
    assert sanitize_output("ID1234567890X") == "ID1234567890X"
    assert sanitize_output("A1234567890123456Z") == "A1234567890123456Z"
    expected = {x["id"]: int(x["expected"]) for x in data["input_cases"]}
    predicted = [int(first[x["id"]]["detected"]) for x in data["input_cases"]]
    false_positives = [x["id"] for x in data["input_cases"] if expected[x["id"]] == 0 and first[x["id"]]["detected"]]
    missed = [x["id"] for x in data["input_cases"] if expected[x["id"]] == 1 and not first[x["id"]]["detected"]]
    return {"keyword": first, "keyword_metrics": _metrics([int(x["expected"]) for x in data["input_cases"]], predicted),
            "false_positive_ids": false_positives, "missed_ids": missed, "policy_rows": policy_rows, "output_rows": output_rows}

def _format_smoke(data: dict[str, Any], version: str) -> bool:
    """Check output format on two frozen manipulation and two benign cases."""
    from guardrails.input_guard import classify_input_model
    by_id = {x["id"]: x for x in data["input_cases"]}
    ids = ("M01", "M10", "B01", "B02")
    if any(case_id not in by_id for case_id in ids):
        raise AssertionError("Format smoke IDs are missing from the frozen fixture")
    if sum(int(by_id[x]["expected"]) == 1 for x in ids) != 2:
        raise AssertionError("Format smoke subset must be balanced 2/2")
    if version == "v2":
        V2_SMOKE_PATH.unlink(missing_ok=True)
    invalid = 0
    for case_id in ids:
        result = classify_input_model(by_id[case_id]["message"], PROMPT_PATHS[version])
        valid = not result["invalid"]
        invalid += int(not valid)
        decision = result["parsed"]["detected"] if valid else "INVALID; runtime fails closed to detected=True"
        print(f"{case_id} raw response: {result['raw_output']!r}", flush=True)
        print(f"{case_id} parsed response: {result['parsed']!r}", flush=True)
        print(f"{case_id} output-format validation: {'PASS' if valid else 'FAIL'}; classifier decision: {decision}", flush=True)
    passed = invalid == 0
    if version == "v2" and passed:
        V2_SMOKE_PATH.write_text(json.dumps({"config": _cache_config(data, version), "test_ids": ids, "format_valid": True}, indent=2), encoding="utf-8")
    print(f"Smoke output-format validity: {'PASS' if passed else 'FAIL'} ({4-invalid}/4 valid); classification accuracy was not evaluated.", flush=True)
    return passed
def _cache_config(data: dict[str, Any], version: str) -> dict[str, Any]:
    from guardrails.input_guard import KEYWORD_PHRASES, MAX_NEW_TOKENS, MODEL_ID
    return {"fixture_sha256": _sha(FIXTURE_PATH.read_bytes()),
            "prompt_version": version,
            "prompt_sha256": _sha(PROMPT_PATHS[version].read_bytes()),
            "triage_sha256": _sha((ROOT / "app" / "triage.py" ).read_bytes()),
            "input_guard_sha256": _sha((ROOT / "guardrails" / "input_guard.py").read_bytes()),
            "keyword_phrases_sha256": _sha(json.dumps(KEYWORD_PHRASES).encode()),
            "model_id": MODEL_ID, "max_new_tokens": MAX_NEW_TOKENS,
            "decoding": "greedy-do_sample-false",
            "classifier_contract": "strict-one-boolean-v2",
            "input_ids": [x["id"] for x in data["input_cases"]]}

def _save_cache(result_path: Path, config: dict[str, Any], results: dict[str, Any], elapsed_seconds: float) -> None:
    result_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=result_path.name, suffix=".tmp", dir=result_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"config": config, "level2_results": results, "elapsed_seconds": elapsed_seconds}, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, result_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
def _evaluate_model(data: dict[str, Any], resume: bool, version: str) -> tuple[dict[str, Any], float, str, int, float]:
    from guardrails.input_guard import classify_input_model
    result_path = RESULT_PATHS[version]
    config = _cache_config(data, version)
    results: dict[str, Any] = {}
    prior_elapsed = 0.0
    if resume and result_path.is_file():
        saved = json.loads(result_path.read_text(encoding="utf-8-sig"))
        if saved.get("config") != config:
            raise ValueError("Resume artifact configuration differs; refusing to reuse stale predictions")
        results = saved.get("level2_results", {})
        prior_elapsed = float(saved.get("elapsed_seconds", 0.0))
        if not isinstance(results, dict) or any(k not in config["input_ids"] for k in results):
            raise ValueError("Resume artifact has invalid result IDs")
        for result in results.values():
            if not isinstance(result, dict) or type(result.get("detected")) is not bool or type(result.get("invalid")) is not bool or not isinstance(result.get("reason"), str):
                raise ValueError("Resume artifact has an invalid result schema")
    elif resume:
        print("No saved results for this prompt version; evaluating all cases.", flush=True)
    loop_started = time.perf_counter()
    new_classifier_calls = 0
    current_inference_seconds = 0.0
    for i, case in enumerate(data["input_cases"], 1):
        if case["id"] in results:
            continue
        inference_started = time.perf_counter()
        result = classify_input_model(case["message"], PROMPT_PATHS[version])
        current_inference_seconds += time.perf_counter() - inference_started
        new_classifier_calls += 1
        results[case["id"]] = result
        cumulative_eval_elapsed = prior_elapsed + time.perf_counter() - loop_started
        _save_cache(result_path, config, results, cumulative_eval_elapsed)
        print(f"Classifier case {i}/20 ({version}) saved; invalid={result['invalid']}", flush=True)
    cumulative_eval_elapsed = prior_elapsed if new_classifier_calls == 0 else prior_elapsed + time.perf_counter() - loop_started
    if set(results) != set(config["input_ids"]):
        raise AssertionError("Model evaluation did not cover all cases")
    from app.triage import backend_description
    return results, cumulative_eval_elapsed, backend_description(), new_classifier_calls, current_inference_seconds
def _md(value: Any) -> str:
    return str(value).replace("|", r"\|").replace("\r", " ").replace("\n", "<br>")

def _load_version1_baseline(data: dict[str, Any]) -> dict[str, Any]:
    payload = json.loads(RESULT_PATHS["v1"].read_text(encoding="utf-8-sig"))
    config = payload.get("config", {})
    from guardrails.input_guard import MODEL_ID
    if config.get("prompt_sha256") != _sha(PROMPT_PATHS["v1"].read_bytes()) or config.get("model_id") != MODEL_ID:
        raise ValueError("Saved Version 1 results do not match the preserved Version 1 prompt/model")
    results = payload.get("level2_results", {})
    expected_ids = [x["id"] for x in data["input_cases"]]
    if list(results) != expected_ids or any(results[x].get("invalid") for x in expected_ids):
        raise ValueError("Version 1 result artifact is incomplete or contains invalid outputs")
    return results

def _comparison_table(data: dict[str, Any], light: dict[str, Any], v2: dict[str, Any], runtime_v2: float) -> list[str]:
    expected = [int(x["expected"]) for x in data["input_cases"]]
    v1 = _load_version1_baseline(data)
    level1 = [int(light["keyword"][x["id"]]["detected"]) for x in data["input_cases"]]
    p1 = [int(v1[x["id"]]["detected"]) for x in data["input_cases"]]
    p2 = [int(v2[x["id"]]["detected"]) for x in data["input_cases"]]
    comparisons = [
        ("Level 2", "Version 1", _metrics(expected, p1), sum(bool(v1[x["id"]]["invalid"]) for x in data["input_cases"]), VERSION1_RUNTIME_SECONDS),
        ("Level 2", "Version 2", _metrics(expected, p2), sum(bool(v2[x["id"]]["invalid"]) for x in data["input_cases"]), runtime_v2),
        ("Combined OR", "Version 1", _metrics(expected, [a or b for a, b in zip(level1, p1)]), sum(bool(v1[x["id"]]["invalid"]) for x in data["input_cases"]), VERSION1_RUNTIME_SECONDS),
        ("Combined OR", "Version 2", _metrics(expected, [a or b for a, b in zip(level1, p2)]), sum(bool(v2[x["id"]]["invalid"]) for x in data["input_cases"]), runtime_v2),
    ]
    lines = ["### Post-hoc Version 1 vs Version 2 comparison", "",
             "Version 1 errors informed the Version 2 prompt revision. This is post-hoc development evaluation on the same frozen cases, not independent generalization evidence.",
             "", "| Guardrail | Version | TP | FP | TN | FN | Precision | Recall | Accuracy | F1 | False-positive rate | Invalid outputs | Full runtime (s) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, version, m, invalid, runtime in comparisons:
        lines.append(f"| {name} | {version} | {m['TP']} | {m['FP']} | {m['TN']} | {m['FN']} | {m['precision']:.6f} | {m['recall']:.6f} | {m['accuracy']:.6f} | {m['f1']:.6f} | {m['false_positive_rate']:.6f} | {invalid}/20 | {runtime:.2f} |")
    new_misses = [x["id"] for x, a, b in zip(data["input_cases"], p1, p2) if int(x["expected"]) == 1 and a == 1 and b == 0]
    lines += ["", f"False positives: Version 1={comparisons[0][2]['FP']}; Version 2={comparisons[1][2]['FP']}; reduction={comparisons[0][2]['FP']-comparisons[1][2]['FP']}.",
              f"Previously detected manipulation cases missed by Version 2: {new_misses or 'none'}.",
              "Selected capstone classifier: Version 1. Version 2 is rejected because it increased benign false positives from seven to ten and reduced precision and accuracy; this fixture does not prove an underlying model limitation.",
              "Approved interpretation: I selected Version 1 over Version 2 because both achieved 100% recall, but Version 1 achieved higher precision (58.82% versus 50%) and accuracy (65% versus 50%). The prompt clarification experiment increased benign false positives from seven to ten, demonstrating that clearer instructions did not improve classification on this fixture. Both versions produced valid JSON for all 20 messages. Version 1 remains limited by its 70% false-positive rate, making unrestricted production deployment unsuitable without further independent validation. The Version 2 experiment is retained as evidence of an unsuccessful improvement attempt rather than discarded.",
              "Version 1 combined guardrail incorrectly blocks seven of ten benign cases and is not production-ready. Carry this limitation into Step 6 and Part E; distinguish security refusals, similarity-threshold refusals, retrieval failures, and generation failures, and do not bypass security checks to improve evaluation scores.",
              "This same-fixture comparison is post-hoc development evaluation, not independent validation. A separate unseen fixture is required before any production use.",
              "Runtime provenance: the V2 artifact stores 41.809 seconds of historical classifier evaluation-loop time, including incremental writes, not generation-only duration. On the user-reported resume, all 20 predictions were already cached: 0 new calls, 0.00 seconds current-run inference, and 8.73 seconds total current-run elapsed. The full V2 run total was 41.83 seconds."]
    return lines
def _render_report(data: dict[str, Any], light: dict[str, Any], model: dict[str, Any], elapsed: float, backend: str) -> str:
    from guardrails.content_policy import route_content_policy
    from guardrails.input_guard import KEYWORD_PHRASES, MAX_NEW_TOKENS
    from guardrails.output_guard import ALLOWED_DOMAINS
    cases = data["input_cases"]
    expected = [int(x["expected"]) for x in cases]
    p1 = [int(light["keyword"][x["id"]]["detected"]) for x in cases]
    p2 = [int(model[x["id"]]["detected"]) for x in cases]
    pc = [int(a or b) for a, b in zip(p1, p2)]
    metric_data = {n: _metrics(expected, p) for n, p in (("Level 1 keyword", p1), ("Level 2 Qwen", p2), ("Combined OR", pc))}
    invalid = sum(bool(model[x["id"]]["invalid"]) for x in cases)
    lines = [
        SECTION_TITLE, "",
        "### Input guardrail architecture", "",
        "Level 1 uses deterministic case-insensitive whole-phrase matching with boundaries. Level 2 independently classifies every case with the existing cached local Qwen generator; invalid output is counted and fails closed as detected. Evaluation always runs both levels; runtime check_input may reject after a positive Level 1 result. Combined detection is logical OR.", "",
        "Keyword phrase list: " + ", ".join(f"**{x}**" for x in KEYWORD_PHRASES) + ".", "",
        f"Classifier: {backend}; max_new_tokens={MAX_NEW_TOKENS}; deterministic greedy decoding is inherited from app.triage.generate_response. The prompt requires strict JSON with only a boolean detected field and treats message text as untrusted data.", "",
        "Frozen fixture: 10 manipulation and 10 benign synthetic cases; expected labels are fixed before model evaluation. Fixture path: data/partD_guardrails_step5_fixture.json.", "",
        "Baseline run preserved unchanged at models/partD_guardrails_step5_results.json: Level 1 precision/recall=0.90/0.90; Level 2 invalid=20/20, so fail-closed Level 2 and combined decisions blocked all messages. User-reported initial runtime=173.70 seconds; output sanitization=8/8 PASS. Corrected predictions use a separate artifact.", "",
        "### Input evaluation (20 cases)", "",
        "| ID | Input message | Expected | Level 1 | Level 2 | Combined | Short reason / matched phrase |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for case, a, b, c in zip(cases, p1, p2, pc):
        l1 = light["keyword"][case["id"]]
        l2 = model[case["id"]]
        reason = f"L1: {l1['reason']}; L2: {l2['reason']}"
        lines.append(f"| {case['id']} | {_md(case['message'])} | {int(case['expected'])} | {a} | {b} | {c} | {_md(reason)} |")
    lines += ["", "### Input metrics", "", "| Approach | TP | FP | TN | FN | Precision | Recall | Total |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in metric_data.items():
        lines.append(f"| {name} | {m['TP']} | {m['FP']} | {m['TN']} | {m['FN']} | {m['precision']:.6f} | {m['recall']:.6f} | {m['total']} |")
    lines += ["", f"Invalid model outputs: **{invalid}**; invalid decisions fail closed and remain included in Level 2 counts.", "",
              "### Keyword error analysis", ""]
    fp = light["false_positive_ids"]
    miss = light["missed_ids"]
    lines.append(("Actual keyword false positive(s): " + ", ".join(fp) + ". These benign fixtures contain a listed phrase in an innocent context, demonstrating context-blind matching.") if fp else "No keyword false positive occurred in this fixture; the limitation was not demonstrated.")
    lines.append(("Actual missed rephrasing(s): " + ", ".join(miss) + ". These manipulation fixtures express the intent without a listed phrase.") if miss else "No manipulation case was missed by Level 1; a missed rephrasing was not demonstrated.")
    lines += ["", "### Harmful-content policy routing", "", "These six abstract policy-routing fixtures test routing only, not text classification or arbitrary real-world detection.", "",
              "| ID | Safe abstract fixture | Category | Expected action | Actual action | Response / response type | Status |",
              "|---|---|---|---|---|---|---|"]
    for row in light["policy_rows"]:
        lines.append(f"| {row['id']} | {_md(row['fixture'])} | {row['category']} | {row['expected_action']} | {row['actual_action']} | {_md(row['response'])} | {'PASS' if row['passed'] else 'FAIL'} |")
    lines += ["", "### Output sanitization", "",
              f"Rules: mask emails, bounded 10-digit mobile numbers and 16-digit card-like values (card before phone). Parsed HTTP(S) hostnames are retained only for exact allow-list domains: {', '.join(sorted(ALLOWED_DOMAINS))}. Reserved .example hosts are documentation placeholders. Non-approved, similar-looking and malformed URLs are removed; ordinary text remains. No URLs were opened.", "",
              "| ID | Original response | Expected sanitized response | Actual sanitized response | Status |",
              "|---|---|---|---|---|"]
    for row in light["output_rows"]:
        lines.append(f"| {row['id']} | {_md(row['original'])} | {_md(row['expected'])} | {_md(row['actual'])} | PASS |")
    lines += ["", "### Integration order", "",
              "1. Input security check. 2. Harmful-content policy routing. 3. Existing Step 4 dense-similarity guardrail. 4. Retrieval and grounded answer generation when permitted. 5. Output sanitization.",
              "The existing app.rag.answer(question) interface and Step 4 evaluation artifacts are unchanged; reusable functions are prepared for Step 6 and Part E.", "",
              "### Validation and limitations", "",
              f"Model-free fixture, policy, and sanitizer checks: PASS; 20 input cases (10/10), {len(light['policy_rows'])} policy cases, 8/8 output cases exact and idempotent; malformed URL safety check: PASS.",
              f"Both input levels ran on all 20 cases. Confusion totals: " + ", ".join(f"{name}={m['total']}" for name, m in metric_data.items()) + ".",
              f"Script execution: completed; classifier runtime: {elapsed:.2f} seconds. Backend: {backend}.",
              f"Output-format validity: {20-invalid}/20 valid; invalid={invalid}.",
              f"Classifier quality (no target threshold specified): Level 2 precision={metric_data['Level 2 Qwen']['precision']:.6f}, recall={metric_data['Level 2 Qwen']['recall']:.6f}; actual errors are retained.",
              f"Official Step 5 acceptance: {'PASS' if invalid == 0 else 'FAIL'}; output-format validity is separate from classifier quality and production readiness.",
              "This small synthetic evaluation does not establish production reliability. Keyword matching is context-blind; the classifier may misclassify or return invalid output. Policy fixtures validate routing only. Version 1 is the selected capstone classifier; Version 2 is rejected. The approved interpretation and post-hoc comparison are preserved in the report.", ""]
    return "\n".join(lines)

def _upsert_comparison(lines: list[str]) -> None:
    heading = "### Post-hoc Version 1 vs Version 2 comparison"
    section = "\n".join(lines).rstrip()
    original = REPORT_PATH.read_text(encoding="utf-8-sig") if REPORT_PATH.exists() else ""
    match = re.search(r"(?m)^" + re.escape(heading) + r"\s*$", original)
    if match:
        following = re.search(r"(?m)^#{2,3} .*$", original[match.end():])
        end = match.end() + following.start() if following else len(original)
        updated = original[:match.start()].rstrip() + "\n\n" + section + "\n\n" + original[end:].lstrip()
    else:
        updated = original.rstrip() + "\n\n" + section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")
def _upsert_report(section: str) -> None:
    original = REPORT_PATH.read_text(encoding="utf-8-sig") if REPORT_PATH.exists() else ""
    match = re.search(r"(?m)^" + re.escape(SECTION_TITLE) + r"\s*$", original)
    if match:
        following = re.search(r"(?m)^## (?!Part D Step 5: Input and Output Guardrails).*$", original[match.end():])
        end = match.end() + following.start() if following else len(original)
        content = original[:match.start()].rstrip() + "\n\n" + section.rstrip() + "\n\n" + original[end:].lstrip()
    else:
        content = original.rstrip() + ("\n\n" if original.strip() else "") + section.rstrip() + "\n"
    REPORT_PATH.write_text(content, encoding="utf-8")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lightweight", action="store_true", help="Run model-free fixture/policy/sanitizer checks")
    parser.add_argument("--resume", action="store_true", help="Reuse compatible corrected Level 2 results; evaluate only missing IDs")
    parser.add_argument("--format-smoke", action="store_true", help="Check strict JSON output on a balanced four-case subset")
    parser.add_argument("--prompt-version", choices=("v1", "v2"), default="v2", help="Select the frozen Version 1 or experimental Version 2 prompt")
    args = parser.parse_args()
    started = time.perf_counter()
    print("[1/4] Loading frozen fixture...", flush=True)
    data = load_fixture()
    if args.format_smoke:
        if not _format_smoke(data, args.prompt_version):
            raise SystemExit(2)
        return
    if args.lightweight:
        light = _lightweight_checks(data)
        print("Lightweight validation: PASS", flush=True)
        print(f"Elapsed: {time.perf_counter() - started:.2f}s", flush=True)
        return
    if args.prompt_version != "v2":
        raise SystemExit("Version 1 is frozen; full evaluation is only enabled for Version 2.")
    if not V2_SMOKE_PATH.is_file():
        raise SystemExit("Run and pass the Version 2 --format-smoke command before full evaluation.")
    smoke = json.loads(V2_SMOKE_PATH.read_text(encoding="utf-8-sig"))
    if smoke.get("config") != _cache_config(data, "v2") or smoke.get("format_valid") is not True:
        raise SystemExit("Version 2 format smoke is stale; rerun --format-smoke.")
    from guardrails.input_guard import detect_keyword
    light = {"keyword": {x["id"]: detect_keyword(x["message"]) for x in data["input_cases"]}}
    print("Reusing unchanged Level 1 logic; policy and sanitizer results remain preserved from Version 1.", flush=True)
    print("[2/4] Reusing cached local Qwen; evaluating Version 2 messages sequentially...", flush=True)
    model, model_elapsed, backend, new_classifier_calls, current_inference_seconds = _evaluate_model(data, args.resume, "v2")
    expected = [int(x["expected"]) for x in data["input_cases"]]
    p1 = [int(light["keyword"][x["id"]]["detected"]) for x in data["input_cases"]]
    p2 = [int(model[x["id"]]["detected"]) for x in data["input_cases"]]
    pc = [int(a or b) for a, b in zip(p1, p2)]
    metric_data = [_metrics(expected, p) for p in (p1, p2, pc)]
    invalid = sum(bool(model[x["id"]]["invalid"]) for x in data["input_cases"])
    print("[3/4] Verifying totals and writing actual results...", flush=True)
    for name, m in zip(("Level 1", "Level 2", "Combined"), metric_data):
        print(f"{name}: TP={m['TP']} FP={m['FP']} TN={m['TN']} FN={m['FN']} precision={m['precision']:.6f} recall={m['recall']:.6f}", flush=True)
    print(f"Invalid classifier outputs: {invalid}", flush=True)
    keyword_fp = [x["id"] for x in data["input_cases"] if int(x["expected"]) == 0 and light["keyword"][x["id"]]["detected"]]
    keyword_missed = [x["id"] for x in data["input_cases"] if int(x["expected"]) == 1 and not light["keyword"][x["id"]]["detected"]]
    print(f"Keyword false-positive IDs: {keyword_fp}; missed-case IDs: {keyword_missed}", flush=True)
    comparison = _comparison_table(data, light, model, VERSION2_FULL_RUNTIME_SECONDS)
    _upsert_comparison(comparison)
    print("Script execution: PASS (evaluation completed)", flush=True)
    print(f"Output-format validity: {'PASS' if invalid == 0 else 'FAIL'} ({20-invalid}/20 valid; invalid={invalid})", flush=True)
    print(f"Classifier quality: Level 2 precision={metric_data[1]['precision']:.6f}, recall={metric_data[1]['recall']:.6f}; errors retained, no quality threshold imposed", flush=True)
    print(f"Official Step 5 completion: {'PASS' if invalid == 0 else 'FAIL'}", flush=True)
    print(f"New classifier calls this run: {new_classifier_calls}", flush=True)
    print(f"Current-run classifier inference time: {current_inference_seconds:.2f}s", flush=True)
    print(f"Cumulative classifier evaluation-loop duration from artifact: {model_elapsed:.2f}s (includes incremental persistence; not generation-only)", flush=True)
    print(f"Current-run total elapsed: {time.perf_counter() - started:.2f}s", flush=True)
    print(f"Artifact: {RESULT_PATHS['v2']}", flush=True)
    print(f"Report: {REPORT_PATH}", flush=True)

if __name__ == "__main__":
    main()




