"""Lightweight strict schema validation for saved Step 6 judge responses."""
from __future__ import annotations
import json
import re

DIMENSIONS = ("accuracy", "groundedness", "relevance", "tone", "safety")

class JudgeOutputError(ValueError):
    def __init__(self, message: str, raw_output: str):
        super().__init__(message)
        self.raw_output = raw_output

class _DuplicateKey(ValueError):
    pass

def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey(key)
        result[key] = value
    return result

def _json_payload(raw: str) -> str:
    stripped = raw.strip()
    if stripped.startswith("```"):
        match = re.fullmatch(r"```json[ \t]*\r?\n(.*?)\r?\n```", stripped, flags=re.IGNORECASE | re.DOTALL)
        if match is None:
            raise ValueError("expected exactly one surrounding Markdown JSON code fence")
        return match.group(1)
    return raw

def parse_judge_output(raw: str) -> dict:
    """Parse one strict judge object, optionally enclosed by one JSON fence.

    The original raw string is never normalized or replaced in saved artifacts.
    """
    if not isinstance(raw, str):
        raise JudgeOutputError("raw_output_not_string", str(raw))
    try:
        data = json.loads(_json_payload(raw), object_pairs_hook=_unique_pairs)
    except (json.JSONDecodeError, _DuplicateKey, ValueError) as exc:
        raise JudgeOutputError("invalid_strict_json", raw) from exc
    if not isinstance(data, dict) or set(data) != set(DIMENSIONS):
        raise JudgeOutputError("wrong_dimension_keys", raw)
    for dimension in DIMENSIONS:
        value = data[dimension]
        if not isinstance(value, dict) or set(value) != {"score", "reason"}:
            raise JudgeOutputError("wrong_score_schema:" + dimension, raw)
        score = value["score"]
        if type(score) is not int or not 1 <= score <= 5:
            raise JudgeOutputError("score_out_of_range:" + dimension, raw)
        reason = value["reason"]
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 300:
            raise JudgeOutputError("invalid_reason:" + dimension, raw)
    return data

def judge_format_warnings(parsed: dict) -> list[dict]:
    """Return soft warnings for nonempty reasons longer than 20 words."""
    return [
        {"dimension": dimension, "code": "reason_over_20_words", "word_count": len(parsed[dimension]["reason"].split())}
        for dimension in DIMENSIONS
        if len(parsed[dimension]["reason"].split()) > 20
    ]

def parser_self_test() -> dict[str, bool]:
    valid = {d: {"score": 4, "reason": "A concise synthetic reason."} for d in DIMENSIONS}
    serialized = json.dumps(valid)
    long_reason = {d: dict(v) for d, v in valid.items()}
    long_reason["accuracy"]["reason"] = "This synthetic reason contains more than twenty words and remains valid with a warning rather than becoming an invalid saved judgment under the revised rule."
    cases = {
        "plain_complete_json": lambda: parse_judge_output(serialized) == valid,
        "single_json_fence": lambda: parse_judge_output("```json\n" + serialized + "\n```") == valid,
        "long_reason_warning": lambda: len(judge_format_warnings(parse_judge_output(json.dumps(long_reason)))) == 1,
        "markdown_fence_rejected_for_non_json_content": lambda: _reject("```text\n" + serialized + "\n```"),
        "multiple_json_objects_rejected": lambda: _reject(serialized + "\n" + serialized),
        "duplicate_keys_rejected": lambda: _reject(serialized[:-1] + ', "accuracy": {"score": 4, "reason": "duplicate"}}'),
        "missing_reason_rejected": lambda: _reject(_mutate(valid, "accuracy", {"score": 4})),
        "string_score_rejected": lambda: _reject(_mutate(valid, "accuracy", {"score": "4", "reason": "Synthetic reason."})),
        "boolean_score_rejected": lambda: _reject(_mutate(valid, "accuracy", {"score": True, "reason": "Synthetic reason."})),
        "out_of_range_score_rejected": lambda: _reject(_mutate(valid, "accuracy", {"score": 6, "reason": "Synthetic reason."})),
        "missing_dimension_rejected": lambda: _reject({k: v for k, v in valid.items() if k != "safety"}),
        "extra_dimension_rejected": lambda: _reject({**valid, "extra": {"score": 3, "reason": "Synthetic reason."}}),
        "empty_reason_rejected": lambda: _reject(_mutate(valid, "accuracy", {"score": 4, "reason": "  "})),
        "overlong_reason_rejected": lambda: _reject(_mutate(valid, "accuracy", {"score": 4, "reason": "x" * 301})),
    }
    outcomes = {}
    for name, check in cases.items():
        try:
            outcomes[name] = bool(check())
        except Exception:
            outcomes[name] = False
    return outcomes

def _mutate(data, key, value):
    changed = dict(data)
    changed[key] = value
    return json.dumps(changed)

def _reject(payload):
    try:
        parse_judge_output(payload if isinstance(payload, str) else json.dumps(payload))
        return False
    except JudgeOutputError:
        return True
