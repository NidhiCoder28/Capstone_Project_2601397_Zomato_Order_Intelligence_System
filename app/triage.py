"""Reusable local Qwen support-ticket classifier with strict JSON validation."""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
ALLOWED_CATEGORIES = (
    "account",
    "delivery_delay",
    "food_quality",
    "payment_failure",
    "refund",
    "wrong_item",
)
MAX_NEW_TOKENS = 64


class TriageOutputError(ValueError):
    """A generated response was not exactly one valid category JSON object."""

    def __init__(self, error_types: tuple[str, ...], message: str):
        super().__init__(message)
        self.error_types = error_types


class _DuplicateJSONKeyError(ValueError):
    pass


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJSONKeyError(key)
        result[key] = value
    return result


def _load_local_model():
    """Load the cached model and tokenizer once, on CPU, without network access."""
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        local_files_only=True,
        trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        low_cpu_mem_usage=True,
        dtype=torch.float32,
    )
    model.to(torch.device("cpu"))
    model.eval()
    return tokenizer, model


@lru_cache(maxsize=1)
def _get_backend():
    return _load_local_model()


def _parse_category(raw_output: str) -> str:
    try:
        payload = json.loads(raw_output, object_pairs_hook=_unique_object)
    except _DuplicateJSONKeyError as exc:
        raise TriageOutputError(("duplicate_keys",), "Duplicate JSON key") from exc
    except json.JSONDecodeError as exc:
        raise TriageOutputError(("malformed_json",), "Output is not strict JSON") from exc

    if not isinstance(payload, dict):
        raise TriageOutputError(("non_object_json",), "JSON output must be an object")

    errors: list[str] = []
    keys = set(payload)
    if any(key != "category" for key in keys):
        errors.append("extra_keys")
    if "category" not in keys:
        errors.append("missing_key")
    if errors:
        raise TriageOutputError(tuple(errors), "Output must contain only the category key")

    category = payload["category"]
    if not isinstance(category, str) or category not in ALLOWED_CATEGORIES:
        raise TriageOutputError(("invalid_label",), "Category is not an allowed label")
    return category


def classify_ticket(text: str, prompt: str) -> str:
    """Classify one ticket; invalid model output raises TriageOutputError without retry."""
    if not isinstance(text, str):
        raise TypeError("Ticket text must be a string")
    tokenizer, model = _get_backend()
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {
        key: value.to("cpu") if hasattr(value, "to") else value
        for key, value in inputs.items()
    }
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            top_k=50,
            max_new_tokens=MAX_NEW_TOKENS,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    input_length = inputs["input_ids"].shape[-1]
    new_tokens = generated[0, input_length:]
    raw_output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return _parse_category(raw_output)


def backend_description() -> str:
    return (
        f"{MODEL_ID} via Transformers, cached local files only, CPU, float32, "
        "low_cpu_mem_usage=True, greedy decoding (do_sample=False)"
    )