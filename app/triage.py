"""Reusable local Qwen support-ticket classifier and grounded answer generator."""
from __future__ import annotations
import json
from functools import lru_cache
from typing import Any
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
ALLOWED_CATEGORIES = ("account", "delivery_delay", "food_quality", "payment_failure", "refund", "wrong_item")
MAX_NEW_TOKENS = 64
class TriageOutputError(ValueError):
    """A generated response was not exactly one valid category JSON object."""
    def __init__(self, error_types: tuple[str, ...], message: str):
        super().__init__(message); self.error_types = error_types
class _DuplicateJSONKeyError(ValueError): pass
def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result: raise _DuplicateJSONKeyError(key)
        result[key] = value
    return result
def _load_local_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, low_cpu_mem_usage=True, dtype=torch.float32)
    model.to(torch.device("cpu")); model.eval()
    return tokenizer, model
@lru_cache(maxsize=1)
def _get_backend(): return _load_local_model()
def _chat_generate(prompt: str, max_new_tokens: int) -> str:
    if not isinstance(prompt, str) or not prompt.strip(): raise ValueError("Prompt must be non-empty")
    if max_new_tokens < 1: raise ValueError("max_new_tokens must be positive")
    tokenizer, model = _get_backend()
    inputs = tokenizer.apply_chat_template([{"role":"user","content":prompt}], tokenize=True,
        add_generation_prompt=True, return_dict=True, return_tensors="pt")
    inputs = {k: v.to("cpu") if hasattr(v, "to") else v for k,v in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
    n = inputs["input_ids"].shape[-1]
    return tokenizer.decode(generated[0,n:], skip_special_tokens=True).strip()
def generate_response(prompt: str, max_new_tokens: int = 128) -> str:
    """Generate deterministically with the shared cached local Qwen model."""
    return _chat_generate(prompt, max_new_tokens)
def _parse_category(raw_output: str) -> str:
    try: payload = json.loads(raw_output, object_pairs_hook=_unique_object)
    except _DuplicateJSONKeyError as exc: raise TriageOutputError(("duplicate_keys",),"Duplicate JSON key") from exc
    except json.JSONDecodeError as exc: raise TriageOutputError(("malformed_json",),"Output is not strict JSON") from exc
    if not isinstance(payload, dict): raise TriageOutputError(("non_object_json",),"JSON output must be an object")
    keys=set(payload); errors=[]
    if any(k!="category" for k in keys): errors.append("extra_keys")
    if "category" not in keys: errors.append("missing_key")
    if errors: raise TriageOutputError(tuple(errors),"Output must contain only the category key")
    category=payload["category"]
    if not isinstance(category,str) or category not in ALLOWED_CATEGORIES:
        raise TriageOutputError(("invalid_label",),"Category is not an allowed label")
    return category
def classify_ticket(text: str, prompt: str) -> str:
    """Classify one ticket; invalid model output raises without retry."""
    if not isinstance(text,str): raise TypeError("Ticket text must be a string")
    tokenizer,model=_get_backend()
    inputs=tokenizer.apply_chat_template([{"role":"user","content":prompt}],tokenize=True,
        add_generation_prompt=True,return_dict=True,return_tensors="pt")
    inputs={k:v.to("cpu") if hasattr(v,"to") else v for k,v in inputs.items()}
    with torch.inference_mode():
        generated=model.generate(**inputs,do_sample=False,
            max_new_tokens=MAX_NEW_TOKENS,eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.eos_token_id)
    n=inputs["input_ids"].shape[-1]
    return _parse_category(tokenizer.decode(generated[0,n:],skip_special_tokens=True).strip())
def backend_description() -> str:
    return f"{MODEL_ID} via Transformers, cached local files only, CPU, float32, low_cpu_mem_usage=True, greedy decoding (do_sample=False)"

