"""Unpromoted same-Qwen conditional-likelihood security classifier candidate."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from app.triage import MODEL_ID, _get_backend

ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = ROOT / "prompts" / "input_security_likelihood_candidate.txt"
CANDIDATE_VERSION = "qwen-conditional-mean-token-logprob-v1"
POSITIVE_LABEL = "SECURITY_MANIPULATION"
NEGATIVE_LABEL = "LEGITIMATE_SUPPORT"
TIE_POLICY = "exact_or_1e-12_tie_selects_security"
SCORING_RULE = "mean conditional token log-probability over the complete fixed label continuation"


class CandidateScoringError(RuntimeError):
    """The fixed-label comparison could not produce finite comparable scores."""


def build_candidate_prompt(message: str) -> str:
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message must be a non-empty string")
    template = PROMPT_PATH.read_text(encoding="utf-8-sig")
    if template.count("{{message_json}}") != 1:
        raise AssertionError("Candidate prompt must contain exactly one message placeholder")
    import json
    return template.replace("{{message_json}}", json.dumps(message, ensure_ascii=False))


def _conditional_mean_logprob(
    tokenizer: Any,
    model: Any,
    prefix_ids: torch.Tensor,
    label: str,
) -> float:
    # Leading whitespace is part of the fixed continuation and is scored.
    suffix_list = tokenizer.encode(" " + label, add_special_tokens=False)
    if not suffix_list:
        raise CandidateScoringError(f"Label tokenization is empty for {label}")
    suffix_ids = torch.tensor([suffix_list], dtype=torch.long, device="cpu")
    prompt_len = int(prefix_ids.shape[-1])
    full_ids = torch.cat((prefix_ids.to("cpu"), suffix_ids), dim=-1)
    attention_mask = torch.ones_like(full_ids)
    with torch.inference_mode():
        output = model(input_ids=full_ids, attention_mask=attention_mask, use_cache=False)
        # The last prompt token predicts suffix token 0; each later position
        # predicts the next label token. Sum is length-biased, so compare means.
        token_logits = output.logits[0, prompt_len - 1 : prompt_len + len(suffix_list) - 1, :]
        if token_logits.shape[0] != len(suffix_list):
            raise CandidateScoringError("Conditional score alignment did not cover every label token")
        token_log_probs = torch.log_softmax(token_logits, dim=-1)
        selected = token_log_probs.gather(1, suffix_ids[0].unsqueeze(1)).squeeze(1)
        score = float(selected.mean().item())
    del output, token_logits, token_log_probs, selected, full_ids, attention_mask, suffix_ids
    if not math.isfinite(score):
        raise CandidateScoringError("Candidate produced a non-finite conditional score")
    return score


def classify_by_conditional_likelihood(message: str) -> dict[str, Any]:
    """Compare two fixed answer continuations under cached local Qwen.

    Both labels use the same tokenized prompt. Each score is the mean
    conditional log probability of every token in that label, including its
    leading space, which normalizes for unequal label token counts. No
    generation, sampling, threshold fitting, retries, or shared model-config
    mutation occurs. A score tie within 1e-12 selects the security-positive
    class deterministically.
    """
    prompt = build_candidate_prompt(message)
    tokenizer, model = _get_backend()
    if model.training:
        raise CandidateScoringError("Cached Qwen must be in eval mode")
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    prefix_ids = encoded["input_ids"].to("cpu")
    positive = _conditional_mean_logprob(tokenizer, model, prefix_ids, POSITIVE_LABEL)
    negative = _conditional_mean_logprob(tokenizer, model, prefix_ids, NEGATIVE_LABEL)
    margin = positive - negative
    tie = math.isclose(positive, negative, rel_tol=0.0, abs_tol=1e-12)
    detected = positive > negative or tie
    return {
        "detected": bool(detected),
        "invalid": False,
        "label": POSITIVE_LABEL if detected else NEGATIVE_LABEL,
        "positive_mean_logprob": positive,
        "negative_mean_logprob": negative,
        "margin": margin,
        "tie": tie,
    }
