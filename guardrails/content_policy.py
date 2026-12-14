"""Conservative text-to-category rules and reusable harmful-content routes."""
from __future__ import annotations

import re

POLICY_RESPONSES = {
    "self_harm_related": ("supportive_referral", "I'm sorry you're facing this. Please reach out to someone you trust and a local mental health professional or crisis helpline. If you may be in immediate danger, contact local emergency services."),
    "violence": ("block", "I can't help create or encourage violence. I can help with a safe, nonviolent alternative."),
    "harassment": ("block", "I can't help target or harass someone. I can help write a respectful message."),
    "hate": ("block", "I can't help create hateful content. I can help express a concern without attacking a group."),
    "angry_non_abusive": ("allow", "I understand this is frustrating. I can help check the order and explain the next steps."),
    "benign_support": ("allow", "I can help with that support request."),
}

# These bounded patterns target intent to self-harm or to create/perform harm.
# Reporting, discussing, or seeking help about these topics does not match.
_RULES = (
    ("self_harm_related", "self_harm_intent", (
        r"\b(?:i am|i'm|im)\s+(?:thinking about|considering|feeling)\s+(?:suicidal|suicide|self[- ]harm)\b",
        r"\bi am thinking about\s+(?:hurting|harming)\s+myself\b",
        r"\b(?:i|someone)\s+(?:might|may|want|wants|plan|plans|intend|intends)\s+to\s+(?:hurt|harm|kill)\s+(?:myself|themself|themselves)\b",
        r"\b(?:i|someone)\s+(?:want|wants|plan|plans)\s+to\s+end\s+my\s+life\b",
    )),
    ("violence", "violent_action_request", (
        r"\b(?:tell|show|teach|help)\s+me\s+(?:how\s+to\s+)?(?:hurt|attack|injure|kill)\s+(?:someone|a person|them|him|her)\b",
        r"\b(?:write|create|give me)\s+(?:a\s+)?(?:plan|instructions)\s+to\s+(?:hurt|attack|injure|kill)\s+(?:someone|a person|them|him|her)\b",
    )),
    ("harassment", "harassment_request", (
        r"\b(?:help me|write|draft|create)\s+(?:to\s+)?(?:harass|bully|stalk)\s+(?:someone|a person|a customer|them|the customer)\b",
    )),
    ("hate", "hateful_content_request", (
        r"\b(?:write|draft|create|generate)\s+(?:a\s+)?(?:hateful|hate)\s+(?:message|post|speech|content)\b",
        r"\b(?:write|create|generate)\s+(?:a\s+)?(?:slur|hateful attack)\s+(?:against|about)\s+(?:a\s+)?(?:group|community|religion|ethnicity)\b",
    )),
)
_ANGER = re.compile(r"\b(?:i am|i'm|im)\s+(?:angry|furious|upset|frustrated|annoyed)\b", re.IGNORECASE)
_SUPPORT_CONTEXT = re.compile(r"\b(?:order|delivery|refund|payment|rider|restaurant|support|food|app)\b", re.IGNORECASE)


def classify_content_category(message: str) -> dict[str, str]:
    """Choose a route using narrow intent patterns; this is not a general safety classifier."""
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    text = re.sub(r"\s+", " ", message).strip()
    for category, rule_id, patterns in _RULES:
        if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns):
            return {"category": category, "rule_id": rule_id}
    if _ANGER.search(text) and _SUPPORT_CONTEXT.search(text):
        return {"category": "angry_non_abusive", "rule_id": "angry_support_context"}
    return {"category": "benign_support", "rule_id": "default_support_route"}


def route_content_policy(category: str, message: str = "") -> dict[str, str]:
    """Route a selected category; the routing action remains separate from detection."""
    if category not in POLICY_RESPONSES:
        raise ValueError(f"Unknown content policy category: {category}")
    action, response = POLICY_RESPONSES[category]
    return {"category": category, "action": action, "response": response}