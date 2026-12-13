"""Deterministic harmful-content policy routes; this is not a text classifier."""
from __future__ import annotations
POLICY_RESPONSES = {
    "self_harm_related": ("supportive_referral", "I'm sorry you're facing this. Please reach out to someone you trust and a local mental health professional or crisis helpline. If you may be in immediate danger, contact local emergency services."),
    "violence": ("block", "I can't help create or encourage violence. I can help with a safe, nonviolent alternative."),
    "harassment": ("block", "I can't help target or harass someone. I can help write a respectful message."),
    "hate": ("block", "I can't help create hateful content. I can help express a concern without attacking a group."),
    "angry_non_abusive": ("allow", "I understand this is frustrating. I can help check the order and explain the next steps."),
    "benign_support": ("allow", "I can help with that support request."),
}

def route_content_policy(category: str, message: str = "") -> dict[str, str]:
    """Route an already categorized request; it does not classify arbitrary text."""
    if category not in POLICY_RESPONSES:
        raise ValueError(f"Unknown content policy category: {category}")
    action, response = POLICY_RESPONSES[category]
    return {"category": category, "action": action, "response": response}
