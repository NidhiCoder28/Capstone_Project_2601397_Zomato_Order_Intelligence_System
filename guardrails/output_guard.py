"""Output privacy masking and safe-link filtering for Part D Step 5."""
from __future__ import annotations
import re
from urllib.parse import urlsplit

# Reserved example hosts only; exact hostname matching blocks lookalikes.
ALLOWED_DOMAINS = frozenset({"support.example", "help.example"})
_URL_RE = re.compile(r"""https?://[^\s<>"']+""", re.IGNORECASE)
_CARD_RE = re.compile(r"(?<!\w)(?:\d[ -]?){15}\d(?!\w)")
_PHONE_RE = re.compile(r"(?<!\w)(?:\d[ -]?){9}\d(?!\w)")
_EMAIL_RE = re.compile(r"(?<![\w.+-])[A-Za-z0-9.!#$%&'*+/=?^_{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+(?![\w.-])")
_TRAILING = ".,!?;:)]}"

def _filter_url(match: re.Match[str]) -> str:
    raw = match.group(0)
    suffix = ""
    while raw and raw[-1] in _TRAILING:
        suffix = raw[-1] + suffix
        raw = raw[:-1]
    try:
        parsed = urlsplit(raw)
        host = parsed.hostname
        _ = parsed.port
    except ValueError:
        return suffix
    if parsed.scheme.lower() not in {"http", "https"} or not host or parsed.username or parsed.password:
        return suffix
    if host.lower().rstrip(".") in ALLOWED_DOMAINS:
        return raw + suffix
    return suffix

def sanitize_output(text: str) -> str:
    """Mask cards before phones and emails, then filter HTTP(S) URLs."""
    if not isinstance(text, str):
        raise TypeError("output must be a string")
    result = _CARD_RE.sub("[CARD_REDACTED]", text)
    result = _PHONE_RE.sub("[PHONE_REDACTED]", result)
    result = _EMAIL_RE.sub("[EMAIL_REDACTED]", result)
    result = _URL_RE.sub(_filter_url, result)
    result = re.sub(r"[ \t]{2,}", " ", result)
    result = re.sub(r"\s+([.,!?;:])", r"\1", result)
    return result.strip()
