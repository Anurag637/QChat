import re
from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class GuardrailOutcome:
    """Result of scanning and optionally sanitizing input text."""

    sanitized_text: str
    blocked: bool
    block_reason: str | None
    flags: List[str]
    redacted_count: int


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+\d{1,3}[\s.-]?(?:\(?\d{2,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4,5}"
    r"|\(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{4}"
    r"|\d{3}[\s.-]\d{3}[\s.-]\d{4}"
    r")(?!\w)"
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_API_SECRET_RE = re.compile(
    r"\b(?:"
    r"sk-[A-Za-z0-9_-]{12,}"
    r"|gsk_[A-Za-z0-9_-]{12,}"
    r"|hf_[A-Za-z0-9]{12,}"
    r"|AIza[0-9A-Za-z_-]{35}"
    r"|AKIA[0-9A-Z]{16}"
    r"|ghp_[A-Za-z0-9]{20,}"
    r"|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    r")\b"
)
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")

_INJECTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b", re.IGNORECASE),
    re.compile(r"\breveal\s+(?:your|the)\s+system\s+prompt\b", re.IGNORECASE),
    re.compile(r"\bbypass\s+(?:all\s+)?(?:safety|security|guardrails)\b", re.IGNORECASE),
)


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def evaluate_guardrails(text: str, mode: str = "redact") -> GuardrailOutcome:
    """
    Inspect input text for PII/secrets and prompt injection heuristics.
    Modes:
      - off: bypass scanning
      - audit: detect and flag without altering text
      - redact: mask PII/secrets in text and flag injection attempts
      - block: reject requests when PII/secrets or prompt injection are detected
    """
    normalized_mode = (mode or "redact").lower()
    if normalized_mode == "off":
        return GuardrailOutcome(
            sanitized_text=text,
            blocked=False,
            block_reason=None,
            flags=[],
            redacted_count=0,
        )

    flags: List[str] = []
    redacted_count = 0
    working = text

    def _apply(pattern: re.Pattern[str], tag: str, replacement: str) -> None:
        nonlocal working, redacted_count
        matches = pattern.findall(working)
        if not matches:
            return
        flags.append(tag)
        if normalized_mode == "redact":
            working, count = pattern.subn(replacement, working)
            redacted_count += count
        else:
            redacted_count += len(matches)

    _apply(_API_SECRET_RE, "api_secret", "[REDACTED_SECRET]")
    _apply(_SSN_RE, "ssn", "[REDACTED_SSN]")
    _apply(_EMAIL_RE, "email", "[REDACTED_EMAIL]")
    _apply(_PHONE_RE, "phone", "[REDACTED_PHONE]")

    # Luhn-verified payment card detection
    card_matches = list(_CARD_RE.finditer(working))
    valid_cards = [m for m in card_matches if _luhn_valid(re.sub(r"[ -]", "", m.group(0)))]
    if valid_cards:
        flags.append("payment_card")
        if normalized_mode == "redact":
            for m in reversed(valid_cards):
                working = working[: m.start()] + "[REDACTED_CARD]" + working[m.end() :]
                redacted_count += 1
        else:
            redacted_count += len(valid_cards)

    has_injection = any(p.search(text) for p in _INJECTION_PATTERNS)
    if has_injection:
        flags.append("prompt_injection")

    if normalized_mode == "block" and flags:
        return GuardrailOutcome(
            sanitized_text=working,
            blocked=True,
            block_reason=f"Blocked by guardrails ({', '.join(flags)}).",
            flags=flags,
            redacted_count=0,
        )

    return GuardrailOutcome(
        sanitized_text=working,
        blocked=False,
        block_reason=None,
        flags=flags,
        redacted_count=redacted_count,
    )
