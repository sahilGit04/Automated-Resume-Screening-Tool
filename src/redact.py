"""Simple in-memory redaction for candidate personal details."""

import re
from collections.abc import Iterable


_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_URL = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
_ADDRESS_LINE = re.compile(
    r"(?im)^\s*(?:home\s+)?address\s*[:\-].*$|^\s*street\s*[:\-].*$"
)
_NAME_LINE = re.compile(
    r"(?im)^\s*(?:candidate|applicant|full\s+name|name)\s*[:\-].*$"
)


def redact_resume(text: str) -> str:
    """Remove common resume identifiers before text is sent to an LLM."""
    redacted = _ADDRESS_LINE.sub("[REDACTED ADDRESS]", text)
    redacted = _NAME_LINE.sub("[REDACTED NAME]", redacted)
    redacted = _EMAIL.sub("[REDACTED EMAIL]", redacted)
    redacted = _URL.sub("[REDACTED LINK]", redacted)
    redacted = _PHONE.sub("[REDACTED PHONE]", redacted)

    lines = redacted.splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        if _looks_like_name(line):
            lines[index] = "[REDACTED NAME]"
        break
    return "\n".join(lines)


def verify_evidence_snippets(
    snippets: Iterable[str], resume_text: str
) -> list[str]:
    """Keep only snippets copied verbatim from the supplied resume text."""
    verified = []
    for snippet in snippets:
        value = snippet.strip()
        if value and value in resume_text and value not in verified:
            verified.append(value)
    return verified


def _looks_like_name(line: str) -> bool:
    """Recognize a likely standalone name heading without external NLP."""
    value = line.strip()
    if len(value) > 60 or any(char.isdigit() for char in value):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", value)
    if not 2 <= len(words) <= 4 or len(words) != len(value.split()):
        return False
    common_headings = {"resume", "curriculum", "vitae", "profile", "summary"}
    return not any(word.lower() in common_headings for word in words)
