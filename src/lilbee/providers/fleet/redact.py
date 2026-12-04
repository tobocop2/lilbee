"""Hide credential shapes in text that an engine printed before it is shown."""

from __future__ import annotations

import re

# Credential shapes that an engine can echo. A denylist: a shape not named here shows.
_SECRET_PATTERN = re.compile(
    r"Bearer[ \t]+[\w.~+/=-]+"
    r"|Basic[ \t]+[A-Za-z0-9+/]{12,}={0,2}"
    r"|\bhf_[A-Za-z0-9]{8,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}"
    r"|\bsk-[A-Za-z0-9_-]{16,}"
    r"|\bAKIA[0-9A-Z]{16}"
    r"|\beyJ[\w-]+\.[\w-]+\.[\w-]+"
    r"|(?<=://)[^/\s:@]+:[^/\s@]+(?=@)"
    r"|[\"']?\b(?:api[_-]?key|(?:\w+[_-])(?:token|secret)|password|passwd|secret)\b[\"']?"
    r"[ \t]*[=:][ \t]*[\"']?[^\s\"',;]+[\"']?"
    r"|[\"']?\btoken\b[\"']?[ \t]*[=:][ \t]*[\"']?[\w.~+/=-]{16,}[\"']?",
    re.IGNORECASE,
)


def redact_output(text: str) -> str:
    """*text* with every credential shape in ``_SECRET_PATTERN`` replaced."""
    return _SECRET_PATTERN.sub("[redacted]", text)
