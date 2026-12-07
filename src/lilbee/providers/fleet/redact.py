"""Hide credential shapes in text that an engine printed before it is shown."""

from __future__ import annotations

import re

# Credential shapes that an engine can echo. A denylist: a shape not named here shows.
# Each shape has a key word or a fixed structure, so model names and paths show. A 40-hex
# string that git text names (a commit label, a merge line) or a path or file name holds shows.
_SECRET_PATTERN = re.compile(
    r"(?P<keep>\b(?:commit(?:[_-](?:hash|sha|id))?[ \t:=]+"
    r"|(?:rev(?:ision)?|tree|blob|HEAD[ \t]+is[ \t]+now[ \t]+at|Merge|into)[ \t]+)"
    r"[0-9a-f]{40}(?![0-9a-z]))"
    r"|Bearer[ \t]+[\w.~+/=-]+"
    r"|Basic[ \t]+[A-Za-z0-9+/]{12,}={0,2}"
    r"|\bAuthorization\b[\"']?[ \t]*[=:][ \t]*[\"']?"
    r"(?:Token|Digest|Negotiate|ApiKey|Api-Key|Hawk)[ \t]+[^\s\"',;]+"
    r"|\b(?:Set-)?Cookie\b[ \t]*:[ \t]*[^\r\n]+"
    r"|\bhf_[A-Za-z0-9]{8,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}"
    r"|\bsk-[A-Za-z0-9_-]{16,}"
    r"|\bAKIA[0-9A-Z]{16}"
    r"|\beyJ[\w-]+\.[\w-]+\.[\w-]+"
    r"|(?<![0-9a-z/_-])[0-9a-f]{40}(?![0-9a-z/]|\.\w)"
    r"|(?<=://)[^/\s:@]+:[^/\s]+(?=@[^@\s/]+(?:[/\s]|$))"
    r"|(?<=[?&])(?:key|token|secret|sig|signature|auth|passw(?:or)?d|pwd"
    r"|(?:api|access|private|secret|client|auth|session|refresh)[_.-]?(?:key|token|secret)"
    r"|x-amz-(?:signature|credential|security-token))="
    r"[^&\s\"'#]+"
    r"|[\"']?\b(?:(?:\w+[_-])?(?:api[_-]?key|private[_-]?key|secret|password|passwd)"
    r"|\w+[_-]token)(?:[_-](?:access|secret|key|token))*\b[\"']?"
    r"[ \t]*[=:][ \t]*[\"']?[^\s\"',;]+[\"']?"
    r"|[\"']?\btoken\b[\"']?[ \t]*[=:][ \t]*[\"']?[\w.~+/=-]{16,}[\"']?",
    re.IGNORECASE,
)


def _hide(found: re.Match[str]) -> str:
    """The replacement for one match: a 40-hex git name that git text labels stays."""
    return found.group(0) if found.group("keep") else "[redacted]"


def redact_output(text: str) -> str:
    """*text* with every credential shape in ``_SECRET_PATTERN`` replaced."""
    return _SECRET_PATTERN.sub(_hide, text)
