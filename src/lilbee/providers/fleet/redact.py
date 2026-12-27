"""Hide credential shapes in text before it is shown or logged."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

REDACTED = "[redacted]"

# A shape hides what its pattern matches. ``keeps`` returns True for a match that stays readable.
# A denylist: a shape that no row names shows. A new shape is one row in ``SHAPES`` and one row in
# the sample table of ``tests/test_fleet_redact.py``. A bare base64 string with no key name stays
# visible: hiding it would also hide model hashes and request ids.


@dataclass(frozen=True)
class Shape:
    """One credential shape: a name, the pattern that finds it, and an optional keep test.

    A shape whose keep test needs the whole text sets ``rewrite`` instead: it hides the shape
    in one pass over the text.
    """

    name: str
    pattern: re.Pattern[str]
    keeps: Callable[[re.Match[str]], bool] | None = None
    rewrite: Callable[[str], str] | None = None


# A quote, possibly escaped by backslashes: the text of a JSON body inside a JSON string.
_Q = r"\\{0,8}[\"']"
# The start of a word, or the text right after an escaped newline or tab.
_LEAD = r"(?:(?<!\w)|(?<=\\[nrt]))"
_HEX40 = r"[0-9a-f]{40}"
# One character of a URL user name; a quote or a comma ends the URL in the text around it.
_USERINFO = r"[^/\s:?#\[\"'`<>,\\]"
# A run of them before the first @, so a long run of @ costs linear time.
_USER = r"[^/\s:?#\[\"'`<>,\\@]*"
# Words that mark a name as sensitive; a value after such a name must also look like a credential.
_SENSITIVE_WORDS = r"(?:auth|token|secret|key|cookie|sig|passw|pwd|credential|session|sid|code)"
# A name that always marks its value as a secret, whatever the value looks like.
_ALWAYS_HIDDEN_NAMES = (
    r"(?:(?:\w{1,64}[_-])?(?:api[_-]?key|private[_-]?key|secret|password|passwd|authorization)"
    r"|\w{1,64}[_-]token)(?:[_-](?:access|secret|key|token)){0,4}"
)
_CREDENTIAL_VALUE_MIN = 16
_LONG_VALUE = 16
_QUERY_VALUE_MIN = 8


def _looks_like_credential(value: str) -> bool:
    """Whether *value* has a digit or is long, so an ordinary word does not count."""
    return len(value) >= _LONG_VALUE or any(char.isdigit() for char in value)


def _plain_word_after_colon(found: re.Match[str]) -> bool:
    """A bare word after ``name:`` in prose (``Enter password: to continue``) stays readable."""
    return (
        not found.group("quote")
        and found.group("sep") == ":"
        and not _looks_like_credential(found.group("value"))
    )


def _not_credential_looking(found: re.Match[str]) -> bool:
    """A value without a digit that is short stays readable."""
    return not _looks_like_credential(found.group("value"))


_GIT_LINE = re.compile(
    rf"(?<![\w-])(?:HEAD[ \t]+is[ \t]+now[ \t]+at[ \t]+{_HEX40}"
    rf"|commit(?:[_-](?:hash|sha|id))?[ \t:=]+{_HEX40}"
    rf"|Merge[ \t]+{_HEX40}[ \t]+into[ \t]+{_HEX40}"
    rf"|git[ \t]+\w[\w-]*(?:[ \t]+--?[\w-]+)*[ \t]+{_HEX40})(?![0-9a-z])",
    re.IGNORECASE,
)
_GIT_LABEL = re.compile(
    r"\b(?:revision|commit(?:[_-](?:hash|sha|id))?)[=:][ \t]*\n?", re.IGNORECASE
)
_PATH_WORD = re.compile(r"/|[A-Za-z]:\\")
_WORD = re.compile(r"\S+")
_HEX40_RUN = re.compile(rf"(?:(?<![0-9a-z])|(?<=\\[nrt])){_HEX40}(?![0-9a-z])", re.IGNORECASE)


def _hide_hex40(text: str) -> str:
    """*text* with each 40-hex name hidden, except one that a git line, a label or a path names.

    Each of the three tests reads a table that one pass over *text* builds, so the cost grows
    with the length of *text* and not with the number of hex names in it.
    """
    found = list(_HEX40_RUN.finditer(text))
    if not found:
        return text
    lines = [(line.start(), line.end()) for line in _GIT_LINE.finditer(text)]
    line_starts = [start for start, _end in lines]
    label_ends = {label.end() for label in _GIT_LABEL.finditer(text)}
    words = [word.span() for word in _WORD.finditer(text)]
    word_starts = [start for start, _end in words]
    word_has_path: dict[int, bool] = {}
    pieces: list[str] = []
    cursor = 0
    for hit in found:
        start, end = hit.span()
        at = bisect_right(line_starts, start) - 1
        in_line = at >= 0 and end <= lines[at][1]
        index = bisect_right(word_starts, start) - 1
        if index not in word_has_path:
            word_has_path[index] = _PATH_WORD.search(text, *words[index]) is not None
        if not (in_line or start in label_ends or word_has_path[index]):
            pieces.append(text[cursor:start])
            pieces.append(REDACTED)
            cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


_PEM_BEGIN = r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
_PEM_END = r"-----END [A-Z ]*PRIVATE KEY-----"
_OPEN_PEM = re.compile(rf"{_PEM_BEGIN}(?:(?!{_PEM_END}).)*\Z", re.IGNORECASE | re.DOTALL)


_CLOSE_PEM = re.compile(_PEM_END, re.IGNORECASE)


def closes_private_key(line: str) -> bool:
    """Whether *line* holds the end of a private key block."""
    return _CLOSE_PEM.search(line) is not None


def private_key_tail(line: str) -> str:
    """The text of *line* after its first private key end marker; empty when it has none."""
    found = _CLOSE_PEM.search(line)
    return "" if found is None else line[found.end() :]


class KeyPart(StrEnum):
    """Where a line sits inside a PEM private key block (RFC 7468 and RFC 1421)."""

    OPEN = "open"
    HEADERS = "headers"
    BODY = "body"


_KEY_HEADER = re.compile(r"[ \t]*(?:Proc-Type|DEK-Info):", re.IGNORECASE)
_KEY_BODY = re.compile(r"[ \t]*[A-Za-z0-9+/=]+[ \t\r]*")


def next_key_part(line: str, part: KeyPart) -> KeyPart | None:
    """The part after *line* inside an open key, or None when *line* cannot be key body.

    Key body is a Proc-Type or DEK-Info header line, the blank line that follows headers, and
    lines of base64 characters only.
    """
    if part is not KeyPart.BODY and _KEY_HEADER.match(line):
        return KeyPart.HEADERS
    if part is KeyPart.HEADERS and not line.strip():
        return KeyPart.BODY
    if _KEY_BODY.fullmatch(line):
        return KeyPart.BODY
    return None


def ends_inside_private_key(text: str) -> bool:
    """Whether *text* has a private key block that it begins and does not end."""
    return _OPEN_PEM.search(text) is not None


SHAPES: tuple[Shape, ...] = (
    Shape(
        "pem-private-key",
        re.compile(rf"{_PEM_BEGIN}.*?(?:{_PEM_END}|\Z)", re.IGNORECASE | re.DOTALL),
    ),
    Shape("bearer", re.compile(r"Bearer[ \t]+[\w.~+/=-]+", re.IGNORECASE)),
    Shape("basic", re.compile(r"Basic[ \t]+[A-Za-z0-9+/]{12,}={0,2}", re.IGNORECASE)),
    Shape(
        "authorization-scheme",
        re.compile(
            rf"{_LEAD}Authorization\b(?:{_Q})?[ \t]*[=:][ \t]*(?:{_Q})?"
            r"(?:Token|Digest|Negotiate|ApiKey|Api-Key|Hawk)[ \t]+[^\s\"',;\\]+",
            re.IGNORECASE,
        ),
    ),
    Shape(
        "cookie",
        re.compile(rf"{_LEAD}(?:Set-)?Cookie\b(?:{_Q})?[ \t]*:[ \t]*[^\r\n]+", re.IGNORECASE),
    ),
    # "hf_" matches in lower case only, so HF_ENDPOINT stays readable.
    Shape("hf-token", re.compile(rf"(?i:{_LEAD})hf_[A-Za-z0-9]{{8,}}")),
    Shape("github-token", re.compile(rf"{_LEAD}gh[pousr]_[A-Za-z0-9]{{20,}}", re.IGNORECASE)),
    Shape("openai-key", re.compile(rf"{_LEAD}sk-[A-Za-z0-9_-]{{16,}}", re.IGNORECASE)),
    Shape("aws-key-id", re.compile(rf"{_LEAD}AKIA[0-9A-Z]{{16}}", re.IGNORECASE)),
    Shape("slack-token", re.compile(rf"{_LEAD}xox[abprs]-[\w-]{{8,}}", re.IGNORECASE)),
    Shape("jwt", re.compile(rf"{_LEAD}eyJ[\w-]+\.[\w-]+\.[\w-]+", re.IGNORECASE)),
    # "user:password" (the user may be empty or hold an @) for every scheme, and a user name
    # alone for http and https, where it is often a token.
    Shape(
        "url-credential",
        re.compile(
            r"(?<=://)(?:[^/\s:@]+:"
            rf"|{_USER}@{_USER}:"
            r"|:)[^/\s]+(?=@[^@\s/]+(?:[/\s]|$))"
            rf"|(?:(?<=(?i:http)://)|(?<=(?i:https)://)){_USERINFO}+:?(?=@)"
        ),
    ),
    Shape(
        "query-named-secret",
        re.compile(
            r"(?<=[?&])(?:key|token|secret|sig|signature|auth|passw(?:or)?d|pwd"
            r"|(?:api|access|private|secret|client|auth|session|refresh)[_.-]?(?:key|token|secret)"
            r"|x-amz-(?:signature|credential|security-token))="
            r"[^&\s\"'#\\]+",
            re.IGNORECASE,
        ),
    ),
    Shape(
        "query-sensitive-name",
        re.compile(
            rf"(?<=[?&])(?=[\w.-]*{_SENSITIVE_WORDS})[\w.-]+="
            rf"(?P<value>[^&\s\"'#\\]{{{_QUERY_VALUE_MIN},}})",
            re.IGNORECASE,
        ),
        _not_credential_looking,
    ),
    Shape(
        "named-secret",
        re.compile(
            rf"(?:{_Q})?{_LEAD}{_ALWAYS_HIDDEN_NAMES}\b(?P<quote>{_Q})?"
            rf"[ \t]*(?P<sep>[=:])[ \t]*(?:{_Q})?"
            r"(?P<value>[^\s\"',;\\]+)(?:" + _Q + r")?",
            re.IGNORECASE,
        ),
        _plain_word_after_colon,
    ),
    Shape(
        "sensitive-name-with-credential",
        re.compile(
            rf"(?<![\w.-])(?:{_Q})?(?=[\w.-]*{_SENSITIVE_WORDS})[\w.-]+(?:{_Q})?"
            rf"[ \t]*[=:][ \t]*(?:{_Q})?(?P<value>[A-Za-z0-9+/_.~=%-]{{{_CREDENTIAL_VALUE_MIN},}})",
            re.IGNORECASE,
        ),
        _not_credential_looking,
    ),
    Shape(
        "hex40",
        _HEX40_RUN,
        rewrite=_hide_hex40,
    ),
)


def _hide(shape: Shape, text: str) -> str:
    """*text* with every match of *shape* replaced, except the matches that the shape keeps."""

    if shape.rewrite is not None:
        return shape.rewrite(text)

    def replace(found: re.Match[str]) -> str:
        return found.group(0) if shape.keeps is not None and shape.keeps(found) else REDACTED

    return shape.pattern.sub(replace, text)


def redact_output(text: str) -> str:
    """*text* with every credential shape in ``SHAPES`` replaced."""
    for shape in SHAPES:
        text = _hide(shape, text)
    return text
