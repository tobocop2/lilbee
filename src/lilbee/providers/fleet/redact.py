"""Hide credential shapes in text before it is shown or logged."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, overload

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


SHAPES: tuple[Shape, ...] = (
    Shape(
        "pem-private-key",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
            re.IGNORECASE | re.DOTALL,
        ),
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
    Shape("hf-token", re.compile(rf"{_LEAD}hf_[A-Za-z0-9]{{8,}}", re.IGNORECASE)),
    Shape("github-token", re.compile(rf"{_LEAD}gh[pousr]_[A-Za-z0-9]{{20,}}", re.IGNORECASE)),
    Shape("openai-key", re.compile(rf"{_LEAD}sk-[A-Za-z0-9_-]{{16,}}", re.IGNORECASE)),
    Shape("aws-key-id", re.compile(rf"{_LEAD}AKIA[0-9A-Z]{{16}}", re.IGNORECASE)),
    Shape("slack-token", re.compile(rf"{_LEAD}xox[abprs]-[\w-]{{8,}}", re.IGNORECASE)),
    Shape("jwt", re.compile(rf"{_LEAD}eyJ[\w-]+\.[\w-]+\.[\w-]+", re.IGNORECASE)),
    Shape(
        "url-password",
        re.compile(r"(?<=://)[^/\s:@]+:[^/\s]+(?=@[^@\s/]+(?:[/\s]|$))"),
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


class RedactedError(Exception):
    """An exception whose message is clean by construction."""


class UpstreamError(RedactedError):
    """A text-only copy of an upstream exception: its redacted text and nothing else."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


_MAX_CHAIN_DEPTH = 64
# The C-level slots behind ``__cause__`` and ``__context__``: ``raise from`` writes them, and the
# interpreter's own traceback printer reads them, past any property a subclass puts over them.
RAW_CAUSE: Any = BaseException.__dict__["__cause__"]
RAW_CONTEXT: Any = BaseException.__dict__["__context__"]
_STR_FAILED = "<exception str() failed>"


def _copy_class(kind: type) -> type[UpstreamError]:
    """A class that is an ``UpstreamError`` and also *kind*, so a type test on the copy still holds.

    A *kind* that cannot share a class with ``UpstreamError``, or that is not an ``Exception``
    (so the copy would answer an ``except Exception``), gives the plain ``UpstreamError``.
    """
    if not issubclass(kind, Exception):
        return UpstreamError
    if kind not in _COPY_CLASSES:
        try:
            made = type(kind.__name__, (UpstreamError, kind), {"__module__": kind.__module__})
        except TypeError:
            made = UpstreamError
        _COPY_CLASSES[kind] = made
    return _COPY_CLASSES[kind]


# One copy class per exception class that was copied; the classes are few and live for the run.
_COPY_CLASSES: dict[type, type[UpstreamError]] = {}


def _safe_str(exc: BaseException) -> str:
    """The text of *exc*, or the words the traceback module uses when its ``__str__`` raises."""
    try:
        return str(exc)
    except Exception:
        return _STR_FAILED


def _copy_of(exc: BaseException, shown: str) -> BaseException:
    """A copy of *exc* that is an instance of its class and holds only *shown* as text."""
    kind = type(exc)
    cls = _copy_class(kind)
    try:
        copy = cls.__new__(cls, shown)
    except Exception:
        cls, copy = UpstreamError, UpstreamError(shown)
    if cls is UpstreamError:
        module = kind.__module__
        name = kind.__qualname__ if module == "builtins" else f"{module}.{kind.__qualname__}"
        copy.args = (f"{name}: {shown}",)
    else:
        copy.args = (shown,)
    return copy


class _Walk:
    """The state of one walk over a chain: the copy of each exception, and the links in progress."""

    def __init__(self) -> None:
        self.done: dict[int, BaseException] = {}
        self.active: set[int] = set()


def _cut_link(exc: BaseException) -> BaseException:
    """A copy of *exc* with its text and notes hidden and no chain below it."""
    copy = _copy_of(exc, redact_output(_safe_str(exc)))
    copy.__traceback__ = exc.__traceback__
    for note in getattr(exc, "__notes__", ()):
        copy.add_note(redact_output(str(note)))
    return copy


def _clean_or_none(exc: BaseException | None, walk: _Walk) -> BaseException | None:
    """The clean form of *exc*, or ``None`` when there is no exception."""
    return None if exc is None else _clean(exc, walk)


def _clean(exc: BaseException, walk: _Walk) -> BaseException:
    """*exc* when it holds no credential, else a copy; each exception is walked once."""
    key = id(exc)
    if key in walk.done:
        return walk.done[key]
    if key in walk.active or len(walk.active) >= _MAX_CHAIN_DEPTH:
        return _cut_link(exc)
    walk.active.add(key)
    try:
        result = _rebuild(exc, walk)
    finally:
        walk.active.discard(key)
    walk.done[key] = result
    return result


def _rebuild(exc: BaseException, walk: _Walk) -> BaseException:
    """*exc* itself when it and its chain are clean, else a text-only copy."""
    raw_cause = RAW_CAUSE.__get__(exc)
    raw_context = RAW_CONTEXT.__get__(exc)
    cause = _clean_or_none(raw_cause, walk)
    context = _clean_or_none(raw_context, walk)
    notes = [redact_output(str(note)) for note in getattr(exc, "__notes__", ())]
    text = _safe_str(exc)
    shown = redact_output(text)
    group = exc if isinstance(exc, BaseExceptionGroup) else None
    members: list[BaseException] = []
    if group is not None:
        members = [_clean(member, walk) for member in group.exceptions]
    unchanged_members = group is None or all(
        new is old for new, old in zip(members, group.exceptions, strict=True)
    )
    if (
        shown == text
        and cause is raw_cause
        and context is raw_context
        and unchanged_members
        and notes == list(getattr(exc, "__notes__", ()))
    ):
        return exc
    if group is not None:
        copy: BaseException = BaseExceptionGroup(redact_output(group.message), members)
    else:
        copy = _copy_of(exc, shown)
    copy.__traceback__ = exc.__traceback__
    copy.__cause__ = cause
    copy.__context__ = context
    copy.__suppress_context__ = exc.__suppress_context__
    for note in notes:
        copy.add_note(note)
    return copy


@overload
def text_only(exc: BaseException) -> BaseException: ...


@overload
def text_only(exc: None) -> None: ...


@overload
def text_only(exc: BaseException | None) -> BaseException | None: ...


def text_only(exc: BaseException | None) -> BaseException | None:
    """*exc* when its text and its chain hold no credential, else a text-only copy of it.

    The copy is an instance of the same class, so a type test on it still holds. It keeps the
    traceback frames, the notes and the chain, with the credentials hidden in each text. A
    clean exception stays itself. The chain is read from the slots that the interpreter's
    printer reads, so an error that only shows a clean chain through a property is copied
    too. Each exception is copied once. A link that loops back, or
    lies deeper than 64 links, keeps its hidden text and loses the chain below it.
    """
    return _clean_or_none(exc, _Walk())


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
