"""The words of a failure that a client may get."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from enum import StrEnum
from functools import reduce
from operator import add
from typing import Annotated, Any, Final, TypeVar

from pydantic import (
    PlainSerializer,
    SerializationInfo,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
)
from pydantic_core import ErrorDetails

from lilbee.core.remedy import Worded, with_remedies

log = logging.getLogger(__name__)

UNEXPECTED_FAILURE_MESSAGE = "The request failed. Check the server logs for details."
"""What a client reads for an error that no code marked as written for the client."""

_OS_FAILURE_TAIL = ". Check the server logs for details."
_MARK = "lilbee_client_mark"
_VALIDATOR_ERRORS = frozenset({"value_error", "assertion_error"})

CONFIG_UNREAD_MESSAGE = "Could not read config.toml. Check the server logs for details."

E = TypeVar("E", bound=BaseException)


class ClientFacing(BaseException):
    """An error class whose text lilbee writes for a client.

    ``public_message`` replaces the text of the error when the text holds more. An error
    raised with a ``SplitText`` prints the full side and gives a client the other one.
    """

    def __str__(self) -> str:
        match self.args:
            case (SplitText() as text,):
                return text.full
        return super().__str__()

    @property
    def public_message(self) -> str | None:
        """The words that replace the text of the error, if it has any."""
        return None

    @property
    def client_message(self) -> str:
        """The words a client may get."""
        if self.public_message is not None:
            return self.public_message
        return own_words(self)


def for_client(exc: E, shown: str | None = None) -> E:
    """Mark *exc* as written for a client; *shown* replaces its text."""
    vars(exc)[_MARK] = True if shown is None else shown
    return exc


def mark_of(exc: BaseException) -> str | bool:
    """The mark of *exc*: its client words, True for its own text, False without a mark."""
    mark: str | bool = vars(exc).get(_MARK, False)
    return mark


class ClientChoice(StrEnum):
    """A closed set that a client names a value of."""

    @classmethod
    def _missing_(cls, value: object) -> ClientChoice:
        raise for_client(ValueError(f"{value!r} is not a valid {cls.__name__}"))


class SplitText(str):
    """A text that a client may get, and ``full``, which only the terminal and the log read.

    Every use as a string (a join, a format, a dump) gives the client's words.
    """

    full: str

    def __new__(cls, full: str, client: str) -> SplitText:
        text = super().__new__(cls, client)
        text.full = full
        return text

    def __reduce__(self) -> tuple[type[SplitText], tuple[str, str]]:
        return (SplitText, (self.full, str(self)))


def full_text(text: str) -> str:
    """The full side of *text*, for the terminal and the log only."""
    # A text with one side is a plain string.
    return text.full if isinstance(text, SplitText) else text


def full_texts(value: Any) -> Any:
    """*value* with the full side of every text in its dicts and lists, for the terminal only."""
    # The value is the untyped content of a JSON object.
    if isinstance(value, dict):
        return {full_texts(key): full_texts(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [full_texts(item) for item in value]
    return full_text(value)


def split_text(full: str, client: str) -> str:
    """The text whose value is *client* and whose full side is *full*; plain when they agree."""
    return full if full == client else SplitText(full, client)


def rewritten(text: str, change: Callable[[str], str]) -> str:
    """*text* with *change* applied to each side; a remedy whose words stay is kept."""
    full = full_text(text)
    return split_text(with_remedies(full, change(full)), change(str(text)))


FULL_SIDE: Final = {"full_side": True}
"""The ``context`` of a model dump that the terminal prints; any other dump is for a client."""


def _keep_sides(value: Any, check: ValidatorFunctionWrapHandler) -> str:
    """Validate *value* as a string and keep its two sides and its remedies."""
    checked: str = check(value)
    # The value is untyped input until the check.
    return value if isinstance(value, (SplitText, Worded)) else checked


def _dumped_side(text: str, info: SerializationInfo) -> str:
    """The side of *text* that a dump holds."""
    return full_text(text) if info.context == FULL_SIDE else str(text)


TwoSided = Annotated[
    str, WrapValidator(_keep_sides), PlainSerializer(_dumped_side, return_type=str)
]
"""A model field that keeps both sides of its text; a dump gives the client's."""


def recorded(exc: BaseException) -> str:
    """The text of *exc* for a surface to keep, with its words for a client."""
    full, client = str(exc), client_words(exc)
    if full != client:
        log.info("A client gets a short reason for: %s", full)
    return split_text(full, client)


def log_short_reasons() -> None:
    """Log each text that a client gets shortened, for a server whose log is its stderr."""
    if log.isEnabledFor(logging.WARNING):
        log.setLevel(logging.INFO)


def joined(*parts: str, separator: str = "") -> str:
    """The *parts* as one text that keeps both sides and the remedies of each."""
    pieces = [piece for part in parts for piece in (separator, full_text(part))][1:]
    # ``+`` keeps a remedy, and ``str.join`` does not.
    return split_text(reduce(add, pieces, ""), separator.join(parts))


def without_period(text: str) -> str:
    """*text* without the periods at its end, on both sides."""
    return rewritten(text, lambda side: side.rstrip("."))


def sentence(text: str) -> str:
    """*text* with a period added; a client's side ends with one period only."""
    return split_text(full_text(text) + ".", f"{text.rstrip('.')}.")


def own_words(exc: BaseException, written: str | None = None) -> str:
    """The text of *exc*, with the text of an error it wraps turned into client words.

    *written* is the text as the raise site wrote it, where ``str(exc)`` changes it.
    """
    text = _raised_words(exc) if written is None else str(written)
    cause = exc.__cause__ or exc.__context__
    if cause is None:
        return text
    if not quotes(text, cause):
        return text
    words = client_words(cause).rstrip(".")
    return re.sub(_quoted(cause), lambda _: words, text, flags=re.IGNORECASE)


def _raised_words(exc: BaseException) -> str:
    """The text of *exc*; the client's side when it was raised with a ``SplitText``."""
    match exc.args:
        case (SplitText() as text,):
            return str(text)
    return str(exc)


def quotes(text: str, cause: BaseException) -> bool:
    """Whether *text* holds the text of *cause*, in any letter case."""
    quoted = _quoted(cause)
    return bool(quoted) and re.search(quoted, text, re.IGNORECASE) is not None


def _quoted(cause: BaseException) -> str:
    """The pattern that finds the text of *cause*; empty for an error with no text."""
    return re.escape(str(cause).strip().rstrip("."))


def client_words(exc: BaseException) -> str:
    """The words of *exc* that a client may get."""
    mark = mark_of(exc)
    if isinstance(mark, str):
        return mark
    if isinstance(exc, ClientFacing):
        return exc.client_message
    if mark:
        return own_words(exc)
    if isinstance(exc, ValidationError):
        return "; ".join(_field_words(error) for error in exc.errors())
    if isinstance(exc, OSError) and exc.errno is not None:
        return f"{os.strerror(exc.errno)}{_OS_FAILURE_TAIL}"
    return UNEXPECTED_FAILURE_MESSAGE


def client_text(exc: BaseException) -> str:
    """``client_words`` for a reply; the log keeps a failure that the reply shortens."""
    words = client_words(exc)
    if words != str(exc):
        log.warning("Request failed", exc_info=exc)
    return words


def _field_words(error: ErrorDetails) -> str:
    """One pydantic error: its own message, or that of a validator that marked it."""
    message = error["msg"]
    if error["type"] in _VALIDATOR_ERRORS:
        raised = error.get("ctx", {}).get("error")
        message = (
            client_words(raised)
            if isinstance(raised, BaseException)
            else UNEXPECTED_FAILURE_MESSAGE
        )
    where = ".".join(str(part) for part in error["loc"])
    return f"{where}: {message}" if where else message
