"""The words of a failure that a client may get."""

from __future__ import annotations

import logging
import os
import re
from enum import StrEnum
from typing import TypeVar

from pydantic import ValidationError
from pydantic_core import ErrorDetails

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

    ``public_message`` replaces the text of the error when the text holds more.
    """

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
    """A recorded reason: the text itself for the terminal, ``client`` for a client."""

    client: str

    def __new__(cls, full: str, client: str) -> SplitText:
        text = super().__new__(cls, full)
        text.client = client
        return text

    def __reduce__(self) -> tuple[type[SplitText], tuple[str, str]]:
        return (SplitText, (str(self), self.client))


def text_for_client(text: str) -> str:
    """The words of a recorded reason that a client may get."""
    # A reason that was recorded without its own client words is lilbee's plain text.
    return text.client if isinstance(text, SplitText) else text


def split_text(full: str, client: str) -> str:
    """*full*, carrying *client* for a client when the two differ."""
    return full if full == client else SplitText(full, client)


def recorded(exc: BaseException) -> str:
    """The text of *exc* for a surface to keep, with its words for a client."""
    full, client = str(exc), client_words(exc)
    if full != client:
        log.warning("A client gets a short reason for: %s", full)
    return split_text(full, client)


def joined(*parts: str, separator: str = "") -> str:
    """The *parts* as one reason that keeps the client words of each."""
    return split_text(separator.join(parts), separator.join(map(text_for_client, parts)))


def without_period(text: str) -> str:
    """*text* without its final periods, keeping its client words."""
    return split_text(text.rstrip("."), text_for_client(text).rstrip("."))


def own_words(exc: BaseException, written: str | None = None) -> str:
    """The text of *exc*, with the text of an error it wraps turned into client words.

    *written* is the text as the raise site wrote it, where ``str(exc)`` changes it.
    """
    text = str(exc) if written is None else text_for_client(written)
    cause = exc.__cause__ or exc.__context__
    if cause is None:
        return text
    if not quotes(text, cause):
        return text
    words = client_words(cause).rstrip(".")
    return re.sub(_quoted(cause), lambda _: words, text, flags=re.IGNORECASE)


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
