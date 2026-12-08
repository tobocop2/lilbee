"""A log record factory and an excepthook that hide credentials before anything shows them."""

from __future__ import annotations

import logging
import sys
import threading
from collections.abc import Callable
from types import TracebackType
from typing import Any

from lilbee.providers.fleet.redact import redact_output, text_only

# What a record shows when its redaction itself fails: the stdlib reports a bad record the same way.
_UNREADABLE = "[a log record that could not be redacted]"
_ExceptHook = Callable[[type[BaseException], BaseException, TracebackType | None], object]
_ThreadHook = Callable[[threading.ExceptHookArgs], object]


def _redact_fields(record: logging.LogRecord) -> None:
    """Replace the message, the exception and the stack text of *record* with redacted text."""
    try:
        text = record.getMessage()
    except (TypeError, ValueError):
        # A bad format call: the handler reports it as it does for any record.
        text = None
    if text is not None:
        shown = redact_output(text)
        if shown != text:
            record.msg = shown
            record.args = None
    if record.exc_info:
        _kind, exc, trace = record.exc_info
        clean = text_only(exc)
        if clean is not exc and clean is not None:
            record.exc_info = (type(clean), clean, trace)
    if record.stack_info:
        record.stack_info = redact_output(record.stack_info)


def _redact_record(record: logging.LogRecord) -> None:
    """Redact *record*; a record that cannot be redacted shows a fixed line, never an error."""
    try:
        _redact_fields(record)
    except Exception:
        record.msg = _UNREADABLE
        record.args = None
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None


class RedactingRecordFactory:
    """Builds each record with the wrapped factory, then redacts it."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __call__(self, *args: Any, **kwargs: Any) -> logging.LogRecord:
        record: logging.LogRecord = self._inner(*args, **kwargs)
        _redact_record(record)
        return record


def install_redacting_record_factory() -> None:
    """Make every new log record redacted. Idempotent."""
    current = logging.getLogRecordFactory()
    if not isinstance(current, RedactingRecordFactory):
        logging.setLogRecordFactory(RedactingRecordFactory(current))


class RedactingExceptHook:
    """Hands the wrapped ``sys.excepthook`` a text-only copy of the uncaught exception."""

    def __init__(self, inner: _ExceptHook) -> None:
        self._inner = inner

    def __call__(
        self, exc_type: type[BaseException], exc: BaseException, trace: TracebackType | None
    ) -> None:
        self._inner(exc_type, text_only(exc), trace)


class RedactingThreadHook:
    """Hands the wrapped ``threading.excepthook`` a text-only copy of the thread's exception."""

    def __init__(self, inner: _ThreadHook) -> None:
        self._inner = inner

    def __call__(self, args: threading.ExceptHookArgs) -> None:
        clean = text_only(args.exc_value)
        self._inner(
            threading.ExceptHookArgs((args.exc_type, clean, args.exc_traceback, args.thread))
        )


def install_redacting_excepthook() -> None:
    """Wrap the present main-thread and thread hooks so each sees redacted text.

    A hook installed before or after this one is wrapped or wraps it, so the order does not
    matter. A hook that is already ours is not wrapped again.
    """
    if not isinstance(sys.excepthook, RedactingExceptHook):
        sys.excepthook = RedactingExceptHook(sys.excepthook)
    if not isinstance(threading.excepthook, RedactingThreadHook):
        threading.excepthook = RedactingThreadHook(threading.excepthook)
