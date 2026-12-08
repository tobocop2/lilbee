"""A log record factory and an excepthook that hide credentials before anything shows them."""

from __future__ import annotations

import logging
import sys
import threading
import traceback
from types import TracebackType
from typing import Any

from lilbee.providers.fleet.redact import redact_output, text_only

# What a record shows when its redaction itself fails: the stdlib reports a bad record the same way.
_UNREADABLE = "[a log record that could not be redacted]"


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


def _uncaught_text(
    exc_type: type[BaseException], exc: BaseException | None, trace: TracebackType | None
) -> str:
    """The traceback text of an uncaught exception and its chain, with the credentials hidden."""
    try:
        text = "".join(traceback.format_exception(exc_type, exc, trace))
    except Exception:
        text = f"{exc_type.__qualname__}: {_UNREADABLE}\n"
    return redact_output(text)


def _write_stderr(text: str) -> None:
    """Write *text* to stderr; a process with no stderr shows nothing."""
    if sys.stderr is not None:
        sys.stderr.write(text)


def _redacting_excepthook(
    exc_type: type[BaseException], exc: BaseException, trace: TracebackType | None
) -> None:
    """Print an uncaught exception and its chain to stderr with the credentials hidden."""
    _write_stderr(_uncaught_text(exc_type, exc, trace))


def _redacting_thread_hook(args: threading.ExceptHookArgs) -> None:
    """Print an exception that ended a thread, as the default thread hook does, redacted."""
    if args.exc_type is SystemExit:
        return
    name = args.thread.name if args.thread is not None else str(threading.get_ident())
    _write_stderr(f"Exception in thread {name}:\n")
    _write_stderr(_uncaught_text(args.exc_type, args.exc_value, args.exc_traceback))


def install_redacting_excepthook() -> None:
    """Make an uncaught exception, in the main thread or another, print redacted. Idempotent."""
    if sys.excepthook is sys.__excepthook__:
        sys.excepthook = _redacting_excepthook
    if threading.excepthook is threading.__excepthook__:
        threading.excepthook = _redacting_thread_hook
