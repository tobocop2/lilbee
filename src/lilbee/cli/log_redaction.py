"""Redacted text for each place where the process turns an exception into text."""

from __future__ import annotations

import contextlib
import io
import logging
import sys
import threading
import traceback
import warnings
from types import TracebackType
from typing import Any, TextIO

from lilbee.providers.fleet.redact import redact_output

# What a record shows when its redaction itself fails: the stdlib reports a bad record the same way.
_UNREADABLE = "[a log record that could not be redacted]"
# What a printer shows in place of a traceback that could not be formatted or redacted.
_UNSHOWABLE = "{name}: [an exception that could not be shown]\n"
_UNRAISABLE_MESSAGE = "Exception ignored in"
_UNREPRESENTABLE = "<object repr() failed>"


def redacted_trace(
    kind: type[BaseException] | None, exc: BaseException | None, trace: TracebackType | None
) -> str:
    """The traceback text of *exc*, chain included, with every credential hidden."""
    try:
        return redact_output("".join(traceback.format_exception(kind, exc, trace)))
    except Exception:
        return _UNSHOWABLE.format(name=type(exc).__name__)


def _write(text: str) -> None:
    """Write *text* to stderr; a process without stderr shows nothing, as the default hooks do."""
    if sys.stderr is not None:
        sys.stderr.write(text)
        sys.stderr.flush()


def print_uncaught(
    kind: type[BaseException], exc: BaseException, trace: TracebackType | None
) -> None:
    """``sys.excepthook``: print the redacted traceback of an uncaught exception."""
    _write(redacted_trace(kind, exc, trace))


def print_thread_failure(args: threading.ExceptHookArgs) -> None:
    """``threading.excepthook``: print the thread and its redacted traceback; skip a SystemExit."""
    if args.exc_type is SystemExit:
        return
    name = threading.get_ident() if args.thread is None else args.thread.name
    head = redact_output(f"Exception in thread {name}:\n")
    _write(head + redacted_trace(args.exc_type, args.exc_value, args.exc_traceback))


def _unraisable_head(args: sys.UnraisableHookArgs) -> str:
    """The line before the traceback of an unraisable exception, as the default hook writes it."""
    message = args.err_msg or _UNRAISABLE_MESSAGE
    if args.object is None:
        return f"{message}:\n"
    try:
        shown = repr(args.object)
    except Exception:
        shown = _UNREPRESENTABLE
    return f"{message}: {shown}\n"


def print_unraisable(args: sys.UnraisableHookArgs) -> None:
    """``sys.unraisablehook``: print the redacted traceback of an exception nobody can catch."""
    head = redact_output(_unraisable_head(args))
    _write(head + redacted_trace(args.exc_type, args.exc_value, args.exc_traceback))


_stock_handle_error = logging.Handler.handleError


def print_logging_error(handler: logging.Handler, record: logging.LogRecord) -> None:
    """``logging.Handler.handleError``: print the stock report of a failed emit, redacted."""
    if sys.stderr is None:
        return
    failure = sys.exc_info()[1]
    shown = io.StringIO()
    with contextlib.redirect_stderr(shown):
        _stock_handle_error(handler, record)
    try:
        text = redact_output(shown.getvalue())
    except Exception:
        text = f"--- Logging error ---\n{_UNSHOWABLE.format(name=type(failure).__name__)}"
    _write(text)


_stock_format_warning = warnings.formatwarning


def format_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    line: str | None = None,
) -> str:
    """``warnings.formatwarning``: the text of a warning with credentials hidden."""
    return redact_output(_stock_format_warning(message, category, filename, lineno, line))


class _RedactingStream:
    """A text stream that redacts each complete line before it reaches the wrapped stream."""

    def __init__(self, inner: TextIO) -> None:
        self._inner = inner
        self._pending = ""

    def write(self, text: str) -> int:
        """Pass on every complete line of the text written so far, redacted."""
        self._pending += text
        lines, newline, self._pending = self._pending.rpartition("\n")
        if newline:
            self._inner.write(redact_output(lines + newline))
        return len(text)

    def flush(self) -> None:
        """Pass on the unfinished line, redacted, then flush the wrapped stream."""
        if self._pending:
            self._inner.write(redact_output(self._pending))
            self._pending = ""
        self._inner.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def install_redacting_stderr() -> None:
    """Redact everything this process writes to stderr, for a child that prints its own death."""
    if sys.stderr is not None and not isinstance(sys.stderr, _RedactingStream):
        sys.stderr = _RedactingStream(sys.stderr)  # type: ignore[assignment]


class _Printers:
    """Whether the redacting printers are the process's exception hooks."""

    def __init__(self) -> None:
        self.installed = False

    def install(self) -> None:
        """Make the printers the process's hooks once, so a hook that wraps them later stays."""
        if self.installed:
            return
        sys.excepthook = print_uncaught
        threading.excepthook = print_thread_failure
        sys.unraisablehook = print_unraisable
        logging.Handler.handleError = print_logging_error  # type: ignore[assignment]
        warnings.formatwarning = format_warning
        self.installed = True


_printers = _Printers()


def install_redacting_excepthook() -> None:
    """Print uncaught, thread and unraisable exceptions as redacted text. Idempotent."""
    _printers.install()


def _redact_fields(record: logging.LogRecord) -> None:
    """Redact the message and the stack text of *record*, and cache its redacted traceback."""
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
        # logging.Formatter.format reads exc_text before it formats exc_info.
        record.exc_text = redacted_trace(*record.exc_info).removesuffix("\n")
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
