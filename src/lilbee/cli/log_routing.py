"""CLI diagnostics routing: keep answer output clean, log records go to a file."""

from __future__ import annotations

import logging
import sys
import warnings
from functools import partial
from logging.handlers import RotatingFileHandler
from pathlib import Path

import typer

from lilbee.app.services import reset_services_on_exit
from lilbee.cli.log_redaction import install_redacting_record_factory
from lilbee.core.config import cfg
from lilbee.core.config.defaults import LOG_DIR_NAME

_CLI_LOG_FILE_NAME = "cli.log"
_MAX_BYTES = 1_048_576  # 1 MiB
_BACKUP_COUNT = 5
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class _DiagnosticsRouter:
    """Holds whether the user asked for a log level this invocation."""

    def __init__(self) -> None:
        self.explicit_verbosity = False


_router = _DiagnosticsRouter()


def set_explicit_verbosity(explicit: bool) -> None:
    """Record whether the user requested a log level for this invocation."""
    _router.explicit_verbosity = explicit


def attach_rotating_file_handler(
    log_path: Path,
    *,
    max_bytes: int = _MAX_BYTES,
    backup_count: int = _BACKUP_COUNT,
    level: int = logging.NOTSET,
) -> None:
    """Add a RotatingFileHandler for *log_path* to the root logger. Idempotent."""
    install_redacting_record_factory()
    root = logging.getLogger()
    for handler in root.handlers:
        if isinstance(handler, RotatingFileHandler) and Path(handler.baseFilename) == log_path:
            return
    handler = RotatingFileHandler(log_path, maxBytes=max_bytes, backupCount=backup_count)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    handler.setLevel(level)
    root.addHandler(handler)


def detach_rotating_file_handler(log_path: Path) -> None:
    """Remove and close the root logger's RotatingFileHandler for *log_path*, if any."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, RotatingFileHandler) and Path(handler.baseFilename) == log_path:
            root.removeHandler(handler)
            handler.close()


def _is_terminal_handler(handler: logging.Handler) -> bool:
    """Whether *handler* writes records to stderr or stdout."""
    return (
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        and handler.stream in (sys.stderr, sys.stdout)
    )


def warnings_reach_terminal() -> bool:
    """Whether a WARNING record prints on the terminal."""
    root = logging.getLogger()
    return root.isEnabledFor(logging.WARNING) and any(
        _is_terminal_handler(handler) and handler.level <= logging.WARNING
        for handler in root.handlers
    )


def route_diagnostics_to_log_file(ctx: typer.Context) -> Path | None:
    """Send log records and Python warnings to ``cfg.data_root/logs/cli.log``.

    Answer-facing commands (ask, search, chat) call this after their overrides
    resolve the data root, so stdout carries only the answer. Warnings become
    ``py.warnings`` log records via ``logging.captureWarnings``; nothing is
    filtered and no logger level changes. Skipped entirely when --log-level or
    LILBEE_LOG_LEVEL was given: diagnostics then stay on stderr as usual.

    The routing lasts as long as the running command: *ctx* undoes it when the
    command ends, however it ends. These commands also end the process's services, so a
    second command in the same process is refused.
    """
    if _router.explicit_verbosity:
        return None
    log_dir = cfg.data_root / LOG_DIR_NAME
    log_path = log_dir / _CLI_LOG_FILE_NAME
    root = logging.getLogger()
    handlers_before = list(root.handlers)
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        attach_rotating_file_handler(log_path)
    except OSError:
        return None
    ctx.call_on_close(partial(_restore_diagnostics, handlers_before, _warnings_are_captured()))
    for handler in list(root.handlers):
        if _is_terminal_handler(handler):
            root.removeHandler(handler)
    logging.captureWarnings(True)
    return log_path


def _restore_diagnostics(handlers_before: list[logging.Handler], capture_was_on: bool) -> None:
    """Run the service teardown, then put the root handlers and the warnings hook back.

    The teardown would run at interpreter exit, after the handlers are back, so its
    records would print after the answer. It runs here instead, under the log file.
    """
    try:
        reset_services_on_exit()
    finally:
        root = logging.getLogger()
        # Detach first, close after: a handler closed while attached reopens its file on
        # the next record from another thread. removeHandler takes the logging lock.
        added = [handler for handler in root.handlers if handler not in handlers_before]
        for handler in added:
            root.removeHandler(handler)
        root.handlers[:] = handlers_before
        for handler in added:
            handler.close()
        if not capture_was_on:
            logging.captureWarnings(False)


def _warnings_are_captured() -> bool:
    """Whether ``logging.captureWarnings`` is on: its hook is the active ``showwarning``."""
    return warnings.showwarning.__module__ == logging.__name__
