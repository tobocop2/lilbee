"""The log record factory hides credentials in every record, whichever handler writes it."""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from lilbee.cli import app, log_redaction
from lilbee.cli.commands import serve_logging
from lilbee.cli.log_redaction import (
    RedactingRecordFactory,
    install_redacting_record_factory,
)
from lilbee.cli.log_routing import attach_rotating_file_handler, detach_rotating_file_handler
from lilbee.providers.fleet.redact import redact_output

_SECRET = "9jYg7SjjPvttfbfMLZuPjI9R"
_TEXT = f"GET http://admin:{_SECRET}@models.example.com:8080/v1/models failed"
_LOGGER = logging.getLogger("lilbee.test_log_redaction")


class _Collector(logging.Handler):
    """Keeps every record that reaches it."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def plain_factory() -> Iterator[None]:
    """Start from the stock factory; the suite-wide fixture puts the earlier one back."""
    logging.setLogRecordFactory(logging.LogRecord)
    yield


@pytest.fixture
def collector(plain_factory: None) -> Iterator[_Collector]:
    """A root handler that keeps records, with the root level at DEBUG for the test."""
    root = logging.getLogger()
    handler = _Collector()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    yield handler
    root.removeHandler(handler)
    root.setLevel(level)


def test_the_factory_installs_once(plain_factory: None) -> None:
    install_redacting_record_factory()
    first = logging.getLogRecordFactory()
    install_redacting_record_factory()
    assert logging.getLogRecordFactory() is first
    assert isinstance(first, RedactingRecordFactory)


def test_a_logged_message_shows_no_secret(collector: _Collector) -> None:
    install_redacting_record_factory()
    _LOGGER.warning("probe failed: %s", _TEXT)
    [record] = collector.records
    assert _SECRET not in record.getMessage()
    assert "[redacted]" in record.getMessage()


def test_a_record_that_needs_no_redaction_keeps_its_format_and_args(
    collector: _Collector,
) -> None:
    install_redacting_record_factory()
    _LOGGER.info('%s - "%s %s" %d', "127.0.0.1", "GET", "/api/health", 200)
    [record] = collector.records
    assert record.msg == '%s - "%s %s" %d'
    assert record.args == ("127.0.0.1", "GET", "/api/health", 200)


def test_a_record_with_a_bad_format_call_is_left_for_the_handler(
    plain_factory: None,
) -> None:
    install_redacting_record_factory()
    record = logging.getLogRecordFactory()("n", logging.INFO, "p", 1, "%d", ("x",), None)
    assert record.msg == "%d"
    assert record.args == ("x",)


def test_the_traceback_of_a_raw_exception_is_formatted_without_the_secret(
    collector: _Collector,
) -> None:
    install_redacting_record_factory()
    raw = RuntimeError(_TEXT)
    try:
        raise raw
    except RuntimeError:
        _LOGGER.error("call failed", exc_info=True)
    [record] = collector.records
    assert record.exc_info is not None
    assert record.exc_info[1] is raw
    shown = logging.Formatter().format(record)
    assert "RuntimeError" in shown
    assert _SECRET not in shown


def test_an_exception_without_a_credential_stays_on_the_record(collector: _Collector) -> None:
    install_redacting_record_factory()
    raw = OSError("disk full")
    try:
        raise raw
    except OSError:
        _LOGGER.error("call failed", exc_info=True)
    [record] = collector.records
    assert record.exc_info is not None
    assert record.exc_info[1] is raw


def test_stack_text_is_redacted(plain_factory: None) -> None:
    install_redacting_record_factory()
    record = logging.getLogRecordFactory()(
        "n", logging.INFO, "p", 1, "x", (), None, None, f"Authorization: Bearer {_SECRET}"
    )
    assert _SECRET not in str(record.stack_info)


def test_the_real_rotating_file_handler_writes_no_secret(
    tmp_path: Path, plain_factory: None
) -> None:
    log_path = tmp_path / "cli.log"
    root = logging.getLogger()
    level = root.level
    root.setLevel(logging.DEBUG)
    attach_rotating_file_handler(log_path, level=logging.DEBUG)
    try:
        try:
            raise RuntimeError(_TEXT)
        except RuntimeError:
            _LOGGER.error("failed: %s", _TEXT, exc_info=True)
        for handler in root.handlers:
            handler.flush()
    finally:
        detach_rotating_file_handler(log_path)
        root.setLevel(level)
    written = log_path.read_text(encoding="utf-8")
    assert "RuntimeError" in written
    assert "[redacted]" in written
    assert _SECRET not in written


def _uncaught_stderr(capsys: pytest.CaptureFixture[str]) -> str:
    """What the installed main-thread hook prints for an error that holds a credential."""
    capsys.readouterr()
    try:
        raise RuntimeError(_TEXT)
    except RuntimeError as exc:
        sys.excepthook(RuntimeError, exc, exc.__traceback__)
    return capsys.readouterr().err


def test_serve_logging_installs_the_factory(
    plain_factory: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("setup_server_log_file", "_show_info_on_console", "enable_fault_log"):
        monkeypatch.setattr(serve_logging, name, lambda *args: None)
    monkeypatch.setattr(serve_logging, "install_excepthook", lambda: None)
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    monkeypatch.setattr(log_redaction._printers, "installed", False)
    serve_logging.setup_server_logging()
    assert isinstance(logging.getLogRecordFactory(), RedactingRecordFactory)
    shown = _uncaught_stderr(capsys)
    assert shown.splitlines()[-1] == f"RuntimeError: {redact_output(_TEXT)}"
    assert _SECRET not in shown


def test_the_cli_callback_installs_the_factory(
    plain_factory: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    monkeypatch.setattr(log_redaction._printers, "installed", False)
    result = CliRunner().invoke(app, ["--log-level=WARNING", "status"])
    assert result.exit_code == 0
    assert isinstance(logging.getLogRecordFactory(), RedactingRecordFactory)
    shown = _uncaught_stderr(capsys)
    assert shown.splitlines()[-1] == f"RuntimeError: {redact_output(_TEXT)}"
    assert _SECRET not in shown
