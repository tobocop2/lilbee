"""Redaction never alters an exception a caller reads, never raises into a log call, and covers
the uncaught-exception hooks of a real process."""

from __future__ import annotations

import logging
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from unittest import mock

import httpx
import pytest

from lilbee.cli.log_redaction import (
    RedactingRecordFactory,
    install_redacting_record_factory,
    redacted_trace,
)
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import provider as fleet_provider
from lilbee.providers.fleet.client import StreamInterruptedError
from lilbee.providers.fleet.redact import redact_output

_SECRET = "9jYg7SjjPvttfbfMLZuPjI9R"
_TEXT = f"GET http://admin:{_SECRET}@models.example.com:8080/v1/models failed"


def _raised_from(raw: BaseException) -> ProviderError:
    try:
        try:
            raise raw
        except BaseException as exc:
            raise ProviderError("failed") from exc
    except ProviderError as err:
        return err


def _shown(err: BaseException) -> str:
    return redacted_trace(type(err), err, err.__traceback__)


@pytest.mark.parametrize(
    "cause",
    [httpx.ReadTimeout(_TEXT), httpx.RemoteProtocolError(_TEXT), httpx.ConnectError(_TEXT)],
    ids=lambda cause: type(cause).__name__,
)
def test_a_vision_page_cut_after_a_frame_still_fails_with_the_transport_error(
    cause: httpx.TransportError,
) -> None:
    """The cause carries a credential, and the page fails on that same transport error."""
    client = mock.MagicMock()
    try:
        raise StreamInterruptedError() from cause
    except StreamInterruptedError as cut:
        client.chat_abortable.side_effect = cut
    with pytest.raises(httpx.TransportError) as caught:
        fleet_provider._vision_call(client, [{"role": "user", "content": "x"}], None)
    assert caught.value is cause
    assert fleet_provider.is_connection_failure(caught.value)
    assert _SECRET not in _shown(caught.value)


def test_a_cancellation_under_a_provider_error_keeps_its_class() -> None:
    err = _raised_from(KeyboardInterrupt(_TEXT))
    assert type(err.__cause__) is KeyboardInterrupt
    assert _SECRET not in _shown(err)


def test_a_group_nested_a_hundred_deep_shows_no_secret() -> None:
    inner: BaseException = RuntimeError(_TEXT)
    for _ in range(100):
        inner = ExceptionGroup(f"level {_TEXT}", [inner])
    assert _SECRET not in _shown(_raised_from(inner))


def test_a_chain_of_thousands_of_links_prints_without_an_error() -> None:
    deepest: BaseException = ValueError(_TEXT)
    for _ in range(5000):
        outer = ValueError("link")
        outer.__cause__ = deepest
        deepest = outer
    shown = _shown(deepest)
    assert _SECRET not in shown
    assert "ValueError: link" in shown


def test_two_hashes_in_one_word_are_both_hidden() -> None:
    first, second = "0" * 40, "1" * 40
    shown = redact_output(f"{first}.{second}")
    assert first not in shown
    assert second not in shown


class _Collector(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []
        self.shown: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        self.shown.append(self.format(record))


@pytest.fixture
def collector() -> Iterator[_Collector]:
    handler = _Collector()
    logger = logging.getLogger("redaction-regressions")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    yield handler
    logger.removeHandler(handler)


class _BadText(Exception):
    def __str__(self) -> str:
        raise RuntimeError("no text")


def test_an_exception_whose_text_raises_does_not_raise_into_the_log_call(
    collector: _Collector,
) -> None:
    install_redacting_record_factory()
    logger = logging.getLogger("redaction-regressions")
    try:
        raise _BadText()
    except _BadText:
        logger.error("call failed", exc_info=True)
    [text] = collector.shown
    assert "call failed" in text
    assert "_BadText" in text


def test_a_looping_context_chain_does_not_raise_into_the_log_call(collector: _Collector) -> None:
    install_redacting_record_factory()
    first = ValueError(f"first {_TEXT}")
    second = ValueError(f"second {_TEXT}")
    first.__context__ = second
    second.__context__ = first
    logging.getLogger("redaction-regressions").error("loop", exc_info=first)
    [text] = collector.shown
    assert _SECRET not in text
    assert "loop" in text
    assert first.__context__ is second


def test_a_chain_that_is_very_deep_is_still_hidden_in_the_log(collector: _Collector) -> None:
    install_redacting_record_factory()
    deepest: BaseException = ValueError(_TEXT)
    for _ in range(500):
        outer = ValueError("link")
        outer.__cause__ = deepest
        deepest = outer
    logging.getLogger("redaction-regressions").error("deep", exc_info=deepest)
    [text] = collector.shown
    assert _SECRET not in text


class _BadMessage:
    def __str__(self) -> str:
        raise RuntimeError("no text")


def test_a_record_that_cannot_be_redacted_shows_a_fixed_line(collector: _Collector) -> None:
    install_redacting_record_factory()
    logging.getLogger("redaction-regressions").error(_BadMessage())
    [text] = collector.shown
    assert text == "[a log record that could not be redacted]"


def test_a_record_keeps_its_keyword_arguments_through_the_factory() -> None:
    install_redacting_record_factory()
    factory = logging.getLogRecordFactory()
    assert isinstance(factory, RedactingRecordFactory)
    record = factory(
        name="n",
        level=logging.ERROR,
        pathname="p.py",
        lineno=7,
        msg=f"call {_TEXT}",
        args=(),
        exc_info=None,
        func="the_func",
        sinfo="Stack (most recent call last):\n  frame line",
    )
    assert record.funcName == "the_func"
    assert record.lineno == 7
    assert _SECRET not in record.getMessage()
    assert "frame line" in str(record.stack_info)


def test_an_exception_on_a_record_stays_the_raised_one(collector: _Collector) -> None:
    install_redacting_record_factory()
    logger = logging.getLogger("redaction-regressions")
    raw = RuntimeError(_TEXT)
    try:
        raise raw
    except RuntimeError:
        logger.error("dirty", exc_info=True)
    [record] = collector.records
    assert record.exc_info is not None
    assert record.exc_info[0] is RuntimeError
    assert record.exc_info[1] is raw
    assert str(raw) == _TEXT
    assert _SECRET not in collector.shown[0]


_HOOK_SCRIPT = textwrap.dedent(
    """
    import sys
    from lilbee.cli.log_redaction import install_redacting_excepthook
    from lilbee.cli.log_redaction import install_redacting_record_factory
    from lilbee.providers.base import ProviderError

    SECRET = "9jYg7SjjPvttfbfMLZuPjI9R"
    TEXT = "GET http://admin:" + SECRET + "@models.example.com:8080/v1/models failed"
    MODE = sys.argv[1]
    if MODE in ("ours", "serve"):
        install_redacting_record_factory()
        install_redacting_excepthook()
    if MODE == "serve":
        from lilbee.cli.commands.serve_logging import install_excepthook
        install_excepthook()
    try:
        raise RuntimeError(TEXT)
    except BaseException as exc:
        raise ProviderError("failed") from exc
    """
)


def _stderr_of(mode: str) -> str:
    done = subprocess.run(
        [sys.executable, "-c", _HOOK_SCRIPT, mode],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert done.returncode == 1
    assert "ProviderError" in done.stderr
    return done.stderr


def test_the_default_hook_prints_the_raw_cause_so_the_check_below_has_power() -> None:
    assert _SECRET in _stderr_of("default")


@pytest.mark.parametrize("mode", ["ours", "serve"])
def test_an_uncaught_provider_error_prints_no_secret(mode: str) -> None:
    shown = _stderr_of(mode)
    assert _SECRET not in shown
    assert "RuntimeError" in shown


def test_serve_logs_the_uncaught_error_once_and_prints_it_once() -> None:
    shown = _stderr_of("serve")
    assert shown.count("lilbee.providers.base.ProviderError: failed") == 2
    assert "unhandled exception" in shown
