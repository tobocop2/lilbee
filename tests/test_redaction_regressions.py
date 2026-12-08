"""Redaction keeps working for a caller that reads the chain, never raises into a log call, and
reaches the groups and the uncaught-exception hooks."""

from __future__ import annotations

import copy
import logging
import pickle
import subprocess
import sys
import textwrap
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest import mock

import httpx
import pytest

from lilbee.cli.log_redaction import (
    RedactingRecordFactory,
    install_redacting_excepthook,
    install_redacting_record_factory,
)
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import provider as fleet_provider
from lilbee.providers.fleet.client import StreamInterruptedError
from lilbee.providers.fleet.redact import UpstreamError, redact_output, text_only

_SECRET = "9jYg7SjjPvttfbfMLZuPjI9R"
_TEXT = f"GET http://admin:{_SECRET}@models.example.com:8080/v1/models failed"
_SRC = Path(fleet_provider.__file__).parents[2]


def _raised_from(raw: BaseException) -> ProviderError:
    try:
        try:
            raise raw
        except BaseException as exc:
            raise ProviderError("failed") from exc
    except ProviderError as err:
        return err


def _shown(err: BaseException) -> str:
    return "".join(traceback.format_exception(err))


# -- a caller that tests the type of the cause -------------------------------------------------


@pytest.mark.parametrize(
    "cause",
    [httpx.ReadTimeout(_TEXT), httpx.RemoteProtocolError(_TEXT), httpx.ConnectError(_TEXT)],
    ids=lambda cause: type(cause).__name__,
)
def test_a_vision_page_cut_after_a_frame_still_fails_with_the_transport_error(
    cause: httpx.TransportError,
) -> None:
    """The cause carries a credential, and the page still fails on the transport error."""
    client = mock.MagicMock()
    try:
        raise StreamInterruptedError() from cause
    except StreamInterruptedError as cut:
        client.chat_abortable.side_effect = cut
    with pytest.raises(httpx.TransportError) as caught:
        fleet_provider._vision_call(client, [{"role": "user", "content": "x"}], None)
    assert isinstance(caught.value, type(cause))
    assert _SECRET not in str(caught.value)
    assert fleet_provider.is_connection_failure(caught.value)


def test_a_copy_answers_the_except_clause_of_its_class() -> None:
    err = _raised_from(OSError(_TEXT))
    assert isinstance(err.__cause__, OSError)
    assert isinstance(err.__cause__, UpstreamError)
    # A cause that is no Exception gets a plain copy, so no ``except Exception`` takes it.
    assert type(_raised_from(KeyboardInterrupt(_TEXT)).__cause__) is UpstreamError


def test_every_read_of_a_cause_or_a_context_in_the_source_is_accounted_for() -> None:
    """A new read of ``__cause__`` or ``__context__`` must be checked against a copied cause."""
    readers = {
        path.relative_to(_SRC).as_posix()
        for path in _SRC.rglob("*.py")
        if any(word in path.read_text(encoding="utf-8") for word in (".__cause__", ".__context__"))
    }
    assert readers == {
        "app/ingest.py",  # the cause of a cancel, which is not a provider error
        "cli/launchers/skill_install.py",  # an OSError cause
        "providers/fleet/provider.py",  # tested above
        "providers/fleet/redact.py",
        "runtime/lock.py",  # a cancel behind a lock error
    }


# -- pickle and copy ---------------------------------------------------------------------------


class _Unpicklable(Exception):
    def __reduce__(self) -> tuple[object, ...]:
        raise TypeError("cannot pickle this")


@pytest.mark.parametrize("roundtrip", [pickle.loads, None], ids=["pickle", "deepcopy"])
def test_an_error_survives_pickle_and_deepcopy_after_its_cause_was_read(
    roundtrip: Callable[[bytes], object] | None,
) -> None:
    err = _raised_from(_Unpicklable(_TEXT))
    assert isinstance(err.__cause__, UpstreamError)
    again = copy.deepcopy(err) if roundtrip is None else roundtrip(pickle.dumps(err))
    assert isinstance(again, ProviderError)
    assert str(again) == str(err)
    assert again.kind == err.kind
    assert _SECRET not in str(again)


# -- groups, notes and chains ------------------------------------------------------------------


def test_an_exception_group_as_a_cause_shows_no_secret() -> None:
    group = ExceptionGroup(f"group {_TEXT}", [RuntimeError(_TEXT), ValueError("clean")])
    err = _raised_from(group)
    shown = _shown(err)
    assert _SECRET not in shown
    assert "ValueError" in shown
    assert "clean" in shown
    assert isinstance(err.__cause__, ExceptionGroup)


def test_a_group_nested_past_the_chain_limit_shows_no_secret() -> None:
    inner: BaseException = RuntimeError(_TEXT)
    for _ in range(100):
        inner = ExceptionGroup(f"level {_TEXT}", [inner])
    assert _SECRET not in _shown(_raised_from(inner))


class _NoSubclass(Exception):
    """An exception class that refuses a subclass, so no class can share it with the copy."""

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("no subclass")


class _NeedsTwoArguments(Exception):
    def __new__(cls, first: object, second: object) -> _NeedsTwoArguments:
        return super().__new__(cls)


@pytest.mark.parametrize("kind", [_NoSubclass, _NeedsTwoArguments])
def test_a_class_that_cannot_be_shared_gets_the_plain_copy_with_its_name(
    kind: type[Exception],
) -> None:
    raw = kind(_TEXT) if kind is _NoSubclass else kind(1, 2)
    raw.args = (_TEXT,)
    copy = text_only(raw)
    assert type(copy) is UpstreamError
    assert _SECRET not in str(copy)
    assert kind.__qualname__ in str(copy)


def test_a_chain_of_thousands_of_links_is_cut_without_an_error() -> None:
    deepest: BaseException = ValueError(_TEXT)
    for _ in range(5000):
        outer = ValueError("link")
        outer.__cause__ = deepest
        deepest = outer
    copy = text_only(deepest)
    assert copy is not None
    assert _SECRET not in _shown(copy)


def test_two_hashes_in_one_word_are_both_hidden() -> None:
    first, second = "0" * 40, "1" * 40
    shown = redact_output(f"{first}.{second}")
    assert first not in shown
    assert second not in shown


def test_a_clean_exception_group_stays_itself() -> None:
    group = ExceptionGroup("group", [RuntimeError("one"), ValueError("two")])
    assert text_only(group) is group


def test_a_note_with_a_credential_is_hidden() -> None:
    raw = RuntimeError("plain")
    raw.add_note(f"note {_TEXT}")
    err = _raised_from(raw)
    assert _SECRET not in _shown(err)
    assert "note" in _shown(err)


def test_the_second_level_of_a_plain_chain_stays_in_the_copy() -> None:
    try:
        try:
            try:
                raise KeyError(_TEXT)
            except KeyError as deepest:
                raise ValueError(f"middle {_TEXT}") from deepest
        except ValueError as middle:
            raise RuntimeError(f"top {_TEXT}") from middle
    except RuntimeError as top:
        err = _raised_from(top)
    shown = _shown(err)
    assert _SECRET not in shown
    assert "KeyError" in shown
    assert "ValueError" in shown
    assert "RuntimeError" in shown
    top_copy = err.__cause__
    assert top_copy is not None
    assert isinstance(top_copy.__cause__, ValueError)
    assert isinstance(top_copy.__cause__.__cause__, KeyError)


# -- a log call never raises -------------------------------------------------------------------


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


def test_a_chain_that_is_very_deep_is_cut_and_still_hidden(collector: _Collector) -> None:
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


def test_an_exception_on_a_record_keeps_its_class_in_the_type_slot(collector: _Collector) -> None:
    install_redacting_record_factory()
    logger = logging.getLogger("redaction-regressions")
    try:
        raise OSError("disk full")
    except OSError:
        logger.error("clean", exc_info=True)
    try:
        raise RuntimeError(_TEXT)
    except RuntimeError:
        logger.error("dirty", exc_info=True)
    clean, dirty = collector.records
    assert clean.exc_info is not None
    assert clean.exc_info[0] is OSError
    assert dirty.exc_info is not None
    assert dirty.exc_info[0] is type(dirty.exc_info[1])
    assert issubclass(dirty.exc_info[0], RuntimeError)


# -- the uncaught-exception hooks ---------------------------------------------------------------

_HOOK_SCRIPT = textwrap.dedent(
    """
    import sys
    from lilbee.cli.log_redaction import install_redacting_excepthook
    from lilbee.cli.log_redaction import install_redacting_record_factory
    from lilbee.providers.base import ProviderError

    SECRET = "9jYg7SjjPvttfbfMLZuPjI9R"
    TEXT = "GET http://admin:" + SECRET + "@models.example.com:8080/v1/models failed"
    MODE = sys.argv[1]
    if MODE in ("ours", "serve", "group"):
        install_redacting_record_factory()
        install_redacting_excepthook()
    if MODE == "serve":
        from lilbee.cli.commands.serve_logging import install_excepthook
        install_excepthook()
    raw = ExceptionGroup("g", [RuntimeError(TEXT)]) if MODE == "group" else RuntimeError(TEXT)
    try:
        raise raw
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


@pytest.mark.parametrize("mode", ["ours", "serve", "group"])
def test_an_uncaught_provider_error_prints_no_secret(mode: str) -> None:
    shown = _stderr_of(mode)
    assert _SECRET not in shown
    assert "RuntimeError" in shown


def test_the_hook_is_not_installed_over_a_hook_that_another_part_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def other(*_args: object) -> None:
        return None

    monkeypatch.setattr(sys, "excepthook", other)
    install_redacting_excepthook()
    assert sys.excepthook is other


def test_the_hook_prints_a_line_when_the_traceback_cannot_be_formatted(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    install_redacting_excepthook()
    with mock.patch("traceback.format_exception", side_effect=RuntimeError("no")):
        sys.excepthook(ValueError, ValueError(_TEXT), None)
    assert "ValueError" in capsys.readouterr().err
