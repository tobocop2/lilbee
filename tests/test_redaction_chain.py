"""Every place that prints an exception chain hides its credentials, and no exception is altered."""

from __future__ import annotations

import ast
import io
import logging
import subprocess
import sys
import threading
import warnings
from collections.abc import Iterator
from pathlib import Path

import pytest

import lilbee
from lilbee.cli import log_redaction
from lilbee.cli.log_redaction import (
    install_redacting_excepthook,
    install_redacting_record_factory,
    install_redacting_stderr,
    print_unraisable,
    redacted_trace,
)
from lilbee.data.store import install_lancedb_thread_error_suppressor
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.redact import redact_output
from tests._print_path_child import SHAPES, marker, shape_token

_TOKEN = "9jYg7SjjPvttfbfMLZuPjI9R"
_TEXT = f"GET http://admin:{_TOKEN}@models.example.com:8080/v1/models failed"
_CHILD = Path(__file__).with_name("_print_path_child.py")
# The provider error redacts its own message when it is built, so no printer can show it.
_LEAKS_BY_DEFAULT = tuple(shape for shape in SHAPES if shape != "provider-msg")


def _child_stderr(mode: str, path: str, shapes: tuple[str, ...]) -> str:
    """What a real process prints on *path* for *shapes*, with lilbee's hooks or with none."""
    done = subprocess.run(
        [sys.executable, str(_CHILD), mode, path, _TOKEN, *shapes],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
        cwd=_CHILD.parent.parent,
    )
    assert done.returncode == (1 if path == "main" else 0), done.stderr[-2000:]
    return done.stderr


def _assert_hidden_and_printed(shown: str, shapes: tuple[str, ...]) -> None:
    assert _TOKEN not in shown
    for shape in shapes:
        assert marker(shape) in shown, shape


@pytest.mark.parametrize("shape", SHAPES)
def test_an_uncaught_exception_prints_its_whole_chain_with_the_credential_hidden(
    shape: str,
) -> None:
    _assert_hidden_and_printed(_child_stderr("ours", "main", (shape,)), (shape,))


@pytest.mark.parametrize("shape", _LEAKS_BY_DEFAULT)
def test_the_default_main_hook_prints_the_credential_so_the_check_has_power(shape: str) -> None:
    assert shape_token(_TOKEN, shape) in _child_stderr("default", "main", (shape,))


@pytest.mark.parametrize("path", ["thread", "unraisable", "log"])
def test_each_printer_shows_every_shape_with_the_credential_hidden(path: str) -> None:
    _assert_hidden_and_printed(_child_stderr("ours", path, SHAPES), SHAPES)


@pytest.mark.parametrize("path", ["thread", "log"])
def test_the_default_printers_show_the_credential_so_the_check_has_power(path: str) -> None:
    shown = _child_stderr("default", path, _LEAKS_BY_DEFAULT)
    assert [shape for shape in _LEAKS_BY_DEFAULT if shape_token(_TOKEN, shape) not in shown] == []


def test_the_default_unraisable_hook_shows_the_credential_so_the_check_has_power() -> None:
    assert shape_token(_TOKEN, "plain") in _child_stderr("default", "unraisable", ("plain",))


_WARNING_SHAPES = ("plain",)
_PROCESS_SHAPES = ("plain", "provider-cause", "group")


def test_a_handler_that_fails_to_emit_reports_every_shape_with_the_credential_hidden() -> None:
    shown = _child_stderr("ours", "handler", SHAPES)
    _assert_hidden_and_printed(shown, SHAPES)
    assert shown.count("--- Logging error ---") == len(SHAPES)


def test_the_default_logging_error_report_shows_the_credential_so_the_check_has_power() -> None:
    shown = _child_stderr("default", "handler", _LEAKS_BY_DEFAULT)
    assert [shape for shape in _LEAKS_BY_DEFAULT if shape_token(_TOKEN, shape) not in shown] == []


def test_a_warning_made_from_exception_text_prints_with_the_credential_hidden() -> None:
    shown = _child_stderr("ours", "warning", _WARNING_SHAPES)
    _assert_hidden_and_printed(shown, _WARNING_SHAPES)
    assert "UserWarning" in shown


def test_the_default_warning_shows_the_credential_so_the_check_has_power() -> None:
    assert shape_token(_TOKEN, "plain") in _child_stderr("default", "warning", _WARNING_SHAPES)


def test_a_shard_process_that_dies_prints_its_traceback_with_the_credential_hidden() -> None:
    shown = _child_stderr("ours", "process", _PROCESS_SHAPES)
    _assert_hidden_and_printed(shown, _PROCESS_SHAPES)
    assert shown.count("Process SpawnProcess-") == len(_PROCESS_SHAPES)
    assert "RuntimeError" in shown


def test_a_process_with_no_redaction_prints_the_credential_so_the_check_has_power() -> None:
    shown = _child_stderr("default", "process", _PROCESS_SHAPES)
    assert [s for s in _PROCESS_SHAPES if shape_token(_TOKEN, s) not in shown] == []


def test_the_child_has_twelve_shapes_with_a_credential_of_one_length() -> None:
    assert len(SHAPES) == 12
    assert len({len(shape_token(_TOKEN, shape)) for shape in SHAPES}) == 1


def _provider_error_over(raw: BaseException) -> ProviderError:
    try:
        try:
            raise raw
        except BaseException as exc:
            raise ProviderError("failed", kind=ProviderErrorKind.BAD_REQUEST) from exc
    except ProviderError as err:
        return err


class _Holder(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []
        self.shown: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        self.shown.append(self.format(record))


@pytest.fixture
def holder() -> Iterator[_Holder]:
    logging.setLogRecordFactory(logging.LogRecord)
    handler = _Holder()
    logger = logging.getLogger("redaction-chain")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    yield handler
    logger.removeHandler(handler)


def test_a_caller_reads_the_raised_cause_with_its_fields() -> None:
    raw = OSError(5, _TEXT)
    err = _provider_error_over(raw)
    assert err.__cause__ is raw
    assert isinstance(err.__cause__, OSError)
    assert err.__cause__.errno == 5


def test_a_log_handler_holds_the_raised_error_and_sees_the_trace_without_the_credential(
    holder: _Holder,
) -> None:
    install_redacting_record_factory()
    err = _provider_error_over(RuntimeError(_TEXT))
    logging.getLogger("redaction-chain").error("call failed", exc_info=err)
    [record] = holder.records
    assert record.exc_info is not None
    assert record.exc_info[1] is err
    assert err.kind is ProviderErrorKind.BAD_REQUEST
    [shown] = holder.shown
    assert _TOKEN not in shown
    assert f"RuntimeError: {redact_output(_TEXT)}" in shown
    assert shown.endswith("lilbee.providers.base.ProviderError: failed")


def test_the_record_text_is_the_redacted_trace_of_the_raised_error(holder: _Holder) -> None:
    install_redacting_record_factory()
    err = _provider_error_over(RuntimeError(_TEXT))
    logging.getLogger("redaction-chain").error("call failed", exc_info=err)
    [record] = holder.records
    assert record.exc_text == redacted_trace(ProviderError, err, err.__traceback__).rstrip("\n")


def test_a_record_without_an_exception_has_no_trace_text(holder: _Holder) -> None:
    install_redacting_record_factory()
    logging.getLogger("redaction-chain").error("no exception here")
    [record] = holder.records
    assert record.exc_text is None
    assert holder.shown == ["no exception here"]


@pytest.fixture
def default_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    monkeypatch.setattr(threading, "excepthook", threading.__excepthook__)
    monkeypatch.setattr(sys, "unraisablehook", sys.__unraisablehook__)
    monkeypatch.setattr(log_redaction._printers, "installed", False)


def _raised(exc: BaseException) -> BaseException:
    """*exc* after it was raised and caught, so it carries a traceback with one frame."""
    try:
        raise exc
    except BaseException as caught:
        return caught


def _args(exc: BaseException | None, thread: threading.Thread | None) -> threading.ExceptHookArgs:
    kind = RuntimeError if exc is None else type(exc)
    trace = None if exc is None else exc.__traceback__
    return threading.ExceptHookArgs((kind, exc, trace, thread))


def _assert_a_hidden_traceback(lines: list[str]) -> None:
    """*lines* are a whole traceback of ``RuntimeError(_TEXT)`` with the credential hidden."""
    assert lines[0] == "Traceback (most recent call last):"
    assert lines[1].startswith(f'  File "{__file__}", line ')
    assert lines[-1] == f"RuntimeError: {redact_output(_TEXT)}"
    assert _TOKEN not in "\n".join(lines)


def test_the_install_sets_the_three_hooks_once(default_hooks: None) -> None:
    install_redacting_excepthook()
    assert sys.excepthook is log_redaction.print_uncaught
    assert threading.excepthook is log_redaction.print_thread_failure
    assert sys.unraisablehook is log_redaction.print_unraisable
    install_lancedb_thread_error_suppressor()
    store_filter = threading.excepthook
    install_redacting_excepthook()
    assert threading.excepthook is store_filter


def test_the_main_hook_prints_the_whole_traceback_with_the_credential_hidden(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    exc = _raised(RuntimeError(_TEXT))
    sys.excepthook(RuntimeError, exc, exc.__traceback__)
    _assert_a_hidden_traceback(capsys.readouterr().err.splitlines())


def test_the_thread_hook_prints_the_thread_and_the_whole_traceback_with_the_credential_hidden(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    threading.excepthook(_args(_raised(RuntimeError(_TEXT)), threading.Thread(name="loader-3")))
    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == "Exception in thread loader-3:"
    _assert_a_hidden_traceback(lines[1:])


def test_the_thread_hook_hides_a_credential_in_the_thread_name(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    threading.excepthook(_args(_raised(RuntimeError("boom")), threading.Thread(name=_TEXT)))
    first = capsys.readouterr().err.splitlines()[0]
    assert first == f"Exception in thread {redact_output(_TEXT)}:"


@pytest.mark.parametrize("store_first", [True, False], ids=["store-first", "ours-first"])
def test_the_store_filter_silences_its_threads_and_ours_redacts_the_rest(
    default_hooks: None, capsys: pytest.CaptureFixture[str], store_first: bool
) -> None:
    installs = [install_lancedb_thread_error_suppressor, install_redacting_excepthook]
    for install in installs if store_first else installs[::-1]:
        install()
    threading.excepthook(_args(_raised(RuntimeError(_TEXT)), threading.Thread(name="worker-7")))
    threading.excepthook(_args(_raised(RuntimeError(_TEXT)), threading.Thread(name="LanceDB-1")))
    shown = capsys.readouterr().err
    assert ("LanceDB-1" in shown) is store_first
    assert _TOKEN not in shown
    assert shown.startswith("Exception in thread worker-7:\n")


def test_the_thread_hook_names_the_thread_id_when_the_thread_is_gone(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    threading.excepthook(_args(_raised(RuntimeError(_TEXT)), None))
    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == f"Exception in thread {threading.get_ident()}:"
    _assert_a_hidden_traceback(lines[1:])


def test_the_thread_hook_prints_an_empty_exception_as_the_traceback_module_does(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    threading.excepthook(_args(None, threading.Thread(name="loader-3")))
    assert capsys.readouterr().err == "Exception in thread loader-3:\nNoneType: None\n"


def test_the_thread_hook_stays_silent_for_a_system_exit_that_holds_a_credential(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    threading.excepthook(_args(_raised(SystemExit(_TEXT)), threading.Thread(name="loader-3")))
    assert capsys.readouterr().err == ""


class _Unprintable(Exception):
    def __str__(self) -> str:
        raise ValueError(_TEXT)


def test_an_exception_whose_text_cannot_be_read_prints_its_class(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    exc = _raised(_Unprintable())
    sys.excepthook(_Unprintable, exc, exc.__traceback__)
    shown = capsys.readouterr().err
    assert shown.splitlines()[-1] == f"{__name__}._Unprintable: <exception str() failed>"
    assert _TOKEN not in shown


def test_a_trace_that_cannot_be_formatted_prints_one_fixed_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_args: object) -> list[str]:
        raise RecursionError(_TEXT)

    monkeypatch.setattr(log_redaction.traceback, "format_exception", broken)
    shown = redacted_trace(RuntimeError, RuntimeError(_TEXT), None)
    assert shown == "RuntimeError: [an exception that could not be shown]\n"


def test_the_hooks_write_nothing_and_do_not_raise_when_there_is_no_stderr(
    default_hooks: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_redacting_excepthook()
    monkeypatch.setattr(sys, "stderr", None)
    exc = _raised(RuntimeError(_TEXT))
    threading.excepthook(_args(exc, None))
    sys.excepthook(RuntimeError, exc, exc.__traceback__)
    assert sys.stderr is None


class _Owner:
    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return f"<owner {self.text}>"


class _BadRepr:
    def __repr__(self) -> str:
        raise ValueError(_TEXT)


class _FailsOnDelete:
    def __del__(self) -> None:
        raise RuntimeError(_TEXT)


def _unraisable_args_type() -> type[sys.UnraisableHookArgs]:
    """The args type the interpreter passes to ``sys.unraisablehook``; ``sys`` hides it."""
    seen: list[sys.UnraisableHookArgs] = []
    previous = sys.unraisablehook
    sys.unraisablehook = seen.append
    try:
        _FailsOnDelete()
    finally:
        sys.unraisablehook = previous
    return type(seen[0])


def _unraisable(err_msg: str | None, owner: object) -> sys.UnraisableHookArgs:
    exc = _raised(RuntimeError(_TEXT))
    return _unraisable_args_type()((RuntimeError, exc, exc.__traceback__, err_msg, owner))


@pytest.mark.parametrize(
    ("err_msg", "owner", "head"),
    [
        (None, _Owner(_TEXT), f"Exception ignored in: <owner {redact_output(_TEXT)}>"),
        ("Exception ignored while closing", None, "Exception ignored while closing:"),
        (None, _BadRepr(), "Exception ignored in: <object repr() failed>"),
    ],
    ids=["object", "message-only", "bad-repr"],
)
def test_the_unraisable_hook_prints_its_head_and_the_trace_with_the_credential_hidden(
    capsys: pytest.CaptureFixture[str], err_msg: str | None, owner: object, head: str
) -> None:
    print_unraisable(_unraisable(err_msg, owner))
    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == head
    _assert_a_hidden_traceback(lines[1:])


_TRACE_CALLS = frozenset({"formatException", "print_exception", "TracebackException"})


def _trace_sites(source: str) -> list[int]:
    """Lines that format or print a traceback: the traceback module, or a named trace call."""
    sites: list[int] = []
    for node in ast.walk(ast.parse(source)):
        imports_it = isinstance(node, ast.ImportFrom) and node.module == "traceback"
        calls_it = isinstance(node, ast.Attribute) and (
            node.attr in _TRACE_CALLS
            or (isinstance(node.value, ast.Name) and node.value.id == "traceback")
        )
        if imports_it or calls_it:
            sites.append(node.lineno)
    return sites


def test_no_module_but_the_printers_formats_a_traceback() -> None:
    root = Path(lilbee.__file__).parent
    printers = Path(log_redaction.__file__)
    scanned = [path for path in root.rglob("*.py") if path != printers]
    assert len(scanned) > 100
    offenders = [
        f"{path.relative_to(root)}:{line}"
        for path in scanned
        for line in _trace_sites(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
    assert _trace_sites(printers.read_text(encoding="utf-8")) != []


_PLANTED_TRACES = {
    "print-exc": "traceback.print_exc()",
    "format-exc": "text = traceback.format_exc()",
    "format-exception": "lines = traceback.format_exception(exc)",
    "from-import": "from traceback import format_exception",
    "formatter": "text = logging.Formatter().formatException(info)",
    "rich-console": "console.print_exception()",
    "traceback-exception": "te = tb.TracebackException.from_exception(exc)",
}


@pytest.mark.parametrize("planted", _PLANTED_TRACES.values(), ids=_PLANTED_TRACES.keys())
def test_the_trace_census_catches_a_planted_site(planted: str) -> None:
    assert _trace_sites(f"def run():\n    {planted}\n") == [2]


def test_the_trace_census_leaves_a_word_in_a_docstring_alone() -> None:
    assert _trace_sites('def run():\n    """A thread traceback is not printed."""\n') == []


def test_the_install_sets_the_logging_error_and_warning_printers(default_hooks: None) -> None:
    install_redacting_excepthook()
    assert logging.Handler.handleError is log_redaction.print_logging_error
    assert warnings.formatwarning is log_redaction.format_warning


def _failing_emit(capsys: pytest.CaptureFixture[str]) -> str:
    """What a handler whose emit fails prints through the installed ``handleError``."""

    class Failing(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            try:
                raise RuntimeError(_TEXT)
            except RuntimeError:
                self.handleError(record)

    record = logging.LogRecord("t", logging.ERROR, __file__, 1, "msg %s", (_TEXT,), None)
    capsys.readouterr()
    Failing().emit(record)
    return capsys.readouterr().err


def test_a_failed_emit_prints_the_stock_report_with_the_credential_hidden(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    shown = _failing_emit(capsys)
    assert shown.startswith("--- Logging error ---\n")
    assert f"RuntimeError: {redact_output(_TEXT)}" in shown
    assert _TOKEN not in shown


def test_a_failed_emit_prints_nothing_when_logging_does_not_raise(
    default_hooks: None, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    install_redacting_excepthook()
    monkeypatch.setattr(logging, "raiseExceptions", False)
    assert _failing_emit(capsys) == ""


def test_a_failed_emit_with_no_stderr_prints_nothing_and_does_not_raise(
    default_hooks: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_redacting_excepthook()
    monkeypatch.setattr(sys, "stderr", None)
    record = logging.LogRecord("t", logging.ERROR, __file__, 1, "msg", None, None)
    try:
        raise RuntimeError(_TEXT)
    except RuntimeError:
        logging.Handler().handleError(record)
    assert sys.stderr is None


def test_a_failed_emit_whose_report_cannot_be_redacted_prints_the_class_only(
    default_hooks: None, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    install_redacting_excepthook()

    def broken(_text: str) -> str:
        raise ValueError(_TEXT)

    monkeypatch.setattr(log_redaction, "redact_output", broken)
    shown = _failing_emit(capsys)
    assert shown == "--- Logging error ---\nRuntimeError: [an exception that could not be shown]\n"


def test_the_text_of_a_warning_made_from_exception_text_hides_the_credential(
    default_hooks: None,
) -> None:
    install_redacting_excepthook()
    shown = warnings.formatwarning(UserWarning(_TEXT), UserWarning, "f.py", 3, "line")
    assert shown == f"f.py:3: UserWarning: {redact_output(_TEXT)}\n  line\n"
    assert _TOKEN not in shown


def test_a_recorded_warning_still_reaches_the_catcher_with_the_text_unchanged(
    default_hooks: None,
) -> None:
    install_redacting_excepthook()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.warn(_TEXT, stacklevel=1)
    assert [str(item.message) for item in caught] == [_TEXT]


def test_the_stderr_stream_passes_whole_lines_redacted_and_the_rest_on_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = io.StringIO()
    monkeypatch.setattr(sys, "stderr", sink)
    install_redacting_stderr()
    install_redacting_stderr()
    assert isinstance(sys.stderr, log_redaction._RedactingStream)
    sys.stderr.write(f"first {_TEXT}\nsecond ")
    assert sink.getvalue() == f"first {redact_output(_TEXT)}\n"
    sys.stderr.write(_TEXT)
    sys.stderr.flush()
    assert sink.getvalue().endswith(f"second {redact_output(_TEXT)}")
    assert _TOKEN not in sink.getvalue()
    assert sys.stderr.getvalue() == sink.getvalue()


def test_the_stderr_stream_flushes_nothing_extra_when_no_line_is_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = io.StringIO()
    monkeypatch.setattr(sys, "stderr", sink)
    install_redacting_stderr()
    sys.stderr.write("done\n")
    sys.stderr.flush()
    assert sink.getvalue() == "done\n"


def test_the_stderr_install_leaves_a_process_without_stderr_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    install_redacting_stderr()
    assert sys.stderr is None


class _BlockingRepr:
    """A log message whose repr announces itself and waits, to hold a failed emit open."""

    def __init__(self, started: threading.Event, release: threading.Event) -> None:
        self._started = started
        self._release = release

    def __repr__(self) -> str:
        self._started.set()
        assert self._release.wait(10)
        return "<blocking>"


def test_two_failed_emits_at_once_leave_stderr_the_stream_it_was(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    original = sys.stderr
    started = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]

    class Failing(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            try:
                raise RuntimeError(_TEXT)
            except RuntimeError:
                self.handleError(record)

    def fail(index: int) -> None:
        record = logging.LogRecord("t", logging.ERROR, __file__, 1, "x", None, None)
        record.msg = _BlockingRepr(started[index], release[index])
        Failing().emit(record)

    first = threading.Thread(target=fail, args=(0,))
    second = threading.Thread(target=fail, args=(1,))
    first.start()
    assert started[0].wait(10)
    second.start()
    assert started[1].wait(10)
    release[0].set()
    first.join(10)
    release[1].set()
    second.join(10)
    assert not first.is_alive()
    assert not second.is_alive()
    assert sys.stderr is original
    print("later output", file=sys.stderr)
    assert "later output" in capsys.readouterr().err


def test_a_failed_emit_inside_logging_prints_the_caller_frame_with_the_credential_hidden(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    # A logger made here is in no registry and has no parent, so no handler that an earlier test
    # or pytest's capture left on the root logger or on a named one can see this record.
    logger = logging.Logger("test_failed_emit_inside_logging")
    logger.addHandler(logging.StreamHandler(io.StringIO()))
    capsys.readouterr()
    logger.error("%d", _TEXT)
    shown = capsys.readouterr().err
    assert shown.startswith("--- Logging error ---\n")
    assert "Traceback (most recent call last):\n" in shown
    assert "Call stack:\n" in shown
    assert __file__ in shown
    assert "Logged from file" not in shown
    assert _TOKEN not in shown
    stack = shown.split("Call stack:\n", 1)[1].split("Message:", 1)[0]
    assert stack.startswith("  File ")
    assert "\nCall stack:\n  File " in shown
    frames = [line for line in stack.splitlines() if line.startswith("  File ")]
    assert frames[-1].endswith(
        "in test_a_failed_emit_inside_logging_prints_the_caller_frame_with_the_credential_hidden"
    )
    assert "log_redaction.py" not in stack
    assert str(Path(logging.__file__)) not in stack


def test_a_failed_emit_report_without_an_active_exception_names_the_log_call(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()
    record = logging.LogRecord("t", logging.ERROR, "where.py", 7, "msg", None, None)
    capsys.readouterr()
    logging.Handler().handleError(record)
    assert "Logged from file where.py, line 7\n" in capsys.readouterr().err


def test_a_failed_emit_whose_message_cannot_be_printed_says_so(
    default_hooks: None, capsys: pytest.CaptureFixture[str]
) -> None:
    install_redacting_excepthook()

    class Unprintable:
        def __repr__(self) -> str:
            raise ValueError("no repr")

    record = logging.LogRecord("t", logging.ERROR, "where.py", 7, "msg", None, None)
    record.msg = Unprintable()
    capsys.readouterr()
    logging.Handler().handleError(record)
    assert "Unable to print the message and arguments" in capsys.readouterr().err


def test_the_stderr_stream_redacts_lines_written_through_writelines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = io.StringIO()
    monkeypatch.setattr(sys, "stderr", sink)
    install_redacting_stderr()
    sys.stderr.writelines([f"first {_TEXT}\n", f"second {_TEXT}\n"])
    assert sink.getvalue() == f"first {redact_output(_TEXT)}\nsecond {redact_output(_TEXT)}\n"
    assert _TOKEN not in sink.getvalue()


def test_the_stderr_stream_offers_no_raw_byte_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    assert raw.buffer is not None
    monkeypatch.setattr(sys, "stderr", raw)
    install_redacting_stderr()
    assert not hasattr(sys.stderr, "buffer")
    assert sys.stderr.encoding == "utf-8"


_PEM_LINES = (
    "-----BEGIN PRIVATE KEY-----\n",
    "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC\n",
    "KgwggSkAgEAAoIBAQC7VJTUt9Us8cKj\n",
    "-----END PRIVATE KEY-----\n",
)


def test_a_private_key_written_one_line_per_write_is_hidden_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = io.StringIO()
    monkeypatch.setattr(sys, "stderr", sink)
    install_redacting_stderr()
    sys.stderr.write("before\n")
    for line in _PEM_LINES:
        sys.stderr.write(line)
    sys.stderr.write("after\n")
    shown = sink.getvalue()
    assert shown.startswith("before\n")
    assert shown.endswith("after\n")
    assert "MIIEvQIBADANBgkq" not in shown
    assert "KgwggSkAgEAAoIB" not in shown


def _stream_into_sink(monkeypatch: pytest.MonkeyPatch) -> io.StringIO:
    """Install the redacting stderr over a string sink and return the sink."""
    sink = io.StringIO()
    monkeypatch.setattr(sys, "stderr", sink)
    install_redacting_stderr()
    return sink


def test_the_stderr_stream_passes_several_lines_of_one_write_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = _stream_into_sink(monkeypatch)
    sys.stderr.write("one\ntwo\nthree\n")
    assert sink.getvalue() == "one\ntwo\nthree\n"


def test_a_key_written_in_one_piece_after_a_plain_line_keeps_the_plain_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = _stream_into_sink(monkeypatch)
    sys.stderr.write("before\n" + "".join(_PEM_LINES) + "after\n")
    assert sink.getvalue() == "before\n[redacted]\nafter\n"


def test_a_line_flushed_in_the_middle_is_not_printed_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = _stream_into_sink(monkeypatch)
    sys.stderr.write("first half")
    sys.stderr.flush()
    sys.stderr.write(", second half\n")
    assert sink.getvalue() == "first half, second half\n"


def test_a_private_key_that_never_ends_is_hidden_when_the_stream_flushes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = _stream_into_sink(monkeypatch)
    for line in _PEM_LINES[:3]:
        sys.stderr.write(line)
    sys.stderr.flush()
    assert "MIIEvQIBADANBgkq" not in sink.getvalue()
    assert "KgwggSkAgEAAoIB" not in sink.getvalue()


def test_a_key_written_with_a_flush_after_each_line_is_hidden_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = _stream_into_sink(monkeypatch)
    sys.stderr.write("before\n")
    sys.stderr.flush()
    for line in _PEM_LINES:
        sys.stderr.write(line)
        sys.stderr.flush()
    sys.stderr.write("after\n")
    assert sink.getvalue() == "before\n[redacted]\nafter\n"


def test_a_key_line_longer_than_any_cap_is_hidden_when_each_line_is_flushed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = _stream_into_sink(monkeypatch)
    sys.stderr.write(_PEM_LINES[0])
    sys.stderr.flush()
    sys.stderr.write("QUJD" * 1000)
    sys.stderr.flush()
    sys.stderr.write("\n" + _PEM_LINES[3] + "tail text\n")
    assert sink.getvalue() == "[redacted]\ntail text\n"


def test_a_log_line_that_names_a_private_key_header_does_not_hide_later_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = _stream_into_sink(monkeypatch)
    sys.stderr.write("could not parse -----BEGIN PRIVATE KEY----- in the file\n")
    for number in range(1000):
        sys.stderr.write(f"request {number} finished in 12 ms\n")
    shown = sink.getvalue().splitlines()
    assert shown[0] == "could not parse [redacted]"
    assert shown[1:] == [f"request {number} finished in 12 ms" for number in range(1000)]


def test_a_key_cut_by_process_death_hides_the_key_and_keeps_the_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = _stream_into_sink(monkeypatch)
    for line in _PEM_LINES[:3]:
        sys.stderr.write(line)
        sys.stderr.flush()
    sys.stderr.write("Traceback (most recent call last):\n")
    sys.stderr.write('  File "child.py", line 3, in run\n')
    sys.stderr.write("RuntimeError: boom\n")
    shown = sink.getvalue()
    assert "MIIEvQIBADANBgkq" not in shown
    assert "KgwggSkAgEAAoIB" not in shown
    assert shown == (
        "[redacted]\nTraceback (most recent call last):\n"
        '  File "child.py", line 3, in run\nRuntimeError: boom\n'
    )


def test_an_encrypted_key_with_headers_and_a_blank_line_is_hidden_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = _stream_into_sink(monkeypatch)
    block = (
        "-----BEGIN RSA PRIVATE KEY-----\r\n",
        "Proc-Type: 4,ENCRYPTED\n",
        "DEK-Info: AES-128-CBC,0123456789ABCDEF0123456789ABCDEF\n",
        "\n",
        "  UEVNQk9EWVBFTUJPRFlQRU1CT0RZ  \n",
        "UEVNQk9EWQ==\r\n",
        "-----END RSA PRIVATE KEY-----\n",
    )
    sys.stderr.write("before\n")
    for line in block:
        sys.stderr.write(line)
        sys.stderr.flush()
    sys.stderr.write("after\n")
    assert sink.getvalue() == "before\n[redacted]\nafter\n"


def test_two_key_blocks_in_a_row_are_hidden_and_a_second_header_in_the_body_ends_the_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = _stream_into_sink(monkeypatch)
    sys.stderr.writelines([*_PEM_LINES[:3], "Proc-Type: 4,ENCRYPTED\n", "after\n"])
    sys.stderr.write("".join(_PEM_LINES) + "last\n")
    assert sink.getvalue() == "[redacted]\nProc-Type: 4,ENCRYPTED\nafter\n[redacted]\nlast\n"


def test_text_after_the_end_line_of_a_key_is_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = _stream_into_sink(monkeypatch)
    sys.stderr.write("".join(_PEM_LINES[:3]))
    sys.stderr.write("-----END PRIVATE KEY----- done\n")
    assert sink.getvalue() == "[redacted] done\n"


def test_a_blank_line_with_no_headers_ends_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = _stream_into_sink(monkeypatch)
    sys.stderr.write(_PEM_LINES[0] + "\nnext\n")
    assert sink.getvalue() == "[redacted]\n\nnext\n"


def test_the_unfinished_line_waits_while_a_key_is_open_and_prints_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = _stream_into_sink(monkeypatch)
    sys.stderr.write(_PEM_LINES[0] + "MIIEvQIB")
    sys.stderr.flush()
    assert sink.getvalue() == "[redacted]"
    sys.stderr.write("\nplain words\n")
    sys.stderr.flush()
    assert sink.getvalue() == "[redacted]\nplain words\n"


class _BrokenStderr:
    """A stderr whose write fails with *error*."""

    def __init__(self, error: BaseException) -> None:
        self._error = error

    def write(self, text: str) -> int:
        raise self._error

    def flush(self) -> None:
        raise self._error


def _failed_emit_into(
    monkeypatch: pytest.MonkeyPatch, stderr: object, args: tuple[object, ...] = ("a",)
) -> None:
    """Run ``handleError`` for a failed emit while *stderr* is the process stderr."""
    install_redacting_excepthook()
    monkeypatch.setattr(sys, "stderr", stderr)
    record = logging.LogRecord("t", logging.ERROR, __file__, 1, "%s", args, None)
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        logging.Handler().handleError(record)


@pytest.mark.parametrize("error", [BrokenPipeError(32, "Broken pipe"), OSError(5, "EIO")])
def test_a_failed_emit_with_a_stderr_that_raises_oserror_is_swallowed(
    default_hooks: None, monkeypatch: pytest.MonkeyPatch, error: OSError
) -> None:
    _failed_emit_into(monkeypatch, _BrokenStderr(error))


def test_a_failed_emit_with_a_closed_stderr_still_raises_valueerror(
    default_hooks: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = io.StringIO()
    closed.close()
    with pytest.raises(ValueError, match="closed file"):
        _failed_emit_into(monkeypatch, closed)


class _DeepRepr:
    """A log argument whose repr runs out of stack."""

    def __repr__(self) -> str:
        raise RecursionError("deep")


def test_a_recursion_error_while_formatting_a_record_is_raised(
    default_hooks: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RecursionError):
        _failed_emit_into(monkeypatch, io.StringIO(), (_DeepRepr(),))
