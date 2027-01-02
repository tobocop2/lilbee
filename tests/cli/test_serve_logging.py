"""Tests for the serve log-file routing."""

from __future__ import annotations

import faulthandler
import gc
import logging
import logging.config
import sys
import threading
import warnings
from collections.abc import Iterator
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from lilbee.cli import app
from lilbee.cli.commands import serve_logging
from lilbee.cli.commands.serve_logging import (
    _BACKUP_COUNT,
    _MAX_BYTES,
    _HealthAccessFilter,
    enable_fault_log,
    install_excepthook,
    install_health_access_filter,
    setup_server_log_file,
    setup_server_logging,
)
from lilbee.core.config import cfg
from lilbee.core.config.defaults import LOG_DIR_NAME
from tests._async_wait import poll_until
from tests._private_mode import posix_only


@pytest.fixture()
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    return tmp_path


@pytest.fixture(autouse=True)
def _clean_root_logger() -> Iterator[None]:
    root = logging.getLogger()
    before_handlers = list(root.handlers)
    before_handler_levels = [handler.level for handler in before_handlers]
    before_level = root.level
    yield
    for handler in root.handlers:
        if handler not in before_handlers:
            handler.close()
    root.handlers[:] = before_handlers
    for handler, level in zip(before_handlers, before_handler_levels, strict=True):
        handler.setLevel(level)
    root.setLevel(before_level)


def _server_log_handlers(log_path: Path) -> list[RotatingFileHandler]:
    return [
        h
        for h in logging.getLogger().handlers
        if isinstance(h, RotatingFileHandler) and Path(h.baseFilename) == log_path
    ]


def test_installs_rotating_handler(data_root: Path) -> None:
    log_path = setup_server_log_file()
    assert log_path == data_root / "logs" / "server.log"
    handlers = _server_log_handlers(log_path)
    assert len(handlers) == 1
    assert handlers[0].maxBytes == _MAX_BYTES
    assert handlers[0].backupCount == _BACKUP_COUNT
    assert handlers[0].level == logging.INFO


def test_idempotent(data_root: Path) -> None:
    first = setup_server_log_file()
    second = setup_server_log_file()
    assert first == second
    assert len(_server_log_handlers(first)) == 1


_LOAD_WARNING = "config.toml: top_k = 'many' is not a whole number; top_k uses its default"


def _warning_lines(log_path: Path) -> list[str]:
    for handler in _server_log_handlers(log_path):
        handler.flush()
    lines = log_path.read_text(encoding="utf-8").splitlines()
    return [line.split(" WARNING ", 1)[1] for line in lines if " WARNING " in line]


def test_a_serve_start_writes_each_load_warning_to_the_file_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The real serve command: its setup, then the app build."""
    from typer.testing import CliRunner

    from lilbee.cli import app
    from lilbee.cli.commands import servers

    monkeypatch.setattr(serve_logging, "load_warnings", (_LOAD_WARNING,))
    log_path = tmp_path / "logs" / "server.log"
    handlers_at_run: list[int] = []

    def no_server(coro: object, *_args: object, **_kwargs: object) -> None:
        coro.close()  # type: ignore[attr-defined]
        handlers_at_run.append(len(_server_log_handlers(log_path)))
        logging.getLogger("lilbee.test").warning("control line")

    monkeypatch.setattr(servers, "run_main", no_server)
    result = CliRunner().invoke(app, ["serve", "-d", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert handlers_at_run == [1]
    assert _warning_lines(log_path) == [
        f"lilbee.cli.commands.serve_logging: {_LOAD_WARNING}",
        "lilbee.test: control line",
    ]


def test_a_handler_installed_again_does_not_repeat_the_load_warnings(
    data_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(serve_logging, "load_warnings", (_LOAD_WARNING,))
    setup_server_logging()
    log_path = data_root / "logs" / "server.log"
    for handler in _server_log_handlers(log_path):
        logging.getLogger().removeHandler(handler)
        handler.close()
    assert setup_server_log_file() == log_path
    assert len(_server_log_handlers(log_path)) == 1
    logging.getLogger("lilbee.test").warning("control line")
    assert _warning_lines(log_path) == [
        f"lilbee.cli.commands.serve_logging: {_LOAD_WARNING}",
        "lilbee.test: control line",
    ]
    assert _LOAD_WARNING not in capsys.readouterr().err


def test_info_reaches_file_when_root_was_warning(data_root: Path) -> None:
    logging.getLogger().setLevel(logging.WARNING)
    log_path = setup_server_log_file()
    logging.getLogger("lilbee.test").info("hello file")
    for handler in _server_log_handlers(log_path):
        handler.flush()
    assert "hello file" in log_path.read_text()


def test_does_not_lower_a_more_verbose_root(data_root: Path) -> None:
    logging.getLogger().setLevel(logging.DEBUG)
    setup_server_log_file()
    assert logging.getLogger().level == logging.DEBUG


def test_reinstalls_after_dictconfig_root_reset(data_root: Path) -> None:
    log_path = setup_server_log_file()
    logging.config.dictConfig(
        {"version": 1, "disable_existing_loggers": False, "root": {"handlers": [], "level": "INFO"}}
    )
    assert not _server_log_handlers(log_path)
    setup_server_log_file()
    assert len(_server_log_handlers(log_path)) == 1
    logging.getLogger("lilbee.test").info("after reset")
    for handler in _server_log_handlers(log_path):
        handler.flush()
    assert "after reset" in log_path.read_text()


def test_create_app_keeps_the_server_log_handler(data_root: Path) -> None:
    from lilbee.server import create_app

    log_path = setup_server_log_file()
    create_app()
    assert len(_server_log_handlers(log_path)) == 1


@pytest.fixture(autouse=True)
def _reset_fault_log() -> Iterator[None]:
    yield
    handle = serve_logging._fault_log._handle
    if handle is not None and not handle.closed:
        faulthandler.disable()
        handle.close()
        # Restore pytest's stderr fault dumping.
        faulthandler.enable()
    serve_logging._fault_log._handle = None


@pytest.fixture(autouse=True)
def _restore_excepthook() -> Iterator[None]:
    before = sys.excepthook
    yield
    sys.excepthook = before
    serve_logging._except_hook.installed = False


def test_fault_log_enabled(data_root: Path) -> None:
    fault_path = enable_fault_log()
    assert fault_path == data_root / "logs" / "server-fault.log"
    assert fault_path.exists()
    assert faulthandler.is_enabled()
    # pytest enables faulthandler itself, so also assert our handle is live.
    handle = serve_logging._fault_log._handle
    assert handle is not None
    assert not handle.closed
    assert Path(handle.name) == fault_path


def test_fault_log_idempotent(data_root: Path) -> None:
    first = enable_fault_log()
    handle = serve_logging._fault_log._handle
    second = enable_fault_log()
    assert first == second
    assert serve_logging._fault_log._handle is handle


def test_fault_log_reopens_closed_handle(data_root: Path) -> None:
    first = enable_fault_log()
    handle = serve_logging._fault_log._handle
    assert handle is not None
    faulthandler.disable()
    handle.close()
    second = enable_fault_log()
    assert second == first
    reopened = serve_logging._fault_log._handle
    assert reopened is not None
    assert not reopened.closed
    assert faulthandler.is_enabled()


def test_setup_server_logging_installs_everything(data_root: Path) -> None:
    setup_server_logging()
    assert _server_log_handlers(data_root / "logs" / "server.log")
    assert (data_root / "logs" / "server-fault.log").exists()
    assert faulthandler.is_enabled()


def test_excepthook_logs_and_chains(data_root: Path, caplog: pytest.LogCaptureFixture) -> None:
    called: list[type[BaseException]] = []
    sys.excepthook = lambda tp, val, tb: called.append(tp)
    install_excepthook()
    err = RuntimeError("kaboom")
    with caplog.at_level(logging.CRITICAL):
        sys.excepthook(RuntimeError, err, None)
    assert "kaboom" in caplog.text
    assert called == [RuntimeError]


def test_excepthook_install_idempotent(data_root: Path, caplog: pytest.LogCaptureFixture) -> None:
    called: list[type[BaseException]] = []
    sys.excepthook = lambda tp, val, tb: called.append(tp)
    install_excepthook()
    install_excepthook()
    with caplog.at_level(logging.CRITICAL):
        sys.excepthook(RuntimeError, RuntimeError("once"), None)
    assert caplog.text.count("unhandled exception") == 1
    assert called == [RuntimeError]


@pytest.fixture(autouse=True)
def _isolate_access_filters() -> Iterator[None]:
    access_logger = logging.getLogger("uvicorn.access")
    before = list(access_logger.filters)
    for filt in before:
        access_logger.removeFilter(filt)
    yield
    for filt in access_logger.filters[:]:
        access_logger.removeFilter(filt)
    for filt in before:
        access_logger.addFilter(filt)


def _access_record(path: str) -> logging.LogRecord:
    access_logger = logging.getLogger("uvicorn.access")
    return access_logger.makeRecord(
        access_logger.name,
        logging.INFO,
        __file__,
        0,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:1", "GET", path, "1.1", 200),
        None,
    )


def test_health_access_filter_drops_health_record() -> None:
    install_health_access_filter()
    access_logger = logging.getLogger("uvicorn.access")
    assert access_logger.filter(_access_record("/api/health")) is False


def test_health_access_filter_keeps_other_records() -> None:
    install_health_access_filter()
    access_logger = logging.getLogger("uvicorn.access")
    assert access_logger.filter(_access_record("/api/status"))


def test_install_health_access_filter_idempotent() -> None:
    install_health_access_filter()
    install_health_access_filter()
    access_logger = logging.getLogger("uvicorn.access")
    ours = [f for f in access_logger.filters if isinstance(f, _HealthAccessFilter)]
    assert len(ours) == 1


def test_install_health_access_filter_keeps_a_foreign_filter_and_adds_ours(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    access_logger = logging.getLogger("uvicorn.access")
    foreign = logging.Filter("something.else")
    monkeypatch.setattr(access_logger, "filters", [foreign])
    install_health_access_filter()
    assert access_logger.filters[0] is foreign
    assert [type(f) for f in access_logger.filters] == [logging.Filter, _HealthAccessFilter]


def _console_handler(level: int) -> logging.Handler:
    handler = logging.StreamHandler()
    handler.setLevel(level)
    logging.getLogger().addHandler(handler)
    return handler


def test_serve_console_shows_info_when_the_cli_level_is_warning(data_root: Path) -> None:
    console = _console_handler(logging.WARNING)
    file_only = logging.FileHandler(data_root / "other.log", encoding="utf-8")
    file_only.setLevel(logging.ERROR)
    logging.getLogger().addHandler(file_only)

    setup_server_logging()

    assert console.level == logging.INFO
    assert file_only.level == logging.ERROR


def test_serve_console_keeps_a_debug_cli_level(data_root: Path) -> None:
    console = _console_handler(logging.DEBUG)

    setup_server_logging()

    assert console.level == logging.DEBUG


def test_serve_console_prints_info_lines_from_lilbee_loggers(
    data_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = logging.getLogger()
    root.setLevel(logging.WARNING)
    root.addHandler(logging.StreamHandler(sys.stderr))
    root.handlers[-1].setLevel(logging.NOTSET)

    setup_server_logging()
    logging.getLogger("lilbee.server.app").info("startup line")

    assert "startup line" in capsys.readouterr().err


class _Exited(BaseException):
    """Stands in for the process end, so the deadline runs inside the test."""


@pytest.fixture
def alarm_registrations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[list[dict[str, Any]]]:
    """Point the fault log at tmp_path and record what the arm registers for SIGALRM."""
    registered: list[dict[str, Any]] = []
    fresh = serve_logging._FaultLog()
    monkeypatch.setattr(serve_logging.cfg, "data_root", tmp_path)
    monkeypatch.setattr(serve_logging, "_fault_log", fresh)
    monkeypatch.setattr(
        serve_logging.faulthandler,
        "register",
        lambda signum, **kwargs: registered.append({"signum": signum, **kwargs}),
        raising=False,
    )
    yield registered
    if fresh._alarm_handle is not None:
        fresh._alarm_handle.close()


def test_the_deadline_writes_the_held_threads_and_exits_with_status_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, alarm_registrations: list[dict[str, Any]]
) -> None:
    statuses: list[int] = []

    def fake_exit(status: int) -> None:
        statuses.append(status)
        raise _Exited

    monkeypatch.setattr(serve_logging.cfg, "data_root", tmp_path)
    monkeypatch.setattr(serve_logging.os, "_exit", fake_exit)
    started: list[object] = []
    monkeypatch.setattr(
        serve_logging.threading.Thread, "start", lambda thread: started.append(thread)
    )
    monkeypatch.setattr(serve_logging.signal, "setitimer", lambda *_args: None, raising=False)
    serve_logging.arm_exit_deadline(0)
    assert len(started) == 1
    with pytest.raises(_Exited):
        serve_logging._exit_at_the_deadline(0)
    assert statuses == [1]
    assert "Timeout (0 s)!" in (tmp_path / "logs" / "server-fault.log").read_text(encoding="utf-8")


def test_the_deadline_starts_one_named_daemon_timer_on_the_exit_function(
    monkeypatch: pytest.MonkeyPatch, alarm_registrations: list[dict[str, Any]]
) -> None:
    built: list[tuple[float, object, tuple[object, ...]]] = []
    started: list[tuple[str, bool]] = []

    class RecordedTimer:
        """Records how the deadline builds its timer, and never runs it."""

        def __init__(self, interval: float, function: object, args: tuple[object, ...]) -> None:
            built.append((interval, function, args))
            self.name = ""
            self.daemon = False

        def start(self) -> None:
            started.append((self.name, self.daemon))

        def cancel(self) -> None:
            raise AssertionError("the first arm has no earlier timer to cancel")

    monkeypatch.setattr(serve_logging.threading, "Timer", RecordedTimer)
    monkeypatch.setattr(serve_logging.signal, "setitimer", lambda *_args: None, raising=False)
    monkeypatch.setattr(serve_logging, "_exit_deadline", serve_logging._ExitDeadline())
    serve_logging.arm_exit_deadline(7.5)
    assert built == [(7.5, serve_logging._exit_at_the_deadline, (7.5,))]
    assert started == [("exit-deadline", True)]


@pytest.fixture
def exit_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[list[int]]:
    """Record os._exit statuses from real timers, and cancel the live deadline at the end."""
    statuses: list[int] = []
    fresh = serve_logging._ExitDeadline()
    monkeypatch.setattr(serve_logging.cfg, "data_root", tmp_path)
    monkeypatch.setattr(serve_logging.os, "_exit", statuses.append)
    monkeypatch.setattr(serve_logging.signal, "setitimer", lambda *_args: None, raising=False)
    monkeypatch.setattr(serve_logging, "_exit_deadline", fresh)
    monkeypatch.setattr(type(serve_logging._fault_log), "dump_on_alarm", staticmethod(lambda: None))
    yield statuses
    if fresh._timer is not None:
        fresh._timer.cancel()


def test_a_later_longer_deadline_replaces_the_earlier_one(exit_calls: list[int]) -> None:
    serve_logging.arm_exit_deadline(0.2)
    serve_logging.arm_exit_deadline(60.0)
    threading.Event().wait(0.8)
    assert exit_calls == []


def test_a_later_shorter_deadline_exits_once_at_the_shorter_time(
    exit_calls: list[int], tmp_path: Path
) -> None:
    serve_logging.arm_exit_deadline(60.0)
    serve_logging.arm_exit_deadline(0.1)
    assert poll_until(lambda: exit_calls == [1], timeout=5.0)
    assert "Timeout (0.1 s)!" in (tmp_path / "logs" / "server-fault.log").read_text(
        encoding="utf-8"
    )


def test_the_deadline_sets_no_kernel_timer_on_windows(
    monkeypatch: pytest.MonkeyPatch, alarm_registrations: list[dict[str, Any]]
) -> None:
    timers: list[tuple[object, ...]] = []
    monkeypatch.setattr(serve_logging.threading.Thread, "start", lambda thread: None)
    monkeypatch.setattr(
        serve_logging.signal, "setitimer", lambda *args: timers.append(args), raising=False
    )
    monkeypatch.setattr(serve_logging.sys, "platform", "win32")
    serve_logging.arm_exit_deadline(60.0)
    assert timers == []
    assert alarm_registrations == []


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no interval timer")
def test_the_deadline_dumps_every_thread_to_the_fault_log_on_sigalrm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, alarm_registrations: list[dict[str, Any]]
) -> None:
    import signal

    monkeypatch.setattr(serve_logging.threading.Thread, "start", lambda thread: None)
    monkeypatch.setattr(serve_logging.signal, "setitimer", lambda *_args: None)
    serve_logging.arm_exit_deadline(60.0)
    assert len(alarm_registrations) == 1
    registration = alarm_registrations[0]
    assert registration["signum"] == signal.SIGALRM
    assert registration["all_threads"] is True
    assert registration["chain"] is True
    assert Path(registration["file"].name) == tmp_path / "logs" / "server-fault.log"


@pytest.fixture
def no_timers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Arm without a live timer thread or a kernel timer."""
    monkeypatch.setattr(serve_logging.threading.Thread, "start", lambda thread: None)
    monkeypatch.setattr(serve_logging.signal, "setitimer", lambda *_args: None, raising=False)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no interval timer")
def test_a_second_arm_registers_sigalrm_once_on_the_same_handle(
    no_timers: None, alarm_registrations: list[dict[str, Any]]
) -> None:
    serve_logging.arm_exit_deadline(60.0)
    first = serve_logging._fault_log._alarm_handle
    serve_logging.arm_exit_deadline(30.0)
    assert len(alarm_registrations) == 1
    assert first is not None
    assert serve_logging._fault_log._alarm_handle is first
    assert not first.closed


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no interval timer")
def test_repeated_arms_drop_no_handle_unclosed(
    no_timers: None, alarm_registrations: list[dict[str, Any]]
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for seconds in (60.0, 30.0, 15.0):
            serve_logging.arm_exit_deadline(seconds)
        gc.collect()
    assert [w for w in caught if issubclass(w.category, ResourceWarning)] == []
    assert len(alarm_registrations) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no interval timer")
def test_an_arm_after_the_alarm_handle_closed_opens_and_registers_again(
    no_timers: None, alarm_registrations: list[dict[str, Any]]
) -> None:
    serve_logging.arm_exit_deadline(60.0)
    closed = serve_logging._fault_log._alarm_handle
    assert closed is not None
    closed.close()
    serve_logging.arm_exit_deadline(60.0)
    reopened = serve_logging._fault_log._alarm_handle
    assert reopened is not None
    assert reopened is not closed
    assert not reopened.closed
    assert len(alarm_registrations) == 2


def test_a_dump_with_the_alarm_handle_open_keeps_it_and_registers_nothing(
    tmp_path: Path, alarm_registrations: list[dict[str, Any]]
) -> None:
    with (tmp_path / "alarm.log").open("a", encoding="utf-8") as handle:
        serve_logging._fault_log._alarm_handle = handle
        serve_logging._fault_log.dump_on_alarm()
        assert serve_logging._fault_log._alarm_handle is handle
    assert alarm_registrations == []


def test_a_fault_log_that_cannot_open_leaves_the_alarm_unregistered(
    monkeypatch: pytest.MonkeyPatch, alarm_registrations: list[dict[str, Any]]
) -> None:
    def cannot_open() -> Path:
        raise OSError("the disk is full")

    monkeypatch.setattr(serve_logging, "_fault_log_path", cannot_open)
    serve_logging._fault_log.dump_on_alarm()
    assert alarm_registrations == []


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no interval timer")
def test_the_deadline_sets_the_kernel_timer_just_after_the_deadline(
    monkeypatch: pytest.MonkeyPatch, alarm_registrations: list[dict[str, Any]]
) -> None:
    import signal

    timers: list[tuple[int, float]] = []
    monkeypatch.setattr(serve_logging.threading.Thread, "start", lambda thread: None)
    monkeypatch.setattr(
        serve_logging.signal, "setitimer", lambda which, seconds: timers.append((which, seconds))
    )
    serve_logging.arm_exit_deadline(60.0)
    assert timers == [(signal.ITIMER_REAL, 60.0 + serve_logging._BACKSTOP_LEAD_S)]
    assert serve_logging._BACKSTOP_LEAD_S == 0.5


@posix_only
@pytest.mark.parametrize("command", [["serve"], ["chat"], []], ids=["serve", "chat", "bare"])
@pytest.mark.parametrize("logs_exist", [False, True], ids=["no-logs", "logs"])
def test_a_command_says_a_read_only_library_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: list[str], logs_exist: bool
) -> None:
    """The log file is the first write of each command, in a new folder or an old one."""
    library = tmp_path / "library"
    library.mkdir()
    if logs_exist:
        logs = library / LOG_DIR_NAME
        logs.mkdir()
        (logs / "server.log").touch()
        (logs / "tui.log").touch()
    # the package attribute `lilbee.cli.app` is the Typer object, not the module
    monkeypatch.setattr(sys.modules["lilbee.cli.app"], "is_interactive_terminal", lambda: True)
    monkeypatch.setattr("lilbee.cli.commands.search_chat.is_interactive_terminal", lambda: True)
    made = [library, *library.rglob("*")]
    for path in made:
        path.chmod(0o500 if path.is_dir() else 0o400)
    try:
        result = CliRunner().invoke(app, ["--data-dir", str(library), *command])
    finally:
        for path in made:
            path.chmod(0o700 if path.is_dir() else 0o600)

    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), result.exception
    text = " ".join(result.output.split())
    assert "Cannot write to the library" in text
    assert "Permission denied" in text
