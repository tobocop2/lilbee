"""Tests for the Textual TUI."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest
from textual.binding import Binding

from conftest import (
    TEST_LOCAL_REF,
    clean_env,
)
from conftest import (
    make_test_catalog_model as _make_model,
)
from lilbee.catalog import CatalogResult
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.catalog_utils import catalog_to_row, remote_to_row
from lilbee.cli.tui.task_queue import Task, TaskStatus
from lilbee.cli.tui.widgets.message import AssistantMessage, UserMessage
from lilbee.core.config import cfg
from lilbee.data.store import FailedPage, Store
from lilbee.data.types import PartialFile, SyncResult
from lilbee.providers.roles import RoleState
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import await_chat, pump_until
from tests._lilbee_app_test_host import ready_services as _ready_services
from tests._signals import child_preexec


@pytest.fixture(autouse=True)
def _gate_releases_at_once():
    """Bind a ready chat role so the startup gate hands over on mount."""
    with _ready_services():
        yield


@pytest.fixture(autouse=True)
def _isolated_cfg(tmp_path):
    snapshot = cfg.model_copy()
    cfg.data_root = tmp_path
    cfg.data_dir = tmp_path / "data"
    cfg.documents_dir = tmp_path / "documents"
    cfg.chat_model = TEST_LOCAL_REF
    yield
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture(autouse=True)
def _patch_chat_setup():
    """Patch out embedding model checks and model scanning so ChatScreen mounts cleanly."""
    with (
        mock.patch("lilbee.cli.tui.app.chat_ready", return_value=True),
        mock.patch("lilbee.cli.tui.app.embedding_ready", return_value=True),
        mock.patch(
            "lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready",
            return_value=False,
        ),
        mock.patch(
            "lilbee.cli.tui.widgets.model_bar.ModelBar.on_mount",
        ),
    ):
        yield


_EMPTY_CATALOG = CatalogResult(total=0, limit=50, offset=0, models=[])

_TERMINATED_TUI_CHILD = """
import asyncio
import os
import signal
import sys
import threading
import time
from unittest import mock

from lilbee.app.services import install_engine_lifecycle_hooks, mark_interactive_session
from lilbee.cli.tui import run_tui


class _TerminatedApp:
    return_code = None
    task_bar = mock.MagicMock()

    def __init__(self, **_kwargs):
        pass

    def run(self):
        # As Textual's App.run, which an older run_tui called.
        asyncio.run(self.run_async())

    async def run_async(self):
        if sys.argv[1] == "stuck-executor":
            # A worker of the loop's default executor, as asyncio.to_thread starts one.
            asyncio.get_running_loop().run_in_executor(None, time.sleep, 120.0)
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.sleep(60.0)  # the handler's SystemExit ends the run here


if sys.argv[1] == "stuck-thread":
    threading.Thread(target=time.sleep, args=(120.0,)).start()
install_engine_lifecycle_hooks()
mark_interactive_session()
with mock.patch("lilbee.cli.tui.app.LilbeeApp", _TerminatedApp):
    run_tui()
"""

_HUNG_UP_TUI_CHILD = """
import asyncio
import gc
import logging
import os
import signal
import sys

import lilbee.cli.tui as tui
from lilbee.app.services import install_engine_lifecycle_hooks, mark_interactive_session
from lilbee.cli.tui import app as tui_app


def _hang_up():
    logging.getLogger("hung_up_tui").warning("SIGHUP sent from a timer tick")
    # A signal to this process runs its handler at the next bytecode: inside this tick.
    os.kill(os.getpid(), signal.SIGHUP)


class _HungUpApp(tui_app.LilbeeApp):
    def on_mount(self):  # Textual runs the mount handler of LilbeeApp as well
        # A screen's timer ticks in the screen's own task, as the chat screen's pollers do;
        # an app timer would tick in the run's main task.
        self.set_timer(0.5, lambda: self.screen.set_timer(0.1, _hang_up))


_exit_when_stragglers_would_hang = tui.exit_when_stragglers_would_hang


def _report_unread_task_errors(status):
    # The forced exit skips the collection where asyncio logs a task whose exception
    # nobody read, so the same test asyncio makes there runs here first.
    for task in gc.get_objects():
        if isinstance(task, asyncio.Task) and task._log_traceback:
            print(f"Task exception was never retrieved: {task.exception()!r}", file=sys.stderr)
    _exit_when_stragglers_would_hang(status)


tui_app.LilbeeApp = _HungUpApp
tui.exit_when_stragglers_would_hang = _report_unread_task_errors
install_engine_lifecycle_hooks()
mark_interactive_session()
tui.run_tui()
"""


def _run_in_a_terminal(argv: list[str], env: dict[str, str]) -> tuple[int, str]:
    """Run *argv* on a pseudo terminal; return its status and everything it wrote there."""
    import fcntl
    import os
    import pty
    import struct
    import subprocess
    import termios
    import threading

    controller, terminal = pty.openpty()
    fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
    written: list[bytes] = []

    def read_terminal() -> None:
        # The app blocks on a full terminal buffer when nobody reads its output.
        while True:
            try:
                chunk = os.read(controller, 65536)
            except OSError:  # Linux: the child closed the terminal
                return
            if not chunk:
                return
            written.append(chunk)

    reader = threading.Thread(target=read_terminal, daemon=True)
    reader.start()
    # A worker that ignores SIGHUP would pass the ignore on, and the child would never end.
    child = subprocess.Popen(
        argv,
        env=env,
        stdin=terminal,
        stdout=terminal,
        stderr=terminal,
        start_new_session=True,
        preexec_fn=child_preexec(),
    )
    os.close(terminal)
    try:
        child.wait(timeout=120)
        reader.join(timeout=5)
    finally:
        child.kill()  # a no-op once the child ended
        os.close(controller)
    return child.returncode, b"".join(written).decode("utf-8", "replace")


class TestRunTui:
    @mock.patch("lilbee.cli.tui.app.LilbeeApp.run_async")
    def test_run_tui_launches_app(self, mock_run: mock.AsyncMock) -> None:
        from lilbee.cli.tui import run_tui

        run_tui()
        mock_run.assert_called_once()

    @mock.patch("lilbee.cli.tui.app.LilbeeApp.run_async")
    def test_run_tui_forwards_initial_view(self, mock_run: mock.AsyncMock) -> None:
        from lilbee.cli.tui import run_tui

        with (
            mock.patch("lilbee.cli.tui.app.LilbeeApp.__init__", return_value=None) as init,
            mock.patch("lilbee.cli.tui.app.LilbeeApp.task_bar", create=True),
            mock.patch("lilbee.cli.tui.app.LilbeeApp.return_code", None),
        ):
            run_tui(initial_view="Catalog")
        init.assert_called_once_with(initial_view="Catalog")

    def test_quitting_cancels_a_running_task_and_waits_before_teardown(self) -> None:
        import threading

        from lilbee.cli.tui import run_tui
        from lilbee.cli.tui.app import LilbeeApp
        from lilbee.cli.tui.task_queue import TaskType

        saw_cancel = threading.Event()
        worker_done = threading.Event()
        done_at_teardown: list[bool] = []

        def _target(reporter) -> None:
            for _ in range(200):
                if reporter.is_set():
                    saw_cancel.set()
                    break
                threading.Event().wait(0.05)
            worker_done.set()

        def _run(app: LilbeeApp) -> None:
            app.task_bar.start_task("Sync", TaskType.SYNC, _target)

        with (
            mock.patch.object(LilbeeApp, "run_async", autospec=True, side_effect=_run),
            mock.patch("lilbee.cli.sync.shutdown_executor"),
            mock.patch(
                "lilbee.cli.tui.reset_services_on_exit",
                side_effect=lambda: done_at_teardown.append(worker_done.is_set()),
            ),
            mock.patch("lilbee.cli.tui.exit_when_stragglers_would_hang"),
        ):
            run_tui()
        assert saw_cancel.is_set()
        assert done_at_teardown == [True]

    def test_quitting_unwinds_a_sync_waiting_on_a_page_before_teardown(self) -> None:
        """A sync awaiting a page that never returns still flushes before the services go."""
        import asyncio
        import threading

        from lilbee.cli.tui import run_tui
        from lilbee.cli.tui.app import LilbeeApp
        from lilbee.cli.tui.task_queue import TaskType
        from lilbee.data.offload import to_ingest_thread
        from lilbee.runtime import asyncio_loop

        flushed = threading.Event()
        waiting = threading.Event()
        wait_ended_by: list[str] = []
        flushed_at_teardown: list[bool] = []

        async def _sync_on_a_page_that_never_returns() -> None:
            try:
                waiting.set()
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                wait_ended_by.append("cancel")
                raise
            finally:
                await to_ingest_thread(flushed.set)

        def _target(_reporter) -> None:
            asyncio_loop.run(_sync_on_a_page_that_never_returns())

        def _run(app: LilbeeApp) -> None:
            app.task_bar.start_task("Sync", TaskType.SYNC, _target)
            # Quit only once the sync is parked on the page; the guard only stops a hang.
            assert waiting.wait(timeout=60)

        with (
            mock.patch.object(LilbeeApp, "run_async", autospec=True, side_effect=_run),
            mock.patch("lilbee.cli.sync.shutdown_executor"),
            mock.patch(
                "lilbee.cli.tui.reset_services_on_exit",
                side_effect=lambda: flushed_at_teardown.append(flushed.is_set()),
            ),
            mock.patch("lilbee.cli.tui.exit_when_stragglers_would_hang"),
        ):
            run_tui()
        # The quit cancelled the page wait (it did not outlast the exit budget) and flushed first.
        assert wait_ended_by == ["cancel"]
        assert flushed_at_teardown == [True]

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows delivers no SIGTERM to a handler")
    @pytest.mark.parametrize("worker", ["stuck-thread", "stuck-executor", "none"])
    def test_a_terminate_ends_the_tui_with_the_signal_status(self, tmp_path, worker) -> None:
        """A SIGTERM ends the TUI with 128 + 15, also through the forced exit for a stuck worker.

        The wait is bounded by the test timeout; a stuck worker the exit joins holds it forever.
        """
        import signal
        import subprocess

        script = tmp_path / "terminated_tui.py"
        script.write_text(_TERMINATED_TUI_CHILD, encoding="utf-8")
        child = subprocess.Popen(
            [sys.executable, str(script), worker],
            env=clean_env(tmp_path),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
        )
        try:
            _, stderr = child.communicate()
        finally:
            child.kill()  # a no-op once the child ended
        assert child.returncode == 128 + signal.SIGTERM, stderr

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGHUP and no pty")
    def test_a_hangup_during_a_timer_tick_exits_129_with_no_unread_task_error(
        self, tmp_path
    ) -> None:
        """The real TUI in a terminal gets SIGHUP inside a timer callback.

        The exit leaves the run with 128 + 1, and no task keeps the exit as an
        exception that asyncio logs as never retrieved.
        """
        import signal

        script = tmp_path / "hung_up_tui.py"
        script.write_text(_HUNG_UP_TUI_CHILD, encoding="utf-8")
        status, terminal = _run_in_a_terminal([sys.executable, str(script)], clean_env(tmp_path))

        log = (tmp_path / "logs" / "tui.log").read_text(encoding="utf-8")
        assert status == 128 + signal.SIGHUP, terminal + log
        assert "SIGHUP sent from a timer tick" in log
        assert "never retrieved" not in log + terminal, terminal + log

    @pytest.mark.parametrize(
        ("code", "status"), [(None, 0), (3, 3), ("lilbee: bye", 1)], ids=["none", "int", "text"]
    )
    def test_an_exit_during_the_run_gives_its_status_to_the_forced_exit(self, code, status) -> None:
        from lilbee.cli.tui import run_tui
        from lilbee.cli.tui.app import LilbeeApp

        with (
            mock.patch.object(LilbeeApp, "run_async", side_effect=SystemExit(code)),
            mock.patch("lilbee.cli.sync.shutdown_executor"),
            mock.patch("lilbee.cli.tui.reset_services_on_exit"),
            mock.patch("lilbee.cli.tui.exit_when_stragglers_would_hang") as straggler,
            pytest.raises(SystemExit) as raised,
        ):
            run_tui()
        assert raised.value.code == code
        straggler.assert_called_once_with(status)

    def test_an_app_with_no_return_code_exits_with_zero(self) -> None:
        from lilbee.cli.tui import run_tui
        from lilbee.cli.tui.app import LilbeeApp

        with (
            mock.patch.object(LilbeeApp, "run_async"),
            mock.patch.object(LilbeeApp, "return_code", None),
            mock.patch("lilbee.cli.sync.shutdown_executor"),
            mock.patch("lilbee.cli.tui.reset_services_on_exit"),
            mock.patch("lilbee.cli.tui.exit_when_stragglers_would_hang") as straggler,
        ):
            run_tui()
        straggler.assert_called_once_with(0)

    @pytest.mark.asyncio
    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_initial_view_switches_to_catalog(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp(initial_view="Catalog")
        async with app.run_test() as pilot:
            # The chat install and the initial-view switch land after the gate's
            # first frame; poll them in rather than assuming one pause.
            for _ in range(200):
                if app.active_view == "Catalog":
                    break
                await pilot.pause()
            assert app.active_view == "Catalog"


class TestUserMessage:
    def test_creates_with_text(self) -> None:
        msg = UserMessage("hello world")
        assert msg is not None
        assert "user-message" in msg.classes

    def test_renders_speaker_label(self) -> None:
        """UserMessage should have compose() that yields speaker label and content."""
        msg = UserMessage("hello world")
        children = list(msg.compose())
        assert len(children) == 2


class TestAssistantMessage:
    def test_compose_yields_widgets(self) -> None:
        msg = AssistantMessage()
        children = list(msg.compose())
        # Compose-time children are speaker label and content; sources render
        # inside the content's own Sources list. The ThinkingHeader and
        # reasoning Collapsible are mounted lazily.
        assert len(children) == 2

    def test_append_content(self) -> None:
        msg = AssistantMessage()
        list(msg.compose())
        msg._content_parts.append("test")
        assert "test" in msg._content_parts

    def test_append_reasoning(self) -> None:
        msg = AssistantMessage()
        list(msg.compose())
        msg._reasoning_parts.append("thinking")
        assert "thinking" in msg._reasoning_parts

    def test_finish_marks_the_message_finished(self) -> None:
        msg = AssistantMessage()
        list(msg.compose())
        msg.finish()
        assert msg._finished


class TestTaskBarUnit:
    def test_queue_enqueue_returns_id(self) -> None:
        from lilbee.cli.tui.task_queue import TaskQueue

        q = TaskQueue()
        task_id = q.enqueue(lambda: None, "Test", "sync")
        assert isinstance(task_id, str)
        assert len(task_id) == 8

    def test_update_task_does_not_deadlock_reentrant_subscriber(self) -> None:
        """Regression: a subscriber that reads the queue inside its callback
        must not deadlock on the non-reentrant lock held by `update_task`.
        """
        from lilbee.cli.tui.task_queue import TaskQueue

        q = TaskQueue()
        task_id = q.enqueue(lambda: None, "Test", "sync")
        q.advance()

        observed: list[int] = []

        def _on_change() -> None:
            # Re-enter the queue from inside the callback (TaskBar does this
            # via `displayable_tasks` during `_refresh_display`). If `_notify`
            # fired while still holding the lock, this would hang forever.
            task = q.get_task(task_id)
            if task is not None:
                observed.append(task.progress)

        q.subscribe(_on_change)
        q.update_task(task_id, 42, "halfway")
        assert observed == [42]


class TestRemoteClassification:
    @mock.patch("lilbee.modelhub.model_manager.discovery._http_get")
    def test_classifies_models(self, mock_get: mock.MagicMock) -> None:
        from lilbee.modelhub.model_manager import classify_remote_models
        from lilbee.providers.local_servers import OLLAMA

        mock_get.return_value = mock.MagicMock(
            status_code=200,
            json=lambda: {
                "models": [
                    {
                        "name": "nomic-embed-text:latest",
                        "details": {"family": "nomic-bert", "parameter_size": "137M"},
                    },
                    {"name": "qwen3:8b", "details": {"family": "qwen3", "parameter_size": "8.2B"}},
                    {
                        "name": "llava:latest",
                        "details": {"family": "llava", "parameter_size": "7B"},
                    },
                ]
            },
        )
        mock_get.return_value.raise_for_status = lambda: None
        result = classify_remote_models("http://localhost:11434", OLLAMA)
        by_task = {m.task: m.name for m in result}
        assert by_task["embedding"] == "nomic-embed-text:latest"
        assert by_task["chat"] == "qwen3:8b"
        assert by_task["vision"] == "llava:latest"


class TestCatalogToRow:
    def test_stores_catalog_model(self) -> None:
        m = _make_model("Qwen3 8B", featured=True)
        row = catalog_to_row(m, installed=False)
        assert row.catalog_model is m

    def test_featured_flag_set(self) -> None:
        m = _make_model("TestModel", task="chat", size_gb=5.0, featured=True)
        row = catalog_to_row(m, installed=False)
        assert row.featured is True

    def test_installed_flag_set(self) -> None:
        m = _make_model("TestModel", task="chat", size_gb=5.0)
        row = catalog_to_row(m, installed=True)
        assert row.installed is True


class TestChatScreenAsync:
    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_app_launches(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            assert app.title.startswith("lilbee")

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_chat_input_exists(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            await pilot.pause()
            inp = app.screen.query_one("#chat-input")
            assert inp is not None

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_quit_keybinding(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            with mock.patch.object(app, "exit") as mock_exit:
                await pilot.press("ctrl+q")
                await pilot.pause()
                mock_exit.assert_called()

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_help_panel(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            # Escape out of the chat Input so ? routes to the binding instead
            # of being typed as a character.
            await pilot.press("escape")
            await pilot.pause()
            await pilot.press("question_mark")
            await pilot.pause()
            assert app.screen.query("HelpPanel")

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_catalog_push(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp
        from lilbee.cli.tui.screens.catalog import CatalogScreen

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            app.switch_view("Catalog")
            await pilot.pause()
            assert isinstance(app.screen, CatalogScreen)

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_slash_help(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            inp = app.screen.query_one("#chat-input")
            inp.value = "/help"
            await pilot.press("enter")
            await pilot.pause()
            assert len(app.screen_stack) > 1

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_slash_unknown_notifies(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            inp = app.screen.query_one("#chat-input")
            inp.value = "/badcommand"
            with mock.patch.object(app.screen, "notify") as mock_notify:
                await pilot.press("enter")
                await pilot.pause()
                mock_notify.assert_called()
                assert "Unknown command" in mock_notify.call_args[0][0]

    @mock.patch("lilbee.cli.tui.screens.chat.get_services")
    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_slash_model_changes_model(
        self, mock_catalog: mock.MagicMock, mock_services: mock.MagicMock
    ) -> None:
        # get_services is mocked so the model-swap worker's reload_role is a no-op:
        # /model sets cfg.chat_model via apply_active_model (not mocked); the real
        # fleet reload is exercised separately in the swap-specific tests.
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            inp = app.screen.query_one("#chat-input")
            new_ref = "ollama/new-model:latest"
            inp.value = f"/model {new_ref}"
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert cfg.chat_model == new_ref

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_slash_set_changes_setting(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            inp = app.screen.query_one("#chat-input")
            inp.value = "/set top_k 10"
            await pilot.press("enter")
            await pilot.pause()
            assert cfg.top_k == 10

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_slash_set_invalid_key(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            inp = app.screen.query_one("#chat-input")
            inp.value = "/set nonexistent 42"
            with mock.patch.object(app.screen, "notify") as mock_notify:
                await pilot.press("enter")
                await pilot.pause()
                mock_notify.assert_called()
                assert "Unknown setting" in mock_notify.call_args[0][0]

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_empty_input_ignored(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            inp = app.screen.query_one("#chat-input")
            inp.value = ""
            with mock.patch.object(app.screen, "_send_message") as mock_send:
                await pilot.press("enter")
                await pilot.pause()
                mock_send.assert_not_called()


class TestStatusStorageEntities:
    def test_storage_panel_shows_entities_when_enabled(self):
        from lilbee.app.status import EntityStatus
        from lilbee.cli.tui.screens.status import _build_storage_content
        from lilbee.core.config import cfg

        old_flag = cfg.entity_extraction
        cfg.entity_extraction = True
        try:
            with mock.patch(
                "lilbee.app.status.entity_status",
                return_value=EntityStatus(types=["part_number"], rows=4),
            ):
                content = _build_storage_content(doc_count=1)
        finally:
            cfg.entity_extraction = old_flag
        assert "4 extracted (part_number)" in content.plain

    def test_storage_panel_omits_entities_when_off(self):
        from lilbee.cli.tui.screens.status import _build_storage_content
        from lilbee.core.config import cfg

        old_flag = cfg.entity_extraction
        cfg.entity_extraction = False
        try:
            content = _build_storage_content(doc_count=1)
        finally:
            cfg.entity_extraction = old_flag
        assert "extracted" not in content.plain


class TestCatalogRefreshGuards:
    def test_unmounted_refreshes_are_noops(self):
        """A scheduled refresh landing while the screen is composing or being
        dismissed has no containers to paint into and must not crash."""
        from lilbee.cli.tui.screens.catalog import CatalogScreen

        screen = CatalogScreen()
        screen._refresh_grid()
        screen._refresh_list()
        assert not screen._grid_mounted()
        assert not screen._list_mounted()


class TestCatalogScreenAsync:
    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_catalog_shows_featured(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp
        from lilbee.cli.tui.screens.catalog import CatalogScreen

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            app.push_screen(CatalogScreen())
            await pilot.pause()

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_catalog_quit(self, mock_catalog: mock.MagicMock) -> None:
        """`q` leaves the catalog for the Chat view."""
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp
        from lilbee.cli.tui.screens.catalog import CatalogScreen

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            catalog = CatalogScreen()
            app.push_screen(catalog)
            # Fixed single pauses race a loaded xdist worker: the key must not
            # fire before the catalog is the active screen, and the dismissal
            # needs time to process. Bounded condition loops on both sides.
            for _ in range(40):
                if app.screen is catalog:
                    break
                await pilot.pause(0.05)
            assert app.screen is catalog
            await pilot.press("q")
            for _ in range(40):
                if not isinstance(app.screen, CatalogScreen):
                    break
                await pilot.pause(0.05)
            # Catalog should be gone, chat screen visible
            assert not isinstance(app.screen, CatalogScreen)

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_escape_from_filter_unfocuses_instead_of_leaving(
        self, mock_catalog: mock.MagicMock
    ) -> None:
        """first Escape while filter is focused should move focus to
        the list or grid, not leave the screen."""
        mock_catalog.return_value = _EMPTY_CATALOG
        from textual.widgets import Input

        from lilbee.cli.tui.app import LilbeeApp
        from lilbee.cli.tui.screens.catalog import CatalogScreen

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            catalog = CatalogScreen()
            app.push_screen(catalog)
            for _ in range(8):
                await pilot.pause()
            # Open the filter via `/` (reveal + focus); a hidden input is
            # never focused in production. pump_until rather than one pause
            # because focus spans two hops of the bus, but be aware that is
            # NOT sufficient here: action_focus_search does focus the Input and
            # then a catalog widget still mounting takes it back, which no
            # amount of waiting recovers. See the bead on the filter-focus
            # steal; this test is a known flake while that stands.
            await pilot.press("slash")
            assert await pump_until(pilot, lambda: isinstance(catalog.focused, Input)), (
                f"`/` never focused the filter; focus is on {catalog.focused}"
            )
            catalog.action_go_back()
            assert await pump_until(pilot, lambda: not isinstance(catalog.focused, Input)), (
                "Escape left focus on the filter input"
            )
            # Still on the catalog screen, and focus is off the Input.
            assert isinstance(app.screen, CatalogScreen)

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_escape_from_filter_in_list_view_focuses_list(
        self, mock_catalog: mock.MagicMock
    ) -> None:
        """in list view, Escape from filter should focus the list."""
        mock_catalog.return_value = _EMPTY_CATALOG
        from textual.widgets import Input

        from lilbee.cli.tui.app import LilbeeApp
        from lilbee.cli.tui.screens.catalog import CatalogScreen

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            catalog = CatalogScreen()
            app.push_screen(catalog)
            await pilot.pause()
            catalog.action_toggle_view()  # switch to list view
            await pilot.pause()
            # Open the filter via `/`, not a bare focus on a hidden input.
            await pilot.press("slash")
            assert await pump_until(pilot, lambda: isinstance(catalog.focused, Input)), (
                f"`/` never focused the filter; focus is on {catalog.focused}"
            )
            catalog.action_go_back()
            assert await pump_until(pilot, lambda: not isinstance(catalog.focused, Input)), (
                f"Escape left focus on the filter; focus is on {catalog.focused}"
            )
            assert isinstance(app.screen, CatalogScreen)

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_sort_cycle_visits_all_four_columns(self, mock_catalog: mock.MagicMock) -> None:
        """cycle must visit Name -> Downloads -> Size -> Params -> Name."""
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp
        from lilbee.cli.tui.screens.catalog import CatalogScreen

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            catalog = CatalogScreen()
            app.push_screen(catalog)
            await pilot.pause()
            # Pin active tab to Chat: the 6-tab shell's TabbedContent can
            # briefly land on the first-defined pane (Discover) under
            # run_test before the call_after_refresh setter runs. Sorting
            # is gated on a task tab being active.
            catalog._active_tab_id_cache = "chat"
            # Switch to list view so sort is available.
            catalog._grid_view = False
            catalog._sort_column = "Name"
            observed = []
            for _ in range(5):
                catalog.action_cycle_sort()
                await pilot.pause()
                observed.append(catalog._sort_column)
            assert observed == ["Downloads", "Size", "Params", "Name", "Downloads"]


class TestSettingsScreenAsync:
    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_settings_shows_table(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp
        from lilbee.cli.tui.screens.settings import SettingsScreen

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            app.push_screen(SettingsScreen())
            await pilot.pause()
            groups = app.screen.query("TabPane")
            assert len(groups) > 0


class TestStatusScreenAsync:
    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_status_screen(
        self,
        mock_catalog: mock.MagicMock,
        tmp_path: Path,
    ) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.app.services import set_services
        from lilbee.cli.tui.app import LilbeeApp
        from lilbee.cli.tui.screens.status import StatusScreen

        mock_svc = mock.MagicMock()
        mock_svc.store = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "status_lancedb"}))
        mock_svc.provider.role_state.return_value = RoleState.RUNNING
        mock_svc.provider.embed_train_window.return_value = None
        set_services(mock_svc)
        try:
            app = LilbeeApp()
            async with app.run_test() as pilot:
                await await_chat(app, pilot)
                await pilot.pause()
                app.push_screen(StatusScreen())
                await pilot.pause()
                info = app.screen.query_one("#config-info")
                assert info is not None
        finally:
            set_services(None)

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_status_screen_pages_through_a_real_store(
        self,
        mock_catalog: mock.MagicMock,
        tmp_path: Path,
    ) -> None:
        """The Documents table shows one stored page, then the rest once scrolled to the end."""
        import asyncio

        from textual.widgets import DataTable

        from lilbee.app.services import set_services
        from lilbee.cli.tui import messages as msg
        from lilbee.cli.tui.app import LilbeeApp
        from lilbee.cli.tui.screens.status import StatusScreen
        from lilbee.data.store import DOCUMENTS_PAGE_DEFAULT
        from tests._async_wait import wait_for_widget, wait_until

        mock_catalog.return_value = _EMPTY_CATALOG
        total = DOCUMENTS_PAGE_DEFAULT + 2
        store = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "status_lancedb"}))
        for i in range(total):
            store.upsert_source(f"doc-{i:03d}.txt", f"{i:064x}", chunk_count=i + 1)
        mock_svc = mock.MagicMock()
        mock_svc.store = store
        mock_svc.provider.role_state.return_value = RoleState.RUNNING
        mock_svc.provider.embed_train_window.return_value = None
        set_services(mock_svc)
        real_mount = StatusScreen._mount_remaining_sections

        async def late_mount(screen: StatusScreen) -> None:
            # The screen mounts its sections after it becomes current. A slow runner
            # (Windows CI) lands that after the test looks for the table; delay it here.
            await asyncio.sleep(0.5)
            await real_mount(screen)

        try:
            app = LilbeeApp()
            with mock.patch.object(StatusScreen, "_mount_remaining_sections", late_mount):
                async with app.run_test() as pilot:
                    await await_chat(app, pilot)
                    app.push_screen(StatusScreen())
                    await pump_until(pilot, lambda: isinstance(app.screen, StatusScreen))
                    docs = await wait_for_widget(pilot, app, "#docs-table", DataTable)
                    await wait_until(
                        pilot, lambda: docs.row_count == DOCUMENTS_PAGE_DEFAULT, timeout=10.0
                    )
                    first_hint = str(app.screen.query_one("#docs-more").render())
                    docs.scroll_end(animate=False)
                    await wait_until(pilot, lambda: docs.row_count == total)
                    rows = [
                        [str(cell) for cell in docs.get_row_at(i)] for i in range(docs.row_count)
                    ]
        finally:
            set_services(None)
        assert first_hint == msg.STATUS_DOCS_MORE.format(count=DOCUMENTS_PAGE_DEFAULT)
        assert rows == [[f"doc-{n:03d}.txt", str(n + 1)] for n in reversed(range(total))]


class TestCLIIntegration:
    def test_chat_non_tty_exits_with_error(self) -> None:
        """Non-TTY exits with error since TUI requires terminal."""
        from typer.testing import CliRunner

        from lilbee.cli.app import app

        runner = CliRunner()
        result = runner.invoke(app, ["chat"])
        assert result.exit_code == 1

    @mock.patch("lilbee.cli.tui.run_tui")
    @mock.patch("sys.stdout")
    @mock.patch("sys.stdin")
    def test_chat_tty_uses_tui(
        self,
        mock_stdin: mock.MagicMock,
        mock_stdout: mock.MagicMock,
        mock_run_tui: mock.MagicMock,
    ) -> None:
        """TTY environment launches TUI."""
        mock_stdin.isatty.return_value = True
        mock_stdout.isatty.return_value = True
        from lilbee.cli.commands.search_chat import chat

        with mock.patch("lilbee.cli.commands.search_chat.apply_overrides"):
            chat(
                data_dir=None,
                model=None,
                use_global=False,
                temperature=None,
                top_p=None,
                top_k_sampling=None,
                repeat_penalty=None,
                num_ctx=None,
                seed=None,
            )
        mock_run_tui.assert_called_once_with()


@pytest.mark.xdist_group("tui_pilot")
class TestThemes:
    def test_dark_themes_available(self) -> None:
        from lilbee.app.themes import DARK_THEMES

        assert "monokai" in DARK_THEMES
        assert "dracula" in DARK_THEMES

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_cycle_theme(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            before = app.theme
            app.action_cycle_theme()
            assert app.theme != before  # cycled to the next theme

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_set_theme(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            app.set_theme("dracula")
            assert app.theme == "dracula"

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_dismiss_help_if_open_skips_when_no_panel(
        self, mock_catalog: mock.MagicMock
    ) -> None:
        """Esc raises SkipAction when the HelpPanel is not mounted, so screens
        keep receiving Esc as before."""
        from textual.actions import SkipAction

        from lilbee.cli.tui.app import LilbeeApp

        mock_catalog.return_value = _EMPTY_CATALOG
        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            with pytest.raises(SkipAction):
                app.action_dismiss_help_if_open()

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_dismiss_help_if_open_hides_when_panel_mounted(
        self, mock_catalog: mock.MagicMock
    ) -> None:
        """Esc dismisses the panel and does NOT raise when the panel is open."""
        from lilbee.cli.tui.app import LilbeeApp

        mock_catalog.return_value = _EMPTY_CATALOG
        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            app.action_show_help_panel()
            await pilot.pause()
            assert len(app.screen.query("HelpPanel")) == 1
            app.action_dismiss_help_if_open()
            await pilot.pause()
            assert len(app.screen.query("HelpPanel")) == 0

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_set_setting_theme_applies_live(self, mock_catalog: mock.MagicMock) -> None:
        """Settings → theme dropdown must update app.theme, not just cfg.theme.

        Regression: bb-akqw. Without this, picking a theme in Settings
        only persisted to disk; the visual theme stayed the same until
        next launch.
        """
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            target = "dracula" if app.theme != "dracula" else "gruvbox"
            app.set_setting("theme", target)
            assert app.theme == target

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_set_setting_refuses_text_the_setting_cannot_read(
        self, mock_catalog: mock.MagicMock
    ) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            with (
                mock.patch("lilbee.app.settings.persistent_settings.update_values") as mock_update,
                pytest.raises(ValueError, match="flash_attention = 'maybe'"),
            ):
                app.set_setting("flash_attention", "maybe")
            mock_update.assert_not_called()
            assert cfg.flash_attention is None

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_set_setting_deletes_key_for_none(self, mock_catalog: mock.MagicMock) -> None:
        """Nullable settings cleared to None drop the TOML key.

        Pydantic-settings can't coerce a persisted "" back into int|None,
        so persisting None as missing avoids a stale-config crash on the
        next startup.
        """
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            with (
                mock.patch("lilbee.app.settings.persistent_settings.update_values") as mock_update,
                mock.patch("lilbee.app.settings.persistent_settings.delete_values") as mock_delete,
            ):
                app.set_setting("seed", None)
            mock_update.assert_not_called()
            mock_delete.assert_called_once()
            assert mock_delete.call_args.args[1] == ["seed"]

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_set_setting_refused_gpu_devices_keeps_the_pin(
        self, mock_catalog: mock.MagicMock
    ) -> None:
        """The losing field: the valid pin set first stays; every refused value raises."""
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            app.set_setting("gpu_devices", "0,1")
            assert cfg.gpu_devices == "0,1"
            with pytest.raises(ValueError, match="gpu_devices = 'cpu'"):
                app.set_setting("gpu_devices", "cpu")
            assert cfg.gpu_devices == "0,1"
            with pytest.raises(ValueError, match="top_k"):
                app.set_setting("top_k", "many")

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_set_setting_stringifies_list_for_toml(
        self, mock_catalog: mock.MagicMock
    ) -> None:
        """List settings must serialize as newline-joined for TOML."""
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            with mock.patch("lilbee.app.settings.persistent_settings.update_values") as mock_update:
                app.set_setting("crawl_exclude_patterns", ["foo", "bar"])
            mock_update.assert_called_once()
            persisted = mock_update.call_args.args[1]
            assert persisted.get("crawl_exclude_patterns") == "foo\nbar"

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_set_invalid_theme_noop(self, mock_catalog: mock.MagicMock) -> None:
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            original = app.theme
            app.set_theme("nonexistent_theme_xyz")
            assert app.theme == original


class TestDetectRemoteEmbeddings:
    @mock.patch("lilbee.modelhub.model_manager.discovery._http_get")
    def test_detects_bert_family(self, mock_get: mock.MagicMock) -> None:
        from lilbee.modelhub.model_manager import detect_remote_embedding_models

        mock_get.return_value = mock.MagicMock(
            status_code=200,
            json=lambda: {
                "models": [
                    {"name": "nomic-embed-text:latest", "details": {"family": "nomic-bert"}},
                    {"name": "qwen3:8b", "details": {"family": "qwen3"}},
                ]
            },
        )
        mock_get.return_value.raise_for_status = lambda: None
        result = detect_remote_embedding_models()
        assert result == ["nomic-embed-text:latest"]

    @mock.patch(
        "lilbee.modelhub.model_manager.discovery._http_get",
        side_effect=Exception("connection refused"),
    )
    def test_returns_empty_on_error(self, mock_get: mock.MagicMock) -> None:
        from lilbee.modelhub.model_manager import detect_remote_embedding_models

        assert detect_remote_embedding_models() == []


class TestCanonicalModelsDir:
    def test_returns_platform_path(self) -> None:
        from lilbee.core.system import canonical_models_dir

        result = canonical_models_dir()
        assert result.name == "models"
        assert "lilbee" in str(result)


class TestRemoteToRow:
    def test_creates(self) -> None:
        from lilbee.modelhub.model_manager import RemoteModel

        rm = RemoteModel(name="mistral:latest", task="chat", family="llama", parameter_size="7.2B")
        row = remote_to_row(rm)
        assert row.remote_model.name == "mistral:latest"
        assert row.installed is True


class TestContextAwareQuit:
    """Test that action_quit cancels foreground work but never background tasks."""

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_quit_exits_despite_active_task(self, mock_catalog: mock.MagicMock) -> None:
        """Ctrl+C exits on the first press even with a background task running."""
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            task_bar = app.task_bar
            task_bar.add_task("Test download", "download")
            task_bar.queue.advance()
            with mock.patch.object(app, "exit") as mock_exit:
                await app.action_quit()
                await pilot.pause()
            mock_exit.assert_called_once()

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_quit_cancels_streaming(self, mock_catalog: mock.MagicMock) -> None:
        """Ctrl+C cancels streaming when active."""
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            from lilbee.cli.tui.screens.chat import _Turn

            screen = app.screen
            turn = _Turn("q", mock.MagicMock(), 0, None, "both")
            screen._turn = turn
            screen.streaming = True
            await app.action_quit()
            await pilot.pause()
            assert turn.stop.is_set()
            assert screen.stopping
            assert app.is_running

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_quit_exits_when_idle(self, mock_catalog: mock.MagicMock) -> None:
        """Ctrl+C quits when nothing is active."""
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            await app.action_quit()
            await pilot.pause()
            # App should have exited
            assert not app.is_running


class TestMinimalFooter:
    """Test that each screen shows only minimal footer keys."""

    def _visible_bindings(self, bindings: list) -> list[str]:
        """Extract descriptions of bindings where show=True."""
        return [b.description for b in bindings if b.show]

    def test_app_bindings_minimal(self) -> None:
        from lilbee.cli.tui.app import LilbeeApp

        visible = self._visible_bindings(LilbeeApp.BINDINGS)
        assert any("help" in d.lower() for d in visible)
        assert any("quit" in d.lower() or "cancel" in d.lower() for d in visible)
        # Per-view nav (Catalog/Status/Settings) is via [/], not direct
        # Footer keybindings, so those view names must NOT appear.
        assert not any(d == "Catalog" for d in visible)
        assert not any(d == "Status" for d in visible)
        assert not any(d == "Settings" for d in visible)
        # Theme cycling moved off the row: the footer is for getting around,
        # and F1 lists every non-system binding, so it stays discoverable.
        # Asserted in test_bottom_bar_affordances, which owns that guarantee.
        assert not any(d == "Theme" for d in visible)

    def test_chat_bindings_minimal(self) -> None:
        from lilbee.cli.tui.screens.chat import ChatScreen

        visible = self._visible_bindings(ChatScreen.BINDINGS)
        assert any("command" in d.lower() for d in visible)
        # `/` is the one verb this screen keeps on the row.
        assert any(d == "Commands" for d in visible)
        # The full command list and the model strip are F1-only: `/` already
        # leads to the first, and the row is for getting between views.
        assert not any(d == "All commands" for d in visible)
        assert not any(d == "Model bar" for d in visible)
        assert not any(d == "Catalog" for d in visible)
        # No entry-count cap here: it read as "the row does not overflow" while
        # measuring nothing, and vetoed useful keys. That budget is asserted on
        # rendered columns in
        # test_tui_navigation.test_every_footer_fits_the_column_budget.
        # Hidden helpers (history, scope cycle, Tab completion) stay show=False.
        assert not any(d == "Complete" for d in visible)

    def test_catalog_numeric_tab_bindings(self) -> None:
        """1-6 jump to the corresponding tab in the 6-tab catalog shell.

        Earlier versions of the catalog reused numeric keys for sort
        cycling and explicitly removed them. The 6-tab redesign restores
        them with priority=True so they jump to Discover/Chat/Embed/
        Vision/Rerank/Library directly. show=False keeps the footer tidy.
        """
        from lilbee.cli.tui.screens.catalog import CatalogScreen

        keys = {b.key for b in CatalogScreen.BINDINGS if isinstance(b, Binding)}
        for k in ("1", "2", "3", "4", "5", "6"):
            assert k in keys

    def test_catalog_bindings_minimal(self) -> None:
        """The catalog footer carries its always-needed actions and no clutter.

        This used to also assert a maximum entry count as a stand-in for "the
        row does not overflow", which vetoed useful additions (the > / < tab
        keys) while never measuring the thing it cared about. The width
        invariant now lives in
        test_tui_navigation.test_every_footer_fits_the_column_budget, which
        renders the row and counts columns; Delete stays hidden here because
        F1 / F2 surface it on demand, and Info is named for its key.
        """
        from lilbee.cli.tui.screens.catalog import CatalogScreen

        visible = self._visible_bindings(CatalogScreen.BINDINGS)
        assert any("Back" in d for d in visible)
        assert any("Search" in d for d in visible)
        assert any("Next tab" in d for d in visible)
        assert any("Prev tab" in d for d in visible)
        # Grid/List joined Delete in F1: a display preference is not a way
        # around the catalog, and search is the verb this screen is for.
        assert not any("Grid/List" in d for d in visible)
        assert not any("Delete" in d for d in visible)
        assert any(d == "Info" for d in visible)

    def test_catalog_delete_bindings_cover_d_backspace_x(self) -> None:
        """D, Backspace, and the legacy X all delete an installed model.

        Backspace is the natural reach on every keyboard; D is the
        documented hotkey; X stays as a hidden alias for muscle memory.
        """
        from lilbee.cli.tui.screens.catalog import CatalogScreen

        delete_keys = {
            b.key
            for b in CatalogScreen.BINDINGS
            if isinstance(b, Binding) and b.action == "delete_model"
        }
        assert delete_keys == {"d", "backspace", "x"}

    def test_catalog_delete_binding_hidden_from_footer(self) -> None:
        """The D Delete binding is bound but stays out of the footer row.

        Footer was overflowing on narrow terminals; Delete is still
        reachable via D / Backspace / X and surfaces in F2's command
        palette. Keeping it hidden frees space for the global view-nav
        `[ ] Navigate` binding to fit without truncation.
        """
        from lilbee.cli.tui.screens.catalog import CatalogScreen

        d_binding = next(
            b
            for b in CatalogScreen.BINDINGS
            if isinstance(b, Binding) and b.key == "d" and b.action == "delete_model"
        )
        assert d_binding.show is False

    def test_status_bindings_minimal(self) -> None:
        from lilbee.cli.tui.screens.status import StatusScreen

        visible = self._visible_bindings(StatusScreen.BINDINGS)
        assert any("Back" in d for d in visible)
        # Tab / shift+Tab step the sections, but every Textual app moves focus
        # that way and the pair rendered as a mashed "tabshift+tabSection"
        # cell, so it is F1-only. Status has no verb of its own to advertise.
        assert not any("section" in d.lower() for d in visible)

    def test_settings_bindings_minimal(self) -> None:
        from lilbee.cli.tui import messages as msg
        from lilbee.cli.tui.screens.settings import SettingsScreen

        visible = self._visible_bindings(SettingsScreen.BINDINGS)
        assert any("Back" in d for d in visible)
        # Search binding was removed when the settings filter was dropped.
        assert not any("Search" in d for d in visible)
        # Resetting the focused setting is the verb this screen keeps.
        assert any(d == "Reset" for d in visible)
        # Field tabbing and reset-all are F1-only, and "Reset field" / "Reset
        # all" must not share one label: they are different actions, and one
        # label covering both is what made the old row unreadable.
        assert not any(d in ("Next field", "Prev field", "Reset field") for d in visible)
        # The one field word in the footer is the way out of a text field.
        assert msg.SETTINGS_LEAVE_FIELD in visible
        assert not any(d == "Reset all" for d in visible)
        # < and > are the one surviving pair: one action, two directions.
        assert any(
            b.group is not None and b.group.description == "Tabs"
            for b in SettingsScreen.BINDINGS
            if isinstance(b, Binding)
        )
        for gone in ("Field", "Reset"):
            assert not any(
                b.group is not None and b.group.description == gone
                for b in SettingsScreen.BINDINGS
                if isinstance(b, Binding)
            ), f"{gone} grouped keys that do different things"


class TestNavBindings:
    """Verify [/] nav bindings exist in app BINDINGS (number keys removed)."""

    def test_nav_bindings_exist(self) -> None:
        from lilbee.cli.tui.app import LilbeeApp

        keys = {b.key for b in LilbeeApp.BINDINGS if isinstance(b, Binding)}
        assert "left_square_bracket" in keys
        assert "right_square_bracket" in keys

    def test_number_keys_removed(self) -> None:
        from lilbee.cli.tui.app import LilbeeApp

        keys = {b.key for b in LilbeeApp.BINDINGS if isinstance(b, Binding)}
        # f4 IS bound (toggle_lilbee_path). Number keys + ctrl+n/s/e stay free.
        for k in ("1", "2", "3", "4", "f2", "f3", "ctrl+n", "ctrl+s", "ctrl+e"):
            assert k not in keys


class TestNoRichConsoleInTui:
    """B2: Verify the /add implementation doesn't pull Rich Console into the TUI."""

    def test_chat_add_registers_without_pulling_in_console(self) -> None:
        import inspect

        from lilbee.cli.tui.screens.chat import ChatScreen

        source = inspect.getsource(ChatScreen._do_add)
        assert "from lilbee.cli.app import console" not in source
        assert "register_paths" not in source  # the Console-printing CLI helper
        assert "register_sources" in source


class TestLoginCommand:
    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    @mock.patch("webbrowser.open")
    async def test_login_no_token_opens_browser(
        self, mock_wb: mock.MagicMock, mock_catalog: mock.MagicMock
    ) -> None:
        """'/login' with no token opens HF tokens page in browser."""
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            inp = app.screen.query_one("#chat-input")
            inp.value = "/login"
            await pilot.press("enter")
            await pilot.pause()
            mock_wb.assert_called_once_with("https://huggingface.co/settings/tokens")


class TestAppSignals:
    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    @mock.patch("lilbee.cli.tui.screens.catalog.get_families", return_value=[])
    async def test_settings_changed_signal_exists(
        self,
        _fam: mock.MagicMock,
        _cat: mock.MagicMock,
    ) -> None:
        _cat.return_value = CatalogResult(total=0, limit=25, offset=0, models=[])
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            assert hasattr(app, "settings_changed_signal")

    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    @mock.patch("lilbee.cli.tui.screens.catalog.get_families", return_value=[])
    async def test_signal_subscribe_and_publish(
        self,
        _fam: mock.MagicMock,
        _cat: mock.MagicMock,
    ) -> None:
        _cat.return_value = CatalogResult(total=0, limit=25, offset=0, models=[])
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            received: list[tuple[str, object]] = []
            app.settings_changed_signal.subscribe(app, lambda val: received.append(val))
            app.settings_changed_signal.publish(("chat_model", "new-model"))
            assert await wait_until(pilot, lambda: bool(received))
            assert len(received) == 1
            assert received[0] == ("chat_model", "new-model")


class TestSyncHint:
    """Cover the launch-time sync detection + TaskBar hint surface."""

    @pytest.mark.asyncio
    async def test_app_on_mount_runs_detect_not_sync(self) -> None:
        """App mount kicks detection (not sync) and writes the count to the controller."""
        from lilbee.cli.tui.app import LilbeeApp

        with (
            mock.patch("lilbee.data.ingest.detect_pending", return_value=3) as detect,
            mock.patch("lilbee.cli.tui.screens.chat.ChatScreen.run_sync") as run_sync,
        ):
            app = LilbeeApp()
            async with app.run_test() as pilot:
                await await_chat(app, pilot)
                # detect runs on a daemon thread; pause until the count lands.
                for _ in range(50):
                    if app.task_bar.pending_sync_count == 3:
                        break
                    await pilot.pause()
            detect.assert_called()
            run_sync.assert_not_called()
            assert app.task_bar.pending_sync_count == 3

    @pytest.mark.asyncio
    async def test_app_on_mount_no_pending_files_hint_hidden(self) -> None:
        """When the vault is in sync, the TaskBar stays hidden."""
        from lilbee.cli.tui.app import LilbeeApp
        from lilbee.cli.tui.widgets.task_bar import TaskBar

        with mock.patch("lilbee.data.ingest.detect_pending", return_value=0):
            app = LilbeeApp()
            async with app.run_test() as pilot:
                await await_chat(app, pilot)
                await pilot.pause()
                bar = app.screen.query_one(TaskBar)
                bar._refresh_display()
                assert app.task_bar.pending_sync_count == 0
                assert bar.display is False

    @pytest.mark.asyncio
    async def test_taskbar_renders_pending_sync_hint(self) -> None:
        """A pending count and an idle queue render the hint of a focused chat box."""
        from textual.widgets import Label

        from lilbee.cli.tui import messages as tui_msg
        from lilbee.cli.tui.app import LilbeeApp
        from lilbee.cli.tui.widgets.task_bar import TaskBar

        with mock.patch("lilbee.data.ingest.detect_pending", return_value=0):
            app = LilbeeApp()
            async with app.run_test() as pilot:
                await await_chat(app, pilot)
                await pilot.pause()
                app.task_bar.set_pending_sync(3)
                bar = app.screen.query_one(TaskBar)
                bar._refresh_display()
                await pilot.pause()
                assert bar.display is True
                label = bar.query_one("#task-status-label", Label)
                rendered = str(label._Static__content)  # type: ignore[attr-defined]
                expected = tui_msg.TASKBAR_SYNC_PENDING_PLURAL_INPUT.format(count=3)
                # Strip rich markup so the assertion ignores [b]/[/b] noise.
                assert "3 docs to sync" in rendered
                assert "S to sync" in rendered
                assert expected.replace("[b]", "").replace("[/b]", "") in (
                    rendered.replace("[b]", "").replace("[/b]", "")
                )

    @pytest.mark.asyncio
    async def test_shift_s_triggers_sync_and_clears_hint(self) -> None:
        """Pressing S from any screen routes to ChatScreen.run_sync and clears the hint."""
        from lilbee.cli.tui.app import LilbeeApp

        with (
            mock.patch("lilbee.data.ingest.detect_pending", return_value=2),
            mock.patch("lilbee.cli.tui.screens.chat.ChatScreen.run_sync") as run_sync,
        ):
            app = LilbeeApp()
            async with app.run_test() as pilot:
                await await_chat(app, pilot)
                # Wait until detection has populated the count.
                for _ in range(50):
                    if app.task_bar.pending_sync_count == 2:
                        break
                    await pilot.pause()
                # ChatScreen starts in INSERT mode with the input focused;
                # escape drops to NORMAL where the global S binding fires.
                await pilot.press("escape")
                await pilot.press("S")
                await pilot.pause()
                run_sync.assert_called_once_with(retry_skipped=False)

    @pytest.mark.asyncio
    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_action_run_sync_from_non_chat_screen_switches_view(
        self, mock_catalog: mock.MagicMock
    ) -> None:
        """When invoked from Catalog, action_run_sync routes back to Chat."""
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        with (
            mock.patch("lilbee.data.ingest.detect_pending", return_value=0),
            mock.patch("lilbee.cli.tui.screens.chat.ChatScreen.run_sync") as run_sync,
        ):
            app = LilbeeApp(initial_view="Catalog")
            async with app.run_test() as pilot:
                # The chat install and the initial-view switch now happen after
                # the gate's first frame, so poll rather than assume one pause.
                for _ in range(100):
                    if app.active_view == "Catalog":
                        break
                    await pilot.pause()
                assert app.active_view == "Catalog"
                import asyncio
                import time

                app.action_run_sync(retry_skipped=True)
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline and not run_sync.called:
                    await pilot.pause()
                    await asyncio.sleep(0.02)
                run_sync.assert_called_once_with(retry_skipped=True)

    @pytest.mark.asyncio
    @mock.patch("lilbee.cli.tui.screens.catalog.get_catalog")
    async def test_action_run_sync_no_op_when_chat_screen_unregistered(
        self, mock_catalog: mock.MagicMock
    ) -> None:
        """Defensive: action_run_sync returns cleanly if the chat screen lookup fails."""
        mock_catalog.return_value = _EMPTY_CATALOG
        from lilbee.cli.tui.app import LilbeeApp

        with mock.patch("lilbee.data.ingest.detect_pending", return_value=0):
            app = LilbeeApp(initial_view="Catalog")
            async with app.run_test() as pilot:
                # Let the boot chain finish its own screen switches first: the
                # KeyError mock below would otherwise sabotage reveal_landing's
                # switch_screen, which resolves screens through get_screen too.
                for _ in range(200):
                    if app.active_view == "Catalog":
                        break
                    await pilot.pause()
                with mock.patch.object(app, "get_screen", side_effect=KeyError("chat")):
                    # Should return without raising or attempting a switch.
                    app.action_run_sync()

    @pytest.mark.asyncio
    async def test_run_sync_clears_hint_and_restarts_detect_after_completion(self) -> None:
        """Starting a sync clears the hint; the worker restarts detection at the end."""
        import threading as _threading

        from lilbee.cli.tui.app import LilbeeApp
        from lilbee.cli.tui.task_queue import TaskType

        observed: list[int] = []
        gate = _threading.Event()

        def _do_sync_target(
            self_screen,
            reporter,
            *,
            force_rebuild=False,
            prune_ignored=False,
            retry_skipped=False,
            ocr=None,
            ocr_timeout=None,
        ):
            observed.append(self_screen.app.task_bar.pending_sync_count)
            gate.set()

        with (
            mock.patch("lilbee.data.ingest.detect_pending", return_value=4),
            mock.patch("lilbee.cli.tui.screens.chat.ChatScreen._do_sync", _do_sync_target),
        ):
            app = LilbeeApp()
            async with app.run_test() as pilot:
                await await_chat(app, pilot)
                for _ in range(50):
                    if app.task_bar.pending_sync_count == 4:
                        break
                    await pilot.pause()
                start_calls: list[None] = []
                original = app.task_bar.start_detect_pending

                def _track() -> None:
                    start_calls.append(None)
                    original()

                app.task_bar.start_detect_pending = _track  # type: ignore[method-assign]

                app.screen.run_sync()
                gate.wait(timeout=5)
                for _ in range(50):
                    queue = app.task_bar.queue
                    if not queue.active_tasks and not [
                        t for t in queue.queued_tasks if t.task_type == TaskType.SYNC.value
                    ]:
                        break
                    await pilot.pause()
                assert observed == [0]
                assert len(start_calls) >= 1


class TestChatImportWorker:
    @pytest.mark.parametrize(
        ("error", "reason"),
        [(ImportError("boom"), "boom"), (ImportError(), "ImportError")],
    )
    def test_import_failure_exits_with_the_error(self, error, reason) -> None:
        """An unimportable chat stack must exit loudly, not strand the gate."""
        from lilbee.cli.tui import messages as msg
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp.__new__(LilbeeApp)
        gate = mock.MagicMock()
        with (
            mock.patch("lilbee.cli.tui.app._import_chat_stack", side_effect=error),
            mock.patch(
                "lilbee.cli.tui.app.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
            mock.patch.object(LilbeeApp, "exit") as mock_exit,
        ):
            LilbeeApp._chat_import_worker.__wrapped__(app, gate)
        mock_exit.assert_called_once_with(
            return_code=1, message=msg.CHAT_STACK_FAILED.format(error=reason)
        )

    def test_successful_import_installs_chat_and_boots(self) -> None:
        """The worker hands over to the installer once the modules exist."""
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp.__new__(LilbeeApp)
        gate = mock.MagicMock()
        installed: list = []
        with (
            mock.patch("lilbee.cli.tui.app._import_chat_stack"),
            mock.patch(
                "lilbee.cli.tui.app.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
            mock.patch.object(
                LilbeeApp, "_install_chat_screen", side_effect=lambda g: installed.append(g)
            ),
        ):
            LilbeeApp._chat_import_worker.__wrapped__(app, gate)
        assert installed == [gate]


class TestLoadChatScreen:
    def test_already_imported_chat_installs_synchronously(self) -> None:
        """With chat's modules warm the worker hop would only delay the handover."""
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp.__new__(LilbeeApp)
        gate = mock.MagicMock()
        with (
            mock.patch.object(LilbeeApp, "_install_chat_screen") as install,
            mock.patch.object(LilbeeApp, "_chat_import_worker") as worker,
        ):
            app._load_chat_screen(gate)
        install.assert_called_once_with(gate)
        worker.assert_not_called()

    def test_cold_import_goes_through_the_worker(self, monkeypatch) -> None:
        """A cold disk pays seconds for chat's module graph; keep it off the loop."""
        import sys as real_sys

        from lilbee.cli.tui import app as app_mod
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp.__new__(LilbeeApp)
        gate = mock.MagicMock()
        pruned = {k: v for k, v in real_sys.modules.items() if k != "lilbee.cli.tui.screens.chat"}
        with (
            mock.patch.object(app_mod.sys, "modules", pruned),
            mock.patch.object(LilbeeApp, "_install_chat_screen") as install,
            mock.patch.object(LilbeeApp, "_chat_import_worker") as worker,
        ):
            app._load_chat_screen(gate)
        worker.assert_called_once_with(gate)
        install.assert_not_called()


def test_import_chat_stack_pulls_the_module_in() -> None:
    """The seam the cold-start worker wraps really imports the chat module."""
    import sys

    from lilbee.cli.tui.app import _import_chat_stack

    _import_chat_stack()
    assert "lilbee.cli.tui.screens.chat" in sys.modules


class TestRunSyncRetry:
    def test_run_sync_retries_the_switch_itself_and_gives_up_cleanly(self) -> None:
        """switch_view drops requests while its guard is held, so each retry
        must re-attempt the switch, and the budget bounds the loop."""
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp.__new__(LilbeeApp)
        chat = mock.MagicMock()
        timers: list = []
        laters: list = []
        switches: list = []
        with (
            mock.patch.object(LilbeeApp, "screen", new=mock.PropertyMock(return_value=object())),
            mock.patch.object(
                LilbeeApp, "screen_stack", new=mock.PropertyMock(return_value=[object()])
            ),
            mock.patch.object(LilbeeApp, "get_screen", return_value=chat),
            mock.patch.object(LilbeeApp, "switch_view", side_effect=switches.append),
            mock.patch.object(LilbeeApp, "call_later", side_effect=lambda fn: laters.append(fn)),
            mock.patch.object(LilbeeApp, "set_timer", side_effect=lambda _d, fn: timers.append(fn)),
        ):
            app.action_run_sync()
            start = laters[0]
            start(attempts=2)  # screen never becomes chat: re-switches and retries
            assert len(timers) == 1 and switches == ["Chat"]
            timers[0]()  # attempts=1: switches and schedules once more
            assert len(timers) == 2 and switches == ["Chat", "Chat"]
            timers[1]()  # attempts=0: gives up without scheduling
            assert len(timers) == 2
        chat.run_sync.assert_not_called()

    def test_run_sync_retry_stops_when_the_app_is_tearing_down(self) -> None:
        """A pending retry firing after the screens are gone must do nothing."""
        from lilbee.cli.tui.app import LilbeeApp

        app = LilbeeApp.__new__(LilbeeApp)
        chat = mock.MagicMock()
        laters: list = []
        with (
            mock.patch.object(LilbeeApp, "screen_stack", new=mock.PropertyMock(return_value=[])),
            mock.patch.object(LilbeeApp, "screen", new=mock.PropertyMock(return_value=object())),
            mock.patch.object(LilbeeApp, "get_screen", return_value=chat),
            mock.patch.object(LilbeeApp, "switch_view") as switch,
            mock.patch.object(LilbeeApp, "call_later", side_effect=lambda fn: laters.append(fn)),
            mock.patch.object(LilbeeApp, "set_timer") as timer,
        ):
            app.action_run_sync()
            laters[0]()  # fires with an empty stack: returns immediately
        switch.assert_not_called()
        timer.assert_not_called()
        chat.run_sync.assert_not_called()


def _is_one_action_two_ways(first: str, second: str) -> bool:
    """True when two binding actions are the same action pressed both ways.

    Two legitimate shapes: the same action with opposite arguments
    (``cycle_pane(-1)`` / ``cycle_pane(1)``) and sibling actions differing only
    by a direction word (``nav_prev`` / ``nav_next``). Longest tokens first so
    ``focus_previous`` is not mangled by the ``prev`` rule.
    """
    base_first, _, arg_first = first.partition("(")
    base_second, _, arg_second = second.partition("(")
    if base_first == base_second:
        return arg_first != arg_second
    for low, high in (
        ("previous", "next"),
        ("prev", "next"),
        ("backward", "forward"),
        ("up", "down"),
        ("left", "right"),
        ("first", "last"),
    ):
        if base_first.replace(low, high) == base_second:
            return True
        if base_second.replace(low, high) == base_first:
            return True
    return False


def test_no_shared_footer_label_covers_more_than_one_action() -> None:
    """Every screen: a shared label may only cover one action pressed both ways.

    The rendered walk in test_tui_navigation covers the seven views; this one is
    static and covers every screen and widget that declares BINDINGS, including
    the ones reachable only by command (wiki, memories, draft review). Those
    three each had a group label naming none of its keys ("Pages" over Drafts /
    Wikify / Wipe, "Review" over Accept / Reject), which is the shape that made
    the app row unreadable.

    Counting members is not enough: Accept / Reject is a two-member group too,
    and an earlier version of this test passed with it restored. The actions
    themselves have to prove they are one action in two directions.

    A group whose members are all hidden never renders, so only shown members
    count.
    """
    import importlib
    import pkgutil

    import lilbee.cli.tui.screens as screens_pkg
    import lilbee.cli.tui.widgets as widgets_pkg
    from lilbee.cli.tui.app import LilbeeApp

    holders: list[type] = [LilbeeApp]
    for pkg in (screens_pkg, widgets_pkg):
        for found in pkgutil.iter_modules(pkg.__path__):
            module = importlib.import_module(f"{pkg.__name__}.{found.name}")
            for obj in vars(module).values():
                if (
                    isinstance(obj, type)
                    and obj.__module__ == module.__name__
                    and getattr(obj, "BINDINGS", None)
                ):
                    holders.append(obj)
    assert len(holders) > 10, f"only found {len(holders)} binding holders; the walk is broken"

    for holder in holders:
        shown = [b for b in holder.BINDINGS if isinstance(b, Binding) and b.show]
        for binding in shown:
            assert binding.description.strip(), (
                f"{holder.__name__}: {binding.key} is in the footer with no label"
            )
        grouped: dict[str, list[Binding]] = {}
        for binding in shown:
            if binding.group is not None:
                grouped.setdefault(binding.group.description, []).append(binding)
        for label, members in grouped.items():
            assert len(members) == 2, (
                f"{holder.__name__}: {len(members)} keys share the label {label!r}; only a "
                f"two-key pair of one action may share a label"
            )
            assert _is_one_action_two_ways(members[0].action, members[1].action), (
                f"{holder.__name__}: {label!r} covers {members[0].action} and "
                f"{members[1].action}, which are different actions, so the label names "
                f"neither key"
            )


@pytest.mark.parametrize(
    ("first", "second", "one_action"),
    [
        pytest.param("cycle_pane(-1)", "cycle_pane(1)", True, id="opposite-arguments"),
        pytest.param("nav_prev", "nav_next", True, id="prev-next-siblings"),
        pytest.param("app.focus_previous", "app.focus_next", True, id="previous-not-mangled"),
        pytest.param("cycle_pane(1)", "cycle_pane(1)", False, id="same-key-twice"),
        pytest.param("accept", "reject", False, id="opposite-outcomes-not-directions"),
        pytest.param("delete", "toggle_shared", False, id="unrelated"),
        pytest.param("reset_focused", "reset_all", False, id="same-prefix-different-scope"),
    ],
)
def test_is_one_action_two_ways(first: str, second: str, one_action: bool) -> None:
    """The predicate the footer-label rule leans on, tested in both directions.

    ``test_no_shared_footer_label_covers_more_than_one_action`` is only as good
    as this helper: if it answered True for accept / reject, the rule it enforces
    would be vacuous, which is exactly how the first version of that test passed
    with Accept / Reject regrouped.
    """
    assert _is_one_action_two_ways(first, second) is one_action
    assert _is_one_action_two_ways(second, first) is one_action, "must be symmetric"


_SCAN_PARTLY_READ = PartialFile("scan.pdf", [FailedPage.ocr(3, recovered=False)])
_PARTLY_READ_SYNC = SyncResult(
    added=["scan.pdf"],
    partial=[_SCAN_PARTLY_READ],
    failed=["bad.pdf"],
    reasons={"bad.pdf": "the file is encrypted"},
)


async def _tui_sync(
    result: SyncResult, *, retry: bool = False
) -> tuple[Task, dict[str, object], list[str]]:
    """Run one sync in the real app, started as the user starts it.

    Returns its task, the kwargs the sync got, and the text of each toast.
    """
    from lilbee.cli.tui.app import LilbeeApp

    seen: dict[str, object] = {}

    async def fake_sync(**kwargs: object) -> SyncResult:
        seen.update(kwargs)
        return result

    with (
        mock.patch("lilbee.data.ingest.detect_pending", return_value=0),
        mock.patch("lilbee.data.ingest.sync", side_effect=fake_sync),
    ):
        app = LilbeeApp()
        async with app.run_test() as pilot:
            await await_chat(app, pilot)
            if retry:
                app.action_run_sync(retry_skipped=True)
            else:
                await pilot.press("escape")
                await pilot.press("S")
            finished: list[Task] = []
            for _ in range(400):
                finished = [t for t in app.task_bar.queue.history if t.task_type == "sync"]
                if finished:
                    break
                await pilot.pause(delay=0.01)
            toasts = [notification.message for notification in app._notifications]
    assert finished, "the sync task did not finish"
    return finished[0], seen, toasts


class TestSyncTaskColour:
    @pytest.mark.asyncio
    async def test_failed_files_beside_indexed_ones_fail_the_sync_and_keep_the_report(
        self,
    ) -> None:
        task, seen, _ = await _tui_sync(_PARTLY_READ_SYNC)
        assert task.status is TaskStatus.FAILED
        assert task.detail == msg.SYNC_FAILED_FILES.format(files="bad.pdf")
        assert task.report is not None
        assert task.report.failed == {"bad.pdf": "the file is encrypted"}
        assert task.report.is_partial is True
        assert seen["retry_skipped"] is False

    @pytest.mark.asyncio
    async def test_failed_files_with_nothing_indexed_fail_the_sync_and_keep_the_report(
        self,
    ) -> None:
        nothing = SyncResult(failed=["bad.pdf"], reasons={"bad.pdf": "the file is encrypted"})
        task, _, _ = await _tui_sync(nothing)
        assert task.status is TaskStatus.FAILED
        assert task.detail == msg.SYNC_FAILED_FILES.format(files="bad.pdf")
        assert task.report is not None
        assert task.report.failed == {"bad.pdf": "the file is encrypted"}

    @pytest.mark.asyncio
    async def test_only_skipped_files_and_nothing_indexed_end_the_sync_done(self) -> None:
        skipped = SyncResult(skipped=["odd.bin"], reasons={"odd.bin": "unsupported format"})
        task, _, _ = await _tui_sync(skipped)
        assert task.status is TaskStatus.DONE
        assert task.report is not None
        assert task.report.skipped == {"odd.bin": "unsupported format"}

    @pytest.mark.asyncio
    async def test_a_partly_read_file_alone_ends_the_sync_partial(self) -> None:
        task, _, _ = await _tui_sync(SyncResult(added=["scan.pdf"], partial=[_SCAN_PARTLY_READ]))
        assert task.status is TaskStatus.PARTIAL
        assert task.report is not None
        assert task.report.partial == (_SCAN_PARTLY_READ,)
        assert (task.report.failed, task.report.skipped) == ({}, {})

    @pytest.mark.asyncio
    async def test_a_partly_read_file_that_was_read_again_ends_the_sync_partial(self) -> None:
        task, _, _ = await _tui_sync(SyncResult(updated=["scan.pdf"], partial=[_SCAN_PARTLY_READ]))
        assert task.status is TaskStatus.PARTIAL
        assert task.report is not None
        assert task.report.indexed == 1

    @pytest.mark.asyncio
    async def test_a_skipped_file_beside_a_relocated_one_ends_the_sync_partial(self) -> None:
        result = SyncResult(
            relocated=["moved.md"], skipped=["odd.bin"], reasons={"odd.bin": "unsupported format"}
        )
        task, _, _ = await _tui_sync(result)
        assert task.status is TaskStatus.PARTIAL
        assert task.report is not None
        assert task.report.indexed == 1

    @pytest.mark.asyncio
    async def test_a_skipped_file_beside_an_indexed_one_ends_the_sync_partial(self) -> None:
        result = SyncResult(
            added=["a.md"], skipped=["odd.bin"], reasons={"odd.bin": "unsupported format"}
        )
        task, _, _ = await _tui_sync(result)
        assert task.status is TaskStatus.PARTIAL
        assert task.report is not None
        assert task.report.skipped == {"odd.bin": "unsupported format"}
        assert (task.report.partial, task.report.failed) == ((), {})

    @pytest.mark.asyncio
    async def test_a_sync_with_partly_read_files_says_so_in_a_toast(self) -> None:
        result = SyncResult(added=["scan.pdf"], partial=[_SCAN_PARTLY_READ])
        _, _, toasts = await _tui_sync(result)
        assert msg.SYNC_PARTLY_READ.format(count=1) in toasts

    @pytest.mark.asyncio
    async def test_a_clean_sync_shows_no_partly_read_toast(self) -> None:
        _, _, toasts = await _tui_sync(SyncResult(added=["a.md"]))
        assert msg.SYNC_PARTLY_READ.format(count=0) not in toasts

    @pytest.mark.asyncio
    async def test_a_clean_sync_ends_done_with_no_report(self) -> None:
        task, _, _ = await _tui_sync(SyncResult(added=["a.md"]))
        assert (task.status, task.report) == (TaskStatus.DONE, None)

    @pytest.mark.asyncio
    async def test_a_retry_started_from_the_app_reaches_the_sync(self) -> None:
        task, seen, _ = await _tui_sync(SyncResult(), retry=True)
        assert task.status is TaskStatus.DONE
        assert seen["retry_skipped"] is True
