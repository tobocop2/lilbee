"""The TUI's UI thread never waits on the engine, a model listing or a manifest read."""

from __future__ import annotations

import asyncio
import threading
import time
from unittest import mock

from textual.app import ComposeResult

from lilbee.app.services import set_services
from lilbee.cli.tui.widgets.model_bar import (
    ChatModePill,
    ChatModeToggle,
    ModelBar,
    ModelPickerButton,
)
from lilbee.cli.tui.widgets.task_bar import TaskBar
from lilbee.cli.tui.widgets.task_bar_controller import TaskBarController
from lilbee.core.config import cfg
from lilbee.providers.warm_progress import WarmPhase, WarmProgress
from tests._async_wait import comes, wait_until
from tests._lilbee_app_test_host import LilbeeAppHost

HELD_ENGINE_TIMEOUT_S = 5.0
UI_BUDGET_S = 1.0  # a held reply costs the full HELD_ENGINE_TIMEOUT_S when the UI thread waits


class _TaskBarApp(LilbeeAppHost):
    def __init__(self) -> None:
        super().__init__()
        self.task_bar = TaskBarController(self)

    def compose(self) -> ComposeResult:
        yield TaskBar(id="task-bar")


class _BarApp(LilbeeAppHost):
    CSS = ""

    def compose(self) -> ComposeResult:
        yield ModelBar(id="bar-host")


class _Engine:
    """A readiness probe that holds until released and records the threads that call it."""

    def __init__(self, *, ready: bool = False) -> None:
        self.release = threading.Event()
        self.ready = ready
        self.callers: list[int] = []

    def role_ready(self, _role: object) -> bool:
        self.callers.append(threading.get_ident())
        self.release.wait(HELD_ENGINE_TIMEOUT_S)
        return self.ready


def _warming_services(engine: _Engine) -> mock.MagicMock:
    services = mock.MagicMock()
    services.provider.warm_progress.return_value = WarmProgress(phase=WarmPhase.LOADING_ENGINE)
    services.provider.role_ready.side_effect = engine.role_ready
    return services


async def test_task_bar_tick_returns_while_the_engine_holds_its_reply() -> None:
    """A held engine reply costs the UI thread nothing: the tick reads the cached answer."""
    engine = _Engine()
    set_services(_warming_services(engine))
    app = _TaskBarApp()
    try:
        async with app.run_test(size=(100, 20)) as pilot:
            bar = app.query_one(TaskBar)
            started = time.monotonic()
            for _ in range(3):
                bar._tick()
            elapsed = time.monotonic() - started
            await wait_until(pilot, lambda: bool(engine.callers))
            engine.release.set()
            assert elapsed < UI_BUDGET_S
    finally:
        engine.release.set()
        set_services(None)


async def test_task_bar_probes_the_engine_on_a_worker_one_at_a_time() -> None:
    """The probe runs off the UI thread, and a tick does not start a second while one is held."""
    engine = _Engine()
    set_services(_warming_services(engine))
    app = _TaskBarApp()
    try:
        async with app.run_test(size=(100, 20)) as pilot:
            bar = app.query_one(TaskBar)
            for _ in range(5):
                bar._tick()
                await pilot.pause()
            await wait_until(pilot, lambda: bool(engine.callers))
            assert engine.callers == [engine.callers[0]]
            assert engine.callers[0] != threading.get_ident()
            engine.release.set()
    finally:
        engine.release.set()
        set_services(None)


async def test_task_bar_drops_the_warm_line_once_the_engine_answers_ready() -> None:
    engine = _Engine(ready=True)
    engine.release.set()
    set_services(_warming_services(engine))
    app = _TaskBarApp()
    try:
        async with app.run_test(size=(100, 20)) as pilot:
            bar = app.query_one(TaskBar)
            await wait_until(pilot, lambda: bar._engine_ready)
            assert bar._engine_ready is True
            assert bar._warm_line() is None
    finally:
        set_services(None)


async def test_task_bar_forgets_a_ready_answer_when_the_warm_ends() -> None:
    """A new warm after a finished one shows its line again, not the old ready answer."""
    engine = _Engine(ready=True)
    engine.release.set()
    services = _warming_services(engine)
    set_services(services)
    app = _TaskBarApp()
    try:
        async with app.run_test(size=(100, 20)) as pilot:
            bar = app.query_one(TaskBar)
            bar._warm_line()
            await wait_until(pilot, lambda: bar._engine_ready)
            services.provider.warm_progress.return_value = None
            assert bar._warm_line() is None
            assert bar._engine_ready is False
    finally:
        set_services(None)


async def test_task_bar_probe_failure_clears_the_in_flight_flag() -> None:
    """A probe that raises must not stop later ticks from probing again."""
    services = mock.MagicMock()
    services.provider.warm_progress.return_value = WarmProgress(phase=WarmPhase.LOADING_ENGINE)
    services.provider.role_ready.side_effect = RuntimeError("engine gone")
    set_services(services)
    app = _TaskBarApp()
    try:
        async with app.run_test(size=(100, 20)) as pilot:
            bar = app.query_one(TaskBar)
            bar._warm_line()
            await wait_until(pilot, lambda: not bar._engine_probing)
            assert bar._engine_probing is False
            assert bar._engine_ready is False
    finally:
        set_services(None)


async def test_mode_toggle_lists_models_on_a_worker(monkeypatch) -> None:
    """The embedding readiness check can list models over the network; it runs off the UI thread."""
    callers: list[int] = []
    release = threading.Event()

    def held_listing(_model: str, _provider: object) -> bool:
        callers.append(threading.get_ident())
        release.wait(HELD_ENGINE_TIMEOUT_S)
        return True

    monkeypatch.setattr(cfg, "embedding_model", "ollama/nomic-embed-text:latest")
    monkeypatch.setattr("lilbee.cli.tui.widgets.model_bar.peek_services", mock.MagicMock)
    monkeypatch.setattr("lilbee.cli.tui.widgets.model_bar.is_model_available", held_listing)
    app = _BarApp()
    try:
        async with app.run_test(size=(120, 40)) as pilot:
            toggle = app.query_one(ChatModeToggle)
            started = time.monotonic()
            toggle.refresh_state()
            assert time.monotonic() - started < UI_BUDGET_S
            await wait_until(pilot, lambda: bool(callers))
            assert callers[0] != threading.get_ident()
            assert "-disabled" not in toggle.classes  # no verdict yet: not painted "not ready"
            with mock.patch.object(app, "notify") as notify:
                assert toggle.set_mode("search") is False
            notify.assert_not_called()
            release.set()
            await wait_until(pilot, lambda: toggle._search_ready is True)
            search = toggle.query_one("#chat-mode-search", ChatModePill)
            assert "-disabled" not in search.classes
    finally:
        release.set()


async def test_model_picker_reads_the_manifest_on_a_worker(monkeypatch) -> None:
    """The not-installed flag comes from a registry read that runs off the UI thread."""
    callers: list[int] = []

    def manifest_read(_ref: str) -> bool:
        callers.append(threading.get_ident())
        return False

    monkeypatch.setattr(cfg, "chat_model", "org/Ghost-GGUF/ghost-Q4_K_M.gguf")
    monkeypatch.setattr("lilbee.cli.tui.widgets.model_bar.is_model_installed", manifest_read)
    app = _BarApp()
    async with app.run_test(size=(120, 40)) as pilot:
        button = app.query_one("#model-pick-chat")
        await wait_until(pilot, lambda: button.has_class("-missing"))
        assert button.has_class("-missing")
        assert callers
        assert threading.get_ident() not in callers


async def test_model_picker_keeps_only_the_newest_manifest_read(monkeypatch) -> None:
    """A repaint cancels the read still in flight, so its older answer is dropped."""
    gate = threading.Event()
    reads: list[int] = []
    finished: list[int] = []

    chat_ref = "org/Ghost-GGUF/ghost-Q4_K_M.gguf"

    def manifest_read(ref: str) -> bool:
        if ref != chat_ref:
            return True  # the other pickers of the bar read too; only the chat ref is counted
        index = len(reads)
        reads.append(index)
        if index == 0:
            gate.wait(HELD_ENGINE_TIMEOUT_S)
        finished.append(index)
        return index == 0  # only the first, cancelled read says "installed"

    monkeypatch.setattr(cfg, "chat_model", chat_ref)
    monkeypatch.setattr("lilbee.cli.tui.widgets.model_bar.is_model_installed", manifest_read)
    app = _BarApp()
    try:
        async with app.run_test(size=(120, 40)) as pilot:
            button = app.query_one("#model-pick-chat")
            await wait_until(pilot, lambda: bool(reads))
            button.repaint()
            await wait_until(pilot, lambda: button.has_class("-missing"))
            gate.set()
            await wait_until(pilot, lambda: 0 in finished)  # the stale read has answered
            await wait_until(
                pilot,
                lambda: all(w.is_finished for w in app.workers if w.name == "_probe_installed"),
            )
            assert len(reads) >= 2  # the repaint started a newer read
            assert button.has_class("-missing")
    finally:
        gate.set()


async def test_mode_toggle_drops_the_answer_of_a_probe_a_newer_one_replaced(monkeypatch) -> None:
    """A repaint cancels the readiness probe in flight, so its older answer never lands."""
    gate = threading.Event()
    stale_returned = threading.Event()
    calls: list[int] = []

    def listing(_toggle: ChatModeToggle) -> bool:
        index = len(calls)
        calls.append(index)
        if index == 0:
            gate.wait(HELD_ENGINE_TIMEOUT_S)
            stale_returned.set()
            return True  # only the first, replaced probe says "ready"
        return False

    monkeypatch.setattr(ChatModeToggle, "_embedding_ready", listing)
    app = _BarApp()
    try:
        async with app.run_test(size=(120, 40)) as pilot:
            toggle = app.query_one(ChatModeToggle)
            await wait_until(pilot, lambda: bool(calls))
            toggle.refresh_state()
            await wait_until(pilot, lambda: toggle._search_ready is False)
            gate.set()
            await wait_until(pilot, stale_returned.is_set)
            assert not await comes(pilot, lambda: toggle._search_ready is True)
            assert toggle._search_ready is False
    finally:
        gate.set()


async def test_mode_toggle_applies_no_answer_read_before_a_newer_check(monkeypatch) -> None:
    """A probe that has its answer, and not yet delivered it, loses to a newer check."""
    gate = threading.Event()
    posted = threading.Event()
    readers: list[int] = []
    calls: list[int] = []
    applied: list[bool] = []
    apply = ChatModeToggle._apply_search_ready

    def listing(_toggle: ChatModeToggle) -> bool:
        index = len(calls)
        calls.append(index)
        if index == 0:
            readers.append(threading.get_ident())
            gate.wait(HELD_ENGINE_TIMEOUT_S)
            return True  # only the first, replaced probe says "ready"
        return False

    def record(toggle: ChatModeToggle, ready: bool) -> None:
        applied.append(ready)
        apply(toggle, ready)

    monkeypatch.setattr(ChatModeToggle, "_embedding_ready", listing)
    monkeypatch.setattr(ChatModeToggle, "_apply_search_ready", record)
    app = _BarApp()
    try:
        async with app.run_test(size=(120, 40)) as pilot:
            toggle = app.query_one(ChatModeToggle)
            await wait_until(pilot, lambda: bool(readers))
            loop = asyncio.get_running_loop()
            post = loop.call_soon_threadsafe

            def record_post(*args, **kwargs) -> asyncio.Handle:
                handle = post(*args, **kwargs)
                if threading.get_ident() == readers[0]:
                    posted.set()
                return handle

            monkeypatch.setattr(loop, "call_soon_threadsafe", record_post)
            gate.set()
            # Block the event loop until the read posts its answer, so nothing takes it yet.
            assert posted.wait(HELD_ENGINE_TIMEOUT_S)
            toggle.refresh_state()
            assert await wait_until(pilot, lambda: bool(applied) and applied[-1] is False)
            assert True not in applied
    finally:
        gate.set()


def test_mode_toggle_starts_no_probe_before_its_pills_exist() -> None:
    """A refresh on a toggle that has not composed yet starts no worker."""
    toggle = ChatModeToggle()
    with mock.patch.object(ChatModeToggle, "_probe_search_ready") as probe:
        toggle._refresh()
    probe.assert_not_called()


async def test_model_picker_drops_a_manifest_answer_for_a_replaced_ref(monkeypatch) -> None:
    """A slow answer for the model the user already swapped away must not paint over the new one."""
    monkeypatch.setattr(cfg, "chat_model", "org/Old-GGUF/old-Q4_K_M.gguf")
    monkeypatch.setattr("lilbee.cli.tui.widgets.model_bar.is_model_installed", lambda _ref: True)
    app = _BarApp()
    async with app.run_test(size=(120, 40)) as pilot:
        button = app.query_one("#model-pick-chat")
        await pilot.pause()
        monkeypatch.setattr(cfg, "chat_model", "org/New-GGUF/new-Q4_K_M.gguf")
        button._apply_installed("org/Old-GGUF/old-Q4_K_M.gguf", False)
        assert not button.has_class("-missing")


def _record_threads(monkeypatch, cls: type, name: str) -> list[int]:
    """Wrap *cls.name* so that each call records the thread it runs on."""
    original = getattr(cls, name)
    threads: list[int] = []

    def recording(self, *args):
        threads.append(threading.get_ident())
        return original(self, *args)

    monkeypatch.setattr(cls, name, recording)
    return threads


def _no_worker_running(app, name: str) -> bool:
    return not any(w.is_running for w in app.workers if w.name == name)


async def test_task_bar_applies_the_probe_answer_on_the_ui_thread(monkeypatch) -> None:
    """The worker hands its answer to the UI thread; it never touches the widget itself."""
    threads = _record_threads(monkeypatch, TaskBar, "_apply_engine_probe")
    engine = _Engine(ready=True)
    engine.release.set()
    set_services(_warming_services(engine))
    app = _TaskBarApp()
    try:
        async with app.run_test(size=(100, 20)) as pilot:
            app.query_one(TaskBar)._warm_line()
            await wait_until(pilot, lambda: bool(threads))
            assert threads == [threading.get_ident()]
    finally:
        set_services(None)


async def test_model_picker_applies_the_manifest_answer_on_the_ui_thread(monkeypatch) -> None:
    threads = _record_threads(monkeypatch, ModelPickerButton, "_apply_installed")
    monkeypatch.setattr(cfg, "chat_model", "org/Ghost-GGUF/ghost-Q4_K_M.gguf")
    monkeypatch.setattr("lilbee.cli.tui.widgets.model_bar.is_model_installed", lambda _ref: True)
    app = _BarApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await wait_until(pilot, lambda: bool(threads))
        assert set(threads) == {threading.get_ident()}


async def test_mode_toggle_applies_the_readiness_answer_on_the_ui_thread(monkeypatch) -> None:
    threads = _record_threads(monkeypatch, ChatModeToggle, "_apply_search_ready")
    monkeypatch.setattr(ChatModeToggle, "_embedding_ready", lambda _self: True)
    app = _BarApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await wait_until(pilot, lambda: bool(threads))
        assert set(threads) == {threading.get_ident()}


async def test_model_picker_probe_failure_does_not_end_the_app(monkeypatch) -> None:
    """A manifest read that raises is the worker's error, not the app's."""
    raised = threading.Event()

    def failing_read(_ref: str) -> bool:
        raised.set()
        raise OSError("registry unreadable")

    monkeypatch.setattr(cfg, "chat_model", "org/Ghost-GGUF/ghost-Q4_K_M.gguf")
    monkeypatch.setattr("lilbee.cli.tui.widgets.model_bar.is_model_installed", failing_read)
    app = _BarApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await wait_until(pilot, raised.is_set)
        await wait_until(pilot, lambda: _no_worker_running(app, "_probe_installed"))
        assert raised.is_set()
        assert app._exception is None


async def test_mode_toggle_probe_failure_does_not_end_the_app(monkeypatch) -> None:
    raised = threading.Event()

    def failing_listing(_self) -> bool:
        raised.set()
        raise OSError("provider unreachable")

    monkeypatch.setattr(ChatModeToggle, "_embedding_ready", failing_listing)
    app = _BarApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await wait_until(pilot, raised.is_set)
        await wait_until(pilot, lambda: _no_worker_running(app, "_probe_search_ready"))
        assert raised.is_set()
        assert app._exception is None


async def test_model_picker_drops_the_answer_of_a_read_a_newer_one_replaced(monkeypatch) -> None:
    """A repaint cancels the manifest read in flight, so its older answer is never applied."""
    chat_ref = "org/Ghost-GGUF/ghost-Q4_K_M.gguf"
    gate = threading.Event()
    stale_returned = threading.Event()
    reads: list[int] = []
    applied: list[tuple[str, bool]] = []

    def manifest_read(ref: str) -> bool:
        if ref != chat_ref:
            return True
        index = len(reads)
        reads.append(index)
        if index == 0:
            gate.wait(HELD_ENGINE_TIMEOUT_S)
            stale_returned.set()
            return True  # only the first, replaced read says "installed"
        return False

    original = ModelPickerButton._apply_installed

    def recording(self, ref: str, installed: bool) -> None:
        applied.append((ref, installed))
        original(self, ref, installed)

    monkeypatch.setattr(cfg, "chat_model", chat_ref)
    monkeypatch.setattr("lilbee.cli.tui.widgets.model_bar.is_model_installed", manifest_read)
    monkeypatch.setattr(ModelPickerButton, "_apply_installed", recording)
    app = _BarApp()
    try:
        async with app.run_test(size=(120, 40)) as pilot:
            await wait_until(pilot, lambda: bool(reads))
            app.query_one("#model-pick-chat").repaint()
            await wait_until(pilot, lambda: (chat_ref, False) in applied)
            gate.set()
            await wait_until(pilot, stale_returned.is_set)
            assert not await comes(pilot, lambda: (chat_ref, True) in applied)
    finally:
        gate.set()


async def test_model_picker_keeps_the_missing_flag_while_it_reads_the_same_model_again(
    monkeypatch,
) -> None:
    """A repaint of the same model does not flash the 'not installed' pill off while it re-reads."""
    monkeypatch.setattr(cfg, "chat_model", "org/Ghost-GGUF/ghost-Q4_K_M.gguf")
    monkeypatch.setattr("lilbee.cli.tui.widgets.model_bar.is_model_installed", lambda _ref: False)
    app = _BarApp()
    async with app.run_test(size=(120, 40)) as pilot:
        button = app.query_one("#model-pick-chat")
        await wait_until(pilot, lambda: button.has_class("-missing"))
        button.repaint()
        assert button.has_class("-missing")


async def test_model_picker_forgets_the_missing_flag_when_the_model_changes(monkeypatch) -> None:
    """The flag of the old model never labels the new model while its manifest read is pending."""
    monkeypatch.setattr(cfg, "chat_model", "org/Old-GGUF/old-Q4_K_M.gguf")
    monkeypatch.setattr("lilbee.cli.tui.widgets.model_bar.is_model_installed", lambda _ref: False)
    app = _BarApp()
    async with app.run_test(size=(120, 40)) as pilot:
        button = app.query_one("#model-pick-chat")
        await wait_until(pilot, lambda: button.has_class("-missing"))
        monkeypatch.setattr(cfg, "chat_model", "org/New-GGUF/new-Q4_K_M.gguf")
        button.repaint()
        assert not button.has_class("-missing")


def test_a_new_model_picker_offers_no_options_and_reads_as_installed() -> None:
    """Before any option pool or manifest answer, the pill is empty-pooled and not 'missing'."""
    button = ModelPickerButton(scope="chat", button_id="solo-picker")
    assert button._options == []
    assert button._missing is False
