"""A prompt sent before the engine is ready waits inside its bubble, input stays live."""

from __future__ import annotations

import asyncio
import itertools
import threading
import time
from typing import Any
from unittest import mock

import pytest
from textual.app import ComposeResult
from textual.pilot import Pilot

from conftest import TEST_EMBED_REF, TEST_LOCAL_REF, make_mock_services
from lilbee.app.placement import LowMemoryRole
from lilbee.app.services import set_services
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.chat import _engine_status_text, _Turn
from lilbee.cli.tui.widgets.chat_input import ChatInput
from lilbee.core.config import cfg
from lilbee.core.remedy import engine_command
from lilbee.providers.roles import WorkerRole
from lilbee.providers.warm_progress import ModelAdvice, WarmPhase, WarmProgress
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests._toasts import posted_toasts


def _turn(widget: mock.MagicMock) -> _Turn:
    return _Turn("q", widget, 0, None, "both")


class _ChatHost(LilbeeAppHost):
    def __init__(self) -> None:
        super().__init__()
        from lilbee.cli.tui.widgets.task_bar_controller import TaskBarController

        self.task_bar = TaskBarController(self)

    def compose(self) -> ComposeResult:
        yield from ()

    def on_mount(self) -> None:
        from lilbee.cli.tui.screens.chat import ChatScreen

        self.push_screen(ChatScreen())


@pytest.fixture
def _warming_services():
    """Mock services whose chat role is mid-warm (not ready)."""
    cfg.chat_model = TEST_LOCAL_REF
    cfg.embedding_model = TEST_EMBED_REF
    cfg.lancedb_dir.mkdir(parents=True, exist_ok=True)
    services = make_mock_services()
    services.provider.role_ready.return_value = False
    services.provider.warm_progress.return_value = WarmProgress(phase=WarmPhase.READING_WEIGHTS)
    set_services(services)
    with (
        mock.patch("lilbee.cli.tui.app.chat_ready", return_value=True),
        mock.patch("lilbee.cli.tui.app.embedding_ready", return_value=True),
        mock.patch("lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready", return_value=True),
    ):
        yield services


async def test_input_stays_live_and_submits_while_warming(_warming_services):
    """A cold engine no longer locks the input; the prompt goes through."""
    app = _ChatHost()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        assert screen._chat_input.disabled is False
        with mock.patch.object(screen, "notify") as notify:
            rejected = screen._reject_submit_when_busy()
        assert rejected is False
        notify.assert_not_called()


async def test_not_installed_model_does_not_trap_input(_warming_services):
    # No warm in flight (model not installed): input must stay usable, not locked.
    _warming_services.provider.role_ready.return_value = False
    _warming_services.provider.warm_progress.return_value = None
    app = _ChatHost()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        assert screen._chat_input.disabled is False
        assert app.screen.query_one("#chat-input", ChatInput) is screen._chat_input


async def test_await_engine_returns_at_once_when_ready(_warming_services):
    """A ready engine costs the stream worker nothing."""
    _warming_services.provider.role_ready.return_value = True
    app = _ChatHost()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        widget = mock.MagicMock()
        with mock.patch("lilbee.app.placement.wait_chat_ready") as waited:
            assert await asyncio.to_thread(screen._await_chat_engine, _turn(widget)) is True
        waited.assert_not_called()
        widget.set_thinking_status.assert_not_called()
        _warming_services.provider.warm_up_pool.assert_not_called()


async def test_await_engine_kicks_a_rewarm_when_not_ready(_warming_services):
    """A prompt into a dead engine restarts the warm instead of bouncing.

    warm_up_pool is idempotent, so this is a no-op while a healthy warm is in
    flight and a fresh engine start after a failed boot warm-up.
    """
    app = _ChatHost()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        widget = mock.MagicMock()
        with (
            mock.patch("lilbee.app.placement.chat_engine_ready", return_value=False),
            mock.patch("lilbee.app.placement.wait_chat_ready", return_value=True),
        ):
            assert await asyncio.to_thread(screen._await_chat_engine, _turn(widget)) is True
        _warming_services.provider.warm_up_pool.assert_called_once_with()


async def test_await_engine_paints_progress_then_proceeds(_warming_services):
    """The load's snapshots land in the bubble's thinking row, then clear."""
    app = _ChatHost()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        widget = mock.MagicMock()
        snapshot = WarmProgress(
            phase=WarmPhase.READING_WEIGHTS, bytes_done=1, bytes_total=4, model_ref="a/b/c.gguf"
        )

        def _wait(*, on_progress, should_abort):
            assert should_abort() is False
            on_progress(snapshot)
            return True

        with (
            mock.patch("lilbee.app.placement.chat_engine_ready", return_value=False),
            mock.patch("lilbee.app.placement.wait_chat_ready", side_effect=_wait),
        ):
            assert await asyncio.to_thread(screen._await_chat_engine, _turn(widget)) is True
        painted = [c.args[0] for c in widget.set_thinking_status.call_args_list]
        assert painted[0] == msg.ENGINE_WARMING  # labelled before the first snapshot
        assert _engine_status_text(snapshot) in painted
        assert painted[-1] == ""  # the status clears once the engine is ready


_SIZE_NOTICE = "The size of the chat model a/b is unknown, so 8.0 GiB is reserved for it."


@pytest.mark.parametrize("size", [(80, 24), (160, 50)])
async def test_a_chat_model_of_unknown_size_toasts_a_warning_when_it_is_ready(
    _warming_services, size
):
    """The first cold prompt toasts the unknown-size sentence once the engine serves."""
    from textual.widgets._toast import Toast

    app = _ChatHost()
    async with app.run_test(size=size, notifications=True) as pilot:
        await pilot.pause()
        screen = app.screen
        with (
            mock.patch("lilbee.app.placement.chat_engine_ready", return_value=False),
            mock.patch("lilbee.app.placement.wait_chat_ready", return_value=True),
            mock.patch(
                "lilbee.app.placement.size_unknown_notices", return_value=[_SIZE_NOTICE]
            ) as notices,
        ):
            assert await asyncio.to_thread(screen._await_chat_engine, _turn(mock.MagicMock()))
        notices.assert_called_once_with(WorkerRole.CHAT)

        def _shown() -> str:
            return " ".join(
                " ".join(toast.render().plain.split()) for toast in app.screen.query(Toast)
            )

        await wait_until(pilot, lambda: _SIZE_NOTICE in _shown())
        assert _SIZE_NOTICE in _shown()
        warnings = [n for n in posted_toasts() if n.severity == "warning"]
        assert [n.message for n in warnings] == [_SIZE_NOTICE]


async def test_a_chat_model_of_known_size_toasts_nothing_when_it_is_ready(_warming_services):
    app = _ChatHost()
    async with app.run_test(size=(80, 24), notifications=True) as pilot:
        await pilot.pause()
        screen = app.screen
        with (
            mock.patch("lilbee.app.placement.chat_engine_ready", return_value=False),
            mock.patch("lilbee.app.placement.wait_chat_ready", return_value=True),
            mock.patch("lilbee.app.placement.size_unknown_notices", return_value=[]),
        ):
            assert await asyncio.to_thread(screen._await_chat_engine, _turn(mock.MagicMock()))
        await pilot.pause()
        assert [n for n in posted_toasts() if n.severity == "warning"] == []


_LOW_NOTICE = "Running the rerank model a/b brings this plan to 24.0 GiB in system memory."


def _short(notice: str = _LOW_NOTICE, free_gib: int = 18) -> LowMemoryRole:
    return LowMemoryRole(WorkerRole.RERANK, "a/b", 24 << 30, free_gib << 30, notice)


def _warning_toasts() -> list[str]:
    return [n.message for n in posted_toasts() if n.severity == "warning"]


async def _end_load_after_the_warning(
    pilot: Pilot, engine_wait: asyncio.Task[Any], loaded: threading.Event
) -> Any:
    """Hold the load open until the warning shows, then end it; return what the wait gave."""

    def _broke() -> bool:
        return engine_wait.done() and engine_wait.exception() is not None

    try:
        await wait_until(pilot, lambda: _LOW_NOTICE in _warning_toasts() or _broke(), timeout=30.0)
        shown = [n.message for n in posted_toasts()]
    finally:
        loaded.set()
    result = await engine_wait
    await pilot.pause()
    assert _LOW_NOTICE in shown, (
        f"no free-memory warning before the load ended; toasts until then: {shown}, "
        f"toasts now: {[n.message for n in posted_toasts()]}"
    )
    return result


@pytest.fixture
def _no_wait_at_mount(monkeypatch):
    """Keep the screen from starting its own engine wait at mount, which also toasts."""
    monkeypatch.setattr("lilbee.app.placement.chat_warm_in_flight", lambda: False)


async def test_a_chat_model_past_the_free_memory_toasts_once_during_the_wait(
    _warming_services, _no_wait_at_mount
):
    """The toast is posted while the model loads, and only once."""
    app = _ChatHost()
    async with app.run_test(size=(80, 24), notifications=True) as pilot:
        await pilot.pause()
        screen = app.screen
        loaded = threading.Event()

        def _wait(*, on_progress, **_kwargs):
            on_progress(WarmProgress(phase=WarmPhase.LOADING_ENGINE))
            return loaded.wait()

        with (
            mock.patch("lilbee.app.placement.chat_engine_ready", return_value=False),
            mock.patch("lilbee.app.placement.wait_chat_ready", side_effect=_wait),
            mock.patch("lilbee.app.placement.size_unknown_notices", return_value=[]),
            mock.patch(
                "lilbee.app.placement.low_memory_roles",
                side_effect=itertools.cycle([(_short(),), (_short(f"{_LOW_NOTICE} Again.", 17),)]),
            ),
        ):
            first = asyncio.create_task(
                asyncio.to_thread(screen._await_chat_engine, _turn(mock.MagicMock()))
            )
            assert await _end_load_after_the_warning(pilot, first, loaded)
            assert await asyncio.to_thread(screen._await_chat_engine, _turn(mock.MagicMock()))
        await pilot.pause()
        assert _warning_toasts() == [_LOW_NOTICE]


@pytest.mark.parametrize("says_progress", [True, False])
@pytest.mark.parametrize(
    "path", ["_await_chat_engine", "_await_first_engine_load", "_reload_chat_model_worker"]
)
async def test_each_engine_wait_toasts_the_free_memory_warning(
    _warming_services, _no_wait_at_mount, path, says_progress
):
    """A wait toasts while the model loads, and after it when the load reported nothing."""
    app = _ChatHost()
    async with app.run_test(size=(80, 24), notifications=True) as pilot:
        await pilot.pause()
        screen = app.screen
        loaded = threading.Event()

        def _wait(*, on_progress, **_kwargs):
            if says_progress:
                on_progress(WarmProgress(phase=WarmPhase.LOADING_ENGINE))
                loaded.wait()
            return True

        with (
            mock.patch("lilbee.app.placement.chat_engine_ready", return_value=False),
            mock.patch("lilbee.app.placement.request_engine_warm"),
            mock.patch("lilbee.app.placement.wait_chat_ready", side_effect=_wait),
            mock.patch("lilbee.app.placement.size_unknown_notices", return_value=[]),
            mock.patch("lilbee.app.placement.low_memory_roles", return_value=(_short(),)),
        ):
            if path == "_await_chat_engine":
                turn = _turn(mock.MagicMock())
                wait = asyncio.create_task(asyncio.to_thread(screen._await_chat_engine, turn))
                assert await _end_load_after_the_warning(pilot, wait, loaded)
            else:
                wait = asyncio.create_task(getattr(screen, path)().wait())
                await _end_load_after_the_warning(pilot, wait, loaded)
        await pilot.pause()
        assert _warning_toasts() == [_LOW_NOTICE]


async def test_await_engine_cancelled_wait_stays_silent(_warming_services):
    """A stopped turn ends the wait without painting an error."""
    app = _ChatHost()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        widget = mock.MagicMock()
        turn = _turn(widget)
        turn.stop.set()
        with (
            mock.patch("lilbee.app.placement.chat_engine_ready", return_value=False),
            mock.patch("lilbee.app.placement.wait_chat_ready", return_value=False),
        ):
            assert await asyncio.to_thread(screen._await_chat_engine, turn) is False
        widget.append_content.assert_not_called()


@pytest.mark.parametrize(
    ("advice", "hint"),
    [
        (ModelAdvice.PICK, msg.ENGINE_FAILED_HINT),
        (ModelAdvice.SMALLER, msg.ENGINE_SMALLER_MODEL_HINT),
        (None, None),
    ],
    ids=["pick", "smaller", "no-model-change-helps"],
)
async def test_await_engine_failure_lands_in_the_bubble(_warming_services, advice, hint):
    """A failed load renders its reason, and a model hint only where a change can help."""
    _warming_services.provider.warm_progress.return_value = WarmProgress(
        phase=WarmPhase.ERROR, error="it broke", advice=advice
    )
    app = _ChatHost()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        widget = mock.MagicMock()
        with (
            mock.patch("lilbee.app.placement.chat_engine_ready", return_value=False),
            mock.patch("lilbee.app.placement.wait_chat_ready", return_value=False),
        ):
            assert await asyncio.to_thread(screen._await_chat_engine, _turn(widget)) is False
        failed = msg.ENGINE_LOAD_FAILED.format(error="it broke")
        expected = failed if hint is None else f"{failed}\n{hint}"
        widget.append_content.assert_called_once_with(expected)


async def test_await_engine_stall_reports_not_ready(_warming_services):
    """A wait that ends with no failure on record still explains itself."""
    _warming_services.provider.warm_progress.return_value = None
    app = _ChatHost()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        widget = mock.MagicMock()
        with (
            mock.patch("lilbee.app.placement.chat_engine_ready", return_value=False),
            mock.patch("lilbee.app.placement.wait_chat_ready", return_value=False),
        ):
            assert await asyncio.to_thread(screen._await_chat_engine, _turn(widget)) is False
        assert widget.append_content.call_args[0][0] == msg.ENGINE_NOT_READY


async def test_warm_tip_shows_once_and_only_when_warm_is_off(_warming_services, monkeypatch):
    """The keep-warm tip toasts on the first cold wait, never again, never when warm."""
    app = _ChatHost()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        monkeypatch.setattr(cfg, "keep_engine_warm", False)
        with mock.patch.object(screen, "notify") as notify:
            await asyncio.to_thread(screen._show_warm_tip_once)
            await asyncio.to_thread(screen._show_warm_tip_once)
        assert notify.call_count == 1
        assert notify.call_args[0][0] == msg.ENGINE_WARM_TIP

        screen._warm_tip_shown = False
        monkeypatch.setattr(cfg, "keep_engine_warm", True)
        with mock.patch.object(screen, "notify") as notify:
            await asyncio.to_thread(screen._show_warm_tip_once)
        notify.assert_not_called()


def test_engine_status_text_reports_bytes_or_phase():
    """Byte progress renders as a percentage; other phases fall back to the label."""
    reading = WarmProgress(
        phase=WarmPhase.READING_WEIGHTS, bytes_done=1, bytes_total=2, model_ref="a/b/c.gguf"
    )
    assert "50%" in _engine_status_text(reading)
    almost = _engine_status_text(WarmProgress(phase=WarmPhase.LOADING_ENGINE))
    assert almost == msg.ENGINE_ALMOST_READY
    no_bytes = WarmProgress(phase=WarmPhase.READING_WEIGHTS)
    assert _engine_status_text(no_bytes) == msg.ENGINE_WARMING
    starting = _engine_status_text(WarmProgress(phase=WarmPhase.STARTING))
    assert starting == msg.ENGINE_WARMING


async def test_await_engine_builds_services_when_none_exist(_warming_services):
    """A prompt right after a settings reset must rebuild the container rather
    than reporting a dead engine; readiness probes never build on their own."""
    app = _ChatHost()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        widget = mock.MagicMock()
        with (
            mock.patch("lilbee.cli.tui.screens.chat.get_services") as build,
            mock.patch("lilbee.app.placement.chat_engine_ready", return_value=True),
        ):
            assert await asyncio.to_thread(screen._await_chat_engine, _turn(widget)) is True
        build.assert_called_once()


def test_active_chat_warm_snapshot_never_probes_the_engine():
    """The task bar polls this every tick on the UI thread, so it reads the in-process
    snapshot only and never fires an HTTP readiness probe."""
    from lilbee.app.placement import active_chat_warm_snapshot
    from lilbee.providers.warm_progress import WarmPhase, WarmProgress

    services = mock.MagicMock()
    services.provider.warm_progress.return_value = WarmProgress(phase=WarmPhase.LOADING_ENGINE)
    set_services(services)
    try:
        snapshot = active_chat_warm_snapshot()
        assert snapshot is not None
        assert snapshot.phase is WarmPhase.LOADING_ENGINE
        services.provider.role_ready.assert_not_called()
    finally:
        set_services(None)


@pytest.mark.asyncio
async def test_chat_without_a_model_shows_the_empty_state() -> None:
    """No chat model leaves the input on for commands, and it says what to do next."""
    cfg.lancedb_dir.mkdir(parents=True, exist_ok=True)
    services = make_mock_services()
    set_services(services)
    try:
        app = _ChatHost()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            app.chat_is_ready = False
            await pilot.pause()
            inp = app.screen.query_one("#chat-input", ChatInput)
            assert not inp.disabled
            assert inp.placeholder == msg.CHAT_INPUT_NO_MODEL
            welcome = app.screen.query_one("#chat-welcome")
            assert msg.CHAT_STEP_PICK_MODEL in str(welcome.render())

            app.chat_is_ready = True
            await pilot.pause()
            assert not inp.disabled
            assert inp.placeholder == msg.CHAT_INPUT_PLACEHOLDER_DEFAULT
            assert msg.CHAT_WELCOME_HINT in str(welcome.render())
    finally:
        set_services(None)


async def test_a_failed_engine_load_shows_the_words_of_the_app(_warming_services):
    """The engine's own advice names the app's command in the answer bubble."""
    _warming_services.provider.warm_progress.return_value = WarmProgress(
        phase=WarmPhase.ERROR, error="Run " + engine_command("list") + "."
    )
    app = _ChatHost()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        widget = mock.MagicMock()
        with (
            mock.patch("lilbee.app.placement.chat_engine_ready", return_value=False),
            mock.patch("lilbee.app.placement.wait_chat_ready", return_value=False),
        ):
            assert await asyncio.to_thread(app.screen._await_chat_engine, _turn(widget)) is False
        rendered = widget.append_content.call_args[0][0]
        assert "Run /engine list." in rendered
        assert "lilbee engine list" not in rendered


class _SlowToAnswer(set):
    """A told-set whose membership test gives way, so that two checks can overlap."""

    def __contains__(self, item: object) -> bool:
        found = super().__contains__(item)
        time.sleep(0.2)
        return found


async def test_two_waits_that_run_together_toast_the_free_memory_warning_once(
    _warming_services, monkeypatch
):
    app = _ChatHost()
    monkeypatch.setattr("lilbee.app.placement.chat_warm_in_flight", lambda: False)
    both_read = threading.Barrier(2, timeout=30)

    def _roles() -> tuple[LowMemoryRole, ...]:
        both_read.wait()
        return (_short(),)

    async with app.run_test(size=(80, 24), notifications=True) as pilot:
        await pilot.pause()
        screen = app.screen
        screen._low_memory_told = _SlowToAnswer()
        with mock.patch("lilbee.app.placement.low_memory_roles", side_effect=_roles):
            await asyncio.gather(
                asyncio.to_thread(screen._tell_low_memory),
                asyncio.to_thread(screen._tell_low_memory),
            )
        await pilot.pause()
        assert _warning_toasts() == [_LOW_NOTICE]


async def test_two_roles_short_of_memory_at_once_are_both_toasted(_warming_services):
    app = _ChatHost()
    other = "Running the embed model c/d brings this plan to 26.0 GiB in system memory."
    roles = (_short(), LowMemoryRole(WorkerRole.EMBED, "c/d", 26 << 30, 18 << 30, other))
    async with app.run_test(size=(80, 24), notifications=True) as pilot:
        await pilot.pause()
        screen = app.screen
        with mock.patch("lilbee.app.placement.low_memory_roles", return_value=roles):
            await asyncio.to_thread(screen._tell_low_memory)
        await pilot.pause()
        assert _warning_toasts() == [_LOW_NOTICE, other]
