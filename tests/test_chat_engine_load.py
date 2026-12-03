"""The chat prompt box shows the first engine load and holds a prompt until the engine serves."""

from __future__ import annotations

import dataclasses
import time
import traceback
from types import SimpleNamespace
from unittest import mock

import pytest
from textual.app import ComposeResult

from conftest import TEST_EMBED_REF, TEST_LOCAL_REF, make_mock_services
from lilbee.app.services import set_services
from lilbee.app.version import get_version
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import TypeAheadKey
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.cli.tui.widgets.message import AssistantMessage
from lilbee.core.config import cfg
from lilbee.providers.warm_progress import WarmPhase, WarmProgress
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests._toasts import posted_toasts

DEFAULT = msg.CHAT_INPUT_PLACEHOLDER_DEFAULT
# The settle budget for a placeholder change: the wait loop polls every half second.
SETTLE = 3.0
# The failure must show at the next poll after the ERROR stamp, not after the wait loop's grace.
FAIL_SETTLE = 2.5


class FakeGate:
    """The engine's readiness, set by the test. Nothing moves until the test says so."""

    def __init__(self) -> None:
        self.ready = False
        self.snapshot: WarmProgress | None = None
        self.pending = False
        self.kicks = 0

    def set(self, state: str) -> None:
        self.ready = state == "ready"
        self.pending = state in {"cold", "reading", "loading"}
        if state == "cold":
            self.snapshot = WarmProgress(phase=WarmPhase.STARTING, model_ref=TEST_LOCAL_REF)
        elif state == "reading":
            self.snapshot = WarmProgress(
                phase=WarmPhase.READING_WEIGHTS,
                model_ref=TEST_LOCAL_REF,
                bytes_done=1,
                bytes_total=4,
            )
        elif state == "loading":
            self.snapshot = WarmProgress(phase=WarmPhase.LOADING_ENGINE)
        elif state == "ready":
            self.snapshot = WarmProgress(phase=WarmPhase.READY)
        elif state == "error":
            self.snapshot = WarmProgress(phase=WarmPhase.ERROR, error="out of memory")
        elif state == "evicted":
            # READY outlives the engine it describes (warm_progress.is_active_warm).
            self.snapshot = WarmProgress(phase=WarmPhase.READY)
        elif state == "none":
            self.snapshot = None
        else:
            raise ValueError(state)

    # The provider surface the product reads.
    def role_ready(self, role) -> bool:
        return self.ready

    def warm_progress(self):
        return self.snapshot

    def warm_pending(self) -> bool:
        return self.pending

    def warm_up_pool(self) -> None:
        """A kick after a failure starts a fresh load; the test ends it with set("ready")."""
        self.kicks += 1
        if self.pending or self.ready:
            return
        self.set("loading")


class FakeStore:
    def __init__(self) -> None:
        self.added: list[tuple[str, str]] = []

    def create(self, **_kw) -> str:
        return "s1"

    def set_title(self, *_a, **_kw) -> None:
        return None

    def add_message(self, session_id, message, **_kw) -> None:
        self.added.append((str(message.role), message.content))


class Rig:
    def __init__(self, gate: FakeGate) -> None:
        self.gate = gate
        self.store = FakeStore()
        self.asked: list[tuple[str, list]] = []
        searcher = mock.MagicMock()

        def ask_stream(question, history=None, chunk_type=None):
            self.asked.append((question, [dict(m) for m in (history or [])]))
            yield SimpleNamespace(content="the answer", is_reasoning=False)

        searcher.ask_stream = ask_stream
        services = make_mock_services(provider=mock.MagicMock(), searcher=searcher)
        for name in ("role_ready", "warm_progress", "warm_pending", "warm_up_pool"):
            setattr(services.provider, name, getattr(gate, name))
        self.services = dataclasses.replace(services, session_store=self.store)


class _ChatHost(LilbeeAppHost):
    def __init__(self) -> None:
        super().__init__()
        from lilbee.cli.tui.widgets.task_bar_controller import TaskBarController

        self.task_bar = TaskBarController(self)

    def compose(self) -> ComposeResult:
        yield from ()

    def on_mount(self) -> None:
        self.push_screen(ChatScreen())


@pytest.fixture
def make_rig():
    cfg.chat_model = TEST_LOCAL_REF
    cfg.embedding_model = TEST_EMBED_REF
    cfg.lancedb_dir.mkdir(parents=True, exist_ok=True)
    cfg.chat_compaction = False
    cfg.sessions_enabled = True

    def build(state: str) -> Rig:
        gate = FakeGate()
        gate.set(state)
        rig = Rig(gate)
        set_services(rig.services)
        return rig

    with (
        mock.patch("lilbee.cli.tui.app.chat_ready", return_value=True),
        mock.patch("lilbee.cli.tui.app.embedding_ready", return_value=True),
        mock.patch("lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready", return_value=True),
    ):
        yield build
    set_services(None)


def _history(screen) -> list[tuple[str, str]]:
    return [(m["role"], m["content"]) for m in screen._history]


def _bubbles(screen) -> int:
    return len(list(screen.query(AssistantMessage)))


def _toast_texts() -> list[str]:
    return [str(n.message) for n in posted_toasts()]


async def _open(app, pilot):
    """Wait for the chat screen to be on top with its input focused; return the screen."""
    assert await wait_until(
        pilot,
        lambda: isinstance(app.screen, ChatScreen) and app.screen._chat_input.has_focus,
        timeout=5.0,
    )
    return app.screen


async def _placeholder_changes(pilot, inp, *, timeout: float = SETTLE) -> bool:
    return await wait_until(pilot, lambda: inp.placeholder != DEFAULT, timeout=timeout)


async def _placeholder_returns(pilot, inp, *, timeout: float = SETTLE) -> bool:
    return await wait_until(pilot, lambda: inp.placeholder == DEFAULT, timeout=timeout)


async def _placeholder_is(pilot, inp, text: str, *, timeout: float = SETTLE) -> bool:
    return await wait_until(pilot, lambda: inp.placeholder == text, timeout=timeout)


async def _send(pilot, inp, text: str) -> None:
    """Put *text* in the box and press Enter the way a user does."""
    inp.value = text
    await pilot.press("enter")


async def _toasted(pilot, text: str, *, before: int = 0) -> bool:
    """Wait until the toast *text* has been posted (after the first *before* toasts)."""
    return await wait_until(pilot, lambda: text in _toast_texts()[before:], timeout=3.0)


def _plain(text: str) -> bool:
    """No raw repr or enum value reached the screen, and the text is not empty."""
    return bool(text) and "None" not in text and "WarmPhase" not in text and "<" not in text


async def _end_turn(pilot, screen, rig) -> None:
    """Let the engine serve and the turn (if any) end, so no worker outlives the test."""
    rig.gate.set("ready")
    assert await wait_until(pilot, lambda: not screen.streaming, timeout=10.0)


# ------------------------------------------------------------ L: the engine is loading


@pytest.mark.parametrize("size", [(80, 24), (160, 50)])
@pytest.mark.parametrize("state", ["cold", "reading", "loading"])
async def test_the_box_shows_the_load_and_stays_enabled(make_rig, size, state):
    rig = make_rig(state)
    app = _ChatHost()
    async with app.run_test(size=size) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_LOADING)
        shown, disabled, width = inp.placeholder, inp.disabled, inp.size.width
        await _end_turn(pilot, screen, rig)
    assert _plain(shown) and len(shown) <= min(width, 60) and disabled is False


async def test_a_prompt_is_held_not_sent(make_rig):
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_LOADING)
        before = len(_toast_texts())
        await _send(pilot, inp, "what is up")
        assert await _toasted(pilot, msg.CHAT_ENGINE_LOADING, before=before)
        held = (
            screen.streaming,
            _bubbles(screen),
            _history(screen),
            list(rig.asked),
            inp.value,
            len(_toast_texts()) - before,
        )
        await _end_turn(pilot, screen, rig)
    assert held == (False, 0, [], [], "what is up", 1)


async def test_a_command_runs_while_loading(make_rig):
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_LOADING)
        await _send(pilot, inp, "/version")
        ran = await _toasted(pilot, msg.CHAT_VERSION.format(version=get_version()))
        cleared = inp.value == ""
        await _end_turn(pilot, screen, rig)
    assert ran and cleared


async def test_the_engine_serving_clears_the_state_and_a_prompt_runs(make_rig):
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_LOADING)
        t0 = time.monotonic()
        rig.gate.set("ready")
        back = await _placeholder_returns(pilot, inp)
        seconds = time.monotonic() - t0
        disabled = inp.disabled
        await _send(pilot, inp, "what is up")
        assert await wait_until(pilot, lambda: len(_history(screen)) == 2, timeout=5.0)
    assert back and seconds <= 2.0 and disabled is False
    assert _history(screen) == [("user", "what is up"), ("assistant", "the answer")]


async def test_a_held_prompt_goes_out_on_the_next_enter_after_ready(make_rig):
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_LOADING)
        await _send(pilot, inp, "what is up")
        assert await _toasted(pilot, msg.CHAT_ENGINE_LOADING)
        hold_toast = [n for n in posted_toasts() if str(n.message) == msg.CHAT_ENGINE_LOADING]
        assert [(n.severity, n.timeout) for n in hold_toast] == [("warning", 5)]
        asked_while_loading = list(rig.asked)
        held = (screen.streaming, _bubbles(screen), inp.value)
        rig.gate.set("ready")
        assert await _placeholder_returns(pilot, inp)
        kept = inp.value
        await pilot.press("enter")
        assert await wait_until(pilot, lambda: len(_history(screen)) == 2, timeout=5.0)
    assert asked_while_loading == [] and held == (False, 0, "what is up") and kept == "what is up"
    assert [q for q, _h in rig.asked] == ["what is up"]
    assert _history(screen) == [("user", "what is up"), ("assistant", "the answer")]


async def test_text_and_enter_typed_at_the_gate_stay_in_the_box(make_rig):
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_LOADING)
        screen._replay_type_ahead([*list("hi there"), TypeAheadKey.ENTER])
        assert await _toasted(pilot, msg.CHAT_ENGINE_LOADING)
        got = (screen.streaming, list(rig.asked), inp.value)
        await _end_turn(pilot, screen, rig)
    assert got == (False, [], "hi there")


# ------------------------------------------------------------ F: the load fails


async def test_a_failed_load_shows_the_failure_and_leaves_the_box_usable(make_rig):
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(80, 24)) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_LOADING)
        t0 = time.monotonic()
        rig.gate.set("error")
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_FAILED, timeout=FAIL_SETTLE)
        seconds = time.monotonic() - t0
        failed_text, disabled, width = inp.placeholder, inp.disabled, inp.size.width
        await _send(pilot, inp, "/version")
        command_ran = await _toasted(pilot, msg.CHAT_VERSION.format(version=get_version()))
    assert _plain(failed_text) and failed_text not in {DEFAULT, msg.CHAT_INPUT_ENGINE_LOADING}
    assert seconds <= FAIL_SETTLE and len(failed_text) <= min(width, 60)
    assert disabled is False and command_ran


async def test_a_prompt_after_a_failed_load_restarts_the_engine(make_rig):
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_LOADING)
        rig.gate.set("error")
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_FAILED, timeout=FAIL_SETTLE)
        await _send(pilot, inp, "try again")
        # The prompt goes on, so the failure placeholder is gone while the engine restarts.
        assert await wait_until(
            pilot, lambda: inp.placeholder != msg.CHAT_INPUT_ENGINE_FAILED, timeout=5.0
        )
        assert await wait_until(pilot, lambda: rig.gate.kicks >= 1, timeout=5.0)
        rig.gate.set("ready")
        assert await wait_until(pilot, lambda: len(_history(screen)) == 2, timeout=10.0)
    assert [q for q, _h in rig.asked] == ["try again"]
    assert _history(screen) == [("user", "try again"), ("assistant", "the answer")]


async def test_a_prompt_held_for_a_download_keeps_the_failure_placeholder(make_rig):
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_LOADING)
        rig.gate.set("error")
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_FAILED, timeout=FAIL_SETTLE)
        with mock.patch.object(screen, "_pending_required_model_download", return_value="m.gguf"):
            await _send(pilot, inp, "try again")
            assert await _toasted(pilot, msg.CHAT_MODEL_DOWNLOADING.format(name="m.gguf"))
        shown, kept, asked = inp.placeholder, inp.value, list(rig.asked)
    assert (shown, kept, asked) == (msg.CHAT_INPUT_ENGINE_FAILED, "try again", [])


async def test_a_finished_model_swap_clears_an_earlier_load_failure(make_rig):
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        rig.gate.set("error")
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_FAILED, timeout=FAIL_SETTLE)
        rig.gate.set("ready")
        screen._on_model_swapped()
        assert await _placeholder_returns(pilot, inp)


async def test_a_cancelled_wait_leaves_the_state_alone(make_rig):
    """Leaving the screen mid-load ends the wait without reporting a result."""
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_LOADING)
        screen.workers.cancel_all()
        rig.gate.set("ready")
        cleared = await _placeholder_returns(pilot, inp, timeout=2.0)
        still_loading = inp.placeholder
    assert not cleared
    assert still_loading == msg.CHAT_INPUT_ENGINE_LOADING


# ------------------------------------------------------------ N: contexts that must not change


@pytest.mark.parametrize("state", ["none", "ready", "evicted"])
async def test_no_load_in_flight_leaves_the_box_as_it_is(make_rig, state):
    rig = make_rig(state)
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        # Longer than the wait loop's grace, so a head that holds on a stale READY or a
        # missing warm would still show its loading placeholder here.
        changed = await _placeholder_changes(pilot, inp, timeout=4.0)
        shown, disabled = inp.placeholder, inp.disabled
        before = len(_toast_texts())
        await _send(pilot, inp, "what is up")
        # The turn starts (nothing holds it); with no engine it waits until the test serves.
        held_open = await wait_until(
            pilot, lambda: bool(rig.asked) or screen.streaming, timeout=5.0
        )
        held = msg.CHAT_ENGINE_LOADING in _toast_texts()[before:]
        await _end_turn(pilot, screen, rig)
        assert await wait_until(pilot, lambda: len(_history(screen)) == 2, timeout=10.0)
    assert held_open and not held
    assert not changed and shown == DEFAULT and disabled is False
    assert [q for q, _h in rig.asked] == ["what is up"]


async def test_an_idle_unload_after_ready_never_relocks_the_box(make_rig):
    rig = make_rig("ready")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        rig.gate.set("evicted")
        changed = await _placeholder_changes(pilot, inp, timeout=4.0)
        shown, disabled = inp.placeholder, inp.disabled
        before = len(_toast_texts())
        await _send(pilot, inp, "what is up")
        held_open = await wait_until(
            pilot, lambda: bool(rig.asked) or screen.streaming, timeout=5.0
        )
        held = msg.CHAT_ENGINE_LOADING in _toast_texts()[before:]
        await _end_turn(pilot, screen, rig)
        assert await wait_until(pilot, lambda: len(_history(screen)) == 2, timeout=10.0)
    assert held_open and not held
    assert not changed and (shown, disabled) == (DEFAULT, False)
    assert [q for q, _h in rig.asked] == ["what is up"]


async def test_a_model_swap_and_a_missing_model_disable_the_box_with_their_own_text(make_rig):
    make_rig("ready")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        screen.swapping_model = True
        assert await wait_until(pilot, lambda: inp.disabled, timeout=3.0)
        swap = (inp.disabled, inp.placeholder.startswith("Switching to"))
        screen.swapping_model = False
        assert await wait_until(pilot, lambda: not inp.disabled, timeout=3.0)
        app.chat_is_ready = False
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_NO_MODEL)
        no_model = (inp.disabled, inp.placeholder == msg.CHAT_INPUT_NO_MODEL)
        app.chat_is_ready = True
    assert swap == (True, True) and no_model == (True, True)


async def test_loading_does_not_outrank_a_swap_or_a_missing_model(make_rig):
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open(app, pilot)
        inp = screen._chat_input
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_ENGINE_LOADING)
        screen.swapping_model = True
        assert await wait_until(pilot, lambda: inp.disabled, timeout=3.0)
        swap = (inp.disabled, inp.placeholder.startswith("Switching to"))
        screen.swapping_model = False
        app.chat_is_ready = False
        assert await _placeholder_is(pilot, inp, msg.CHAT_INPUT_NO_MODEL)
        no_model = (inp.disabled, inp.placeholder == msg.CHAT_INPUT_NO_MODEL)
        app.chat_is_ready = True
        await _end_turn(pilot, screen, rig)
    assert swap == (True, True) and no_model == (True, True)


async def test_mounting_with_no_local_engine_builds_none(make_rig):
    """A remote chat model has no local provider; the mount check must not create one."""
    from lilbee.providers.routing_provider import RoutingProvider

    rig = make_rig("none")
    cfg.chat_model = "ollama/test-chat-model:v1"
    # A local embedder would legitimately build the local engine; the case is all-remote.
    cfg.embedding_model = "ollama/test-embed-model:v1"
    routing = RoutingProvider()
    set_services(dataclasses.replace(rig.services, provider=routing))
    app = _ChatHost()
    built: list[str] = []

    def record(*_a, **_kw):
        built.append(
            " <- ".join(
                f"{f.name}:{f.lineno}"
                for f in reversed(traceback.extract_stack())
                if "lilbee" in f.filename
            )
        )
        return mock.MagicMock()

    # The model bar asks the provider for its model list at mount; that read is a separate
    # path from the load check this test pins, so it is stubbed.
    with (
        mock.patch("lilbee.providers.fleet.provider.FleetProvider", side_effect=record),
        mock.patch(
            "lilbee.cli.tui.widgets.model_bar.ChatModeToggle._embedding_ready", return_value=True
        ),
    ):
        async with app.run_test(size=(120, 40)) as pilot:
            screen = await _open(app, pilot)
            changed = await _placeholder_changes(pilot, screen._chat_input, timeout=1.0)
    assert not changed
    assert built == [], built
    assert routing._local is None
