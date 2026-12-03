"""The chat prompt box shows the first engine load and holds a prompt until the engine serves."""

from __future__ import annotations

import dataclasses
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest
from textual.app import ComposeResult

from conftest import TEST_EMBED_REF, TEST_LOCAL_REF, make_mock_services
from lilbee.app.services import set_services
from lilbee.app.version import get_version
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import TypeAheadKey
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
        """A kick after a failure starts a fresh load that ends ready half a second later."""
        self.kicks += 1
        if self.pending or self.ready:
            return
        self.set("loading")
        threading.Timer(0.6, self.set, args=("ready",)).start()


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
        from lilbee.cli.tui.screens.chat import ChatScreen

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


async def _placeholder_changes(pilot, inp, *, timeout: float = SETTLE) -> bool:
    return await wait_until(pilot, lambda: inp.placeholder != DEFAULT, timeout=timeout)


async def _placeholder_returns(pilot, inp, *, timeout: float = SETTLE) -> bool:
    return await wait_until(pilot, lambda: inp.placeholder == DEFAULT, timeout=timeout)


def _plain(text: str) -> bool:
    """No raw repr or enum value reached the screen, and the text is not empty."""
    return bool(text) and "None" not in text and "WarmPhase" not in text and "<" not in text


async def _end_turn(pilot, screen, rig) -> None:
    """Let the engine serve and the turn (if any) end, so no worker outlives the test."""
    rig.gate.set("ready")
    await wait_until(pilot, lambda: not screen.streaming, timeout=10.0)
    await pilot.pause()


# ------------------------------------------------------------ L: the engine is loading


@pytest.mark.parametrize("size", [(80, 24), (160, 50)])
@pytest.mark.parametrize("state", ["cold", "reading", "loading"])
async def test_l1_input_shows_the_load_and_stays_enabled(make_rig, size, state):
    """L1: while a load is in flight the box shows its own placeholder; it is not disabled."""
    rig = make_rig(state)
    app = _ChatHost()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        screen = app.screen
        inp = screen._chat_input
        changed = await _placeholder_changes(pilot, inp)
        shown, disabled, width = inp.placeholder, inp.disabled, inp.size.width
        await _end_turn(pilot, screen, rig)
    assert changed and _plain(shown) and len(shown) <= min(width, 60) and disabled is False


async def test_l2_a_prompt_is_held_not_sent(make_rig):
    """L2: Enter on a prompt while the load runs starts no turn and keeps the text in the box."""
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        inp = screen._chat_input
        await _placeholder_changes(pilot, inp)
        inp.value = "what is up"
        toasts_before = len(_toast_texts())
        screen._submit_draft(inp, inp.value)
        await pilot.pause()
        await pilot.pause()
        held = (
            screen.streaming,
            _bubbles(screen),
            _history(screen),
            list(rig.asked),
            inp.value,
            len(_toast_texts()) - toasts_before,
        )
        await _end_turn(pilot, screen, rig)
    assert held == (False, 0, [], [], "what is up", 1)


async def test_l3_a_command_runs_while_loading(make_rig):
    """L3 (control): a slash command is not held; it runs as at the base."""
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        inp = screen._chat_input
        await _placeholder_changes(pilot, inp, timeout=1.0)
        inp.value = "/version"
        screen._submit_draft(inp, inp.value)
        await pilot.pause()
        ran = msg.CHAT_VERSION.format(version=get_version()) in _toast_texts()
        cleared = inp.value == ""
        await _end_turn(pilot, screen, rig)
    assert ran and cleared


async def test_l4_the_engine_serving_clears_the_state_and_a_prompt_runs(make_rig):
    """L4: at ready the default placeholder returns within the wait loop's poll; a prompt runs."""
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        inp = screen._chat_input
        saw_loading = await _placeholder_changes(pilot, inp)
        t0 = time.monotonic()
        rig.gate.set("ready")
        back = await _placeholder_returns(pilot, inp)
        seconds = round(time.monotonic() - t0, 2)
        disabled = inp.disabled
        inp.value = "what is up"
        screen._submit_draft(inp, inp.value)
        await wait_until(pilot, lambda: bool(rig.asked), timeout=5.0)
        await wait_until(pilot, lambda: not screen.streaming, timeout=5.0)
    assert saw_loading and back and seconds <= 2.0 and disabled is False
    assert _history(screen) == [("user", "what is up"), ("assistant", "the answer")]


async def test_l5_a_held_prompt_is_sent_when_the_user_sends_it_again_after_ready(make_rig):
    """L5: the text kept in the box goes out on the next Enter once the engine serves."""
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        inp = screen._chat_input
        await _placeholder_changes(pilot, inp)
        inp.value = "what is up"
        screen._submit_draft(inp, inp.value)
        await pilot.pause()
        asked_while_loading = list(rig.asked)
        held = (screen.streaming, _bubbles(screen), inp.value)
        rig.gate.set("ready")
        await _placeholder_returns(pilot, inp)
        kept = inp.value
        screen._submit_draft(inp, inp.value)
        await wait_until(pilot, lambda: bool(rig.asked), timeout=5.0)
        await wait_until(pilot, lambda: not screen.streaming, timeout=5.0)
        got = (asked_while_loading, held, kept, [q for q, _h in rig.asked], _history(screen))
    assert got[0] == [] and got[1] == (False, 0, "what is up") and got[2] == "what is up"
    assert got[3] == ["what is up"]
    assert got[4] == [("user", "what is up"), ("assistant", "the answer")]


async def test_l6_text_and_enter_typed_at_the_gate_stay_in_the_box(make_rig):
    """L6: the type-ahead replay uses the same submit path, so its Enter is held as well."""
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        inp = screen._chat_input
        await _placeholder_changes(pilot, inp)
        screen._replay_type_ahead([*list("hi there"), TypeAheadKey.ENTER])
        await pilot.pause()
        got = (screen.streaming, list(rig.asked), inp.value)
        await _end_turn(pilot, screen, rig)
    assert got == (False, [], "hi there")


# ------------------------------------------------------------ F: the load fails


async def test_f1_a_failed_load_shows_the_failure_and_leaves_the_box_usable(make_rig):
    """F1: the failure placeholder differs from the default and the loading one; box enabled."""
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        screen = app.screen
        inp = screen._chat_input
        await _placeholder_changes(pilot, inp, timeout=1.0)
        loading_text = inp.placeholder
        t0 = time.monotonic()
        rig.gate.set("error")
        await wait_until(
            pilot,
            lambda: inp.placeholder not in {DEFAULT, loading_text},
            timeout=FAIL_SETTLE,
        )
        seconds = round(time.monotonic() - t0, 2)
        failed_text, disabled, width = inp.placeholder, inp.disabled, inp.size.width
        inp.value = "/version"
        screen._submit_draft(inp, inp.value)
        await pilot.pause()
        command_ran = msg.CHAT_VERSION.format(version=get_version()) in _toast_texts()
    assert failed_text not in {DEFAULT, loading_text} and _plain(failed_text)
    assert seconds <= FAIL_SETTLE and len(failed_text) <= min(width, 60)
    assert disabled is False and command_ran


async def test_f2_a_prompt_after_a_failed_load_restarts_the_engine(make_rig):
    """F2 (control): the prompt is not held after a failure; it kicks a new warm and is answered."""
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        inp = screen._chat_input
        await _placeholder_changes(pilot, inp, timeout=1.0)
        rig.gate.set("error")
        await wait_until(
            pilot, lambda: inp.placeholder == msg.CHAT_INPUT_ENGINE_FAILED, timeout=FAIL_SETTLE
        )
        inp.value = "try again"
        screen._submit_draft(inp, inp.value)
        await wait_until(pilot, lambda: bool(rig.asked), timeout=15.0)
        await wait_until(pilot, lambda: not screen.streaming, timeout=10.0)
        got = (rig.gate.kicks, [q for q, _h in rig.asked], _history(screen))
    assert got[0] >= 1 and got[1] == ["try again"]
    assert got[2] == [("user", "try again"), ("assistant", "the answer")]


# ------------------------------------------------------------ N: contexts that must not change


@pytest.mark.parametrize("state", ["none", "ready", "evicted"])
async def test_control_n1_no_load_in_flight_leaves_the_box_as_it_is(make_rig, state):
    """N1: no warm (remote chat, eager start off), a ready engine, or an idled-out one: no state."""
    rig = make_rig(state)
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        inp = screen._chat_input
        # Longer than the wait loop's grace, so a head that holds on a stale READY or a
        # missing warm would still show its loading placeholder here.
        await wait_until(pilot, lambda: inp.placeholder != DEFAULT, timeout=4.0)
        shown, disabled = inp.placeholder, inp.disabled
        inp.value = "what is up"
        screen._submit_draft(inp, inp.value)
        await wait_until(pilot, lambda: not screen.streaming and bool(rig.asked), timeout=10.0)
        await pilot.pause()
        started = [q for q, _h in rig.asked]
    assert shown == DEFAULT and disabled is False and started == ["what is up"]


async def test_control_n2_an_idle_unload_after_ready_never_relocks_the_box(make_rig):
    """N2: ready at mount, later the engine idles out: the box stays enabled with the default."""
    rig = make_rig("ready")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        inp = screen._chat_input
        rig.gate.set("evicted")
        await wait_until(pilot, lambda: inp.placeholder != DEFAULT, timeout=4.0)
        shown, disabled = inp.placeholder, inp.disabled
        inp.value = "what is up"
        screen._submit_draft(inp, inp.value)
        await wait_until(pilot, lambda: bool(rig.asked), timeout=10.0)
        await wait_until(pilot, lambda: not screen.streaming, timeout=10.0)
        got = (shown, disabled, [q for q, _h in rig.asked])
    assert got == (DEFAULT, False, ["what is up"])


async def test_control_n3_a_model_swap_still_disables_the_box_with_its_own_text(make_rig):
    """N3: a swap or a missing model keeps its disabled box and its own placeholder."""
    rig = make_rig("ready")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        inp = screen._chat_input
        screen.swapping_model = True
        await pilot.pause()
        swap = (inp.disabled, inp.placeholder.startswith("Switching to"))
        screen.swapping_model = False
        await pilot.pause()
        app.chat_is_ready = False
        await pilot.pause()
        no_model = (inp.disabled, inp.placeholder == msg.CHAT_INPUT_NO_MODEL)
        app.chat_is_ready = True
        await pilot.pause()
        del rig
    assert swap == (True, True) and no_model == (True, True)


async def test_control_n4_loading_does_not_outrank_a_swap_or_a_missing_model(make_rig):
    """N4: while a load runs, a swap and a missing model keep their disabled box and text."""
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        inp = screen._chat_input
        await _placeholder_changes(pilot, inp, timeout=1.0)
        screen.swapping_model = True
        await pilot.pause()
        swap = (inp.disabled, inp.placeholder.startswith("Switching to"))
        screen.swapping_model = False
        app.chat_is_ready = False
        await pilot.pause()
        no_model = (inp.disabled, inp.placeholder == msg.CHAT_INPUT_NO_MODEL)
        app.chat_is_ready = True
        await _end_turn(pilot, screen, rig)
    assert swap == (True, True) and no_model == (True, True)


async def test_a_cancelled_wait_leaves_the_state_alone(make_rig):
    """Leaving the screen mid-load ends the wait without reporting a result."""
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        inp = screen._chat_input
        await _placeholder_changes(pilot, inp, timeout=1.0)
        screen.workers.cancel_all()
        rig.gate.set("ready")
        cleared = await _placeholder_returns(pilot, inp, timeout=2.0)
        still_loading = inp.placeholder
    assert not cleared
    assert still_loading == msg.CHAT_INPUT_ENGINE_LOADING


async def test_a_finished_model_swap_clears_an_earlier_load_failure(make_rig):
    """The swap waits for the engine to serve, so the failure placeholder goes away."""
    rig = make_rig("loading")
    app = _ChatHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        inp = screen._chat_input
        rig.gate.set("error")
        await wait_until(
            pilot, lambda: inp.placeholder == msg.CHAT_INPUT_ENGINE_FAILED, timeout=FAIL_SETTLE
        )
        rig.gate.set("ready")
        screen._on_model_swapped()
        await pilot.pause()
        shown = inp.placeholder
    assert shown == DEFAULT
