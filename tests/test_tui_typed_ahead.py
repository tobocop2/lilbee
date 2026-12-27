"""Input typed at once acts on the widget and the text that the keys before it leave."""

from __future__ import annotations

import asyncio
from functools import partial
from typing import ClassVar
from unittest.mock import MagicMock, patch

import pytest
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.geometry import Offset
from textual.screen import Screen
from textual.widgets import Input, Static

from lilbee.app.services import get_services, set_services
from lilbee.cli.tui import key_order
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.key_order import KeyOrder, caught_up
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.cli.tui.widgets.session_list import SessionRow
from lilbee.cli.tui.widgets.slash_command_catalog import CATALOG_GROUPS, SlashCommandCatalog
from lilbee.sessions import MessageRole, SessionMessage, TitleSource
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import (
    LilbeeAppHost,
    app_reads_queue,
    await_chat,
    send_key_burst,
)
from tests.conftest import make_mock_services

FIRST_COMMAND, SECOND_COMMAND = (f"{name} " for name in CATALOG_GROUPS[0].members[:2])


@pytest.fixture(autouse=True)
def _services():
    store = MagicMock()
    store.get_sources.return_value = []
    set_services(make_mock_services(store=store))
    yield
    set_services(None)


@pytest.fixture(autouse=True)
def _patch_chat_setup():
    with (
        patch("lilbee.cli.tui.app.chat_ready", return_value=True),
        patch("lilbee.cli.tui.app.embedding_ready", return_value=True),
        patch("lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready", return_value=False),
        patch("lilbee.cli.tui.widgets.model_bar.ModelBar.on_mount"),
    ):
        yield


async def _open_commands(app, pilot) -> tuple[ChatScreen, SlashCommandCatalog]:
    chat = await await_chat(app, pilot)
    await pilot.press("f2")
    assert await wait_until(pilot, lambda: isinstance(app.focused, Input))
    assert isinstance(app.screen, SlashCommandCatalog)
    return chat, app.screen


@pytest.mark.parametrize(
    ("keys", "draft"),
    [
        pytest.param(("enter",), FIRST_COMMAND, id="first_row"),
        pytest.param(("shift+tab", "enter"), "", id="back_to_close"),
        pytest.param(("tab", "tab", "enter"), "", id="on_to_close"),
        pytest.param(("tab", "down", "enter"), SECOND_COMMAND, id="second_row"),
        pytest.param((*"versionx", "backspace", "enter"), "/version ", id="edited_name"),
        pytest.param((*"version", "enter", *"hi"), "/version hi", id="text_after_the_pick"),
        pytest.param(("escape", "enter"), "", id="closed_first"),
    ],
)
async def test_keys_typed_at_once_in_the_command_list_act_as_slow_keys(keys, draft) -> None:
    app = LilbeeApp()
    async with app.run_test(size=(100, 30)) as pilot:
        chat, _catalog = await _open_commands(app, pilot)
        send_key_burst(app, *keys)
        assert await wait_until(pilot, lambda: app.screen is chat, timeout=10)
        assert await app_reads_queue(app, pilot)
        assert chat._chat_input.value == draft


@pytest.mark.parametrize("presses", [2, 3])
async def test_enters_typed_at_once_run_the_picked_command_once(presses) -> None:
    app = LilbeeApp()
    async with app.run_test(size=(100, 30)) as pilot:
        chat, _catalog = await _open_commands(app, pilot)
        with patch.object(chat, "_handle_slash") as ran:
            send_key_burst(app, *"version", *["enter"] * presses)
            assert await wait_until(pilot, lambda: bool(ran.call_args_list), timeout=10)
            assert await app_reads_queue(app, pilot)
        assert [call.args[0] for call in ran.call_args_list] == ["/version"]


async def test_a_name_typed_at_once_with_the_key_that_opens_the_list_filters_it() -> None:
    app = LilbeeApp()
    async with app.run_test(size=(100, 30)) as pilot:
        chat = await await_chat(app, pilot)
        send_key_burst(app, "f2", *"version", "enter")
        assert await wait_until(pilot, lambda: chat._chat_input.value == "/version ", timeout=10)
        assert app.screen is chat


def _seed(*titles: str) -> list[str]:
    """Store one session for each title and return their ids; the list shows the last one first."""
    store = get_services().session_store
    ids = [store.create(model_ref="gpt-oss-20b", scope="both") for _ in titles]
    for session_id, title in zip(ids, titles, strict=True):
        store.set_title(session_id, title, TitleSource.AUTO)
        store.add_message(session_id, SessionMessage(role=MessageRole.USER, content="q"))
    return ids


async def _open_sessions(app, pilot, count: int) -> tuple[ChatScreen, Input]:
    """Open the session drawer and return the chat and the filter box, once the rows show."""
    chat = await await_chat(app, pilot)
    await pilot.press("ctrl+o")
    assert await wait_until(
        pilot,
        lambda: (
            getattr(app.focused, "id", "") == "sessions-filter"
            and len(app.screen.query(SessionRow)) == count
        ),
    )
    return chat, app.screen.query_one("#sessions-filter", Input)


def _paste_then(app, text: str, *keys: str) -> None:
    app.post_message(events.Paste(text))
    send_key_burst(app, *keys)


def _click(app, widget) -> None:
    """Press and release the left button on *widget*, the way a terminal reports it."""
    at = widget.region.offset + Offset(2, 0)
    for press in (events.MouseDown, events.MouseUp):
        app.post_message(press(None, *at, 0, 0, 1, False, False, False, *at))


async def test_enter_right_after_a_paste_resumes_the_session_the_paste_finds() -> None:
    alpha, _bravo, _gamma = _seed("Alpha", "Bravo", "Gamma")
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        chat, _field = await _open_sessions(app, pilot, 3)
        _paste_then(app, "alpha", "enter")
        assert await app_reads_queue(app, pilot)
        assert chat.session_id == alpha


async def test_delete_right_after_a_paste_names_the_session_the_paste_finds() -> None:
    _seed("Alpha", "Bravo", "Gamma")
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await _open_sessions(app, pilot, 3)
        _paste_then(app, "alpha", "ctrl+d")
        assert await wait_until(pilot, lambda: isinstance(app.screen, ConfirmDialog))
        assert await app_reads_queue(app, pilot)
        shown = str(app.screen.query_one("#confirm-message", Static).render())
        assert "Alpha" in shown
        assert "Gamma" not in shown


async def test_rename_right_after_a_paste_edits_the_title_the_paste_finds() -> None:
    _seed("Alpha", "Bravo", "Gamma")
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        _chat, field = await _open_sessions(app, pilot, 3)
        _paste_then(app, "alpha", "ctrl+r")
        assert await app_reads_queue(app, pilot)
        assert field.value == "Alpha"


async def test_enter_right_after_a_pasted_title_saves_it() -> None:
    (alpha,) = _seed("Alpha")
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        _chat, field = await _open_sessions(app, pilot, 1)
        await pilot.press("ctrl+r")
        assert field.value == "Alpha"
        _paste_then(app, "NEW", "enter")
        assert await app_reads_queue(app, pilot)
        assert "NEW" in get_services().session_store.get(alpha).meta.title


async def test_enter_right_after_a_paste_sends_the_draft_with_the_paste() -> None:
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        chat = await await_chat(app, pilot)
        await pilot.press("a")
        with patch.object(chat, "_send_message") as sent:
            _paste_then(app, "PASTED", "enter")
            assert await app_reads_queue(app, pilot)
        sent.assert_called_once_with("aPASTED")
        assert chat._chat_input.value == ""


async def test_text_typed_right_after_a_click_on_a_session_goes_to_the_chat_prompt() -> None:
    alpha, _bravo, _gamma = _seed("Alpha", "Bravo", "Gamma")
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        chat, _field = await _open_sessions(app, pilot, 3)
        row = next(row for row in app.screen.query(SessionRow) if row.meta.id == alpha)
        assert await wait_until(pilot, lambda: row.region.height > 0)
        _click(app, row)
        send_key_burst(app, "h", "i")
        assert await app_reads_queue(app, pilot)
        assert chat.session_id == alpha
        assert chat._chat_input.value == "hi"


@pytest.mark.parametrize("key", ["shift+tab", "escape"])
async def test_a_key_that_leaves_the_session_list_stops_enter_from_resuming(key) -> None:
    _seed("Alpha")
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        chat, _field = await _open_sessions(app, pilot, 1)
        send_key_burst(app, key, "enter")
        assert await app_reads_queue(app, pilot)
        assert chat.session_id is None


# Longer than the app takes to read a burst, so a key that does not wait arrives too early.
_SLOW_S = 0.1


class _Question(Screen[None]):
    """A dialog that gives its answer to a waiting handler."""

    BINDINGS: ClassVar[list[BindingType]] = [Binding("enter", "answer", "Answer")]

    def __init__(self, answer: asyncio.Event) -> None:
        super().__init__()
        self._answer = answer

    def action_answer(self) -> None:
        self._answer.set()
        self.dismiss(None)


class _AskName(Screen[str]):
    """A dialog that Enter in its input closes."""

    AUTO_FOCUS = "#name"

    def compose(self) -> ComposeResult:
        yield Input(id="name")

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        await asyncio.sleep(_SLOW_S)
        self.dismiss(event.value)


class _WaitingInput(Input):
    """An input whose f7 handler ends only when *answer* is set, and f8 asks for a name."""

    def __init__(self) -> None:
        super().__init__(id="first")
        self.answer = asyncio.Event()
        self.asks = False
        self.waiting = False

    async def _named(self, name: str | None) -> None:
        await asyncio.sleep(_SLOW_S)
        self.value = name or ""
        self.screen.query_one("#second", Input).focus()

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "f8":
            self.app.push_screen(_AskName(), self._named)
            return
        if event.key != "f7":
            await super()._on_key(event)
            return
        event.stop()
        if self.asks:
            self.app.push_screen(_Question(self.answer))
        self.waiting = True
        await self.answer.wait()
        self.waiting = False


class _SlowButton(Static):
    """A text outside the focus route whose click moves the focus after a while."""

    async def on_click(self) -> None:
        await asyncio.sleep(_SLOW_S)
        self.screen.query_one("#second", Input).focus()


class _TwoInputs(Screen[None]):
    """Two inputs, and a key that moves the focus the way ``Widget.focus`` does, a step late."""

    AUTO_FOCUS = "#first"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("f5", "move", "Move"),
        Binding("escape", "leave", "Leave", priority=True),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.left = 0

    def compose(self) -> ComposeResult:
        yield _WaitingInput()
        yield Input(id="second")
        yield _SlowButton("text")

    def action_move(self) -> None:
        self.query_one("#second", Input).focus()

    async def on_input_submitted(self) -> None:
        await asyncio.sleep(_SLOW_S)
        self.query_one("#second", Input).focus()

    def action_leave(self) -> None:
        self.left += 1


async def _two_inputs(app, pilot) -> tuple[_TwoInputs, _WaitingInput, Input]:
    screen = _TwoInputs()
    await app.push_screen(screen)
    first = screen.query_one("#first", _WaitingInput)
    assert await wait_until(pilot, lambda: app.focused is first)
    return screen, first, screen.query_one("#second", Input)


async def _until(predicate) -> None:
    """Wait for *predicate* without the pilot, whose pause waits for a hung handler."""
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.01)


async def test_text_typed_at_once_after_a_late_focus_move_reaches_the_new_widget() -> None:
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as pilot:
        _screen, first, second = await _two_inputs(app, pilot)
        send_key_burst(app, "a", "f5", "b")
        assert await app_reads_queue(app, pilot)
        assert (first.value, second.value) == ("a", "b")


@pytest.mark.parametrize("opening", [(), ("f8",)], ids=["message", "dialog_answer"])
async def test_text_typed_at_once_after_enter_waits_for_what_enter_causes(opening) -> None:
    """Enter posts a message, whose handler moves the focus or closes a dialog that does."""
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as pilot:
        _screen, first, second = await _two_inputs(app, pilot)
        send_key_burst(app, *opening, "a", "enter", "b")
        assert await app_reads_queue(app, pilot)
        assert (first.value, second.value) == ("a", "b")


async def test_a_paste_after_a_key_goes_where_the_key_moved_the_focus() -> None:
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as pilot:
        _screen, first, second = await _two_inputs(app, pilot)
        send_key_burst(app, "f5")
        app.post_message(events.Paste("pasted"))
        send_key_burst(app, "x")
        assert await app_reads_queue(app, pilot)
        await pilot.pause()
        assert (first.value, second.value) == ("", "pastedx")


async def test_a_click_in_a_burst_of_keys_keeps_its_place() -> None:
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as pilot:
        _screen, first, second = await _two_inputs(app, pilot)
        at = second.region.offset + Offset(2, 1)
        send_key_burst(app, "a", "b")
        app.post_message(
            events.MouseDown(None, *at, 0, 0, 1, False, False, False, *at)  # the left button
        )
        assert await app_reads_queue(app, pilot)
        assert await wait_until(pilot, lambda: app.focused is second)
        assert (first.value, second.value) == ("ab", "")


async def test_text_typed_at_once_after_a_click_waits_for_what_the_click_does() -> None:
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as pilot:
        screen, first, second = await _two_inputs(app, pilot)
        _click(app, screen.query_one(_SlowButton))
        send_key_burst(app, "b")
        assert await app_reads_queue(app, pilot)
        assert (first.value, second.value) == ("", "b")


async def test_200_keys_typed_at_once_arrive_in_order() -> None:
    typed = "".join(chr(ord("a") + n % 26) for n in range(200))
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as pilot:
        _screen, first, _second = await _two_inputs(app, pilot)
        send_key_burst(app, *typed)
        assert await wait_until(pilot, lambda: len(first.value) == 200, timeout=20)
        assert first.value == typed


async def test_a_key_handler_that_waits_for_a_dialog_lets_the_answer_through(
    monkeypatch,
) -> None:
    monkeypatch.setattr(key_order, "KEY_LIMIT_S", 0.2)
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as pilot:
        screen, first, _second = await _two_inputs(app, pilot)
        first.asks = True
        send_key_burst(app, "f7", "enter")
        await _until(first.answer.is_set)
        await _until(lambda: app.screen is screen and not first.waiting)
        assert await app_reads_queue(app, pilot)


@pytest.mark.parametrize("key", ["ctrl+c", "ctrl+q"])
async def test_a_quit_key_ends_the_wait_and_keeps_the_order(monkeypatch, key) -> None:
    """The keys held behind a handler that hangs run first, then the quit, before any limit."""
    monkeypatch.setattr(key_order, "KEY_LIMIT_S", 600)
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as pilot:
        screen, first, _second = await _two_inputs(app, pilot)
        ran: list[str] = []
        with (
            patch.object(screen, "action_leave", lambda: ran.append("leave")),
            patch.object(app, "action_quit", lambda: ran.append("quit")),
        ):
            send_key_burst(app, "f7", "escape", "escape", key)
            try:
                await _until(lambda: "quit" in ran)
                assert first.waiting
            finally:
                first.answer.set()
        assert ran == ["leave", "leave", "quit"]


async def test_one_slow_key_holds_the_input_after_it_for_the_limit_only(monkeypatch) -> None:
    """All the held keys go on together, and a key typed after that still arrives."""
    monkeypatch.setattr(key_order, "KEY_LIMIT_S", 0.5)
    app = LilbeeAppHost()
    async with app.run_test(size=(80, 24)) as pilot:
        screen, first, _second = await _two_inputs(app, pilot)
        loop = asyncio.get_running_loop()
        start = loop.time()
        # The loop runs this before the limit ends: its time is earlier, whatever the clock step.
        left_before_limit: list[int] = []
        loop.call_at(start + 0.4, lambda: left_before_limit.append(screen.left))
        send_key_burst(app, "f7", *["escape"] * 20)
        try:
            await _until(lambda: screen.left == 20)
            assert left_before_limit == [0]
            assert loop.time() - start < 5
            send_key_burst(app, "escape")
            await _until(lambda: screen.left == 21)
        finally:
            first.answer.set()


async def test_a_widget_that_never_ran_is_caught_up() -> None:
    await asyncio.wait_for(caught_up(Static()), timeout=5)


async def test_a_key_read_without_a_screen_ends_its_wait() -> None:
    """The app has no screen while it starts and after it stops."""
    read: list[events.Event] = []

    async def deliver(event: events.Event) -> None:
        read.append(event)

    order = KeyOrder(LilbeeAppHost(), deliver)
    key = events.Key("a", "a")
    assert order.settled
    await order.take(key)
    assert read == [key]
    assert order._finishing is not None
    await asyncio.wait_for(order._finishing, timeout=5)


async def test_a_wait_that_a_quit_key_ended_does_not_end_the_next_one() -> None:
    """The end of the first wait can still be queued when Ctrl+C has already ended that wait."""
    read: list[str] = []
    queued: list[partial] = []

    async def deliver(event: events.Event) -> None:
        assert isinstance(event, events.Key)
        read.append(event.key)

    app = LilbeeAppHost()
    order = KeyOrder(app, deliver)
    with patch.object(app, "call_later", lambda run, *args: queued.append(partial(run, *args))):
        await order.take(events.Key("a", "a"))
        await _until(lambda: len(queued) == 1)
        await order.take(events.Key("ctrl+c", None))
        assert read == ["a", "ctrl+c"]
        assert order.settled
        await order.take(events.Key("b", "b"))
        await queued[0]()
        assert not order.settled
        await _until(lambda: len(queued) == 2)
        await queued[1]()
        assert order.settled
