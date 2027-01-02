"""Chat holds a submit while the Fleet drawer's change runs, and no longer."""

from __future__ import annotations

import threading
from unittest.mock import MagicMock, patch

import pytest

from lilbee.app.services import set_services
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.cli.tui.widgets import fleet_body as fbm
from lilbee.cli.tui.widgets import gpu_fleet_panel as gfp
from lilbee.cli.tui.widgets.fleet_drawer import FleetDrawer
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import await_chat, send_key_burst
from tests._toasts import posted_toasts
from tests.conftest import make_mock_services
from tests.test_tui_fleet import _make_view


@pytest.fixture(autouse=True)
def _chat_setup():
    store = MagicMock()
    store.get_sources.return_value = []
    set_services(make_mock_services(store=store))
    with (
        patch("lilbee.cli.tui.app.chat_ready", return_value=True),
        patch("lilbee.cli.tui.app.embedding_ready", return_value=True),
        patch("lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready", return_value=False),
        patch("lilbee.cli.tui.widgets.model_bar.ModelBar.on_mount"),
    ):
        yield
    set_services(None)


class _HeldChanges:
    """Apply and Auto that each run until the test releases them."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, fails: bool) -> None:
        self.releases: list[threading.Event] = []
        self.messages: list[bool] = []
        self._fails = fails
        monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
        monkeypatch.setattr(fbm, "set_placement", self._change)
        monkeypatch.setattr(fbm, "wait_chat_ready", lambda: None)
        monkeypatch.setattr(gfp, "probe_gpu_stats", lambda devices: {})
        handle = ChatScreen._on_fleet_changing

        def record(screen: ChatScreen, changing: bool) -> None:
            # The call at mount, before any change, is not a change.
            if changing or self.messages:
                self.messages.append(changing)
            handle(screen, changing)

        monkeypatch.setattr(ChatScreen, "_on_fleet_changing", record)

    def _change(self, *_args: object):  # type: ignore[no-untyped-def]
        release = threading.Event()
        self.releases.append(release)
        release.wait(30)
        if self._fails:
            raise RuntimeError("change failed")
        return _make_view()

    def release_all(self) -> None:
        for release in self.releases:
            release.set()


async def _open_drawer(pilot, chat) -> None:  # type: ignore[no-untyped-def]
    await pilot.press("ctrl+g")
    assert await wait_until(pilot, lambda: bool(chat.query(".dev-toggle")), timeout=30.0)
    chat.query_one(FleetDrawer).query(".dev-toggle").first().focus()
    await pilot.pause()


async def _close_drawer(pilot, chat) -> None:  # type: ignore[no-untyped-def]
    await pilot.press("ctrl+g")
    assert await wait_until(pilot, lambda: not chat.query(FleetDrawer), timeout=30.0)


def _held(chat: ChatScreen) -> bool:
    box = chat.query_one("#chat-input")
    return box.disabled and box.placeholder == msg.CHAT_INPUT_RELOADING


async def _assert_free(app: LilbeeApp, pilot, chat: ChatScreen) -> None:  # type: ignore[no-untyped-def]
    """A typed prompt leaves the box on Enter."""
    assert await wait_until(pilot, lambda: not app.fleet_changing, timeout=30.0)
    box = chat.query_one("#chat-input")
    assert not box.disabled
    box.focus()
    await pilot.pause()
    await pilot.press("h", "i")
    assert box.value == "hi"
    await pilot.press("enter")
    assert await wait_until(pilot, lambda: box.value == "", timeout=30.0)


@pytest.mark.parametrize("fails", [False, True], ids=["succeeds", "fails"])
@pytest.mark.parametrize("drawer", ["open", "closed", "closed-at-once", "reopened"])
@pytest.mark.parametrize("key", ["ctrl+x", "ctrl+s"], ids=["auto", "apply"])
@pytest.mark.asyncio
async def test_chat_is_free_once_the_change_ends(
    monkeypatch: pytest.MonkeyPatch, key: str, drawer: str, fails: bool
) -> None:
    changes = _HeldChanges(monkeypatch, fails=fails)
    app = LilbeeApp()
    async with app.run_test(size=(160, 45)) as pilot:
        chat = await await_chat(app, pilot)
        try:
            await _open_drawer(pilot, chat)
            if drawer == "closed-at-once":
                send_key_burst(app, key, "ctrl+g")
            else:
                await pilot.press(key)
            assert await wait_until(pilot, lambda: len(changes.releases) == 1, timeout=30.0)
            if drawer in ("closed", "reopened"):
                await _close_drawer(pilot, chat)
            if drawer == "reopened":
                await _open_drawer(pilot, chat)
            if drawer == "closed-at-once":
                assert await wait_until(pilot, lambda: not chat.query(FleetDrawer), timeout=30.0)
            assert await wait_until(pilot, lambda: _held(chat), timeout=30.0)
        finally:
            changes.release_all()
        # A closed drawer cancels its workers, so the end of the hold is the sign of the end.
        if drawer in ("closed", "closed-at-once"):
            box = chat.query_one("#chat-input")
            assert await wait_until(pilot, lambda: app.focused is box, timeout=30.0)
        await _assert_free(app, pilot, chat)
        # Posted toasts, not live ones: a slow host lets a toast expire before this read.
        assert [note.message for note in posted_toasts()] == (["change failed"] if fails else [])
        assert changes.messages == [True, False]


@pytest.mark.asyncio
async def test_a_drawer_opened_during_a_change_starts_no_second_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    changes = _HeldChanges(monkeypatch, fails=False)
    app = LilbeeApp()
    async with app.run_test(size=(160, 45)) as pilot:
        chat = await await_chat(app, pilot)
        try:
            await _open_drawer(pilot, chat)
            await pilot.press("ctrl+x")
            assert await wait_until(pilot, lambda: len(changes.releases) == 1, timeout=30.0)
            await _close_drawer(pilot, chat)
            await _open_drawer(pilot, chat)
            await pilot.press("ctrl+x")
            await pilot.pause()
            assert len(changes.releases) == 1
            assert _held(chat)
        finally:
            changes.release_all()
        await _assert_free(app, pilot, chat)
        assert changes.messages == [True, False]
