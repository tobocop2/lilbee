"""Chat holds a submit for each Fleet change, and the Fleet screen ends on the true placement."""

from __future__ import annotations

import threading
from unittest.mock import MagicMock, patch

import pytest
from textual.widgets import Input, Static, TextArea

from lilbee.app.services import set_services
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.widgets import fleet_body as fbm
from lilbee.cli.tui.widgets import gpu_fleet_panel as gfp
from lilbee.cli.tui.widgets.drawer import drawer_holding
from lilbee.cli.tui.widgets.fleet_drawer import FleetDrawer
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import await_chat
from tests.conftest import make_mock_services
from tests.test_tui_fleet import FleetTestApp, _make_view, _make_view_rerank

_FROM_TAB = "fleet-tab"
_OVER_CHAT = "drawer-over-chat"
_OVER_TASKS = "drawer-over-tasks"
_STARTS = [_FROM_TAB, _OVER_CHAT, _OVER_TASKS]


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


class _HeldFleet:
    """A fleet whose changes and loads run until the test releases them."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, fails: bool = False) -> None:
        self.changes: list[threading.Event] = []
        self.loads = 0
        self.held_load = 1
        self.first_load = threading.Event()
        self.first_load.set()
        self.view = _make_view()
        self._fails = fails
        monkeypatch.setattr(fbm, "get_placement", self._load)
        monkeypatch.setattr(fbm, "refresh_saved_placement", lambda: None)
        monkeypatch.setattr(fbm, "set_placement", self._change)
        monkeypatch.setattr(fbm, "wait_chat_ready", lambda: None)
        monkeypatch.setattr(gfp, "probe_gpu_stats", lambda devices: {})

    def _load(self):  # type: ignore[no-untyped-def]
        self.loads += 1
        view = self.view
        if self.loads == self.held_load:
            self.first_load.wait(30)
        return view

    def _change(self, *_args: object):  # type: ignore[no-untyped-def]
        release = threading.Event()
        self.changes.append(release)
        release.wait(30)
        if self._fails:
            raise RuntimeError("change failed")
        self.view = _make_view_rerank()
        return self.view

    def release_all(self) -> None:
        self.first_load.set()
        for release in self.changes:
            release.set()


async def _go_to(app: LilbeeApp, pilot, view: str) -> None:  # type: ignore[no-untyped-def]
    if app.active_view != view and isinstance(app.focused, (Input, TextArea)):
        await pilot.press("escape")
    for _ in range(len(msg.get_nav_views())):
        if app.active_view == view:
            break
        before = app.active_view
        await pilot.press("right_square_bracket")
        assert await wait_until(
            pilot, lambda seen=before: app.active_view != seen and not app._switching, timeout=30.0
        )
    assert app.active_view == view


def _bodies(app: LilbeeApp):  # type: ignore[no-untyped-def]
    return app.screen.query(fbm.FleetBody)


async def _focus_drawer(app: LilbeeApp, pilot) -> None:  # type: ignore[no-untyped-def]
    """Focus the Auto pill of the drawer, which stays enabled during a change."""

    def focused() -> bool:
        if drawer_holding(app.focused) is None:
            app.screen.query_one(FleetDrawer).query_one("#cmd-auto").focus()
        return drawer_holding(app.focused) is not None

    assert await wait_until(pilot, focused, timeout=30.0)


async def _open_drawer(app: LilbeeApp, pilot) -> None:  # type: ignore[no-untyped-def]
    await pilot.press("ctrl+g")
    assert await wait_until(pilot, lambda: bool(app.screen.query(FleetDrawer)), timeout=30.0)
    assert await wait_until(pilot, lambda: bool(app.screen.query(".dev-toggle")), timeout=30.0)
    await _focus_drawer(app, pilot)


async def _close_drawer(app: LilbeeApp, pilot) -> None:  # type: ignore[no-untyped-def]
    await pilot.press("ctrl+g")
    assert await wait_until(pilot, lambda: not app.screen.query(FleetDrawer), timeout=30.0)


async def _open_editor(app: LilbeeApp, pilot, start: str) -> None:  # type: ignore[no-untyped-def]
    """Put the focus on a Fleet editor, on the tab or in the drawer."""
    if start == _FROM_TAB:
        await _go_to(app, pilot, "Fleet")
        assert await wait_until(pilot, lambda: bool(app.screen.query(".dev-toggle")), timeout=30.0)
        return
    if start == _OVER_TASKS:
        await _go_to(app, pilot, msg.TASKS_VIEW)
    await _open_drawer(app, pilot)


async def _leave_editor(app: LilbeeApp, pilot, start: str) -> None:  # type: ignore[no-untyped-def]
    if start == _FROM_TAB:
        await _go_to(app, pilot, msg.DEFAULT_VIEW)
    else:
        await _close_drawer(app, pilot)


async def _chat_is_held(app: LilbeeApp, pilot) -> None:  # type: ignore[no-untyped-def]
    await _go_to(app, pilot, msg.DEFAULT_VIEW)
    box = app.screen.query_one("#chat-input")
    assert await wait_until(pilot, lambda: box.disabled, timeout=30.0)
    assert box.placeholder == msg.CHAT_INPUT_RELOADING


async def _chat_is_free(app: LilbeeApp, pilot) -> None:  # type: ignore[no-untyped-def]
    await _go_to(app, pilot, msg.DEFAULT_VIEW)
    box = app.screen.query_one("#chat-input")
    assert await wait_until(pilot, lambda: not box.disabled, timeout=30.0)
    if app.screen.query(FleetDrawer):
        await _close_drawer(app, pilot)
    await pilot.pause()
    if app.focused is not box:
        await pilot.press("i")  # NORMAL mode: i puts the prompt back in INSERT
    assert await wait_until(pilot, lambda: app.focused is box, timeout=30.0)
    await pilot.press("h", "i")
    assert box.value == "hi"
    await pilot.press("enter")
    assert await wait_until(pilot, lambda: box.value == "", timeout=30.0)


def _state(app: LilbeeApp) -> str:
    return str(app.screen.query_one("#placement-state", Static).render())


def _shows_the_rerank_row(app: LilbeeApp) -> bool:
    return bool(app.screen.query("#dev-rerank-0"))


@pytest.mark.parametrize("fails", [False, True], ids=["succeeds", "fails"])
@pytest.mark.parametrize("between", ["stays", "leaves", "comes-back", "presses-again"])
@pytest.mark.parametrize("start", _STARTS)
@pytest.mark.asyncio
async def test_chat_is_held_for_each_change_and_freed_at_its_end(
    monkeypatch: pytest.MonkeyPatch, start: str, between: str, fails: bool
) -> None:
    fleet = _HeldFleet(monkeypatch, fails=fails)
    app = LilbeeApp()
    # Kept here: a slow host lets a toast expire before the test reads the app's list.
    notes: list[str] = []
    notify = app.notify

    def _record(message: str, **kwargs: object) -> None:
        notes.append(message)
        notify(message, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(app, "notify", _record)
    async with app.run_test(size=(160, 45)) as pilot:
        await await_chat(app, pilot)
        try:
            await _open_editor(app, pilot, start)
            await pilot.press("ctrl+x")
            assert await wait_until(pilot, lambda: len(fleet.changes) == 1, timeout=30.0)
            if between == "leaves":
                await _leave_editor(app, pilot, start)
            elif between == "comes-back":
                await _leave_editor(app, pilot, start)
                await _open_editor(app, pilot, start)
                assert _state(app) == msg.FLEET_STATE_REBUILDING
            elif between == "presses-again":
                await pilot.press("ctrl+x")
            await _chat_is_held(app, pilot)
            assert len(fleet.changes) == 1
        finally:
            fleet.release_all()
        await _chat_is_free(app, pilot)
        expected = ["change failed"] if fails else []
        assert notes == expected
        # The editor, wherever it opens next, shows the placement the change ended with.
        await pilot.press("escape")
        if start == _FROM_TAB:
            await _go_to(app, pilot, "Fleet")
        else:
            if not app.screen.query(FleetDrawer):
                await pilot.press("ctrl+g")
        assert await wait_until(pilot, lambda: bool(_bodies(app)), timeout=30.0)
        assert await wait_until(
            pilot,
            lambda: (
                _state(app) != msg.FLEET_STATE_REBUILDING
                and _shows_the_rerank_row(app) is not fails
                and bool(app.screen.query(".dev-toggle"))
            ),
            timeout=30.0,
        )
        assert not app.screen.query_one("#placement-editor").disabled


@pytest.mark.asyncio
async def test_a_waiting_press_keeps_the_rebuilding_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fleet = _HeldFleet(monkeypatch)
    app = LilbeeApp()
    async with app.run_test(size=(160, 45)) as pilot:
        await await_chat(app, pilot)
        try:
            await _open_editor(app, pilot, _OVER_CHAT)
            await pilot.press("ctrl+x")
            assert await wait_until(pilot, lambda: len(fleet.changes) == 1, timeout=30.0)
            # A press that was queued before the editor was disabled arrives now.
            app.screen.query_one("#dev-chat-0", fbm.FleetPill).press()
            await pilot.pause()
            assert _state(app) == msg.FLEET_STATE_REBUILDING
        finally:
            fleet.release_all()
        await _chat_is_free(app, pilot)


@pytest.mark.asyncio
async def test_a_slow_first_load_does_not_draw_over_a_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fleet = _HeldFleet(monkeypatch)
    fleet.first_load.clear()
    app = LilbeeApp()
    async with app.run_test(size=(160, 45)) as pilot:
        await await_chat(app, pilot)
        try:
            await _go_to(app, pilot, "Fleet")
            assert await wait_until(pilot, lambda: fleet.loads == 1, timeout=30.0)
            await pilot.press("ctrl+x")
            assert await wait_until(pilot, lambda: len(fleet.changes) == 1, timeout=30.0)
            fleet.changes[0].set()
            assert await wait_until(pilot, lambda: _shows_the_rerank_row(app), timeout=30.0)
        finally:
            fleet.release_all()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert _shows_the_rerank_row(app)
        await _chat_is_free(app, pilot)


@pytest.mark.asyncio
async def test_a_load_that_outlives_the_change_does_not_draw_over_its_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fleet = _HeldFleet(monkeypatch)
    app = LilbeeApp()
    async with app.run_test(size=(160, 45)) as pilot:
        await await_chat(app, pilot)
        try:
            await _open_editor(app, pilot, _OVER_CHAT)
            await pilot.press("ctrl+x")
            assert await wait_until(pilot, lambda: len(fleet.changes) == 1, timeout=30.0)
            await _close_drawer(app, pilot)
            # The drawer reopened during the change reads the placement from before it.
            fleet.held_load = fleet.loads + 1
            fleet.first_load.clear()
            await pilot.press("ctrl+g")
            assert await wait_until(pilot, lambda: fleet.loads == fleet.held_load, timeout=30.0)
            fleet.changes[0].set()
            assert await wait_until(pilot, lambda: _shows_the_rerank_row(app), timeout=30.0)
        finally:
            fleet.release_all()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert _shows_the_rerank_row(app)


@pytest.mark.asyncio
async def test_a_change_that_ends_while_the_editor_closes_draws_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fleet = _HeldFleet(monkeypatch)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        assert await wait_until(pilot, lambda: bool(app.screen.query(".dev-toggle")), timeout=30.0)
        try:
            await pilot.press("ctrl+x")
            assert await wait_until(pilot, lambda: len(fleet.changes) == 1, timeout=30.0)
            body = app.screen.query_one(fbm.FleetBody)
            removal = body.remove()
            app.end_fleet_change(_make_view_rerank(), None)
            await removal
        finally:
            fleet.release_all()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.is_running
        assert not app.fleet_changing


async def test_a_draw_that_fails_at_the_end_of_a_change_says_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fleet = _HeldFleet(monkeypatch)
    app = LilbeeApp()
    said: list[str] = []
    async with app.run_test(size=(160, 45)) as pilot:
        await await_chat(app, pilot)
        notify = app.notify

        def record(message: str, **kwargs: object) -> None:
            said.append(message)
            notify(message, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(app, "notify", record)

        def fail(*_args: object) -> None:
            raise ValueError("the view cannot be drawn")

        try:
            await _open_editor(app, pilot, _OVER_CHAT)
            await pilot.press("ctrl+x")
            assert await wait_until(pilot, lambda: len(fleet.changes) == 1, timeout=30.0)
            monkeypatch.setattr(fbm.FleetBody, "_render_saved", fail)
        finally:
            fleet.release_all()
        assert await wait_until(pilot, lambda: "the view cannot be drawn" in said, timeout=30.0)
        assert not app.screen.query_one("#placement-editor").disabled
        await _chat_is_free(app, pilot)
