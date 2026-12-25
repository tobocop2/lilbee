"""A screen's queued callbacks run only while the screen is on the stack or installed."""

from __future__ import annotations

import asyncio

import pytest
from textual.app import ComposeResult
from textual.screen import ModalScreen, Screen
from textual.widget import Widget
from textual.widgets import Footer

from lilbee.cli.tui.mount_guard import CallWhileOpen
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.profile_library import ProfileLibrary
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.cli.tui.widgets.status_bar import ViewTabs
from tests._async_wait import wait_until
from tests._held_callbacks import HeldCallbacks
from tests._lilbee_app_test_host import LilbeeAppHost


class _Host(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield Footer()


class _Recorder(CallWhileOpen, Screen[None]):
    pass


class _RecorderWidget(CallWhileOpen, Widget):
    pass


@pytest.mark.parametrize(
    ("installed", "runs"), [(False, False), (True, True)], ids=["closed", "kept-installed"]
)
async def test_a_screen_left_behind_runs_callbacks_only_while_it_is_kept(
    monkeypatch: pytest.MonkeyPatch, installed: bool, runs: bool
) -> None:
    app = _Host()
    async with app.run_test() as pilot:
        screen = _Recorder()
        if installed:
            app.install_screen(screen, name="recorder")
        await app.push_screen(screen)
        calls: list[str] = []

        async def record(value: str) -> None:
            await asyncio.sleep(0)
            calls.append(value)

        held = HeldCallbacks(monkeypatch, _Recorder)
        screen.call_after_refresh(record, "late")
        assert await wait_until(pilot, lambda: "record" in held.names)
        await app.pop_screen()
        if not installed:
            assert await wait_until(pilot, lambda: not screen.is_attached)
        await held.run(app, pilot)
        assert calls == (["late"] if runs else [])


async def test_a_screen_that_is_leaving_runs_no_callback_while_still_attached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _Host()
    async with app.run_test() as pilot:
        screen = _Recorder()
        await app.push_screen(screen)
        calls: list[str] = []
        held = HeldCallbacks(monkeypatch, _Recorder)
        screen.call_after_refresh(calls.append, "late")
        assert await wait_until(pilot, lambda: "append" in held.names)
        leaving = app.pop_screen()
        assert screen.is_attached
        held.call_now()
        await leaving
        assert calls == []


async def test_a_widget_removed_from_an_open_screen_runs_no_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _Host()
    async with app.run_test() as pilot:
        screen = _Recorder()
        await app.push_screen(screen)
        widget = _RecorderWidget()
        await screen.mount(widget)
        calls: list[str] = []
        held = HeldCallbacks(monkeypatch, _Recorder)
        widget.call_after_refresh(calls.append, "late")
        assert await wait_until(pilot, lambda: "append" in held.names)
        await widget.remove()
        await held.run(app, pilot)
        assert calls == []
        assert app.return_code is None


async def test_a_queued_callback_gets_its_positional_and_keyword_arguments() -> None:
    app = _Host()
    async with app.run_test() as pilot:
        screen = _Recorder()
        await app.push_screen(screen)
        calls: list[tuple[str, str]] = []

        def record(first: str, *, second: str) -> None:
            calls.append((first, second))

        screen.call_after_refresh(record, "positional", second="keyword")
        assert await wait_until(pilot, lambda: bool(calls))
        assert calls == [("positional", "keyword")]


@pytest.mark.parametrize("covered", [False, True], ids=["shown", "under-a-dialog"])
async def test_an_open_view_tab_strip_runs_its_first_paint(
    monkeypatch: pytest.MonkeyPatch, covered: bool
) -> None:
    app = _Host()
    async with app.run_test() as pilot:
        screen = _Recorder()
        await app.push_screen(screen)
        held = HeldCallbacks(monkeypatch, _Recorder)
        strip = ViewTabs()
        await screen.mount(strip)
        assert await wait_until(pilot, lambda: "_refresh" in held.names)
        await app.workers.wait_for_complete()
        await pilot.pause()
        if covered:
            await app.push_screen(ConfirmDialog("Title", "Text"))
        painted: list[bool] = []
        monkeypatch.setattr(strip, "_update_trailing", lambda: painted.append(True))
        await held.run(app, pilot)
        assert painted == [True]


@pytest.mark.parametrize(
    ("node", "base"),
    [(CatalogScreen, Screen), (ProfileLibrary, ModalScreen), (ViewTabs, Widget)],
)
def test_the_mixin_keeps_the_base_class_styles(node: type[Widget], base: type[Widget]) -> None:
    assert base.__name__ in node._css_type_names
