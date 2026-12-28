"""Changes and key presses while a Settings tab fills."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from unittest.mock import patch

import pytest
from textual import events
from textual.app import App
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Select, Static, TabbedContent
from textual.widgets._select import SelectCurrent

from lilbee.app.themes import DARK_THEMES
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.settings_widgets import SettingRow
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.core.config import cfg
from lilbee.core.config.resolve import builtin_value
from tests._async_wait import comes, subtree_mounted, wait_until
from tests._lilbee_app_test_host import settle_workers
from tests._settings_test_app import LazySettingsTestApp
from tests._tui_screen_fixtures import (  # noqa: F401
    _isolated_cfg,
    _patch_chat_setup,
    _settings_gates_open,
    mock_svc,
)

_PANE = "settings-tab-display"
# The longest a test waits for one step. A held widget stays unfinished no longer than this.
_ACT_S = 30.0
# How long a widget stays unfinished after an exit starts.
_HOLD_S = 2.0
_KEY_CHARACTERS = {"q": "q", "greater_than_sign": ">", "less_than_sign": "<"}


@dataclass
class _Hold:
    """One widget whose compose stalls until the test releases it."""

    widget_type: type[Widget]
    is_target: Callable[[Widget], bool]
    entered: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)


def _row_of(key: str) -> _Hold:
    return _Hold(SettingRow, lambda widget: widget.id == f"row-{key}")


def _dropdown_of(key: str) -> _Hold:
    return _Hold(SelectCurrent, lambda widget: widget.parent.name == key)


@contextlib.contextmanager
def _held_compose(*holds: _Hold) -> Iterator[None]:
    """Stall the first compose of each hold's widget until its release."""

    def stalled(widget_type: type[Widget]):
        compose = widget_type._compose

        async def run(widget: Widget) -> None:
            for hold in holds:
                if (
                    hold.widget_type is widget_type
                    and not hold.entered.is_set()
                    and hold.is_target(widget)
                ):
                    hold.entered.set()
                    # The bound only ends a test that failed before its release.
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(hold.release.wait(), _ACT_S)
            await compose(widget)

        return patch.object(widget_type, "_compose", run)

    with contextlib.ExitStack() as patches:
        for widget_type in {hold.widget_type for hold in holds}:
            patches.enter_context(stalled(widget_type))
        try:
            yield
        finally:
            for hold in holds:
                hold.release.set()


async def _within_reach(event: asyncio.Event, what: str) -> None:
    try:
        await asyncio.wait_for(event.wait(), _ACT_S)
    except TimeoutError:
        pytest.fail(what)


async def _until(condition: Callable[[], bool], what: str) -> None:
    """Poll without a pause of the pilot, which waits for the held widget too."""
    deadline = time.monotonic() + _ACT_S
    while not condition():
        if time.monotonic() > deadline:
            pytest.fail(what)
        await asyncio.sleep(0.02)


class _LastInOrder(set[str]):
    """A set of changed keys that yields *last* after every other key."""

    def __init__(self, last: str) -> None:
        super().__init__()
        self._last = last

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(super().__iter__(), key=lambda key: key == self._last))


async def _change(app: App, key: str, value: str) -> None:
    """Change a setting, and return once the Settings screen has acted on it."""
    await _change_together(app, {key: value})


async def _change_together(app: App, changes: dict[str, str]) -> None:
    """Change settings in one step, and return once the Settings screen has acted on them."""
    screen = app.screen
    acted = asyncio.Event()

    def apply() -> None:
        for key, value in changes.items():
            assert app.set_setting(key, value, ask_rebuild=False)
        # The screen takes the change first, then queues its repaint ahead of this mark.
        screen.call_next(screen.call_after_refresh, acted.set)

    app.call_later(apply)
    await _within_reach(acted, f"the screen never acted on the change of {list(changes)}")


def _open(app: App, pane_id: str) -> None:
    app.screen.query_one("#settings-tabs", TabbedContent).active = pane_id


def _post_key(app: App, key: str) -> None:
    app.post_message(events.Key(key, _KEY_CHARACTERS.get(key)))


def _other_themes() -> list[str]:
    return [theme for theme in DARK_THEMES if theme != cfg.theme]


def _dropdown_setting(screen: Screen, pane_ids: list[str]) -> tuple[str, str, str]:
    """The first pane of *pane_ids* with a dropdown, its key, and a value it does not have."""
    for pane_id in pane_ids:
        group = screen._pane_groups.get(pane_id)
        for key, defn in group.items if group else []:
            if defn.choices and len(defn.choices) > 1 and defn.writable and not defn.advanced:
                current = str(getattr(cfg, key))
                return pane_id, key, next(str(c) for c in defn.choices if str(c) != current)
    pytest.fail(f"no dropdown setting in {pane_ids}")


def _rows_show(screen: Screen, values: dict[str, str]) -> bool:
    """Whether each row in *values* is mounted and shows its value as a user value."""
    for key, value in values.items():
        rows = screen.query(f"#row-{key}")
        if not rows or not subtree_mounted(rows.first()):
            return False
        title = str(screen.query_one(f"#row-{key} .setting-title", Static).render())
        if screen.query_one(f"#ed-{key}", Select).value != value:
            return False
        if msg.SETTINGS_SOURCE_USER_PILL not in title:
            return False
    return True


async def _shows(pilot, screen: Screen, values: dict[str, str]) -> None:
    """Wait until the screen is mounted and each row in *values* shows its value."""
    await settle_workers(pilot)

    def shown() -> bool:
        return subtree_mounted(screen) and _rows_show(screen, values)

    assert await wait_until(pilot, shown), {
        key: [select.value for select in screen.query(f"#ed-{key}").results(Select)]
        for key in values
    }


@pytest.mark.parametrize("held", [_row_of, _dropdown_of], ids=["no editor yet", "no label yet"])
async def test_a_change_while_a_tab_fills_reaches_its_rows(held) -> None:
    theme = _other_themes()[0]
    hold = held("theme")
    app = LazySettingsTestApp()
    with _held_compose(hold):
        async with app.run_test(size=(120, 40)) as pilot:
            await settle_workers(pilot)
            screen = app.screen
            _open(app, _PANE)
            await _within_reach(hold.entered, "the held widget never composed")
            await _change(app, "theme", theme)
            hold.release.set()
            await _shows(pilot, screen, {"theme": theme})


@pytest.mark.parametrize("opened", ["before the change", "after the change"])
async def test_a_change_around_a_tab_fill_shows_in_its_rows(opened: str) -> None:
    theme = _other_themes()[0]
    app = LazySettingsTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await settle_workers(pilot)
        screen = app.screen
        if opened == "before the change":
            _open(app, _PANE)
            await settle_workers(pilot)
        await _change(app, "theme", theme)
        _open(app, _PANE)
        await _shows(pilot, screen, {"theme": theme})


async def test_the_last_of_two_changes_in_one_fill_shows() -> None:
    first, last = _other_themes()[:2]
    hold = _dropdown_of("theme")
    app = LazySettingsTestApp()
    with _held_compose(hold):
        async with app.run_test(size=(120, 40)) as pilot:
            await settle_workers(pilot)
            screen = app.screen
            _open(app, _PANE)
            await _within_reach(hold.entered, "the held widget never composed")
            await _change(app, "theme", first)
            await _change(app, "theme", last)
            hold.release.set()
            await _shows(pilot, screen, {"theme": last})


@pytest.mark.parametrize("released_first", ["the first tab", "the second tab"])
@pytest.mark.parametrize("changed", ["before the second tab opens", "after both tabs open"])
@pytest.mark.parametrize("second", ["an earlier tab", "a later tab"])
async def test_a_second_tab_opened_during_a_fill_takes_the_changes(
    second: str, changed: str, released_first: str
) -> None:
    theme = _other_themes()[0]
    app = LazySettingsTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await settle_workers(pilot)
        screen = app.screen
        panes = screen._pane_ids
        at = panes.index(_PANE)
        side = panes[1:at] if second == "an earlier tab" else panes[at + 1 :]
        pane_id, key, value = _dropdown_setting(screen, side)
        first_hold, second_hold = _dropdown_of("theme"), _dropdown_of(key)
        with _held_compose(first_hold, second_hold):
            _open(app, _PANE)
            await _within_reach(first_hold.entered, "the first tab never composed")
            if changed == "before the second tab opens":
                await _change(app, key, value)
                await _change(app, "theme", theme)
            _open(app, pane_id)
            await _within_reach(second_hold.entered, "the second tab never composed")
            if changed == "after both tabs open":
                await _change(app, key, value)
                await _change(app, "theme", theme)
            holds = [first_hold, second_hold]
            if released_first == "the second tab":
                holds.reverse()
            holds[0].release.set()
            released = {"theme": theme} if released_first == "the first tab" else {key: value}
            await _until(
                lambda: _rows_show(screen, released),
                "the released tab never showed the change while the other filled",
            )
            holds[1].release.set()
            await _shows(pilot, screen, {"theme": theme, key: value})


async def test_one_change_of_a_filled_and_a_filling_tab_repaints_the_filled_row() -> None:
    theme = _other_themes()[0]
    hold = _dropdown_of("theme")
    app = LazySettingsTestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await settle_workers(pilot)
        screen = app.screen
        panes = screen._pane_ids
        pane_id, key, value = _dropdown_setting(screen, panes[panes.index(_PANE) + 1 :])
        _open(app, pane_id)
        await _shows(pilot, screen, {})
        with _held_compose(hold):
            _open(app, _PANE)
            await _within_reach(hold.entered, "the held widget never composed")
            # The repaint takes the key of the filling tab first.
            screen._stale_source_keys = _LastInOrder(key)
            await _change_together(app, {"theme": theme, key: value})
            await _until(
                lambda: _rows_show(screen, {key: value}),
                "the filled tab never showed its change",
            )
            hold.release.set()
            await _shows(pilot, screen, {"theme": theme, key: value})


@pytest.mark.parametrize("changed", [True, False], ids=["changed", "unchanged"])
@pytest.mark.parametrize("key", ["escape", "q", "greater_than_sign", "less_than_sign"])
async def test_a_leaving_key_acts_while_a_tab_fills(key: str, changed: bool) -> None:
    theme = _other_themes()[0]
    hold = _dropdown_of("theme")
    app = LazySettingsTestApp()
    with _held_compose(hold):
        async with app.run_test(size=(120, 40)) as pilot:
            await settle_workers(pilot)
            # A back key opens the chat screen, which this host does not install.
            app.install_screen(Screen(), "chat")
            settings = app.screen
            tabs = settings.query_one("#settings-tabs", TabbedContent)
            tabs.active = _PANE
            await _within_reach(hold.entered, "the held widget never composed")
            if changed:
                await _change(app, "theme", theme)
            _post_key(app, key)
            await _until(
                lambda: app.screen is not settings or tabs.active != _PANE,
                f"{key} did not act while the tab filled",
            )
            assert not hold.release.is_set()
            # The tab finishes its fill after the user left it.
            hold.release.set()
            await settle_workers(pilot)
            assert not await comes(pilot, lambda: not app.is_running)
    assert app.return_code is None


async def test_reset_all_while_a_tab_fills_shows_the_defaults() -> None:
    theme = _other_themes()[0]
    default = str(builtin_value("theme"))
    hold = _dropdown_of("theme")
    app = LazySettingsTestApp()
    with _held_compose(hold):
        async with app.run_test(size=(120, 40)) as pilot:
            await settle_workers(pilot)
            screen = app.screen
            await _change(app, "theme", theme)
            _open(app, _PANE)
            await _within_reach(hold.entered, "the held widget never composed")
            _post_key(app, "ctrl+shift+r")
            await _until(
                lambda: isinstance(app.screen, ConfirmDialog) and subtree_mounted(app.screen),
                "the reset dialog never opened",
            )
            _post_key(app, "y")
            await _until(
                lambda: app.screen is screen and cfg.theme == default, "the reset never ran"
            )
            hold.release.set()
            await settle_workers(pilot)
            assert await wait_until(
                pilot,
                lambda: (
                    subtree_mounted(screen)
                    and screen.query_one("#ed-theme", Select).value == default
                ),
            )


@pytest.mark.parametrize("how", ["exit", "shutdown", "shutdown under a dialog"])
async def test_an_app_that_ends_while_a_changed_tab_fills_is_clean(how: str) -> None:
    theme = _other_themes()[0]
    hold = _dropdown_of("theme")
    app = LazySettingsTestApp()
    with _held_compose(hold):
        async with app.run_test(size=(120, 40)) as pilot:
            await settle_workers(pilot)
            _open(app, _PANE)
            await _within_reach(hold.entered, "the held widget never composed")
            await _change(app, "theme", theme)
            if how == "shutdown under a dialog":
                dialog = ConfirmDialog(title="t", message="m")
                app.call_later(app.push_screen, dialog)
                await _until(
                    lambda: app.screen is dialog and subtree_mounted(dialog),
                    "the dialog never opened",
                )
            if how == "exit":
                app.exit()
            # The end of the app must find the widget still unfinished.
            asyncio.get_running_loop().call_later(_HOLD_S, hold.release.set)
    assert app.return_code in (None, 0)
