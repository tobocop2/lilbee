"""Tab walks every focusable widget on every TUI screen.

Universal Tab navigation contract: pressing Tab on any non-input widget
advances focus through every selectable widget, then wraps. Text inputs
are a documented carve-out: in chat input, search inputs, and editor
fields, Tab inserts a literal tab character so users can type tabs in
messages or settings. To leave a focused input, press Escape (chat) or
click out (search/editor).

These tests drive a real ``LilbeeApp`` through each top-level screen,
walk the chain by pressing Tab from a non-input start widget, and
assert the chain visits the expected widgets. They also assert the
text-input carve-out: Tab pressed inside chat input inserts ``\\t``
without advancing focus.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
from textual.widgets import Input, TextArea

from conftest import TEST_EMBED_REF, TEST_LOCAL_REF
from lilbee.cli.tui.app import LilbeeApp
from lilbee.core.config import cfg
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import await_chat
from tests._lilbee_app_test_host import ready_services as _ready_services
from tests._settings_test_app import populate_every_pane
from tests.conftest import make_hf_client


@pytest.fixture(autouse=True)
def _gate_releases_at_once():
    """Bind a ready chat role so the startup gate hands over on mount."""
    with _ready_services():
        yield


@pytest.fixture(autouse=True)
def _isolated_cfg(tmp_path) -> Any:
    snapshot = cfg.model_copy()
    cfg.data_dir = tmp_path / "data"
    cfg.data_root = tmp_path
    cfg.documents_dir = tmp_path / "documents"
    cfg.models_dir = tmp_path / "models"
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    cfg.chat_model = TEST_LOCAL_REF
    cfg.embedding_model = TEST_EMBED_REF
    cfg.wiki = False
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.documents_dir.mkdir(parents=True, exist_ok=True)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    cfg.lancedb_dir.mkdir(parents=True, exist_ok=True)
    yield
    for field_name in type(snapshot).model_fields:
        setattr(cfg, field_name, getattr(snapshot, field_name))


@pytest.fixture(autouse=True)
def _mock_services() -> Any:
    from lilbee.app.services import set_services

    mock_svc = mock.MagicMock()
    mock_svc.hf_client = make_hf_client()
    mock_svc.provider.list_models.return_value = []
    mock_svc.provider.embed_train_window.return_value = None
    mock_svc.searcher._embedder.embedding_available.return_value = True
    set_services(mock_svc)
    try:
        yield mock_svc
    finally:
        set_services(None)


@pytest.fixture(autouse=True)
def _patch_chat_setup() -> Any:
    with (
        mock.patch(
            "lilbee.cli.tui.app.chat_ready",
            return_value=True,
        ),
        mock.patch(
            "lilbee.cli.tui.app.embedding_ready",
            return_value=True,
        ),
        mock.patch(
            "lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready",
            return_value=True,
        ),
    ):
        yield


_WAIT_TIMEOUT_S = 5.0


async def _wait(pilot: Any, predicate: Callable[[], bool]) -> bool:
    """Wait for *predicate* on the shared wall-clock budget; return whether it held."""
    return await wait_until(pilot, predicate, timeout=_WAIT_TIMEOUT_S)


async def _walk_tab_chain(
    app: LilbeeApp,
    pilot: Any,
    max_presses: int = 60,
    stop_at: tuple[str, ...] = (),
) -> list[str]:
    """Press Tab up to ``max_presses`` times; return the focused widget id chain.

    Stops early when the same widget instance is focused twice (a full
    cycle), or when the focused widget's id or class name is in
    ``stop_at``. Each entry in the returned list is the focused widget's
    id or class name; multiple unnamed widgets of the same class produce
    duplicate entries, which is intentional.
    """
    chain: list[str] = []
    seen_ids: set[int] = set()
    for _ in range(max_presses):
        focused = app.focused
        if focused is None:
            break
        if id(focused) in seen_ids:
            break
        seen_ids.add(id(focused))
        marker = focused.id if focused.id else type(focused).__name__
        chain.append(marker)
        if marker in stop_at:
            break
        await pilot.press("tab")
        # Focus moves on a later message-loop tick; wait for it to leave the widget.
        moved = await _wait(pilot, lambda current=focused: app.focused is not current)
        # A text input keeps focus on Tab (it inserts a tab character): the walk ends there.
        if isinstance(focused, (Input, TextArea)):
            if not moved:
                break
        else:
            assert moved, f"focus did not move from {marker}"
    return chain


def _focusing(widget: Any) -> Callable[[], bool]:
    """Return a predicate that asks *widget* for focus once, then reports whether it holds it."""
    asked = False

    def holds_focus() -> bool:
        nonlocal asked
        if not asked and not widget.has_focus and widget.focusable:
            asked = True
            widget.focus()
        return widget.has_focus

    return holds_focus


def _snapshot_landed(selects: Iterable[Any]) -> bool:
    """Whether a profile dropdown holds what the snapshot load wrote.

    A new Select reports ``Select.NULL`` until its own Mount event runs, and ``Select.NULL`` is
    truthy. Only the load writes a profile name, or disables the dropdown when the scan fails.
    """
    return any((isinstance(s.value, str) and bool(s.value)) or s.disabled for s in selects)


async def _await_profile_snapshot(pilot: Any, screen: Any) -> None:
    """Wait for the Profile pane's snapshot, so the focus stops are final.

    The snapshot loads on a thread and then enables the Select and shows or hides the pane's
    buttons. The pane has 8 focus stops before it lands and 4 after.
    """
    from textual.widgets import Select

    from lilbee.cli.tui.screens.profile_tab import PROFILE_SELECT_ID

    def landed() -> bool:
        return _snapshot_landed(screen.query(f"#{PROFILE_SELECT_ID}").results(Select))

    assert await _wait(pilot, landed), "the profile snapshot never landed"


async def _show_view(app: LilbeeApp, pilot: Any, view: str, screen_type: type) -> None:
    """Switch to *view* and wait until its screen is current and holds focus."""
    app.switch_view(view)
    assert await _wait(
        pilot, lambda: isinstance(app.screen, screen_type) and app.focused is not None
    ), f"{view} never took focus: screen={app.screen!r} focused={app.focused!r}"


async def test_chat_tab_chain_includes_view_tabs() -> None:
    """Tab walk from a view tab on ChatScreen visits every focusable widget.

    Starts the walk from the chat view tab so chat input's literal-tab
    carve-out doesn't terminate the chain early.
    """
    from lilbee.cli.tui.widgets.status_bar import ViewTabs

    app = LilbeeApp()
    async with app.run_test(size=(160, 48)) as pilot:
        await await_chat(app, pilot)
        view_tabs = app.screen.query_one(ViewTabs)
        # Chat's auto-focus lands on the input around the handover; pin the
        # walk's starting point or Tab becomes a literal character immediately.
        chat_tab = view_tabs.query_one("#view-tab-chat")

        assert await _wait(pilot, _focusing(chat_tab)), "chat view tab never took focus"
        chain = await _walk_tab_chain(app, pilot, max_presses=40)
        for view in ("view-tab-chat", "view-tab-catalog", "view-tab-settings"):
            assert view in chain, f"Tab walk missed {view}: {chain}"


async def test_chat_input_tab_inserts_literal_tab() -> None:
    """Tab pressed while chat input has focus inserts ``\\t``, not focus_next.

    Mirrors a typical text-editor contract: Tab is a literal character
    inside the prompt so users can paste indented code or type tabs.
    """
    from lilbee.cli.tui.widgets.chat_input import ChatInput

    app = LilbeeApp()
    async with app.run_test(size=(160, 48)) as pilot:
        await await_chat(app, pilot)
        inp = app.screen.query_one("#chat-input", ChatInput)
        inp.focus()
        inp.value = "hello"
        assert await _wait(pilot, lambda: app.focused is inp), "chat input never took focus"
        await pilot.press("tab")
        await _wait(pilot, lambda: inp.value == "hello\t")
        assert inp.value == "hello\t", f"Tab did not insert: {inp.value!r}"
        assert app.focused is inp, "Focus moved away from chat input on Tab"


@pytest.mark.timeout(120)
async def test_settings_tab_chain_visits_group_tabs_widget() -> None:
    """Tab from SettingsScreen visits the group Tabs strip."""
    from lilbee.cli.tui.screens.settings import SettingsScreen

    app = LilbeeApp()
    async with app.run_test(size=(160, 48)) as pilot:
        await await_chat(app, pilot)
        await _show_view(app, pilot, "Settings", SettingsScreen)
        chain = await _walk_tab_chain(app, pilot, max_presses=80, stop_at=("ContentTabs", "Tabs"))
        assert any(name in chain for name in ("ContentTabs", "Tabs")), (
            f"Tabs widget missing from {chain}"
        )


def test_unmounted_profile_select_has_not_landed() -> None:
    """A Select that has not run its Mount event holds ``Select.NULL``, which is no snapshot."""
    from textual.widgets import Select

    fresh: Select[str] = Select([("", "")], allow_blank=False)
    assert fresh.value is Select.NULL
    assert not _snapshot_landed([fresh])


@pytest.mark.parametrize(
    ("value", "disabled"),
    [("default", False), ("", True)],
    ids=["loaded", "failed-scan"],
)
def test_loaded_or_failed_profile_select_has_landed(value: str, disabled: bool) -> None:
    """The load writes a profile name, or disables the dropdown when the scan fails."""
    stand_in = SimpleNamespace(value=value, disabled=disabled)
    assert _snapshot_landed([stand_in])


async def test_settings_tab_rolls_over_to_next_pane() -> None:
    """Tab past the last editor in a pane activates the next group tab."""
    from textual.widgets import TabbedContent

    from lilbee.cli.tui.screens.settings import SettingsScreen, _LazyGroupBody

    app = LilbeeApp()
    async with app.run_test(size=(160, 48)) as pilot:
        await await_chat(app, pilot)
        await _show_view(app, pilot, "Settings", SettingsScreen)
        screen = app.screen
        assert isinstance(screen, SettingsScreen)
        populate_every_pane(screen)
        tabs = screen.query_one(TabbedContent)
        starting_pane = tabs.active
        body = screen.query_one(f"#{starting_pane}-body", _LazyGroupBody)

        def _focusables() -> list[Any]:
            return [w for w in screen.focus_chain if body in w.ancestors]

        await _await_profile_snapshot(pilot, screen)
        assert await _wait(pilot, lambda: bool(_focusables())), (
            "active pane should expose at least one focusable"
        )
        last = _focusables()[-1]
        assert await _wait(pilot, _focusing(last)), "last field never focused"
        await pilot.press("tab")
        await _wait(pilot, lambda: tabs.active != starting_pane)
        assert tabs.active != starting_pane, (
            f"Tab from last field should activate the next pane (still {tabs.active})"
        )


async def test_settings_tab_advances_within_pane() -> None:
    """Tab from a non-last field moves focus to the next field in the same pane.

    Counterpart to ``test_settings_tab_rolls_over_to_next_pane``: that test
    exercises the boundary path (`next_index` out of range, advance the
    active tab); this one covers the inner path where ``next_index`` stays
    within ``focusables`` and ``focusables[next_index].focus()`` fires
    without changing the active pane.
    """
    from textual.widgets import TabbedContent

    from lilbee.cli.tui.screens.settings import SettingsScreen, _LazyGroupBody

    app = LilbeeApp()
    async with app.run_test(size=(160, 48)) as pilot:
        await await_chat(app, pilot)
        await _show_view(app, pilot, "Settings", SettingsScreen)
        screen = app.screen
        assert isinstance(screen, SettingsScreen)
        populate_every_pane(screen)
        tabs = screen.query_one(TabbedContent)
        starting_pane = tabs.active
        body = screen.query_one(f"#{starting_pane}-body", _LazyGroupBody)

        # Tab walks the visible fields; the Select's hidden overlay is focusable but is no stop.
        def _focusables() -> list[Any]:
            return [w for w in screen.focus_chain if body in w.ancestors]

        await _await_profile_snapshot(pilot, screen)
        assert await _wait(pilot, lambda: len(_focusables()) >= 2), (
            "pane needs at least two focusables to test mid-pane move"
        )
        focusables = _focusables()
        assert await _wait(pilot, _focusing(focusables[0])), "first field never focused"
        await pilot.press("tab")
        await _wait(pilot, lambda: app.focused is focusables[1])
        assert tabs.active == starting_pane, (
            f"Tab from a non-last field should keep the same pane, got {tabs.active}"
        )
        assert app.focused is focusables[1], (
            f"Tab should land on the next focusable, got {app.focused!r}"
        )


async def test_catalog_tab_chain_visits_search() -> None:
    """Pressing / on CatalogScreen reveals + focuses the search input.

    The search input is hidden by default; the catalog footer surfaces
    the / binding so the user can opt in. Once revealed, the Tab walk
    must visit it so screen-reader and keyboard-only users can route
    out of the search box without touching the mouse.
    """
    from lilbee.cli.tui.screens.catalog import CatalogScreen
    from lilbee.cli.tui.widgets.status_bar import ViewTabs

    app = LilbeeApp()
    async with app.run_test(size=(160, 48)) as pilot:
        await await_chat(app, pilot)
        await _show_view(app, pilot, "Catalog", CatalogScreen)
        view_tabs = app.screen.query_one(ViewTabs)
        catalog_tab = view_tabs.query_one("#view-tab-catalog")
        assert await _wait(pilot, _focusing(catalog_tab)), "catalog view tab never took focus"
        await pilot.press("slash")
        await _wait(pilot, lambda: app.focused is not None and app.focused.id == "catalog-search")
        focused_id = app.focused.id if app.focused else None
        assert focused_id == "catalog-search", (
            f"slash should focus catalog-search, focused={focused_id!r}"
        )
        chain = await _walk_tab_chain(app, pilot, max_presses=40)
        assert "catalog-search" in chain, f"catalog-search missing from {chain}"
