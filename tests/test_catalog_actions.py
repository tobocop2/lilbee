"""Coverage for new catalog actions: select_tab, cycle_source, toggle_drawer,
on_key digit intercept, Esc back-navigation, discover-rail population edges."""

from __future__ import annotations

import random
import sys
from contextlib import AbstractContextManager
from dataclasses import replace
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
from textual.app import ComposeResult
from textual.css.query import NoMatches
from textual.events import Key
from textual.widgets import Input, TabbedContent

from conftest import make_test_catalog_model
from lilbee.catalog.header_probe import ExpertLayout, GgufHeader
from lilbee.catalog.models import CatalogModel, CatalogResult, ModelFamily, ModelVariant
from lilbee.catalog.types import ModelCompat, ModelFormat, ModelTask
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_grouping import (
    for_you_by_role,
    for_you_sort_key,
    row_cache_signature,
)
from lilbee.cli.tui.screens.catalog_utils import (
    FrontierCatalogRow,
    KeyStatus,
    LocalCatalogRow,
)
from lilbee.cli.tui.widgets.catalog_detail import CatalogDetailDrawer
from lilbee.cli.tui.widgets.discover_rails import DiscoverRails
from lilbee.runtime.hardware import FitBudget, FitChip, FitLevel, chip_for_size
from tests._lilbee_app_test_host import LilbeeAppHost


@pytest.fixture(autouse=True)
def _hermetic_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test in this module may reach the network.

    CatalogScreen's mount kicks off fetch workers (HF catalog pages, remote
    model classification, frontier discovery). A live HF result resolving
    mid-test raced a test's patched screen and fed a MagicMock into the search
    filter, a timing-dependent CI flake. Empty results keep every path local;
    tests that need rows inject them directly.
    """
    monkeypatch.setattr(
        "lilbee.cli.tui.screens.catalog.get_catalog",
        lambda *a, **k: CatalogResult(total=0, limit=0, offset=0, models=[], has_more=False),
    )
    monkeypatch.setattr("lilbee.cli.tui.screens.catalog.classify_all_remote_models", lambda: [])
    monkeypatch.setattr("lilbee.modelhub.model_manager.discover_api_model_groups", lambda: [])


def _unread_layout() -> ExpertLayout:
    raise AssertionError("the layout was read for a budget with no offload headroom")


def _row(
    name: str, *, task: str = ModelTask.CHAT, installed: bool = False, fit: FitChip | None = None
) -> LocalCatalogRow:
    return LocalCatalogRow(
        name=name,
        task=task,
        params="--",
        size="--",
        quant="--",
        downloads="--",
        featured=False,
        installed=installed,
        sort_downloads=0,
        sort_size=0.0,
        ref=name,
        backend="native",
        fit=fit,
    )


def _query_misses(screen: CatalogScreen, selector: str) -> AbstractContextManager[MagicMock]:
    """Patch *screen*'s ``query_one`` to raise NoMatches, as it does when *selector* is gone."""
    return patch.object(screen, "query_one", side_effect=NoMatches(selector))


class _CatalogTestApp(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield CatalogScreen()


def _unmounted_tab_strip_active(*args: object) -> str:
    """PropertyMock side_effect for a tab strip whose Tab children never mounted.

    Any get reports "discover"; any set raises the way Textual's active
    validator does, no matter how many times the code under test retries.
    """
    if args:
        raise ValueError("No Tab with id '--content-tab-chat'")
    return "discover"


def _fake_tabs_query_one(screen: CatalogScreen, fake_tabs: object):
    """A ``query_one`` substitute faking only the ``#catalog-tabs`` strip.

    Faking every query poisons unrelated lookups: a mount-time fetch worker
    resolving mid-test re-renders rows and reads the search input through
    ``query_one``, and a MagicMock search needle blows up row matching.
    """
    real_query_one = screen.query_one

    def query_one(selector, *args, **kwargs):
        if selector == "#catalog-tabs":
            return fake_tabs
        return real_query_one(selector, *args, **kwargs)

    return query_one


async def test_action_select_tab_switches_active_tab() -> None:
    from tests._async_wait import wait_until

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen.action_select_tab(2)  # Embed
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        await wait_until(pilot, lambda: tabs.active == "embed")
        assert tabs.active == "embed"


async def test_action_select_tab_no_op_when_focused_input() -> None:
    """Digits inside the search Input must not jump tabs."""
    from unittest.mock import PropertyMock, patch

    from textual.screen import Screen

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        inp = screen.query_one("#catalog-search", Input)
        before = screen.query_one("#catalog-tabs", TabbedContent).active
        # Stub Screen.focused to point at the Input so the action's
        # isinstance(self.focused, Input) gate hits the early-return.
        with patch.object(Screen, "focused", new_callable=PropertyMock, return_value=inp):
            screen.action_select_tab(3)
        after = screen.query_one("#catalog-tabs", TabbedContent).active
        assert before == after


async def test_action_select_tab_out_of_range_is_noop() -> None:
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        before = screen.query_one("#catalog-tabs", TabbedContent).active
        screen.action_select_tab(99)
        screen.action_select_tab(-1)
        after = screen.query_one("#catalog-tabs", TabbedContent).active
        assert before == after


async def test_on_key_digit_calls_select_tab() -> None:
    """The screen-level on_key handler intercepts digit keys outside Input focus.

    Windows 3.12 needs a few extra event-loop ticks for the digit-key
    activation to propagate through TabbedContent's TabActivated signal
    chain; the polling loop tolerates that without slowing other platforms.
    """
    from tests._async_wait import wait_until

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        event = Key(key="3", character="3")
        screen.on_key(event)
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        await wait_until(pilot, lambda: tabs.active == "embed")
        assert tabs.active == "embed"


async def test_on_key_non_digit_is_passthrough() -> None:
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        event = Key(key="a", character="a")
        # Should not raise, should not crash event flow.
        screen.on_key(event)


async def test_on_key_out_of_range_digit_is_passthrough() -> None:
    """A digit past the tab count is ignored, not clamped, and does not switch tabs."""
    from tests._async_wait import wait_until

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        # Wait for the deferred initial activation to reach Chat before probing.
        # On Windows it can otherwise land during the post-keypress pause and be
        # misread as the digit switching tabs.
        await wait_until(pilot, lambda: tabs.active == "chat")
        screen._activation_settled = True
        before = tabs.active
        event = Key(key="9", character="9")
        screen.on_key(event)
        await pilot.pause()
        assert tabs.active == before


async def test_on_key_digit_swallowed_when_input_focused() -> None:
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        inp = screen.query_one("#catalog-search", Input)
        inp.focus()
        await pilot.pause()
        before = screen.query_one("#catalog-tabs", TabbedContent).active
        event = Key(key="2", character="2")
        screen.on_key(event)
        after = screen.query_one("#catalog-tabs", TabbedContent).active
        assert before == after  # tab didn't change


async def test_action_cycle_source_rotates_per_tab() -> None:
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "chat"
        before = screen._source_modes["chat"]
        screen.action_cycle_source()
        assert screen._source_modes["chat"] != before


async def test_action_cycle_source_noop_outside_task_tabs() -> None:
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "discover"
        before = dict(screen._source_modes)
        screen.action_cycle_source()
        assert dict(screen._source_modes) == before


async def test_action_cycle_source_noop_when_focused_input() -> None:
    from unittest.mock import PropertyMock, patch

    from textual.screen import Screen

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "chat"
        inp = screen.query_one("#catalog-search", Input)
        before = screen._source_modes["chat"]
        with patch.object(Screen, "focused", new_callable=PropertyMock, return_value=inp):
            screen.action_cycle_source()
        assert screen._source_modes["chat"] == before


async def test_action_toggle_drawer_flips_collapsed_class() -> None:
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        drawer = screen.query_one("#catalog-detail-drawer")
        assert drawer.has_class("-collapsed")
        screen.action_toggle_drawer()
        assert not drawer.has_class("-collapsed")
        screen.action_toggle_drawer()
        assert drawer.has_class("-collapsed")


async def test_escape_closes_revealed_bar_when_unfocused() -> None:
    """Esc closes an open filter even when focus has raced off the Input."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        inp = screen.query_one("#catalog-search", Input)

        await pilot.press("slash")  # reveal the filter as `/` does
        await pilot.pause()
        assert screen._filter_open
        inp.value = "qwen"
        screen.set_focus(None)  # model the reveal-time focus race
        await pilot.pause()
        assert not screen._search_focused

        await pilot.press("escape")
        await pilot.pause()
        assert inp.has_class("-hidden")
        assert inp.value == ""


async def test_go_back_closes_revealed_bar_when_unfocused() -> None:
    """`q` collapses an open filter (even unfocused) instead of leaving the screen."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        inp = screen.query_one("#catalog-search", Input)

        await pilot.press("slash")
        await pilot.pause()
        assert screen._filter_open
        screen.set_focus(None)
        await pilot.pause()
        assert not screen._search_focused

        await pilot.press("q")
        await pilot.pause()
        assert inp.has_class("-hidden")
        assert pilot.app.query_one(CatalogScreen) is screen


class _InstalledCatalogApp(LilbeeAppHost):
    """Shows the catalog as an installed view, as the real app does."""

    def on_mount(self) -> None:
        self.install_screen(CatalogScreen(), name="catalog")
        self.push_screen("catalog")


async def test_escape_without_filter_switches_to_chat() -> None:
    """Esc with no filter open leaves the catalog for the Chat view, like q."""
    from unittest.mock import patch

    async with _InstalledCatalogApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        assert isinstance(screen, CatalogScreen)
        screen._activation_settled = True
        assert not screen._filter_open
        with patch.object(pilot.app, "switch_view") as switch:
            await pilot.press("escape")
            await pilot.pause()
            switch.assert_called_once_with("Chat")


async def test_escape_with_open_filter_stays_on_catalog() -> None:
    """The first Esc only collapses the filter; it must not leave the screen."""
    from unittest.mock import patch

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        await pilot.press("slash")
        await pilot.pause()
        assert screen._filter_open
        with patch.object(pilot.app, "switch_view") as switch:
            await pilot.press("escape")
            await pilot.pause()
            switch.assert_not_called()
        assert not screen._filter_open


def test_row_cache_signature_keys_frontier_rows_as_uninstalled() -> None:
    frontier = FrontierCatalogRow(
        name="gpt-4o",
        ref="openai/gpt-4o",
        task=ModelTask.CHAT,
        provider="OpenAI",
        provider_id="openai",
        key_status=KeyStatus.READY,
    )
    assert row_cache_signature(frontier) == ("gpt-4o", False)
    local = _row("Llama", installed=True)
    assert row_cache_signature(local) == ("Llama", True)


async def test_handle_worker_more_hf_in_list_view_appends_to_list() -> None:
    """When the more-HF fetch worker resolves in list view, the rows are
    appended via _append_more_hf_to_list rather than triggering a full refresh."""
    from unittest.mock import MagicMock, patch

    from lilbee.cli.tui.screens.catalog import _WORKER_FETCH_MORE_HF

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "chat"
        screen._grid_view = False
        # Build a synthetic worker.event for the FETCH_MORE_HF branch.
        from textual.worker import WorkerState

        worker = MagicMock()
        worker.name = _WORKER_FETCH_MORE_HF
        worker.state = WorkerState.SUCCESS
        worker.result = []
        event = MagicMock()
        event.worker = worker
        event.state = WorkerState.SUCCESS
        with (
            patch.object(screen, "_apply_worker_result", return_value=True),
            patch.object(screen, "_append_more_hf_to_list") as mock_append,
        ):
            screen.on_worker_state_changed(event)
            mock_append.assert_called_once()


async def test_search_submit_does_not_refire_the_hub_search() -> None:
    """Enter is not a second trip to HuggingFace.

    Typing already schedules the hub query, so Enter has nothing left to
    submit; it only moves the cursor onto the results. Firing again here would
    put a redundant round trip on the key users press out of reflex, including
    the empty-result case this file used to cover as a fall-through.
    """
    from unittest.mock import MagicMock, patch

    from textual.widgets import Input as _Input

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "chat"
        screen._grid_view = True

        empty_container = MagicMock()
        empty_container.query.return_value = []
        screen._grid_for_tab = lambda *_args, **_kw: empty_container  # type: ignore[method-assign]
        inp = screen.query_one("#catalog-search", _Input)
        inp.value = "qwen3-nonexistent"
        with (
            patch.object(screen, "_trigger_remote_search") as mock_trigger,
            patch.object(screen, "_select_row") as install,
        ):
            screen._on_search_submitted(_Input.Submitted(input=inp, value=inp.value))
            assert not mock_trigger.called
            assert not install.called


async def test_search_submit_on_an_empty_list_leaves_focus_alone() -> None:
    """Enter in the search box with no list rows has no cursor to place."""
    from textual.widgets import Input as _Input

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "chat"
        screen._grid_view = False
        screen._list_widget.clear_options()
        assert screen._list_widget.option_count == 0
        inp = screen.query_one("#catalog-search", _Input)
        with (
            patch.object(type(screen._list_widget), "focus") as focus,
            patch.object(
                type(screen._list_widget), "highlighted", new_callable=PropertyMock
            ) as highlight,
        ):
            screen._on_search_submitted(_Input.Submitted(input=inp, value=inp.value))
        assert not focus.called
        highlight.assert_not_called()


def test_local_lines_renders_remote_backend_pill() -> None:
    """Non-native backends (ollama, etc.) get an explicit pill on the card."""
    from lilbee.cli.tui.widgets.model_grid import _local_lines

    row = _row("Llama via Ollama")
    row.backend = "ollama"
    lines = _local_lines(row, selected=False)
    pills_line = lines[1]
    assert "ollama" in pills_line.plain


def test_for_you_sort_key_orders_fit_levels_then_name() -> None:
    fits = _row("a-fits", fit=FitChip(level=FitLevel.FITS, headroom_gb=8.0))
    tight = _row("b-tight", fit=FitChip(level=FitLevel.TIGHT, headroom_gb=0.5))
    wont = _row("c-wont", fit=FitChip(level=FitLevel.WONT_RUN, headroom_gb=-2.0))
    none = _row("d-none")
    ordered = sorted([none, wont, tight, fits], key=for_you_sort_key)
    assert [r.name for r in ordered] == ["a-fits", "b-tight", "c-wont", "d-none"]


def test_stamp_fit_no_op_without_probe() -> None:
    """When the host probe failed (memory bytes is None), _stamp_fit no-ops."""

    screen = CatalogScreen.__new__(CatalogScreen)
    screen._fit_budget = None
    rows = [_row("Llama")]
    # Should not raise; row.fit stays None.
    screen._stamp_fit(rows)
    assert rows[0].fit is None


def test_stamp_fit_matches_the_shared_helper_over_seeded_sizes() -> None:
    """The screen stamps through chip_for_size, including unmeasurable rows."""
    rng = random.Random(20260912)
    sizes = [round(rng.uniform(0, 20), 6) for _ in range(50)]
    sizes += [0.0, -1.0, 4.0]
    budget = FitBudget(fleet_bytes=8 * 1024**3, card_bytes=8 * 1024**3)
    screen = CatalogScreen.__new__(CatalogScreen)
    screen._fit_budget = budget
    rows = [_row(f"m-{size}") for size in sizes]
    for row, size in zip(rows, sizes, strict=True):
        row.sort_size = size
    screen._stamp_fit(rows)
    for row, size in zip(rows, sizes, strict=True):
        assert row.fit == chip_for_size(size, budget, _unread_layout)
    assert rows[-3].fit is None
    assert rows[-2].fit is None
    assert rows[-1].fit == FitChip(level=FitLevel.FITS, headroom_gb=4.0)


async def test_discover_rail_fills_when_the_probe_failed() -> None:
    """A failed memory probe leaves every fit None; the For You rail still shows a pick."""
    from lilbee.cli.tui.widgets.model_grid import ModelGrid

    variant = ModelVariant(
        hf_repo="a/Llama-GGUF",
        filename="llama.gguf",
        param_count="8B",
        quant="Q4_K_M",
        size_mb=4600,
        compat=ModelCompat.SUPPORTED,
    )
    family = ModelFamily(
        slug="llama", name="Llama", task=ModelTask.CHAT, description="x", variants=(variant,)
    )
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._fit_budget = None
        screen._families = [family]
        screen._family_rows_cache = None
        screen._populate_discover_rails()
        grid = screen.query_one("#discover-grid-for-you", ModelGrid)
        assert [r.name for r in grid.rows] == ["Llama 8B"]


async def test_switching_to_discover_after_activation_settles_fills_the_rails() -> None:
    """A tab switch that lands after activation settled paints the Discover rails.

    The tab-activated handler drops every switch that arrives before the
    initial-tab step has flipped the settled flag, so the switch below waits
    on that flag itself. Without the wait, whether the handler reaches the
    Discover branch depends on how fast the host runs the mount callbacks.
    """
    from lilbee.cli.tui.widgets.model_grid import ModelGrid
    from tests._async_wait import wait_until

    variant = ModelVariant(
        hf_repo="a/Llama-GGUF",
        filename="llama.gguf",
        param_count="8B",
        quant="Q4_K_M",
        size_mb=4600,
        compat=ModelCompat.SUPPORTED,
    )
    family = ModelFamily(
        slug="llama", name="Llama", task=ModelTask.CHAT, description="x", variants=(variant,)
    )
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        screen = pilot.app.query_one(CatalogScreen)
        settled = await wait_until(pilot, lambda: screen._activation_settled, timeout=30.0)
        assert settled, "activation never settled"
        screen._fit_budget = None
        screen._families = [family]
        screen._family_rows_cache = None
        grid = screen.query_one("#discover-grid-for-you", ModelGrid)
        assert grid.rows == []
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        tabs.active = "discover"
        assert await wait_until(pilot, lambda: bool(grid.rows)), "the rails stayed empty"
        assert [r.name for r in grid.rows] == ["Llama 8B"]


async def test_discover_fresh_rail_drops_cards_for_you_already_took() -> None:
    """A For You backfill pick leaves Fresh, which backfills the slot."""
    from lilbee.cli.tui.widgets.model_grid import ModelGrid

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._fit_budget = FitBudget(fleet_bytes=16 * 1024**3, card_bytes=16 * 1024**3)
        screen._families = []
        screen._hf_models = [
            CatalogModel(
                hf_repo=f"org/model-{i}-GGUF",
                gguf_filename=f"model-{i}-Q4_K_M.gguf",
                size_gb=1.0,
                min_ram_gb=2.0,
                description="x",
                featured=False,
                downloads=1_000 - i,
                task=ModelTask.CHAT,
                compat=ModelCompat.SUPPORTED,
            )
            for i in range(7)
        ]
        screen._hf_fetched_tasks.add(ModelTask.CHAT)
        screen._family_rows_cache = None
        screen._hf_rows_cache = None
        screen._populate_discover_rails()
        for_you = screen.query_one("#discover-grid-for-you", ModelGrid).rows
        fresh = screen.query_one("#discover-grid-fresh", ModelGrid).rows
        for_you_refs = {r.ref for r in for_you}
        fresh_refs = {r.ref for r in fresh}
        assert for_you_refs == {"org/model-0-GGUF"}
        assert len(fresh) == 6
        assert for_you_refs.isdisjoint(fresh_refs)


async def test_action_select_tab_idempotent_when_already_active() -> None:
    """Re-activating the same tab is a no-op (no spurious TabActivated)."""
    from tests._async_wait import wait_until

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        tabs.active = "rerank"
        await wait_until(pilot, lambda: tabs.active == "rerank")
        screen.action_select_tab(4)  # Rerank again
        await wait_until(pilot, lambda: tabs.active == "rerank")
        assert tabs.active == "rerank"


async def test_escape_on_open_filter_clears_input_value() -> None:
    """Esc on an open filter clears its value and hides the box."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        inp = screen.query_one("#catalog-search", Input)
        await pilot.press("slash")
        await pilot.pause()
        inp.value = "qwen"
        await pilot.press("escape")
        await pilot.pause()
        assert inp.value == ""
        assert inp.has_class("-hidden")


async def test_action_toggle_drawer_swallows_missing_widget() -> None:
    """If the drawer was unmounted, action_toggle_drawer no-ops."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        with _query_misses(screen, "#catalog-detail-drawer") as query:
            screen.action_toggle_drawer()
        query.assert_called_once_with("#catalog-detail-drawer", CatalogDetailDrawer)


async def test_focus_list_or_grid_focuses_list_in_list_view() -> None:
    """When _grid_view is False, _focus_list_or_grid focuses the list widget."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "chat"
        screen._grid_view = False
        # Should not raise; specifically exercises the list-focus branch.
        screen._focus_list_or_grid()


async def test_populate_discover_rails_swallows_missing_widget() -> None:
    """When the rails widget is gone, _populate_discover_rails no-ops cleanly."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        with _query_misses(screen, "#discover-rails") as query:
            screen._populate_discover_rails()
        query.assert_called_once_with("#discover-rails", DiscoverRails)


async def test_capture_focused_section_returns_none_when_no_focused_grid() -> None:
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._focused_grid = lambda: None  # type: ignore[method-assign]
        assert screen._capture_focused_section() is None


async def test_reveal_scroll_hint_no_op_without_focused_grid() -> None:
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen.set_focus(None)
        await pilot.pause()
        # Should not raise; covers the early-return branch.
        screen._reveal_scroll_hint_at_catalog_end()


async def test_maybe_prefetch_on_grid_nav_no_op_when_focused_not_modelgrid() -> None:
    """When grids exist but the focused widget isn't a ModelGrid, prefetch no-ops."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "chat"
        screen._grid_view = True
        screen._hf_has_more_by_task[ModelTask.CHAT] = True
        screen._loading_more = False
        from lilbee.cli.tui.widgets.model_grid import ModelGrid

        # Mount a ModelGrid in the chat container so the grids list is
        # non-empty, but return a non-ModelGrid widget from _focused_grid
        # to hit the isinstance False branch.
        chat_container = screen.query_one("#grid-chat")
        await chat_container.mount(ModelGrid())
        await pilot.pause()
        from textual.widgets import Static

        non_grid = Static("not a model grid")
        screen._focused_grid = lambda: non_grid  # type: ignore[method-assign]
        screen._maybe_prefetch_on_grid_nav()
        assert screen._loading_more is False


async def test_maybe_prefetch_on_grid_nav_no_op_without_focused_grid() -> None:
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._grid_view = True
        screen._hf_has_more_by_task[ModelTask.CHAT] = True
        screen.set_focus(None)
        await pilot.pause()
        screen._maybe_prefetch_on_grid_nav()


async def test_on_grid_scrolled_swallows_below_threshold() -> None:
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "chat"
        screen._grid_view = True
        screen._hf_has_more_by_task[ModelTask.CHAT] = True
        screen._loading_more = False
        # _scroll_prefetch_due returns False because the chat tab grid
        # has no overflow yet (max_scroll_y == 0).
        screen._on_grid_scrolled(0.0)
        # _load_more not invoked because the threshold gate held.
        assert screen._loading_more is False


async def test_activate_initial_tab_swallows_missing_tabs(monkeypatch) -> None:
    """on_mount's call_after_refresh setter no-ops + flips _activation_settled
    if the TabbedContent has been torn down before the deferred callback fires."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = False
        # Force the query inside _activate_initial_tab to raise.
        original_query = screen.query_one

        def boom(selector: str, *args: object, **kwargs: object) -> object:
            if selector == "#catalog-tabs":
                raise RuntimeError("torn down")
            return original_query(selector, *args, **kwargs)

        monkeypatch.setattr(screen, "query_one", boom)
        screen._activate_initial_tab()
        assert screen._activation_settled is True


async def test_activate_initial_tab_retries_while_tab_strip_mounts(monkeypatch) -> None:
    """The setter racing the tab strip's mount reschedules instead of raising.

    Regression for the Windows CI flake: on a slow host the refresh callback
    can run before the Tab children mount, and Textual raises
    "No Tab with id" from the active setter.
    """
    from unittest import mock

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = False
        screen._active_tab_id_cache = "chat"
        fake_tabs = mock.MagicMock()
        type(fake_tabs).active = mock.PropertyMock(side_effect=_unmounted_tab_strip_active)
        rescheduled: list[object] = []
        monkeypatch.setattr(screen, "query_one", _fake_tabs_query_one(screen, fake_tabs))
        monkeypatch.setattr(
            screen, "call_after_refresh", lambda fn, *a, **kwargs: rescheduled.append(fn)
        )
        budget = screen._activation_retries
        screen._activate_initial_tab()  # must not raise
        assert screen._activate_initial_tab in rescheduled
        assert screen._activation_settled is False  # settles only once the tab takes
        assert screen._activation_retries == budget - 1


async def test_activate_initial_tab_retry_budget_exhausts(monkeypatch) -> None:
    """A tab strip that never mounts stops rescheduling once the budget is spent."""
    from unittest import mock

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = False
        screen._active_tab_id_cache = "chat"
        screen._activation_retries = 0
        fake_tabs = mock.MagicMock()
        type(fake_tabs).active = mock.PropertyMock(side_effect=_unmounted_tab_strip_active)
        rescheduled: list[object] = []
        monkeypatch.setattr(screen, "query_one", _fake_tabs_query_one(screen, fake_tabs))
        monkeypatch.setattr(
            screen, "call_after_refresh", lambda fn, *a, **kwargs: rescheduled.append(fn)
        )
        # The post-activation boot fetches are exercised elsewhere; the fake
        # TabbedContent would otherwise leak into their tab-id parsing.
        monkeypatch.setattr(screen, "_fetch_remote_models", lambda: None)
        monkeypatch.setattr(screen, "_fetch_frontier_models", lambda: None)
        monkeypatch.setattr(screen, "_ensure_task_initial_fetch", lambda task: None)
        screen._activate_initial_tab()  # must not raise and must not loop
        assert screen._activate_initial_tab not in rescheduled
        assert screen._activation_settled is True


async def test_action_select_tab_swallows_missing_tabs(monkeypatch) -> None:
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        original_query = screen.query_one

        def boom(selector: str, *args: object, **kwargs: object) -> object:
            if selector == "#catalog-tabs":
                raise RuntimeError("torn down")
            return original_query(selector, *args, **kwargs)

        monkeypatch.setattr(screen, "query_one", boom)
        # Should not raise.
        screen.action_select_tab(2)


@pytest.mark.xdist_group("tui_pilot")
@pytest.mark.skipif(
    sys.platform == "win32",
    reason="ModelList population race on Windows Textual; passes on Linux/macOS",
)
async def test_populate_library_list_with_only_frontier_rows() -> None:
    """No installed rows + frontier rows: only Cloud section appears."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._all_family_rows = lambda: []  # type: ignore[method-assign]
        screen._all_hf_rows = lambda: []  # type: ignore[method-assign]
        screen._all_remote_rows = lambda: []  # type: ignore[method-assign]
        frontier = [
            FrontierCatalogRow(
                name="gpt-4o",
                ref="openai/gpt-4o",
                task=ModelTask.CHAT,
                provider="OpenAI",
                provider_id="openai",
                key_status=KeyStatus.READY,
            )
        ]
        # on_mount dispatches a frontier-discovery worker that writes
        # _frontier_rows asynchronously (empty in the keyless test env). A
        # plain ``screen._frontier_rows = [...]`` seed races that worker and
        # gets clobbered on the slower Windows runner, leaving the list
        # empty. Stub the accessor the renderer reads so the row is the
        # deterministic source, matching how the attr-missing sibling test
        # isolates this path.
        screen._build_frontier_rows = lambda _search: list(frontier)  # type: ignore[method-assign]
        screen._populate_library_list()
        await pilot.pause()
        from lilbee.cli.tui.widgets.model_list import ModelList

        ml = screen.query_one("#list-library", ModelList)
        assert ml.option_count >= 1


async def test_refresh_grid_non_task_tab_uses_legacy_grouping() -> None:
    """When the active tab is Library/Discover, _refresh_grid falls into the
    legacy multi-task _group_rows_for_grid branch (else of the task-tab path)."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "library"
        screen._families = []
        screen._hf_models = []
        screen._remote_models = []
        screen._hf_fetched_tasks = set()
        screen._refresh_grid()


async def test_refresh_list_non_task_tab_uses_unfiltered_rows() -> None:
    """When the active tab is Library/Discover, _refresh_list keeps all rows
    (no per-task filter)."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "library"
        screen._families = []
        screen._hf_models = []
        screen._remote_models = []
        screen._hf_fetched_tasks = set()
        screen._grid_view = False
        screen._refresh_list()


async def test_capture_focused_section_returns_tuple_for_named_grid() -> None:
    """When a ModelGrid with a non-None name is focused, the helper returns
    (heading, highlighted) so _restore_focused_section can rehome the cursor."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        from lilbee.cli.tui.widgets.model_grid import ModelGrid

        grid = ModelGrid(name="Chat")
        grid._rows = [_row("Llama")]
        grid.highlighted = 0
        # Mock _focused_grid to return our synthetic grid.
        screen._focused_grid = lambda: grid  # type: ignore[method-assign]
        anchor = screen._capture_focused_section()
        assert anchor == ("Chat", 0)


async def test_maybe_prefetch_on_grid_nav_no_op_when_grid_empty() -> None:
    """When the active tab's grid has no rows (total <= 0), prefetch nav no-ops."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "chat"
        screen._grid_view = True
        screen._hf_has_more_by_task[ModelTask.CHAT] = True
        screen._loading_more = False
        from lilbee.cli.tui.widgets.model_grid import ModelGrid

        # Build a synthetic empty grid as the focused one to hit the
        # total <= 0 branch.
        grid = ModelGrid()
        grid.highlighted = 0
        screen._focused_grid = lambda: grid  # type: ignore[method-assign]
        screen._maybe_prefetch_on_grid_nav()
        assert screen._loading_more is False


async def test_activate_initial_tab_skips_when_already_chat(monkeypatch) -> None:
    """If TabbedContent is already on Chat, _activate_initial_tab doesn't reassign."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = False
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        tabs.active = "chat"
        await pilot.pause()
        screen._activate_initial_tab()
        assert tabs.active == "chat"
        assert screen._activation_settled is True


async def test_populate_library_list_with_search_filter() -> None:
    """The Library list filter applies across installed local + frontier."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        # Force a search string + both row sources.
        screen._get_search_text = lambda: "llama"  # type: ignore[method-assign]
        screen._all_family_rows = lambda: [
            _row("Llama 3", installed=True),
            _row("Mistral", installed=True),
        ]  # type: ignore[method-assign]
        screen._all_hf_rows = lambda: []  # type: ignore[method-assign]
        screen._all_remote_rows = lambda: []  # type: ignore[method-assign]
        screen._frontier_rows = []
        screen._populate_library_list()
        await pilot.pause()
        from lilbee.cli.tui.widgets.model_list import ModelList

        ml = screen.query_one("#list-library", ModelList)
        # Filter narrowed to just Llama; Mistral filtered out.
        assert ml.option_count == 2  # heading + 1 row


async def test_refresh_grid_library_tab_uses_legacy_grouping() -> None:
    """Library tab actually exercises the else branch with non-empty rows."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "library"
        # Seed family rows so _group_rows_for_grid produces sections.
        screen._all_family_rows = lambda: [_row("Llama", installed=True)]  # type: ignore[method-assign]
        screen._all_hf_rows = lambda: []  # type: ignore[method-assign]
        screen._all_remote_rows = lambda: []  # type: ignore[method-assign]
        screen._refresh_grid()


async def test_maybe_prefetch_on_grid_nav_skips_when_grids_empty(monkeypatch) -> None:
    """When grids exist but all have zero rows, total <= 0 short-circuits."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "chat"
        screen._grid_view = True
        screen._hf_has_more_by_task[ModelTask.CHAT] = True
        screen._loading_more = False
        from lilbee.cli.tui.widgets.model_grid import ModelGrid

        # Mount an empty ModelGrid in the chat container so query finds
        # it but its .rows length is 0.
        chat_container = screen.query_one("#grid-chat")
        await chat_container.mount(ModelGrid())
        await pilot.pause()

        focused = ModelGrid()
        focused.highlighted = 0
        screen._focused_grid = lambda: focused  # type: ignore[method-assign]

        # Ensure the "grids" query returns at least one and total == 0.
        screen._maybe_prefetch_on_grid_nav()
        assert screen._loading_more is False


async def test_update_drawer_for_grid_swallows_missing_drawer() -> None:
    """_on_grid_highlighted's drawer push no-ops when the drawer is gone."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        from lilbee.cli.tui.widgets.model_grid import ModelGrid

        grid = ModelGrid()
        grid._rows = [_row("Llama")]
        with _query_misses(screen, "#catalog-detail-drawer") as query:
            screen._update_drawer_for_grid(grid, 0)
        query.assert_called_once_with("#catalog-detail-drawer", CatalogDetailDrawer)


async def test_the_drawer_gets_the_installed_file_name_of_an_installed_row() -> None:
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._installed_names = {"acme/foo", "acme/foo/foo-q4_k_m.gguf"}
        installed = _row("acme/foo", installed=True)
        assert screen._installed_ref_of(installed) == "acme/foo/foo-q4_k_m.gguf"
        assert screen._installed_ref_of(_row("acme/foo")) is None
        assert screen._installed_ref_of(_row("acme/other", installed=True)) is None
        assert screen._installed_ref_of(None) is None


async def test_maybe_prefetch_on_grid_nav_skips_with_only_empty_grids() -> None:
    """When _grid_container.query(ModelGrid) finds grids but they're all empty,
    the total <= 0 short-circuit fires."""
    from textual.containers import VerticalScroll

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "chat"
        screen._grid_view = True
        screen._hf_has_more_by_task[ModelTask.CHAT] = True
        screen._loading_more = False
        from lilbee.cli.tui.widgets.model_grid import ModelGrid

        # Use a thin shim to redirect just the ModelGrid query to a single
        # empty grid; everything else falls through to the real container.
        empty = ModelGrid()
        chat_container: VerticalScroll = screen._grid_container

        class _GridShim:
            def query(self, *args: object, **kwargs: object) -> list[ModelGrid]:
                return [empty]

            def __getattr__(self, name: str) -> object:
                return getattr(chat_container, name)

        screen._tab_grid_cache["chat"] = _GridShim()  # type: ignore[assignment]

        focused = ModelGrid()
        focused._rows = [_row("X")]
        focused.highlighted = 0
        screen._focused_grid = lambda: focused  # type: ignore[method-assign]
        screen._maybe_prefetch_on_grid_nav()
        assert screen._loading_more is False


async def test_activate_initial_tab_assigns_chat_when_other_tab_active() -> None:
    """When TabbedContent is on Discover, _activate_initial_tab flips it to Chat."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = False
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        # Force off Chat so _activate_initial_tab takes the assignment branch.
        tabs.active = "discover"
        await pilot.pause()
        screen._activate_initial_tab()
        await pilot.pause()
        assert tabs.active == "chat"


async def test_refresh_grid_else_branch_covers_legacy_grouping() -> None:
    """Non-task tab with rows hits the legacy _group_rows_for_grid else branch."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "library"
        # Seed at least one row so _group_rows_for_grid emits a section
        # (the if-not-sections early-return would otherwise skip).
        installed_row = _row("Llama", installed=True)
        screen._all_family_rows = lambda: [installed_row]  # type: ignore[method-assign]
        screen._all_hf_rows = lambda: []  # type: ignore[method-assign]
        screen._all_remote_rows = lambda: []  # type: ignore[method-assign]
        # Bust the per-tab cache so the rebuild path runs.
        screen._grid_cache_keys.pop("library", None)
        screen._refresh_grid()
        await pilot.pause()


async def test_refresh_grid_appends_cloud_section_when_source_mode_includes_cloud() -> None:
    """Task tab with source mode BOTH and matching frontier rows produces
    an extra ``Cloud`` GridSection appended after the picks/firehose split."""
    from lilbee.cli.tui.screens.catalog_utils import SourceMode

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "chat"
        screen._source_modes["chat"] = SourceMode.BOTH
        screen._all_family_rows = lambda: []  # type: ignore[method-assign]
        screen._all_hf_rows = lambda: []  # type: ignore[method-assign]
        screen._all_remote_rows = lambda: []  # type: ignore[method-assign]
        screen._frontier_rows = [
            FrontierCatalogRow(
                name="gpt-4o",
                ref="openai/gpt-4o",
                task=ModelTask.CHAT,
                provider="OpenAI",
                provider_id="openai",
                key_status=KeyStatus.READY,
            )
        ]
        screen._grid_cache_keys.pop("chat", None)
        screen._refresh_grid()
        await pilot.pause()


async def test_maybe_prefetch_on_grid_nav_skips_empty_total() -> None:
    """When mounted grids exist but all have zero rows, total == 0 short-circuits.

    Patches ``_grid_for_tab`` (which the @property accessor delegates to)
    so the helper sees a shim returning a single empty grid, bypassing the
    chat-tab DOM whose initial mount may transiently add rows on slower CI
    runners (ubuntu 3.13 in particular). Patching via unittest.mock auto-
    restores on context exit so subsequent tests aren't affected.
    """
    from unittest.mock import patch

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "chat"
        screen._grid_view = True
        screen._hf_has_more_by_task[ModelTask.CHAT] = True
        screen._loading_more = False
        from lilbee.cli.tui.widgets.model_grid import ModelGrid

        empty = ModelGrid()
        empty.highlighted = 0

        class _GridContainerShim:
            def query(self, *_a: object, **_k: object) -> list[ModelGrid]:
                return [empty]

        with patch.object(screen, "_grid_for_tab", return_value=_GridContainerShim()):
            screen._focused_grid = lambda: empty  # type: ignore[method-assign]
            screen._maybe_prefetch_on_grid_nav()
            assert screen._loading_more is False


async def test_populate_library_list_renders_combined_rows() -> None:
    """Library section heads with Installed when locals exist + a Cloud section."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        # Seed an installed local row and a frontier row; populate.
        screen._frontier_rows = [
            FrontierCatalogRow(
                name="gpt-4o",
                ref="openai/gpt-4o",
                task=ModelTask.CHAT,
                provider="OpenAI",
                provider_id="openai",
                key_status=KeyStatus.READY,
            )
        ]
        # Force at least one installed row by mocking _all_family_rows.
        installed_row = _row("Llama 3 8B", installed=True)
        screen._all_family_rows = lambda: [installed_row]  # type: ignore[method-assign]
        screen._all_hf_rows = lambda: []  # type: ignore[method-assign]
        screen._all_remote_rows = lambda: []  # type: ignore[method-assign]
        screen._populate_library_list()
        await pilot.pause()
        from lilbee.cli.tui.widgets.model_list import ModelList

        ml = screen.query_one("#list-library", ModelList)
        assert ml.option_count > 0


async def test_library_grid_renders_installed_rows() -> None:
    """Library tab grid view shows installed rows, not just the list view."""
    from textual.containers import VerticalScroll

    from lilbee.cli.tui.widgets.model_grid import ModelGrid

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        installed = _row("Llama 3 8B", installed=True)
        screen._all_family_rows = lambda: [installed]  # type: ignore[method-assign]
        screen._all_hf_rows = lambda: []  # type: ignore[method-assign]
        screen._all_remote_rows = lambda: []  # type: ignore[method-assign]
        screen._frontier_rows = []
        screen._populate_library_list()
        await pilot.pause()
        container = screen.query_one("#grid-library", VerticalScroll)
        grids = list(container.query(ModelGrid))
        assert grids
        assert any(installed in g.rows for g in grids)


async def test_action_select_tab_does_not_revert_after_focus_loss() -> None:
    """Pressing 6 (Library) must keep the active tab on Library, never auto-revert."""
    from tests._async_wait import wait_until

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen.action_select_tab(5)
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        await wait_until(
            pilot,
            lambda: tabs.active == "library" and screen._active_tab_id_cache == "library",
        )
        assert tabs.active == "library"
        assert screen._active_tab_id_cache == "library"


async def test_action_cursor_down_stays_on_active_tab() -> None:
    """Down on Chat must focus a chat-tab grid, not bounce to Discover rails."""
    from lilbee.cli.tui.widgets.model_grid import ModelGrid

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen.action_select_tab(1)
        for _ in range(5):
            await pilot.pause()
        screen.action_cursor_down()
        await pilot.pause()
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        assert tabs.active == "chat"
        focused = screen.focused
        if isinstance(focused, ModelGrid):
            assert any(focused is g for g in screen.query("#grid-chat ModelGrid"))


async def test_apply_search_filter_no_op_on_discover() -> None:
    """Search filter on the Discover tab is a no-op (rails are curated)."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "discover"
        screen._apply_search_filter()


async def test_apply_worker_result_repaints_discover_rails() -> None:
    """When the user is parked on Discover, an HF worker result repaints rails."""

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "discover"
        called = {"n": 0}

        def fake_populate() -> None:
            called["n"] += 1

        screen._populate_discover_rails = fake_populate  # type: ignore[method-assign]

        from lilbee.cli.tui.screens.catalog import _WORKER_FETCH_HF

        screen._apply_worker_result(_WORKER_FETCH_HF, [])
        assert called["n"] >= 1


async def test_render_library_list_swallows_missing_widget() -> None:
    """_render_library_list returns silently if the list widget can't be found."""
    from lilbee.cli.tui.screens.catalog import CatalogScreen

    screen = CatalogScreen.__new__(CatalogScreen)
    screen._tab_list_cache = {}
    screen._render_library_list([], [])


async def test_render_library_grid_swallows_missing_container() -> None:
    """_render_library_grid returns silently if the grid container can't be found."""
    from lilbee.cli.tui.screens.catalog import CatalogScreen

    screen = CatalogScreen.__new__(CatalogScreen)
    screen._tab_grid_cache = {}
    screen._render_library_grid([], [])


async def test_all_family_rows_skips_families_with_no_variants() -> None:
    """Families with empty variants tuples are skipped during row construction."""
    from lilbee.catalog import ModelFamily

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._families = [
            ModelFamily(slug="empty", name="Empty", task="chat", description="x", variants=())
        ]
        screen._family_rows_cache = None
        rows = screen._all_family_rows()
        assert all(r.name != "Empty" for r in rows)


async def test_activate_initial_tab_skips_when_already_settled() -> None:
    """A second _activate_initial_tab call after the flag flipped is a no-op."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "library"
        screen._activate_initial_tab()
        assert screen._active_tab_id_cache == "library"


async def test_mount_grid_ctas_swallows_missing_container() -> None:
    """_mount_grid_ctas returns silently if the active tab's container is gone."""
    screen = CatalogScreen.__new__(CatalogScreen)
    screen._mount_grid_ctas(hf_count=0)


async def test_refresh_grid_ctas_swallows_missing_container() -> None:
    """_refresh_grid_ctas returns silently if the active tab's container is gone."""
    screen = CatalogScreen.__new__(CatalogScreen)
    screen._refresh_grid_ctas(hf_count=0)


async def test_activate_initial_tab_switches_to_chat() -> None:
    """The first _activate_initial_tab call after mount activates Chat."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        tabs = screen.query_one("#catalog-tabs", TabbedContent)
        screen._activation_settled = False
        tabs.active = "discover"
        screen._activate_initial_tab()
        assert tabs.active == "chat"


class TestModelFieldForTask:
    def test_each_task_maps_to_its_role_field(self):
        from lilbee.cli.tui.screens.catalog import _model_field_for_task

        assert _model_field_for_task(ModelTask.CHAT) == "chat_model"
        assert _model_field_for_task(ModelTask.EMBEDDING) == "embedding_model"
        assert _model_field_for_task(ModelTask.VISION) == "vision_model"
        assert _model_field_for_task(ModelTask.RERANK) == "reranker_model"

    def test_accepts_str_task_from_frontier_rows(self):
        from lilbee.cli.tui.screens.catalog import _model_field_for_task

        assert _model_field_for_task("vision") == "vision_model"


class TestEstimateMinRamGb:
    def test_applies_floor_and_factor_rounded(self):
        from lilbee.catalog.models import estimate_min_ram_gb

        assert estimate_min_ram_gb(0.1) == 2.0  # floor
        assert estimate_min_ram_gb(4.0) == 6.0  # 4 * 1.5
        assert estimate_min_ram_gb(3.0) == 4.5  # rounded to 1 dp


class TestForYouByRole:
    """Discover's For You rail: one runnable pick per role, in role order."""

    @staticmethod
    def _row(
        name,
        task,
        *,
        compat,
        fit_level,
        featured=True,
        downloads=1_000_000,
        sort_size=4.6,
        stripped=False,
    ):
        from lilbee.cli.tui.screens.catalog_utils import LocalCatalogRow
        from lilbee.runtime.hardware import FitChip

        row = LocalCatalogRow(
            name=name,
            task=task,
            params="8B",
            size=f"{sort_size:.1f} GB",
            quant="Q4_K_M",
            downloads="1M",
            featured=featured,
            installed=False,
            sort_downloads=downloads,
            sort_size=sort_size,
            ref=f"a/{name}-GGUF",
            compat=compat,
            safety_stripped=stripped,
        )
        row.fit = None if fit_level is None else FitChip(level=fit_level, headroom_gb=1.0)
        return row

    def _rows(self):
        from lilbee.catalog.types import ModelCompat
        from lilbee.runtime.hardware import FitLevel

        return [
            self._row("Rerank", "rerank", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.FITS),
            self._row("ChatBad", "chat", compat=ModelCompat.UNSUPPORTED, fit_level=FitLevel.FITS),
            self._row(
                "ChatHuge", "chat", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.WONT_RUN
            ),
            self._row("ChatGood", "chat", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.FITS),
            self._row("Embed", "embedding", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.TIGHT),
            self._row("Vision", "vision", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.FITS),
        ]

    def test_one_pick_per_role_in_role_order(self) -> None:
        from lilbee.cli.tui.screens.catalog_grouping import for_you_by_role

        assert [r.task for r in for_you_by_role(self._rows())] == [
            "chat",
            "embedding",
            "vision",
            "rerank",
        ]

    def test_an_unsupported_architecture_is_never_offered(self) -> None:
        """The rail is a one-click install surface, not a listing."""
        from lilbee.cli.tui.screens.catalog_grouping import for_you_by_role

        assert "ChatBad" not in [r.name for r in for_you_by_role(self._rows())]

    def test_a_model_the_machine_cannot_hold_is_never_offered(self) -> None:
        from lilbee.cli.tui.screens.catalog_grouping import for_you_by_role

        assert "ChatHuge" not in [r.name for r in for_you_by_role(self._rows())]

    def test_a_row_with_no_fit_chip_is_kept_behind_a_measured_row(self) -> None:
        """The host cannot prove an unmeasured row will not run, so it stays a candidate."""
        rows = [
            self._row("Alpha", "chat", compat=ModelCompat.SUPPORTED, fit_level=None),
            self._row("Zeta", "chat", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.FITS),
        ]
        assert [r.name for r in for_you_by_role(rows)] == ["Zeta"]
        assert [r.name for r in for_you_by_role(rows[:1])] == ["Alpha"]

    def test_a_failed_probe_still_yields_one_pick_per_role(self) -> None:
        """Every row keeps a null fit when the probe fails; the rail still fills."""
        rows = [
            self._row(name, task, compat=ModelCompat.SUPPORTED, fit_level=None)
            for name, task in (
                ("Rerank", "rerank"),
                ("Chat", "chat"),
                ("Embed", "embedding"),
                ("Vision", "vision"),
            )
        ]
        assert [r.task for r in for_you_by_role(rows)] == [
            "chat",
            "embedding",
            "vision",
            "rerank",
        ]

    def test_a_row_the_machine_cannot_hold_is_excluded_when_others_are_unmeasured(
        self,
    ) -> None:
        """A measured misfit is still dropped; only an unknown fit is forgiven."""
        rows = [
            self._row(
                "ChatHuge", "chat", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.WONT_RUN
            ),
            self._row("ChatUnknown", "chat", compat=ModelCompat.SUPPORTED, fit_level=None),
        ]
        assert [r.name for r in for_you_by_role(rows)] == ["ChatUnknown"]

    def test_an_unsupported_architecture_is_excluded_even_with_no_fit_chip(self) -> None:
        """A null fit does not forgive an engine that cannot load the row."""
        rows = [self._row("ChatBad", "chat", compat=ModelCompat.UNSUPPORTED, fit_level=None)]
        assert for_you_by_role(rows) == []

    def test_the_backfill_prefers_a_measured_row_over_a_more_popular_unmeasured_one(
        self,
    ) -> None:
        """Fit is known before popularity in the backfill order."""
        rows = [
            self._row(
                "ChatHuge", "chat", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.WONT_RUN
            ),
            self._row(
                "Popular",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=None,
                featured=False,
                downloads=900,
            ),
            self._row(
                "Measured",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=FitLevel.TIGHT,
                featured=False,
                downloads=10,
            ),
        ]
        (pick,) = for_you_by_role(rows)
        assert pick.name == "Measured"

    def test_a_role_whose_featured_rows_cannot_run_backfills(self) -> None:
        """A misfit is replaced by a model that runs, not dropped."""
        from lilbee.catalog.types import ModelCompat
        from lilbee.cli.tui.screens.catalog_grouping import for_you_by_role
        from lilbee.runtime.hardware import FitLevel

        rows = [
            self._row(
                "ChatHuge", "chat", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.WONT_RUN
            ),
            self._row(
                "ChatSpare",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=FitLevel.FITS,
                featured=False,
            ),
        ]
        (pick,) = for_you_by_role(rows)
        assert pick.name == "ChatSpare"
        assert pick.fit is not None
        assert pick.fit.level is FitLevel.FITS

    def test_the_backfill_takes_the_most_downloaded_row_that_runs(self) -> None:
        """Popularity separates the substitutes.

        Ordered so the expected pick is wrong under the two orders it could be
        confused with: input order yields Middle, fit-then-name yields Aardvark.
        """
        from lilbee.catalog.types import ModelCompat
        from lilbee.cli.tui.screens.catalog_grouping import for_you_by_role
        from lilbee.runtime.hardware import FitLevel

        def spare(name, fit_level, downloads):
            return self._row(
                name,
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=fit_level,
                featured=False,
                downloads=downloads,
            )

        rows = [
            self._row(
                "ChatHuge", "chat", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.WONT_RUN
            ),
            spare("Middle", FitLevel.TIGHT, 500),
            spare("Aardvark", FitLevel.FITS, 10),
            spare("Zebra", FitLevel.FITS, 900),
        ]
        (pick,) = for_you_by_role(rows)
        assert pick.name == "Zebra"

    def test_a_featured_row_that_runs_is_never_replaced(self) -> None:
        """The rail does not reach past a featured row that already fits."""
        from lilbee.catalog.types import ModelCompat
        from lilbee.cli.tui.screens.catalog_grouping import for_you_by_role
        from lilbee.runtime.hardware import FitLevel

        rows = [
            self._row("Zeta", "chat", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.FITS),
            self._row(
                "Alpha",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=FitLevel.FITS,
                featured=False,
            ),
        ]
        (pick,) = for_you_by_role(rows)
        assert pick.name == "Zeta"

    def test_a_safety_stripped_row_is_never_offered(self) -> None:
        """The rail is a recommendation, not a listing; stripped rows stay out."""
        from lilbee.catalog.types import ModelCompat
        from lilbee.cli.tui.screens.catalog_grouping import for_you_by_role
        from lilbee.runtime.hardware import FitLevel

        # The stripped row sorts first, so the pick proves the exclusion.
        rows = [
            self._row(
                "ChatAlpha",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=FitLevel.FITS,
                stripped=True,
            ),
            self._row("ChatGood", "chat", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.FITS),
        ]
        (pick,) = for_you_by_role(rows)
        assert pick.name == "ChatGood"

    def test_the_backfill_skips_a_safety_stripped_row(self) -> None:
        rows = [
            self._row(
                "ChatHuge", "chat", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.WONT_RUN
            ),
            self._row(
                "ChatStripped",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=FitLevel.FITS,
                featured=False,
                downloads=900,
                stripped=True,
            ),
            self._row(
                "ChatSpare",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=FitLevel.FITS,
                featured=False,
                downloads=10,
            ),
        ]
        (pick,) = for_you_by_role(rows)
        assert pick.name == "ChatSpare"

    def test_a_safety_stripped_row_is_offered_when_the_opt_in_is_on(self, monkeypatch) -> None:
        """The opt-in restores stripped rows to the rail they were cut from."""
        from lilbee.catalog.types import ModelCompat
        from lilbee.cli.tui.screens.catalog_grouping import for_you_by_role
        from lilbee.core.config import cfg
        from lilbee.runtime.hardware import FitLevel

        monkeypatch.setattr(cfg, "include_uncensored", True)
        # The stripped row sorts first, so the pick proves the inclusion.
        rows = [
            self._row(
                "ChatAlpha",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=FitLevel.FITS,
                stripped=True,
            ),
            self._row("ChatGood", "chat", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.FITS),
        ]
        (pick,) = for_you_by_role(rows)
        assert pick.name == "ChatAlpha"

    def test_a_role_with_nothing_runnable_yields_no_pick(self) -> None:
        """An empty role is a legitimate outcome, not an error."""
        from lilbee.catalog.types import ModelCompat
        from lilbee.cli.tui.screens.catalog_grouping import for_you_by_role
        from lilbee.runtime.hardware import FitLevel

        rows = [
            self._row(
                "ChatHuge", "chat", compat=ModelCompat.SUPPORTED, fit_level=FitLevel.WONT_RUN
            ),
            self._row(
                "ChatBad",
                "chat",
                compat=ModelCompat.UNSUPPORTED,
                fit_level=FitLevel.FITS,
                featured=False,
            ),
        ]
        assert for_you_by_role(rows) == []

    def test_a_failed_probe_picks_the_smallest_row_across_featured(self) -> None:
        """Nothing is measured, so size decides across the featured boundary."""
        rows = [
            self._row(
                "BigA",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=None,
                sort_size=101.2,
            ),
            self._row(
                "BigB",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=None,
                sort_size=101.2,
            ),
            self._row(
                "Small",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=None,
                featured=False,
                downloads=900_000,
                sort_size=1.4,
            ),
        ]
        (pick,) = for_you_by_role(rows)
        assert pick.name == "Small"

    def test_a_failed_probe_breaks_size_ties_alphabetically(self) -> None:
        """Popularity does not decide when nothing is measured."""
        rows = [
            self._row(
                "Zebra",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=None,
                featured=False,
                downloads=900,
                sort_size=1.4,
            ),
            self._row(
                "Aardvark",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=None,
                featured=False,
                downloads=10,
                sort_size=1.4,
            ),
        ]
        (pick,) = for_you_by_role(rows)
        assert pick.name == "Aardvark"

    def test_a_working_probe_keeps_featured_leads_regardless_of_size(self) -> None:
        """A measured featured row wins over a smaller non-featured row."""
        rows = [
            self._row(
                "BigA",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=FitLevel.FITS,
                sort_size=101.2,
            ),
            self._row(
                "BigB",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=FitLevel.FITS,
                sort_size=101.2,
            ),
            self._row(
                "Small",
                "chat",
                compat=ModelCompat.SUPPORTED,
                fit_level=FitLevel.FITS,
                featured=False,
                downloads=900_000,
                sort_size=1.4,
            ),
        ]
        (pick,) = for_you_by_role(rows)
        assert pick.name == "BigA"


async def test_spinner_tick_updates_the_loading_more_hint() -> None:
    """The mid-fetch hint refresh, driven directly rather than via a timer race.

    Only a real interval tick landing while a page fetch was in flight reached
    this branch, so it covered on fast runners and not on slow ones.
    """
    from textual.widgets import Static

    from tests._async_wait import wait_until

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._active_tab_id_cache = "chat"
        screen._grid_view = True
        # The hint mounts via the compose cascade, which needs more than one
        # tick on the slower runners.
        await wait_until(pilot, lambda: bool(screen.query("#grid-chat .scroll-hint")))
        hint = screen.query_one("#grid-chat .scroll-hint", Static)

        screen._loading_more = True
        screen._spinner_frame = 0
        screen._tick_loading_spinner()
        await pilot.pause()

        assert "loading more models" in str(hint.render()).lower()


async def test_grid_remount_does_not_steal_the_filter_focus() -> None:
    """A remount that lands after `/` leaves the cursor in the filter."""
    from textual.widgets import Input

    from lilbee.cli.tui.screens.catalog import GridSection

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._grid_view = True
        screen.action_focus_search()
        await pilot.pause()
        assert isinstance(screen.focused, Input), "setup: filter should hold focus"

        rows = [_row("filter-focus-row")]
        screen._remount_grid_sections([GridSection(heading="Chat", rows=rows)], hf_count=0)
        await pilot.pause()
        assert isinstance(screen.focused, Input), (
            f"a grid remount stole the filter focus; now on {screen.focused}"
        )


async def test_focus_search_wins_against_an_already_queued_focus() -> None:
    """A mount-path list focus landing after `/` must leave the filter alone.

    _focus_list_item runs from call_after_refresh, so it can be scheduled
    before the user presses `/` and still execute afterwards, taking the cursor
    out of the field they just opened. Driven directly rather than through a
    mount race so the path is reached by construction.
    """
    from textual.widgets import Input

    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._grid_view = False
        await pilot.pause()

        # The real sequence: `/` focuses the filter, then a mount-path callback
        # that was already scheduled lands and tries to focus the list.
        # _focus_list_item no-ops on an empty list, so give it a row to focus:
        # without this the assertion below cannot fail.
        from lilbee.cli.tui.widgets.model_list import ModelListSection

        screen._list_widget.set_rows(
            [ModelListSection(heading=None, rows=[_row("focus-race-row")])]
        )
        await pilot.pause()
        assert screen._list_widget.option_count, "setup: the list needs a focusable row"

        screen.action_focus_search()
        await pilot.pause()
        assert isinstance(screen.focused, Input), "setup: `/` should focus the filter"
        screen._focus_list_item(0)
        await pilot.pause()
        await pilot.pause()

        assert isinstance(screen.focused, Input), (
            f"a focus queued before `/` outlived it; cursor ended on {screen.focused}"
        )


async def test_grid_search_cta_shows_a_bracketed_query_as_written() -> None:
    """The query is user-typed; ``[/x]`` must not parse as a closing tag."""
    async with _CatalogTestApp().run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        screen = pilot.app.query_one(CatalogScreen)
        screen._activation_settled = True
        screen._get_search_text = lambda: "qwen[/x]"  # type: ignore[method-assign]
        screen._mount_grid_ctas(hf_count=0)
        await pilot.pause()
        ctas = [str(w.render()) for w in screen._grid_container.query(".search-hf-cta")]
    assert any("qwen[/x]" in text for text in ctas)


def test_a_new_screen_has_no_stamp_figure_when_the_memory_probe_fails(monkeypatch) -> None:
    monkeypatch.setattr("lilbee.cli.tui.screens.catalog.fit_budget", lambda: None)
    screen = CatalogScreen()
    assert screen._fit_budget is None


def test_a_new_screen_stamps_a_row_by_the_fleet_not_the_largest_card(monkeypatch) -> None:
    """Two 8 GB cards: a 12 GB row fits the 16 GB sum, which a stamp by one card would refuse."""
    monkeypatch.setattr(
        "lilbee.cli.tui.screens.catalog.fit_budget",
        lambda: FitBudget(fleet_bytes=16 * 1024**3, card_bytes=8 * 1024**3),
    )
    screen = CatalogScreen()
    row = _row("twelve")
    row.sort_size = 12.0
    screen._stamp_fit([row])
    assert row.fit == FitChip(level=FitLevel.FITS, headroom_gb=4.0)


_GIB = 1024**3
_OFFLOAD_HOST = FitBudget(
    fleet_bytes=6 * _GIB, card_bytes=6 * _GIB, offload_headroom_bytes=24 * _GIB
)


def _encoder_row(*, task: str = ModelTask.EMBEDDING) -> LocalCatalogRow:
    from lilbee.cli.tui.screens.catalog_utils import catalog_to_row

    model = make_test_catalog_model(
        task=task, size_gb=8.5, hf_repo="acme/m", gguf_filename="m.gguf"
    )
    return catalog_to_row(model, installed=False)


class _Spawned:
    """Records the workers a bare screen starts, in place of Textual's worker manager."""

    def __init__(self, screen: CatalogScreen) -> None:
        self.calls: list[tuple[object, bool]] = []
        screen.run_worker = self  # type: ignore[method-assign,assignment]

    def __call__(self, work: object, *, thread: bool = False) -> None:
        self.calls.append((work, thread))


def _bare_screen(budget: FitBudget | None = _OFFLOAD_HOST) -> tuple[CatalogScreen, _Spawned]:
    from lilbee.app.services import get_services

    get_services().hf_client._layout_cache.clear()
    screen = CatalogScreen.__new__(CatalogScreen)
    screen._fit_budget = budget
    screen._layout_probed = set()
    screen._data_version = 0
    return screen, _Spawned(screen)


def _keep_layout(layout: ExpertLayout, repo: str = "acme/m", filename: str = "m.gguf") -> None:
    from lilbee.app.services import get_services

    get_services().hf_client.cache_layout(repo, filename, layout)


def test_stamp_fit_never_probes_on_the_ui_thread(monkeypatch) -> None:
    """An 8.5 GiB model on a 6 GiB card: the room is not its own, and no network ran."""
    from lilbee.catalog import compat

    def probe(_url: str) -> GgufHeader:
        raise AssertionError("a header was read while stamping")

    monkeypatch.setattr(compat, "probe_header", probe)
    screen, spawned = _bare_screen()
    row = _encoder_row()
    screen._stamp_fit([row])
    assert row.fit is not None
    assert row.fit.level is FitLevel.WONT_RUN
    assert [thread for _work, thread in spawned.calls] == [True]


@pytest.mark.parametrize("task", [ModelTask.CHAT, ModelTask.EMBEDDING])
def test_stamp_fit_gives_a_dense_model_no_headroom(task: str) -> None:
    screen, _spawned = _bare_screen()
    _keep_layout(ExpertLayout.DENSE)
    row = _encoder_row(task=task)
    screen._stamp_fit([row])
    assert row.fit == FitChip(level=FitLevel.WONT_RUN, headroom_gb=-2.5)


@pytest.mark.parametrize("task", [ModelTask.CHAT, ModelTask.EMBEDDING])
def test_stamp_fit_credits_a_model_whose_kept_header_names_experts(task: str) -> None:
    screen, _spawned = _bare_screen()
    _keep_layout(ExpertLayout.SPARSE)
    row = _encoder_row(task=task)
    screen._stamp_fit([row])
    assert row.fit == FitChip(level=FitLevel.FITS, headroom_gb=21.5)


def test_the_layout_worker_fills_the_cache_and_the_restamp_credits_the_row(monkeypatch) -> None:
    from lilbee.catalog import compat
    from lilbee.cli.tui.screens import catalog as catalog_screen

    monkeypatch.setattr(compat, "probe_header", lambda _u: GgufHeader("qwen3moe", "model", 128))
    landed: list[object] = []
    monkeypatch.setattr(
        catalog_screen, "call_from_thread", lambda _w, fn, *a: landed.append((fn, a))
    )
    screen, spawned = _bare_screen()
    screen._refresh_view = lambda: None  # type: ignore[method-assign]
    rows = [_encoder_row()]
    screen._stamp_fit(rows)
    assert rows[0].fit is not None
    assert rows[0].fit.level is FitLevel.WONT_RUN
    [(work, _thread)] = spawned.calls
    work()  # type: ignore[operator]
    assert [fn for fn, _args in landed] == [screen._restamp_fit]
    screen._restamp_fit()
    screen._stamp_fit(rows)
    assert rows[0].fit == FitChip(level=FitLevel.FITS, headroom_gb=21.5)
    assert screen._data_version == 1


def test_a_row_that_fits_the_card_still_gets_its_layout_read() -> None:
    """The chip shows the room left, so a small sparse model reads its headroom too."""
    screen, spawned = _bare_screen()
    small = _encoder_row()
    small.sort_size = 0.5
    screen._stamp_fit([small])
    assert len(spawned.calls) == 1


def test_stamp_fit_starts_one_worker_per_file() -> None:
    screen, spawned = _bare_screen()
    rows = [_encoder_row()]
    screen._stamp_fit(rows)
    screen._stamp_fit(rows)
    assert len(spawned.calls) == 1


def _glob_row() -> LocalCatalogRow:
    from lilbee.cli.tui.screens.catalog_utils import catalog_to_row

    model = make_test_catalog_model(size_gb=8.5, hf_repo="acme/m", gguf_filename="*.gguf")
    return catalog_to_row(model, installed=False)


@pytest.mark.parametrize("row", [_glob_row(), _row("remote")], ids=["glob name", "remote row"])
def test_stamp_fit_starts_no_worker_for_a_row_with_no_file_to_read(row: LocalCatalogRow) -> None:
    screen, spawned = _bare_screen()
    screen._stamp_fit([row])
    assert spawned.calls == []


def test_stamp_fit_starts_no_worker_without_a_budget_or_headroom() -> None:
    screen, spawned = _bare_screen(None)
    screen._stamp_fit([_encoder_row()])
    plain, plain_spawned = _bare_screen(FitBudget(fleet_bytes=6 * _GIB, card_bytes=6 * _GIB))
    plain._stamp_fit([_encoder_row()])
    assert spawned.calls == [] and plain_spawned.calls == []


def test_row_entry_file_names_the_variant_file_of_a_family_row() -> None:
    from lilbee.cli.tui.screens.catalog import _row_entry_file
    from lilbee.cli.tui.screens.catalog_utils import variant_to_row

    variant = ModelVariant(
        hf_repo="a/Llama-GGUF", filename="llama.gguf", param_count="8B", quant="Q4", size_mb=4600
    )
    family = ModelFamily(
        slug="llama", name="Llama", task=ModelTask.CHAT, description="x", variants=(variant,)
    )
    row = variant_to_row(variant, family, installed=False)
    assert _row_entry_file(row) == ("a/Llama-GGUF", "llama.gguf")
    assert _row_entry_file(_encoder_row()) == ("acme/m", "m.gguf")
    assert _row_entry_file(_row("remote")) == ("", "")
