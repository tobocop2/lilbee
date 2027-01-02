"""Catalog screen -- browse and install models via grid or list view."""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Iterable
from copy import copy
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import partial
from typing import ClassVar, NamedTuple

from textual import getters, on, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Container, Horizontal, VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches
from textual.events import Click, DescendantFocus, MouseScrollDown
from textual.notifications import SeverityLevel
from textual.screen import ModalScreen, Screen
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Footer, Input, Static, TabbedContent, TabPane
from textual.worker import Worker, WorkerState

from lilbee.app import engine_service
from lilbee.app.fit import fit_judge
from lilbee.app.models import remove_model_data
from lilbee.app.services import get_services
from lilbee.catalog import (
    CatalogModel,
    ModelFamily,
    ModelVariant,
    disk_shortfall,
    get_catalog,
    get_families,
    listed_models,
    with_hub_data,
)
from lilbee.catalog.download import (
    _BYTES_PER_GB,
    ListingFailedError,
    ListingOfflineError,
    plan_pull,
    preflight,
)
from lilbee.catalog.formatting import search_key
from lilbee.catalog.hf_client import hf_token
from lilbee.catalog.models import CatalogResult, dedupe_models
from lilbee.catalog.picks import peek_pick
from lilbee.catalog.refs import (
    canonical_ref,
    first_file_ref,
    is_bare_hf_repo,
    is_gguf_filename,
    matching_ref,
    repo_key,
)
from lilbee.catalog.runnable import TASK_ROLE
from lilbee.catalog.types import (
    LoadAnswer,
    ModelCompat,
    ModelFormat,
    ModelSource,
    ModelTask,
    ReadFailure,
    read_failure_text,
)
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.engine_install_flow import confirm_and_install, install_then
from lilbee.cli.tui.format_rows import FormatRow, format_rows
from lilbee.cli.tui.mount_guard import CallWhileOpen
from lilbee.cli.tui.screens.catalog_fit import (
    FitBoard,
    FitWork,
    Rails,
    RowKey,
    is_refused,
    key_of,
    refused_keys,
    variant_model,
    work_for,
)
from lilbee.cli.tui.screens.catalog_grouping import (
    GridSection,
    flatten_sections,
    for_you_by_role,
    for_you_candidates,
    group_frontier_rows,
    group_task_rows_with_picks,
    listed_sections,
    row_cache_signature,
    sort_installed,
)
from lilbee.cli.tui.screens.catalog_utils import (
    SORT_KEYS,
    TAB_CHAT,
    TAB_DISCOVER,
    TAB_EMBED,
    TAB_ID_TO_TASK,
    TAB_LIBRARY,
    TAB_RERANK,
    TAB_VISION,
    TASK_TAB_IDS,
    CatalogRow,
    CatalogRowKind,
    FrontierCatalogRow,
    KeyStatus,
    LocalCatalogRow,
    SourceMode,
    catalog_to_row,
    family_to_size_variants,
    frontier_row_from_remote,
    matches_search,
    next_source_mode,
    remote_to_row,
    row_delete_id,
    variant_to_row,
    with_installed_formats,
)
from lilbee.cli.tui.spinner import SPINNER_FRAMES
from lilbee.cli.tui.thread_safe import call_from_thread
from lilbee.cli.tui.widgets.bottom_bars import BottomBars
from lilbee.cli.tui.widgets.catalog_detail import CatalogDetailDrawer
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.cli.tui.widgets.discover_rails import DiscoverRails
from lilbee.cli.tui.widgets.format_picker import FormatPicker
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from lilbee.cli.tui.widgets.model_list import ModelList, ModelListSection, section_title
from lilbee.cli.tui.widgets.model_pick import apply_model_pick
from lilbee.cli.tui.widgets.status_bar import ViewTabs
from lilbee.cli.tui.widgets.task_bar import TaskBar
from lilbee.cli.tui.widgets.task_bar_controller import download_label
from lilbee.cli.tui.widgets.top_bars import TopBars
from lilbee.core.config import cfg
from lilbee.modelhub.fit_judge import FileAnswer, KeptFits
from lilbee.modelhub.model_manager import RemoteModel, classify_all_remote_models
from lilbee.modelhub.pick_check import is_refused_pick, judge_models, runs
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.roles import WorkerRole
from lilbee.providers.sdk_backend import PROVIDER_API_KEY_FIELD

log = logging.getLogger(__name__)

# Rows per browse page for the active task. Must exceed one viewport (about
# five cards a row, four rows) or the grid paints part-empty under the
# "keep scrolling" hint.
_HF_PAGE_SIZE = 24
# Rows per search page. Wider than a browse page: matches are spread across
# the hub rather than sitting at one offset.
_HF_SEARCH_LIMIT = 50
_HF_LOAD_MORE_TRIGGER = 4
_ALL_TASKS = tuple(ModelTask)
_READ_FAILURE_NOTES: dict[ReadFailure, str] = {
    ReadFailure.UNREACHABLE: msg.CATALOG_HUB_UNREACHABLE,
    ReadFailure.REFUSED: msg.CATALOG_HUB_REFUSED,
}


def _read_failure_note(failure: ReadFailure) -> str:
    """The catalog line for *failure*; a refused setting offers no retry."""
    return _READ_FAILURE_NOTES.get(failure) or read_failure_text(failure)


# Which config model-role field a selected model is assigned to, keyed by its task.
# Remote/frontier rows surface into their matching task tab, so selecting one must
# persist to that role, not always to chat_model.
_TASK_TO_MODEL_FIELD: dict[ModelTask, str] = {
    ModelTask.CHAT: "chat_model",
    ModelTask.EMBEDDING: "embedding_model",
    ModelTask.VISION: "vision_model",
    ModelTask.RERANK: "reranker_model",
}

# Warning shown when a frontier row whose key is not usable is selected.
_KEY_PROBLEM_MESSAGE: dict[KeyStatus, str] = {
    KeyStatus.MISSING_KEY: msg.CATALOG_NEEDS_KEY,
    KeyStatus.INVALID_KEY: msg.CATALOG_KEY_REJECTED,
}


def _model_field_for_task(task: ModelTask | str) -> str:
    return _TASK_TO_MODEL_FIELD.get(ModelTask(task), "chat_model")


class _PullState(StrEnum):
    """What a pull check found, other than a refusal."""

    INSTALLED = "installed"


def _pull_refusal(model: CatalogModel) -> tuple[str, SeverityLevel] | _PullState | None:
    """Why the pull of *model* should not be enqueued, or None when it should.

    Charges the pull plan the download itself runs. It asks the Hub, so it
    runs on a worker thread, never the UI thread.
    """
    try:
        engine = None
        if model.format is ModelFormat.GGUF:
            engine = get_services().engines.for_ref(model.pull_ref)
        plan = plan_pull(model, cfg.models_dir, engine, hf_token())
        if plan.files and not plan.missing:
            return _PullState.INSTALLED
        shortfall = preflight(plan, cfg.models_dir)
    except (ListingOfflineError, ListingFailedError):
        # No listing, no file set: the row's own approximation is the only figure.
        log.debug("Could not list %s", model.hf_repo, exc_info=True)
        shortfall = disk_shortfall(
            cfg.models_dir, model.hf_repo, int(model.size_gb * _BYTES_PER_GB)
        )
    except Exception as exc:
        # The download would fail the same way, so say why and enqueue nothing.
        return str(exc), "error"
    return None if shortfall is None else (shortfall, "warning")


def _unfit_reason(model: CatalogModel) -> str | None:
    """Why *model* does not run here; None when it runs or nobody can tell.

    A refused pick is left to the download, which says so itself.
    """
    if model.compat is ModelCompat.UNSUPPORTED:
        return None
    answer = fit_judge().check(model)
    if answer is None or answer.fit is None or runs(answer.fit):
        return None
    left_out = is_refused_pick(model, answer, hf_client=get_services().hf_client)
    return None if left_out else answer.fit.reason


def _use_installed(app: LilbeeApp, model: CatalogModel) -> None:
    """Make the installed *model* the model of its role."""
    apply_model_pick(
        app,
        key=_model_field_for_task(model.task),
        ref=model.pull_ref,
        on_done=lambda: app.notify(msg.CATALOG_USING_INSTALLED.format(name=model.display_name)),
    )


_WORKER_FETCH_HF = "fetch_hf_models"
_WORKER_FETCH_MORE_HF = "fetch_more_hf"
_WORKER_FETCH_REMOTE = "fetch_remote_models"
_WORKER_FETCH_SEARCH = "fetch_hf_search"
_WORKER_FETCH_FRONTIER = "fetch_frontier_models"
_WORKER_FETCH_FAMILIES = "fetch_families"
_WORKER_FETCH_INSTALLED = "fetch_installed_hub_rows"
_WORKER_CHECK_PULL = "check_pull"
_WORKER_CHECK_FITS = "check_fits"

# The waits before a check that failed for a passing reason is made again, then none until the
# user comes back to the catalog.
_RETRY_DELAYS_S = (30.0, 60.0, 120.0, 300.0)

_GRID_PAGE_ROWS = 3
_LIST_PAGE_ROWS = 10
_RAIL_ROWS = 6

# Per-tab DOM ids: f"grid-{tab_id}" / f"list-{tab_id}". Memoized on the
# screen so each access is one dict lookup, not a DOM walk.
_GRID_ID_PREFIX = "grid-"
_LIST_ID_PREFIX = "list-"

# Toggles the filter Input between revealed and `display: none` (catalog.tcss).
_HIDDEN_CLASS = "-hidden"
_HIDDEN_LIST_MAX = 10
_HIDDEN_LIST_TIMEOUT_S = 15.0

# Refresh cycles the initial tab activation waits for the tab strip's children
# to mount before giving up (they mount a frame after construction; a slow host
# can take several).
_TAB_ACTIVATION_RETRY_BUDGET = 20

_SORT_CYCLE: tuple[str, ...] = ("Name", "Downloads", "Size", "Params")

# Spinner cadence for the catalog pagination/search loading indicator: cycled on
# a 100 ms timer while the catalog fetches more HF rows or a remote search is in
# flight, so the wait always shows a moving signal instead of an empty pane. The
# frames come from the shared, Rich-sourced ``SPINNER_FRAMES``.
_SPINNER_INTERVAL_S = 0.1

_RowCacheKey = tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class _RowCacheEntry:
    """Memoized output of one ``_all_*_rows`` builder."""

    key: _RowCacheKey
    rows: list[LocalCatalogRow]


class _GridCacheKey(NamedTuple):
    """Per-tab identity of a painted grid; equal keys mean nothing to repaint."""

    version: tuple[int, int]
    rows: tuple[tuple[str, bool], ...]
    search: str


class _GridCursor(NamedTuple):
    """The focused grid's section heading and the card under its cursor."""

    heading: str
    position: int | None
    key: tuple[CatalogRowKind, str] | None


def _hf_count(rows: list[LocalCatalogRow], task: ModelTask | None) -> int:
    """The Hub rows of *task* among *rows*; a listed row has its own section count."""
    return sum(1 for r in rows if r.listed_by is None and (task is None or r.task == task.value))


def _list_sections(
    rows: list[LocalCatalogRow], sources: dict[EngineName, engine_service.ModelListSource]
) -> list[ModelListSection]:
    """The list view of *rows*: the unlisted rows, then one section for each model list."""
    others: list[CatalogRow] = [r for r in rows if r.listed_by is None]
    sections = [ModelListSection(heading=None, rows=others)]
    for section in listed_sections(rows, sources):
        sections.append(ModelListSection(section.heading, section.rows, section.note))
    return sections


def _local_rows(rows: Iterable[CatalogRow]) -> list[LocalCatalogRow]:
    """The *rows* that are no cloud model."""
    return [r for r in rows if r.kind == CatalogRowKind.LOCAL]


def _shown_children(container: Widget) -> list[Widget]:
    """The children of *container* that are not being removed."""
    # Each display flag is read live: the cached displayed_children list keeps a
    # widget whose removal started after the last mount.
    return [w for w in container.children if w.display]


def _shown_sections(container: Widget) -> tuple[list[ModelGrid], list[Static]]:
    """The grids and section headings of *container* that are not being removed."""
    shown = _shown_children(container)
    # isinstance: the children mix headings, grids and CTA lines
    grids = [w for w in shown if isinstance(w, ModelGrid)]
    headings = [w for w in shown if isinstance(w, Static) and w.has_class("section-heading")]
    return grids, headings


def _installed_name(name: str, installed: set[str]) -> str | None:
    """The entry of *installed* that names the model or the bare repo *name*, or None."""
    held = matching_ref(name, installed)
    if held is not None or not is_bare_hf_repo(name):
        return held
    wanted = repo_key(name)
    return min((n for n in installed if repo_key(n) == wanted), default=None)


class _CatalogPane(TabPane):
    """A tab pane whose focus never picks its tab."""

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        event.prevent_default()


class CatalogScreen(CallWhileOpen, Screen[None]):
    """Model catalog with grid (default) and list views."""

    app: LilbeeApp  # type: ignore[assignment]

    CSS_PATH = "catalog.tcss"
    AUTO_FOCUS = ""  # the model grids are mounted dynamically; focused in on_mount

    HELP = (
        "# Catalog\n"
        "Six tabs: Discover (curated landing), Chat / Embed / Vision / Rerank,\n"
        "and Library (your installed local + activated cloud APIs).\n\n"
        "## Navigation\n"
        "- Arrows / j k h l: move the card cursor.\n"
        "- 1-6: jump to tab N (the numerals are shown on the tab strip).\n"
        "- < / >: step to the previous / next tab.\n"
        "- Tab / Shift+Tab: cycle focus.\n\n"
        "## Actions\n"
        "- Enter: install the highlighted model, or use it if installed or cloud.\n"
        "- Space: toggle select.\n"
        "- d / Backspace / x: delete an installed model (two presses to confirm).\n"
        "- i: open the info modal for the highlighted card.\n"
        "- Right Arrow: expand a family card to show its size variants.\n\n"
        "## Filters and views\n"
        "- /: filter the active tab (Esc clears).\n"
        "- s: cycle sort (Name / Downloads / Size / Params).\n"
        "- v: toggle Grid vs List view on a task tab.\n"
        "- o: cycle source chip [local | cloud | both] on a task tab.\n"
        "- n: load more HF rows (or just keep scrolling).\n\n"
        "## Detail drawer\n"
        "- Ctrl+B: toggle the right-pane detail drawer.\n"
        "  Shows fit chip, size variants, license, description.\n\n"
        "## Fit chip\n"
        "- Green 'fits': lilbee loads this model on this computer.\n"
        "- Amber 'tight': lilbee loads it, with little memory left.\n"
        '- Red "won\'t run": lilbee cannot load it here. The drawer says why.\n'
        "- 'not checked', or no chip: lilbee did not check this model yet.\n\n"
        "## Other\n"
        "- q / Esc: back."
    )
    _SCROLL_GROUP = Binding.Group("Scroll", compact=True)
    _TAB_GROUP = Binding.Group("Tabs", compact=True)

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("q", "go_back", "Back", show=True),
        Binding("escape", "go_back", "", show=False),
        # Help-panel only: the footer keeps the keys that move between views plus the
        # one this screen is for, which is search. Switching grid for list is a
        # preference, not a way around the catalog.
        Binding("v", "toggle_view", "Grid/List", show=False),
        Binding("slash", "focus_search", "Search", show=True),
        # `d` is bound but help-panel only, like everything here that is not search
        # and info: the footer carries the keys that move between views plus the two
        # verbs this screen is for. It stays discoverable via F2 and `?`.
        Binding("i", "show_info", "Info", show=True),
        Binding("d", "delete_model", "Delete", show=False),
        Binding("backspace", "delete_model", "Delete", show=False),
        Binding("x", "delete_model", "Delete", show=False),
        Binding("j", "cursor_down", "Nav", show=False, group=_SCROLL_GROUP),
        Binding("k", "cursor_up", "Nav", show=False, group=_SCROLL_GROUP),
        # Arrows move the card cursor too (auto-scrolls into view) so
        # the highlight follows the visible region. Decoupling them
        # into pure viewport scroll left a stale highlight on the
        # previously-focused card.
        Binding("down", "cursor_down", "Down", show=False, group=_SCROLL_GROUP),
        Binding("up", "cursor_up", "Up", show=False, group=_SCROLL_GROUP),
        # priority=True so vim jump-to-top/bottom always wins over the
        # focused ModelGrid's enter/select binding when keys collide.
        Binding("g", "jump_top", "Top", show=False, group=_SCROLL_GROUP, priority=True),
        Binding("G", "jump_bottom", "End", show=False, group=_SCROLL_GROUP, priority=True),
        Binding("space", "page_down", "PgDn", show=False, group=_SCROLL_GROUP),
        Binding("ctrl+d", "page_down", "PgDn", show=False, group=_SCROLL_GROUP),
        Binding("ctrl+u", "page_up", "PgUp", show=False, group=_SCROLL_GROUP),
        # Help-panel only; the sort-label surfaces "press n for more" and "press s to
        # sort" on screen instead, which is better than a footer cell.
        Binding("n", "load_more", "More", show=False),
        Binding("s", "cycle_sort", "Sort", show=False),
        Binding("ctrl+b", "toggle_drawer", "Detail", show=False),
        # `o` for origin, not `c`: `c` is the app-wide jump to Chat. An app
        # binding may only be shadowed by a screen key the footer explains,
        # and this one is hidden, so it would have flipped the source filter
        # with nothing on screen to say why.
        Binding("o", "cycle_source", "Source", show=False),
        # ctrl+r reaches the screen while the search box has the focus.
        Binding("ctrl+r", "show_hidden", "Hidden", show=False),
        Binding("ctrl+y", "retry_read", "Retry", show=False),
        Binding("e", "open_engines", "Engines", show=False),
        # Numeric tab shortcuts; 1-6 jump to the corresponding tab in
        # ALL_TAB_IDS order (Discover, Chat, Embed, Vision, Rerank, Library).
        # priority=True so they win against any focused-widget binding that
        # might already grab digits (Textual's Tabs/ContentTabs has its own
        # numeric handling), and over-the-air shortcut feel matches the plan.
        Binding("1", "select_tab(0)", "Discover", show=False, priority=True),
        Binding("2", "select_tab(1)", "Chat", show=False, priority=True),
        Binding("3", "select_tab(2)", "Embed", show=False, priority=True),
        Binding("4", "select_tab(3)", "Vision", show=False, priority=True),
        Binding("5", "select_tab(4)", "Rerank", show=False, priority=True),
        Binding("6", "select_tab(5)", "Library", show=False, priority=True),
        # Tab cycling, shown as a compact pair: stepping between Chat / Embed
        # / Vision / Rerank is the catalog's most-used move and the numbered
        # strip alone did not advertise it. ctrl+arrow conflicts with macOS
        # desktop-space shortcuts, hence vim-style angle brackets.
        # priority=True so the active ModelGrid's own focus cycling doesn't
        # swallow them.
        Binding(
            "less_than_sign",
            "cycle_tab(-1)",
            "Prev tab",
            show=True,
            priority=True,
            group=_TAB_GROUP,
        ),
        Binding(
            "greater_than_sign",
            "cycle_tab(1)",
            "Next tab",
            show=True,
            priority=True,
            group=_TAB_GROUP,
        ),
    ]

    _search_input = getters.query_one("#catalog-search", Input)

    def __init__(self, *, focus_task: str | None = None) -> None:
        super().__init__()
        self._focus_task: str | None = focus_task
        # Empty until the worker lands: get_families() resolves the picks,
        # which hits HuggingFace on the first call of a session. Building it
        # here would block screen construction on the network.
        self._families: list[ModelFamily] = []
        self._families_in_flight = True
        self._fit = FitBoard()
        self._hf_models: list[CatalogModel] = []
        # One read of the engines, taken by the worker that fetches a page of rows.
        self._engine_reads: engine_service.EngineReads | None = None
        self._remote_models: list[RemoteModel] = []
        # Per-task pagination state. Each task tab tracks its own HF offset
        # and has-more flag so paginating in one tab (e.g. Chat) only fetches
        # that task's next page; sibling tabs stay untouched.
        self._hf_offset_by_task: dict[ModelTask, int] = dict.fromkeys(_ALL_TASKS, 0)
        self._hf_has_more_by_task: dict[ModelTask, bool] = dict.fromkeys(_ALL_TASKS, True)
        self._hf_truncated_by_task: dict[ModelTask, bool] = dict.fromkeys(_ALL_TASKS, False)
        self._hf_fetched_tasks: set[ModelTask] = set()
        self._hf_first_fetches: dict[ModelTask, Worker[list[CatalogModel]]] = {}
        self._read_failure: ReadFailure | None = None
        self._rows: list[LocalCatalogRow] = []
        self._sort_column: str = "Name"
        self._sort_ascending: bool = True
        self._pending_delete: str | None = None
        self._installed_names: set[str] = set()
        self._installed_entries: list[CatalogModel] = []
        self._installed_rows_cache: _RowCacheEntry | None = None
        self._grid_view: bool = True
        self._loading_more: bool = False
        # Per-tab grid/list cache keys. Each tab tracks its own last-rendered
        # shape; switching between already-populated tabs is a no-op refresh.
        self._grid_cache_keys: dict[str, _GridCacheKey] = {}
        self._list_cache_keys: dict[str, tuple] = {}
        self._search_in_flight: bool = False
        # Remote-search pagination, keyed on the query the offset belongs to.
        # Distinct from the per-task browse offsets, which page unfiltered rows.
        self._searched_query: str = ""
        self._search_offset: int = 0
        self._search_has_more: bool = False
        self._search_truncated: bool = False
        self._hidden_texts: dict[str, str] = {}
        self._frontier_rows: list[FrontierCatalogRow] = []
        # Bumped on every worker callback so the _all_*_rows caches
        # invalidate even when collection lengths happen to coincide.
        self._data_version: int = 0
        # Bumped when a fit answer changes a chip; the cached rows stay.
        self._fit_version: int = 0
        self._family_rows_cache: _RowCacheEntry | None = None
        self._hf_rows_cache: _RowCacheEntry | None = None
        self._remote_rows_cache: _RowCacheEntry | None = None
        self._view_switching: bool = False
        self._frontier_refresh_timer: Timer | None = None
        self._search_filter_timer: Timer | None = None
        self._remote_search_timer: Timer | None = None
        self._scroll_prefetch_armed_at: float = 0.0
        self._spinner_timer: Timer | None = None
        self._spinner_frame: int = 0
        # Active-tab cache + per-tab widget memoization. Avoids a second
        # query_one on every _grid_container / _list_widget access. Default
        # matches the tab _activate_initial_tab selects on mount.
        self._active_tab_id_cache: str = TAB_CHAT
        self._tab_grid_cache: dict[str, VerticalScroll] = {}
        self._tab_list_cache: dict[str, ModelList] = {}
        # During initial mount Textual fires TabActivated for whichever pane
        # ends up first in compose order (Discover) before our explicit
        # call_after_refresh setter activates Chat. Suppressing cache writes
        # while this flag is False keeps the cache pinned to its TAB_CHAT
        # __init__ default through the race; user-driven tab switches after
        # mount flip the flag and re-arm normal cache updates.
        self._activation_settled: bool = False
        # Refresh cycles left to wait for the tab strip to mount before the
        # initial activation gives up (see _activate_initial_tab).
        self._activation_retries: int = _TAB_ACTIVATION_RETRY_BUDGET
        # Per-tab source mode (local / cloud / both). Defaults to LOCAL on
        # every task tab so the catalog opens on the same row set the
        # mega-grid era surfaced; users opt into cloud-mixed views via `c`.
        self._source_modes: dict[str, SourceMode] = {
            tab_id: SourceMode.LOCAL for tab_id in TASK_TAB_IDS
        }

    def _grid_for_tab(self, tab_id: str) -> VerticalScroll:
        """Return (and memoize) the scroll container hosting *tab_id*'s grids.

        Discover's container is the DiscoverRails scroll itself, so cursor
        actions and leave handlers always operate on the visible tab's grids
        (never a hidden sibling pane's). Cached references are validated via
        ``is_running`` so a stale post-remount handle gets refreshed
        transparently.
        """
        cached = self._tab_grid_cache.get(tab_id)
        if cached is not None and cached.is_running:
            return cached
        selector = "#discover-rails" if tab_id == TAB_DISCOVER else f"#{_GRID_ID_PREFIX}{tab_id}"
        container = self.query_one(selector, VerticalScroll)
        self._tab_grid_cache[tab_id] = container
        return container

    def _list_for_tab(self, tab_id: str) -> ModelList:
        """Return (and memoize) the ModelList for *tab_id*.

        Discover has no list view; falls through to TAB_CHAT so callers that
        touch ``_list_widget`` while Discover is active never crash.
        """
        target = TAB_CHAT if tab_id == TAB_DISCOVER else tab_id
        cached = self._tab_list_cache.get(target)
        if cached is not None and cached.is_running:
            return cached
        widget = self.query_one(f"#{_LIST_ID_PREFIX}{target}", ModelList)
        self._tab_list_cache[target] = widget
        return widget

    def _grid_mounted(self) -> bool:
        """Whether the active tab's grid container exists to paint into."""
        try:
            self._grid_for_tab(self._active_tab_id_cache)
        except NoMatches:
            return False
        return True

    def _list_mounted(self) -> bool:
        """Whether the active tab's list widget exists to paint into."""
        try:
            self._list_for_tab(self._active_tab_id_cache)
        except NoMatches:
            return False
        return True

    @property
    def _grid_container(self) -> VerticalScroll:
        return self._grid_for_tab(self._active_tab_id_cache)

    @property
    def _list_widget(self) -> ModelList:
        return self._list_for_tab(self._active_tab_id_cache)

    @property
    def _search_focused(self) -> bool:
        """True when the search Input widget owns focus.

        Used to short-circuit digit / single-character action handlers so the
        keystroke lands in the search field instead of activating a tab.
        """
        return isinstance(self.focused, Input)

    @property
    def _filter_open(self) -> bool:
        """True while the filter Input is revealed, independent of focus."""
        return not self._search_input.has_class(_HIDDEN_CLASS)

    def compose(self) -> ComposeResult:
        from lilbee.cli.tui.widgets.grid_list_toggle import GridListToggle

        with TopBars():
            yield ViewTabs()
            yield Input(
                placeholder=msg.CATALOG_FILTER_PLACEHOLDER,
                id="catalog-search",
                classes=_HIDDEN_CLASS,
            )
        # First-run guidance: shown while no chat model resolves, hidden the
        # moment one does. The fit chips on the cards carry the hardware signal.
        yield Static(msg.CATALOG_WELCOME, id="catalog-welcome")
        with Horizontal(id="catalog-toolbar"):
            yield GridListToggle()
            yield Static("", id="sort-label", shrink=True)
            yield Static("", id="catalog-loading-spinner")
        yield Static(msg.CATALOG_ENGINES_LINE, id="catalog-engines")
        # Horizontal split: TabbedContent fills, CatalogDetailDrawer docks
        # right at fixed width and toggles via the -collapsed class. Each
        # per-task tab has its own VerticalScroll + ModelList so prefetch
        # only extends the active tab's grid; the single mega-grid was the
        # source of cross-section viewport jumps on pagination.
        with Horizontal(id="catalog-body"):
            with (
                Container(id="catalog-tabs-wrap"),
                TabbedContent(id="catalog-tabs"),
            ):
                with _CatalogPane(f"1 {msg.CATALOG_TAB_DISCOVER}", id=TAB_DISCOVER):
                    yield DiscoverRails(id="discover-rails")
                with _CatalogPane(f"2 {msg.CATALOG_TAB_CHAT}", id=TAB_CHAT):
                    yield VerticalScroll(
                        id=f"{_GRID_ID_PREFIX}{TAB_CHAT}", classes="catalog-grid-pane"
                    )
                    yield ModelList(id=f"{_LIST_ID_PREFIX}{TAB_CHAT}", info_mark=True)
                with _CatalogPane(f"3 {msg.CATALOG_TAB_EMBED}", id=TAB_EMBED):
                    yield VerticalScroll(
                        id=f"{_GRID_ID_PREFIX}{TAB_EMBED}", classes="catalog-grid-pane"
                    )
                    yield ModelList(id=f"{_LIST_ID_PREFIX}{TAB_EMBED}", info_mark=True)
                with _CatalogPane(f"4 {msg.CATALOG_TAB_VISION}", id=TAB_VISION):
                    yield VerticalScroll(
                        id=f"{_GRID_ID_PREFIX}{TAB_VISION}", classes="catalog-grid-pane"
                    )
                    yield ModelList(id=f"{_LIST_ID_PREFIX}{TAB_VISION}", info_mark=True)
                with _CatalogPane(f"5 {msg.CATALOG_TAB_RERANK}", id=TAB_RERANK):
                    yield VerticalScroll(
                        id=f"{_GRID_ID_PREFIX}{TAB_RERANK}", classes="catalog-grid-pane"
                    )
                    yield ModelList(id=f"{_LIST_ID_PREFIX}{TAB_RERANK}", info_mark=True)
                with _CatalogPane(f"6 {msg.CATALOG_TAB_LIBRARY}", id=TAB_LIBRARY):
                    yield VerticalScroll(
                        id=f"{_GRID_ID_PREFIX}{TAB_LIBRARY}", classes="catalog-grid-pane"
                    )
                    yield ModelList(id=f"{_LIST_ID_PREFIX}{TAB_LIBRARY}", info_mark=True)
            yield CatalogDetailDrawer(id="catalog-detail-drawer", classes="-collapsed")
        with BottomBars():
            yield TaskBar()
            yield Footer()

    def on_mount(self) -> None:
        self.watch(self.app, "chat_is_ready", self._on_chat_ready_changed, init=True)
        self.app.models_changed_signal.subscribe(self, self._on_models_changed)
        self.app.pick_refused_signal.subscribe(self, self._on_pick_refused)
        self._fetch_installed_names()
        self._fetch_families()
        # Force Chat as the initial active tab. Deliberately not
        # `TabbedContent(initial=...)`: that arms `Tabs._on_mount` to assign the
        # active tab unconditionally, and when the app tears down mid-mount
        # Textual's `mount_all` no-ops, so the strip has no Tab children yet and
        # the assignment raises `ValueError: No Tab with id`. Setting it here via
        # call_after_refresh also lets the TabActivated cascade settle first.
        # Chat is the most common landing destination; users opt into
        # Discover via keyboard shortcut.
        self.call_after_refresh(self._activate_initial_tab)
        self.add_class("-grid-view")

    def _activate_initial_tab(self) -> None:
        try:
            tabs = self.query_one("#catalog-tabs", TabbedContent)
        except Exception:
            self._activation_settled = True
            return
        target: str | None
        if self._focus_task is not None:
            # On-ramp: land directly on the requested task tab.
            self._active_tab_id_cache = self._focus_task
            target = self._focus_task
        else:
            target = TAB_CHAT if self._active_tab_id_cache == TAB_CHAT else None
        if target is not None and tabs.active != target:
            try:
                tabs.active = target
            except ValueError:
                # The strip's Tab children mount a frame after construction; on
                # a slow host this refresh callback can still beat them and the
                # setter raises "No Tab with id". Wait out the next refresh.
                if self._activation_retries > 0:
                    self._activation_retries -= 1
                    self.call_after_refresh(self._activate_initial_tab)
                    return
        if not self._activation_settled:
            self._activation_settled = True
        # A tab key pressed before this point changed tabs with no first fetch.
        shown = TAB_ID_TO_TASK.get(self._active_tab_id_cache)
        if shown is not None:
            self._ensure_task_initial_fetch(shown)
        self.call_after_refresh(self._refresh_grid)
        self.call_after_refresh(self._initial_focus_first_grid)
        self._fetch_remote_models()
        self._fetch_frontier_models()
        # Eagerly load the HF catalog for the initial chat tab. Sibling
        # task tabs fetch lazily on first activation (see
        # `_on_catalog_tab_activated`) so opening the catalog only costs
        # one HF round-trip instead of four.
        self._ensure_task_initial_fetch(ModelTask.CHAT)
        self.app.provider_availability_changed_signal.subscribe(
            self, self._on_provider_availability_changed
        )
        # Auto-load more HF rows when scrolled near the bottom in either view.
        # Watch every per-task tab's container plus the Library container.
        # Inactive tabs never scroll, so the handler runs only for the active
        # tab; this is cheaper than tearing down and re-installing the watch
        # on every tab activation.
        for tab_id in (*TASK_TAB_IDS, TAB_LIBRARY):
            with contextlib.suppress(Exception):
                self.watch(
                    self._list_for_tab(tab_id), "scroll_y", self._on_list_scrolled, init=False
                )
                self.watch(
                    self._grid_for_tab(tab_id), "scroll_y", self._on_grid_scrolled, init=False
                )

    def on_unmount(self) -> None:
        with contextlib.suppress(Exception):
            self.app.provider_availability_changed_signal.unsubscribe(self)
        self._stop_spinner_timer()

    def on_screen_suspend(self) -> None:
        """Pause the spinner timer while the screen is offscreen.

        Without this the 100 ms braille tick keeps firing for the full
        TUI session even when the catalog is not visible, costing ~4%
        of main-thread CPU forever.
        """
        self._stop_spinner_timer()
        # isinstance: a dialog is a modal screen, and its close is no return to the catalog
        dialog = isinstance(self.app.screen, ModalScreen)
        self._fit.left = self.app.screen is not self and not dialog

    def on_screen_resume(self) -> None:
        """Re-arm the spinner if a fetch is in flight, and go on judging the rows."""
        if self._fit.left:
            self._fit.left = False
            self._restart_waits()
        self._resume_fits()
        if self._loading_more or self._search_in_flight:
            self._sync_loading_spinner()

    def _stop_spinner_timer(self) -> None:
        if self._spinner_timer is not None:
            self._spinner_timer.stop()
            self._spinner_timer = None

    _FRONTIER_REFRESH_DEBOUNCE = 1.0

    def _on_provider_availability_changed(self, _payload: tuple[str, object]) -> None:
        """Debounced refetch of frontier rows when an API key changes."""
        if self._frontier_refresh_timer is not None:
            self._frontier_refresh_timer.stop()
        self._frontier_refresh_timer = self.set_timer(
            self._FRONTIER_REFRESH_DEBOUNCE, self._fetch_frontier_models
        )

    def _focus_first_grid(self) -> None:
        """Focus the first populated grid widget in the active tab's container."""
        with contextlib.suppress(Exception):
            grids = self._pane_grids_with_rows()
            if grids:
                self.set_focus(grids[0])

    def _initial_focus_first_grid(self) -> None:
        """Focus the first grid on open, unless something already holds focus."""
        if self.focused is not None:
            return
        self._focus_first_grid()

    def _fetch_installed_names(self) -> None:
        """Populate installed identities from the shared ModelManager cache.

        The set contains both the canonical ref (``hf_repo/filename``) and
        the bare ``hf_repo`` so catalog rows whose ref is the repo alone
        still light up as installed when at least one quant of that repo
        has a manifest.

        An unreadable registry leaves the previous set in place and logs.
        The screen must still open, so this is the one place the fault
        stops rather than reaching the user as a crash.
        """
        try:
            manager = get_services().model_manager
            self._installed_names = set(manager.list_native_identities())
            self._installed_entries = list(manager.installed_entries())
        except Exception:
            log.warning("Could not read the model registry; catalog install marks may be stale")
            return
        self._data_version += 1
        self._fetch_installed_hub_rows(self._installed_entries)

    @work(
        thread=True,
        name=_WORKER_FETCH_INSTALLED,
        group=_WORKER_FETCH_INSTALLED,
        exclusive=True,
        exit_on_error=False,
    )
    def _fetch_installed_hub_rows(self, entries: list[CatalogModel]) -> list[CatalogModel]:
        """The installed rows with what HuggingFace says about them."""
        return with_hub_data(entries, hf_client=get_services().hf_client)

    def _active_tab_id(self) -> str:
        """Return the cached active tab id; falls back to TAB_CHAT pre-mount.

        The cache is updated by ``_on_catalog_tab_activated`` so this is a
        bare attribute read, not a DOM walk. Prefer this over a fresh
        ``TabbedContent.active`` lookup on every check.
        """
        return self._active_tab_id_cache

    def _active_task(self) -> ModelTask | None:
        """Return the active tab's task, or None on Discover / Library."""
        return TAB_ID_TO_TASK.get(self._active_tab_id())

    def _active_task_has_more(self) -> bool:
        """True iff the active task tab has another HF page available.

        Discover and Library tabs return False; neither paginates. Under an
        active search this is the search's own flag, so the hint describes the
        result set on screen.
        """
        return self._active_listing_flag(self._search_has_more, self._hf_has_more_by_task)

    def _note_hidden(self, result: CatalogResult) -> None:
        """Remember the rows the listing hid, keyed by repo, with the reason text."""
        self._hidden_texts.update({h.hf_repo: h.text for h in result.hidden})
        self._read_failure = result.read_failure

    def _list_notes(self) -> dict[EngineName, engine_service.ModelListSource]:
        """The notes of the model lists from the last engine read."""
        return self._engine_reads.list_sources if self._engine_reads is not None else {}

    def _hidden_matches(self) -> dict[str, str]:
        """The hidden repos and reasons that match the search; every one with no search.

        A repo that a search for its exact name offered is not hidden.
        """
        needle = search_key(self._get_search_text())
        offered = {m.hf_repo for m in self._hf_models}
        return {
            r: t
            for r, t in self._hidden_texts.items()
            if needle in search_key(r) and r not in offered
        }

    def action_open_engines(self) -> None:
        """Go to the engines."""
        self.app.open_engines_tab()

    def _no_match_note(self) -> str:
        """The read failure, or the text for a search that shows no row; else empty."""
        search = self._get_search_text()
        if self._search_in_flight or self._loading_more:
            return ""
        if self._read_failure is not None:
            return _read_failure_note(self._read_failure)
        if not search:
            return ""
        tab = self._active_tab_id()
        shown: list[CatalogRow] = list(self._rows)
        if tab in TAB_ID_TO_TASK:
            # Adds the cloud rows that the tab's source mode shows.
            shown = self._rows_for_active_tab(self._rows, tab)
        if any(matches_search(row, search) for row in shown):
            return ""
        return msg.CATALOG_NO_MATCH.format(query=search)

    def action_retry_read(self) -> None:
        """Read HuggingFace again after a failed read."""
        if self._read_failure is None:
            return
        self._read_failure = None
        query = self._get_search_text()
        if query:
            self._searched_query = ""
            self._trigger_remote_search(query)
            return
        task = TAB_ID_TO_TASK.get(self._active_tab_id())
        if task is not None:
            self._hf_fetched_tasks.discard(task)
            self._ensure_task_initial_fetch(task)

    def action_show_hidden(self) -> None:
        """List the hidden models that match the search, with the reason for each."""
        hidden = sorted(self._hidden_matches().items())
        if not hidden:
            self.notify(msg.CATALOG_NOTHING_HIDDEN)
            return
        lines = [
            msg.CATALOG_HIDDEN_LINE.format(repo=repo, reason=reason)
            for repo, reason in hidden[:_HIDDEN_LIST_MAX]
        ]
        if len(hidden) > _HIDDEN_LIST_MAX:
            lines.append(msg.CATALOG_HIDDEN_MORE.format(count=len(hidden) - _HIDDEN_LIST_MAX))
        self.notify(
            "\n".join(lines),
            title=msg.CATALOG_HIDDEN_TITLE,
            timeout=_HIDDEN_LIST_TIMEOUT_S,
        )

    def _active_task_truncated(self) -> bool:
        """True iff the active task tab's listing stopped at the scan bound with rows unread."""
        return self._active_listing_flag(self._search_truncated, self._hf_truncated_by_task)

    def _active_listing_flag(self, search_flag: bool, by_task: dict[ModelTask, bool]) -> bool:
        """The search's flag under a search, else the active task's; False off a task tab."""
        task = self._active_task()
        if task is None:
            return False
        if self._get_search_text():
            return search_flag
        return by_task.get(task, False)

    def _hf_fetched_any(self) -> bool:
        """True iff any task has had its first HF page fetched.

        Renders gate HF sections on this so the catalog doesn't paint
        empty HF rows before the first per-task fetch lands.
        """
        return bool(self._hf_fetched_tasks)

    def _ensure_task_initial_fetch(self, task: ModelTask) -> None:
        """Fire the per-task initial HF fetch once; idempotent on repeats."""
        if task in self._hf_fetched_tasks:
            return
        self._hf_fetched_tasks.add(task)
        self._hf_first_fetches[task] = self._fetch_initial_hf_models_for_task(
            task, self._hf_offset_by_task[task]
        )

    def action_toggle_view(self) -> None:
        """Toggle between grid and list view on the active task tab.

        Mid-toggle re-entry would tear the DOM (one toggle's mount_all
        running while the previous toggle's remove_children is still in
        flight). The _view_switching gate makes the toggle atomic.
        Discover and Library tabs don't expose the toggle.
        """
        if self._active_tab_id() not in TASK_TAB_IDS:
            return
        if self._view_switching:
            return
        self._view_switching = True
        try:
            if self._grid_view:
                self._grid_view = False
                self.remove_class("-grid-view")
                self.add_class("-list-view")
                active_task = TAB_ID_TO_TASK.get(self._active_tab_id())
                if active_task is not None:
                    self._ensure_task_initial_fetch(active_task)
                with self.app.batch_update():
                    self._refresh_list()
                self._focus_list_item(0)
            else:
                self._grid_view = True
                self.remove_class("-list-view")
                self.add_class("-grid-view")
                with self.app.batch_update():
                    self._refresh_grid()
                self._focus_first_grid()
        finally:
            self._view_switching = False
        self._sync_grid_list_toggle()

    def _sync_grid_list_toggle(self) -> None:
        from lilbee.cli.tui.widgets.grid_list_toggle import GridListToggle

        with contextlib.suppress(Exception):
            self.query_one(GridListToggle).set_grid(self._grid_view)

    def action_focus_search(self) -> None:
        """Reveal and focus the filter input. Bound to / key.

        ``set_focus`` rather than ``Input.focus()``: Widget.focus() only queues
        the move via ``call_later``, so two pending focus callbacks resolve in
        queue order and whichever lands last wins. Setting it on the screen
        lands now, which keeps `/` from losing to a focus queued beside it.
        """
        self._search_input.remove_class(_HIDDEN_CLASS)
        self.set_focus(self._search_input)

    _SEARCH_FILTER_DEBOUNCE_SECONDS = 0.08
    # The remote leg is a round trip, not a repaint, so it waits for a real
    # pause in typing.
    _REMOTE_SEARCH_DEBOUNCE_SECONDS = 0.45

    @on(Input.Changed, "#catalog-search")
    def _on_search_changed(self, event: Input.Changed) -> None:
        """Schedule a filter pass, and a hub search behind a longer debounce.

        Each keystroke triggers a grid re-render or a list redraw, both of
        which Textual treats as layout invalidations. Without the debounce
        a 5-char term produces 5 full passes; with it, typing collapses
        to a single pass once the user pauses.

        The filter only narrows models already fetched, so a term the catalog
        has not paged to would otherwise read as "no such model".
        """
        if self._search_filter_timer is not None:
            self._search_filter_timer.stop()
        self._search_filter_timer = self.set_timer(
            self._SEARCH_FILTER_DEBOUNCE_SECONDS,
            self._apply_search_filter,
        )
        if self._remote_search_timer is not None:
            self._remote_search_timer.stop()
        # The Input already holds the new value when this fires.
        if not self._get_search_text():
            # Cleared: the next search starts its own result set.
            self._searched_query = ""
            self._search_offset = 0
            self._search_has_more = False
            self._search_truncated = False
            return
        self._remote_search_timer = self.set_timer(
            self._REMOTE_SEARCH_DEBOUNCE_SECONDS,
            lambda: self._trigger_remote_search(self._get_search_text()),
        )

    def _apply_search_filter(self) -> None:
        if self._active_tab_id() == TAB_LIBRARY:
            self._populate_library_list()
            return
        if self._active_tab_id() == TAB_DISCOVER:
            return
        if self._grid_view:
            self._filter_grid()
        else:
            self._filter_list()

    @on(Input.Submitted, "#catalog-search")
    def _on_search_submitted(self, event: Input.Submitted) -> None:
        """Enter dismisses the search box and puts the cursor on the results.

        Typing already runs the filter and the hub search, so there is no query
        left to submit. It must not install: every row is a multi-gigabyte
        download and the top row is whichever one sorted first. Installing is a
        deliberate Enter on the focused card.
        """
        self._focus_first_result()

    def _focus_first_result(self) -> None:
        """Move the cursor to the first match. Focus only, never selection."""
        with contextlib.suppress(Exception):
            if not self._grid_view:
                self._focus_first_list_row()
                return
            self._focus_first_grid_card()

    def _focus_first_list_row(self) -> None:
        """Put the list cursor on the first row, if there is one."""
        if not self._list_widget.option_count:
            return
        self._list_widget.action_first()
        self.set_focus(self._list_widget)

    def _focus_first_grid_card(self) -> None:
        """Put the grid cursor on the first card of the first populated grid."""
        grids = self._pane_grids_with_rows()
        if grids:
            # Widget.focus() queues the move, which can take focus back from the filter.
            self.set_focus(grids[0])
            grids[0].highlighted = 0

    def _trigger_remote_search(self, query: str) -> None:
        """Fire the HF search worker for the active task, unless one is in flight.

        Search is task-scoped so typing on the Chat tab only surfaces chat
        models; embedding/vision/rerank rows can never leak into the active
        list. Non-task tabs (Discover/Library) can't reach this path because
        the search Input is hidden on them.
        """
        if self._search_in_flight or not query:
            return
        active_task = TAB_ID_TO_TASK.get(self._active_tab_id())
        if active_task is None:
            return
        # A new term starts its own result set; only _load_more advances the
        # offset, and only for the query it was fetched under.
        if query != self._searched_query:
            self._searched_query = query
            self._search_offset = 0
            self._search_has_more = False
            self._search_truncated = False
        self._search_in_flight = True
        self._update_sort_label()
        # The toolbar spinner carries this in both views. No toast: typing
        # fires this, so one per pause would stack up over a single term.
        self._sync_loading_spinner()
        self._fetch_hf_search(query, active_task, self._search_offset)

    def _resume_search_if_term_moved_on(self) -> None:
        """Re-run the hub search when the box moved on during the last one.

        ``_trigger_remote_search`` drops a request that arrives mid-flight, so
        the term typed during a round trip would otherwise never reach the hub.
        """
        query = self._get_search_text()
        if query and query != self._searched_query:
            self._trigger_remote_search(query)

    @on(Click, ".search-hf-cta")
    def _on_search_hf_cta_clicked(self) -> None:
        self._trigger_remote_search(self._get_search_text())

    def _fetch_hf_page_for_task(self, task: ModelTask, offset: int) -> list[CatalogModel]:
        """Fetch the HF page for *task* that starts at *offset*.

        The caller reads the offset on the main thread: a later page can move the
        task's own offset before this worker runs.

        Writes the per-task ``has_more`` directly on the screen from the
        worker thread; the dict assignment is GIL-atomic and the main thread
        only reads.
        """
        result = get_catalog(
            task=task,
            featured=False,
            listed=False,
            limit=_HF_PAGE_SIZE,
            offset=offset,
            model_manager=get_services().model_manager,
            hf_client=get_services().hf_client,
        )
        self._hf_has_more_by_task[task] = result.has_more
        self._hf_truncated_by_task[task] = result.truncated
        self._engine_reads = engine_service.read_engines()
        self._note_hidden(result)
        return [m for m in result.models if not m.featured]

    @work(thread=True, name=_WORKER_FETCH_HF)
    def _fetch_initial_hf_models_for_task(self, task: ModelTask, offset: int) -> list[CatalogModel]:
        """Fetch the listed rows and the first HF page for *task*."""
        services = get_services()
        listed = listed_models(
            task, hf_client=services.hf_client, model_manager=services.model_manager
        )
        return listed + self._fetch_hf_page_for_task(task, offset)

    @work(thread=True, name=_WORKER_FETCH_REMOTE)
    def _fetch_remote_models(self) -> list[RemoteModel]:
        return classify_all_remote_models()

    @work(thread=True, name=_WORKER_FETCH_FAMILIES, group=_WORKER_FETCH_FAMILIES, exclusive=True)
    def _fetch_families(self) -> list[ModelFamily]:
        """Group the picks into families off the UI thread.

        ``get_families`` resolves the picks, which is an HTTP round trip on the
        first call of a session. Doing it during screen construction froze the
        catalog on open for as long as HuggingFace took to answer.
        """
        self._read_kept_fits()
        try:
            return get_families(hf_client=get_services().hf_client)
        except Exception:
            log.debug("get_families failed in worker", exc_info=True)
            return []

    @work(thread=True, exit_on_error=False)
    def _resume_fits(self) -> None:
        """Take the kept answers again: a setting can change on another screen."""
        self._read_kept_fits()
        call_from_thread(self.app, self._start_fit_check)

    def _read_kept_fits(self) -> None:
        """Read the kept answers off the UI thread; the catalog shows its rows without them."""
        try:
            call_from_thread(self.app, self._take_kept_fits, fit_judge().kept())
        except Exception:
            log.debug("The kept fit answers were not read", exc_info=True)

    def _take_kept_fits(self, kept: KeptFits) -> None:
        if self._fit.renew(kept):
            # The engine of a row depends on the settings, so the rows are built again.
            self._data_version += 1
            self._restamp_fit()

    def _start_fit_check(self) -> None:
        """Judge the rows in front, unless a run already goes on.

        The first run of a tab takes its first row, the rows on the screen, and each section up
        to its first row that runs, inside the header limit of this catalog. Later, or once the
        limit is reached, the highlighted row is judged whatever the limit.
        """
        if self._fit.running or not self.is_attached or self.app.screen is not self:
            return
        tab, board = self._active_tab_id(), self._fit
        spent = board.budget.remaining <= 0
        chosen = self._highlighted_rows() if spent or tab in board.finished else []
        chosen = [r for r in chosen if key_of(r) not in board.chosen]
        chosen = [r for r in chosen if board.chip(r, self._installed_ref_of) is None]
        shown: list[LocalCatalogRow] = []
        sections: list[list[LocalCatalogRow]] = []
        if not spent:
            shown = [r for r in self._rows_in_front() if key_of(r) not in board.shown]
            shown = [r for r in shown if not board.answered(r)]
            sections = [
                board.lead_rows(s, self._installed_ref_of) for s in self._judged_sections(tab)
            ]
        chosen_work = work_for(chosen, [], self._installed_ref_of)
        shown_work = work_for(shown, sections, self._installed_ref_of)
        if chosen_work or shown_work:
            board.start()
            self._check_fits(
                chosen_work, shown_work, {key_of(r) for r in chosen}, {key_of(r) for r in shown}
            )
        elif not self._families_in_flight and board.settle(tab, self._held_rows()):
            self._restamp_fit()

    def _list_in_front(self) -> bool:
        """True when the tab in front shows its list."""
        return not self._grid_view and self._active_tab_id() in TASK_TAB_IDS

    def _judged_sections(self, tab: str) -> list[list[LocalCatalogRow]]:
        """The groups of *tab* that must each lead with a row that runs."""
        if tab == TAB_DISCOVER:
            for_you, _collection, fresh = self._discover_sources()
            return [*for_you_candidates(for_you), fresh]
        if self._list_in_front():
            groups: dict[EngineName | None, list[LocalCatalogRow]] = {}
            for row in _local_rows(self._list_widget.rows):
                groups.setdefault(row.listed_by, []).append(row)
            return list(groups.values())
        return [_local_rows(grid.rows) for grid in self._active_grids()]

    def _active_grids(self) -> list[ModelGrid]:
        """The grids of the tab in front."""
        with contextlib.suppress(NoMatches):
            pane = self.query_one(TabbedContent).active_pane
            if pane is not None:
                return list(pane.query(ModelGrid))
        return []

    def _highlighted_rows(self) -> list[LocalCatalogRow]:
        """The model under the cursor of the focused grid or list."""
        row = self._highlighted_row()
        return [] if row is None else _local_rows([row])

    def _rows_in_front(self) -> list[LocalCatalogRow]:
        """The first row of the view in front, then each row that shows there."""
        if self._list_in_front():
            listed = self._list_widget
            rows = _local_rows(listed.rows[:1] + listed.rows_on_screen())
        else:
            grids = self._active_grids()
            first = [row for grid in grids for row in grid.rows[:1]][:1]
            rows = _local_rows(first + [r for grid in grids for r in grid.rows_on_screen()])
        return list({key_of(r): r for r in rows}.values())

    def _held_rows(self) -> frozenset[RowKey]:
        """The rows under the cursor of the focused grid and under the pointer."""
        held = [row for grid in self._active_grids() for row in grid.held_rows()]
        return frozenset(key_of(r) for r in _local_rows(held))

    @work(thread=True, name=_WORKER_CHECK_FITS, exit_on_error=False)
    def _check_fits(
        self,
        chosen: FitWork,
        shown: FitWork,
        chosen_keys: set[RowKey],
        shown_keys: set[RowKey],
    ) -> None:
        """Judge *chosen*, then *shown* inside the header limit, while the catalog is in front."""
        app, board = self.app, self._fit
        refused: list[CatalogModel] = []

        def _answer(model: CatalogModel, answer: FileAnswer) -> None:
            board.record((model.ref, str(model.task)), answer.fit, retry=answer.retry)
            if answer.load.answer is LoadAnswer.REFUSED and peek_pick(model.hf_repo) is not None:
                refused.append(model)
            else:
                call_from_thread(app, self._restamp_fit)

        def _left() -> bool:
            return app.screen is not self

        try:
            judge = fit_judge()
            call_from_thread(app, self._take_kept_fits, judge.kept())
            for key, ref in chosen.installed + shown.installed:
                board.record(key, judge.check_installed(ref, TASK_ROLE[ModelTask(key[1])]))
            judge_models(chosen.walks, judge, _answer, stopped=_left)
            judge_models(shown.walks, judge, _answer, budget=board.budget, stopped=_left)
            if not _left():
                board.chosen |= chosen_keys
                board.shown |= shown_keys
        finally:
            board.running = False
            call_from_thread(app, self._end_run)
        if not _left():
            call_from_thread(app, self._fits_landed, refused)

    def _end_run(self) -> None:
        """Plan the next wait, also under a dialog; a return to the catalog plans its own."""
        if not self.is_attached or self._fit.left:
            return
        # A run that a dialog stopped asked too little to count the failed rows as recovered.
        if self._fit.failed or self.app.screen is self:
            self._plan_retry()

    def _fits_landed(self, refused: list[CatalogModel]) -> None:
        """Paint the answers of a run; the picks that replace *refused* ones are judged next."""
        for model in refused:
            text = msg.CATALOG_PICK_REFUSED.format(name=model.display_name)
            self.notify(text, severity="warning")
        self._restamp_fit()
        if refused:
            self._refetch_picks()
        self.call_after_refresh(self._start_fit_check)

    @work(thread=True, name=_WORKER_FETCH_FRONTIER, exit_on_error=False)
    def _fetch_frontier_models(self) -> list[FrontierCatalogRow]:
        """Discover cloud chat models off the UI thread.

        ``discover_api_model_groups`` imports the SDK (heavy, >50ms) and
        checks every configured provider key over the network. Running it on
        the main thread froze the catalog on mount and on every
        signal-driven refresh; the worker keeps the screen responsive."""
        from lilbee.modelhub.model_manager import discover_api_model_groups

        try:
            groups = discover_api_model_groups()
        except Exception:
            log.debug("discover_api_model_groups failed in worker", exc_info=True)
            return []

        rows = [
            frontier_row_from_remote(rm, provider_id=group.provider, key_status=group.key_status)
            for group in groups
            for rm in group.models
        ]
        rows.sort(key=lambda r: (r.provider, r.name.lower()))
        return rows

    @work(thread=True, name=_WORKER_FETCH_MORE_HF)
    def _fetch_more_hf_for_task(self, task: ModelTask, offset: int) -> list[CatalogModel]:
        """Fetch the next HF page for *task* (extends the merged store)."""
        return self._fetch_hf_page_for_task(task, offset)

    @work(thread=True, name=_WORKER_FETCH_SEARCH, exit_on_error=False)
    def _fetch_hf_search(self, query: str, task: ModelTask, offset: int) -> list[CatalogModel]:
        """Fetch one page of HF models matching *query* for *task* (worker thread).

        Writes ``_search_has_more`` from the worker thread the same way
        ``_fetch_hf_page_for_task`` writes the per-task flag: the assignment is
        GIL-atomic and the main thread only reads it.
        """
        result = get_catalog(
            task=task,
            featured=False,
            listed=False,
            search=query,
            limit=_HF_SEARCH_LIMIT,
            offset=offset,
            model_manager=get_services().model_manager,
            hf_client=get_services().hf_client,
        )
        self._search_has_more = result.has_more
        self._search_truncated = result.truncated
        self._engine_reads = engine_service.read_engines()
        self._note_hidden(result)
        return [m for m in result.models if not m.featured]

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        # PENDING/RUNNING fire here too; only ERROR/CANCELLED should release latches.
        if event.state in (WorkerState.ERROR, WorkerState.CANCELLED):
            if not self._replaced_read(event.worker.name):
                self._handle_worker_error_or_cancel(event.worker.name)
            return
        if event.state != WorkerState.SUCCESS:
            return
        result = event.worker.result
        if not isinstance(result, list):
            return
        worker_name = event.worker.name
        held = {repo_key(m.hf_repo) for m in self._hf_models}
        if not self._apply_worker_result(worker_name, result):
            return
        # A fast worker can complete before TabbedContent finishes mounting
        # its panes; tolerate that and let the deferred _refresh_grid that
        # _activate_initial_tab schedules rebuild against the applied state.
        with contextlib.suppress(NoMatches):
            # FETCH_MORE_HF appends to the active view's tail; skip the full
            # _refresh_view rebuild so scroll position and focus are preserved.
            if worker_name == _WORKER_FETCH_MORE_HF:
                if self._grid_view:
                    self._refresh_grid()
                else:
                    new = [m for m in result if repo_key(m.hf_repo) not in held]
                    self._append_more_hf_to_list(new)
                return
            self._refresh_view()

    def _append_more_hf_to_list(self, new_models: list[CatalogModel]) -> None:
        """Append newly-arrived HF rows to the active task tab's list.

        Falls back to a full ``_refresh_view`` on the rare tab-switch
        race where the worker's payload no longer matches the active
        task; otherwise a blind extend would leak foreign rows into a
        sibling tab's list.
        """
        active_task = self._active_task()
        # A listed section stays last, so rows cannot be appended after it.
        listed = any(r.listed_by is not None for r in self._rows)
        if listed or active_task is None or any(m.task != active_task for m in new_models):
            self._refresh_view()
            return
        local = self._installed_repos()
        new_rows = self._sort_rows(
            [
                catalog_to_row(
                    m,
                    installed=self._is_installed(m.ref, m.hf_repo, m.gguf_filename),
                    reads=self._engine_reads,
                )
                for m in new_models
                if repo_key(m.hf_repo) not in local
            ]
        )
        if not new_rows:
            self._update_sort_label()
            return
        self._rows.extend(new_rows)
        self._list_widget.append_rows(list(new_rows))
        # Update the per-tab cache key (not a stray singular attribute) so a
        # subsequent _refresh_list for this tab sees the appended rows as cached.
        self._list_cache_keys[self._active_tab_id_cache] = (
            self._paint_version,
            tuple((r.name, r.installed) for r in self._rows),
            self._get_search_text(),
        )
        self._update_sort_label()

    def _handle_worker_error_or_cancel(self, name: str) -> None:
        if name == _WORKER_FETCH_MORE_HF:
            self._loading_more = False
        if name == _WORKER_FETCH_SEARCH:
            self._search_in_flight = False
            self._update_sort_label()
            self._resume_search_if_term_moved_on()
        if name == _WORKER_FETCH_FAMILIES:
            self._families_in_flight = False
        self._sync_loading_spinner()

    def _replaced_read(self, name: str) -> bool:
        """True when a newer read of the picks took the place of the one that stopped."""
        if name != _WORKER_FETCH_FAMILIES:
            return False
        return any(w.name == name and not w.is_finished for w in self.workers)

    def _add_hf_models(self, models: list[CatalogModel]) -> None:
        """Hold one row per repo, the first that landed."""
        self._hf_models = dedupe_models([*self._hf_models, *models])

    def _apply_worker_result(self, name: str, result: list) -> bool:
        """Land worker results into the screen's caches.

        Returns True when the screen should refresh its view, False when
        the worker name is unrecognized (defensive: a future @work
        decorator name won't silently rebuild the grid)."""
        if name in (_WORKER_FETCH_HF, _WORKER_FETCH_MORE_HF):
            self._add_hf_models(result)
            self._loading_more = False
        elif name == _WORKER_FETCH_SEARCH:
            self._add_hf_models(result)
            self._search_in_flight = False
            self._update_sort_label()
            self._resume_search_if_term_moved_on()
        elif name == _WORKER_FETCH_REMOTE:
            self._remote_models = result
        elif name == _WORKER_FETCH_INSTALLED:
            self._installed_entries = result
        elif name == _WORKER_FETCH_FRONTIER:
            self._frontier_rows = result
            self._populate_library_list()
        elif name == _WORKER_FETCH_FAMILIES:
            self._families = result
            self._families_in_flight = False
        else:
            return False
        self.call_after_refresh(self._start_fit_check)
        self._data_version += 1
        self._sync_loading_spinner()
        # If the user is parked on Discover, re-populate the rails so the
        # Fresh-on-the-Hub strip fills as HF rows arrive. Without this the
        # rail stays empty for the lifetime of the Discover view because
        # _populate_discover_rails fires only on tab activation.
        if self._active_tab_id_cache == TAB_DISCOVER:
            self._populate_discover_rails()
        return True

    def _populate_library_list(self) -> None:
        """Render the Library tab: installed local + activated cloud APIs in both views."""
        search = self._get_search_text()
        installed_rows: list[LocalCatalogRow] = []
        for source in (
            self._all_family_rows,
            self._all_installed_rows,
            self._all_hf_rows,
            self._all_remote_rows,
        ):
            installed_rows.extend(r for r in source() if r.installed)
        installed_rows = [
            with_installed_formats(r, self._installed_names, self._engine_reads)
            for r in sort_installed(installed_rows)
        ]
        if search:
            installed_rows = [r for r in installed_rows if matches_search(r, search)]
        frontier = self._build_frontier_rows(search)
        self._render_library_list(installed_rows, frontier)
        self._render_library_grid(installed_rows, frontier)
        self._update_sort_label()

    def _render_library_list(
        self,
        installed_rows: list[LocalCatalogRow],
        frontier: list[FrontierCatalogRow],
    ) -> None:
        try:
            ml = self._list_for_tab(TAB_LIBRARY)
        except Exception:
            return
        sections: list[ModelListSection] = []
        if installed_rows:
            sections.append(
                ModelListSection(heading=msg.HEADING_INSTALLED, rows=list(installed_rows))
            )
        sections.extend(group_frontier_rows(frontier))
        ml.set_rows(sections)

    def _render_library_grid(
        self,
        installed_rows: list[LocalCatalogRow],
        frontier: list[FrontierCatalogRow],
    ) -> None:
        try:
            container = self._grid_for_tab(TAB_LIBRARY)
        except Exception:
            return
        sections: list[GridSection] = []
        if installed_rows:
            sections.append(GridSection(heading=msg.HEADING_INSTALLED, rows=list(installed_rows)))
        if frontier:
            sections.append(GridSection(heading="Cloud", rows=list(frontier)))
        existing_grids, existing_headings = _shown_sections(container)
        if existing_grids and len(existing_grids) == len(sections):
            for grid, heading, section in zip(
                existing_grids, existing_headings, sections, strict=False
            ):
                heading.update(section.heading)
                grid.set_rows(section.rows)
            return
        focus_anchor = self._capture_focused_section()
        takes_focus = self._remount_takes_focus(container)
        container.remove_children()
        grids = [self._mount_grid_section(section, container) for section in sections]
        if takes_focus:
            self._focus_remounted_grids(container, grids, focus_anchor)

    def _get_search_text(self) -> str:
        # Deferred refresh callbacks can land while the screen is between
        # mount cycles (e.g. switch_view chaining); the descriptor query
        # would otherwise raise NoMatches and crash the callback.
        try:
            return self._search_input.value.strip()
        except Exception:
            return ""

    @property
    def _paint_version(self) -> tuple[int, int]:
        """The version of the rows and the version of their chips."""
        return self._data_version, self._fit_version

    def _local_rows_data_key(self) -> _RowCacheKey:
        """Cache key over the inputs that drive row construction.

        ``_data_version`` covers replacements and extensions both;
        search text deliberately omitted (we filter cached rows).
        """
        return (
            len(self._families),
            len(self._hf_models),
            len(self._remote_models),
            len(self._hf_fetched_tasks),
            len(self._installed_names),
            self._data_version,
        )

    def _all_family_rows(self) -> list[LocalCatalogRow]:
        """One row per featured family, aggregating its quants into size_variants.

        The mega-grid era emitted one row per ``ModelVariant``; the same
        family showed up three or four times stacked next to each other,
        once per quant. The redesign collapses each family into a single
        card whose ``size_variants`` strip carries every quant. Primary
        variant (recommended; otherwise the smallest) drives the card's
        primary metadata + fit chip; the strip lets users pick a
        non-primary size without leaving the grid.
        """
        key = self._local_rows_data_key()
        cached = self._family_rows_cache
        if cached is not None and cached.key == key:
            return cached.rows
        rows: list[LocalCatalogRow] = []
        for fam in self._families:
            if not fam.variants:
                continue
            primary = min(fam.variants, key=lambda v: v.size_mb)
            family_installed = any(
                self._is_installed(v.hf_repo, repo=v.hf_repo, filename=v.filename)
                for v in fam.variants
            )
            row = variant_to_row(primary, fam, family_installed)
            row.size_variants = family_to_size_variants(fam)
            rows.append(row)
        self._stamp_fit(rows)
        self._family_rows_cache = _RowCacheEntry(key=key, rows=rows)
        return rows

    def _all_hf_rows(self) -> list[LocalCatalogRow]:
        key = self._local_rows_data_key()
        cached = self._hf_rows_cache
        if cached is not None and cached.key == key:
            return cached.rows
        rows: list[LocalCatalogRow] = []
        local = self._installed_repos()
        for m in self._hf_models:
            if m.listed_by is None and repo_key(m.hf_repo) in local:
                continue
            installed = self._is_installed(m.ref, repo=m.hf_repo, filename=m.gguf_filename)
            rows.append(catalog_to_row(m, installed, self._engine_reads))
        self._stamp_fit(rows)
        self._hf_rows_cache = _RowCacheEntry(key=key, rows=rows)
        return rows

    def _installed_repos(self) -> set[str]:
        """The repo keys whose rows come from the local manifests."""
        return {repo_key(m.hf_repo) for m in self._installed_entries}

    def _all_installed_rows(self) -> list[LocalCatalogRow]:
        """One row per installed repo that no featured family and no engine's model list names."""
        key = self._local_rows_data_key()
        cached = self._installed_rows_cache
        if cached is not None and cached.key == key:
            return cached.rows
        named = {repo_key(v.hf_repo) for f in self._families for v in f.variants}
        named |= {repo_key(m.hf_repo) for m in self._hf_models if m.listed_by is not None}
        entries: dict[str, CatalogModel] = {}
        for m in self._installed_entries:
            if repo_key(m.hf_repo) not in named:
                entries.setdefault(repo_key(m.hf_repo), m)
        reads = self._engine_reads or engine_service.read_engines()
        rows = [catalog_to_row(m, True, reads) for m in entries.values()]
        self._stamp_fit(rows)
        self._installed_rows_cache = _RowCacheEntry(key=key, rows=rows)
        return rows

    def _all_remote_rows(self) -> list[LocalCatalogRow]:
        key = self._local_rows_data_key()
        cached = self._remote_rows_cache
        if cached is not None and cached.key == key:
            return cached.rows
        rows = [remote_to_row(rm) for rm in self._remote_models]
        # Another server runs these rows, so they get no chip.
        self._stamp_fit(rows)
        self._remote_rows_cache = _RowCacheEntry(key=key, rows=rows)
        return rows

    def _stamp_fit(self, rows: list[LocalCatalogRow]) -> None:
        """Stamp each row with the answer there is now; it reads no file and no network."""
        self._fit.stamp(rows, self._installed_ref_of)

    def _restamp_fit(self) -> None:
        """Paint the rows, and the drawer, with the answers there are now.

        A painted row keeps its chip until the next paint, so the new chips go on copies.
        """
        self._fit_version += 1
        for cached in (self._family_rows_cache, self._installed_rows_cache, self._hf_rows_cache):
            if cached is not None:
                cached.rows[:] = map(copy, cached.rows)
                self._stamp_fit(cached.rows)
        self._refresh_view()
        grid = self._focused_grid()
        if grid is not None and grid.highlighted is not None:
            self._update_drawer_for_grid(grid, grid.highlighted)

    def _build_rows(self) -> list[LocalCatalogRow]:
        """Build filtered table rows from current data sources."""
        search = self._get_search_text()
        rows: list[LocalCatalogRow] = []
        rows.extend(self._build_family_rows(search))
        rows.extend(self._build_installed_rows(search))
        rows.extend(self._build_hf_rows(search))
        rows.extend(self._build_remote_rows(search))
        return rows

    def _build_family_rows(self, search: str) -> list[LocalCatalogRow]:
        """Filter the cached family rows against the active search."""
        if not search:
            return self._all_family_rows()
        return [r for r in self._all_family_rows() if matches_search(r, search)]

    def _build_installed_rows(self, search: str) -> list[LocalCatalogRow]:
        """Filter the cached installed rows against the active search."""
        if not search:
            return self._all_installed_rows()
        return [r for r in self._all_installed_rows() if matches_search(r, search)]

    def _build_hf_rows(self, search: str) -> list[LocalCatalogRow]:
        """Filter the cached HF rows against the active search."""
        if not search:
            return self._all_hf_rows()
        return [r for r in self._all_hf_rows() if matches_search(r, search)]

    def _build_remote_rows(self, search: str) -> list[LocalCatalogRow]:
        """Filter the cached remote rows against the active search."""
        if not search:
            return self._all_remote_rows()
        return [r for r in self._all_remote_rows() if matches_search(r, search)]

    def _build_frontier_rows(self, search: str) -> list[FrontierCatalogRow]:
        """Filter the cached frontier rows against the active search.

        The discovery itself runs in :meth:`_fetch_frontier_models` (a
        worker) because the SDK import + key probing blocks the UI
        thread. Renderers call this synchronously to read the
        already-discovered rows, so no I/O happens here.
        """
        if not self._frontier_rows:
            return []
        return [row for row in self._frontier_rows if matches_search(row, search)]

    def _is_installed(self, name: str, repo: str = "", filename: str = "") -> bool:
        """Check if a model is installed by name or source repo/filename."""
        if _installed_name(name, self._installed_names) is not None:
            return True
        if repo and filename:
            return _installed_name(f"{repo}/{filename}", self._installed_names) is not None
        return False

    def _sort_rows(self, rows: list[LocalCatalogRow]) -> list[LocalCatalogRow]:
        """Sort rows: featured first, then by current sort column."""
        key_fn = SORT_KEYS.get(self._sort_column, SORT_KEYS["Name"])
        # Stable sort: featured always first, then by column
        return sorted(
            rows,
            key=lambda r: (not r.featured, key_fn(r)),
            reverse=not self._sort_ascending,
        )

    def _refresh_view(self) -> None:
        """Refresh the active view (grid or list).

        Discover renders rails, not sections; worker landings while it is
        active repopulate the rails instead of painting a hidden task pane.

        Mount/remove of dozens of widgets is wrapped in batch_update so
        Textual coalesces layout passes; without it, the worker callback
        path can land inside an in-flight grid-list toggle and tear the
        DOM."""
        if self._active_tab_id_cache == TAB_DISCOVER:
            self._populate_discover_rails()
            return
        with self.app.batch_update():
            if self._grid_view:
                self._refresh_grid()
            else:
                self._refresh_list()

    def _refresh_grid(self) -> None:
        """Rebuild grid view; extend in-place when sections already mounted.

        Initial paint mounts everything (first time a tab is opened).
        Subsequent dataset updates (HF pagination, sort change, filter)
        update each existing ModelGrid via set_rows rather than tearing
        the container down and re-mounting from scratch. Avoids a 100%
        CPU spike on every "Browse more" return.

        A scheduled refresh can fire while the screen is composing or being
        dismissed, when the tab containers aren't mounted; there is nothing
        to paint then, and the guard runs before the row-cache update so the
        next mounted refresh still repaints.
        """
        if self._active_tab_id_cache == TAB_DISCOVER:
            # Discover paints rails via _populate_discover_rails, never sections.
            return
        if self._active_tab_id_cache == TAB_LIBRARY:
            self._populate_library_list()
            return
        if not self._grid_mounted():
            return
        prep = self._prepare_grid_refresh()
        if prep is None:
            self._update_sort_label()
            return
        sections, hf_count, filter_changed = prep
        if filter_changed:
            # The offset belongs to the previous result set. Keeping it parks
            # the viewport past the end of a shorter one (Textual clamps to the
            # new max), so the matches render above the visible area.
            self._grid_container.scroll_to(y=0, animate=False)
        if self._extend_grid_sections_in_place(sections, hf_count):
            return
        self._remount_grid_sections(sections, hf_count)
        self._update_sort_label()

    def _prepare_grid_refresh(self) -> tuple[list[GridSection], int, bool] | None:
        """Build sections + cache them. Returns None when the cache is hot.

        Third element is True when the search text changed since the last
        paint, which the caller uses to reset the scroll offset.

        On the None branch the caller refreshes the sort label so the
        cached path still picks up sort-toggle clicks.
        """
        search = self._get_search_text()
        family_rows = self._build_family_rows(search)
        remote_rows = self._build_remote_rows(search)
        hf_rows = self._build_hf_rows(search) if self._hf_fetched_any() else []
        all_rows = family_rows + self._build_installed_rows(search) + remote_rows + hf_rows
        active_tab = self._active_tab_id_cache
        tab_rows = self._rows_for_active_tab(all_rows, active_tab)
        # Keep self._rows in sync (locals-only) so the toolbar sort-label
        # can render "{n} loaded" whichever view (grid or list) is active.
        # Frontier rows render in their own Cloud section but don't count
        # toward the local-row tally.
        local_tab_rows: list[LocalCatalogRow] = [
            r for r in tab_rows if r.kind == CatalogRowKind.LOCAL
        ]
        self._rows = local_tab_rows
        # _paint_version is part of the key: row signatures cover only
        # (name, installed), so a worker landing that changes rendered state
        # the signature misses (frontier key_status, fit, compat) must still
        # repaint rather than read as cache-hot.
        row_key = _GridCacheKey(
            self._paint_version,
            tuple(row_cache_signature(r) for r in tab_rows),
            search,
        )
        # Per-tab cache key: switching back to an already-rendered tab
        # is a no-op refresh; only sort-label refreshes. Keyed by
        # active_tab so other tabs' caches survive in-place.
        previous_key = self._grid_cache_keys.get(active_tab)
        if previous_key == row_key:
            return None
        self._grid_cache_keys[active_tab] = row_key
        filter_changed = previous_key is not None and previous_key.search != search
        active_task = TAB_ID_TO_TASK[active_tab]
        task_label = active_task.value.capitalize()
        # Split locals and frontier so the picks/installed grouping only sees
        # LocalCatalogRow (it reads .featured / .installed, which
        # FrontierCatalogRow doesn't carry). Frontier rows land under their own
        # "Cloud" section appended below.
        frontier_only = [r for r in tab_rows if r.kind == CatalogRowKind.FRONTIER]
        unlisted = [r for r in local_tab_rows if r.listed_by is None]
        checked = active_tab in self._fit.finished
        grouped = group_task_rows_with_picks(unlisted, task_label, checked)
        sections = [s for s in grouped if s.rows]
        if not search:
            held = self._held_rows()
            for section in sections:
                place = (active_tab, section.heading)
                section.rows = list(self._fit.arrange(place, _local_rows(section.rows), held))
        listed = listed_sections(local_tab_rows, self._list_notes())
        cloud = [GridSection(heading="Cloud", rows=list(frontier_only))] if frontier_only else []
        hf_count = _hf_count(hf_rows, active_task)
        if search:
            # A filtered catalog is one result set, not a taxonomy: matches
            # render flat so the viewport holds cards instead of headings.
            sections = flatten_sections(sections + cloud, msg.HEADING_MATCHES)
            cloud = []
        # A model list keeps its section under a search: the heading holds its count and notes.
        return sections + listed + cloud, hf_count, filter_changed

    def _extend_grid_sections_in_place(self, sections: list[GridSection], hf_count: int) -> bool:
        """Update existing ModelGrids in place when section count matches.

        Returns True iff the in-place path applied; the caller falls
        through to a teardown + remount on False.
        """
        existing_grids, existing_headings = _shown_sections(self._grid_container)
        if not existing_grids or len(existing_grids) != len(sections):
            return False
        # Heading + grid mounts each compose on their own frame, so a
        # partially-mounted state can land here with the heading list
        # one short of the grid list. Drop strict=True so we cleanly
        # update whatever pairs we have without forcing a full remount.
        for grid, heading, section in zip(
            existing_grids, existing_headings, sections, strict=False
        ):
            heading.update(section_title(section.heading, section.note))
            grid.set_rows(section.rows)
        self._refresh_grid_ctas(hf_count=hf_count)
        self._update_sort_label()
        return True

    def _remount_grid_sections(self, sections: list[GridSection], hf_count: int) -> None:
        """Replace every section in one step, keeping the scroll offset and the focused section."""
        focus_anchor = self._capture_focused_section()
        container = self._grid_container
        takes_focus = self._remount_takes_focus(container)
        prior_scroll_y = container.scroll_y
        container.remove_children()
        grids = [self._mount_grid_section(section, container) for section in sections]
        self._mount_grid_ctas(hf_count=hf_count)
        if prior_scroll_y:
            # scroll_to applies after the next refresh, once the new sections have a layout.
            container.scroll_to(y=prior_scroll_y, animate=False)
        if takes_focus:
            self._focus_remounted_grids(container, grids, focus_anchor)

    def _remount_takes_focus(self, container: VerticalScroll) -> bool:
        """Whether a remount of *container* moves the focus: it is nowhere, or on a card in it."""
        return self._grid_view and (self.focused is None or container in self.focused.ancestors)

    def _focus_remounted_grids(
        self,
        container: VerticalScroll,
        grids: list[ModelGrid],
        anchor: _GridCursor | None,
    ) -> None:
        """Focus the new *grids* of *container*, unless it is hidden; with none, focus nothing.

        A focus inside a hidden pane would switch the tab.
        """
        if not self._pane_is_shown(container):
            return
        if grids:
            self._restore_focused_section(grids, anchor)
        else:
            # Textual would hand the focus to a neighbour, and the next cards would not take it.
            self.set_focus(None)

    def _pane_is_shown(self, container: VerticalScroll) -> bool:
        """Whether *container* sits in the tab pane the tab strip shows right now."""
        pane = container.parent
        return pane is not None and pane.id == self.query_one("#catalog-tabs", TabbedContent).active

    def _capture_focused_section(self) -> _GridCursor | None:
        """Where the cursor sits in the focused grid; the heading is ``ModelGrid.name``."""
        focused = self._focused_grid()
        if not isinstance(focused, ModelGrid) or focused.name is None:
            return None
        return _GridCursor(focused.name, focused.highlighted, focused.highlighted_key)

    def _restore_focused_section(self, grids: list[ModelGrid], anchor: _GridCursor | None) -> None:
        """Focus the grid of *grids* named by *anchor* at its row, else the first grid."""
        match = None
        if anchor is not None:
            match = next((grid for grid in grids if grid.name == anchor.heading), None)
        if anchor is None or match is None:
            self.set_focus(next(iter(grids)))
            return
        match.restore_highlight(anchor.position, anchor.key)
        self.set_focus(match)

    def _mount_grid_section(self, section: GridSection, container: VerticalScroll) -> ModelGrid:
        """Mount the heading and grid of *section*; the grid's name is the section identity."""
        grid = ModelGrid(section.rows, name=section.heading, classes="catalog-section")
        title = section_title(section.heading, section.note)
        container.mount_all([Static(title, classes="section-heading"), grid])
        return grid

    def _grid_scroll_hint_text(self, hf_count: int) -> str:
        """Pick the bottom scroll-hint text based on fetch state."""
        if self._loading_more:
            return msg.CATALOG_GRID_LOADING_MORE.format(frame=SPINNER_FRAMES[self._spinner_frame])
        if not hf_count and (no_match := self._no_match_note()):
            return no_match
        if self._active_task_has_more():
            return msg.CATALOG_GRID_LOAD_MORE.format(count=hf_count)
        if self._active_task_truncated():
            return msg.CATALOG_GRID_CUT_SHORT.format(count=hf_count)
        return msg.CATALOG_GRID_ALL_LOADED.format(count=hf_count) if hf_count else ""

    def _mount_grid_ctas(self, *, hf_count: int) -> None:
        try:
            container = self._grid_container
        except Exception:
            return
        ctas: list[Static] = []
        if hint := self._grid_scroll_hint_text(hf_count):
            ctas.append(Static(hint, classes="grid-cta scroll-hint", markup=False))
        search = self._get_search_text()
        if search:
            ctas.append(
                Static(
                    msg.CATALOG_SEARCH_HF_CTA.format(query=search),
                    classes="grid-cta search-hf-cta",
                    markup=False,
                )
            )
        container.mount_all(ctas)

    def _refresh_grid_ctas(self, *, hf_count: int) -> None:
        """Update the bottom CTA strip in place; remount when class changes."""
        try:
            container = self._grid_container
        except Exception:
            return
        existing = list(container.query(".grid-cta"))
        for w in existing:
            with contextlib.suppress(Exception):
                w.remove()
        self._mount_grid_ctas(hf_count=hf_count)

    def _rows_for_active_tab(
        self, all_rows: list[LocalCatalogRow], active_tab: str
    ) -> list[CatalogRow]:
        """Slice the source row list for what the active task tab should render.

        Returns rows for the matching ModelTask further filtered by the per-tab
        SourceMode chip; CLOUD and BOTH also union the matching frontier rows.
        """
        active_task = TAB_ID_TO_TASK[active_tab]
        mode = self._source_modes.get(active_tab, SourceMode.LOCAL)
        local_for_task: list[CatalogRow] = []
        if mode is not SourceMode.CLOUD:
            local_for_task = [r for r in all_rows if r.task == active_task.value]
        frontier_for_task: list[CatalogRow] = []
        if mode is not SourceMode.LOCAL:
            frontier_for_task = [r for r in self._frontier_rows if r.task == active_task.value]
        return local_for_task + frontier_for_task

    def _filter_grid(self) -> None:
        """Re-render the grid with the current filter applied via _refresh_grid."""
        self._refresh_grid()

    @on(ModelGrid.Highlighted)
    def _on_grid_highlighted(self, event: ModelGrid.Highlighted) -> None:
        """Run keyboard-driven prefetch on every grid cursor move and, when
        the cursor lands on the last row of the last grid, scroll the parent
        VerticalScroll to its end so the inline scroll-hint Static comes into
        view (matches the natural overshoot mouse-scroll past the cards
        already produces). Also re-renders the detail drawer for the newly
        highlighted row.
        """
        if not self._grid_mounted():
            return
        self._maybe_prefetch_on_grid_nav()
        self._reveal_scroll_hint_at_catalog_end()
        self._update_drawer_for_grid(event.grid, event.index)
        self.call_after_refresh(self._start_fit_check)

    @on(ModelList.OptionHighlighted)
    def _on_list_highlighted(self) -> None:
        """Judge the model under the cursor of the list."""
        self._start_fit_check()

    def _update_drawer_for_grid(self, grid: ModelGrid, index: int) -> None:
        """Push the focused row into the drawer; no-op if drawer is detached."""
        try:
            drawer = self.query_one("#catalog-detail-drawer", CatalogDetailDrawer)
        except Exception:
            return
        rows = grid.rows
        row = rows[index] if 0 <= index < len(rows) else None
        drawer.update_for_row(row, self._installed_ref_of(row))

    def _installed_ref_of(self, row: CatalogRow | None) -> str | None:
        """The installed file name of an installed local row, or None for any other row."""
        if not isinstance(row, LocalCatalogRow) or not row.installed:
            return None
        ref = self._installed_file_ref(row.ref)
        return _installed_name(ref, self._installed_names)

    def action_select_tab(self, index: int) -> None:
        """Activate the tab at *index* in ALL_TAB_IDS (0..5)."""
        from lilbee.cli.tui.screens.catalog_utils import ALL_TAB_IDS

        if self._search_focused:
            return
        if not 0 <= index < len(ALL_TAB_IDS):
            return
        target = ALL_TAB_IDS[index]
        try:
            tabs = self.query_one("#catalog-tabs", TabbedContent)
        except Exception:
            return
        if tabs.active != target:
            self.set_focus(None)
            tabs.active = target
        self._active_tab_id_cache = target

    def action_cycle_tab(self, delta: int) -> None:
        """Step the active tab by *delta*, wrapping around the strip.

        ctrl+right -> next, ctrl+left -> prev. Wraps so the user can spin
        either direction without hitting an end stop.
        """
        from lilbee.cli.tui.screens.catalog_utils import ALL_TAB_IDS

        if self._search_focused:
            return
        try:
            current = ALL_TAB_IDS.index(self._active_tab_id_cache)
        except ValueError:
            current = 0
        next_index = (current + delta) % len(ALL_TAB_IDS)
        self.action_select_tab(next_index)

    def action_cycle_source(self) -> None:
        """Cycle the active task tab's source mode: LOCAL -> CLOUD -> BOTH.

        No-op outside the four task tabs (Discover/Library aren't filtered
        by source). Per-tab mode means flipping Chat to BOTH doesn't drag
        Embed along; users can keep different views per task.
        """
        if self._search_focused:
            return
        active = self._active_tab_id_cache
        if active not in TASK_TAB_IDS:
            return
        self._source_modes[active] = next_source_mode(self._source_modes[active])
        # Force a rebuild on this tab; cache key for this tab is now stale
        # because the source filter changed but the upstream row data didn't.
        self._grid_cache_keys.pop(active, None)
        self._list_cache_keys.pop(active, None)
        self._refresh_view()

    def action_toggle_drawer(self) -> None:
        """Toggle the detail drawer's visibility via the -collapsed class.

        Default state is collapsed; users opt in. Class toggle is a single
        layout pass; we don't dynamically mount/unmount the drawer because
        rendering it offscreen costs zero (display: none).
        """
        try:
            drawer = self.query_one("#catalog-detail-drawer", CatalogDetailDrawer)
        except Exception:
            return
        drawer.toggle_class("-collapsed")

    def _reveal_scroll_hint_at_catalog_end(self) -> None:
        """Scroll the catalog container to the end when the keyboard cursor
        is on the last row of the bottom-most grid; otherwise no-op so the
        ``watch_highlighted`` cell-into-view scroll keeps tracking the cursor.

        ``immediate=True`` so the overshoot lands in the same compositor
        frame as the cell-into-view scroll above it; deferred would let a
        subsequent ``parent.scroll_to_region`` re-pin scroll_y to the cell.

        Task tabs only: Discover/Library have no inline scroll hint, and the
        overshoot would yank the rails viewport away from the cursor.
        """
        if self._active_task() is None:
            return
        focused = self._focused_grid()
        if not isinstance(focused, ModelGrid) or focused.highlighted is None:
            return
        grids = list(self._grid_container.query(ModelGrid))
        if not grids or focused is not grids[-1]:
            return
        cols = max(1, focused.columns_per_row)
        last_row = (len(focused.rows) - 1) // cols
        if focused.highlighted // cols < last_row:
            return
        self._grid_container.scroll_end(animate=False, immediate=True)

    def _pane_grids_with_rows(self) -> list[ModelGrid]:
        """The active pane's ModelGrids that have cards and are not being removed."""
        try:
            # A grid keeps display False from its removal until it leaves the DOM.
            return [g for g in self._grid_container.query(ModelGrid) if g.rows and g.display]
        except NoMatches:
            return []

    @staticmethod
    def _enter_grid(grid: ModelGrid, *, from_above: bool) -> None:
        """Deliberate cursor entry into *grid* (toad's move_focus pattern).

        Highlight before focus: on_focus only assigns a cursor when none is
        set, so the entry cell wins and the arrival is always visible.
        """
        if from_above:
            grid.highlight_first()
        else:
            grid.highlight_last()
        grid.focus()

    @on(ModelGrid.LeaveDown)
    def _on_grid_leave_down(self, event: ModelGrid.LeaveDown) -> None:
        """Enter the next grid in the active pane, or fetch more at the end.

        Only grids are arrow targets (never the generic focus chain, which
        can land on arrow-dead widgets and lose the cursor). On the
        bottom-most grid we expose the inline scroll-hint Static (mounted
        below the last grid via ``_mount_grid_ctas``) by scrolling the
        container to its end; cursor stays parked on the last cell.
        """
        grids = self._pane_grids_with_rows()
        try:
            index = grids.index(event.grid)
        except ValueError:
            return
        if index + 1 < len(grids):
            self._enter_grid(grids[index + 1], from_above=True)
            return
        self._grid_container.scroll_end(animate=False, immediate=True)
        if self._active_task_has_more() and not self._loading_more:
            self._load_more()

    @on(ModelGrid.LeaveUp)
    def _on_grid_leave_up(self, event: ModelGrid.LeaveUp) -> None:
        """Enter the previous grid in the active pane.

        On the topmost grid, return without moving focus so the cursor
        stays parked at the top row instead of leaking focus upward.
        """
        grids = self._pane_grids_with_rows()
        try:
            index = grids.index(event.grid)
        except ValueError:
            return
        if index > 0:
            self._enter_grid(grids[index - 1], from_above=False)

    @on(ModelGrid.Selected)
    def _on_grid_selected(self, event: ModelGrid.Selected) -> None:
        """Handle model selection from the catalog grid view."""
        self._select_row(event.row)

    @on(ModelGrid.InfoRequested)
    def _on_grid_info_requested(self, event: ModelGrid.InfoRequested) -> None:
        self._open_info(event.row)

    @on(ModelList.InfoRequested)
    def _on_list_info_requested(self, event: ModelList.InfoRequested) -> None:
        self._open_info(event.row)

    @on(ModelList.Selected)
    def _on_model_list_selected(self, event: ModelList.Selected) -> None:
        """Handle model selection from any ModelList (Local list view or Frontier tab)."""
        self._select_row(event.row)

    def _refresh_list(self) -> None:
        """Rebuild the list view for the active tab; a task tab skips a no-op rebuild."""
        active_tab = self._active_tab_id_cache
        if active_tab == TAB_LIBRARY:
            self._populate_library_list()
            return
        if not self._list_mounted():
            return
        all_rows = self._sort_rows(self._build_rows())
        active_task = TAB_ID_TO_TASK[active_tab]
        self._rows = [r for r in all_rows if r.task == active_task.value]
        search = self._get_search_text()
        # _paint_version mirrors the grid key: worker landings must repaint
        # even when (name, installed) shapes coincide.
        list_key = (
            self._paint_version,
            tuple((r.name, r.installed) for r in self._rows),
            search,
        )
        if self._list_cache_keys.get(active_tab) == list_key:
            self._update_sort_label()
            return
        self._list_cache_keys[active_tab] = list_key
        visible = [r for r in self._rows if not search or matches_search(r, search)]
        self._list_widget.set_rows(_list_sections(visible, self._list_notes()))
        self._update_sort_label()

    def _filter_list(self) -> None:
        """Filter the list view to rows matching the active search."""
        search = self._get_search_text()
        visible = [r for r in self._rows if not search or matches_search(r, search)]
        self._list_widget.set_rows(_list_sections(visible, self._list_notes()))
        # Cache key reflects the filtered shape so a no-op _refresh_list
        # immediately after a filter pass does not double-render.
        self._list_cache_keys[self._active_tab_id_cache] = (
            self._paint_version,
            tuple((r.name, r.installed) for r in self._rows),
            search,
        )
        self._update_sort_label()

    def _sync_loading_spinner(self) -> None:
        """Show/hide the toolbar spinner based on active fetch state.

        Visible when a paginated HF fetch, a remote search, or the initial
        families resolution is in flight (both grid and list views share the
        same toolbar widget). Cycles braille frames on a 100 ms timer so the
        wait reads as "moving" rather than "frozen".
        """
        try:
            spinner = self.query_one("#catalog-loading-spinner", Static)
        except Exception:
            return
        active = self._loading_more or self._search_in_flight or self._families_in_flight
        if active:
            spinner.styles.display = "block"
            spinner.update(msg.CATALOG_LOADING.format(frame=SPINNER_FRAMES[self._spinner_frame]))
            if self._spinner_timer is None:
                self._spinner_timer = self.set_interval(
                    _SPINNER_INTERVAL_S, self._tick_loading_spinner
                )
            # Mirror the spinner into the inline scroll-hint so users
            # waiting at the bottom of the grid see the activity in the
            # same place mouse scroll surfaces it.
            if self._loading_more:
                with contextlib.suppress(Exception):
                    hint = self._grid_container.query_one(".scroll-hint", Static)
                    hint.update(
                        msg.CATALOG_GRID_LOADING_MORE.format(
                            frame=SPINNER_FRAMES[self._spinner_frame]
                        )
                    )
        else:
            spinner.update("")
            spinner.styles.display = "none"
            if self._spinner_timer is not None:
                self._spinner_timer.stop()
                self._spinner_timer = None
            self._spinner_frame = 0
            # Restore the post-load CTA text now that the fetch settled.
            # Count is per active task tab so the hint matches what's rendered.
            hf_rows = self._build_hf_rows(self._get_search_text()) if self._hf_fetched_any() else []
            active_task = self._active_task()
            hf_count = _hf_count(hf_rows, active_task)
            self._refresh_grid_ctas(hf_count=hf_count)

    def _tick_loading_spinner(self) -> None:
        """Advance the spinner one braille frame; called by the interval timer."""
        self._spinner_frame = (self._spinner_frame + 1) % len(SPINNER_FRAMES)
        with contextlib.suppress(Exception):
            spinner = self.query_one("#catalog-loading-spinner", Static)
            spinner.update(msg.CATALOG_LOADING.format(frame=SPINNER_FRAMES[self._spinner_frame]))
        if self._loading_more:
            with contextlib.suppress(Exception):
                hint = self._grid_container.query_one(".scroll-hint", Static)
                hint.update(
                    msg.CATALOG_GRID_LOADING_MORE.format(frame=SPINNER_FRAMES[self._spinner_frame])
                )

    def _update_sort_label(self) -> None:
        """Update the sort indicator label, switching copy by active tab.

        Wrapped in NoMatches suppression because the worker callbacks that
        trigger an update (``_fetch_remote_models``, ``_fetch_frontier_models``)
        can fire on the next loop tick after a screen switch, before the
        new screen's ``compose`` has finished mounting ``#sort-label``.
        On Windows that race lands often enough to fail CI.
        """
        try:
            label = self.query_one("#sort-label", Static)
        except NoMatches:
            return
        if self._active_tab_id() == TAB_LIBRARY:
            label.update(self._frontier_label_text())
            return
        direction = "asc" if self._sort_ascending else "desc"
        n_total = _hf_count(self._rows, None)
        if self._loading_more:
            count = msg.CATALOG_LIST_LOADING_MORE.format(count=n_total)
        elif self._active_task_has_more():
            count = f"{n_total} models · press [b]n[/b] for more"
        elif self._active_task_truncated():
            count = msg.CATALOG_LIST_CUT_SHORT.format(count=n_total)
        else:
            count = msg.CATALOG_LIST_COUNT.format(count=n_total)
        note = self._no_match_note()
        # The note holds the typed search, so it is never read as markup.
        shown = Content(note) if note else Content.from_markup(count)
        hint = msg.CATALOG_SEARCHING_HF if self._search_in_flight else msg.CATALOG_VIEW_TOGGLE_LIST
        head = f"Sort: {self._sort_column} ({direction})  |  "
        label.update(Content.assemble(head, shown, f"  |  {hint}"))

    def _frontier_label_text(self) -> str:
        provider_count = len({r.provider for r in self._frontier_rows})
        return msg.CATALOG_FRONTIER_SUMMARY.format(
            count=len(self._frontier_rows), providers=provider_count
        )

    def action_cycle_sort(self) -> None:
        """Cycle the list-view sort column ascending: Name, Downloads, Size, Params."""
        if self._search_focused:
            return
        if self._active_tab_id() not in TASK_TAB_IDS:
            return
        if self._grid_view:
            self.notify(msg.CATALOG_SORT_LIST_ONLY)
            return
        try:
            idx = _SORT_CYCLE.index(self._sort_column)
        except ValueError:
            idx = -1
        self._sort_column = _SORT_CYCLE[(idx + 1) % len(_SORT_CYCLE)]
        self._sort_ascending = True
        self._refresh_list()
        self._focus_list_item(0)

    def _select_row(self, row: CatalogRow) -> None:
        """Handle row selection: install, switch model, or open settings."""
        if row.kind == CatalogRowKind.FRONTIER:  # sealed-union dispatch
            self._select_frontier_row(row)
            return
        if row.variant and row.family:
            self._install_variant(row.variant, row.family)
        elif row.catalog_model:
            self._install_model(row.catalog_model)
        elif row.remote_model:
            self._activate(
                _model_field_for_task(row.remote_model.task),
                row.ref,
                msg.CATALOG_USING_REMOTE.format(name=row.remote_model.name),
            )

    def _activate(self, field: str, ref: str, notice: str) -> None:
        """Make *ref* the active model of *field*; *notice* shows once the swap has taken."""
        apply_model_pick(
            self,
            key=field,
            ref=ref,
            on_done=lambda: self.notify(notice),
            reload_worker=field == "embedding_model",
        )

    def _select_frontier_row(self, row: FrontierCatalogRow) -> None:
        """Activate a cloud model, or jump to settings when its key is missing or rejected."""
        if row.key_status == KeyStatus.READY:
            self._activate(
                _model_field_for_task(row.task),
                row.ref,
                msg.CATALOG_USING_FRONTIER.format(name=row.name, provider=row.provider),
            )
            return
        key_field = PROVIDER_API_KEY_FIELD.get(row.provider_id, f"{row.provider_id}_api_key")
        self.notify(
            _KEY_PROBLEM_MESSAGE[row.key_status].format(provider=row.provider, key_field=key_field),
            severity="warning",
            timeout=10,
        )
        self.app.switch_view("Settings")

    def _load_more(self) -> None:
        """Load the next HF page for the active task tab.

        Pagination is per-task: only the active tab's offset advances, only
        the active tab's task is fetched. Discover and Library short-circuit
        because they have no associated task and can't paginate. While a
        search is active the search's own offset advances instead; paging the
        browse offset there would fetch models the filter then discards.
        Rows show in the order they land, so it does nothing until the first page has.
        """
        if self._loading_more:
            return
        if self._get_search_text():
            self._load_more_search_results()
            return
        task = self._active_task()
        if task is None or not self._hf_has_more_by_task.get(task, False):
            return
        first = self._hf_first_fetches.get(task)
        if first is not None and not first.is_finished:
            return
        self._loading_more = True
        self._sync_loading_spinner()
        self._hf_offset_by_task[task] += _HF_PAGE_SIZE
        self._fetch_more_hf_for_task(task, self._hf_offset_by_task[task])

    def _load_more_search_results(self) -> None:
        """Advance the active search by one page.

        Guarded on the query the offset was fetched under, so a term edited
        mid-flight cannot append matches for a term nobody typed.
        """
        query = self._get_search_text()
        if self._search_in_flight or not self._search_has_more:
            return
        if query != self._searched_query:
            return
        active_task = TAB_ID_TO_TASK.get(self._active_tab_id())
        if active_task is None:
            return
        self._search_offset += _HF_SEARCH_LIMIT
        self._search_in_flight = True
        self._sync_loading_spinner()
        self._fetch_hf_search(query, active_task, self._search_offset)

    def action_load_more(self) -> None:
        """Keyboard trigger (``n``) so users can page without scrolling."""
        if self._active_tab_id() not in TASK_TAB_IDS:
            return
        self._load_more()

    @on(TabbedContent.TabActivated, "#catalog-tabs")
    def _on_catalog_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        """Update active-tab cache, refresh sort label, populate the active pane.

        Cache update is the load-bearing line: every later check that asks
        ``_active_tab_id()`` reads this cache, not a fresh DOM query, so
        per-render overhead stays constant regardless of tab count.
        """
        new_tab = event.pane.id or TAB_CHAT
        if not self._activation_settled:
            return
        # A hidden grid can keep the focus until its layout; its cursor would hold a row in
        # place and take the first cursor of the opening.
        if new_tab != self._active_tab_id_cache and isinstance(self.focused, ModelGrid):
            self.set_focus(None)
        self._active_tab_id_cache = new_tab
        if self._fit.open_tab(new_tab, self._all_judged_rows()):
            self._grid_cache_keys.pop(new_tab, None)
        self.call_after_refresh(self._start_fit_check)
        # Stale per-tab widget caches survive across tab activations,
        # but if the user switched after a remount, the cached handle
        # may be detached. _grid_for_tab/_list_for_tab validate via
        # is_running and refetch as needed.
        self._update_sort_label()
        if new_tab == TAB_LIBRARY:
            self._populate_library_list()
            self.call_after_refresh(self._focus_tab_cursor, self.focused)
        elif new_tab == TAB_DISCOVER:
            self._populate_discover_rails()
        elif new_tab in TASK_TAB_IDS:
            # Lazy first-fetch: tabs other than Chat skip their HF round-trip
            # at mount and hit the API only when first activated. Cached
            # after, so re-activations stay free.
            self._ensure_task_initial_fetch(TAB_ID_TO_TASK[new_tab])
            # Refresh the newly active task tab. Per-tab cache key skips
            # the rebuild when the row shape hasn't changed since last paint.
            self._refresh_view()
            self.call_after_refresh(self._focus_tab_cursor, self.focused)

    def _focus_tab_cursor(self, before: Widget | None) -> None:
        """Give the shown tab its first cursor, unless the filter or its pane has the focus.

        *before* is the focus when the tab was activated: a focus that moved since keeps it.
        """
        tabs = self.query_one("#catalog-tabs", TabbedContent)
        if tabs.active == TAB_DISCOVER or self._search_focused:
            return
        if self.focused is not None and self.focused is not before:
            return
        # A key can move the cursor before this deferred step runs.
        if not tabs.get_pane(tabs.active).has_focus_within:
            self._focus_first_result()

    def _populate_discover_rails(self) -> None:
        """Push three curated row slices into the Discover landing.

        - For You: one pick per role, in role order, without the rows that do
          not run here.
        - Your Collection: every installed local row + every activated
          cloud API. Mirrors the Library tab's spirit but capped to a
          single rail-friendly slice.
        - Fresh on the Hub: most-downloaded non-featured HF rows as a
          recency-ish proxy (the API doesn't expose 'newly uploaded' as
          a sort key today; downloads-desc surfaces buzzy recent uploads),
          skipping rows For You already took and rows that do not run here.
        """
        try:
            rails = self.query_one("#discover-rails", DiscoverRails)
        except Exception:
            return
        judged = self._all_judged_rows()
        rows = self._fit.arrange_rails(
            TAB_DISCOVER,
            rails.shown_rows(),
            refused_keys(judged),
            self._offered_rows,
            self._held_rows(),
        )
        _sources, collection, _fresh = self._discover_sources()
        none_left = not rows["for_you"] and any(map(is_refused, judged))
        rails.set_rails(
            for_you=rows["for_you"],
            collection=collection[:_RAIL_ROWS],
            fresh=rows["fresh"],
            for_you_note=msg.CATALOG_NONE_RUNS if none_left else "",
        )

    def _all_judged_rows(self) -> list[LocalCatalogRow]:
        """Every row that Discover can offer for a download."""
        hf_rows = self._all_hf_rows() if self._hf_fetched_any() else []
        return self._all_family_rows() + self._all_installed_rows() + hf_rows

    def _discover_sources(
        self,
    ) -> tuple[list[LocalCatalogRow], list[LocalCatalogRow], list[LocalCatalogRow]]:
        """The rows that each rail chooses from: For You, Your Collection, Fresh."""
        family_rows = self._all_family_rows()
        hf_rows = self._all_hf_rows() if self._hf_fetched_any() else []
        installed_rows = self._all_installed_rows()
        listed_rows = [r for r in hf_rows if r.listed_by is not None]
        local_rows = family_rows + installed_rows + listed_rows + self._all_remote_rows()
        fresh = sorted((r for r in hf_rows if not r.featured), key=lambda r: -r.sort_downloads)
        return (
            family_rows + installed_rows + hf_rows,
            [r for r in local_rows if r.installed],
            fresh,
        )

    def _offered_rows(self, hidden: frozenset[RowKey]) -> Rails:
        """The rows of the two rails that offer a download, without the *hidden* ones."""
        sources, _collection, fresh = self._discover_sources()
        for_you = for_you_by_role(sources, hidden)
        taken = {r.ref for r in for_you}
        left = [r for r in fresh if r.ref not in taken and key_of(r) not in hidden]
        return {"for_you": for_you, "fresh": left[:_RAIL_ROWS]}

    def _install_variant(self, variant: ModelVariant, family: ModelFamily) -> None:
        """Convert a variant back to a CatalogModel and trigger install."""
        self._install_model(variant_model(variant, family))

    def _install_model(self, model: CatalogModel) -> None:
        if len(model.formats) > 1:
            self.run_worker(lambda: self._offer_formats(model), thread=True)
            return
        self._install_format(model)

    def _offer_formats(self, model: CatalogModel) -> None:
        """Work out the format rows off the UI thread (a safetensors row reads the Hub)."""
        rows = format_rows(model, fit_judge().kept())
        call_from_thread(self, self._pick_format, model, rows)

    def _pick_format(self, model: CatalogModel, rows: list[FormatRow]) -> None:
        """Ask which format to install; a format whose engine is missing installs it first."""
        by_format = {row.fmt: row for row in rows}

        def _after_pick(chosen: ModelFormat | None) -> None:
            if chosen is None:
                return
            picked = replace(model, format=chosen)
            missing = by_format[chosen].missing
            if missing is None:
                self._install_format(picked)
            else:
                retry = partial(self._install_format, picked)
                install_then(self.app, missing.name, retry, msg.ENGINE_PICK_NOT_SAVED)

        self.app.push_screen(FormatPicker(model.display_name, rows), _after_pick)

    def _install_format(self, model: CatalogModel) -> None:
        if self._is_pending(model):
            return
        self._start_pull_check(self.app, model)

    def _start_pull_check(
        self, app: LilbeeApp, model: CatalogModel, confirmed: bool = False
    ) -> None:
        """Check the pull of *model* in a worker; *confirmed* after a yes to a bad fit."""
        # The pull is the app's task, so the check is an app worker: closing the
        # catalog during the check must not cancel it or drop its verdict.
        check = partial(self._check_pull, app, model, confirmed)
        app.run_worker(check, thread=True, name=_WORKER_CHECK_PULL)

    def _is_pending(self, model: CatalogModel) -> bool:
        """Say so and return True when a pull of *model* is queued or running."""
        pending = self.app.task_bar.pending_download(model)
        if pending is None:
            return False
        self.notify(msg.CATALOG_ALREADY_DOWNLOADING.format(name=pending.name))
        return True

    def _enqueue_unless_pending(self, model: CatalogModel) -> None:
        """Enqueue *model* unless a check that ended first already queued it.

        A second press while the first check runs starts a second check, so
        the queue is read again when each check ends.
        """
        if not self._is_pending(model):
            self._enqueue_download(model)

    def _confirm_unfit(self, app: LilbeeApp, model: CatalogModel, reason: str) -> None:
        """Ask before the download of a model that does not run here."""

        def _after_confirm(verdict: bool | None) -> None:
            if verdict:
                self._start_pull_check(app, model, confirmed=True)

        body = msg.CATALOG_UNFIT_BODY.format(name=model.display_name, reason=reason)
        app.push_screen(ConfirmDialog(msg.CATALOG_UNFIT_TITLE, body), _after_confirm)

    def _check_pull(self, app: LilbeeApp, model: CatalogModel, confirmed: bool = False) -> None:
        """Run the pull plan off the UI thread, then enqueue *model* or say why not.

        The plan asks the Hub, so the UI thread must not wait on it. The check
        refuses before the enqueue: a task that fails instantly is terminal, so
        dedupe would not stop a second row. The verdict goes through *app*,
        which a closed catalog cannot detach.
        """
        refusal = _pull_refusal(model)
        if refusal is None:
            if not confirmed and (reason := _unfit_reason(model)) is not None:
                call_from_thread(app, self._confirm_unfit, app, model, reason)
                return
            role = TASK_ROLE.get(model.task)
            if role is not None and self._offer_or_save_engine(app, model, role):
                return
            call_from_thread(app, self._enqueue_unless_pending, model)
            return
        if refusal is _PullState.INSTALLED:
            call_from_thread(app, _use_installed, app, model)
            return
        text, severity = refusal
        call_from_thread(app, self.notify, text, severity=severity)

    def _offer_or_save_engine(self, app: LilbeeApp, model: CatalogModel, role: WorkerRole) -> bool:
        """Offer the engine *model* lacks or save the one it needs; True stops the download.

        Runs off the UI thread. The offer runs the install of *model* again after the engine.
        """
        declared = engine_service.pull_declared(model)
        missing = engine_service.engine_to_install(model.pull_ref, role, declared)
        if missing is not None:
            retry = partial(self._install_format, model)
            hint = msg.ENGINE_PICK_NOT_SAVED
            declined = msg.ENGINE_PICK_NOT_DOWNLOADED
            call_from_thread(app, confirm_and_install, app, missing, retry, True, hint, declined)
            return True
        try:
            engine_service.save_pick(model.pull_ref, role, declared)
        except engine_service.EngineNotSavedError as exc:
            text = f"{exc} {msg.ENGINE_PICK_NOT_SAVED}"
            call_from_thread(app, self.notify, text, severity="error")
            return True
        except engine_service.EngineNotAppliedError as exc:
            call_from_thread(app, self.notify, str(exc), severity="warning")
        return False

    def _on_chat_ready_changed(self, ready: bool) -> None:
        """Show the first-run welcome only while no chat model resolves."""
        with contextlib.suppress(NoMatches):
            self.query_one("#catalog-welcome", Static).display = not ready

    def _enqueue_download(self, model: CatalogModel) -> None:
        """Submit the download to the app-level TaskBarController.

        The controller owns the worker thread; this screen just fires the
        request and returns. Progress is visible from every screen and
        survives navigation. When the row's architecture is known-unsupported,
        confirm with a modal before enqueuing; the modal returns True to
        proceed with ``allow_unsupported=True`` or False to cancel.
        """

        if model.compat is ModelCompat.UNSUPPORTED:

            def _after_confirm(verdict: bool | None) -> None:
                if not verdict:
                    return
                self.app.task_bar.start_download(model, allow_unsupported=True)
                self.notify(msg.CATALOG_QUEUED_DOWNLOAD.format(name=download_label(model)))

            self.app.push_screen(
                ConfirmDialog(
                    msg.COMPAT_MODAL_TITLE,
                    msg.COMPAT_MODAL_BODY.format(arch=model.architecture or "unknown"),
                ),
                _after_confirm,
            )
            return

        self.app.task_bar.start_download(model)
        self.notify(msg.CATALOG_QUEUED_DOWNLOAD.format(name=download_label(model)))

    def action_go_back(self) -> None:
        # An open filter collapses to hidden (restoring grid/list focus);
        # otherwise q / Esc returns to the view the user came from.
        if self._filter_open:
            self._search_input.value = ""
            self._search_input.add_class(_HIDDEN_CLASS)
            self._focus_list_or_grid()
            return
        # A catalog a model field pushed returns to the screen that opened it.
        if not self.app.is_screen_installed(self):
            self.dismiss()
            return
        self.app.go_back()

    def _focus_list_or_grid(self) -> None:
        """Move focus from the filter input to the active view's list/grid."""
        if self._grid_view:
            self._focus_first_grid()
        else:
            self._focus_list_item(0)

    def action_show_info(self) -> None:
        """Pop up an info modal for the highlighted catalog row."""
        if self._search_focused:
            return
        row = self._highlighted_row()
        if row is None:
            self.notify(msg.CATALOG_SELECT_FOR_INFO, severity="warning")
            return
        self._open_info(row)

    def _open_info(self, row: CatalogRow) -> None:
        """Open the details of *row*; a cloud row has none."""
        if row.kind != CatalogRowKind.LOCAL:
            self.notify(msg.CATALOG_FRONTIER_NO_INFO, severity="warning")
            return
        from lilbee.cli.tui.screens.model_info import ModelInfoModal

        self.app.push_screen(ModelInfoModal(row))

    def _highlighted_row(self) -> CatalogRow | None:
        """Return the focused row in either grid or list view, or None."""
        if not self._grid_view and self._list_widget.has_focus:
            return self._list_widget.highlighted_row()
        focused_grid = self._focused_grid()
        if focused_grid is None or focused_grid.highlighted is None:
            return None
        rows = focused_grid.rows
        index = focused_grid.highlighted
        return rows[index] if 0 <= index < len(rows) else None

    def action_delete_model(self) -> None:
        """Delete an installed model. First press asks confirmation, second confirms."""
        if self._search_focused:
            return
        model_name = self._get_highlighted_model_name()
        if model_name is None:
            self.notify(msg.CATALOG_SELECT_TO_DELETE, severity="warning")
            return

        if not self._row_is_installed(model_name):
            self.notify(
                msg.CATALOG_NOT_INSTALLED.format(name=model_name),
                severity="warning",
            )
            return

        if self._pending_delete == model_name:
            self._pending_delete = None
            self._run_delete(model_name)
        else:
            self._pending_delete = model_name
            self.notify(msg.CATALOG_CONFIRM_DELETE.format(name=model_name))

    def _row_is_installed(self, model_name: str) -> bool:
        """True if *model_name* names an installed native or remote model.

        ``_installed_names`` carries both the full ``<repo>/<file>.gguf``
        ref and the bare ``hf_repo`` for every installed native model,
        so it answers either ref shape; remote presence is asked of the
        manager directly.
        """
        if _installed_name(model_name, self._installed_names) is not None:
            return True
        return get_services().model_manager.is_installed(model_name, ModelSource.REMOTE)

    def _installed_file_ref(self, identity: str) -> str:
        """The installed file ref that the row *identity* shows.

        A bare repo resolves to the lexicographically-first matching installed
        manifest; full refs and remote names pass through. A ``#gguf``
        qualifier reads as the plain ref.
        """
        identity = canonical_ref(identity)
        if "/" in identity and is_gguf_filename(identity):
            return identity
        return first_file_ref(identity, self._installed_names) or identity

    def _get_highlighted_model_name(self) -> str | None:
        """Return the registry-compatible model ref for the focused/highlighted row."""
        if not self._grid_view and self._list_widget.has_focus:
            row = self._list_widget.highlighted_row()
            return row_delete_id(row) if row else None
        focused_grid = self._focused_grid()
        if focused_grid is None or focused_grid.highlighted is None:
            return None
        rows = focused_grid.rows
        index = focused_grid.highlighted
        if 0 <= index < len(rows):
            return row_delete_id(rows[index])
        return None

    @work(thread=True)
    def _run_delete(self, model_name: str) -> None:
        """Remove a model in a background thread."""
        app = self.app
        try:
            result = remove_model_data(model_name)
            if result.deleted:
                call_from_thread(self, self.notify, msg.CATALOG_DELETED.format(name=result.model))
                if result.kept_files:
                    paths = "\n".join(result.kept_files)
                    notice = msg.CMD_REMOVE_KEPT_FILES.format(paths=paths)
                    call_from_thread(self, self.notify, notice, severity="warning")
                # On the app: the user can leave the catalog while the delete runs.
                call_from_thread(app, app.models_changed_signal.publish, None)
                call_from_thread(self, self._fetch_remote_models)
            else:
                call_from_thread(
                    self,
                    self.notify,
                    msg.CATALOG_DELETE_FAILED.format(
                        error=msg.CMD_REMOVE_NOT_FOUND.format(name=model_name)
                    ),
                    severity="error",
                )
        except Exception as exc:
            log.warning("Delete failed for %s", model_name, exc_info=True)
            call_from_thread(
                self,
                self.notify,
                msg.CATALOG_DELETE_FAILED.format(error=exc),
                severity="error",
            )

    @on(ModelList.Resized)
    def _on_list_resized(self) -> None:
        self.call_after_refresh(self._start_fit_check)

    def _plan_retry(self) -> None:
        """Start the wait for the next try of the failed checks, if there is one left."""
        if not self._fit.failed:
            self._fit.retries = 0
        elif self._fit.retry_timer is None and self._fit.retries < len(_RETRY_DELAYS_S):
            delay = _RETRY_DELAYS_S[self._fit.retries]
            self._fit.retry_timer = self.set_timer(delay, self._ask_failed_again)

    def _ask_failed_again(self) -> None:
        self._fit.retry_timer = None
        # A run that goes on plans the next try when it ends.
        if self._fit.running:
            return
        self._fit.retries += 1
        if self._fit.reopen():
            self._start_fit_check()

    def _restart_waits(self) -> None:
        """Count the waits again from the first; no failed row is asked before one ends."""
        if self._fit.retry_timer is not None:
            self._fit.retry_timer.stop()
            self._fit.retry_timer = None
        self._fit.retries = 0
        # A run that goes on plans the wait when it ends.
        if not self._fit.running:
            self._plan_retry()

    def _on_pick_refused(self, _payload: None) -> None:
        """Read the picks again: a download found one that the engine refuses."""
        self._refetch_picks()

    def _refetch_picks(self) -> None:
        self._families_in_flight = True
        self._fetch_families()

    @on(ModelGrid.Released)
    def _on_grid_released(self) -> None:
        self.call_after_refresh(self._start_fit_check)

    def _on_models_changed(self, _payload: None) -> None:
        self._fetch_installed_names()
        self._refresh_view()

    def _focused_grid(self) -> ModelGrid | None:
        """Return the focused grid widget (grid view), else None."""
        if self._grid_view and isinstance(self.focused, ModelGrid):
            return self.focused
        return None

    def _focus_list_item(self, index: int, delta: int = 0) -> None:
        """Highlight the row *delta* rows from *index*, never a section heading."""
        target = self._list_widget.selectable_index(index, delta)
        if target is None:
            return
        self._list_widget.highlighted = target
        # The filter keeps the focus while the user types in it.
        if self._search_focused:
            return
        self.set_focus(self._list_widget)

    def _focused_list_index(self) -> int | None:
        """Index of the highlighted list row, or None when nothing is highlighted."""
        return self._list_widget.highlighted

    def _nudge_list(self, delta: int) -> None:
        idx = self._focused_list_index()
        if idx is None:
            self._focus_list_item(0)
            return
        self._focus_list_item(idx, delta)
        self._maybe_prefetch_on_nav()

    def _maybe_prefetch_on_nav(self) -> None:
        if self._grid_view or not self._active_task_has_more() or self._loading_more:
            return
        idx = self._focused_list_index()
        if idx is None:
            return
        if idx >= self._list_widget.option_count - _HF_LOAD_MORE_TRIGGER:
            self._load_more()

    def _maybe_prefetch_on_grid_nav(self) -> None:
        """Fire ``_load_more`` when the keyboard cursor lands within the last
        rows of the catalog. Mouse wheel triggers via ``_on_grid_scrolled`` at
        the 85 % scroll threshold, but cell-by-cell keyboard nav advances
        scroll_y too gradually to ever cross that threshold; this check
        guarantees keyboard reaches the same prefetch trigger.
        """
        if not self._grid_view or not self._active_task_has_more() or self._loading_more:
            return
        grids = list(self._grid_container.query(ModelGrid))
        if not grids:
            return
        focused = self._focused_grid()
        if not isinstance(focused, ModelGrid) or focused.highlighted is None:
            return
        # Absolute cursor position = cards in earlier grids + cursor in this grid.
        try:
            grid_index = grids.index(focused)
        except ValueError:
            return
        cards_before = sum(len(g.rows) for g in grids[:grid_index])
        absolute = cards_before + focused.highlighted
        total = sum(len(g.rows) for g in grids)
        if total <= 0:
            return
        if absolute >= total - _HF_LOAD_MORE_TRIGGER:
            self._load_more()

    _SCROLL_PREFETCH_RATIO = 0.85
    _SCROLL_PREFETCH_COOLDOWN = 0.8

    def _on_list_scrolled(self, _scroll_y: float) -> None:
        """Trigger _load_more when the user scrolls near the bottom of the list."""
        self.call_after_refresh(self._start_fit_check)
        if not self._scroll_prefetch_due(self._list_widget):
            return
        self._scroll_prefetch_armed_at = time.monotonic()
        self._load_more()

    def _on_grid_scrolled(self, _scroll_y: float) -> None:
        """Trigger _load_more when the user scrolls near the bottom of the grid."""
        if not self._grid_view:
            return
        if not self._scroll_prefetch_due(self._grid_container):
            return
        self._scroll_prefetch_armed_at = time.monotonic()
        self._load_more()

    def on_mouse_scroll_down(self, event: MouseScrollDown) -> None:
        """Force pagination when wheeling beyond what the active scroll can scroll.

        Three collapsed triggers, both views: (1) content already fits the
        viewport so ``max_scroll_y == 0`` and wheel events produce no scroll
        delta, (2) the user has wheeled to ``scroll_y == max_scroll_y`` and
        further wheels produce no delta, (3) list view has the same problem
        as grid view -- the scroll watcher only fires on scroll_y changes,
        so a wheel at max_y is invisible to ``_on_list_scrolled`` /
        ``_on_grid_scrolled``. Re-check here and fetch the next page
        directly. Cooldown prevents a cascade as new rows shift max_scroll_y.
        """
        if not self._active_task_has_more() or self._loading_more:
            return
        container = self._grid_container if self._grid_view else self._list_widget
        max_y = container.max_scroll_y
        if max_y > 0 and container.scroll_y < max_y:
            return
        if self._scroll_prefetch_armed_at:
            elapsed = time.monotonic() - self._scroll_prefetch_armed_at
            if elapsed < self._SCROLL_PREFETCH_COOLDOWN:
                return
        self._scroll_prefetch_armed_at = time.monotonic()
        self._load_more()

    def _scroll_prefetch_due(self, widget: VerticalScroll | ModelList) -> bool:
        # Cooldown blocks a runaway cascade where appending rows shifts
        # max_scroll_y, the watcher refires, and load_more kicks off the
        # next fetch before the user notices.
        if not self._active_task_has_more() or self._loading_more:
            return False
        if self._scroll_prefetch_armed_at:
            elapsed = time.monotonic() - self._scroll_prefetch_armed_at
            if elapsed < self._SCROLL_PREFETCH_COOLDOWN:
                return False
        max_y = widget.max_scroll_y
        if max_y <= 0:
            return False
        return widget.scroll_y / max_y >= self._SCROLL_PREFETCH_RATIO

    def _page_rows(self) -> int:
        """How many cursor steps make up one 'page' in the active view."""
        return _GRID_PAGE_ROWS if self._grid_view else _LIST_PAGE_ROWS

    def action_page_down(self) -> None:
        if self._search_focused:
            return
        if self._grid_view:
            if (grid := self._focused_grid()) is not None:
                for _ in range(self._page_rows()):
                    grid.action_cursor_down()
        else:
            self._nudge_list(self._page_rows())

    def action_page_up(self) -> None:
        if self._search_focused:
            return
        if self._grid_view:
            if (grid := self._focused_grid()) is not None:
                for _ in range(self._page_rows()):
                    grid.action_cursor_up()
        else:
            self._nudge_list(-self._page_rows())

    def action_cursor_down(self) -> None:
        if self._search_focused:
            return
        if self._grid_view:
            grid = self._focused_grid() or self._first_grid_or_none()
            if grid is not None:
                # A queued focus lets the first cursor step run ahead of it.
                self.set_focus(grid)
                grid.action_cursor_down()
        else:
            self._nudge_list(1)

    def action_cursor_up(self) -> None:
        if self._search_focused:
            return
        if self._grid_view:
            grid = self._focused_grid() or self._first_grid_or_none()
            if grid is not None:
                self.set_focus(grid)
                grid.action_cursor_up()
        else:
            self._nudge_list(-1)

    def _first_grid_or_none(self) -> ModelGrid | None:
        """Return the first non-empty ModelGrid in the active tab's container."""
        grids = self._pane_grids_with_rows()
        return grids[0] if grids else None

    def action_jump_top(self) -> None:
        if self._search_focused:
            return
        if self._grid_view:
            if (grid := self._focused_grid()) is not None:
                grid.highlight_first()
        else:
            self._focus_list_item(0)

    def action_jump_bottom(self) -> None:
        if self._search_focused:
            return
        if self._grid_view:
            if (grid := self._focused_grid()) is not None:
                grid.highlight_last()
        else:
            count = self._list_widget.option_count
            if count:
                self._focus_list_item(count - 1)
                self._maybe_prefetch_on_nav()
