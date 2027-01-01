"""Main Textual app for lilbee TUI."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from enum import StrEnum
from functools import partial
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any, ClassVar, cast

from rich.console import Console
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.await_complete import AwaitComplete
from textual.binding import Binding, BindingType
from textual.command import CommandPalette
from textual.css.query import NoMatches
from textual.filter import LineFilter
from textual.message import Message
from textual.notifications import SeverityLevel
from textual.reactive import reactive
from textual.screen import Screen
from textual.signal import Signal
from textual.timer import Timer
from textual.widgets import Input, Markdown, TextArea
from textual.widgets.markdown import MarkdownBlock
from textual.worker import Worker, get_current_worker

from lilbee.app import engine_service
from lilbee.app.release_check import pending_release_line
from lilbee.app.services import (
    follow_config_long_running,
    get_services,
    peek_services,
    report_library_upgrade,
    watch_built,
    watch_pool,
)
from lilbee.app.settings import (
    SettingsUpdateResult,
    apply_settings_update,
    asks_a_server,
    config_write_failure_message,
    listed_model_refs,
    reset_settings,
    setting_sources,
)
from lilbee.app.setup_state import chat_ready, embedding_ready
from lilbee.app.themes import DARK_THEMES
from lilbee.catalog.formatting import display_label_for_ref
from lilbee.cli.app import chat_model_overridden
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.color_compat import (
    EightBitPalette,
    draws_block_bars,
    draws_block_glyphs,
    needs_eight_bit,
    resolve_term_program,
)
from lilbee.cli.tui.commands import LilbeeCommandProvider
from lilbee.cli.tui.engine_commands import announce_engines_changed
from lilbee.cli.tui.engine_mark import engine_variables
from lilbee.cli.tui.key_order import USER_INPUT, KeyOrder
from lilbee.cli.tui.pick_order import PickOrder
from lilbee.cli.tui.screens.analyze_report import start_analysis
from lilbee.cli.tui.screens.command_palette import LilbeeCommandPalette
from lilbee.cli.tui.thread_safe import call_from_thread, post_from_thread
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.cli.tui.widgets.drawer import first_direct_child
from lilbee.cli.tui.widgets.status_bar import ViewTabs
from lilbee.config_meta import MODEL_ROLE_FIELDS
from lilbee.core.client_text import full_text
from lilbee.core.config import cfg, load_warnings
from lilbee.core.config.defaults import env_var_name
from lilbee.core.config.enums import SettingCaller, SettingSource
from lilbee.core.security import FileLockUnavailableError
from lilbee.providers.roles import WorkerRole
from lilbee.providers.server_registry import ConfigReadError
from lilbee.runtime.daemon_call import DaemonCall
from lilbee.runtime.progress import EventType, LibraryUpgradeEvent, ProgressEvent, UpgradePhase

if TYPE_CHECKING:
    from lilbee.app.placement import PlacementView
    from lilbee.cli.tui.screens.analyze_report import FinishedAnalysis
    from lilbee.cli.tui.screens.chat import ChatScreen
    from lilbee.cli.tui.screens.settings import SettingsScreen
    from lilbee.cli.tui.screens.startup_gate import StartupGate

log = logging.getLogger(__name__)

_DEFAULT_THEME = "rose-pine"  # muted, low-glare; easier on the eyes than the warmer themes
_CHAT_SCREEN_NAME = "chat"
# The app's priority bindings also run over a dialog. Each of these drops or covers its question.
_DIALOG_BLOCKED_ACTIONS = frozenset(
    {"command_palette", "nav_next", "nav_prev", "run_sync", "toggle_fleet", "toggle_sessions"}
)
# Keys that do nothing useful over the startup gate, so the footer does not offer them.
_GATE_BLOCKED_ACTIONS = frozenset(
    {
        "run_sync",
        "toggle_fleet",
        "toggle_sessions",
        "nav_prev",
        "nav_next",
        "jump_view",
        "push_help",
    }
)
# Textual's default screen, then the current view; anything higher is pushed over the view.
_VIEW_DEPTH = 2
# Under this width the number key hint cuts another hint off the footer row.
_JUMP_HINT_MIN_WIDTH = 120
# One key per tab: alt and the number the tab shows.
_JUMP_KEYS = tuple(f"alt+{number}" for number in range(1, len(msg.ALL_NAV_VIEWS) + 1))
# The same keys on a terminal without the kitty keyboard protocol: macOS types these characters
# for Option+1 to Option+8, and Textual reads ESC+number as them.
_OPTION_CHARACTERS = "¡™£¢∞§¶•"


def _jump_bindings() -> list[Binding]:
    """Bindings for each tab number; the footer and the key panel show one entry for all."""
    # A text field types the Option characters, because they are text.
    characters = [
        Binding(
            character, f"jump_view({number})", msg.NAV_JUMP_DESCRIPTION, show=False, system=True
        )
        for number, character in enumerate(_OPTION_CHARACTERS, start=1)
    ]
    # The footer entry comes first for its key: where check_action drops it, the key panel
    # still lists the unshown binding after it.
    hint = Binding(
        _JUMP_KEYS[0],
        "jump_view(1, True)",
        msg.NAV_JUMP_DESCRIPTION,
        key_display=msg.NAV_JUMP_KEYS,
    )
    numbers = [
        Binding(
            key,
            f"jump_view({number})",
            msg.NAV_JUMP_DESCRIPTION,
            show=False,
            system=number != 1,
            key_display=msg.NAV_JUMP_KEYS,
        )
        for number, key in enumerate(_JUMP_KEYS, start=1)
    ]
    return [*characters, hint, *numbers]


class TypeAheadKey(StrEnum):
    """A key kept at the gate besides text: the prompt replays it as an edit."""

    BACKSPACE = "backspace"
    ENTER = "enter"


_TYPE_AHEAD_KEYS = {key.value: key for key in TypeAheadKey}
# Long enough that a model-fallback notice or a load warning is readable before it fades.
_FALLBACK_TOAST_TIMEOUT_S = 10.0
# How long the toast of a finished or stopped library upgrade stays.
_UPGRADE_DONE_TOAST_S = 6.0
_UPGRADE_FAILED_TOAST_S = 10.0
_RELEASE_TOAST_S = 10.0


def _view_screen_name(view_name: str) -> str:
    """Stable install_screen identifier for a top-level view (lower-cased)."""
    return view_name.lower()


def _make_catalog() -> Screen:
    from lilbee.cli.tui.screens.catalog import CatalogScreen

    return CatalogScreen()


def _make_status() -> Screen:
    from lilbee.cli.tui.screens.status import StatusScreen

    return StatusScreen()


def _make_settings() -> Screen:
    from lilbee.cli.tui.screens.settings import SettingsScreen

    return SettingsScreen()


def _make_tasks() -> Screen:
    from lilbee.cli.tui.screens.task_center import TaskCenter

    return TaskCenter()


def _make_wiki() -> Screen:
    from lilbee.cli.tui.screens.wiki import WikiScreen

    return WikiScreen()


def _make_fleet() -> Screen:
    from lilbee.cli.tui.screens.fleet import FleetScreen

    return FleetScreen()


def _make_sessions() -> Screen:
    from lilbee.cli.tui.screens.sessions import SessionsScreen

    return SessionsScreen()


# Screen factory per managed view name (Chat is special-cased in switch_view and
# has no factory). The active set + order + wiki gate come from msg.get_nav_views,
# so the view universe lives in exactly one place (messages.ALL_NAV_VIEWS).
_VIEW_FACTORIES: dict[str, Callable[[], Screen]] = {
    msg.CATALOG_VIEW: _make_catalog,
    "Status": _make_status,
    "Settings": _make_settings,
    msg.TASKS_VIEW: _make_tasks,
    "Wiki": _make_wiki,
    "Fleet": _make_fleet,
    "Sessions": _make_sessions,
}


def _import_chat_stack() -> None:
    """Pull in the chat screen's module graph, the TUI's heaviest import."""
    import lilbee.cli.tui.screens.chat  # noqa: F401 - imported for its side effect


def get_views() -> dict[str, Callable[[], Screen]]:
    """Return the active view factories, derived from the nav view list."""
    return {name: _VIEW_FACTORIES[name] for name in msg.get_nav_views() if name in _VIEW_FACTORIES}


class ServicesBuilt(Message):
    """The services container was built; widgets that read its readiness repaint."""


class LibraryUpgradeReported(Message):
    """A library upgrade event, posted from the thread that opens the library."""

    def __init__(self, event: LibraryUpgradeEvent) -> None:
        super().__init__()
        self.event = event


class LilbeeApp(App[None]):
    """Full-screen TUI for lilbee knowledge base."""

    TITLE = "lilbee"
    CSS_PATH = Path(__file__).parent / "app.tcss"
    TAB_CSS_PATH = Path(__file__).parent / "widgets" / "tab_strip.tcss"
    # Restates Textual's own block-based borders in box-drawing. Loaded only
    # where the terminal needs it; see __init__.
    SAFE_CSS_PATH = Path(__file__).parent / "app_safe.tcss"
    ENABLE_COMMAND_PALETTE = True
    # Under 100 columns a screen gets "-narrow" and from 100 to 119 "-medium"; the tab strips
    # take less padding by either class. Other screens read only "-narrow".
    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (100, "-medium"), (120, "-wide")]  # noqa: RUF012
    # Under 30 rows the tab strips drop their raised edge and give the row to the page.
    VERTICAL_BREAKPOINTS = [(0, "-short"), (30, "-tall")]  # noqa: RUF012
    COMMANDS = {LilbeeCommandProvider}  # noqa: RUF012

    # The app row is [ and ] and alt+number to move between views, plus Help and Quit. Every
    # other app key is help-panel only, which lists every non-system binding whatever
    # its ``show``. A group may hold one action pressed in two directions, where
    # a single label still tells the whole truth, and never keys that do
    # different things: five destinations behind one "Views" label named none of
    # them. Textual groups CONSECUTIVE runs of shown bindings, so a group's
    # members stay adjacent.
    _NAV_GROUP = Binding.Group("Views")

    BINDINGS: ClassVar[list[BindingType]] = [
        # ``?`` is the only key for help. Non-priority on purpose: a focused
        # text field consumes printable keys, which both types the literal
        # character and takes the key out of the footer row, so no guard here is
        # needed to keep the row honest. ChatInput additionally routes ``?`` on
        # an EMPTY prompt to this action, so an untouched prompt still opens
        # help. F1 is gone; one advertised key is enough.
        Binding("question_mark", "push_help", "Help", show=True),
        Binding("escape", "dismiss_help_if_open", "Close help", show=False, priority=True),
        # Guarded like open_tasks in check_action: a focused text input
        # types the literal letter instead.
        # Help-panel only: the view tabs run across the top of every screen and are
        # clickable, so a footer cell per destination is a second copy of
        # something already on screen. [ and ] move between them.
        Binding("c", "open_chat", "Chat", show=False),
        Binding("m", "open_catalog", "Models", show=False),
        Binding("t", "open_tasks", "Tasks", show=False),
        # These two keep their cells: they open a drawer beside the current
        # screen rather than navigating, so unlike the jumps above they do
        # something the tab strip cannot, and nothing else on screen says so.
        Binding("ctrl+g", "toggle_fleet", "Fleet", show=True, priority=True),
        Binding("ctrl+o", "toggle_sessions", "Sessions", show=True, priority=True),
        *_jump_bindings(),
        # priority=True so a focused TextArea cannot swallow the bracket
        # under stress (multi-key send-keys etc.); type literal brackets
        # via Shift+[ / Shift+] which produce { / } and bypass these.
        Binding(
            "left_square_bracket",
            "nav_prev",
            "Prev",
            show=True,
            group=_NAV_GROUP,
            priority=True,
        ),
        Binding(
            "right_square_bracket",
            "nav_next",
            "Next",
            show=True,
            group=_NAV_GROUP,
            priority=True,
        ),
        Binding("ctrl+c", "quit", "Quit", show=True, priority=True),
        # Off the row, like f4 below: cycling the theme is not something a user
        # needs advertised on every screen, and the row is for getting around.
        Binding("ctrl+t", "cycle_theme", "Theme", show=False),
        # Hidden: a title-bar display toggle is not worth a permanent footer
        # cell on all twelve screens. show=False only drops it from the footer
        # row -- the help panel lists every non-system binding regardless -- so
        # the key stays discoverable.
        Binding("f4", "toggle_lilbee_path", "Path/Name", show=False),
        # Non-priority so Chat's "focus_commands" and Catalog's
        # "focus_search" still win on those screens. Fires only on
        # screens that don't bind slash themselves, routing the user
        # to Chat with the slash already typed.
        Binding("slash", "global_slash_to_chat", "Command", show=False),
        Binding("S", "run_sync", "Sync", show=False, priority=True),
    ]

    # Chat readiness, settled by the startup gate before it hands over any
    # screen and re-answered whenever a model role is reassigned. It drives
    # empty states and the landing view; no view is gated on it. Reactive so
    # screens can watch it instead of polling.
    chat_is_ready: reactive[bool] = reactive(True)
    embedding_is_ready: reactive[bool] = reactive(True)

    # True while a placement change rebuilds the fleet. The app runs the change, so a screen
    # or a drawer that closes does not lose its end.
    fleet_changing: reactive[bool] = reactive(False)

    def __init__(self, *, initial_view: str | None = None) -> None:
        # Both terminal questions are answered once, here: resolve_term_program can
        # shell out to tmux, and get_line_filters runs per widget per repaint. The
        # glyph answer must also land before super() so the stylesheet list is
        # complete when Textual reads it.
        color_system = Console().color_system
        term_program = resolve_term_program(os.environ)
        self._plain_glyphs = not draws_block_glyphs(color_system, term_program)
        # Prime the process-wide answer the bar renderers read (same predicate,
        # same inputs), so no repaint pays for the tmux probe.
        draws_block_bars()
        # A terminal that cannot tile partial-block glyphs also gets the sheet
        # restating Textual's own block borders.
        self._eight_bit_filter = (
            EightBitPalette() if needs_eight_bit(color_system, term_program) else None
        )
        css: list[str | PurePath] = [self.CSS_PATH, self.TAB_CSS_PATH]
        if self._plain_glyphs:
            css.append(self.SAFE_CSS_PATH)
        super().__init__(css_path=css)
        self._key_order = KeyOrder(self, self._route_input)
        self._initial_view = initial_view
        self.active_view = msg.DEFAULT_VIEW
        # The view the user came from; go_back returns here so q/Escape mean
        # "back", not "Chat", on every top-level view.
        self._previous_view: str | None = None
        self._switching = False
        # The last view command that arrived while a switch ran or chat loaded.
        self._pending_view: str | None = None
        self._theme_index = 0
        # Names of non-Chat screens already installed via install_screen.
        # Subsequent visits switch by name to reuse the same instance,
        # so Footer / signal / worker wiring runs once per session.
        self._installed_screen_names: set[str] = set()
        # A download or a delete changed the installed models.
        self.models_changed_signal: Signal[None] = Signal(self, "models_changed")
        # A download found a pick that the engine refuses.
        self.pick_refused_signal: Signal[None] = Signal(self, "pick_refused")
        self.settings_changed_signal: Signal[tuple[str, object]] = Signal(self, "settings_changed")
        # The TUI runs until the user closes it and takes every key, a provider switch too.
        self._config_follower = follow_config_long_running(frozenset(), keeper="the TUI")
        self._config_follower.report_to(self._show_taken_settings_from_thread)
        # The last stamp of the build folders; None until the first scan in a thread ends.
        self.engines_stamp: engine_service.BuildStamp | None = None
        # The app changed the engines itself; the next stamp publishes the change.
        self._engines_publish_pending = False
        # The one check scheduled after a skipped in-place write; see _recheck_a_skipped_file.
        self._settle_recheck: Timer | None = None
        self.provider_availability_changed_signal: Signal[tuple[str, object]] = Signal(
            self, "provider_availability_changed"
        )
        from lilbee.cli.tui.widgets.task_bar_controller import TaskBarController

        self.task_bar = TaskBarController(self)
        # One order for the model bar and Settings: both pick models for the same roles.
        self.model_picks = PickOrder()
        # Writes of each model setting, so a late server answer cannot undo a newer one.
        self.ref_writes: Counter[str] = Counter()
        self.last_analysis: FinishedAnalysis | None = None
        # The placement the last change ended with; None when it could not be read.
        self.fleet_change_view: PlacementView | None = None

    def notify(
        self,
        message: str,
        *,
        title: str = "",
        severity: SeverityLevel = "information",
        timeout: float | None = None,
        markup: bool = False,
    ) -> None:
        """Show a toast in the app's words, always literal text and never markup."""
        super().notify(
            msg.in_app(message), title=title, severity=severity, timeout=timeout, markup=False
        )

    def compose(self) -> ComposeResult:
        yield from ()  # screens compose their own ViewTabs + Footer

    def get_css_variables(self) -> dict[str, str]:
        """Textual's variables, plus the border style the terminal can actually draw.

        `tall` and `thick` are built from partial block glyphs, which segment in
        fonts that do not draw them cell-exact. Carrying the style in a variable
        keeps one switch here instead of a second copy of every rule: a capable
        terminal keeps the block rails lilbee is drawn with, and only a terminal
        that needs it falls back to box-drawing.
        """
        variables = super().get_css_variables()
        variables["rail"] = "solid" if self._plain_glyphs else "tall"
        variables["rail-heavy"] = "heavy" if self._plain_glyphs else "thick"
        variables.update(engine_variables(variables))
        return variables

    def get_line_filters(self) -> Sequence[LineFilter]:
        """Textual's filters, plus the 256-color correction where the terminal needs it.

        Added for a terminal that reduces to 256 colors, where Rich's own reduction
        collapses the theme's dark surfaces, and for Terminal.app, which claims
        truecolor it cannot render. See color_compat. A terminal that genuinely has
        truecolor gets no filter and renders byte-identically to before.

        Textual calls this per widget per repaint, so it only reads the decision
        made in __init__.
        """
        filters = list(super().get_line_filters())
        if self._eight_bit_filter is not None:
            filters.append(self._eight_bit_filter)
        return filters

    # Test seam: the TUI test fixtures subclass LilbeeApp and set this to True
    # so on_mount short-circuits before the heavyweight setup (model
    # canonicalization, ChatScreen install, signal subscriptions, sync probe).
    # Production never sets it. See tests/_lilbee_app_test_host.py.
    _test_skip_auto_init: ClassVar[bool] = False

    # Text and edit keys typed while chat starts, kept for the chat prompt. None
    # when nothing is kept: before the gate shows, and after the prompt took them.
    _type_ahead: list[str | TypeAheadKey] | None = None

    async def on_event(self, event: events.Event) -> None:
        if isinstance(event, USER_INPUT) and not event.is_forwarded:
            await self._key_order.take(event)
        else:
            await super().on_event(event)

    async def _route_input(self, event: events.Event) -> None:
        """Send one input event to the startup gate, else to the bindings and the focus."""
        if not self._keep_for_the_prompt(event):
            await super().on_event(event)

    def _keep_for_the_prompt(self, event: events.Event) -> bool:
        """Keep typed text, Backspace, Enter or a paste for the chat prompt while chat starts.

        The app keeps them as it reads the event, before it routes the
        event to a screen. Chat replaces the gate in one step but focuses its
        prompt some steps later, and a key routed in that gap reaches no input.
        """
        if self._type_ahead is None or event.is_forwarded:
            return False
        piece: str | TypeAheadKey
        if isinstance(event, events.Key) and event.is_printable and event.character:
            piece = event.character
        elif isinstance(event, events.Key) and event.key in _TYPE_AHEAD_KEYS:
            piece = _TYPE_AHEAD_KEYS[event.key]
        elif isinstance(event, events.Paste):
            piece = event.text
        else:
            return False
        from lilbee.cli.tui.screens.startup_gate import StartupGate

        # The stack is empty while the app starts and after it stops.
        top = self.screen_stack[-1] if self.screen_stack else None
        if top is None or not (isinstance(top, StartupGate) or top is self.chat_screen()):
            return False
        self._type_ahead.append(piece)
        return True

    def take_type_ahead(self) -> list[str | TypeAheadKey]:
        """Return the keys typed while chat started, in order, and stop keeping more."""
        typed, self._type_ahead = self._type_ahead or [], None
        return typed

    async def on_mount(self) -> None:
        # The app's own signal graph is part of being a working app, not
        # "heavyweight auto-init": wiring it before the test-skip guard lets a
        # test observe app-level signals without booting the startup gate, whose
        # wait is a timing window that wedges loaded CI runners.
        self.settings_changed_signal.subscribe(self, self._fan_out_provider_availability)
        self.settings_changed_signal.subscribe(self, self._recheck_models_on_model_change)
        self.check_engines()
        report_library_upgrade(self._announce_library_upgrade)
        self._announce_newer_release()
        if self._test_skip_auto_init:
            return
        # Paint the gate before any other work so the terminal is never blank
        # between the splash handing over and the first screen appearing. Nothing
        # slower than widget mounting may run before the first frame: model
        # canonicalization does disk and network probes, so it lives in the
        # gate's boot worker, off this thread.
        from lilbee.cli.tui.screens.startup_gate import StartupGate

        gate = StartupGate(awaiting_chat=True)
        self._type_ahead = []
        # Awaited: the gate's boot worker treats an unmounted gate as "torn down",
        # so it must be mounted before start_boot can hand over.
        await self.push_screen(gate)
        for warning in load_warnings:
            self.notify(warning, severity="warning", timeout=_FALLBACK_TOAST_TIMEOUT_S)
        self.title = msg.app_title(cfg.chat_model)
        # Restore the persisted theme so the TUI opens in whatever the user
        # picked last session, not always the default.
        persisted = cfg.theme or _DEFAULT_THEME
        self.theme = persisted if persisted in self.available_themes else _DEFAULT_THEME
        self._sync_theme_index_to_current()

        # Chat's import graph is the TUI's heaviest; loading it here would hold
        # the first frame back for seconds on a cold disk, leaving the terminal
        # blank exactly where the gate should be. Paint first, then load. The gate's
        # boot starts at the same moment, so the engine warms while chat imports.
        self.call_after_refresh(gate.start_boot)
        self.call_after_refresh(self._load_chat_screen, gate)

    def _announce_newer_release(self) -> None:
        # Not a Textual worker: quitting waits for those, and the request can be slow.
        DaemonCall(self._toast_newer_release, name="release_check")

    def _toast_newer_release(self) -> None:
        line = pending_release_line()
        if line is not None:
            call_from_thread(self, self.notify, line, timeout=_RELEASE_TOAST_S)

    def _load_chat_screen(self, gate: StartupGate) -> None:
        """Install chat after the first frame, importing off-thread only when cold.

        The worker exists for the cold-disk case where chat's module graph takes
        seconds to read; once the modules are in sys.modules the import is free,
        and the extra thread hop would only delay the handover.
        """
        if "lilbee.cli.tui.screens.chat" in sys.modules:
            self._install_chat_screen(gate)
            return
        self._chat_import_worker(gate)

    @work(thread=True, name="chat_import", exit_on_error=False)
    def _chat_import_worker(self, gate: StartupGate) -> None:
        try:
            _import_chat_stack()
        except Exception as exc:
            # Without chat the app has no home screen; exit loudly like the old
            # inline import did rather than stranding the user on the gate.
            log.exception("the chat screen failed to import")
            call_from_thread(self, self._exit_without_chat, exc)
            return
        call_from_thread(self, self._install_chat_screen, gate)

    def _exit_without_chat(self, exc: Exception) -> None:
        """Leave the TUI with the chat error where the user can read it."""
        error = str(exc) or type(exc).__name__
        self.exit(return_code=1, message=msg.CHAT_STACK_FAILED.format(error=error))

    def _install_chat_screen(self, gate: StartupGate) -> None:
        """Install chat and let the gate hand over to it; runs once chat's modules exist."""
        from lilbee.cli.tui.screens.chat import ChatScreen

        try:
            self.install_screen(ChatScreen(), name=_CHAT_SCREEN_NAME)
        except Exception as exc:
            # The gate opens no view without chat, and the import worker's hop to
            # this thread drops or hides an error raised here.
            log.exception("the chat screen failed to install")
            self._exit_without_chat(exc)
            return
        gate.chat_installed()

    def reveal_landing(self) -> None:
        """Swap the startup gate for what the machine can serve.

        A resolvable chat model lands on Chat; anything else lands on the
        Catalog, where models are installed.
        """
        if self.chat_is_ready:
            self.switch_screen(_CHAT_SCREEN_NAME)
            if self._initial_view and self._initial_view != msg.DEFAULT_VIEW:
                self.switch_view(self._initial_view)
        else:
            self._type_ahead = None
            self.switch_view(msg.CATALOG_VIEW)
        self._run_pending_view()
        # Cheap detection only: filesystem walk + hash compare. The user
        # initiates sync explicitly via S or the command palette.
        self.task_bar.start_detect_pending()

    def settle_landing(self) -> None:
        """Answer chat readiness and record it.

        Blocks the calling thread until the answer is recorded on the UI
        thread, so a handover ordered after it cannot read a stale flag.
        """
        call_from_thread(self, self._apply_readiness, chat_ready(), embedding_ready())

    @work(thread=True, name="setup_state", exit_on_error=False)
    def refresh_readiness(self) -> None:
        """Re-answer readiness off the UI thread, leaving the user where they are."""
        chat = chat_ready()
        embedding = embedding_ready()
        if (chat or embedding) and peek_services() is None:
            # The first model landed after the gate stepped aside, so nothing
            # has built the container yet and this thread is the one that should.
            self.adopt_services()
        call_from_thread(self, self._apply_readiness, chat, embedding)

    def adopt_services(self) -> None:
        """Build the services container and subscribe this app to it.

        Never call from the UI thread: building spawns the role servers. Two
        workers can reach here at once during boot; the listeners only add to
        and discard from a set, and a second subscription is ignored.
        """
        get_services()
        self._wire_worker_pool_notifications()

    def _apply_readiness(self, chat: bool, embedding: bool) -> None:
        """Record the readiness answers for the chat and embedding models."""
        self.chat_is_ready = chat
        self.embedding_is_ready = embedding

    def _recheck_models_on_model_change(self, payload: tuple[str, object]) -> None:
        """Re-answer readiness whenever a model role is reassigned.

        Every model write lands on the settings boundary, a download included,
        so one subscription covers every surface that assigns one.
        """
        key, _value = payload
        if key in MODEL_ROLE_FIELDS:
            self.refresh_readiness()

    def _wire_worker_pool_notifications(self) -> None:
        """Surface worker spawn lifecycle in the bottom TaskBar.

        Worker spawns happen on the pool runtime thread, not the TUI's main
        loop, so the listeners marshal back via :meth:`call_from_thread`
        before mutating controller state. A single TaskBar hint covers all
        in-flight roles instead of one toast per role; the chat surface is
        for user content, not implementation detail.

        The watch outlives a services reset, which builds a new provider.
        """
        watch_pool(on_spawning=self._on_worker_spawning, on_spawned=self._on_worker_spawned)
        watch_built(self._announce_services_built)

    def _announce_services_built(self) -> None:
        """Ask the app to repaint the model bar; runs on whichever thread built the container."""
        post_from_thread(self, ServicesBuilt())

    def _announce_library_upgrade(self, _event_type: EventType, event: ProgressEvent) -> None:
        """Hand a library upgrade event to the app; runs on the thread that opens the library."""
        # The reporter takes the whole progress union; the store passes it upgrade events only.
        if isinstance(event, LibraryUpgradeEvent):
            post_from_thread(self, LibraryUpgradeReported(event))

    def on_library_upgrade_reported(self, message: LibraryUpgradeReported) -> None:
        """Show a library upgrade on the bar and on the start screen, and toast its end."""
        from lilbee.cli.tui.screens.startup_gate import StartupGate

        event = message.event
        self.task_bar.show_library_upgrade(event)
        # The whole stack: a gate under another screen still redraws the time until told to stop.
        for screen in self.screen_stack:
            if isinstance(screen, StartupGate):
                screen.show_library_upgrade(event)
        if event.phase is UpgradePhase.DONE:
            self.notify(event.text, timeout=_UPGRADE_DONE_TOAST_S)
        elif event.phase is UpgradePhase.FAILED:
            self.notify(event.text, severity="error", timeout=_UPGRADE_FAILED_TOAST_S)

    def on_services_built(self, _message: ServicesBuilt) -> None:
        """Repaint the Search toggle: a remote embedder reads ready only once services exist."""
        from lilbee.cli.tui.widgets.model_bar import ChatModeToggle

        for toggle in self.screen.query(ChatModeToggle):
            toggle.refresh_state()

    def _on_worker_spawning(self, role: WorkerRole) -> None:
        self.call_from_thread(self.task_bar.mark_role_spawning, role.value)

    def _on_worker_spawned(self, role: WorkerRole) -> None:
        self.call_from_thread(self.task_bar.mark_role_spawned, role.value)

    def canonicalize_persisted_models(self) -> None:
        """Swap stale persisted refs to a working fallback, persist, and log once.

        Canonicalization reads model files and can probe local model servers
        over HTTP/DNS, so the startup gate's boot worker calls this off the
        event loop before the services container builds; anything slower than
        widget mounting on the mount path delays the TUI's first frame. UI
        updates marshal back to the main thread.
        """
        from lilbee.modelhub.model_manager import (
            ValidationResult,
            canonicalize_chat_model,
            canonicalize_embedding_model,
        )

        chat_canon = canonicalize_chat_model()
        embedding_canon = canonicalize_embedding_model()
        sources = setting_sources()
        adopted: list[str] = []
        for canon, field, label in (
            (chat_canon, "chat_model", "Chat"),
            (embedding_canon, "embedding_model", "Embedding"),
        ):
            if canon.status == ValidationResult.OK:
                continue
            reason = canon.reason or msg.MODEL_REASON_DEFAULT

            if canon.original == canon.effective:
                # Nothing to fall back to: keep the ref and let the catalog
                # landing be the single voice for "pick a model." A toast here
                # would just duplicate it, so log the reason as a breadcrumb
                # but don't surface it. An unconfigured role isn't even a
                # breadcrumb: there is nothing to report about a model nobody
                # chose.
                if canon.original:
                    log.warning(
                        msg.MODEL_UNUSABLE_NO_FALLBACK.format(
                            label=label, original=canon.original, reason=reason
                        )
                    )
                continue

            if field == "chat_model" and chat_model_overridden():
                # --model outranks the env var and config.toml, so name the flag.
                self._warn_with_toast(
                    msg.MODEL_CLI_PIN_UNUSABLE.format(
                        label=label, original=canon.original, reason=reason
                    )
                )
                continue

            if sources[field] is SettingSource.ENV:
                # The env var outranks any swap, so name it instead of claiming one.
                self._warn_with_toast(
                    msg.MODEL_ENV_PIN_UNUSABLE.format(
                        label=label,
                        original=canon.original,
                        reason=reason,
                        env_var=env_var_name(field),
                    )
                )
                continue

            # A rejected swap (validation or disk error) must not be fatal at startup.
            try:
                result = apply_settings_update({field: canon.effective}, caller=SettingCaller.HOST)
            except (ValueError, OSError, ConfigReadError):
                log.warning(
                    msg.MODEL_FALLBACK_FAILED.format(
                        label=label,
                        original=canon.original,
                        effective=canon.effective,
                        reason=reason,
                    ),
                    exc_info=True,
                )
                continue
            for warning in result.warnings:
                self._warn_with_toast(warning)
            if not canon.original:
                # Adopting an installed model into an unconfigured role is the
                # expected path (models pulled before the TUI ever ran), not a
                # fallback worth a warning toast.
                log.info(msg.MODEL_ADOPTED_LOG.format(label=label, effective=canon.effective))
                adopted.append(
                    msg.FIRST_START_CHOICE.format(
                        name=display_label_for_ref(canon.effective) or canon.effective,
                        label=label.lower(),
                    )
                )
                continue
            self._warn_with_toast(
                msg.MODEL_FALLBACK_NOTICE.format(
                    label=label, original=canon.original, effective=canon.effective, reason=reason
                )
            )
        self._announce_adopted(adopted)
        call_from_thread(self, self._refresh_title)

    def _announce_adopted(self, adopted: list[str]) -> None:
        """Say in one toast from the worker thread which models the first start chose."""
        if adopted:
            chosen = msg.FIRST_START_CHOSE.format(choices=msg.FIRST_START_SEPARATOR.join(adopted))
            call_from_thread(self, self.notify, chosen, timeout=_FALLBACK_TOAST_TIMEOUT_S)

    def _warn_with_toast(self, notice: str) -> None:
        """Log *notice* at WARNING and toast it from the worker thread."""
        log.warning(full_text(notice))
        call_from_thread(
            self, self.notify, notice, severity="warning", timeout=_FALLBACK_TOAST_TIMEOUT_S
        )

    def _refresh_title(self) -> None:
        """Re-derive the window title after canonicalization may have swapped the ref."""
        self.title = msg.app_title(cfg.chat_model)

    def _fan_out_provider_availability(self, payload: tuple[str, object]) -> None:
        """Republish on provider_availability_changed_signal when an API key changes."""
        from lilbee.core.config.keys import PROVIDER_API_KEYS

        key, value = payload
        if key in PROVIDER_API_KEYS:
            self.provider_availability_changed_signal.publish((key, value))

    def action_cycle_theme(self) -> None:
        self._theme_index = (self._theme_index + 1) % len(DARK_THEMES)
        name = DARK_THEMES[self._theme_index]
        if self._apply_and_persist_theme(name):
            self.notify(msg.THEME_SET.format(name=name))

    def action_toggle_lilbee_path(self) -> None:
        """Flip the status-bar pill between the friendly name and the data-root path."""
        self.set_setting("show_lilbee_path", not cfg.show_lilbee_path)

    def set_theme(self, name: str) -> None:
        """Set theme by name (used by /theme command). Persists across sessions."""
        if name in self.available_themes:
            self._apply_and_persist_theme(name)
            self._sync_theme_index_to_current()

    def _apply_and_persist_theme(self, name: str) -> bool:
        """Apply *name* live and write it to config.toml. Returns whether the write worked.

        The theme stays applied for this session when the write fails; the error toast says
        it was not saved.
        """

        self.theme = name
        try:
            apply_settings_update({"theme": name}, caller=SettingCaller.HOST)
        except OSError as exc:
            self.notify(config_write_failure_message(exc), severity="error")
            return False
        return True

    def _reject_if_downloading(self, value: object) -> bool:
        """Toast and return True if *value* is a model ref still downloading, so a
        half-pulled file can't land in a model slot."""
        if not isinstance(value, str):
            return False
        downloading = self.task_bar.downloading_label_for(value)
        if downloading is None:
            return False
        self.notify(msg.MODEL_BEING_DOWNLOADED.format(name=downloading), severity="warning")
        return True

    def set_active_model(self, key: str, value: str) -> SettingsUpdateResult | None:
        """Persist an active model ref through the shared write boundary.

        Refs whose download is still queued or active are refused before the
        boundary runs, so a half-pulled file cannot land in a model slot.
        Returns the boundary's result, or None when the write is refused.
        """
        if self._reject_if_downloading(value):
            return None
        try:
            result = apply_settings_update({key: value}, caller=SettingCaller.HOST)
        except FileLockUnavailableError as exc:
            self.notify(config_write_failure_message(exc), severity="error")
            return None
        # RuntimeError: a store error
        except (ValueError, OSError, RuntimeError, ConfigReadError) as exc:
            self.notify(msg.MODEL_ASSIGN_REJECTED.format(error=exc), severity="error")
            return None
        self.ref_writes[key] += 1
        self.notify_warnings(result.warnings)
        self.publish_settings([key])
        return result

    def notify_warnings(self, warnings: Sequence[str]) -> None:
        """Toast each warning a settings update, reset or discard reports."""
        for warning in warnings:
            self.notify(warning, severity="warning")

    def set_setting(self, key: str, value: object, *, ask_rebuild: bool = True) -> bool:
        """Apply a writable / model-role setting through the boundary, then fan out to the UI.

        Returns whether the value was saved. A failed config write (a read-only file, a full
        disk, a config lock that cannot be taken) toasts here, once, with the text the CLI,
        HTTP and MCP surfaces show, and returns False so the caller does not record the value
        as saved. With *ask_rebuild* False the caller asks about a rebuild itself; the wiki
        wipe question still comes.

        Raises ``ValueError`` for keys outside ``WRITABLE_CONFIG_FIELDS | MODEL_ROLE_FIELDS``
        or values rejected by pydantic validation. Callers either catch and toast or let it
        propagate.
        """
        # A model-role ref still downloading must not land in a slot (parity with
        # set_active_model); toast and skip rather than half-pull.
        if key in MODEL_ROLE_FIELDS and self._reject_if_downloading(value):
            return False
        try:
            result = apply_settings_update({key: value}, caller=SettingCaller.HOST)
        except OSError as exc:
            self.notify(config_write_failure_message(exc), severity="error")
            return False
        except ConfigReadError as exc:
            self.notify(str(exc), severity="error")
            return False
        self.notify_warnings(result.warnings)
        if key in MODEL_ROLE_FIELDS:
            self.ref_writes[key] += 1
            self.model_picks.set_at_once(key)
        self.publish_settings([key])
        if ask_rebuild and result.reindex_required:
            self.offer_rebuild(msg.SETTINGS_REINDEX_MESSAGE, [key])
        elif key == "wiki" and cfg.wiki is False:
            self._offer_wiki_wipe()
        return True

    def reset_and_publish(self, keys: list[str], *, skip_unresettable: bool = False) -> list[str]:
        """Reset *keys* through the boundary, fan each out to the UI, and return the reset keys.

        Raises ``ValueError`` or ``OSError`` from the boundary; nothing changes on either.
        A reset that turns the wiki off offers the wipe. It never offers a rebuild: the
        Settings screen asks once when the user leaves.
        """
        wiki_was_on = cfg.wiki
        result = reset_settings(
            keys, skip_unresettable=skip_unresettable, caller=SettingCaller.HOST
        )
        self.notify_warnings(result.warnings)
        self.publish_settings(result.updated)
        if wiki_was_on and cfg.wiki is False:
            self._offer_wiki_wipe()
        return result.updated

    def adopt_external_settings(self) -> bool:
        """Take into cfg what another process changed in config.toml, and tell subscribers.

        Returns whether the file changed since the last check, so a caller can reload
        state that lives outside cfg, such as the profile name. An editor the user is
        typing in keeps its text; saving it writes that value over the other process's.
        A build that another process installed or removed is published as an engine change.
        """
        changed, result = self._config_follower.check()
        if result is not None:
            self._show_taken_settings(result)
        # Before the first stamp there is nothing to compare: the scan that mount
        # started sees the folders as they are when it runs.
        if self.engines_stamp is not None:
            self.check_engines()
        self._recheck_a_skipped_file()
        return changed

    def check_engines(self, *, publish: bool = False) -> None:
        """Stamp the build folders in a thread, and publish an engine change when it moved.

        *publish* says that the caller changed the engines itself, so the change is
        published after the scan even when the stamp did not move. A newer check cancels
        an older one that has not ended; a publish it asked for stays pending.
        """
        self._engines_publish_pending = self._engines_publish_pending or publish
        self._stamp_engines()

    @work(thread=True, group="engines-stamp", exclusive=True, exit_on_error=False)
    def _stamp_engines(self) -> None:
        worker = get_current_worker()
        stamp = engine_service.build_folders_stamp()
        call_from_thread(self, self._take_engines_stamp, worker, stamp)

    def _take_engines_stamp(self, worker: Worker[None], stamp: engine_service.BuildStamp) -> None:
        """Keep *stamp* from the newest check, and publish when it moved or a publish waits.

        The first stamp is the baseline only, unless a publish waits for it. Each publish
        follows the scan that sets the new baseline, so no change falls between them.
        """
        if worker.is_cancelled:
            return
        moved = self.engines_stamp is not None and stamp != self.engines_stamp
        self.engines_stamp = stamp
        if moved or self._engines_publish_pending:
            self._engines_publish_pending = False
            announce_engines_changed(self)

    def _recheck_a_skipped_file(self) -> None:
        """Check once more after the quiet window when the check skipped a young in-place write.

        The TUI checks only on events, so without this a whole save made just before an
        event stays unseen until the next event. Every event reader calls
        ``adopt_external_settings``, so this is the one place that makes a skipped check
        always retried.
        """
        delay = self._config_follower.recheck_delay_s()
        if delay > 0 and self._settle_recheck is None:
            self._settle_recheck = self.set_timer(delay, self._take_after_the_quiet_window)

    def _take_after_the_quiet_window(self) -> None:
        from lilbee.cli.tui.screens.settings import SettingsScreen

        self._settle_recheck = None
        changed = self.adopt_external_settings()
        if changed and isinstance(self.screen, SettingsScreen):
            self.screen.reload_profile()

    def _show_taken_settings_from_thread(self, result: SettingsUpdateResult) -> None:
        """Show what the engine's retry took; the settings already landed on cfg in its thread."""
        call_from_thread(self, self._show_taken_settings, result)

    def _show_taken_settings(self, result: SettingsUpdateResult) -> None:
        self.notify_warnings(result.warnings)
        # Another process that sets a role does so for the user, so it is a pick.
        for key in MODEL_ROLE_FIELDS.intersection(result.updated):
            self.model_picks.set_at_once(key)
        self.publish_settings(result.updated)

    def on_app_focus(self) -> None:
        """The terminal came back to the front: another shell may have changed config.toml."""
        self.adopt_external_settings()

    def publish_settings(self, keys: Iterable[str]) -> None:
        """Apply a changed theme and tell subscribers each of *keys* now holds its cfg value."""
        for key in keys:
            normalized = getattr(cfg, key)
            if (
                key == "theme"
                and isinstance(normalized, str)
                and normalized in self.available_themes
            ):
                self.theme = normalized
                self._sync_theme_index_to_current()
            self.settings_changed_signal.publish((key, normalized))

    def _offer_wiki_wipe(self) -> None:
        """Ask whether to delete what the wiki generated, now that it is off.

        Lives on the setter rather than on the settings screen so every route
        that turns the wiki off (the settings editor, ``/set``) makes the same
        offer. Disabling stops new pages being written but removes nothing, so
        without this the pages stay on disk and their rows stay in the store.
        """
        from lilbee.cli.tui.messages import WIKI_WIPE_DISABLED_MESSAGE, WIKI_WIPE_DISABLED_TITLE
        from lilbee.cli.tui.screens.wiki import confirm_wiki_wipe

        confirm_wiki_wipe(
            self,
            title=WIKI_WIPE_DISABLED_TITLE,
            message=WIKI_WIPE_DISABLED_MESSAGE,
            notify_when_empty=False,
        )

    def _sync_theme_index_to_current(self) -> None:
        """Align cycle index with the active theme."""
        try:
            self._theme_index = DARK_THEMES.index(self.theme)
        except ValueError:
            self._theme_index = 0

    async def on_unmount(self) -> None:
        """Wait for the task-bar workers to return before the app is gone.

        A worker past its task has left the worker map, so ``stop_all`` does not join it, and
        a worker inside its task may be about to leave. The wait keeps this loop running, so
        each worker's calls into the app complete and its thread returns.
        """
        report_library_upgrade(None)
        await self.task_bar.wait_for_exit()

    async def action_quit(self) -> None:
        """Context-aware Ctrl+C: cancel the foreground operation, else quit.

        Only operations the user is actively watching (an in-flight chat
        stream) get the cancel-first treatment; a background task like an
        engine warm or a sync never swallows a quit.
        """
        from lilbee.cli.tui.screens.chat import ChatScreen

        screen = self.screen
        if isinstance(screen, ChatScreen) and screen.streaming and not screen.stopping:
            screen.action_cancel_stream()
            self.notify(msg.APP_QUIT_AGAIN_HINT)
            return
        # A quit asks nothing: a rebuild the Settings edits need is named in the terminal.
        settings = self.settings_screen()
        self.exit(message=settings.leave() if settings is not None else None)

    def _view_is_refused(self, view_name: str) -> bool:
        """True when *view_name* cannot be entered at all, having said why."""
        if view_name == msg.SESSIONS_VIEW and not cfg.sessions_enabled:
            # The tab stays visible so the feature is discoverable, but opening it
            # while off shows why rather than an empty list.
            self.notify_sessions_disabled()
            return True
        if view_name != msg.DEFAULT_VIEW and get_views().get(view_name) is None:
            self.notify(msg.VIEW_UNKNOWN.format(view=view_name), severity="warning")
            return True
        return False

    def _chat_is_loading(self) -> bool:
        """True while the startup gate waits for chat, the view every other one returns to."""
        from lilbee.cli.tui.screens.startup_gate import StartupGate

        return not self.is_screen_installed(_CHAT_SCREEN_NAME) and any(
            isinstance(screen, StartupGate) for screen in self.screen_stack
        )

    def switch_view(self, view_name: str) -> None:
        """Switch to a named view, installing each screen at most once.

        Guards against concurrent switches via ``self._switching`` so rapid
        keypresses can't corrupt the screen stack. A command that arrives during
        a switch or while chat loads waits in one slot, and the last one runs
        when the switch ends. ``active_view`` is updated after the switch
        completes. A screen pushed over the current view (the catalog a model
        field opens, a dialog) is popped first, so the switch replaces the view
        itself and no view stays on the stack under another.
        """
        if self._switching or self._chat_is_loading():
            self._pending_view = view_name
            return
        if self._view_is_refused(view_name):
            return
        self._switching = True
        if view_name != self.active_view:
            self._previous_view = self.active_view

        pops = self._pop_to_view()
        awaitable: AwaitComplete | None = None
        if view_name == msg.DEFAULT_VIEW:
            from lilbee.cli.tui.screens.chat import ChatScreen

            if not isinstance(self.screen, ChatScreen):
                awaitable = self.switch_screen(_CHAT_SCREEN_NAME)
            # Already on Chat, just update state below.
        else:
            screen_name = _view_screen_name(view_name)
            if screen_name not in self._installed_screen_names:
                self.install_screen(get_views()[view_name](), name=screen_name)
                self._installed_screen_names.add(screen_name)
            awaitable = self.switch_screen(screen_name)

        self.active_view = view_name
        # ViewTabs.on_mount captured active_view before this runs, so the
        # highlight would lag by one step without this push.
        with contextlib.suppress(NoMatches):
            self.screen.query_one(ViewTabs).active_view = view_name

        async def _release() -> None:
            # switch_screen updates the stack synchronously but finishes mounting
            # in a deferred AwaitComplete. Releasing the guard on the next tick
            # (the old call_later) let a rapid second nav re-enter switch_screen
            # mid-transition and pop an empty result-callback stack (a Textual
            # IndexError). Awaiting the transition first keeps the guard up for
            # the whole switch; call_next is flushed by the same event loop, so a
            # single completed switch still releases promptly.
            for pop in pops:
                await pop
            if awaitable is not None:
                await awaitable
            self._switching = False
            self._run_pending_view()

        self.call_next(_release)

    def _run_pending_view(self) -> None:
        """Run the view command that waited for a switch or for chat to load."""
        view_name, self._pending_view = self._pending_view, None
        if view_name is not None:
            self.switch_view(view_name)

    def _pop_to_view(self) -> list[AwaitComplete]:
        """Pop each screen pushed over the current view; views are the installed screens.

        The view sits right above Textual's default screen, so the walk stops there
        (the startup gate, not installed, holds that place until Chat replaces it).
        """
        pops: list[AwaitComplete] = []
        while len(self.screen_stack) > _VIEW_DEPTH and not self.is_screen_installed(self.screen):
            pops.append(self.pop_screen())
        return pops

    def action_push_help(self) -> None:
        if self.screen.query("HelpPanel"):
            self.action_hide_help_panel()
        else:
            self.action_show_help_panel()

    @on(Markdown.TableOfContentsUpdated, "#widget-help")
    def _trim_help_margin(self, event: Markdown.TableOfContentsUpdated) -> None:
        """Keep the help box free of a blank row under its last block."""
        # A :last-child style rule restyles every Markdown block on screen after each mount.
        blocks = event.markdown.query_children(MarkdownBlock)
        if blocks:
            blocks.last().styles.margin = 0

    def action_command_palette(self) -> None:
        """Ctrl+P: cycle the chat dropdown if visible, else open the palette."""
        from lilbee.cli.tui.screens.chat import ChatScreen
        from lilbee.cli.tui.widgets.autocomplete import CompletionOverlay

        screen = self.screen
        if isinstance(screen, ChatScreen):
            try:
                overlay = screen.query_one("#completion-overlay", CompletionOverlay)
            except NoMatches:
                overlay = None
            if overlay is not None and overlay.is_visible:
                screen.action_complete_prev()
                return
        # Textual's own action hard-codes its CommandPalette; the subclass carries
        # lilbee's search icon. isinstance rather than CommandPalette.is_open,
        # which is typed for App[object] and so rejects lilbee's own app type.
        if self.use_command_palette and not isinstance(self.screen, CommandPalette):
            self.push_screen(LilbeeCommandPalette(id="--command-palette"))

    def action_dismiss_help_if_open(self) -> None:
        """Esc dismisses the HelpPanel when it is open; otherwise no-op.

        Without this, focus inside the panel could prevent ``?`` from
        toggling it back off and the user had no key to escape with.
        Bubble the Escape so screens can still receive it when no panel
        is mounted.
        """
        from textual.actions import SkipAction

        if self.screen.query("HelpPanel"):
            self.action_hide_help_panel()
            return
        raise SkipAction()

    def on_resize(self) -> None:
        self.refresh_bindings()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Hide the letter view-keys from the footer while a text input is focused.

        ``t`` is not a priority binding, so a focused ``Input`` / ``TextArea``
        (the chat prompt in INSERT mode, a catalog/settings search box) eats
        it as a literal character. Showing ``t Tasks`` there would lie.
        """
        # isinstance: a focused Input/TextArea consumes printable keys before
        # screen/app bindings see them (verified empirically: this holds for
        # priority bindings too), so `t`/`m` type literals there and the guard
        # exists purely to keep the footer honest.
        # run_sync (S) is a priority binding. Live at the gate, it swaps chat in
        # under the gate, which then skips its handover. A key typed at the gate
        # is kept for the prompt before any binding sees it, so this guard stops
        # the other ways to run the action there.
        if (
            (action in _GATE_BLOCKED_ACTIONS and self._gate_is_showing())
            or (
                action in ("open_tasks", "open_catalog", "open_chat")
                and isinstance(self.focused, (Input, TextArea))
            )
            or (action in _DIALOG_BLOCKED_ACTIONS and self.screen.is_modal)
        ):
            return False
        if action == "jump_view" and len(parameters) > 1:
            return self.size.width >= _JUMP_HINT_MIN_WIDTH
        # Nothing to jump to when Chat is already the active view. While chat loads
        # no view opens.
        if (action == "open_chat" and self.active_view == msg.DEFAULT_VIEW) or (
            action in ("nav_prev", "nav_next") and self._chat_is_loading()
        ):
            return False
        # False, not None: Textual drops a False binding from the row entirely
        # and renders a None one greyed but present. With sessions off there is
        # nothing to toggle, so the key should not take a footer cell at all.
        if action == "toggle_sessions" and not cfg.sessions_enabled:
            return False
        # Drop each drawer toggle only where pressing it would do nothing, which
        # is the view that already shows the same panel full-screen. An OPEN
        # DRAWER is not that case: the key closes it, and the drawer contains the
        # very widget these predicates look for, so testing the panel alone
        # disabled the key that closes the drawer.
        if (action == "toggle_fleet" and self._toggle_fleet_is_noop()) or (
            action == "toggle_sessions" and self._toggle_sessions_is_noop()
        ):
            return False
        return super().check_action(action, parameters)

    def _gate_is_showing(self) -> bool:
        """True while the startup gate is the screen on top."""
        from lilbee.cli.tui.screens.startup_gate import StartupGate

        return isinstance(self.screen, StartupGate)

    def go_back(self) -> None:
        """Return to the view the user came from (Chat when there is none).

        A switch in flight has already moved the view the user came from, so a
        second back would return to the view the first one left.
        """
        if self._switching:
            return
        self.switch_view(self._previous_view or msg.DEFAULT_VIEW)

    def action_open_tasks(self) -> None:
        """Jump to the Task Center screen (t key)."""
        self.switch_view(msg.TASKS_VIEW)

    def action_open_catalog(self) -> None:
        """Jump to the model catalog (m key)."""
        self.switch_view(msg.CATALOG_VIEW)

    def action_open_chat(self) -> None:
        """Jump to Chat (c key), the counterpart to t / m for the busiest view."""
        self.switch_view(msg.DEFAULT_VIEW)

    def start_fleet_change(self, change: Callable[[], None]) -> None:
        """Run *change* in a thread; it ends the change through :meth:`end_fleet_change`."""
        self.fleet_changing = True
        self.run_worker(change, thread=True, exit_on_error=False, group="fleet_change")

    def end_fleet_change(self, view: PlacementView | None, error: str | None) -> None:
        """Free what the change held, and say why it failed."""
        self.fleet_change_view = view
        self.fleet_changing = False
        if error is not None:
            self.notify(error, severity="error")

    def _shows_placement_full_screen(self) -> bool:
        """True when the current screen hosts a FleetBody directly, not via the drawer.

        FleetScreen composes its FleetBody as a direct child, the same shape
        FleetDrawer uses one level deeper; callers rule the drawer out first
        (:meth:`_toggle_fleet_is_noop`), so a direct-child FleetBody here is
        never the drawer's.
        """
        from lilbee.cli.tui.widgets.fleet_body import FleetBody

        return first_direct_child(self.screen, FleetBody) is not None

    def _shows_sessions_full_screen(self) -> bool:
        """True when the current screen hosts a SessionListPanel directly, not via the drawer.

        See :meth:`_shows_placement_full_screen`.
        """
        from lilbee.cli.tui.widgets.session_list import SessionListPanel

        return first_direct_child(self.screen, SessionListPanel) is not None

    def _toggle_fleet_is_noop(self) -> bool:
        """True when ctrl+g would do nothing, mirroring the action's own order.

        The action closes an open drawer first and only then treats a
        full-screen placement editor as a reason to stop, so a drawer that can
        be closed is never a no-op.
        """
        from lilbee.cli.tui.widgets.fleet_drawer import FleetDrawer

        if first_direct_child(self.screen, FleetDrawer) is not None:
            return False
        return self._shows_placement_full_screen()

    def _toggle_sessions_is_noop(self) -> bool:
        """True when ctrl+o would do nothing. See :meth:`_toggle_fleet_is_noop`."""
        from lilbee.cli.tui.widgets.sessions_drawer import SessionsDrawer

        if first_direct_child(self.screen, SessionsDrawer) is not None:
            return False
        return self._shows_sessions_full_screen()

    def action_toggle_fleet(self) -> None:
        """Toggle the Fleet drawer (ctrl+g): dock placement beside the current
        screen, or close it if already open. No-op on the Fleet tab, which
        already shows the full placement editor."""
        from lilbee.cli.tui.widgets.fleet_drawer import FleetDrawer

        drawer = first_direct_child(self.screen, FleetDrawer)
        if drawer is not None:
            drawer.remove()
            return
        if self._shows_placement_full_screen():
            return
        self.screen.mount(FleetDrawer())

    def notify_sessions_disabled(self) -> None:
        """Show the modal explaining sessions are off. Every session entry point
        (ctrl+o, the Sessions tab, /sessions, /fork) routes here when disabled."""
        from lilbee.cli.tui.widgets.notice_dialog import NoticeDialog

        # Guard against stacking a second copy if the entry point is hit twice.
        if isinstance(self.screen, NoticeDialog):
            return
        self.push_screen(NoticeDialog(msg.SESSIONS_DISABLED_TITLE, msg.SESSIONS_DISABLED_MESSAGE))

    async def action_toggle_sessions(self) -> None:
        """Toggle the Sessions drawer (ctrl+o), or close it if open. No-op on the
        Sessions tab, which already shows the full list. Shows a notice when
        sessions are turned off. Awaits the mount, so the drawer holds focus
        before the next key is routed."""
        if not cfg.sessions_enabled:
            self.notify_sessions_disabled()
            return
        from lilbee.cli.tui.widgets.sessions_drawer import SessionsDrawer

        drawer = first_direct_child(self.screen, SessionsDrawer)
        if drawer is not None:
            drawer.remove()
            return
        if self._shows_sessions_full_screen():
            return
        await self.screen.mount(SessionsDrawer())

    def resume_session(self, session_id: str) -> None:
        """Load a saved session into chat and switch to the chat view."""
        chat = self.chat_screen()
        if chat is None:
            return
        session = chat.resume_session(session_id)
        self.switch_view(msg.DEFAULT_VIEW)
        # After the switch, which pops a dialog pushed over the view.
        chat.offer_session_engine(session)

    def new_chat(self) -> None:
        """Start a fresh conversation and switch to the chat view."""
        chat = self.chat_screen()
        if chat is None:
            return
        chat.start_new_conversation()
        self.switch_view(msg.DEFAULT_VIEW)

    def current_session_id(self) -> str | None:
        """The id of the conversation the chat screen is currently persisting to."""
        chat = self.chat_screen()
        return chat.session_id if chat is not None else None

    def action_global_slash_to_chat(self) -> None:
        """Route a slash typed on a non-slash-bound screen back to Chat's prompt.

        Lets the user type ``/setup`` from Settings/Tasks/etc. without
        the next character (``s``, ``t``, ...) hitting a global single-key
        binding before the slash command can compose.
        """
        from lilbee.cli.tui.screens.chat import ChatScreen

        if not isinstance(self.screen, ChatScreen):
            self.switch_view(msg.DEFAULT_VIEW)
        # Defer the prompt focus until after switch_view's call_later
        # _finish has updated active_view, so the chat input is mounted
        # and ready when we prefill it.
        self.call_later(self._prefill_chat_command)

    def _prefill_chat_command(self) -> None:
        """Focus the chat input and seed it with a leading slash."""
        from lilbee.cli.tui.screens.chat import ChatScreen

        if isinstance(self.screen, ChatScreen):
            self.screen.action_focus_commands()

    def chat_screen(self) -> ChatScreen | None:
        """The installed chat screen, or None before the startup gate installs it."""
        from lilbee.cli.tui.screens.chat import ChatScreen

        try:
            return cast("ChatScreen", self.get_screen(_CHAT_SCREEN_NAME, ChatScreen))
        except KeyError:
            return None

    def action_run_sync(self, retry_skipped: bool = False) -> None:
        """Trigger an explicit document sync from any screen (S key).

        With *retry_skipped*, the sync also retries failed files and reads
        partly read files again.

        The TaskBar hint is rendered globally, so the trigger must work
        everywhere. Routes to the registered ChatScreen which owns the
        ``run_sync`` orchestration; switches to the Chat view first if
        not already there so the user can watch progress.
        """
        from lilbee.cli.tui.screens.chat import ChatScreen

        if isinstance(self.screen, ChatScreen):
            self.screen.run_sync(retry_skipped=retry_skipped)
            return
        chat = self.chat_screen()
        if chat is None:
            return

        # switch_view drops the request outright while its re-entrancy guard is
        # held (an earlier switch still in flight), so the retry must re-attempt
        # the switch itself, not just wait for one that may never have started.
        def _start(attempts: int = 600) -> None:
            if not self.screen_stack:
                return  # the app is tearing down; nothing left to sync
            if isinstance(self.screen, ChatScreen):
                chat.run_sync(retry_skipped=retry_skipped)
                return
            if attempts > 0:
                self.switch_view(msg.DEFAULT_VIEW)
                self.set_timer(0.05, lambda: _start(attempts - 1))

        self.call_later(_start)

    def open_profile_tab(self) -> None:
        """Switch to Settings with the Profile tab active and its dropdown focused."""
        from lilbee.cli.tui.screens.settings import SettingsScreen

        self.switch_view("Settings")
        screen = self.screen
        # switch_view drops the request while an earlier switch is still settling
        if isinstance(screen, SettingsScreen):
            screen.request_profile_tab()

    def open_engines_tab(self) -> None:
        """Switch to the place in the app where the engines are."""
        from lilbee.cli.tui.screens.settings import SettingsScreen

        self.switch_view("Settings")
        screen = self.screen
        # switch_view drops the request while an earlier switch is still settling
        if isinstance(screen, SettingsScreen):
            screen.request_engines_tab()

    def start_analyze(self) -> None:
        """Queue analyze of the indexed documents; its report opens when it finishes."""
        start_analysis(self, None)

    def start_rebuild(self) -> None:
        """Queue a full reindex on the chat screen's task bar without leaving this view."""
        chat = self.chat_screen()
        if chat is None:
            return
        chat.run_sync(force_rebuild=True)
        # The rebuild builds the index with every value now in force.
        self.rebuild_answered(None)

    def rebuild_answered(self, keys: Iterable[str] | None) -> None:
        """Count the values in force of *keys*, or of all when None, as asked about.

        Leaving Settings then asks only about the other index values the visit changed.
        """
        settings = self.settings_screen()
        if settings is not None:
            settings.take_index_values(keys)

    def settings_screen(self) -> SettingsScreen | None:
        """The Settings screen when it is on the screen stack, under any dialog."""
        from lilbee.cli.tui.screens.settings import SettingsScreen

        return next((s for s in self.screen_stack if isinstance(s, SettingsScreen)), None)

    def offer_rebuild(self, message: str, keys: Iterable[str] = ()) -> None:
        """Ask whether to rebuild the index for *keys*, saying why in *message*; yes starts it."""

        def _answered(rebuild: bool | None) -> None:
            if rebuild:
                self.start_rebuild()
            else:
                self.rebuild_answered(keys)

        dialog = ConfirmDialog(msg.CMD_REBUILD_CONFIRM_TITLE, msg.in_app(message))
        self.push_screen(dialog, _answered)

    def action_nav_prev(self) -> None:
        """Navigate to previous view ([ key)."""
        self._step_view(-1)

    def action_jump_view(self, number: int, hint: bool = False) -> None:
        """Open the view whose tab shows *number*; *hint* marks the footer's binding."""
        views = msg.get_nav_views()
        if number > len(views):
            return
        self.switch_view(views[number - 1])

    def action_nav_next(self) -> None:
        """Navigate to next view (] key)."""
        self._step_view(1)

    def _step_view(self, step: int) -> None:
        """Switch `step` views along, counted from the view that waits to open."""
        view_names = msg.get_nav_views()
        current = self._pending_view if self._pending_view in view_names else self.active_view
        self.switch_view(view_names[(view_names.index(current) + step) % len(view_names)])


def apply_active_model(host_app: App[Any], key: str, value: str) -> SettingsUpdateResult | None:
    """Route model writes through LilbeeApp.set_active_model."""
    return cast(LilbeeApp, host_app).set_active_model(key, value)


def with_listed_ref(
    host_app: App[Any], key: str, value: object, then: Callable[[Any], object]
) -> None:
    """Call *then* with *value* as its server lists it; a server is asked off the event loop.

    A later write of *key* drops the answer of an earlier question.
    """
    if not asks_a_server(key, value):
        then(value)
        return
    app = cast(LilbeeApp, host_app)
    app.ref_writes[key] += 1
    turn = app.ref_writes[key]

    def deliver(listed: str) -> None:
        if app.ref_writes[key] == turn:
            then(listed)

    def ask() -> None:
        try:
            listed = listed_model_refs({key: value})[key]
        except (ValueError, OSError, RuntimeError, ConfigReadError) as exc:
            text = msg.MODEL_ASSIGN_REJECTED.format(error=exc)
            call_from_thread(app, partial(app.notify, text, severity="error"))
            return
        call_from_thread(app, deliver, listed)

    app.run_worker(ask, thread=True, exit_on_error=False)


def apply_setting(host_app: App[Any], key: str, value: object) -> bool:
    """Route non-model settings writes through LilbeeApp.set_setting; True when saved."""
    return cast(LilbeeApp, host_app).set_setting(key, value)
