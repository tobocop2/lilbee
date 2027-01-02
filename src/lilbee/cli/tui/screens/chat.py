"""Chat screen: scrollable message log with streaming markdown responses."""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import functools
import heapq
import logging
import os
import shlex
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import ValidationError
from rich.rule import Rule
from textual import events, getters, on, work
from textual.actions import SkipAction
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches
from textual.dom import DOMNode
from textual.message import Message
from textual.reactive import reactive
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Footer, Markdown, Select, Static

# Cancellation check for @work(thread=True) workers. Import at module level
# since it's used in multiple methods.
from textual.worker import NoActiveWorker
from textual.worker import get_current_worker as _get_worker

from lilbee._hub_load import hub_load
from lilbee.app import engine_service, placement
from lilbee.app.analyze import hide_tip
from lilbee.app.ingest import (
    SYNC_REFUSALS,
    AddRollback,
    RegisterResult,
    forget_unfinished_on_cancel,
    held_failures,
    iter_removable_names,
    leave_as_cancel,
    removable_among,
    removable_names,
    remove_documents_durably,
    temporary_ocr_config,
)
from lilbee.app.models import remove_model_data
from lilbee.app.services import get_services, peek_services, reset_store
from lilbee.app.session_export import write_session_markdown
from lilbee.app.session_sources import message_sources
from lilbee.app.settings import list_setting_value
from lilbee.app.settings_map import SETTINGS_MAP, SettingDef
from lilbee.app.themes import DARK_THEMES
from lilbee.app.version import get_version
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp, TypeAheadKey, apply_active_model, with_listed_ref
from lilbee.cli.tui.command_registry import (
    ANALYZE_OFF_ARG,
    ANALYZE_REPORT_ARG,
    runs_while_streaming,
)
from lilbee.cli.tui.log_routing import tui_log_path
from lilbee.cli.tui.screens.analyze_report import open_report, start_analysis
from lilbee.cli.tui.screens.chat_helpers import (
    LINK_REFUSAL_NOTICES,
    add_indexed_anything,
    build_add_progress_callback,
    build_import_progress_callback,
    build_sync_progress_callback,
    close_stream,
    open_local_file,
    remember_from_input,
    report_ingest,
    unregister_added_roots,
)
from lilbee.cli.tui.screens.profile_dialogs import run_profile_op, start_profile_switch
from lilbee.cli.tui.secret_lines import carries_secret
from lilbee.cli.tui.thread_safe import call_from_thread, post_from_thread
from lilbee.cli.tui.widgets.arg_hint import ArgHintLine
from lilbee.cli.tui.widgets.autocomplete import (
    OCR_OPTION_COMMANDS,
    PATH_ARG_COMMANDS,
    CompletionOverlay,
    get_completions,
    list_model_options,
    longest_common_prefix,
    model_completions,
    path_completion_prefix,
    reads_a_folder,
    reads_models,
    split_ocr_options,
)
from lilbee.cli.tui.widgets.chat_input import ChatInput
from lilbee.cli.tui.widgets.context_chip import QUIET_BELOW, ContextChip
from lilbee.cli.tui.widgets.drawer import drawer_holding, first_direct_child
from lilbee.cli.tui.widgets.fleet_body import FleetBody
from lilbee.cli.tui.widgets.fleet_drawer import FleetDrawer
from lilbee.cli.tui.widgets.fork_picker import ForkPicker, fork_points
from lilbee.cli.tui.widgets.help_hint import HelpHint
from lilbee.cli.tui.widgets.message import AssistantMessage, UserMessage
from lilbee.cli.tui.widgets.model_bar import ChatModeToggle, ModelBar
from lilbee.cli.tui.widgets.model_pick import apply_model_pick, offer_missing_engine
from lilbee.cli.tui.widgets.slash_command_catalog import SlashCommandCatalog
from lilbee.cli.tui.widgets.status_bar import ViewTabs
from lilbee.cli.tui.widgets.task_bar import TaskBar
from lilbee.cli.tui.widgets.task_bar_controller import ProgressReporter
from lilbee.core.client_text import full_text
from lilbee.core.config import cfg, validate_ocr_options
from lilbee.core.config.enums import ChatMode, CrawlRenderMode, OcrMode, SettingCaller
from lilbee.core.config.model import CLEARABLE_MODEL_FIELDS
from lilbee.core.text import strip_control_characters
from lilbee.crawler import (
    crawler_available,
    crawler_unavailable_message,
    is_url,
    require_valid_crawl_url,
)
from lilbee.crawler.events import BROWSER_SETUP_COMPONENT
from lilbee.crawler.models import NO_LOGIN, CrawlLogin, crawl_limit_error
from lilbee.crawler.stored_login import crawl_login
from lilbee.crawler.url_filter import without_userinfo
from lilbee.data.ingest.errors import NoEmbeddingModelError
from lilbee.data.store import (
    ChunkType,
    EmbeddingEngineChangedError,
    EmbeddingModelMismatchError,
    SearchScope,
    scope_to_chunk_type,
)
from lilbee.providers.added_servers import added_server_ref
from lilbee.providers.base import is_header_safe
from lilbee.providers.roles import WorkerRole
from lilbee.providers.server_registry import route_for
from lilbee.providers.warm_progress import ModelAdvice, WarmPhase, WarmProgress
from lilbee.retrieval.embedder import is_model_available
from lilbee.retrieval.query import ChatMessage
from lilbee.retrieval.query.compaction import (
    carried_size,
    compaction_due,
    foldable,
    history_budget,
    overflow,
    prompt_history,
    summary_messages,
)
from lilbee.retrieval.query.formatting import AnswerSources, SourceRef, source_file_urls
from lilbee.retrieval.query.history_window import TextCount, estimate_message_tokens
from lilbee.retrieval.reasoning import RetrievalNotice
from lilbee.runtime import asyncio_loop
from lilbee.runtime.cancellation import CancelSignal, TaskCancelledError
from lilbee.runtime.lock import LibraryRefusedError, ResetRefusedError
from lilbee.runtime.progress import (
    EventType,
    ProgressEvent,
    SetupStartEvent,
)
from lilbee.sessions import (
    MessageRole,
    Session,
    SessionMessage,
    SessionNotFoundError,
    SessionOrigin,
    SessionOwnershipError,
    SessionStore,
    StoredSourceRef,
    TitleSource,
    derive_title,
    message_with_refs,
)

if TYPE_CHECKING:
    from lilbee.app.placement import LowMemoryRole
    from lilbee.catalog.models import DownloadProgress
    from lilbee.cli.tui.engine_commands import EngineCommandResult
    from lilbee.cli.tui.widgets.task_bar_controller import TaskBarController
    from lilbee.data.types import SyncResult
log = logging.getLogger(__name__)

# Coalesce per-token UI updates into ~50 ms windows. Tiny reasoning models can
# emit 100+ tokens/sec; one ``call_from_thread`` per token saturates Textual's
# message queue and makes key events visibly lag.
_STREAM_FLUSH_INTERVAL = 0.05


@dataclass
class _StreamTimings:
    """Last-fired monotonic timestamp for the stream flush."""

    last_flush: float


class _EngineLoad(StrEnum):
    """Where the first engine load of the session stands, as the prompt box shows it."""

    READY = "ready"
    LOADING = "loading"
    FAILED = "failed"


@dataclass
class _Turn:
    """One live question: its stop signal, answer bubble, conversation and session."""

    question: str
    widget: AssistantMessage
    generation: int
    session_id: str | None
    # The scope chip's value when the question was sent, for a session the answer opens.
    scope: str
    stop: threading.Event = field(default_factory=threading.Event)
    answer: str = ""
    # The answer's Sources list, kept out of ``answer``.
    source_refs: list[SourceRef] = field(default_factory=list)


class _TurnEnded(Message):
    """Posted by a turn's worker once its body has ended, whether or not the answer saved."""

    bubble = False

    def __init__(self, turn: _Turn) -> None:
        super().__init__()
        self.turn = turn


# The stream worker's group. Only Textual's teardown cancels it: a turn stops
# through its stop signal, so its body always runs and always ends the turn.
_TURN_WORKER_GROUP = "chat_turn"
_CONTEXT_USAGE_GROUP = "context_usage"
_SYNC_FAILED_TOAST_SECONDS = 8.0
# The hint under a failed load, for each change of model that can help.
_MODEL_HINTS: dict[ModelAdvice | None, str] = {
    ModelAdvice.PICK: msg.ENGINE_FAILED_HINT,
    ModelAdvice.SMALLER: msg.ENGINE_SMALLER_MODEL_HINT,
}
# Names ``/delete`` lists when given no argument; the rest are counted.
_DELETE_LISTED = 50


# ``/crawl`` command flags.
_CRAWL_FLAG_DEPTH = "--depth"
_CRAWL_FLAG_MAX_PAGES = "--max-pages"
_CRAWL_FLAG_INCLUDE_SUBDOMAINS = "--include-subdomains"
_CRAWL_FLAG_RENDER = "--render"

# Name for the thread worker that resets and warms the new chat model off the
# event loop.
_MODEL_SWAP_WORKER = "model_swap_reset"

# The NORMAL / INSERT mode keys (esc, i, a, o, enter). A focused drawer keeps them.
_MODE_ACTIONS = frozenset({"enter_normal_mode", "insert_mode", "insert_or_send"})


def _engine_status_text(snapshot: WarmProgress) -> str:
    """One status line for an engine-load snapshot: byte progress or the phase."""
    if snapshot.phase is WarmPhase.READING_WEIGHTS and snapshot.bytes_total:
        from lilbee.catalog.formatting import display_label_for_ref

        name = display_label_for_ref(snapshot.model_ref) if snapshot.model_ref else ""
        pct = snapshot.bytes_done * 100 // snapshot.bytes_total
        return f"{msg.ENGINE_READING_WEIGHTS.format(name=name)} {pct}%"
    if snapshot.phase is WarmPhase.LOADING_ENGINE:
        return msg.ENGINE_ALMOST_READY
    return msg.ENGINE_WARMING


_SETTING_TYPE_HINTS: dict[type, str] = {int: "a whole number", float: "a number"}


def _served_by_added_server(model_ref: str) -> bool:
    """Whether an added server with the chat role is what *model_ref* names; no request."""
    ref = added_server_ref(model_ref)
    route = None if ref is None else route_for(ref.provider)
    return route is not None and WorkerRole.CHAT in route.roles


def _stream_error_text(exc: Exception) -> str:
    """The note for a failed answer; a severed engine socket names the problem, not the OS error."""
    if isinstance(exc, ConnectionError):
        return msg.STREAM_DISCONNECTED
    return msg.STREAM_ERROR.format(error=exc)


def _set_echo(key: str, parsed: object, *, secret: bool, show_stored: bool) -> object:
    """What /set shows after a write: a bool or list setting shows what it stored."""
    if secret and parsed:
        return msg.MASKED_VALUE
    if not show_stored:
        return parsed
    stored = getattr(cfg, key)
    if stored is None:
        return msg.CMD_SET_AUTO
    return stored if stored != [] else msg.CMD_SET_EMPTY_LIST


def _refusal_text(exc: ValueError | TypeError) -> str:
    """Why a write refused, as one short sentence: a validator's own message, else the text."""
    if isinstance(exc, ValidationError):
        return str(exc.errors()[0]["msg"]).removeprefix("Value error, ")
    return str(exc)


def _setting_type_hint(kind: type) -> str:
    """Human phrase for what a settings value must be."""
    return _SETTING_TYPE_HINTS.get(kind, f"a valid {kind.__name__} value")


def _first_removable_names() -> tuple[list[str], int]:
    """The alphabetically first names ``/delete`` lists, and how many removable names there are.

    The names stream past once and only the page is kept, so memory stays flat.
    """
    total = 0

    def counted() -> Iterator[str]:
        nonlocal total
        for name in iter_removable_names():
            total += 1
            yield name

    return heapq.nsmallest(_DELETE_LISTED, counted()), total


def _closest_source(name: str) -> str | None:
    """The removable name most likely meant by *name*, or None when nothing is close.

    Two name matches are enough to rule out a unique substring, so the store reads two.
    Close-spelling matches stream the names, keeping nothing but the best.
    """
    low = name.lower()
    names = removable_names(get_services().store.source_names(name, limit=2))
    contains = [n for n in names if low in n.lower()]
    if len(contains) == 1:
        return contains[0]
    matches = difflib.get_close_matches(name, iter_removable_names(), n=1, cutoff=0.6)
    return matches[0] if matches else None


def _whole_path(args: str) -> Path:
    """The whole argument as one path, with surrounding quotes removed and ``~`` expanded."""
    return Path(args.strip().strip('"').strip("'")).expanduser()


def _split_ocr_flags(args: str) -> tuple[OcrMode | None, float | None, str]:
    """Take the leading OCR options off *args*; raise ValueError naming a bad one."""
    ocr: OcrMode | None = None
    timeout: float | None = None
    rest = args.strip()
    while rest.startswith("--"):
        flag, _, tail = rest.partition(" ")
        if flag not in ("--ocr", "--ocr-timeout"):
            raise ValueError(msg.CMD_OCR_UNKNOWN_OPTION.format(flag=flag))
        value, _, rest = tail.strip().partition(" ")
        if not value:
            raise ValueError(msg.CMD_OCR_NEEDS_VALUE.format(flag=flag))
        try:
            if flag == "--ocr":
                ocr = validate_ocr_options(value, None)
            else:
                timeout = float(value)
                validate_ocr_options(None, timeout)
        except ValueError as exc:
            raise ValueError(f"{flag} {value}: {exc}") from exc
        rest = rest.strip()
    return ocr, timeout, rest


def _parse_add_paths(args: str) -> list[Path]:
    """Resolve ``/add`` arguments to filesystem paths.

    A single unquoted path may contain spaces and apostrophes (e.g. macOS
    "Star Wars Collector's Edition.pdf"), which shell parsing would split into
    fragments or reject with "No closing quotation". So when the whole argument
    points at an existing file or directory, take it as one path; otherwise fall
    back to shell-style splitting for multiple, optionally quoted, paths.
    """
    whole = _whole_path(args)
    if whole.exists():
        return [whole]
    try:
        # posix=False on Windows keeps backslash path separators literal.
        tokens = shlex.split(args, posix=os.name != "nt")
    except ValueError:
        return [whole]  # unbalanced quote in a literal path; treat as one path
    if os.name == "nt":
        tokens = [t.strip('"').strip("'") for t in tokens]
    return [Path(token).expanduser() for token in tokens]


class ChatWelcome(Static):
    """Empty-state welcome posted into the chat log; removed on first message."""

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(self._body(msg.CHAT_WELCOME_HINT), id=id)
        self._no_model = False
        self._no_embedder = False
        self._library_empty = False

    @staticmethod
    def _body(hint_text: str) -> Content:
        title = Content.styled(msg.CHAT_WELCOME_TITLE, "bold $primary")
        tagline = Content.styled(msg.CHAT_WELCOME_TAGLINE, "$text-muted")
        hint = Content.styled(hint_text, "$text-muted")
        return Content.assemble(title, "\n", tagline, "\n\n", hint)

    def set_no_model(self, no_model: bool) -> None:
        """Take whether a chat model is still to be picked."""
        self._no_model = no_model
        self._paint_next_step()

    def set_no_embedder(self, no_embedder: bool) -> None:
        """Take whether an embedding model is still to be picked."""
        self._no_embedder = no_embedder
        self._paint_next_step()

    def set_library_empty(self, library_empty: bool) -> None:
        """Take whether the library still holds no document."""
        self._library_empty = library_empty
        self._paint_next_step()

    def _paint_next_step(self) -> None:
        """List the steps that are still open, or the plain hint when none is."""
        steps = [
            step
            for step, is_open in (
                (msg.CHAT_STEP_PICK_MODEL, self._no_model),
                (msg.CHAT_STEP_PICK_EMBEDDING, self._no_embedder),
                (msg.CHAT_STEP_ADD_FOLDER, self._library_empty),
            )
            if is_open
        ]
        if not steps:
            self.update(self._body(msg.CHAT_WELCOME_HINT))
            return
        numbered = [f"{n}. {step}" for n, step in enumerate([*steps, msg.CHAT_STEP_ASK], 1)]
        self.update(self._body("\n".join([msg.CHAT_WELCOME_STEPS_HEADING, *numbered])))


class PromptArea(Vertical):
    """Container for chat input that highlights on focus-within."""

    pass


class ChatScreen(Screen[None]):
    """Primary chat interface with streaming LLM responses."""

    # Lilbee always hosts screens on a LilbeeApp (production + LilbeeAppHost
    # in tests), so narrowing the type lets the screen call set_theme /
    # switch_view / task_bar without isinstance dance or # type: ignore.
    app: LilbeeApp  # type: ignore[assignment]

    CSS_PATH = "chat.tcss"
    AUTO_FOCUS = "#chat-input"

    # True from the start of a turn until its worker has ended it, so it also
    # covers a stopped turn whose body is still unwinding.
    streaming: reactive[bool] = reactive(False)
    # True once the live turn was asked to stop; hides the Ctrl+C cancel.
    stopping: reactive[bool] = reactive(False)
    # True while a chat-model swap's fleet reload runs in the background. Gates the
    # submit handler and disables the input so the user can't fire a prompt into a
    # half-loaded fleet; cleared when the swap worker finishes (or fails).
    swapping_model: reactive[bool] = reactive(False)
    # True while a placement apply/clear reloads the fleet (from the Fleet drawer);
    # holds chat submissions so they don't race the reload.
    reloading_placement: reactive[bool] = reactive(False)
    # The first engine load of the session: loading holds prompts (commands still run),
    # failed shows the failure until the next prompt restarts the engine. Never set again
    # after the first load, so an idle unload or a remote model leaves the box alone.
    engine_load: reactive[_EngineLoad] = reactive(_EngineLoad.READY)

    HELP = (
        "# Chat\n\n"
        "Ask questions about your knowledge base.\n\n"
        "Press **Escape** for normal mode (vim keys), "
        "**i**/**a**/**o** to return to insert mode.\n\n"
        "**/** opens the slash-command line and **Tab** completes what you "
        "type there; **F2** lists every command.\n\n"
        "**F6** jumps to the model strip under the prompt, and in normal mode "
        "**h** / **l** or **Left** / **Right** step into it from either end. "
        "**Left** / **Right** walk all six cells (the Chat, Embed, Vision and "
        "Rerank pickers, then the Search and Chat mode pills), **h** / **l** do "
        "the same, **Home** / **End** jump to either end, **Enter** opens or "
        "picks the focused cell, **Escape** goes back."
    )

    _SCROLL_GROUP = Binding.Group("Scroll", compact=True)

    # Hot-path widget refs. ``getters.query_one`` is a typed class-level
    # descriptor that resolves via Textual's indexed DOM lookup on every
    # access. It is O(1) for id selectors, so no cache is needed.
    _chat_input = getters.query_one("#chat-input", ChatInput)
    _chat_log = getters.query_one("#chat-log", VerticalScroll)
    _completion_overlay = getters.query_one("#completion-overlay", CompletionOverlay)
    _arg_hint = getters.query_one("#arg-hint", ArgHintLine)

    BINDINGS: ClassVar[list[BindingType]] = [
        # `/` opens the slash-command line: the one thing this screen is for
        # besides typing, so it keeps a footer cell.
        Binding("slash", "focus_commands", "Commands", show=True),
        # F2 opens the searchable list of every slash command
        # (SlashCommandCatalog) -- not the model catalog, which is `/models`.
        # Help-panel only: `/` already leads there, and the full list is a lookup.
        Binding(
            "f2",
            "show_command_catalog",
            "All commands",
            show=False,
            priority=True,
        ),
        # Hidden: Tab only completes while the slash dropdown is open, and the
        # rest of the time it walks the focus chain, so a permanent
        # "tab Complete" cell overstated it. Named in help beside `/`.
        Binding("tab", "complete", "Complete", show=False, priority=True),
        Binding("ctrl+n", "complete_next", "Next match", show=False, priority=True),
        # Ctrl+P stays bound to the app's command palette by default. The
        # chat screen only intercepts it WHEN the dropdown is visible, via
        # LilbeeApp.action_command_palette overriding to call
        # ChatScreen.action_complete_prev. Action is exposed for direct
        # callers / tests; not bound here so the app-level priority binding
        # for ctrl+p (palette) wins by default.
        Binding("pageup", "scroll_up", "PgUp", show=False, group=_SCROLL_GROUP),
        Binding("pagedown", "scroll_down", "PgDn", show=False, group=_SCROLL_GROUP),
        Binding("ctrl+d", "half_page_down", "^d half PgDn", show=False, group=_SCROLL_GROUP),
        Binding("ctrl+u", "half_page_up", "^u half PgUp", show=False, group=_SCROLL_GROUP),
        Binding("j", "vim_scroll_down", "j down", show=False, group=_SCROLL_GROUP),
        Binding("k", "vim_scroll_up", "k up", show=False, group=_SCROLL_GROUP),
        Binding("g", "vim_scroll_home", "g top", show=False, group=_SCROLL_GROUP),
        Binding("G", "vim_scroll_end", "G bottom", show=False, group=_SCROLL_GROUP),
        # priority=True keeps history navigation fast-path winning over the
        # ChatInput's TextArea cursor_up/_down. Multi-line cursor movement
        # inside the prompt still works via PgUp/PgDn/Home/End.
        Binding("up", "history_prev", "Up", show=False, priority=True),
        Binding("down", "history_next", "Down", show=False, priority=True),
        # Esc always drops back into NORMAL mode so the user can navigate
        # the terminal. Cancel-while-streaming is on Ctrl+C below; the
        # two roles used to share Esc and clobbered each other.
        Binding("escape", "enter_normal_mode", "Normal mode", show=True, priority=True),
        # Ctrl+C cancels the active stream when streaming AND in INSERT
        # mode so the user can interrupt without leaving the input. The
        # screen-level priority binding overrides the App-level Quit;
        # check_action below hides + disables it outside that exact
        # context, so Ctrl+C still quits the app from NORMAL or when
        # nothing is streaming.
        Binding("ctrl+c", "cancel_stream", "Cancel stream", show=True, priority=True),
        Binding("ctrl+r", "toggle_markdown", "Markdown", show=False),
        Binding("s", "cycle_scope", "Scope", show=False),
        Binding("f3", "toggle_chat_mode", "Search/Chat", show=False),
        # A function key, not a letter: the four role pickers are worth
        # reaching mid-sentence, and a focused input consumes printable keys
        # before any binding fires. Tab reaches the bar too, but only from
        # NORMAL mode and only after walking past the log.
        Binding("f6", "focus_model_bar", "Model bar", show=False, priority=True),
        # NORMAL mode walks sideways into the role strip. h / l rather than the
        # whole of hjkl: the transcript owns j / k for scrolling. The NORMAL
        # mode keys that move focus (h, l, i, a, o and Enter) are priority
        # bindings, so focus moves in the key's own step and the keys typed
        # after them follow it.
        Binding("h", "enter_model_strip(-1)", "Prev role", show=False, priority=True),
        Binding("l", "enter_model_strip(1)", "Next role", show=False, priority=True),
        Binding("i", "insert_mode", "Insert", show=False, priority=True),
        Binding("a", "insert_mode", "Insert", show=False, priority=True),
        Binding("o", "insert_mode", "Insert", show=False, priority=True),
        Binding("enter", "insert_or_send", "Insert", show=False, priority=True),
        # The arrows reach here too. The focused transcript is a VerticalScroll
        # and binds Left / Right to horizontal scrolling, but Widget's
        # action_scroll_left raises SkipAction when there is nothing to scroll
        # sideways, which resumes the key lookup and lands it here. A transcript
        # wide enough to scroll keeps its own arrows; h / l are unconditional.
        Binding("left", "enter_model_strip(-1)", "Prev role", show=False),
        Binding("right", "enter_model_strip(1)", "Next role", show=False),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._history: list[ChatMessage] = []
        # Rolling summary of the turns compaction has folded out of _history.
        # Guarded by _history_lock alongside the turns it stands in for.
        self._summary = ""
        self._history_lock = threading.Lock()
        # Which conversation _history holds; bumped under _history_lock whenever
        # it is replaced, so a turn's late fold can tell it no longer applies.
        self._conversation_generation = 0
        self._placement_reloads = 0  # placement changes that hold submissions
        # The saved session this conversation persists to. None until the first
        # user turn creates one; reset to None on /clear so the next turn opens a
        # fresh session.
        self._session_id: str | None = None
        # The live turn; set with the busy flag and cleared only when it ends.
        self._turn: _Turn | None = None
        self._insert_mode: bool = True
        # Count of programmatic input edits whose (async) Changed events should
        # not re-filter the dropdown. The setter posts Changed after our flag
        # window would close, so a counter consumed in the handler is used.
        self._suppress_refresh = 0
        # The user-typed text the open dropdown is filtering against. While
        # navigating, the input holds a previewed candidate; Esc restores this.
        self._completion_origin: str | None = None
        # The installed models, listed once while the input holds a model
        # argument (/model, /remove) and dropped when it no longer does.
        self._model_names: list[str] | None = None
        self._listing_models = False
        # Bumped when the input leaves the model argument; a listing started
        # before the bump is stale and its result is dropped.
        self._model_session = 0
        # The session whose unreadable-registry notice was shown; a key press retries
        # the listing but the same session does not repeat the notice.
        self._model_error_session = -1
        # The latest model completion asked for while the listing runs.
        self._model_request: tuple[str, Callable[[bool], None] | None] = ("", None)
        self._rebuild_owed = False
        self._input_history: list[str] = []
        self._history_index: int = -1
        # The warm tip is worth one toast per session, on the first prompt that
        # has to wait out a cold engine load.
        self._warm_tip_shown: bool = False
        self._low_memory_told: set[tuple[WorkerRole, str]] = set()
        # The latest turn's question; a context boundary mounts above it, never
        # after it. Outlives its turn: the next send overwrites it and a reset
        # clears it.
        self._active_question: UserMessage | None = None
        # A model switch asked for mid-answer, applied once the stream ends.
        self._model_switch_queued: bool = False
        self._command_handlers: dict[str, Callable[[str], None]] = self._build_command_handlers()

    def _build_command_handlers(self) -> dict[str, Callable[[str], None]]:
        """Bind every COMMANDS entry to its handler method on this instance.

        Run once at construction so /handle_slash dispatches via direct method
        reference (no per-call getattr-by-string-name reflection).
        """
        from lilbee.cli.tui.command_registry import COMMANDS

        handlers: dict[str, Callable[[str], None]] = {}
        for cmd in COMMANDS:
            method = getattr(self, cmd.handler)
            for name in (cmd.name, *cmd.aliases):
                handlers[name] = method
        return handlers

    @property
    def _task_bar(self) -> TaskBarController:
        """The app-level TaskBarController (always set by LilbeeApp)."""
        return self.app.task_bar

    def compose(self) -> ComposeResult:
        from lilbee.cli.tui.widgets.bottom_bars import BottomBars
        from lilbee.cli.tui.widgets.scope_chip import ScopeChip
        from lilbee.cli.tui.widgets.top_bars import TopBars

        with TopBars():
            yield ViewTabs()
        yield VerticalScroll(
            ChatWelcome(id="chat-welcome"),
            id="chat-log",
        )
        with BottomBars():
            # Sits directly above the prompt area so it never covers the line
            # you're typing (the input stays pinned to the bottom edge).
            yield CompletionOverlay(id="completion-overlay")
            with PromptArea(id="chat-prompt-area"):
                yield ScopeChip(id="scope-chip")
                yield ChatInput(
                    placeholder=msg.CHAT_INPUT_PLACEHOLDER_DEFAULT,
                    id="chat-input",
                )
                yield ArgHintLine(id="arg-hint")
                yield ModelBar(id="model-bar")
            yield TaskBar()
            # The context reading shares the hint band instead of costing the
            # prompt block its own row.
            with Horizontal(id="hint-row"):
                yield HelpHint(id="help-hint")
                yield ContextChip(id="context-chip")
            yield Footer()

    def on_unmount(self) -> None:
        self._task_bar.unsubscribe_work_end(self._start_owed_rebuild)
        self._task_bar.unsubscribe_work_end(self._read_library_state)

    def on_mount(self) -> None:
        self._task_bar.subscribe_work_end(self._start_owed_rebuild)
        self._task_bar.subscribe_work_end(self._read_library_state)
        self._update_input_style()
        self.app.settings_changed_signal.subscribe(self, self._on_settings_changed)
        # init=True paints the empty state on first mount when the gate landed
        # the app on the catalog and the user navigated here without a model.
        self.watch(self.app, "chat_is_ready", self._on_chat_ready_changed, init=True)
        self.watch(self.app, "embedding_is_ready", self._on_embedding_ready_changed, init=True)
        self._begin_first_engine_load()

    def _begin_first_engine_load(self) -> None:
        """Show the loading state and start the wait when a chat warm is in flight at mount."""
        from lilbee.app.placement import chat_warm_in_flight

        if chat_warm_in_flight():
            self.engine_load = _EngineLoad.LOADING
            self._await_first_engine_load()

    @work(thread=True, name="first_engine_load", exit_on_error=False)
    def _await_first_engine_load(self) -> None:
        """Wait on the provider's warm tracker, then report ready or failed to the screen."""
        from lilbee.app.placement import chat_warm_error, wait_chat_ready

        worker = _get_worker()
        wait_chat_ready(
            on_progress=lambda _snapshot: self._tell_low_memory(),
            should_abort=lambda: worker.is_cancelled or chat_warm_error() is not None,
        )
        self._tell_low_memory()
        if worker.is_cancelled:
            return
        failed = chat_warm_error() is not None
        call_from_thread(self, self._on_first_engine_load_done, failed)

    def _on_first_engine_load_done(self, failed: bool) -> None:
        """Main-thread end of the first load: show the failure, or return the default box."""
        self.engine_load = _EngineLoad.FAILED if failed else _EngineLoad.READY

    def on_show(self) -> None:
        """Called when screen becomes visible."""
        from lilbee.runtime.splash import dismiss

        dismiss()
        self.refresh_model_bar()
        # AUTO_FOCUS only fires once on initial mount. Re-entering the
        # screen via view-nav needs an explicit focus restore. In INSERT
        # mode we send focus to the chat input; in NORMAL mode we send
        # focus to the chat log (the input is intentionally unfocusable
        # so global bindings keep firing).
        with contextlib.suppress(Exception):
            if self._insert_mode:
                self._enter_insert_mode()
            else:
                self.set_focus(self._chat_log)
        typed = self.app.take_type_ahead()
        if typed:
            self._enter_insert_mode()
            self._replay_type_ahead(typed)

    def _replay_type_ahead(self, typed: list[str | TypeAheadKey]) -> None:
        """Apply the keys kept at the gate through the prompt's own edit and submit paths."""
        for piece in typed:
            if piece is TypeAheadKey.BACKSPACE:
                self._chat_input.action_delete_left()
            elif piece is TypeAheadKey.ENTER:
                self._submit_draft(self._chat_input, self._chat_input.text)
            else:
                self._chat_input.insert(piece)

    def _embedding_ready(self) -> bool:
        """Whether the embedding model resolves. Blocking: call it from a worker thread only."""
        return is_model_available(cfg.embedding_model, get_services().provider)

    def _on_settings_changed(self, payload: tuple[str, object]) -> None:
        key, _value = payload
        if key in {"chat_mode", "embedding_model"}:
            self.refresh_model_bar()
        elif key == "chat_model":
            self._refresh_context_usage()

    def on_screen_resume(self) -> None:
        """Read the library again on the way back to the chat."""
        self._read_library_state()

    def _read_library_state(self) -> None:
        """Ask off the event loop whether the welcome still has to say "add a folder"."""
        if self.query("#chat-welcome"):
            self._probe_library()

    @work(thread=True, exclusive=True, group="welcome-library", exit_on_error=False)
    def _probe_library(self) -> None:
        services = peek_services()
        if services is not None:
            call_from_thread(self, self._show_library_empty, not services.store.has_chunks())

    def _show_library_empty(self, library_empty: bool) -> None:
        with contextlib.suppress(NoMatches):
            self.query_one("#chat-welcome", ChatWelcome).set_library_empty(library_empty)

    def _on_chat_ready_changed(self, ready: bool) -> None:
        """Paint or clear the no-model empty state as readiness changes."""
        with contextlib.suppress(NoMatches):
            self.query_one("#chat-welcome", ChatWelcome).set_no_model(not ready)
        self._read_library_state()
        self._apply_input_busy_state()

    def _on_embedding_ready_changed(self, ready: bool) -> None:
        """Show or clear the step that picks an embedding model."""
        with contextlib.suppress(NoMatches):
            self.query_one("#chat-welcome", ChatWelcome).set_no_embedder(not ready)

    def _enter_insert_mode(self) -> None:
        """Switch to insert mode: focus input, update border style."""
        self._insert_mode = True
        self._chat_input.can_focus = True
        self.set_focus(self._chat_input)
        self._update_input_style()

    def focus_prompt(self) -> None:
        """Focus the chat input in INSERT mode so the next keys type a prompt."""
        self._enter_insert_mode()

    def default_focus_target(self) -> Widget:
        """This mode's own focus target: the prompt in INSERT, the transcript in NORMAL."""
        return self._chat_input if self._insert_mode else self._chat_log

    def action_focus_model_bar(self) -> None:
        """F6: put the cursor on the model strip. Left / Right walk it from there."""
        self.query_one("#model-bar", ModelBar).focus_strip()

    def action_enter_model_strip(self, direction: int) -> None:
        """h / l and the arrows from NORMAL mode: step in from the matching side.

        Only reached while focus is outside the bar. Once a role holds the
        cursor the bar's own keys win, being nearer the focus.
        """
        self.query_one("#model-bar", ModelBar).focus_strip(direction)

    def run_command(self, text: str) -> None:
        """Dispatch *text* as a slash command, as if submitted from the prompt."""
        if self._reject_submit_when_busy(text):
            return
        self._handle_slash(text)

    def _update_input_style(self) -> None:
        """Toggle input opacity and mode indicator based on current mode."""
        # Lifecycle interleaves (an installed-but-swapped-away screen during
        # app teardown) can invoke this before or after the input exists.
        with contextlib.suppress(NoMatches):
            inp = self._chat_input
            if self._insert_mode:
                inp.remove_class("normal-mode")
            else:
                inp.add_class("normal-mode")
        self._update_mode_indicator()

    def _update_mode_indicator(self) -> None:
        """Update the ViewTabs mode text to reflect the current mode."""
        with contextlib.suppress(NoMatches):
            bar = self.query_one(ViewTabs)
            bar.mode_text = msg.MODE_INSERT if self._insert_mode else msg.MODE_NORMAL

    def on_key(self, event: events.Key) -> None:
        """In INSERT mode, type a printable key into the prompt unless the focus binds it."""
        inp = self._chat_input
        if (
            self._insert_mode
            and not inp.has_focus
            and event.is_printable
            and event.character
            and not self._focused_member_binds(event.key)
        ):
            self.set_focus(inp)
            inp.insert(event.character)
            event.prevent_default()
            event.stop()

    def action_insert_mode(self) -> None:
        """i / a / o from NORMAL mode: back to INSERT with the prompt focused."""
        self._enter_insert_mode()

    def action_insert_or_send(self) -> None:
        """Enter from NORMAL mode: back to INSERT, sending the draft the user Esc'd over."""
        self._enter_insert_mode()
        inp = self._chat_input
        if inp.value.strip():
            self._submit_draft(inp, inp.value)

    def _leaves_normal_mode(self, action: str) -> bool:
        """True when a NORMAL mode key should return to INSERT.

        The prompt keeps its own keys. A focused Select or
        model-strip member keeps Enter; asked of the bar rather than of a list of
        widget types, so Enter on a mode pill switches the mode instead of
        dropping to INSERT.
        """
        if self._insert_mode or self._chat_input.has_focus:
            return False
        if action == "insert_or_send":
            return not (isinstance(self.focused, Select) or self._focus_in_model_bar())
        return True

    @on(events.DescendantFocus, "#chat-input")
    def _on_chat_input_focused(self, event: events.DescendantFocus) -> None:
        """Mark INSERT mode whenever the chat input takes focus.

        With ``can_focus = False`` while in NORMAL mode, the only way the
        input gains focus is via an explicit user action (click, or the
        :meth:`_enter_insert_mode` helper that sets ``can_focus = True``
        and focuses the input). Either path implies INSERT, so we sync
        the screen mode here.
        """
        if not self._insert_mode:
            self._enter_insert_mode()

    @on(events.Click, "#chat-input")
    def _on_chat_input_clicked(self, event: events.Click) -> None:
        """Click on the chat input bar promotes to INSERT.

        ``can_focus = False`` while in NORMAL mode swallows focus from the
        click, so DescendantFocus never fires. Hook the Click directly so
        a mouse user lands in INSERT just like a keystroke (i / a / o).
        """
        if not self._insert_mode:
            self._enter_insert_mode()
            event.stop()

    def on_click(self, event: events.Click) -> None:
        """Click outside the chat input bar drops back to NORMAL.

        The chat-input click handler above promotes to INSERT; the
        symmetric exit happens here so a mouse user gets the same
        click-to-blur behavior they expect from any other text editor.
        """
        if not self._insert_mode:
            return
        if event.widget is None:
            return
        chat_input = self._chat_input
        node: DOMNode | None = event.widget
        while node is not None:
            if node is chat_input:
                return
            node = node.parent
        self.action_enter_normal_mode()

    @on(ChatInput.Submitted, "#chat-input")
    def _on_chat_submitted(self, event: ChatInput.Submitted) -> None:
        if not self._insert_mode:
            # Vim-style: Enter in normal mode flips back to insert without
            # submitting whatever empty / stale text the input still holds.
            self._enter_insert_mode()
            return
        self._submit_draft(event.chat_input, event.value)

    def _submit_draft(self, chat_input: ChatInput, value: str) -> None:
        """Send *value* as a command or message once the submit gate allows it."""
        text = value.strip()
        if not self._ready_to_submit(text):
            return
        chat_input.value = ""
        if not carries_secret(text):
            self._input_history.append(text)
        self._history_index = -1

        if text.startswith("/"):
            self._handle_slash(text)
            return
        self._send_message(text)

    def _ready_to_submit(self, text: str) -> bool:
        """Gate a submit: busy, consumed, empty, and keep-the-draft cases say no."""
        if self._reject_submit_when_busy(text) or self._dismiss_overlay_on_submit() or not text:
            return False
        cmd = self._slash_name(text)
        if cmd:
            if cmd not in self._command_handlers:
                # Keep the draft so a typo (or a stale leading slash) can be
                # fixed in place instead of retyped.
                self.notify(msg.CMD_UNKNOWN.format(cmd=cmd), severity="warning")
                return False
            return True
        return self._ready_to_ask()

    def _ready_to_ask(self) -> bool:
        """Gate a question on the engine load, the model downloads and the chat model."""
        if self.engine_load is _EngineLoad.LOADING:
            self.notify(msg.CHAT_ENGINE_LOADING, severity="warning", timeout=5)
            return False
        pending = self._pending_required_model_download()
        if pending is not None:
            # Keep the typed prompt in the input so the user can submit it
            # again once the download finishes, instead of retyping it.
            self.notify(
                msg.CHAT_MODEL_DOWNLOADING.format(name=pending),
                severity="warning",
                timeout=5,
            )
            return False
        if not self.app.chat_is_ready:
            self.notify(msg.CHAT_SUBMIT_NO_MODEL, severity="warning")
            return False
        # A prompt after a failed load goes on; its turn restarts the engine.
        self.engine_load = _EngineLoad.READY
        return True

    def _reject_submit_when_busy(self, text: str = "") -> bool:
        """Toast and reject a submit while a swap is loading or a stream is in flight.

        Returns True when the submit was rejected so the caller stops. The swap
        check comes first: a prompt sent mid-swap would race a half-torn-down
        fleet, so the user is asked to wait rather than cancel. Commands the
        registry marks ``allowed_while_streaming`` pass the streaming check, so
        /cancel and /model stay reachable during the turn they act on.
        """
        if self.swapping_model:
            self.notify(msg.CHAT_MODEL_SWITCHING, severity="warning", timeout=3)
            return True
        if self.reloading_placement:
            self.notify(msg.FLEET_RELOADING, severity="warning", timeout=3)
            return True
        if self.streaming and not runs_while_streaming(self._slash_name(text)):
            self._notify_busy()
            return True
        return False

    def _notify_busy(self) -> None:
        """Say why a submit was refused: the turn is answering, or still stopping."""
        text = msg.CHAT_STOPPING if self.stopping else msg.CHAT_BUSY
        self.notify(text, severity="warning", timeout=3)

    @staticmethod
    def _slash_name(text: str) -> str:
        """The command word of a slash submit, or "" when *text* is not one."""
        return text.split()[0].lower() if text.startswith("/") else ""

    def _pending_required_model_download(self) -> str | None:
        """Return the in-flight download's name if it's for the configured chat or embedding model.

        Covers the fresh-install case where the default ``cfg.chat_model``
        points at a featured catalog ref whose file isn't on disk yet,
        but a wizard-triggered download for it is queued or active.
        """
        task_bar = self.app.task_bar
        for ref in (cfg.chat_model, cfg.embedding_model):
            label = task_bar.downloading_label_for(ref)
            if label is not None:
                return label
        return None

    def _dismiss_overlay_on_submit(self) -> bool:
        """Close the dropdown on Enter; consume only a bare slash, never a message.

        Enter submits exactly what was typed. Tab and the arrow keys are the
        completion gestures, and a previewed candidate is already in the input,
        so a highlighted-but-unaccepted suggestion must never rewrite or swallow
        a submission.
        """
        overlay = self._completion_overlay
        if overlay.is_visible:
            overlay.hide()
            self._completion_origin = None
        if self._chat_input.value.strip() == "/":
            self._set_input("")
            return True
        return False

    def _handle_slash(self, text: str) -> None:
        """Dispatch slash commands via the per-instance handler registry."""
        cmd = text.split()[0].lower()
        args = text[len(cmd) :].strip()
        handler = self._command_handlers.get(cmd)
        if handler is not None:
            handler(args)
        else:
            self.notify(msg.CMD_UNKNOWN.format(cmd=cmd), severity="warning")

    def watch_streaming(self, streaming: bool) -> None:
        if streaming:
            self._enter_streaming_state()
        else:
            self._exit_streaming_state()

    def watch_stopping(self, _stopping: bool) -> None:
        self.refresh_bindings()

    def _enter_streaming_state(self) -> None:
        self.add_class("streaming")
        self.refresh_bindings()

    def _exit_streaming_state(self) -> None:
        self.remove_class("streaming")
        self.refresh_bindings()
        if self._model_switch_queued:
            # Cleared before the call: apply_model_change can re-enter here.
            self._model_switch_queued = False
            self.apply_model_change()

    def _read_add_args(self, args: str) -> tuple[OcrMode | None, float | None, str] | None:
        """Split the OCR options off ``/add`` arguments; notify and return None when unusable."""
        try:
            ocr, ocr_timeout, rest = _split_ocr_flags(args)
        except ValueError as exc:
            self.notify(str(exc), severity="error")
            return None
        if not rest:
            self.notify(msg.CMD_ADD_USAGE, severity="error")
            return None
        if is_url(rest) and (ocr is not None or ocr_timeout is not None):
            self.notify(msg.CMD_OCR_ON_URL, severity="error")
            return None
        return ocr, ocr_timeout, rest

    def _cmd_add(self, args: str) -> None:
        from lilbee.app.ingest import source_label_taken
        from lilbee.core.system import disk_path

        if not args:
            self.notify(msg.CMD_ADD_USAGE, severity="warning")
            return
        parsed = self._read_add_args(args)
        if parsed is None:
            return
        ocr, ocr_timeout, args = parsed
        if self._sync_work_live():
            self._notify_sync_refused()
            return
        if is_url(args):
            self._cmd_crawl(args)
            return
        paths = _parse_add_paths(args)
        missing = [p for p in paths if not p.exists()]
        if missing:
            self.notify(
                msg.CMD_ADD_NOT_FOUND.format(path=", ".join(str(p) for p in missing)),
                severity="error",
            )
            return
        # A file add registers a root labeled by its basename. Prompt before
        # overwriting only when that label is already taken by a different source
        # (a live root elsewhere, or an owned file of that name); re-adding the
        # same path is idempotent, and a directory is left to register_sources'
        # own skipped notices rather than a duplicate-file prompt.
        duplicates = [p for p in paths if p.is_file() and source_label_taken(disk_path(p).name, p)]
        if duplicates:
            self._prompt_overwrite(paths, duplicates, ocr, ocr_timeout)
            return
        self._submit_add(paths, force=False, ocr=ocr, ocr_timeout=ocr_timeout)

    def _prompt_overwrite(
        self,
        paths: list[Path],
        duplicates: list[Path],
        ocr: OcrMode | None,
        ocr_timeout: float | None,
    ) -> None:
        """Ask to overwrite existing copies before re-syncing."""
        from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog

        names = ", ".join(p.name for p in duplicates)

        def _on_confirm(confirmed: bool | None) -> None:
            if not confirmed:
                self.notify(msg.CMD_ADD_SKIPPED_DUPLICATE.format(name=names))
                return
            self._submit_add(paths, force=True, ocr=ocr, ocr_timeout=ocr_timeout)

        self.app.push_screen(
            ConfirmDialog(
                msg.CMD_ADD_DUPLICATE_TITLE,
                msg.CMD_ADD_DUPLICATE_MESSAGE.format(name=names),
            ),
            _on_confirm,
        )

    def _submit_add(
        self,
        paths: list[Path],
        *,
        force: bool,
        ocr: OcrMode | None = None,
        ocr_timeout: float | None = None,
    ) -> None:
        """Spawn the add worker. Separated so overwrite confirm can reuse it."""
        from lilbee.cli.tui.task_queue import TaskType

        label = paths[0].name if len(paths) == 1 else f"{len(paths)} files"

        def _target(reporter: ProgressReporter) -> None:
            self._do_add(paths, reporter, force=force, ocr=ocr, ocr_timeout=ocr_timeout)

        self._task_bar.start_task(f"Add {label}", TaskType.ADD, _target, indeterminate=True)

    def _do_add(
        self,
        paths: list[Path],
        reporter: ProgressReporter,
        *,
        force: bool = False,
        ocr: OcrMode | None = None,
        ocr_timeout: float | None = None,
    ) -> None:
        """Register source roots and run sync. Called on worker thread with a reporter."""
        from lilbee.app.ingest import register_sources

        label = paths[0].name if len(paths) == 1 else f"{len(paths)} files"
        reporter.update(0, f"Adding {label}...", indeterminate=True)
        unregistered = AddRollback(paths=paths, at_sync=False)
        try:
            with leave_as_cancel(unregistered, reporter, reporter.cancelled_by_user):
                reg_result = register_sources(paths, force=force)
        except asyncio.CancelledError as exc:
            stopped = unregistered.message(msg.SYNC_CANCELLED_RESUME)
            raise TaskCancelledError(full_text(stopped)) from exc
        self._notify_registration(reg_result)
        if not reg_result.reached_corpus:
            return
        try:
            with (
                forget_unfinished_on_cancel(
                    paths, reg_result, reporter, reporter.cancelled_by_user
                ) as rollback,
                self._toast_sync_refusal(),
            ):
                self._sync_added(reg_result.registered, reporter, ocr, ocr_timeout)
        except asyncio.CancelledError as exc:
            stopped = rollback.message(msg.SYNC_CANCELLED_RESUME)
            raise TaskCancelledError(full_text(stopped)) from exc
        except BaseException:
            # A source that took in another one stays after a failure: it covers what it took.
            unregister_added_roots(reg_result.revocable)
            raise

    def _notify_registration(self, reg_result: RegisterResult) -> None:
        """Toast each source the add skipped, and a warning when nothing reached the corpus."""
        for name in reg_result.name_taken:
            call_from_thread(self, self.notify, msg.CMD_ADD_NAME_TAKEN.format(name=name))
        for reason in reg_result.refused:
            call_from_thread(self, self.notify, reason, severity="warning", markup=False)
        if reg_result.tracked:
            call_from_thread(
                self, self.notify, msg.CMD_ADD_TRACKED.format(names=", ".join(reg_result.tracked))
            )
        if reg_result.overlapping_inside:
            names = ", ".join(reg_result.overlapping_inside)
            call_from_thread(self, self.notify, msg.CMD_ADD_OVERLAPPING.format(names=names))
        if reg_result.containing:
            names = ", ".join(reg_result.containing)
            call_from_thread(self, self.notify, msg.CMD_ADD_CONTAINING.format(names=names))
        for parent, children in reg_result.absorbed_into.items():
            text = msg.CMD_ADD_ABSORBED.format(parent=parent, children=", ".join(children))
            call_from_thread(self, self.notify, text)
        if not reg_result.reached_corpus:
            call_from_thread(self, self.notify, msg.CMD_ADD_NOTHING, severity="warning")

    @contextlib.contextmanager
    def _toast_sync_refusal(self) -> Iterator[None]:
        """Show on this screen why a whole sync was refused, then let the task fail."""
        try:
            yield
        except (*SYNC_REFUSALS, NoEmbeddingModelError) as exc:
            call_from_thread(
                self,
                self.notify,
                str(exc),
                severity="error",
                timeout=_SYNC_FAILED_TOAST_SECONDS,
            )
            raise

    def _notify_unreadable_folders(self, result: SyncResult) -> None:
        """Warn once per folder the sync could not open, worded as the CLI summary is."""
        for folder in result.unreadable_folders:
            call_from_thread(
                self,
                self.notify,
                msg.SYNC_UNREADABLE_FOLDER.format(folder=folder),
                severity="warning",
            )

    def _sync_added(
        self,
        registered: list[str],
        reporter: ProgressReporter,
        ocr: OcrMode | None = None,
        ocr_timeout: float | None = None,
    ) -> None:
        """Sync after /add and report the result; raises when the add's own roots failed."""
        from lilbee.data.ingest import sync

        reporter.update(0, f"Added {len(registered)} source(s), syncing...", indeterminate=True)
        with temporary_ocr_config(ocr, ocr_timeout):
            sync_result = asyncio_loop.run(
                sync(
                    quiet=True,
                    on_progress=build_add_progress_callback(reporter),
                    cancel=reporter,
                    started_by="the lilbee TUI",
                )
            )
        self._notify_unreadable_folders(sync_result)
        report_ingest(reporter, sync_result)
        self._report_partly_read(sync_result)
        if sync_result.failed:
            raise RuntimeError(msg.SYNC_FAILED_FILES.format(files=", ".join(sync_result.failed)))
        if sync_result.skipped:
            # Files yielding no text beside indexed siblings are a partial
            # success; only an add whose own roots contributed nothing failed.
            skipped_msg = msg.sync_skipped_message(sync_result, tui_log_path())
            if registered and not add_indexed_anything(registered, sync_result):
                raise RuntimeError(skipped_msg)
            call_from_thread(self, self.notify, skipped_msg, severity="warning")
        if sync_result.relocated:
            call_from_thread(
                self,
                self.notify,
                msg.CMD_ADD_RELOCATED.format(count=len(sync_result.relocated)),
            )
        call_from_thread(self, self.notify, msg.CMD_ADD_SUCCESS.format(count=len(registered)))

    def _cmd_cancel(self, _args: str) -> None:
        self._stop_turn()
        for worker in self.workers:
            if worker.group != _TURN_WORKER_GROUP:
                worker.cancel()
        self.notify(msg.CMD_CANCEL)

    def _cmd_clear(self, _args: str) -> None:
        self._reset_conversation()
        self.notify(msg.CMD_CLEAR)

    def _reset_conversation(self) -> None:
        """Stop the live turn, empty the log and history, and drop the active session.

        The current session is already persisted, so dropping the id just makes the
        next user turn open a fresh one.
        """
        self._stop_turn()
        self._chat_log.remove_children()
        self._active_question = None
        with self._history_lock:
            self._history.clear()
            # A new conversation inherits nothing, least of all the last one's
            # summary: carrying it would leak the old chat into the new prompt.
            self._summary = ""
            self._conversation_generation += 1
        self._session_id = None
        # An empty conversation needs no measure.
        self._show_context_usage(0.0, True, self._conversation_generation)

    def _cmd_crawl(self, args: str) -> None:
        if not crawler_available():
            self.notify(crawler_unavailable_message(), severity="error")
            return
        if not args:
            self._open_crawl_dialog()
            return
        parts = args.split()
        url = parts[0]
        if not is_url(url):
            url = f"https://{url}"
        try:
            require_valid_crawl_url(url)
        except ValueError as exc:
            self.notify(str(exc), severity="error")
            return
        try:
            depth, max_pages, include_subdomains, render_mode = self._parse_crawl_flags(parts[1:])
        except ValueError as exc:
            self.notify(str(exc), severity="error")
            return
        if (too_large := crawl_limit_error(depth, max_pages)) is not None:
            self.notify(too_large, severity="error")
            return
        self._start_crawl(
            url,
            depth,
            max_pages,
            include_subdomains=include_subdomains,
            render_mode=render_mode,
        )

    def _open_crawl_dialog(self) -> None:
        """Push the crawl modal and handle its result."""
        from lilbee.cli.tui.widgets.crawl_dialog import CrawlDialog, CrawlParams

        def _on_result(result: CrawlParams | None) -> None:
            if result is not None:
                self._start_crawl(
                    result.url,
                    result.depth,
                    result.max_pages,
                    render_mode=result.render_mode,
                    login=result.login,
                )

        self.app.push_screen(CrawlDialog(), callback=_on_result)

    def _start_crawl(
        self,
        url: str,
        depth: int | None,
        max_pages: int | None,
        *,
        include_subdomains: bool = False,
        render_mode: CrawlRenderMode | None = None,
        login: CrawlLogin = NO_LOGIN,
    ) -> None:
        """Enqueue a crawl task and run it in the background.

        Bootstrap Chromium first via the controller helper, but only for a
        browser-mode crawl. HTTP mode needs no browser, so the SETUP task is
        skipped and the crawl starts immediately. An explicit ``render_mode``
        (from the dialog checkbox or ``--render``) is persisted so the choice
        sticks for the next crawl. ``login`` is the one typed for this crawl; it
        goes over the stored login to the seed host and is kept nowhere.
        """
        from lilbee.cli.tui.task_queue import TaskType

        try:
            login = crawl_login([url], login)
        except ValueError as exc:
            self.notify(msg.CRAWL_DIALOG_INVALID_LOGIN.format(error=exc), severity="error")
            return
        mode = render_mode if render_mode is not None else cfg.crawl_render_mode
        if render_mode is not None and render_mode is not cfg.crawl_render_mode:
            self._persist_crawl_render_mode(render_mode)

        shown = without_userinfo(url)

        def _kick_off_crawl() -> None:
            self._task_bar.start_task(
                msg.TASK_NAME_CRAWL.format(url=shown),
                TaskType.CRAWL,
                lambda reporter: self._do_crawl(
                    url,
                    depth,
                    max_pages,
                    reporter,
                    include_subdomains=include_subdomains,
                    render_mode=mode,
                    login=login,
                ),
                on_success=lambda: call_from_thread(self, self.run_sync),
            )

        self.notify(msg.CMD_CRAWL_STARTED.format(url=shown))
        if mode is CrawlRenderMode.BROWSER:
            self._task_bar.ensure_chromium(_kick_off_crawl)
        else:
            _kick_off_crawl()

    def _persist_crawl_render_mode(self, render_mode: CrawlRenderMode) -> None:
        """Persist the chosen render mode so the dialog checkbox stays sticky."""
        from lilbee.app.settings import apply_settings_update

        try:
            apply_settings_update(
                {"crawl_render_mode": render_mode.value}, caller=SettingCaller.HOST
            )
        except (ValueError, OSError) as exc:
            log.warning("Could not persist crawl_render_mode: %s", exc)

    @staticmethod
    def _parse_crawl_flags(
        tokens: list[str],
    ) -> tuple[int | None, int | None, bool, CrawlRenderMode | None]:
        """Extract --depth, --max-pages, --include-subdomains, --render from tokens.

        Numeric flags return None when absent so the caller inherits
        crawl_and_save's unbounded-by-default semantics. A numeric flag whose
        value is not a whole number raises ValueError naming the flag. The boolean
        ``--include-subdomains`` flag defaults to False (exact-host scope).
        ``--render http|browser`` returns None when absent so the caller
        inherits ``cfg.crawl_render_mode``; an unrecognized value is ignored.
        """
        flag_map = {_CRAWL_FLAG_DEPTH: "depth", _CRAWL_FLAG_MAX_PAGES: "max_pages"}
        parsed: dict[str, int | None] = {"depth": None, "max_pages": None}
        include_subdomains = False
        render_mode: CrawlRenderMode | None = None
        i = 0
        while i < len(tokens):
            if tokens[i] == _CRAWL_FLAG_INCLUDE_SUBDOMAINS:
                include_subdomains = True
                i += 1
                continue
            if tokens[i] == _CRAWL_FLAG_RENDER and i + 1 < len(tokens):
                with contextlib.suppress(ValueError):
                    render_mode = CrawlRenderMode(tokens[i + 1])
                i += 2
                continue
            key = flag_map.get(tokens[i])
            if key and i + 1 < len(tokens):
                try:
                    parsed[key] = int(tokens[i + 1])
                except ValueError:
                    message = msg.CMD_CRAWL_FLAG_NOT_A_NUMBER.format(flag=tokens[i])
                    raise ValueError(message) from None
                i += 2
            else:
                i += 1
        return parsed["depth"], parsed["max_pages"], include_subdomains, render_mode

    def _do_crawl(
        self,
        url: str,
        depth: int | None,
        max_pages: int | None,
        reporter: ProgressReporter,
        *,
        include_subdomains: bool = False,
        render_mode: CrawlRenderMode | None = None,
        login: CrawlLogin = NO_LOGIN,
    ) -> None:
        """Crawl body. Runs on worker thread; reporter handles progress + cancel."""
        from lilbee.crawler import crawl_and_save
        from lilbee.runtime.progress import CrawlPageEvent, CrawlPageFailedEvent, SetupProgressEvent

        shown = without_userinfo(url)
        reporter.update(0, msg.CMD_CRAWL_STARTED.format(url=shown))
        failures: list[str] = []
        setup_labels = {BROWSER_SETUP_COMPONENT: msg.SETUP_BROWSER_WARM_UP}

        def on_progress(event_type: EventType, data: ProgressEvent) -> None:
            if event_type == EventType.SETUP_START and isinstance(data, SetupStartEvent):
                reporter.update(0, setup_labels.get(data.component, msg.SETUP_CHROMIUM_NAME))
            elif event_type == EventType.SETUP_PROGRESS and isinstance(data, SetupProgressEvent):
                if data.total_bytes:
                    pct = int(data.downloaded_bytes * 100 / data.total_bytes)
                    detail = msg.SETUP_CHROMIUM_DETAIL.format(
                        done=data.downloaded_bytes // (1024 * 1024),
                        total=data.total_bytes // (1024 * 1024),
                    )
                else:
                    pct = 0
                    detail = msg.SETUP_CHROMIUM_DETAIL_UNKNOWN.format(
                        done=data.downloaded_bytes // (1024 * 1024),
                    )
                reporter.update(pct, detail)
            elif event_type == EventType.CRAWL_PAGE and isinstance(data, CrawlPageEvent):
                # Discovery hasn't resolved a sitemap yet (data.total <= 0):
                # show the indeterminate spinner with a count, not a parked
                # 50% bar that looks frozen. Switch to a determinate bar as
                # soon as the total is known.
                if data.total > 0:
                    pct = int(data.current * 100 / data.total)
                    reporter.update(
                        pct,
                        msg.CMD_CRAWL_PAGE.format(
                            current=data.current, total=data.total, url=data.url
                        ),
                        indeterminate=False,
                    )
                else:  # pragma: no cover - live crawl without sitemap
                    reporter.update(
                        0,
                        msg.CMD_CRAWL_PAGE_INDETERMINATE.format(current=data.current, url=data.url),
                        indeterminate=True,
                    )
            elif event_type == EventType.CRAWL_PAGE_FAILED and isinstance(
                data, CrawlPageFailedEvent
            ):
                failures.append(full_text(data.reason))

        paths = asyncio_loop.run(
            crawl_and_save(
                url,
                depth=depth,
                max_pages=max_pages,
                on_progress=on_progress,
                cancel=reporter,
                include_subdomains=include_subdomains,
                render_mode=render_mode,
                login=login,
            )
        )
        reporter.check_cancelled()
        call_from_thread(
            self, self.notify, msg.CMD_CRAWL_SUCCESS.format(count=len(paths), url=shown)
        )
        if failures:
            call_from_thread(
                self,
                self.notify,
                msg.CMD_CRAWL_PAGES_FAILED.format(count=len(failures), reason=failures[-1]),
                severity="warning",
            )

    def _cmd_catalog(self, _args: str) -> None:
        # switch_view already installs and navigates to the managed Catalog view;
        # a push_screen on top would stack a second, orphaned CatalogScreen.
        self.app.switch_view(msg.CATALOG_VIEW)

    def _cmd_sync(self, args: str) -> None:
        """Sync the documents, with an optional OCR mode and timeout for this run."""
        try:
            ocr, ocr_timeout, rest = _split_ocr_flags(args)
        except ValueError as exc:
            self.notify(str(exc), severity="error")
            return
        if rest:
            self.notify(msg.CMD_SYNC_UNKNOWN_ARGUMENT.format(rest=rest), severity="error")
            return
        self.run_sync(ocr=ocr, ocr_timeout=ocr_timeout)

    def _cmd_prune_ignored(self, args: str) -> None:
        """Sync with pruning on, dropping indexed documents the patterns now exclude."""
        del args
        self.run_sync(prune_ignored=True)

    def _cmd_delete(self, args: str) -> None:
        """Run /delete in a worker so the chat screen stays interactive."""
        self._cmd_delete_worker(args.strip())

    @work(thread=True, name="chat_cmd_delete", exit_on_error=False)
    def _cmd_delete_worker(self, name: str) -> None:
        """Validate and execute /delete off the UI thread; notify back via dispatch."""
        # Every read is bounded or streamed: the cost of /delete does not grow with the library.
        try:
            store = get_services().store
            indexed = store.count_sources()
            has_failures = bool(held_failures())
            page, total = _first_removable_names() if not name else ([], 0)
            exists = bool(name) and bool(removable_among([name]))
            suggestion = None
            if name and not exists and (indexed or has_failures):
                suggestion = _closest_source(name)
        except Exception:
            log.debug("Failed to list documents for /delete", exc_info=True)
            call_from_thread(self, self.notify, msg.CMD_DELETE_READ_FAILED, severity="error")
            return

        if not indexed and not has_failures:
            call_from_thread(self, self.notify, msg.CMD_DELETE_NO_DOCS, severity="warning")
            return

        if not name:
            names = ", ".join(strip_control_characters(n) for n in page)
            if total > len(page):
                names += msg.CMD_DELETE_USAGE_MORE.format(count=total - len(page))
            usage = msg.CMD_DELETE_USAGE.format(names=names)
            call_from_thread(self, self.notify, usage)
            return

        if not exists:
            message = msg.CMD_DELETE_NOT_FOUND.format(name=name)
            if suggestion is not None:
                hint = msg.CMD_DELETE_SUGGESTION.format(name=strip_control_characters(suggestion))
                message = f"{message}. {hint}"
            call_from_thread(self, self.notify, message, severity="error")
            return

        try:
            remove_documents_durably([name])
        except LibraryRefusedError as exc:
            call_from_thread(self, self.notify, str(exc), severity="error")
            return
        call_from_thread(self, self.notify, msg.CMD_DELETE_SUCCESS.format(name=name))

    def _cmd_export(self, args: str) -> None:
        """Enqueue /export as a task so progress shows in the task bar."""
        path = args.strip()
        if not path:
            self.notify(msg.CMD_EXPORT_USAGE, severity="warning")
            return
        from lilbee.cli.tui.task_queue import TaskType

        def _target(reporter: ProgressReporter) -> None:
            self._do_export(path, reporter)

        name = msg.TASK_NAME_EXPORT.format(file=Path(path).name)
        self._task_bar.start_task(name, TaskType.EXPORT, _target, indeterminate=True)

    def _do_export(self, raw_path: str, reporter: ProgressReporter) -> None:
        """Export body. Runs on the task worker thread."""
        from lilbee.app.dataset import DatasetError, export_failure_text, export_to_path

        output = Path(raw_path).expanduser()
        reporter.update(0, msg.EXPORT_STATUS_RUNNING, indeterminate=True)
        try:
            summary = export_to_path(output, "", None)
        # OSError: output path unwritable or library unreadable
        except (DatasetError, OSError, LibraryRefusedError) as exc:
            reason = export_failure_text(exc)
            call_from_thread(self, self.notify, reason, severity="error")
            raise RuntimeError(reason) from exc
        call_from_thread(
            self,
            self.notify,
            msg.CMD_EXPORT_SUCCESS.format(pages=summary.pages, output=output),
        )

    def _cmd_import(self, args: str) -> None:
        """Enqueue /import as a task so re-embedding progress shows in the task bar."""
        path = args.strip()
        if not path:
            self.notify(msg.CMD_IMPORT_USAGE, severity="warning")
            return
        if self._sync_work_live():
            self._notify_sync_refused()
            return
        from lilbee.cli.tui.task_queue import TaskType

        def _target(reporter: ProgressReporter) -> None:
            try:
                self._do_import(path, reporter)
            finally:
                self._task_bar.start_detect_pending()

        name = msg.TASK_NAME_IMPORT.format(file=Path(path).name)
        self._task_bar.start_task(name, TaskType.IMPORT, _target)

    def _do_import(self, raw_path: str, reporter: ProgressReporter) -> None:
        """Import body. Runs on the task worker thread."""
        from lilbee.app.dataset import DatasetError, import_from_path

        reporter.update(0, msg.IMPORT_STATUS_LOADING, indeterminate=True)
        try:
            summary = asyncio_loop.run(
                import_from_path(
                    Path(raw_path).expanduser(),
                    "",
                    on_progress=build_import_progress_callback(reporter),
                )
            )
        except DatasetError as exc:
            call_from_thread(self, self.notify, str(exc), severity="error")
            raise RuntimeError(str(exc)) from exc
        call_from_thread(
            self,
            self.notify,
            msg.CMD_IMPORT_SUCCESS.format(
                sources=len(summary.sources), pages=summary.pages, chunks=summary.chunks
            ),
        )

    def _cmd_help(self, _args: str) -> None:
        self.action_show_command_catalog()

    def action_show_command_catalog(self) -> None:
        """Push the slash-command catalog modal; selected name is inserted into the input."""
        self.app.push_screen(SlashCommandCatalog(), self._on_catalog_pick)

    def insert_slash_command(self, name: str) -> None:
        """Drop ``name + ' '`` into the chat input and focus it for argument entry."""
        self._enter_insert_mode()
        inp = self._chat_input
        inp.value = f"{name} "
        inp.action_end()

    def _on_catalog_pick(self, name: str | None) -> None:
        if name is None:
            return
        self.insert_slash_command(name)

    def _cmd_login(self, args: str) -> None:
        if hub_load.refusal:
            self.notify(hub_load.refusal, severity="error", markup=False)
            return
        token = args.strip()
        if not token:
            import webbrowser

            webbrowser.open("https://huggingface.co/settings/tokens")
            self.notify(msg.CHAT_LOGIN_PROMPT)
            return
        self._run_hf_login(token)

    @work(thread=True)
    def _run_hf_login(self, token: str) -> None:
        if not is_header_safe(token):
            call_from_thread(self, self.notify, msg.CHAT_LOGIN_UNSENDABLE, severity="error")
            return
        try:
            from huggingface_hub import constants, login

            login(token=token, add_to_git_credential=False)
            if constants.HF_HUB_DISABLE_IMPLICIT_TOKEN:
                call_from_thread(self, self.notify, msg.LOGIN_SWITCH_NOTE, severity="warning")
            else:
                call_from_thread(self, self.notify, msg.CHAT_LOGGED_IN)
        except Exception as exc:
            # No exc_info and no str(exc): the library's text can echo the token.
            log.warning("HuggingFace login failed: %s", type(exc).__name__)
            call_from_thread(self, self.notify, msg.CHAT_LOGIN_FAILED, severity="error")

    def _cmd_model(self, args: str) -> None:
        if args:
            from lilbee.catalog.formatting import display_label_for_ref

            def used() -> None:
                self.app.title = msg.app_title(cfg.chat_model)
                self.notify(
                    msg.CMD_MODEL_SET.format(name=display_label_for_ref(cfg.chat_model)),
                )
                self.apply_model_change()
                self.refresh_model_bar()

            apply_model_pick(self, key="chat_model", ref=args, on_done=used, reload_worker=False)
        else:
            from lilbee.cli.tui.screens.catalog import CatalogScreen

            self.app.push_screen(CatalogScreen())

    def _cmd_quit(self, _args: str) -> None:
        self.app.exit()

    def _cmd_remove(self, args: str) -> None:
        name = args.strip()
        if not name:
            self.notify(msg.CMD_REMOVE_USAGE, severity="warning")
            return
        self._run_remove_model(name)

    @work(thread=True)
    def _run_remove_model(self, name: str) -> None:
        try:
            # The remove call is the only check: a pre-check would answer
            # "installed?" a second way and disagree with `lilbee model rm`.
            result = remove_model_data(name)
            if result.deleted:
                removed_name = msg.CMD_REMOVE_SUCCESS.format(name=result.model)
                call_from_thread(self, self.notify, removed_name)
                if result.kept_files:
                    paths = "\n".join(result.kept_files)
                    notice = msg.CMD_REMOVE_KEPT_FILES.format(paths=paths)
                    call_from_thread(self, self.notify, notice, severity="warning")
                call_from_thread(self, self.app.models_changed_signal.publish, None)
            else:
                call_from_thread(
                    self, self.notify, msg.CMD_REMOVE_NOT_FOUND.format(name=name), severity="error"
                )
        except Exception as exc:
            log.warning("Remove failed for %s", name, exc_info=True)
            call_from_thread(
                self,
                self.notify,
                msg.CMD_REMOVE_FAILED.format(name=name, error=exc),
                severity="error",
            )

    def _cmd_preset(self, args: str) -> None:
        from lilbee.cli.tui.preset_commands import dialog_request, key_typed, remove_target
        from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog

        if key_typed(args):
            self.notify(msg.PRESET_KEY_IN_DIALOG, severity="error")
            return

        def _notify_dialog_result(notice: str | None) -> None:
            if notice is not None:
                self.notify(notice)

        if (request := dialog_request(args)) is not None:
            self._open_preset_dialog(request.name, _notify_dialog_result)
            return
        if (name := remove_target(args)) is not None:

            def _on_confirm(confirmed: bool | None) -> None:
                if confirmed:
                    self._run_preset_command(args)

            self.app.push_screen(
                ConfirmDialog(
                    msg.PRESET_REMOVE_CONFIRM_TITLE,
                    msg.PRESET_REMOVE_CONFIRM_MESSAGE.format(name=name),
                ),
                _on_confirm,
            )
            return
        self._run_preset_command(args)

    @work(thread=True)
    def _open_preset_dialog(self, name: str | None, on_done: Callable[[str | None], None]) -> None:
        from lilbee.app.presets import failure_text, get_preset
        from lilbee.cli.tui.screens.settings_presets import PresetDialog

        preset = None
        if name is not None:
            try:
                preset = get_preset(name)
            except (ValueError, OSError) as exc:
                call_from_thread(self, self.notify, failure_text(exc), severity="error")
                return
        call_from_thread(self, self.app.push_screen, PresetDialog(preset), on_done)

    @work(thread=True)
    def _run_preset_command(self, args: str) -> None:
        from lilbee.cli.tui.preset_commands import run_preset_command

        result = run_preset_command(args)
        call_from_thread(
            self, self.notify, result.text, severity="information" if result.ok else "error"
        )

    def _cmd_engine(self, args: str) -> None:
        from lilbee.cli.tui.engine_commands import install_name
        from lilbee.cli.tui.task_queue import TaskType

        name = install_name(args)
        if name is None:
            self._run_engine_command(args)
            return

        def target(reporter: ProgressReporter) -> None:
            def on_update(p: DownloadProgress) -> None:
                reporter.update(p.percent, f"{name}: {p.detail}")

            result = self._engine_command(args, on_update, reporter)
            if not result.ok:
                raise RuntimeError(result.text)

        self._task_bar.start_task(msg.ENGINE_TASK_NAME.format(engine=name), TaskType.ENGINE, target)

    @work(thread=True)
    def _run_engine_command(self, args: str) -> None:
        self._engine_command(args)

    def _engine_command(
        self,
        args: str,
        on_update: Callable[[DownloadProgress], None] | None = None,
        cancel: CancelSignal | None = None,
    ) -> EngineCommandResult:
        """Run an /engine command on a worker thread, show its result and return it."""
        from lilbee.cli.tui.engine_commands import announce, run_engine_command

        def on_retry(text: str) -> None:
            call_from_thread(self, self.notify, text, severity="warning")

        result = run_engine_command(args, on_update, on_retry, cancel)
        call_from_thread(self, announce, self.app, result)
        return result

    def _cmd_rebuild(self, _args: str) -> None:
        from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog

        def _on_confirm(confirmed: bool | None) -> None:
            if not confirmed:
                return
            self.run_sync(force_rebuild=True)

        self.app.push_screen(
            ConfirmDialog(msg.CMD_REBUILD_CONFIRM_TITLE, msg.CMD_REBUILD_CONFIRM_MESSAGE),
            _on_confirm,
        )

    def _cmd_reset(self, args: str) -> None:
        self.request_reset()

    def request_reset(self) -> None:
        """Public entry for the confirm-then-wipe flow (shared by /reset and the
        command palette), so callers don't reach into a private slash handler."""
        from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog

        def _on_confirm(confirmed: bool | None) -> None:
            if not confirmed:
                return
            from lilbee.app.reset import perform_reset

            try:
                result = perform_reset()
            except ResetRefusedError as exc:
                self.notify(str(exc), severity="warning")
                return
            except Exception as exc:
                log.warning("Reset failed", exc_info=True)
                self.notify(msg.CMD_RESET_FAILED.format(error=exc), severity="error")
                return

            # Reopen LanceDB against the now-empty data dir; keep providers loaded.
            reset_store()

            if result.skipped:
                self.notify(
                    msg.CMD_RESET_PARTIAL.format(skipped=len(result.skipped)),
                    severity="warning",
                )
            else:
                self.notify(msg.CMD_RESET_SUCCESS)

        self.app.push_screen(
            ConfirmDialog(msg.CMD_RESET_CONFIRM_TITLE, msg.CMD_RESET_CONFIRM_MESSAGE),
            _on_confirm,
        )

    def _cmd_set(self, args: str) -> None:
        if not args:
            return
        parts = args.split(None, 1)
        key = parts[0]
        value = parts[1] if len(parts) > 1 else ""

        if key not in SETTINGS_MAP:
            self.notify(msg.CMD_SET_UNKNOWN.format(key=key), severity="warning")
            return

        defn = SETTINGS_MAP[key]
        if not defn.writable and key not in CLEARABLE_MODEL_FIELDS:
            self.notify(msg.CMD_SET_READONLY.format(key=key), severity="warning")
            return
        clears = defn.nullable and value.lower() in ("none", "null", "")
        try:
            parsed: object
            if key in CLEARABLE_MODEL_FIELDS:
                parsed = "" if clears else value
            elif defn.type is bool:
                # The text goes to the shared write, which refuses what it cannot read.
                parsed = value
            elif clears:
                parsed = None
            else:
                if defn.choices and value not in defn.choices:
                    self.notify(
                        msg.CMD_SET_CHOICES.format(key=key, choices=", ".join(defn.choices)),
                        severity="error",
                    )
                    return
                try:
                    parsed = list_setting_value(value) if defn.type is list else defn.type(value)
                except (ValueError, TypeError):
                    self.notify(
                        msg.CMD_SET_TYPE_HINT.format(key=key, kind=_setting_type_hint(defn.type)),
                        severity="error",
                    )
                    return
            # Route through set_setting so settings_changed_signal subscribers
            # (model bar, scope chip, status bar) refresh.
            self._save_and_echo(key, defn, parsed)
        except (ValueError, TypeError) as exc:
            reason = _refusal_text(exc)
            self.notify(msg.CMD_SET_INVALID.format(key=key, error=reason), severity="error")

    def _save_and_echo(self, key: str, defn: SettingDef, parsed: object) -> None:
        """Save *parsed*, then echo it. A failed write toasts in set_setting and echoes nothing."""
        with_listed_ref(self.app, key, parsed, partial(self._write_and_echo, key, defn))

    def _write_and_echo(self, key: str, defn: SettingDef, parsed: object) -> None:
        if not self.app.set_setting(key, parsed):
            return
        shown = _set_echo(key, parsed, secret=defn.secret, show_stored=defn.type in (bool, list))
        self.notify(msg.CMD_SET_SUCCESS.format(key=key, value=shown))

    def _cmd_settings(self, _args: str) -> None:
        self.app.switch_view("Settings")

    def _cmd_profile(self, args: str) -> None:
        name = args.strip()
        if not name:
            self.app.open_profile_tab()
            return
        start_profile_switch(self.app, self, name, on_close=lambda: None)

    def _cmd_analyze(self, args: str) -> None:
        arg = args.strip()
        words: dict[str, Callable[[], None]] = {
            ANALYZE_OFF_ARG: self._hide_tip,
            ANALYZE_REPORT_ARG: lambda: open_report(self.app),
        }
        word = words.get(arg.lower())
        if word is not None:
            word()
            return
        directory = _whole_path(arg) if arg else None
        if directory is not None and not directory.is_dir():
            self.notify(msg.ANALYZE_NOT_A_FOLDER.format(path=directory), severity="error")
            return
        start_analysis(self.app, directory)

    def _hide_tip(self) -> None:
        run_profile_op(self, lambda: hide_tip(cfg.data_root), self._tip_hidden)

    def _tip_hidden(self, _result: None) -> None:
        self._arg_hint.refresh_tip()
        self.notify(msg.ANALYZE_TIP_HIDDEN)

    def _cmd_remember(self, args: str) -> None:
        """Run /remember in a worker so embedding the text never blocks the UI."""
        self._cmd_remember_worker(args)

    @work(thread=True, name="chat_cmd_remember", exit_on_error=False)
    def _cmd_remember_worker(self, raw: str) -> None:
        """Store the memory off the UI thread; notify the outcome back on it."""
        outcome = remember_from_input(raw)
        call_from_thread(self, self.notify, outcome.message, severity=outcome.severity)

    def _cmd_memories(self, _args: str) -> None:
        from lilbee.cli.tui.screens.memories import MemoriesScreen

        self.app.push_screen(MemoriesScreen())

    def _cmd_status(self, _args: str) -> None:
        self.app.switch_view("Status")

    def _cmd_theme(self, args: str) -> None:
        if not args:
            # Land in the prompt with the dropdown listing every theme.
            self.insert_slash_command("/theme")
            return
        if args not in DARK_THEMES:
            self.notify(
                msg.CMD_THEME_UNKNOWN.format(name=args, names=", ".join(DARK_THEMES)),
                severity="warning",
            )
            return
        self.app.set_theme(args)
        self.notify(msg.THEME_SET.format(name=args))

    def _cmd_version(self, _args: str) -> None:
        self.notify(msg.CHAT_VERSION.format(version=get_version()))

    def _cmd_wiki(self, _args: str) -> None:
        if not cfg.wiki:
            self.notify(msg.CMD_WIKI_DISABLED, severity="warning")
            return
        self.app.switch_view("Wiki")

    def _cmd_sessions(self, _args: str) -> None:
        self.app.call_later(self.app.action_toggle_sessions)

    def _read_active_session(self, no_session: str, gone: str) -> Session | None:
        """The active session as the store holds it, or None after telling the user why not."""
        if not cfg.sessions_enabled:
            self.app.notify_sessions_disabled()
            return None
        if self._session_id is None:
            self.notify(no_session, severity="warning")
            return None
        try:
            return get_services().session_store.get(self._session_id)
        except SessionNotFoundError:
            self.notify(gone, severity="warning")
            return None

    def _cmd_fork(self, _args: str) -> None:
        """Open the fork picker over the answers of the current session as the store holds it."""
        source = self._read_active_session(msg.FORK_NO_SESSION, msg.FORK_SESSION_GONE)
        if source is None:
            return
        points = fork_points(source.messages)
        if not points:
            self.notify(msg.FORK_NO_ANSWER, severity="warning")
            return
        self.app.push_screen(ForkPicker(points), partial(self._on_fork_picked, source))

    def _cmd_export_chat(self, args: str) -> None:
        """Write the current session as markdown to *args*, or to the working directory."""
        session = self._read_active_session(
            msg.EXPORT_CHAT_NO_SESSION, msg.EXPORT_CHAT_SESSION_GONE
        )
        if session is None:
            return
        try:
            path = write_session_markdown(session, args.strip() or ".")
        except OSError as exc:
            self.notify(msg.EXPORT_CHAT_FAILED.format(error=exc), severity="error")
            return
        self.notify(msg.EXPORT_CHAT_DONE.format(path=path))

    def _on_fork_picked(self, source: Session, message_count: int | None) -> None:
        """Fork *source* after the picked answer and switch to the fork with an empty input."""
        if message_count is None:
            return
        try:
            fork_id = get_services().session_store.fork(
                source.meta.id, message_count=message_count, origin=SessionOrigin.TUI
            )
        except SessionNotFoundError:
            self.notify(msg.FORK_SESSION_GONE, severity="warning")
            return
        except SessionOwnershipError as exc:
            self.notify(msg.FORK_FAILED.format(error=exc), severity="warning")
            return
        fork = self._load_session(fork_id)
        self.notify(msg.FORK_DONE.format(title=strip_control_characters(fork.meta.title)))
        self._set_input("")
        self._enter_insert_mode()
        self.offer_session_engine(fork)

    def _send_message(self, text: str) -> None:
        """Send a user message and stream the response, unless a turn is live."""
        from textual.css.query import NoMatches

        if self.streaming:
            self._notify_busy()
            return
        # A terminal without focus events never tells the app that another shell changed
        # config.toml, so each question checks the file before it reads cfg.
        self.app.adopt_external_settings()
        log = self._chat_log
        with contextlib.suppress(NoMatches):
            log.query_one("#chat-welcome", ChatWelcome).remove()
        question = UserMessage(text)
        log.mount(question)
        self._active_question = question

        # The assistant bubble owns its own ThinkingHeader animator until
        # the first reasoning or content token swaps it out.
        assistant_msg = AssistantMessage()
        log.mount(assistant_msg)
        # A fresh turn always follows its own answer, even if the user had
        # scrolled up during the previous response and released the anchor.
        log.anchor()

        turn = _Turn(
            text,
            assistant_msg,
            self._conversation_generation,
            self._session_id,
            scope=self._current_scope_value(),
        )
        self._turn = turn
        self.streaming = True
        self._stream_response(turn, self._current_chunk_type())

    def _current_scope_value(self) -> str:
        """The ScopeChip's selection, or "both" when the chip isn't mounted."""
        from textual.css.query import NoMatches

        from lilbee.cli.tui.widgets.scope_chip import ScopeChip

        try:
            chip = self.query_one("#scope-chip", ScopeChip)
        except NoMatches:
            return SearchScope.BOTH.value
        return chip.scope

    def _current_chunk_type(self) -> ChunkType | None:
        """Translate the ScopeChip selection into a ``chunk_type`` arg.

        Returns ``None`` for "both" (no filter) and the raw/wiki ``ChunkType``
        otherwise.
        """
        return scope_to_chunk_type(self._current_scope_value())

    @staticmethod
    def _open_session(store: SessionStore, first_text: str, scope: str) -> str:
        """Create a session, auto-title it, and return its id."""
        session_id = store.create(model_ref=cfg.chat_model, scope=scope)
        store.set_title(session_id, derive_title(first_text), TitleSource.AUTO)
        return session_id

    def _persist_user_turn(self, text: str, session_id: str | None, scope: str) -> str | None:
        """Append the message to *session_id*, opening a session (auto-titled) if none holds it.

        Returns the id of the session that holds the message, or None when sessions
        are off: the conversation stays live in memory but is never written to disk.
        """
        if not cfg.sessions_enabled:
            return None
        store = get_services().session_store
        message = SessionMessage(role=MessageRole.USER, content=text)
        if session_id is not None:
            try:
                store.add_message(session_id, message, surface=SessionOrigin.TUI)
                return session_id
            except SessionNotFoundError:
                # The session was deleted mid-chat (e.g. from the drawer);
                # open a fresh one so auto-save keeps working instead of crashing.
                log.debug("Session %s is gone; opening a new one", session_id)
        session_id = self._open_session(store, text, scope)
        store.add_message(session_id, message, surface=SessionOrigin.TUI)
        return session_id

    def _save_user_turn(self, turn: _Turn, session_id: str | None) -> str | None:
        """Save *turn*'s question beside its answer and return the session that holds it.

        *session_id* is the session the turn belongs to, None before its first save.
        The session becomes the active one only while the turn's conversation is
        still on screen. Worker thread; call it without the history lock held.
        """
        try:
            saved = self._persist_user_turn(turn.question, session_id, turn.scope)
        except (OSError, SessionOwnershipError) as exc:
            log.warning("Could not save the user turn", exc_info=True)
            call_from_thread(
                self, self.notify, msg.SESSIONS_SAVE_FAILED.format(error=exc), severity="error"
            )
            return None
        if saved is not None:
            with self._history_lock:
                if turn.generation == self._conversation_generation:
                    self._session_id = saved
        return saved

    def _save_assistant_turn(
        self, session_id: str | None, content: str, sources: list[SourceRef]
    ) -> None:
        """Persist the assistant turn, telling the user when the save fails. Worker thread."""
        try:
            self._persist_assistant_turn(session_id, content, sources)
        except (OSError, SessionOwnershipError) as exc:
            log.warning("Could not save the assistant turn", exc_info=True)
            call_from_thread(
                self, self.notify, msg.SESSIONS_SAVE_FAILED.format(error=exc), severity="error"
            )

    def _persist_assistant_turn(
        self, session_id: str | None, content: str, sources: list[SourceRef]
    ) -> None:
        """Append the assistant turn and its Sources list to *session_id*, the session
        its turn started in."""
        if session_id is None or not cfg.sessions_enabled:
            # Sessions switched off mid-conversation: the open session's id
            # outlives the setting, so the toggle is checked here as well.
            return
        # A concurrent delete of the active session must not crash the worker.
        with contextlib.suppress(SessionNotFoundError):
            get_services().session_store.add_message(
                session_id,
                message_with_refs(
                    MessageRole.ASSISTANT,
                    content,
                    tuple(StoredSourceRef(r.source, r.citation_number, r.locator) for r in sources),
                ),
                surface=SessionOrigin.TUI,
            )

    def resume_session(self, session_id: str) -> Session:
        """Load a saved session into the chat view, make it the active one, and focus the prompt."""
        session = self._load_session(session_id)
        self.focus_prompt()
        self.notify(msg.SESSIONS_RESUMED.format(title=strip_control_characters(session.meta.title)))
        return session

    def offer_session_engine(self, session: Session) -> None:
        """Offer the engine that the restored model of *session* needs and lacks."""
        model_ref = session.meta.model_ref
        if not model_ref or model_ref != cfg.chat_model:
            return
        if not get_services().registry.is_installed(model_ref):
            return
        offer_missing_engine(
            self.app,
            "chat_model",
            model_ref,
            partial(self._keep_restored_engine, model_ref),
            failure_hint=None,
        )

    @work(thread=True, exit_on_error=False)
    def _keep_restored_engine(self, model_ref: str) -> None:
        """Save the engine of the restored model and load it; the chat model is not written."""
        try:
            engine_service.save_pick(model_ref, WorkerRole.CHAT)
        except engine_service.EngineNotSavedError as exc:
            call_from_thread(self.app, self.app.notify, str(exc), severity="error")
        except engine_service.EngineNotAppliedError as exc:
            call_from_thread(self.app, self.app.notify, str(exc), severity="warning")
        if (services := peek_services()) is not None:
            services.reload_role(WorkerRole.CHAT)
        call_from_thread(self.app, self.app.publish_settings, ["chat_model"])

    def _load_session(self, session_id: str) -> Session:
        """Replace the conversation with a saved session's transcript and summary."""
        session = get_services().session_store.get(session_id)
        self._reset_conversation()
        self._session_id = session_id
        for message in session.messages:
            self._render_restored_message(message)
        # Load the whole transcript and the summary it was compacted with. What
        # does not fit is folded into the summary by _compact_history on the next
        # turn, off the UI thread; windowing it away here would silently lose the
        # turns between the stored summary and the window, which is precisely
        # what a resumed conversation must not do.
        loaded: list[ChatMessage] = [
            {"role": message.role.value, "content": message.content} for message in session.messages
        ]
        with self._history_lock:
            self._history = loaded
            self._summary = session.summary
        self._restore_session_model(session.meta.model_ref)
        self._refresh_context_usage()
        self._chat_log.scroll_end(animate=False)
        return session

    def _restore_chat_model(self, model_ref: str) -> None:
        """Set the checked chat model of a reopened conversation."""
        if apply_active_model(self.app, "chat_model", model_ref) is not None:
            self.app.model_picks.set_at_once("chat_model")

    def _restore_session_model(self, model_ref: str) -> None:
        """Switch to the session's chat model if it is still installed.

        A conversation records the model it used, but that model may have been
        deleted since. Restoring a missing ref would be rejected by the model
        boundary with a scary error, so only switch when the model is installed;
        otherwise keep the current model and say the original is gone.
        """
        if not model_ref or model_ref == cfg.chat_model:
            return
        if get_services().registry.is_installed(model_ref) or _served_by_added_server(model_ref):
            with_listed_ref(self.app, "chat_model", model_ref, self._restore_chat_model)
        else:
            self.notify(
                msg.SESSIONS_MODEL_UNAVAILABLE.format(model=model_ref, current=cfg.chat_model),
                severity="warning",
            )

    @property
    def session_id(self) -> str | None:
        """The saved session this conversation persists to, or None before the first turn."""
        return self._session_id

    def start_new_conversation(self) -> None:
        """Clear the conversation, open a fresh session on the next turn, and focus the prompt."""
        self._reset_conversation()
        self.focus_prompt()
        self.notify(msg.SESSIONS_NEW)

    def _render_restored_message(self, message: SessionMessage) -> None:
        """Mount a completed message widget for a resumed turn."""
        log = self._chat_log
        if message.role == MessageRole.USER:
            log.mount(UserMessage(strip_control_characters(message.content, keep_lines=True)))
            return
        # Constructed complete, not appended-to after mounting: mount() is async,
        # so append_content/finish would both no-op against a content widget that
        # compose has not built yet, and the answer would render empty.
        text, sources = message_sources(message)
        log.mount(
            AssistantMessage(
                content=strip_control_characters(text, keep_lines=True), sources=sources
            )
        )

    @work(thread=True, group=_TURN_WORKER_GROUP)
    def _stream_response(self, turn: _Turn, chunk_type: ChunkType | None) -> None:
        """Run *turn* on a background thread and end it, whatever happens."""
        try:
            self._do_stream_response(turn, chunk_type)
        finally:
            post_from_thread(self, _TurnEnded(turn))

    def _do_stream_response(self, turn: _Turn, chunk_type: ChunkType | None) -> None:
        """Stream the answer to *turn*'s question and save it. Worker thread."""
        response_parts: list[str] = []
        stream: Any = None
        try:
            if not self._await_chat_engine(turn) or self._turn_stopped(turn):
                return
            if not self._admit_turn_from_thread(turn):
                return
            self._compact_history(turn.session_id, turn.generation, turn.stop)
            if self._turn_stopped(turn):
                return
            with self._history_lock:
                # [:-1] drops the question, which ask_stream takes separately.
                recent = self._history[:-1]
                summary = self._summary
            history_snapshot = prompt_history(
                recent,
                summary,
                max_tokens=self._history_budget(),
                count=functools.partial(
                    get_services().provider.count_chat_text_tokens, cancel=turn.stop
                ),
            )
            stream = get_services().searcher.ask_stream(
                turn.question,
                history=history_snapshot,
                chunk_type=chunk_type,
                cancel=turn.stop,
            )
            self._consume_stream(stream, turn, response_parts)
        except EmbeddingModelMismatchError as exc:
            with contextlib.suppress(Exception):
                call_from_thread(self, self._on_embedding_mismatch, exc, turn.question, turn.widget)
        except Exception as exc:
            log.debug("Stream error", exc_info=True)
            # A stop ends the model request, which surfaces here as an error;
            # the turn's end already says it was cancelled.
            if not self._turn_stopped(turn):
                with contextlib.suppress(Exception):
                    call_from_thread(self, turn.widget.append_content, _stream_error_text(exc))
        finally:
            close_stream(stream)
            turn.answer = "".join(response_parts)
            self._save_turn(turn)

    def _admit_turn_from_thread(self, turn: _Turn) -> bool:
        """Ask the UI thread to admit *turn*; False when it refuses or the app is gone."""
        return bool(call_from_thread(self, self._admit_turn, turn))

    def _admit_turn(self, turn: _Turn) -> bool:
        """Add *turn*'s question to the history. UI thread."""
        if turn.stop.is_set() or turn.generation != self._conversation_generation:
            return False
        with self._history_lock:
            self._history.append({"role": "user", "content": turn.question})
        return True

    @staticmethod
    def _turn_stopped(turn: _Turn) -> bool:
        """Whether *turn* was asked to stop, or Textual is tearing its worker down."""
        if turn.stop.is_set():
            return True
        try:
            return _get_worker().is_cancelled
        except NoActiveWorker:
            return False

    def _await_chat_engine(self, turn: _Turn) -> bool:
        """Hold the stream until the engine can serve, painting the load into *turn*'s bubble.

        The default lifecycle loads the engine on demand, so the first prompt of
        a session usually lands here: the answer bubble's thinking row carries the
        live load phase instead of the input locking up. Worker thread. Returns
        False once the turn was stopped or the load failed, with any failure
        already rendered into the bubble.
        """
        from lilbee.app.placement import (
            chat_engine_ready,
            chat_warm_advice,
            chat_warm_error,
            request_engine_warm,
            size_unknown_notices,
            wait_chat_ready,
        )

        # Build the container if nothing holds it (a settings change resets it);
        # readiness is probed via peek_services, which never builds, so without
        # this a prompt sent into the gap would report a dead engine instead of
        # lazily rebuilding the way ask_stream always has.
        get_services()
        if chat_engine_ready():
            return True
        # A failed boot warm leaves nothing in flight; this restarts the engine
        # so the prompt waits out a fresh load instead of bouncing.
        request_engine_warm()
        self._show_warm_tip_once()
        widget = turn.widget

        def _paint(snapshot: WarmProgress) -> None:
            self._tell_low_memory()
            with contextlib.suppress(Exception):
                call_from_thread(self, widget.set_thinking_status, _engine_status_text(snapshot))

        # Label the wait before the chat warm stamps its first phase: another
        # role loading first (embed on a cold start) leaves the tracker silent
        # for many seconds, and a bare scanner reads as a hang.
        with contextlib.suppress(Exception):
            call_from_thread(self, widget.set_thinking_status, msg.ENGINE_WARMING)
        ready = wait_chat_ready(on_progress=_paint, should_abort=lambda: self._turn_stopped(turn))
        self._tell_low_memory()
        if ready:
            with contextlib.suppress(Exception):
                call_from_thread(self, widget.set_thinking_status, "")
            for notice in size_unknown_notices(WorkerRole.CHAT):
                call_from_thread(self, self.notify, notice, severity="warning")
            return True
        if self._turn_stopped(turn):
            return False
        error = chat_warm_error()
        if error is None:
            text = msg.ENGINE_NOT_READY
        else:
            hint = _MODEL_HINTS.get(chat_warm_advice())
            failed = msg.ENGINE_LOAD_FAILED.format(error=error)
            text = failed if hint is None else f"{failed}\n{hint}"
        with contextlib.suppress(Exception):
            call_from_thread(self, widget.append_content, text)
        return False

    def _tell_low_memory(self) -> None:
        """Read the roles short of memory and hand them to the UI thread. Worker thread."""
        from lilbee.app.placement import low_memory_roles

        short = low_memory_roles()
        if short:
            call_from_thread(self, self._toast_low_memory, short)

    def _toast_low_memory(self, short_roles: tuple[LowMemoryRole, ...]) -> None:
        """Toast each role and model once. UI thread, so two waits cannot both toast one."""
        for short in short_roles:
            if (short.role, short.model) not in self._low_memory_told:
                self._low_memory_told.add((short.role, short.model))
                self.notify(short.notice, severity="warning")

    def _show_warm_tip_once(self) -> None:
        """Toast the keep-warm tip on the session's first cold-engine wait. Worker thread."""
        if cfg.keep_engine_warm or self._warm_tip_shown:
            return
        self._warm_tip_shown = True
        with contextlib.suppress(Exception):
            call_from_thread(self, self.notify, msg.ENGINE_WARM_TIP, timeout=8)

    def _maybe_extract_memories(self, question: str, answer: str) -> None:
        """Spawn auto-extraction for the finished turn, when enabled and idle.

        Runs on the main thread (scheduled from the stream worker). Skips while
        indexing so the extraction's embed call never contends with a sync.
        """
        from lilbee.app.memory import auto_extract_enabled

        if not answer or not auto_extract_enabled() or self._indexing_active():
            return
        self._extract_memories_worker(question, answer)

    def _indexing_active(self) -> bool:
        """True while a sync/add/import/wiki task is running (embed worker is busy).

        Wiki counts: a build embeds citations and a draft accept re-chunks and
        re-indexes the page it publishes.
        """
        from lilbee.cli.tui.task_queue import TaskType

        busy = {
            TaskType.SYNC.value,
            TaskType.ADD.value,
            TaskType.IMPORT.value,
            TaskType.WIKI.value,
        }
        return any(task.task_type in busy for task in self._task_bar.queue.active_tasks)

    @work(thread=True, name="chat_memory_extract", exit_on_error=False)
    def _extract_memories_worker(self, question: str, answer: str) -> None:
        """Extract durable memories off the UI thread; notify how many landed."""
        from lilbee.app.memory import auto_extract

        stored = auto_extract(question, answer)
        if stored:
            call_from_thread(self, self.notify, msg.MEMORY_AUTO_EXTRACTED.format(count=len(stored)))

    def _on_embedding_mismatch(
        self, exc: EmbeddingModelMismatchError, question: str, widget: AssistantMessage
    ) -> None:
        """Offer to adopt the index's embedder (same dim) or explain the rebuild path."""
        if isinstance(exc, EmbeddingEngineChangedError):
            widget.append_content(msg.in_app(str(exc)))
            return
        if not exc.dims_match:
            widget.append_content(msg.EMBED_ADOPT_REBUILD_NOTICE.format(dim=exc.persisted_dim))
            return
        widget.append_content(msg.EMBED_ADOPT_NOTICE.format(model=exc.persisted_model))
        from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog

        self.app.push_screen(
            ConfirmDialog(
                msg.EMBED_ADOPT_CONFIRM_TITLE,
                msg.EMBED_ADOPT_CONFIRM_MESSAGE.format(model=exc.persisted_model),
            ),
            lambda ok: self._on_adopt_confirm(ok, exc.persisted_model, question),
        )

    def _on_adopt_confirm(self, confirmed: bool | None, ref: str, question: str) -> None:
        """Run the adopt+retry in a worker thread, or report the cancellation."""
        if not confirmed:
            self.notify(msg.EMBED_ADOPT_CANCELLED)
            return
        self.notify(msg.EMBED_ADOPTING.format(model=ref))
        self._adopt_and_retry(ref, question)

    @work(thread=True)
    def _adopt_and_retry(self, ref: str, question: str) -> None:
        """Schedule the adopt+retry on a worker thread (pull may be slow)."""
        self._do_adopt_and_retry(ref, question)

    def _do_adopt_and_retry(self, ref: str, question: str) -> None:
        """Switch to embedder *ref* (downloading if needed), then re-ask. Worker thread."""
        from lilbee.app.models import adopt_embedder

        try:
            result = adopt_embedder(ref)
        except Exception as exc:  # surfaced to the user, never silently swallowed
            log.debug("Embedder adopt failed", exc_info=True)
            call_from_thread(
                self, self.notify, msg.EMBED_ADOPT_FAILED.format(error=exc), severity="error"
            )
            return
        call_from_thread(self, self.notify, msg.EMBED_ADOPTED.format(model=ref))
        if result.warning is not None:
            call_from_thread(self, self.notify, result.warning, severity="warning", timeout=10)
        if result.reindex_required:  # the re-asked question would meet the same refusal
            call_from_thread(self, self._offer_adopted_rebuild)
            return
        call_from_thread(self, self._send_message, question)

    def _offer_adopted_rebuild(self) -> None:
        """Offer the rebuild an adopted embedder still needs."""
        self.app.offer_rebuild(msg.SETTINGS_REINDEX_MESSAGE)

    def _consume_stream(self, stream: Any, turn: _Turn, response_parts: list[str]) -> None:
        """Pull tokens off *stream* into *turn*'s bubble, batching UI updates to ~50 ms windows."""
        widget = turn.widget
        reason_buf: list[str] = []
        content_buf: list[str] = []
        timings = _StreamTimings(last_flush=time.monotonic())

        def flush() -> None:
            if reason_buf:
                call_from_thread(self, widget.append_reasoning, "".join(reason_buf))
                reason_buf.clear()
            if content_buf:
                call_from_thread(self, widget.append_content, "".join(content_buf))
                content_buf.clear()

        try:
            for token in stream:
                if self._turn_stopped(turn):
                    break
                try:
                    if isinstance(token, RetrievalNotice):
                        self._show_retrieval_notice(widget, token)
                        continue
                    if isinstance(token, AnswerSources):
                        # Shown under the answer, saved beside it: never part of its text.
                        turn.source_refs = token.refs()
                        # The links resolve here, on the worker: a wiki source reads the store.
                        urls = source_file_urls(turn.source_refs)
                        call_from_thread(self, widget.show_sources, turn.source_refs, urls)
                        continue
                    self._buffer_token(token, reason_buf, content_buf, response_parts)
                    self._maybe_flush(flush, timings)
                except Exception:
                    break  # App shutting down (Ctrl-C) -- stop streaming
        finally:
            # A stream that raises still shows the text that came before the error.
            with contextlib.suppress(Exception):
                flush()

    def _show_retrieval_notice(self, widget: Any, notice: RetrievalNotice) -> None:
        """Show the rewritten query in the status row and a toast for each failed search step."""
        if notice.query is not None:
            call_from_thread(
                self, widget.set_thinking_status, msg.SEARCHING_FOR.format(query=notice.query)
            )
        for warning in notice.degraded:
            call_from_thread(self, self.notify, warning.line, severity="warning")

    @staticmethod
    def _buffer_token(
        token: Any,
        reason_buf: list[str],
        content_buf: list[str],
        response_parts: list[str],
    ) -> None:
        """Append *token* to the right buffer; record response content for history."""
        if token.is_reasoning:
            reason_buf.append(token.content)
        elif token.content:
            # The saved session keeps the shared wording; only the display has the app's.
            response_parts.append(token.content)
            content_buf.append(msg.in_app(token.content))

    def _maybe_flush(self, flush: Callable[[], None], timings: _StreamTimings) -> None:
        """Run *flush* on its interval. The chat log is anchored, so Textual
        keeps the answer's tail in view as it grows without a scroll of ours.
        """
        now = time.monotonic()
        if now - timings.last_flush >= _STREAM_FLUSH_INTERVAL:
            flush()
            timings.last_flush = now

    def _save_turn(self, turn: _Turn) -> None:
        """Add *turn*'s answer to the history and its session. Worker thread.

        The question and the answer are saved together, so a turn that ends with no
        answer leaves nothing in the history or the session. The turn joins the
        history only while its conversation is still on screen; it is saved to the
        turn's session either way.
        """
        with self._history_lock:
            current = turn.generation == self._conversation_generation
            if not turn.answer:
                if current:
                    self._withdraw_question(turn)
                return
            # A resume or /clear mid-answer replaced the conversation; the
            # answer belongs to the one that is gone.
            if current:
                self._history.append({"role": "assistant", "content": turn.answer})
            session_id = turn.session_id
            summary = self._summary if current else ""
        opened = session_id is None
        session_id = self._save_user_turn(turn, session_id)
        if opened and session_id and summary:
            # Sessions went on mid-chat: the fold of this turn had no session to
            # save its notes to, so they join the session this turn opened.
            self._save_notes(session_id, summary)
        # No trim here: the next turn compacts before it builds its prompt, so
        # trimming now would drop turns without folding them in.
        self._save_assistant_turn(session_id, turn.answer, turn.source_refs)

    def _withdraw_question(self, turn: _Turn) -> None:
        """Take *turn*'s unanswered question back out of the history. History lock held."""
        if self._history and self._history[-1] == {"role": "user", "content": turn.question}:
            self._history.pop()

    @on(_TurnEnded)
    def _on_turn_ended(self, event: _TurnEnded) -> None:
        """Drop the busy flag first, then finish the turn's bubble if it is on screen."""
        turn = event.turn
        self._turn = None
        self.stopping = False
        self.streaming = False
        self._maybe_extract_memories(turn.question, turn.answer)
        if turn.generation == self._conversation_generation:
            self._show_turn_end(turn)

    def _show_turn_end(self, turn: _Turn) -> None:
        """Finish *turn*'s bubble, its cancel note, the context chip and the search toast."""
        if turn.stop.is_set():
            turn.widget.append_content(msg.STREAM_CANCELLED)
        turn.widget.finish()
        if not turn.answer:
            return
        self._refresh_context_usage()
        if cfg.chat_mode == ChatMode.SEARCH.value and not turn.source_refs:
            self._notify_no_results_if_search_ready()

    @work(thread=True, exit_on_error=False)
    def _notify_no_results_if_search_ready(self) -> None:
        """Probe embedding readiness off the UI thread, then toast on the UI thread."""
        if self._embedding_ready() and not _get_worker().is_cancelled:
            call_from_thread(self, self._notify_no_results)

    def _notify_no_results(self) -> None:
        self.notify(msg.CHAT_MODE_SEARCH_NO_RESULTS, severity="warning")

    @staticmethod
    def _history_budget() -> int:
        """Token budget for everything this conversation carries into the prompt."""
        return history_budget(cfg.chat_n_ctx_target)

    def _compact_history(
        self, session_id: str | None, generation: int, cancel: CancelSignal | None = None
    ) -> None:
        """Fold turns that no longer fit into the rolling summary. Worker thread only.

        Runs before a prompt is built rather than after a turn lands, so the
        summary is always current with what is about to be sent, and a resumed
        conversation compacts what it cannot carry instead of dropping it.

        The summarizing model call is slow, so it happens without the lock held;
        only the known prefix is removed afterwards, which stays correct if the
        user sends another turn meanwhile. The result applies only while
        *generation* is still the conversation on screen, and the summary is
        saved to *session_id*, the session the turn started in.
        """
        with self._history_lock:
            history = list(self._history)
            summary = self._summary
        budget = self._history_budget()
        if not cfg.chat_compaction:
            # Default path, deliberately free: prune exactly to the limit, no
            # model call. The summary is charged against the same budget so a
            # session compacted on earlier hardware still carries its notes.
            reserved = sum(estimate_message_tokens(m) for m in summary_messages(summary))
            dropped = overflow(
                history,
                max_tokens=max(1, budget - reserved),
                count=functools.partial(
                    get_services().provider.count_chat_text_tokens, cancel=cancel
                ),
            )
            if not dropped:
                return
            with self._history_lock:
                if generation != self._conversation_generation:
                    return
                del self._history[: len(dropped)]
            call_from_thread(self, self._on_history_trimmed, len(dropped))
            return
        # Compaction on: fire early, clear deep (see COMPACT_TRIGGER_FRACTION).
        count = functools.partial(get_services().provider.count_chat_text_tokens, cancel=cancel)
        if not compaction_due(history, summary, max_tokens=budget, count=count):
            return
        dropped = foldable(history)
        if not dropped:
            # Nothing but the tail, and it alone fills the budget. Folding it
            # would summarize the very turn being answered; prompt_history windows
            # it instead.
            return
        # Condensing blocks this turn on a model call: seconds on a GPU, tens of
        # seconds on a CPU-only host. An unannounced pause that long is
        # indistinguishable from a hang, so say what is happening first.
        call_from_thread(self, self._set_compacting, True)
        try:
            result = get_services().searcher.summarize_history(dropped, summary, cancel=cancel)
        finally:
            call_from_thread(self, self._set_compacting, False)
        with self._history_lock:
            if generation != self._conversation_generation:
                # A resume or /clear replaced the conversation during the model
                # call; the fold belongs to the one that is gone.
                return
            del self._history[: len(dropped)]
            self._summary = result.summary
        if session_id and result.summary and cfg.sessions_enabled:
            # A summary for a session deleted mid-chat is not worth a crash; the
            # next user turn reopens one and re-summarizes from there. The
            # toggle is re-checked because the fold keeps working in memory
            # after sessions go off, but must not reach the disk.
            self._save_notes(session_id, result.summary)
        call_from_thread(self, self._on_history_compacted, result.condensed, result.stranded)

    def _save_notes(self, session_id: str, summary: str) -> None:
        """Save *summary* as *session_id*'s notes, telling the user when the save fails.

        A session deleted mid-chat is ignored. A failed write (a full disk)
        keeps the notes in memory only. Worker thread.
        """
        try:
            with contextlib.suppress(SessionNotFoundError):
                get_services().session_store.set_summary(session_id, summary)
        except OSError as exc:
            log.warning("Could not save the notes of the earlier turns", exc_info=True)
            call_from_thread(
                self, self.notify, msg.SESSIONS_SAVE_FAILED.format(error=exc), severity="error"
            )

    def _set_compacting(self, compacting: bool) -> None:
        """Flip the chip into (or out of) its condensing state. Main thread only."""
        with contextlib.suppress(NoMatches):
            self.query_one("#context-chip", ContextChip).compacting = compacting

    def _refresh_context_usage(self) -> None:
        """Measure the history off the UI thread and push it to the chip. Main thread only."""
        self._measure_context_usage()

    @work(exclusive=True, group=_CONTEXT_USAGE_GROUP, exit_on_error=False)
    async def _measure_context_usage(self) -> None:
        """Count the history the next request carries, and show its share of the budget.

        Only the count runs on a thread. A newer measure cancels this task at the await,
        so an older count never reaches the chip.
        """
        self._show_context_usage(*await asyncio.to_thread(self._count_context_usage))

    def _count_context_usage(self) -> tuple[float, bool, int]:
        """The history's share of the budget, whether an engine counted it, and its conversation.

        Blocking: call it from a thread. The count is asked only of a serving engine,
        so the chip never starts one.
        """
        with self._history_lock:
            history = list(self._history)
            summary = self._summary
            generation = self._conversation_generation
        budget = self._history_budget()
        count: TextCount | None = None
        if placement.chat_engine_ready():
            count = get_services().provider.count_chat_text_tokens
        size = carried_size(history, summary, above=budget * QUIET_BELOW, count=count)
        return size.tokens / max(1, budget), size.counted, generation

    def _show_context_usage(self, usage: float, counted: bool, generation: int) -> None:
        """Set the chip, unless the conversation that was measured is gone. Main thread only."""
        if generation != self._conversation_generation:
            return
        with contextlib.suppress(NoMatches):
            chip = self.query_one("#context-chip", ContextChip)
            chip.estimated = not counted
            chip.usage = usage

    def _mark_context_boundary(self, *titles: str) -> None:
        """Draw rules in the log where the model's view of the chat changed.

        A rich Rule, not a hand-drawn "-- text --": it draws the line out to the
        full width itself, which is what makes it read as a boundary rather than
        as another message. Guarded because the worker can land this after the
        user has navigated off the chat screen.
        """
        # mount() is async: the anchor may not be in the log yet, and mounting
        # before a non-child raises. Appending reads fine in that race.
        anchor = self._active_question
        if anchor is not None and not anchor.is_mounted:
            anchor = None
        with contextlib.suppress(NoMatches):
            for title in titles:
                rule = Static(
                    Rule(title=title, characters="─", style="dim"),
                    classes="compaction-marker",
                )
                if anchor is None:
                    self._chat_log.mount(rule)
                else:
                    self._chat_log.mount(rule, before=anchor)

    def _on_history_trimmed(self, dropped: int) -> None:
        """Mark where turns left the model's view with nothing standing in for them.

        The compaction-off path. Same rule as compaction so the log reads
        consistently, different words because nothing was summarized.
        """
        self._refresh_context_usage()
        self._mark_context_boundary(msg.CHAT_TRIMMED.format(count=dropped))
        with contextlib.suppress(NoMatches):
            self.notify(msg.CHAT_TRIMMED_TOAST, severity="warning")

    def _on_history_compacted(self, condensed: int, stranded: int) -> None:
        """Mark where the model's memory of this conversation turns into a summary.

        Styling lives in chat.tcss under .compaction-marker. Guarded because the
        worker can land this after the user navigated off the chat screen.

        Stranded turns get their own line: they are gone from the model's view
        with nothing standing in for them, and a user whose model has forgotten
        something is owed the reason rather than left to infer it.
        """
        self._refresh_context_usage()
        titles = [msg.CHAT_COMPACTED.format(count=condensed)]
        if stranded:
            titles.append(msg.CHAT_COMPACTION_STRANDED.format(count=stranded))
        self._mark_context_boundary(*titles)
        with contextlib.suppress(NoMatches):
            self.notify(
                msg.CHAT_COMPACTED_STRANDED_TOAST if stranded else msg.CHAT_COMPACTED_TOAST,
                severity="warning",
            )

    def action_scroll_up(self) -> None:
        self._chat_log.scroll_page_up()

    def action_scroll_down(self) -> None:
        self._chat_log.scroll_page_down()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Keep the footer honest about mode-dependent bindings.

        - ``cancel_stream`` (Ctrl+C) only does something while streaming in
          INSERT mode; otherwise the App's Quit binding takes the slot.
        """
        if action == "cancel_stream":
            return self.streaming and not self.stopping and self._insert_mode
        if action in _MODE_ACTIONS:
            # A focused drawer keeps the mode keys for its own bindings.
            if self._focus_in_drawer():
                return False
            return action == "enter_normal_mode" or self._leaves_normal_mode(action)
        if action == "enter_model_strip":
            # NORMAL mode parks the cursor on the transcript, and that is the
            # only place these letters are free. Stated as where they DO apply,
            # so a drawer, a dialog or any later focus target keeps its own
            # letters without having to be named here.
            focused = self.focused
            return focused is not None and focused.id == "chat-log"
        return super().check_action(action, parameters)

    def action_enter_normal_mode(self) -> None:
        """Esc dismisses the overlay if visible; otherwise drops into NORMAL mode."""
        overlay = self._completion_overlay
        if overlay.is_visible:
            # Revert any previewed candidate back to what the user typed.
            if self._completion_origin is not None and self._chat_input.value != (
                self._completion_origin
            ):
                self._set_input(self._completion_origin)
            self._completion_origin = None
            overlay.hide()
            # Backing out of the command list leaves nothing worth keeping in
            # a lone slash, and it would hijack the next message as /word.
            if self._chat_input.value.strip() == "/":
                self._set_input("")
            return
        if isinstance(self.focused, Select) or self._focus_in_model_bar():
            # Leaving the model strip should put us back in INSERT so the
            # user can type their next prompt; routing through the helper
            # makes sure can_focus is re-enabled.
            self._enter_insert_mode()
            return
        self._insert_mode = False
        # Make the chat input unfocusable in NORMAL mode so Tab traversal
        # skips past it AND a programmatic focus restore (modal close,
        # screen pop) cannot land on it. The user re-enters INSERT
        # explicitly via i/a/o/Enter or by clicking the input.
        self._chat_input.can_focus = False
        self.set_focus(self._chat_log)
        self._update_input_style()

    def action_cancel_stream(self) -> None:
        """Stop the live answer. Bound to Ctrl+C from INSERT mode."""
        self._stop_turn()

    def _stop_turn(self) -> None:
        """Set the stop of the live turn, which ends its model requests and no other one.

        The body sees the stop at the engine wait, before and after the fold,
        between tokens and in its error branch. The turn stays busy until its
        worker ends it.
        """
        turn = self._turn
        if turn is None:
            return
        turn.stop.set()
        self.stopping = True

    def apply_model_change(self) -> None:
        """Swap to the new chat model without freezing the UI or losing an answer.

        Reloading the fleet for the new model is a multi-second restart, so it
        runs in a thread worker instead of on the event loop. The worker reloads
        only the chat role; the provider retires any still-busy client across the
        restart and serializes overlapping reloads, so the worker can start at
        once without waiting for other workers.

        A switch requested mid-answer is queued, not applied: restarting the chat
        server under a live stream kills the answer being read. The queued switch
        runs on leaving the streaming state, so it covers a finished, cancelled
        and cleared answer alike.
        """
        if self.swapping_model:
            # A swap is already loading; a second one (rapid /model, or the model
            # bar re-clicked while the input is disabled) would spawn a duplicate
            # worker and a duplicate completion toast. The in-flight reload already
            # coalesces onto the latest cfg, so ignore the re-entry.
            self.notify(msg.CHAT_MODEL_SWITCHING, severity="warning", timeout=3)
            return
        if self.streaming:
            from lilbee.catalog.formatting import display_label_for_ref

            # cfg already holds the new ref, so a second queued switch needs no
            # extra state.
            self._model_switch_queued = True
            self.app.notify(
                msg.MODEL_SWAP_QUEUED.format(name=display_label_for_ref(cfg.chat_model))
            )
            return
        self.swapping_model = True
        self.app.notify(msg.MODEL_SWAP_APPLYING)
        self._reload_chat_model_worker()

    def _apply_input_busy_state(self, *, refocus: bool = True) -> None:
        """Disable the chat input while a swap or placement reload is loading, and
        say why in the placeholder so a person is never left facing a dead input
        with no explanation.

        Restores focus and the default placeholder when the fleet is idle again so
        the user can type without re-clicking the input that was disabled out from
        under them. Guarded because the unblock can fire (via ``call_from_thread``
        or a bubbled message) after the user navigated away and the input is no
        longer mounted.
        """
        no_model = not self.app.chat_is_ready
        busy = self.swapping_model or self.reloading_placement
        with contextlib.suppress(NoMatches):
            inp = self._chat_input
            inp.disabled = busy
            if no_model:
                inp.placeholder = msg.CHAT_INPUT_NO_MODEL
            elif self.swapping_model:
                from lilbee.catalog.formatting import display_label_for_ref

                inp.placeholder = msg.CHAT_INPUT_SWITCHING.format(
                    name=display_label_for_ref(cfg.chat_model)
                )
            elif self.reloading_placement:
                inp.placeholder = msg.CHAT_INPUT_RELOADING
            elif self.engine_load is _EngineLoad.LOADING:
                inp.placeholder = msg.CHAT_INPUT_ENGINE_LOADING
            elif self.engine_load is _EngineLoad.FAILED:
                inp.placeholder = msg.CHAT_INPUT_ENGINE_FAILED
            else:
                inp.placeholder = msg.CHAT_INPUT_PLACEHOLDER_DEFAULT
            if refocus and not busy and self._insert_mode:
                self.set_focus(inp)

    def watch_swapping_model(self, swapping: bool) -> None:
        self._apply_input_busy_state()

    def watch_reloading_placement(self, reloading: bool) -> None:
        self._apply_input_busy_state()

    def watch_engine_load(self, load: _EngineLoad) -> None:
        self._apply_input_busy_state()

    def on_fleet_body_placement_reloading(self, event: FleetBody.PlacementReloading) -> None:
        """Hold chat submissions while the Fleet drawer reloads the fleet.

        When the drawer gives the focus back to its own control at the end, the
        input does not take it first.
        """
        self._placement_reloads += 1 if event.active else -1
        self.set_reactive(ChatScreen.reloading_placement, self._placement_reloads > 0)
        self._apply_input_busy_state(refocus=not event.restores_focus)

    @work(thread=True, name=_MODEL_SWAP_WORKER, exit_on_error=False)
    def _reload_chat_model_worker(self) -> None:
        """Reload the chat role and warm the new model before unblocking the input.

        ``reload_role(wait=True)`` re-plans and restarts the fleet for the new chat
        model (retrieval is untouched) and returns once the proxy is back up. The
        model is then warmed here rather than deferred to the user's next prompt:
        ``request_engine_warm`` drives the load and populates the provider warm
        tracker, which the task-bar footer renders (spinner, model, phase), and
        ``wait_chat_ready`` holds the input disabled until the model actually
        serves -- so the switch never hands back a live input in front of a model
        that has not loaded. The provider serializes overlapping reloads, so a
        rapid second swap coalesces onto the latest cfg.
        """
        from lilbee.app.placement import (
            chat_warm_error,
            request_engine_warm,
            wait_chat_ready,
        )

        worker = _get_worker()
        try:
            get_services().reload_role(WorkerRole.CHAT, wait=True)
            request_engine_warm()
            ready = wait_chat_ready(
                on_progress=lambda _snapshot: self._tell_low_memory(),
                should_abort=lambda: worker.is_cancelled,
            )
            self._tell_low_memory()
        except Exception as exc:  # any reload failure becomes a toast, never a crash
            call_from_thread(self, self._on_model_swap_failed, str(exc))
            return
        if worker.is_cancelled:
            return
        error = None if ready else chat_warm_error()
        if error:
            call_from_thread(self, self._on_model_swap_failed, error)
        else:
            call_from_thread(self, self._on_model_swapped)

    def _on_model_swapped(self) -> None:
        """Main-thread completion: unblock the input and confirm the new model."""
        from lilbee.catalog.formatting import display_label_for_ref

        self.swapping_model = False
        # The swap waited for the engine to serve, so an earlier load failure is stale.
        self.engine_load = _EngineLoad.READY
        self._refresh_context_usage()
        self.app.notify(msg.MODEL_SWAP_DONE.format(name=display_label_for_ref(cfg.chat_model)))

    def _on_model_swap_failed(self, error: str) -> None:
        """Main-thread failure: unblock the input and surface the error."""
        self.swapping_model = False
        self.app.notify(msg.MODEL_SWAP_FAILED.format(error=error), severity="error")

    @on(Markdown.LinkClicked)
    def _open_answer_link(self, event: Markdown.LinkClicked) -> None:
        """Open a link clicked in an answer: ``file:`` citations open in the OS
        default app for the file type; web links open in the browser."""
        event.stop()
        if event.href.startswith("file://"):
            self._open_file_link(event.href)
        else:
            self.app.open_url(event.href)

    @work(thread=True, name="open_file_link", exit_on_error=False)
    def _open_file_link(self, href: str) -> None:
        """Open a ``file:`` link off the UI thread and tell the user when it is refused."""
        try:
            notice = LINK_REFUSAL_NOTICES.get(open_local_file(href))
        except Exception:
            log.exception("Could not open link: %s", href)
            call_from_thread(self, self.notify, msg.LINK_OPEN_FAILED, severity="error")
            return
        if notice is not None:
            call_from_thread(self, self.notify, notice, severity="warning")

    async def action_toggle_markdown(self) -> None:
        """Toggle between Markdown and plain-text rendering for chat responses."""
        cfg.markdown_rendering = not cfg.markdown_rendering
        use_md = cfg.markdown_rendering
        chat_log = self._chat_log
        for widget in chat_log.query(AssistantMessage):
            await widget.rebuild_content_widget(use_md)
        label = "Markdown" if use_md else "Plain text"
        self.notify(msg.CHAT_RENDERING.format(label=label))

    def _sync_work_live(self) -> bool:
        """True while a sync, add or import is queued, running or unwinding after a cancel."""
        return self._task_bar.has_live_work(self._sync_work_types())

    @staticmethod
    def _sync_work_types() -> frozenset[str]:
        from lilbee.cli.tui.task_queue import TaskType

        return frozenset({TaskType.SYNC.value, TaskType.ADD.value, TaskType.IMPORT.value})

    def _notify_sync_refused(self) -> None:
        """Say why a sync is refused: other work runs, or a cancelled task is still stopping."""
        queue = self._task_bar.queue
        rows = queue.queued_tasks + queue.active_tasks
        running = any(t.task_type in self._sync_work_types() for t in rows)
        stopping = [] if running else self._task_bar.cancelling_tasks(self._sync_work_types())
        text = (
            msg.SYNC_CANCELLING.format(kind=stopping[0].task_type)
            if stopping
            else msg.SYNC_ALREADY_ACTIVE
        )
        self.notify(text, severity="warning")

    def run_sync(
        self,
        *,
        force_rebuild: bool = False,
        prune_ignored: bool = False,
        retry_skipped: bool = False,
        ocr: OcrMode | None = None,
        ocr_timeout: float | None = None,
    ) -> None:
        """Enqueue a document sync (or full rebuild) in the task bar.

        While other work runs, a sync is refused and a rebuild waits for the work to end.
        """
        if self._sync_work_live():
            if force_rebuild:
                self._rebuild_owed = True
                self.notify(msg.REBUILD_OWED)
            else:
                self._notify_sync_refused()
            return
        from lilbee.cli.tui.task_queue import TaskType

        if force_rebuild:
            self._rebuild_owed = False
        # Clear the pending hint so the bar shows live sync progress
        # instead of the stale "N docs to sync" line.
        self._task_bar.clear_pending_sync()

        def _target(reporter: ProgressReporter) -> None:
            try:
                self._do_sync(
                    reporter,
                    force_rebuild=force_rebuild,
                    prune_ignored=prune_ignored,
                    retry_skipped=retry_skipped,
                    ocr=ocr,
                    ocr_timeout=ocr_timeout,
                )
            finally:
                # Re-detect after every sync attempt: success drives the
                # count to 0, failure or cancel leaves the still-pending
                # files counted so the hint reappears.
                self._task_bar.start_detect_pending()

        label = msg.TASK_NAME_REBUILD if force_rebuild else msg.TASK_NAME_SYNC
        self._task_bar.start_task(label, TaskType.SYNC, _target, indeterminate=True)

    def _start_owed_rebuild(self) -> None:
        """Start the owed rebuild once the last sync, add or import has ended in any way."""
        if not self._rebuild_owed or self._sync_work_live():
            return
        self._rebuild_owed = False
        self.run_sync(force_rebuild=True)

    def _do_sync(
        self,
        reporter: ProgressReporter,
        *,
        force_rebuild: bool = False,
        prune_ignored: bool = False,
        retry_skipped: bool = False,
        ocr: OcrMode | None = None,
        ocr_timeout: float | None = None,
    ) -> None:
        """Sync body. Runs on worker thread."""
        from lilbee.data.ingest import sync

        reporter.update(0, msg.SYNC_STATUS_SYNCING, indeterminate=True)
        on_progress = build_sync_progress_callback(reporter)
        try:
            with self._toast_sync_refusal(), temporary_ocr_config(ocr, ocr_timeout):
                result = asyncio_loop.run(
                    sync(
                        quiet=True,
                        on_progress=on_progress,
                        cancel=reporter,
                        force_rebuild=force_rebuild,
                        prune_ignored=prune_ignored,
                        retry_skipped=retry_skipped,
                        started_by="the lilbee TUI",
                    )
                )
        except asyncio.CancelledError as exc:
            raise TaskCancelledError(msg.SYNC_CANCELLED_RESUME) from exc
        if prune_ignored:
            call_from_thread(self, self.notify, msg.prune_ignored_message(len(result.removed)))
        self._notify_unreadable_folders(result)
        report_ingest(reporter, result)
        self._report_partly_read(result)
        if result.failed:
            # The footer notice lasts under two seconds; the toast stays long enough to read.
            call_from_thread(
                self,
                self.notify,
                msg.SYNC_FAILED_TOAST.format(count=len(result.failed)),
                severity="error",
                timeout=_SYNC_FAILED_TOAST_SECONDS,
            )
            raise RuntimeError(msg.SYNC_FAILED_FILES.format(files=", ".join(result.failed)))
        if result.skipped:
            call_from_thread(
                self,
                self.notify,
                msg.sync_skipped_message(result, tui_log_path()),
                severity="warning",
            )
        if result.held_out:
            call_from_thread(
                self,
                self.notify,
                msg.SYNC_HELD_OUT.format(count=len(result.held_out)),
                severity="warning",
            )

    def _report_partly_read(self, result: SyncResult) -> None:
        """Warn when OCR failed on pages of files a sync indexed."""
        if result.partial:
            call_from_thread(
                self,
                self.notify,
                msg.SYNC_PARTLY_READ.format(count=len(result.partial)),
                severity="warning",
            )

    def action_focus_commands(self) -> None:
        """Focus chat input and pre-fill with '/' for command entry."""
        # Route through the helper so can_focus is re-enabled when this
        # action fires from NORMAL mode; bare ``inp.focus()`` would
        # silently no-op while the input is intentionally unfocusable.
        self._enter_insert_mode()
        inp = self._chat_input
        if not inp.value.startswith("/"):
            inp.value = "/"
            inp.action_end()

    def action_toggle_chat_mode(self) -> None:
        """F3: flip between Search and Chat mode."""
        try:
            toggle = self.query_one(ChatModeToggle)
        except NoMatches:
            return
        if not toggle.toggle():
            return
        label = (
            msg.CHAT_MODE_SEARCH_LABEL
            if cfg.chat_mode == ChatMode.SEARCH.value
            else msg.CHAT_MODE_CHAT_LABEL
        )
        self.notify(msg.CHAT_MODE_SET.format(label=label))

    def action_cycle_scope(self) -> None:
        """``s``: cycle the scope chip when it is currently visible."""
        from lilbee.cli.tui.widgets.scope_chip import ScopeChip

        try:
            chip = self.query_one("#scope-chip", ScopeChip)
        except NoMatches:
            return
        if chip.has_class("-hidden"):
            return
        chip.cycle_scope()

    def action_complete(self) -> None:
        """Tab: fill the shared prefix, then cycle matches (readline / vim style).

        - Insert mode + chat input focused + dropdown closed but matches
          exist: open it, fill the longest common prefix, else preview the
          first match.
        - Insert mode + chat input focused + dropdown open: fill any further
          shared prefix, otherwise preview the next match.
        - Insert mode + chat input focused + no matches: insert ``\\t`` so
          users can type tab characters directly.
        - Normal mode or focus elsewhere: advance through the focus
          chain so Tab still walks every focusable widget.
        """
        inp = self._chat_input
        if not self._insert_mode or not inp.has_focus:
            self._tab_into_fleet_or_next()
            return
        if self._completion_overlay.is_visible:
            self._complete_from_overlay()
            return
        self._open_completions(self._complete_after_open)

    def _complete_after_open(self, opened: bool) -> None:
        """Tab, once the dropdown listing is in: complete from it, else type a tab."""
        if opened:
            self._complete_from_overlay()
        else:
            self._chat_input.insert("\t")

    def _complete_from_overlay(self) -> None:
        """Fill the shared prefix of the open dropdown, else preview the next match."""
        if self._fill_common_prefix():
            return
        self._preview_next()

    def _focus_in_drawer(self) -> bool:
        """True when keyboard focus is inside an open drawer, so Esc / Enter / i / a / o
        reach that drawer's own controls instead of switching the chat mode.

        Asked of the Drawer base rather than one drawer class: a drawer that had
        to name itself here would otherwise swallow its own Enter until someone
        noticed.
        """
        return drawer_holding(self.focused) is not None

    def _focus_in_model_bar(self) -> bool:
        """True when focus is on any model-strip member.

        Asked of the container rather than of each member class so a member
        added later is covered without a second edit here.
        """
        focused = self.focused
        return bool(focused and any(isinstance(n, ModelBar) for n in focused.ancestors_with_self))

    def _focused_member_binds(self, key: str) -> bool:
        """True when the focused strip member or drawer control binds *key* itself."""
        binding = self.active_bindings.get(key)
        return (
            binding is not None
            and binding.node is self.focused
            and (self._focus_in_model_bar() or self._focus_in_drawer())
        )

    def _tab_into_fleet_or_next(self) -> None:
        """Jump Tab into the open Fleet drawer's first shown toggle so the placement
        editor is reachable without tabbing past every widget; once focus is
        inside the drawer, Tab cycles within it as usual."""
        drawer = first_direct_child(self.screen, FleetDrawer)
        if drawer is None:
            self.screen.focus_next()
            return
        focused = self.screen.focused
        inside = focused is not None and drawer in focused.ancestors_with_self
        # A toggle of a card on another page is hidden, and set_focus would still take it.
        toggles = [toggle for toggle in drawer.query(".dev-toggle") if toggle.display]
        if not inside and toggles:
            self.set_focus(toggles[0])
            return
        self.screen.focus_next()

    def action_complete_next(self) -> None:
        """Ctrl+N: preview the next match, opening the dropdown if it is closed (vim ``<C-n>``)."""
        if not self._chat_input.has_focus:
            # Not a completion here; skip so an open overlay (e.g. the sessions
            # drawer) can bind Ctrl+N instead of this priority binding eating it.
            raise SkipAction()
        if self._completion_overlay.is_visible:
            self._preview_next()
        else:
            self._open_completions(self._preview_next_if_opened)

    def action_complete_prev(self) -> None:
        """Ctrl+P: preview the previous match, opening the dropdown if it is closed."""
        if not self._chat_input.has_focus:
            return
        if self._completion_overlay.is_visible:
            self._preview_prev()
        else:
            self._open_completions(self._preview_prev_if_opened)

    def _preview_next_if_opened(self, opened: bool) -> None:
        if opened:
            self._preview_next()

    def _preview_prev_if_opened(self, opened: bool) -> None:
        if opened:
            self._preview_prev()

    def _preview_next(self) -> None:
        """Preview the highlighted match if none is previewed yet, else step forward."""
        overlay = self._completion_overlay
        if self._chat_input.value == self._completion_origin:
            display = overlay.get_current()
        else:
            display = overlay.cycle_next()
        if display is not None:
            self._preview_completion(display)

    def _preview_prev(self) -> None:
        """Step the highlight backward (wrapping to the last match) and preview it."""
        display = self._completion_overlay.cycle_prev()
        if display is not None:
            self._preview_completion(display)

    def _open_completions(self, then: Callable[[bool], None]) -> None:
        """Show the dropdown for the current input, then call *then* with whether it opened.

        A path or model argument is listed on a worker, so *then* runs after the
        listing and only if the input text did not change meanwhile.
        """
        text = self._chat_input.value
        if reads_a_folder(text):
            self._list_path_completions(text, then)
            return
        if reads_models(text):
            self._complete_models(text, then)
            return
        self._show_opened(text, get_completions(text), then)

    def _show_opened(self, text: str, options: list[str], then: Callable[[bool], None]) -> None:
        """Show *options* as the dropdown for *text* and report whether any rows opened."""
        if text != self._chat_input.value:
            return
        if options:
            self._completion_origin = text
            self._completion_overlay.show_completions(options)
        then(bool(options))

    def _completion_value(self, display: str) -> str:
        """Full input text produced by accepting ``display``, keeping the typed prefix.

        Path completions are basenames, so the directory the user already
        typed (``~/``, ``./``, absolute) is preserved and only the final
        segment is replaced.
        """
        text = (
            self._completion_origin
            if self._completion_origin is not None
            else (self._chat_input.value)
        )
        if " " not in text:
            return display
        cmd, _, partial = text.partition(" ")
        if cmd.lower() in PATH_ARG_COMMANDS:
            lead, path = (
                split_ocr_options(partial) if cmd.lower() in OCR_OPTION_COMMANDS else ("", partial)
            )
            return f"{cmd} {lead}{path_completion_prefix(path)}{display}"
        return f"{cmd} {display}"

    def _set_input(self, value: str) -> None:
        """Replace the input value without triggering the live-refresh of the dropdown."""
        inp = self._chat_input
        if inp.value == value:
            return
        # The setter posts Changed asynchronously; flag one event to ignore so
        # the previewed candidate doesn't re-filter (and collapse) the dropdown.
        # (The value setter already moves the cursor to the end.)
        self._suppress_refresh += 1
        inp.value = value

    def _preview_completion(self, display: str) -> None:
        """Write the highlighted candidate into the input, leaving the dropdown open."""
        self._set_input(self._completion_value(display))

    def _fill_common_prefix(self) -> bool:
        """Extend the input to the longest prefix shared by all matches; True if it grew."""
        overlay = self._completion_overlay
        values = [self._completion_value(d) for d in overlay.options]
        shared = longest_common_prefix(values)
        if len(shared) <= len(self._chat_input.value):
            return False
        self._set_input(shared)
        # Re-filter for the newly completed prefix (descends into a directory,
        # narrows the model list, etc.).
        self._refresh_completion_overlay()
        return True

    def action_history_prev(self) -> None:
        """Up arrow: cycle the dropdown if visible, else recall previous history entry."""
        if not self._insert_mode:
            raise SkipAction()
        inp = self._chat_input
        if not inp.has_focus:
            raise SkipAction()
        # When the completion dropdown is up, Up navigates the dropdown
        # (vim/Emacs-style) rather than recalling history.
        overlay = self._completion_overlay
        if overlay.is_visible:
            self._preview_prev()
            return
        if not self._input_history:
            raise SkipAction()
        if self._history_index == -1:
            self._history_index = len(self._input_history) - 1
        elif self._history_index > 0:
            self._history_index -= 1
        else:
            return
        inp.value = self._input_history[self._history_index]
        inp.action_end()

    def action_history_next(self) -> None:
        """Down arrow: cycle the dropdown if visible, else recall next history entry."""
        if not self._insert_mode:
            raise SkipAction()
        inp = self._chat_input
        if not inp.has_focus:
            raise SkipAction()
        # When the completion dropdown is up, Down navigates the dropdown.
        overlay = self._completion_overlay
        if overlay.is_visible:
            self._preview_next()
            return
        if self._history_index == -1:
            raise SkipAction()
        if self._history_index < len(self._input_history) - 1:
            self._history_index += 1
            inp.value = self._input_history[self._history_index]
            inp.action_end()
        else:
            self._history_index = -1
            inp.value = ""

    @on(ChatInput.Changed, "#chat-input")
    def _on_chat_input_changed(self, event: ChatInput.Changed) -> None:
        """Refresh arg-hint and auto-show or hide the completion dropdown."""
        # The edit's own text: a later edit may already be in the widget, and an
        # edit that left the model argument must end the session all the same.
        if not reads_models(event.text):
            # Also on a programmatic edit: a submit clears the input that way, and
            # a /remove must not leave the removed model in the next listing.
            self._model_names = None
            # A listing still running belongs to the session that ended; the next
            # model argument starts its own, and the old result is dropped.
            self._model_session += 1
            self._listing_models = False
            self._model_request = ("", None)
        if self._suppress_refresh > 0:
            # A programmatic edit (preview / accept / revert) is managing the
            # overlay itself; consume one Changed and skip the live refresh.
            self._suppress_refresh -= 1
            self._refresh_arg_hint()
            return
        self._refresh_completion_overlay()
        self._refresh_arg_hint()

    def _refresh_completion_overlay(self) -> None:
        """Live-filter the dropdown against the current input, in command and arg modes alike."""
        text = self._chat_input.value
        if reads_a_folder(text):
            self._list_path_completions(text)
            return
        if reads_models(text):
            self._complete_models(text)
            return
        self._show_completions_for(text, get_completions(text))

    def _complete_models(self, text: str, then: Callable[[bool], None] | None = None) -> None:
        """Complete a model argument from the models listed once for this input.

        Until the listing ends, keep the latest request and start one listing; keys
        typed meanwhile neither wait for it nor start another.
        """
        if self._model_names is None:
            self._model_request = (text, then)
            if not self._listing_models:
                self._listing_models = True
                self._list_models(self._model_session)
            return
        options = model_completions(text, self._model_names)
        if then is None:
            self._show_completions_for(text, options)
        else:
            self._show_opened(text, options, then)

    @work(thread=True, group="model_completions", exit_on_error=False)
    def _list_models(self, session: int) -> None:
        """List the installed models off the event loop: the listing probes local servers."""
        try:
            names = list_model_options()
        except OSError as exc:
            call_from_thread(self, self._models_unreadable, session, exc)
            return
        if _get_worker().is_cancelled:
            return
        call_from_thread(self, self._models_listed, session, names)

    def _models_unreadable(self, session: int, error: OSError) -> None:
        """Report an unreadable registry and let the next keystroke list again."""
        if session != self._model_session:
            return
        self._listing_models = False
        self._model_request = ("", None)
        if self._model_error_session == session:
            return
        self._model_error_session = session
        self.notify(msg.MODEL_REGISTRY_UNREADABLE.format(error=error), severity="error")

    def _models_listed(self, session: int, names: list[str]) -> None:
        """Keep *names* and answer the latest request, unless the input left the model argument.

        A result from an earlier model argument session is dropped.
        """
        if session != self._model_session:
            return
        self._listing_models = False
        text, then = self._model_request
        self._model_request = ("", None)
        current = self._chat_input.value
        if not reads_models(current):
            return
        self._model_names = names
        self._complete_models(current, then if text == current else None)

    @work(thread=True, exclusive=True, group="path_completions", exit_on_error=False)
    def _list_path_completions(self, text: str, then: Callable[[bool], None] | None = None) -> None:
        """List the typed path's folder off the event loop; a newer request cancels this listing.

        With *then* (a Tab press) the rows open the dropdown and *then* runs; without it
        (a key press) the rows refresh the dropdown.
        """
        options = get_completions(text)
        if _get_worker().is_cancelled:
            return
        if then is None:
            call_from_thread(self, self._show_completions_for, text, options)
        else:
            call_from_thread(self, self._show_opened, text, options, then)

    def _show_completions_for(self, text: str, options: list[str]) -> None:
        """Apply *options* if *text* is still the input; a stale listing is dropped."""
        if text != self._chat_input.value:
            return
        overlay = self._completion_overlay
        if options:
            self._completion_origin = text
            overlay.show_completions(options)
        elif overlay.is_visible:
            overlay.hide()
            self._completion_origin = None

    def _refresh_arg_hint(self) -> None:
        """Push the current input value into the ArgHintLine."""
        self._arg_hint.update_for_input(self._chat_input.value)

    def refresh_model_bar(self) -> None:
        """Re-scan installed models and refresh the model bar.

        Show can arrive before the prompt area's descendants have mounted, and
        on a slow runner it does. A bar that is not in the DOM yet scans on its
        own mount, so a missing bar means the scan is already coming, not that
        it was skipped -- the re-scan here is what re-entering the screen needs.
        Querying regardless raised NoMatches out of the show handler, which
        Textual re-raises as an app crash.
        """
        for bar in self.query("#model-bar").results(ModelBar):
            bar.refresh_models()

    def action_vim_scroll_down(self) -> None:
        """Vim j: scroll down in normal mode."""
        if self._insert_mode:
            raise SkipAction()
        self._chat_log.scroll_down()

    def action_vim_scroll_up(self) -> None:
        """Vim k: scroll up in normal mode."""
        if self._insert_mode:
            raise SkipAction()
        self._chat_log.scroll_up()

    def action_vim_scroll_home(self) -> None:
        """Vim g: scroll to top in normal mode."""
        if self._insert_mode:
            raise SkipAction()
        self._chat_log.scroll_home()

    def action_vim_scroll_end(self) -> None:
        """Vim G: scroll to bottom in normal mode."""
        if self._insert_mode:
            raise SkipAction()
        self._chat_log.scroll_end()

    def action_half_page_down(self) -> None:
        """Ctrl-D: half-page down (vim style)."""
        log_widget = self._chat_log
        half = max(1, log_widget.size.height // 2)
        log_widget.scroll_relative(y=half)

    def action_half_page_up(self) -> None:
        """Ctrl-U: half-page up (vim style)."""
        log_widget = self._chat_log
        half = max(1, log_widget.size.height // 2)
        log_widget.scroll_relative(y=-half)
