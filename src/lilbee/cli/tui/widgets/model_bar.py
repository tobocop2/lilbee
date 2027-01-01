"""Model bar: a horizontal band of the four role pickers plus the Search/Chat toggle."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, NamedTuple

if TYPE_CHECKING:
    from lilbee.cli.tui.app import LilbeeApp
    from lilbee.cli.tui.screens.model_picker import PickerScope

from textual import events, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal
from textual.css.query import NoMatches
from textual.widget import Widget
from textual.widgets import Static
from textual.worker import get_current_worker

from lilbee.app import engine_service
from lilbee.app import services as app_services
from lilbee.app.services import peek_services
from lilbee.catalog import clean_display_name, display_label_for_ref, extract_quant
from lilbee.catalog.types import ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import apply_setting
from lilbee.cli.tui.engine_commands import (
    ENGINE_SETTING_KEYS,
    EngineCommandResult,
    announce,
    engine_line,
    engine_line_tells_something,
)
from lilbee.cli.tui.pill import pill
from lilbee.cli.tui.screens.settings_widgets import model_field_to_picker_scope
from lilbee.cli.tui.thread_safe import call_from_thread
from lilbee.cli.tui.widgets.model_pick import apply_model_pick, config_key_for_scope
from lilbee.core.client_text import full_text
from lilbee.core.config import cfg
from lilbee.core.config.enums import ChatMode
from lilbee.modelhub.model_availability import model_fix
from lilbee.providers.model_ref import format_remote_ref, parse_model_ref
from lilbee.providers.roles import WorkerRole
from lilbee.providers.sdk_backend import PROVIDER_KEYS
from lilbee.retrieval.embedder import is_model_available, is_model_installed

log = logging.getLogger(__name__)

_MMPROJ_MARKER = "mmproj"

# Routing-name -> display-label map derived from PROVIDER_KEYS. Any new
# entry added there lights up the warning without further changes here.
_CLOUD_PROVIDER_LABELS: dict[str, str] = {name: label for name, _, _, label in PROVIDER_KEYS}


def _cloud_provider_label(chat_model: str) -> str | None:
    """Return the provider display label for cloud-routed models, else None."""
    if not chat_model:
        return None
    ref = parse_model_ref(chat_model)
    if not ref.is_api:
        return None
    return _CLOUD_PROVIDER_LABELS.get(ref.provider)


class ModelOption(NamedTuple):
    """A selectable model with display label and config ref."""

    label: str  # human-readable name for the dropdown
    ref: str  # canonical ref persisted to config


def _is_mmproj(name: str) -> bool:
    """Return True if a model name refers to an mmproj projection file."""
    return _MMPROJ_MARKER in name.lower()


def classify_installed_models_full() -> dict[ModelTask, list[ModelOption]]:
    """Classify installed models into per-task lists, dropping mmproj entries."""
    buckets: dict[ModelTask, list[ModelOption]] = {task: [] for task in ModelTask}
    seen: set[str] = set()

    _collect_native_models(buckets, seen)
    _collect_remote_models(buckets, seen)
    _collect_api_models(buckets, seen)

    return {task: sorted(opts, key=lambda o: o.ref) for task, opts in buckets.items()}


def _lookup_bucket(
    buckets: dict[ModelTask, list[ModelOption]], task: ModelTask | None, ref: str
) -> list[ModelOption] | None:
    """Return the bucket for *task*, or None if it is not a known ModelTask."""
    try:
        key = ModelTask(task or "")
    except ValueError:
        log.debug("dropping %r with unknown task %r", ref, task)
        return None
    return buckets.get(key)


def _native_label(hf_repo: str, gguf_filename: str, repo_count: int) -> str:
    """Build the picker label, appending the quant suffix only on collision."""
    base = clean_display_name(hf_repo)
    if repo_count <= 1:
        return base
    quant = extract_quant(gguf_filename)
    return f"{base} ({quant})" if quant else base


def _collect_native_models(buckets: dict[ModelTask, list[ModelOption]], seen: set[str]) -> None:
    """Add native registry models to buckets.

    Raises ``OSError`` when the registry cannot be read: an empty picker would read as
    "nothing installed".
    """
    from lilbee.modelhub.registry import ModelRegistry

    registry = ModelRegistry(cfg.models_dir)
    manifests = registry.list_installed()
    repo_counts: dict[str, int] = {}
    for m in manifests:
        repo_counts[m.hf_repo] = repo_counts.get(m.hf_repo, 0) + 1

    for manifest in manifests:
        ref = manifest.ref
        if _is_mmproj(manifest.gguf_filename) or ref in seen:
            continue
        task = manifest.task
        label = _native_label(
            manifest.hf_repo, manifest.gguf_filename, repo_counts[manifest.hf_repo]
        )
        primary_bucket = _lookup_bucket(buckets, task, ref)
        if primary_bucket is None:
            continue
        seen.add(ref)
        primary_bucket.append(ModelOption(label=label, ref=ref))
        # If the model has an mmproj sidecar it is also vision-capable.
        # Surface it under the vision picker too without dropping its
        # primary classification, so a chat model with vision (e.g.
        # gemma-3 with mmproj) shows up in both pickers.
        if task == ModelTask.CHAT and registry.has_vision_projector(ref):
            buckets[ModelTask.VISION].append(ModelOption(label=label, ref=ref))


def _collect_remote_models(buckets: dict[ModelTask, list[ModelOption]], seen: set[str]) -> None:
    """Add remote (Ollama / OpenAI-compatible) models, prefixed for routing.

    Skipped when the providers extra is not installed -- surfacing a model
    the SDK cannot route is a guaranteed runtime error.
    """
    from lilbee.providers import availability

    if not availability.provider_sdk_available():
        return
    try:
        from lilbee.modelhub.model_manager import classify_all_remote_models

        for model in classify_all_remote_models():
            # Skip backend rows with a blank model name so the picker
            # doesn't render an empty " (Ollama)" row.
            if not model.name.strip():
                continue
            ref = format_remote_ref(model.name, model.provider)
            if ref in seen or _is_mmproj(model.name):
                continue
            bucket = _lookup_bucket(buckets, model.task, ref)
            if bucket is None:
                continue
            seen.add(ref)
            label = f"{model.name} ({model.provider})"
            bucket.append(ModelOption(label=label, ref=ref))
    except Exception:
        log.debug("Could not classify remote models", exc_info=True)


def _collect_api_models(buckets: dict[ModelTask, list[ModelOption]], seen: set[str]) -> None:
    """Add frontier API chat models. Skipped without the providers extra (cannot route)."""
    from lilbee.providers import availability

    if not availability.provider_sdk_available():
        return
    try:
        from lilbee.modelhub.model_manager import discover_api_models

        # API discovery returns only chat-capable refs; revisit if providers
        # expose embedding/vision/rerank.
        for display_name, models in discover_api_models().items():
            for model in models:
                qualified = format_remote_ref(model.name, model.provider)
                if qualified in seen:
                    continue
                seen.add(qualified)
                label = f"{model.name} ({display_name})"
                buckets[ModelTask.CHAT].append(ModelOption(label=label, ref=qualified))
    except Exception:
        log.debug("Could not discover API models", exc_info=True)


_CHAT_MODE_TOGGLE_ID = "chat-mode-toggle"
_CHAT_MODE_SEARCH_PILL_ID = "chat-mode-search"
_CHAT_MODE_CHAT_PILL_ID = "chat-mode-chat"
_CHAT_MODE_PILL_CLASS = "chat-mode-pill"
_CHAT_MODE_DISABLED_CLASS = "-disabled"
_CHAT_MODE_ACTIVE_CLASS = "-active"


_SCOPE_TO_TOOLTIP: dict[str, str] = {
    "chat": msg.MODEL_PICKER_CHAT_TOOLTIP,
    "embed": msg.MODEL_PICKER_EMBED_TOOLTIP,
    "vision": msg.MODEL_PICKER_VISION_TOOLTIP,
    "rerank": msg.MODEL_PICKER_RERANK_TOOLTIP,
}

_CSS_FILE = Path(__file__).parent / "model_bar.tcss"

_CLOUD_WARNING_ID = "model-bar-cloud-warning"
_ENGINE_CHIPS_ID = "model-bar-engine-chips"
_ENGINE_NOTICE_ID = "model-bar-engine-notice"

# Below this width the bar degrades: disabled role rows hide, picker labels
# compact, and the mode toggle docks right so it never clips off-screen.
_NARROW_BAR_WIDTH = 100
_NARROW_CLASS = "-narrow"

_SCOPE_TO_LABEL: dict[str, str] = {
    "chat": msg.MODEL_BAR_CHAT_LABEL,
    "embed": msg.MODEL_BAR_EMBED_LABEL,
    "vision": msg.MODEL_BAR_VISION_LABEL,
    "rerank": msg.MODEL_BAR_RERANK_LABEL,
}

# Per-role pill colors (background, foreground) when the role is active. Chat and
# Embed mirror the original bar; Vision and Rerank get their own accent hues.
_SCOPE_PILL_COLORS: dict[str, tuple[str, str]] = {
    "chat": ("$primary", "$text"),
    "embed": ("$secondary", "$text"),
    "vision": ("#bc8cff", "$text"),
    "rerank": ("#f0883e", "$text"),
}

# Muted pill for an optional role that is currently off.
_OFF_PILL_COLORS: tuple[str, str] = ("$surface-lighten-2", "$text-muted")


class ModelPickerButton(Static, can_focus=True):
    """Pill button that opens a ModelPickerModal scoped to one of the four roles."""

    app: LilbeeApp  # type: ignore[assignment]
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "open_picker", "Pick model", show=False),
        Binding("space", "open_picker", "Pick model", show=False),
        Binding("e", "pick_engine", "Pick engine", show=True),
    ]

    def __init__(self, *, scope: PickerScope, button_id: str) -> None:
        super().__init__(id=button_id, markup=False)
        self._scope: PickerScope = scope
        self._key: str = config_key_for_scope(scope)
        self._options: list[ModelOption] = []
        self._missing = False
        self._probed_ref = ""
        self.tooltip = f"{_SCOPE_TO_TOOLTIP[scope]} {msg.ENGINE_KEY_HINT}"

    def on_mount(self) -> None:
        self._refresh()

    def set_options(self, options: list[ModelOption]) -> None:
        """Update the options pool. Repaints the label from cfg."""
        self._options = options
        if self.is_mounted:
            self._refresh()

    def _refresh(self) -> None:
        ref = getattr(cfg, self._key)
        local = bool(ref) and not parse_model_ref(ref).is_remote
        if not local or ref != self._probed_ref:
            self._missing = False
        self._paint()
        if local:
            self._probe_installed(ref)

    @work(thread=True, exclusive=True, group="installed", exit_on_error=False)
    def _probe_installed(self, ref: str) -> None:
        """Check the registry manifest off the UI thread, then repaint with the answer."""
        installed = is_model_installed(ref)
        if get_current_worker().is_cancelled:
            return
        call_from_thread(self, self._apply_installed, ref, installed)

    def _apply_installed(self, ref: str, installed: bool) -> None:
        if ref != getattr(cfg, self._key):
            return
        self._probed_ref = ref
        self._missing = not installed
        self._paint()

    def _paint(self) -> None:
        # Any role can be empty. For the optional roles (vision/rerank) that
        # means "off"; for chat/embed it means nothing is configured yet and
        # the pill is the route to picking one.
        ref = getattr(cfg, self._key)
        if not ref:
            unconfigured = self._key in ("chat_model", "embedding_model")
            label = msg.MODEL_BAR_NONE if unconfigured else msg.MODEL_BAR_DISABLED
        else:
            label = display_label_for_ref(ref) or ref
        # Only local models can be "not installed": remote refs (ollama, cloud
        # APIs) resolve through their backend at call time. The answer comes from
        # the registry via the probe worker, never get_services(): a cold
        # get_services() builds the container and eager-starts the worker pool.
        missing = self._missing
        self.set_class(missing, "-missing")
        if missing:
            label = msg.MODEL_BAR_NOT_INSTALLED.format(name=label)
        base = msg.MODEL_BAR_NOT_INSTALLED_TOOLTIP if missing else _SCOPE_TO_TOOLTIP[self._scope]
        self.tooltip = f"{base} {msg.ENGINE_KEY_HINT}"
        self.update(label)

    def repaint(self) -> None:
        """Public entry for a parent container to repaint the label from cfg."""
        self._refresh()

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.open_picker()

    def action_open_picker(self) -> None:
        self.open_picker()

    def action_pick_engine(self) -> None:
        """Open the engine picker for the model of this role."""
        from lilbee.cli.tui.screens.engine_picker import open_engine_picker

        role = WorkerRole(self._scope)
        view = next(v for v in engine_service.roles() if v.role is role)
        if not view.model.strip():
            self.notify(msg.ENGINE_NO_MODEL.format(role=role), severity="warning")
            return
        open_engine_picker(
            self.app,
            title=msg.ENGINE_PICKER_TITLE.format(role=role),
            subtitle=msg.ENGINE_PICKER_SUBTITLE.format(model=view.model, format=view.format),
            model=view.model,
            current=view.engine,
            options=engine_service.engine_options(view.model, role=role),
            picked=lambda option: self._on_engine_picked(role, view.model, option),
            notice=msg.ENGINE_PICKER_NO_ENGINE.format(model=view.model),
        )

    def _on_engine_picked(
        self, role: WorkerRole, model: str, option: engine_service.EngineOption | None
    ) -> None:
        self._focus_chat_prompt()
        if option is None:
            return
        if option.installed:
            self._save_engine(role, option.name)
            return
        # The role keeps its model and engine until the install task ends.
        from lilbee.cli.tui.engine_install_flow import confirm_and_install

        save = partial(self._save_engine, role, option.name)
        confirm_and_install(self.app, option, save, reloads=model)

    @work(thread=True)
    def _save_engine(self, role: WorkerRole, name: str, confirmed: bool = False) -> None:
        """Write the choice through the engine service off the UI thread."""
        from lilbee.cli.tui.engine_commands import choose_engine_for_role

        try:
            result = choose_engine_for_role(role, name, confirmed)
        except engine_service.EmbedConfirmRequiredError as exc:
            call_from_thread(self, self._confirm_engine, role, name, exc)
            return
        call_from_thread(self, self._after_engine_save, result)

    def _confirm_engine(
        self, role: WorkerRole, name: str, asked: engine_service.EmbedConfirmRequiredError
    ) -> None:
        """Ask before a change that can make the index vectors unusable."""
        from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog

        dialog = ConfirmDialog(
            msg.ENGINE_EMBED_CONFIRM_TITLE,
            msg.ENGINE_EMBED_CONFIRM_MESSAGE.format(
                library=asked.library, documents=asked.documents
            ),
        )
        self.app.push_screen(dialog, lambda yes: self._on_engine_confirmed(role, name, yes))

    def _on_engine_confirmed(self, role: WorkerRole, name: str, yes: bool | None) -> None:
        self._focus_chat_prompt()
        if yes:
            self._save_engine(role, name, True)
        else:
            self.notify(msg.ENGINE_EMBED_CANCELLED)

    def _after_engine_save(self, result: EngineCommandResult) -> None:
        announce(self.app, result)

    def _is_nullable(self) -> bool:
        from lilbee.app.settings_map import SETTINGS_MAP

        defn = SETTINGS_MAP.get(self._key)
        return defn is not None and defn.nullable

    def open_picker(self) -> None:
        # Lazy import: model_picker imports ModelOption from this module.
        from lilbee.cli.tui.screens.model_picker import ModelPickerModal

        options = list(self._options)
        # Optional role that's on: offer an explicit "turn off" action in the
        # modal (ref "" disables it) so disabling isn't only a pill click.
        if self._is_nullable() and getattr(cfg, self._key):
            options.append(ModelOption(label=msg.MODEL_PICKER_TURN_OFF, ref=""))
        modal = ModelPickerModal(scope=self._scope, options=options)
        self.app.push_screen(modal, self._on_picker_dismissed)

    def _on_picker_dismissed(self, ref: str | None) -> None:
        self._focus_chat_prompt()
        self._apply_pick(ref)

    def _apply_pick(self, ref: str | None) -> None:
        """Put the picked model in the role; a late pick leaves the focus where the user is."""
        if ref is not None and ref == getattr(cfg, self._key):
            # Nothing to write, and still the newest pick of the user.
            self.app.model_picks.picked_again(self._key)
            return
        # Chat swaps reset services in _commit_after_change -> apply_model_change,
        # so the helper must not also reload the chat worker (double teardown).
        apply_model_pick(
            self,
            key=self._key,
            ref=ref,
            on_done=self._commit_after_change,
            reload_worker=self._scope != "chat",
        )

    def _focus_chat_prompt(self) -> None:
        """Hand focus back to the chat prompt; parking it on this pill dead-ends."""
        from lilbee.cli.tui.screens.chat import ChatScreen

        screen = self.app.screen
        if isinstance(screen, ChatScreen):  # the model bar is also hosted off-chat
            screen.focus_prompt()

    def _commit_after_change(self) -> None:
        """Repaint the label, then run the chat-screen side effect for chat swaps.

        ``apply_model_pick`` already persisted the ref and (for non-chat scopes)
        reloaded the worker. Chat swaps hand off to the chat screen, which defers
        the reload while an answer is streaming. Works regardless of which
        container the button is mounted in.
        """
        self._refresh()
        if self._scope != "chat":
            return
        from lilbee.cli.tui.screens.chat import ChatScreen

        screen = self.app.screen
        if isinstance(screen, ChatScreen):
            screen.apply_model_change()
        else:
            app_services.reset_services()


class ChatModePill(Static, can_focus=True):
    """Single focusable mode pill; Enter / Space picks this pill's mode."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "select", "Pick mode", show=False),
        Binding("space", "select", "Pick mode", show=False),
    ]

    def action_select(self) -> None:
        toggle = next(
            (n for n in self.ancestors_with_self if isinstance(n, ChatModeToggle)),
            None,
        )
        if toggle is None:
            return
        target = (
            ChatMode.SEARCH.value if self.id == _CHAT_MODE_SEARCH_PILL_ID else ChatMode.CHAT.value
        )
        toggle.set_mode(target)


class ChatModeToggle(Widget, can_focus=False):
    """Two-pill control toggling cfg.chat_mode between Search and Chat.

    The toggle itself is not focusable; the inner pills are. Enter / Space
    picks the focused pill. Left / Right belong to the enclosing ModelBar,
    which steps across the whole strip, so they are not bound here: one pair
    of arrows cannot both move along the bar and pick a mode.
    """

    def __init__(self) -> None:
        super().__init__(id=_CHAT_MODE_TOGGLE_ID)
        self._search_pill: ChatModePill | None = None
        self._chat_pill: ChatModePill | None = None
        self._search_ready: bool | None = None  # None until the first probe answers

    def compose(self) -> ComposeResult:
        # Keep direct references: on_mount can run while the composed pills
        # are still being attached to the DOM, so a query there raises
        # NoMatches on a slow mount. Attributes carry no such ordering.
        self._search_pill = ChatModePill(
            msg.CHAT_MODE_SEARCH_LABEL,
            id=_CHAT_MODE_SEARCH_PILL_ID,
            classes=_CHAT_MODE_PILL_CLASS,
        )
        self._chat_pill = ChatModePill(
            msg.CHAT_MODE_CHAT_LABEL,
            id=_CHAT_MODE_CHAT_PILL_ID,
            classes=_CHAT_MODE_PILL_CLASS,
        )
        with Horizontal():
            yield self._search_pill
            yield self._chat_pill

    def on_mount(self) -> None:
        self._refresh()

    def refresh_state(self) -> None:
        """Repaint label/state. Call after settings or embedding-model changes."""
        if self.is_mounted:
            self._refresh()

    def _embedding_ready(self) -> bool:
        """Whether Search is usable. Blocking: it can list models over the network.

        Runs on a thread and must not build services.

        With a live container the provider answers authoritatively (it can see
        remote-backend models); before one exists, only the registry can vouch
        for a local model, and a remote model reads not ready until a provider
        lists it, so a repaint never triggers a container build and its engine spawns.
        """
        services = peek_services()
        if services is not None:
            return is_model_available(cfg.embedding_model, services.provider)
        ref = cfg.embedding_model
        return bool(ref) and not parse_model_ref(ref).is_remote and is_model_installed(ref)

    @work(exclusive=True, group="search-ready", exit_on_error=False)
    async def _probe_search_ready(self) -> None:
        """Resolve embedding readiness off the UI thread, then repaint with the answer.

        A newer probe cancels this task at the await, so an older answer never lands.
        """
        self._apply_search_ready(await asyncio.to_thread(self._embedding_ready))

    def _apply_search_ready(self, ready: bool) -> None:
        self._search_ready = ready
        self._paint()

    def _refresh(self) -> None:
        if self._search_pill is None:
            return
        self._paint()
        self._probe_search_ready()

    def _paint(self) -> None:
        ready = self._search_ready is not False
        mode = cfg.chat_mode if ready else ChatMode.CHAT.value
        active_search = mode == ChatMode.SEARCH.value
        search_pill = self._search_pill
        chat_pill = self._chat_pill
        if search_pill is None or chat_pill is None:
            return
        # Search half is disabled whenever embedding isn't ready; Chat is
        # always reachable so it never carries the disabled class.
        search_pill.set_class(active_search, _CHAT_MODE_ACTIVE_CLASS)
        search_pill.set_class(not ready, _CHAT_MODE_DISABLED_CLASS)
        chat_pill.set_class(not active_search, _CHAT_MODE_ACTIVE_CLASS)
        chat_pill.set_class(False, _CHAT_MODE_DISABLED_CLASS)
        # Parent carries the disabled class so external selectors can
        # disable interaction on the whole toggle when search is gated.
        self.set_class(not ready, _CHAT_MODE_DISABLED_CLASS)
        self.tooltip = (
            msg.CHAT_MODE_TOGGLE_DISABLED_TOOLTIP if not ready else msg.CHAT_MODE_TOGGLE_TOOLTIP
        )

    def set_mode(self, target: str) -> bool:
        """Apply *target* if it differs from the current mode and Search is allowed.

        A Search flip with no embedding model routes to the catalog's embedding
        tab instead of dead-ending on a disabled pill.
        """
        if cfg.chat_mode == target:
            return False
        if target == ChatMode.SEARCH.value and self._search_ready is None:
            return False  # the first probe has not answered: no verdict to act on
        if target == ChatMode.SEARCH.value and not self._search_ready:
            from lilbee.cli.tui.widgets.model_pick import _open_catalog_for_key

            model = cfg.embedding_model
            text = msg.SEARCH_NEEDS_EMBEDDER
            if model:
                fix = model_fix(model)
                text = msg.SEARCH_EMBEDDER_UNAVAILABLE.format(model=model, fix=fix)
            self.app.notify(text)
            _open_catalog_for_key(self, "embedding_model")
            return False
        saved = apply_setting(self.app, "chat_mode", target)
        self._refresh()
        return saved

    def toggle(self) -> bool:
        """Flip mode if embedding is ready. Returns True when the mode changed."""
        target = (
            ChatMode.CHAT.value if cfg.chat_mode == ChatMode.SEARCH.value else ChatMode.SEARCH.value
        )
        return self.set_mode(target)

    def on_click(self, event: events.Click) -> None:
        event.stop()
        # Click on a specific pill picks that side; click on the container
        # frame falls through to a toggle.
        widget = event.widget
        if widget is not None:
            wid = widget.id
            if wid == _CHAT_MODE_SEARCH_PILL_ID:
                self.set_mode(ChatMode.SEARCH.value)
                return
            if wid == _CHAT_MODE_CHAT_PILL_ID:
                self.set_mode(ChatMode.CHAT.value)
                return
        self.toggle()

    def action_flip_mode(self) -> None:
        self.toggle()


class RoleRow(Widget, can_focus=False):
    """One role unit in the bar: a colored role pill + its picker button."""

    def __init__(self, *, scope: PickerScope) -> None:
        super().__init__()
        self.scope: PickerScope = scope
        self._key: str = config_key_for_scope(scope)

    def compose(self) -> ComposeResult:
        yield Static("", classes="model-bar-pill")
        yield ModelPickerButton(scope=self.scope, button_id=f"model-pick-{self.scope}")

    def on_mount(self) -> None:
        self.refresh_state()

    @property
    def is_active(self) -> bool:
        return bool(getattr(cfg, self._key))

    def _is_nullable(self) -> bool:
        from lilbee.app.settings_map import SETTINGS_MAP

        defn = SETTINGS_MAP.get(self._key)
        return defn is not None and defn.nullable

    def on_click(self, event: events.Click) -> None:
        """Click the pill to toggle an optional role off; otherwise open the picker.

        The picker button stops its own click events, so this handler only runs
        for clicks on the role pill (or the row gutter).
        """
        event.stop()
        if self._is_nullable() and self.is_active:
            apply_model_pick(self, key=self._key, ref="", on_done=self.refresh_state)
        else:
            self.query_one(ModelPickerButton).open_picker()

    def refresh_state(self) -> None:
        """Repaint the role pill (colored when on, muted when off) and the picker label."""
        active = self.is_active
        self.set_class(active, "-active")
        self.set_class(not active, "-off")
        bg, fg = _SCOPE_PILL_COLORS[self.scope] if active else _OFF_PILL_COLORS
        # Tolerate "children not mounted yet" only; a real pill/repaint failure
        # should surface rather than be silently swallowed.
        with contextlib.suppress(NoMatches):
            self.query_one(".model-bar-pill", Static).update(
                pill(_SCOPE_TO_LABEL[self.scope], bg, fg)
            )
            self.query_one(ModelPickerButton).repaint()


class EngineLine(Static):
    """The engine line of the bar; a click on a role opens the engine picker of that role."""

    def action_pick(self, name: str) -> None:
        self.query_ancestor(ModelBar).pick_engine(WorkerRole(name))


class ModelBar(Widget, can_focus=False):
    """Horizontal band of the four role pickers + the Search/Chat toggle, below the input.

    The bar reads as one strip, so it walks like one: Left / Right step between
    its members, and Enter acts on the focused one (opening a picker, or picking
    a chat mode). The bindings live here rather than on the members because key
    lookup walks the focused widget's ancestors: one definition covers every
    member, and it cannot fire anywhere else, so the arrows stay free for the
    prompt's own cursor movement without needing a guard.
    """

    app: LilbeeApp  # type: ignore[assignment]
    DEFAULT_CSS: ClassVar[str] = _CSS_FILE.read_text(encoding="utf-8")

    _SCOPES: ClassVar[tuple[PickerScope, ...]] = ("chat", "embed", "vision", "rerank")

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("left", "step(-1)", "Prev role", show=False),
        Binding("right", "step(1)", "Next role", show=False),
        # h / l alongside the arrows: the strip is horizontal, so j / k would
        # mean nothing here and stay with the transcript's vim scrolling.
        Binding("h", "step(-1)", "Prev role", show=False),
        Binding("l", "step(1)", "Next role", show=False),
        Binding("home", "step_end(-1)", "First role", show=False),
        Binding("end", "step_end(1)", "Last role", show=False),
    ]

    def __init__(self, id: str | None = None) -> None:
        super().__init__(id=id)
        self._options_cache: dict[str, tuple[tuple[str, str], ...]] = {}

    @property
    def strip(self) -> list[Widget]:
        """The bar's focusable members, left to right as rendered.

        Ordered and filtered by the screen's focus chain rather than by a
        hand-rolled visibility test: the narrow layout hides switched-off roles
        on the RoleRow, so the button's own ``display`` still reads True and
        Left / Right would step onto a member the user cannot see.
        """
        members = {*self.query(ModelPickerButton).results(), *self.query(ChatModePill).results()}
        return [w for w in self.screen.focus_chain if w in members]

    def focus_strip(self, direction: int = 1) -> None:
        """Enter the strip from outside it, travelling in *direction*.

        Walking rightwards enters at the first role, so the next step continues
        the way the key pointed. No-op while the bar is still composing.
        """
        self._focus_end(first=direction > 0)

    def _focus_end(self, *, first: bool) -> None:
        """Focus the leftmost or rightmost member.

        Named by which end it lands on rather than by a direction: entering the
        strip and jumping to an end read the same sign oppositely, since walking
        left *into* the strip lands on its last member while Home walks left
        *within* it and lands on the first.
        """
        self._focus_at(0 if first else len(self.strip) - 1)

    def _focus_at(self, index: int) -> None:
        """Focus the member at *index*, clamped to the ends of the strip."""
        members = self.strip
        if members:
            self.screen.set_focus(members[max(0, min(index, len(members) - 1))])

    def _focused_index(self) -> int | None:
        """Position of the focused member, or None when focus is off the strip."""
        members = self.strip
        focused = self.screen.focused
        return members.index(focused) if focused in members else None

    def action_step(self, delta: int) -> None:
        """Move focus one member along the strip; clamps at both ends."""
        current = self._focused_index()
        if current is not None:
            self._focus_at(current + delta)

    def action_step_end(self, direction: int) -> None:
        """Home / End jump to the first or last member of the strip."""
        if self._focused_index() is not None:
            self._focus_end(first=direction < 0)

    def compose(self) -> ComposeResult:
        with Horizontal(classes="model-bar-roles"):
            for scope in self._SCOPES:
                yield RoleRow(scope=scope)
            yield ChatModeToggle()
        yield EngineLine("", id=_ENGINE_CHIPS_ID, classes="engine-chips")
        yield Static("", id=_ENGINE_NOTICE_ID, classes="engine-notice", markup=False)
        yield Static("", id=_CLOUD_WARNING_ID, classes="cloud-warning")

    def on_mount(self) -> None:
        self._refresh_cloud_warning()
        self.refresh_engines()
        self._scan_models()
        self.app.settings_changed_signal.subscribe(self, self._on_settings_changed)
        self.app.models_changed_signal.subscribe(self, self._on_models_changed)

    def on_resize(self, event: events.Resize) -> None:
        """Toggle the narrow-layout class so the bar degrades instead of clipping."""
        self.set_class(event.size.width < _NARROW_BAR_WIDTH, _NARROW_CLASS)

    def _on_settings_changed(self, payload: tuple[str, object]) -> None:
        key, _ = payload
        if key in ENGINE_SETTING_KEYS:
            self.refresh_engines()
            return
        scope = model_field_to_picker_scope().get(key)
        if scope is None:
            return
        for row in self.query(RoleRow):
            if row.scope == scope:
                row.refresh_state()
        self.refresh_engines()
        if key == "chat_model":
            self._refresh_cloud_warning()

    def _on_models_changed(self, _payload: None) -> None:
        self._scan_models()

    @work(thread=True)
    def _scan_models(self) -> None:
        """Scan installed models off the UI thread and populate every role button."""
        try:
            buckets = classify_installed_models_full()
        except OSError as exc:
            call_from_thread(self, self._scan_failed, exc)
            return
        scope_to_options: dict[str, list[ModelOption]] = {
            "chat": list(buckets.get(ModelTask.CHAT, [])),
            "embed": list(buckets.get(ModelTask.EMBEDDING, [])),
            "vision": list(buckets.get(ModelTask.VISION, [])),
            "rerank": list(buckets.get(ModelTask.RERANK, [])),
        }
        call_from_thread(self, self._populate, scope_to_options)

    def _scan_failed(self, error: OSError) -> None:
        """Report an unreadable registry; the pickers keep the options they have."""
        self.notify(msg.MODEL_REGISTRY_UNREADABLE.format(error=error), severity="error")

    def _populate(self, scope_to_options: dict[str, list[ModelOption]]) -> None:
        for row in self.query(RoleRow):
            # Empty pool stays empty: the picker shows just its "Browse catalog"
            # row rather than a pickable "(none)" pseudo-model.
            opts = scope_to_options.get(row.scope, [])
            fingerprint = tuple((o.label, o.ref) for o in opts)
            if self._options_cache.get(row.scope) != fingerprint:
                try:
                    row.query_one(ModelPickerButton).set_options(opts)
                except NoMatches:
                    # The scan can land while a row is still composing; the next
                    # scan repopulates against the mounted picker.
                    continue
                self._options_cache[row.scope] = fingerprint
        self._refresh_cloud_warning()

    def pick_engine(self, role: WorkerRole) -> None:
        """Open the engine picker for *role*, as the ``e`` key does on its button."""
        for row in self.query(RoleRow):
            if row.scope == role.value:
                row.query_one(ModelPickerButton).action_pick_engine()

    def refresh_engines(self) -> None:
        """Repaint the engine chips and the fallback notices from the engine service."""
        views = [v for v in engine_service.roles() if v.model.strip()]
        chips = engine_line(views)
        notices = list(dict.fromkeys(full_text(v.notice) for v in views if v.notice))
        with contextlib.suppress(NoMatches):
            line = self.query_one(f"#{_ENGINE_CHIPS_ID}", EngineLine)
            line.update(chips)
            line.set_class(engine_line_tells_something(views), "-visible")
            notice = self.query_one(f"#{_ENGINE_NOTICE_ID}", Static)
            notice.update("\n".join(map(msg.in_app, notices)))
            notice.set_class(bool(notices), "-visible")

    def _refresh_cloud_warning(self) -> None:
        """Show a warning if the active chat model routes to a cloud provider."""
        try:
            warning = self.query_one(f"#{_CLOUD_WARNING_ID}", Static)
        except NoMatches:
            # A scan worker can finish before compose mounts the warning row;
            # the next refresh runs against the mounted bar.
            return
        label = _cloud_provider_label(cfg.chat_model)
        if label is None:
            warning.remove_class("-visible")
            return
        warning.update(msg.MODEL_BAR_CLOUD_PROVIDER_WARNING.format(provider=label))
        warning.add_class("-visible")

    def refresh_models(self) -> None:
        """Re-scan installed models (called after downloads complete)."""
        self._scan_models()
