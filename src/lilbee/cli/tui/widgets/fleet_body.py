"""FleetBody: the GPU table, live panel, and interactive placement editor.

Reusable widget that can be mounted both as the top-level Fleet view and as
a modal overlay.
"""

from __future__ import annotations

import contextlib
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from textual import events, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.content import Content
from textual.css.query import NoMatches
from textual.message import Message
from textual.reactive import reactive
from textual.widget import Widget
from textual.widgets import Label, Static

from lilbee.app import engine_service
from lilbee.app.placement import (
    PlacementChangedError,
    PlacementDraft,
    PlacementRefusal,
    get_placement,
    known_gpus,
    preview_placement,
    refresh_saved_placement,
    set_placement,
    wait_chat_ready,
)
from lilbee.catalog.refs import canonical_ref, without_format
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.engine_commands import ENGINE_SETTING_KEYS, chips_text
from lilbee.cli.tui.engine_install_flow import choose_for_model
from lilbee.cli.tui.engine_mark import engine_dot, engine_pill
from lilbee.cli.tui.mount_guard import MountWhenAttached
from lilbee.cli.tui.thread_safe import call_from_thread
from lilbee.cli.tui.widgets.gpu_fleet_panel import Badge, GpuFleetPanel
from lilbee.providers.fleet.groups import swap_summary
from lilbee.providers.fleet.placement_spec import (
    PlacementError,
    PlacementSpec,
    RolePlacement,
    normalize_placement,
)
from lilbee.providers.roles import (
    REPLICATED_ROLES,
    ROLE_REGISTRY,
    RoleTarget,
    RunsOn,
    WorkerRole,
)

if TYPE_CHECKING:
    from lilbee.app.placement import PlacementView, RolePlacementView
    from lilbee.cli.tui.app import LilbeeApp

log = logging.getLogger(__name__)

_GGUF_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}$")
_GGUF_QUANT_RE = re.compile(r"-(?:Q\d[\w.]*|IQ\d[\w.]*|F16|BF16|FP16|F32)$", re.IGNORECASE)
_GGUF_REPO_SUFFIXES = ("-GGUF", "-gguf")


def _clean_model_name(ref: str) -> str:
    """Short, human-friendly model name from a GGUF reference.

    "Qwen/Qwen3-235B-A22B-GGUF/Q4_K_M/...-00001-of-00005.gguf" -> "Qwen3-235B-A22B".
    """
    parts = without_format(canonical_ref(ref)).split("/")
    for component in parts[1:]:  # skip the org; the repo name is the friendly one
        if component.endswith(_GGUF_REPO_SUFFIXES):
            return component.rsplit("-", 1)[0]
    stem = parts[-1].removesuffix(".gguf")
    stem = _GGUF_SHARD_RE.sub("", stem)
    return _GGUF_QUANT_RE.sub("", stem)


_CSS_FILE = Path(__file__).parent / "fleet_body.tcss"

_EDITOR_ID = "#placement-editor"
_SKIPPED_ID = "#placement-skipped"
_TITLE_ID = "#placement-title"
_STATE_ID = "#placement-state"
_COMMANDS_ID = "#placement-commands"
_HINT_WIDGET_ID = "#placement-hint"
_FLEET_PANEL_ID = "#gpu-fleet-panel"

# Only the replicated roles show a replica stepper; the others always serve one.
_REPLICA_ROLES = REPLICATED_ROLES
_HINT = (
    "Toggle a GPU for each role; -/+ sets replicas.  "
    "ctrl+r preview · ctrl+s/f5 apply · ctrl+x auto · e engine"
)


def fleet_key_bindings(*, show_all: bool) -> list[BindingType]:
    """Preview, apply and clear keys for a fleet host; ctrl+s and f5 both apply.

    Priority, so a focused toggle or editor child does not swallow them. *show_all*
    lists preview and clear in the footer too, not only apply.
    """
    return [
        Binding("ctrl+r", "preview", "Preview", show=show_all, priority=True),
        Binding("ctrl+s", "apply", "Apply", show=True, priority=True),
        Binding("f5", "apply", "Apply", show=False, priority=True),
        Binding("ctrl+x", "clear", "Auto", show=show_all, priority=True),
    ]


_ENGINE_PILL_PREFIX = "eng-"
# The role named by the id of a pill in a role row, such as dev-chat-0 or eng-chat.
_ROW_PILL_RE = re.compile(r"^(?:dev|tgt|rep|eng)-([a-z]+)")
_CMD_PREVIEW = "cmd-preview"
_CMD_APPLY = "cmd-apply"
_CMD_AUTO = "cmd-auto"
# GPUs shown per page in the placement grid; more than this paginate.
_PLACEMENT_PAGE_SIZE = 8
# rerank is a single pinned instance on one card (a small cross-encoder that never
# tensor-splits), so its GPU choice is single-select, unlike the multi-GPU roles.
_SINGLE_ROLES = (WorkerRole.RERANK,)
# The targets a role row offers beside its cards: a role off the cards, or planned for it.
_TARGET_CHOICES = (RoleTarget.CPU, RoleTarget.AUTO)
# Editor row order: the multi-GPU roles first, rerank last -- the single-card odd
# one out sits at the bottom instead of between the replicated roles.
_EDITOR_ROLE_ORDER = (WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.VISION, WorkerRole.RERANK)


def _role_kind(role: WorkerRole) -> str:
    """How a role occupies GPUs: 'mirror' (a copy per card), 'single' (one pinned
    card), or 'split' (one model tensor-split across cards)."""
    if role in _REPLICA_ROLES:
        return "mirror"
    if role in _SINGLE_ROLES:
        return "single"
    return "split"


class FleetPill(Static, can_focus=True):
    """Focusable one-line pill; Enter / Space / click presses it.

    The editor's toggles, steppers, pager, and command controls are all pills
    (the ``Static, can_focus=True`` + bindings pattern from
    ``widgets/confirm_dialog.py`` / ``model_bar.py::ChatModePill``): state and
    focus ride the fill and text style, so a row costs one line instead of the
    three rows of Button chrome.
    """

    class Pressed(Message):
        """Posted on activation; carries the pill for id-based dispatch."""

        def __init__(self, pill: FleetPill) -> None:
            super().__init__()
            self.pill = pill

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "press", "Press", show=False),
        Binding("space", "press", "Press", show=False),
    ]

    def press(self) -> None:
        """Activate this pill (shared by the mouse and keyboard paths)."""
        self.post_message(self.Pressed(self))

    def action_press(self) -> None:
        self.press()

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.press()


@dataclass
class _RoleEdit:
    """Mutable editor state for one role.

    ``tensor_split`` carries a manual split from the loaded view so re-applying an
    unedited placement preserves it (an even split would OOM the smaller of two
    unequal cards). It is cleared the moment the user toggles this role's devices,
    since a split sized for the old card set no longer applies to the new one.
    """

    role: WorkerRole
    model: str
    devices: set[int]
    replicas: int
    tensor_split: tuple[int, ...] | None = None
    target: RoleTarget | None = None
    # True while the user and the saved spec leave the role to the planner: it holds
    # no card to pin, or pinning its card would drop a group the plan made.
    planned: bool = False
    # The engine that runs the model of the role, for the Engine column; None when unknown.
    engine: str | None = None
    # True when the plan holds no card for the role.
    holds_no_card: bool = False
    # The server count of the planner; None while a saved entry holds the count.
    plan_replicas: int | None = None

    @property
    def refuses_replicas(self) -> bool:
        """Whether the row is left to the planner on no card, so it takes no replica count."""
        automatic = self.target in (None, RoleTarget.AUTO) and not self.devices
        return self.holds_no_card and automatic and self.plan_replicas is not None

    @property
    def replica_ceiling(self) -> int | None:
        """The most replicas the row may hold; None when the role has no limit."""
        one_per_card = ROLE_REGISTRY[self.role].one_server_per_card
        return 1 if one_per_card and self.target is not RoleTarget.CPU else None

    def clamp_replicas(self) -> None:
        """Hold the replica count to the ceiling of the row."""
        ceiling = self.replica_ceiling
        if ceiling is not None:
            self.replicas = min(self.replicas, ceiling)

    def step_replicas(self, delta: int) -> bool:
        """Move the replica count by *delta*; a plan's own servers per card step down to one.

        False when the planner holds the row and the step goes below its count.
        """
        count = max(1, self.replicas + delta)
        if delta < 0 and self.refuses_replicas and count < (self.plan_replicas or 1):
            return False
        ceiling = self.replica_ceiling
        stacked = ceiling is not None and self.replicas > ceiling
        if stacked and delta > 0:
            return True
        if stacked:
            self.devices = set(sorted(self.devices)[:1])
            self.tensor_split = None
        self.planned = False
        self.replicas = max(1, self.replicas + delta)
        self.clamp_replicas()
        self.release_if_unchosen()
        return True

    def release_if_unchosen(self) -> None:
        """Leave a row with no card and no choice to the planner."""
        planner_count = self.plan_replicas or 1
        unchosen = self.target is None and not self.devices and self.replicas <= planner_count
        if self.holds_no_card and unchosen:
            self.replicas = self.plan_replicas = planner_count
            self.planned = True


def _engine_cell(edit: _RoleEdit) -> Content:
    """The Engine column of one role row: the color mark and the name, or why there is none."""
    if not edit.model.strip():
        return Content.styled(msg.FLEET_ENGINE_UNSET, "$text-muted")
    if not edit.engine:
        return Content.styled(msg.ENGINE_NEEDS, "$warning")
    return engine_pill(edit.engine)


def _runs_a_server_per_card(row: RolePlacementView) -> bool:
    """Whether the plan runs a one-server-per-card role as several servers on cards."""
    one_per_card = ROLE_REGISTRY[row.role].one_server_per_card
    return one_per_card and row.replicas > 1 and row.target is not RoleTarget.CPU


def _holds_no_card(row: RolePlacementView) -> bool:
    return row.runs_on is not RunsOn.CARDS


def _keeps_the_plan(row: RolePlacementView, view: PlacementView) -> bool:
    """Whether the saved spec leaves an unnamed role to the planner."""
    return _holds_no_card(row) or row.role in view.co_tenants or _runs_a_server_per_card(row)


def _stepper(role: WorkerRole, replicas: int) -> Horizontal:
    """The replica count of a row between its minus and plus pills."""
    return Horizontal(
        FleetPill(" - ", id=f"rep-{role.value}-dec", classes="rep-pill"),
        Label(f"x{replicas}", id=f"repn-{role.value}", classes="rep-count"),
        FleetPill(" + ", id=f"rep-{role.value}-inc", classes="rep-pill"),
        classes="rep-stepper",
    )


def _named_entries(view: PlacementView) -> Mapping[WorkerRole, RolePlacement]:
    """The entries of the spec that *view* holds: saved, previewed or refused."""
    spec_json = view.spec_json or view.rejected_spec_json
    return PlacementSpec.from_json(spec_json).roles if spec_json else {}


def _edits_from_view(
    view: PlacementView, named: Mapping[WorkerRole, RolePlacement]
) -> dict[WorkerRole, _RoleEdit]:
    """One editor row per role: what the *named* spec entries say, else what the plan runs.

    A refused spec holds the user's choices, so its roles keep their rows and
    targets even when the plan runs something else for them.
    """
    edits: dict[WorkerRole, _RoleEdit] = {}
    for r in view.roles:
        entry = named.get(r.role)
        if entry is None:
            edits[r.role] = _RoleEdit(
                r.role,
                r.model,
                set(r.devices),
                r.replicas,
                r.tensor_split,
                planned=_keeps_the_plan(r, view),
                engine=r.engine,
                holds_no_card=_holds_no_card(r),
                plan_replicas=r.replicas,
            )
        elif view.rejected_spec_json:
            edits[r.role] = _edit_from_entry(r.role, r.model, entry)
        else:
            edits[r.role] = _RoleEdit(
                r.role,
                r.model,
                set(r.devices),
                r.replicas,
                r.tensor_split,
                entry.target,
                engine=r.engine,
                holds_no_card=_holds_no_card(r),
                plan_replicas=r.replicas if entry.target is RoleTarget.AUTO else None,
            )
    if view.rejected_spec_json and view.refusal_kind is not PlacementRefusal.WAITING_FOR_ENGINE:
        for role, entry in named.items():
            if role not in edits:
                edits[role] = _edit_from_entry(role, "", entry)
    return edits


def _edit_from_entry(role: WorkerRole, model: str, entry: RolePlacement) -> _RoleEdit:
    return _RoleEdit(
        role, model, set(entry.devices), entry.replicas, entry.tensor_split, entry.target
    )


class FleetBody(MountWhenAttached, Widget):
    """Live fleet GPU table and interactive placement editor."""

    app: LilbeeApp  # type: ignore[assignment]
    DEFAULT_CSS: ClassVar[str] = _CSS_FILE.read_text(encoding="utf-8")

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("e", "pick_engine", "Engine", show=True),
    ]

    applying: reactive[bool] = reactive(False)

    class PlacementReloading(Message):
        """Posted while an apply/clear reloads the fleet, so the chat screen can
        hold submissions until the reload finishes instead of racing it.

        ``restores_focus`` is True on the end message when the body gives the
        focus back to its own control, so the screen does not take it first.
        """

        def __init__(self, active: bool, *, restores_focus: bool = False) -> None:
            self.active = active
            self.restores_focus = restores_focus
            super().__init__()

    def __init__(self) -> None:
        super().__init__(id="fleet-body")
        self._edits: dict[WorkerRole, _RoleEdit] = {}
        self._device_indices: tuple[int, ...] = ()
        self._view_manual = False
        # The saved entries the screen loaded, and the rows the user pressed since. A
        # preview keeps both; a saved view replaces them.
        self._loaded: Mapping[WorkerRole, RolePlacement] | None = None
        self._touched: dict[WorkerRole, _RoleEdit] = {}
        self._page = 0
        # The header cell and the role toggles of each card; a page shows some of the cards.
        self._card_cells: dict[int, list[Label | FleetPill]] = {}
        self._refocus_id: str | None = None
        self._command_actions: dict[str, Callable[[], None]] = {
            _CMD_PREVIEW: self.action_preview,
            _CMD_APPLY: self.action_apply,
            _CMD_AUTO: self.action_clear,
        }

    def watch_applying(self, applying: bool) -> None:
        """Disable the editor controls while an apply/clear is in flight, surface a
        'Rebuilding fleet…' status so the reload isn't a silent idle screen, and tell
        the chat screen to hold submissions until the fleet finishes reloading.

        Disabling the editor takes the focus from a control inside it, and the
        re-render replaces every control, so the id of the focused control is kept
        and focus goes back to it when the change ends.
        """
        if applying:
            focused = self.app.focused
            if focused is not None and self in focused.ancestors:
                self._refocus_id = focused.id or _CMD_APPLY
        restores_focus = not applying and self._refocus_id is not None
        self.post_message(self.PlacementReloading(applying, restores_focus=restores_focus))
        with contextlib.suppress(NoMatches):
            self.query_one(_EDITOR_ID, Vertical).disabled = applying
        if applying:
            self._show_rebuilding()
        elif self._refocus_id is not None:
            self.call_after_refresh(self._restore_focus, self._refocus_id)
            self._refocus_id = None

    def _restore_focus(self, widget_id: str) -> None:
        """Focus the control *widget_id*, or the Apply pill when it is gone.

        A control the user focused during the change keeps the focus.
        """
        if self.app.focused is not None:
            return
        for selector in (f"#{widget_id}", f"#{_CMD_APPLY}"):
            # A control the re-render replaced stays in the DOM, hidden, until it is removed.
            for widget in self.query(selector):
                if widget.display and widget.focusable:
                    widget.focus()
                    return

    def _show_rebuilding(self) -> None:
        """Hold a 'Rebuilding fleet…' status until the reloaded fleet reports ready.

        The reload restarts a role and warms its model off-thread (tens of seconds
        for a tensor-split giant); without a positive status the editor is just a
        greyed, silent screen and the user cannot tell the apply took, or whether a
        stale draft still stands. The re-render that ``_change_placement`` runs once
        the fleet is ready (or the change failed) clears this back to the live state.
        """
        with contextlib.suppress(NoMatches):
            state = self.query_one(_STATE_ID, Static)
            state.update(msg.FLEET_STATE_REBUILDING)
            state.set_class(False, "-edited")
            state.set_class(False, "-manual")
            state.set_class(True, "-rebuilding")

    def compose(self) -> ComposeResult:
        with Vertical(id="placement-layout"):
            with Horizontal(id="placement-titlebar"):
                yield Static(msg.FLEET_TITLE, id="placement-title")
                yield Static("", id="placement-state")
                help_icon = Static(msg.FLEET_HELP_ICON, id="placement-help")
                help_icon.tooltip = msg.FLEET_HELP_TOOLTIP
                yield help_icon
            yield GpuFleetPanel()
            yield Static("", id="placement-backend", markup=False)
            yield Static("", id="placement-skipped", markup=False)
            yield Vertical(id="placement-editor")
            with Horizontal(id="placement-commands"):
                yield FleetPill(msg.FLEET_CMD_PREVIEW, id=_CMD_PREVIEW, classes="cmd-pill")
                yield FleetPill(msg.FLEET_CMD_APPLY, id=_CMD_APPLY, classes="cmd-pill")
                yield FleetPill(msg.FLEET_CMD_AUTO, id=_CMD_AUTO, classes="cmd-pill")
            yield Static("", id="placement-engines", markup=False)
            yield Static(_HINT, id="placement-hint")

    def on_mount(self) -> None:
        self._paint_engines()
        self.app.settings_changed_signal.subscribe(self, self._on_settings_changed)
        self._paint_known_cards()
        self._load_worker()

    def _on_settings_changed(self, payload: tuple[str, object]) -> None:
        if payload[0] in ENGINE_SETTING_KEYS:
            self._paint_engines()

    def _paint_engines(self) -> None:
        """Show the engine of each role, and the notice for a role that fell back."""
        views = engine_service.roles()
        notices = list(dict.fromkeys(v.notice for v in views if v.notice))
        self.query_one("#placement-engines", Static).update(
            "\n".join([chips_text(views), *notices])
        )
        self._refresh_engine_cells(views)

    def _refresh_engine_cells(self, views: list[engine_service.RoleView]) -> None:
        """Repaint the Engine column from the engine each role runs on now."""
        live = {view.role: view.engine for view in views}
        for role, edit in self._edits.items():
            if role in live:
                edit.engine = live[role]
            with contextlib.suppress(NoMatches):
                self.query_one(f"#{_ENGINE_PILL_PREFIX}{role.value}", FleetPill).update(
                    _engine_cell(edit)
                )

    def action_pick_engine(self) -> None:
        """Open the engine picker for the role row that holds the focus."""
        focused = self.app.focused
        found = _ROW_PILL_RE.match(focused.id or "") if focused is not None else None
        if found is not None:
            self.pick_engine(WorkerRole(found.group(1)))

    def pick_engine(self, role: WorkerRole) -> None:
        """Open the engine picker for *role*; the choice is saved for the model of the role."""
        from lilbee.cli.tui.screens.engine_picker import open_engine_picker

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
            options=engine_service.engine_options(view.model, role=view.role),
            picked=lambda option: self._on_engine_picked(view, option),
            notice=msg.ENGINE_PICKER_NO_ENGINE.format(model=view.model),
        )

    def _on_engine_picked(
        self, view: engine_service.RoleView, option: engine_service.EngineOption | None
    ) -> None:
        if option is not None:
            choose_for_model(self.app, view.model, option, role=view.role)

    def _paint_known_cards(self) -> None:
        """Show the cards already read while the placement loads."""
        if gpus := known_gpus():
            panel = self.query_one(_FLEET_PANEL_ID, GpuFleetPanel)
            panel.set_devices(gpus, labels={g.index: g.label for g in gpus})

    @work(thread=True, exit_on_error=False)
    def _load_worker(self) -> None:
        """Fetch placement off the UI thread and populate the widget.

        get_placement resolves the plan, which can spawn a device-probe
        subprocess on a cold cache -- too slow for the event loop.
        """
        try:
            refresh_saved_placement()
            view = get_placement()
        except Exception as exc:
            log.debug("Failed to load placement", exc_info=True)
            call_from_thread(self, self._render_load_failure, str(exc))
            return
        call_from_thread(self, self._render_saved, view)

    def _render_load_failure(self, reason: str) -> None:
        """Name the placement-load failure in the panel instead of probing forever."""
        self.query_one(_FLEET_PANEL_ID, GpuFleetPanel).set_probe_failed(reason)
        self.notify(reason, severity="error")

    # -- rendering -------------------------------------------------------

    def _render_saved(self, view: PlacementView) -> None:
        """Render the saved placement; no press applies to it."""
        self._loaded = _named_entries(view)
        self._touched = {}
        self._render_view(view)

    def _render_view(self, view: PlacementView) -> None:
        """Reset the widget (title, live table, editor) from a resolved placement view."""
        self._view_manual = view.manual
        self._device_indices = tuple(g.index for g in view.gpus)
        edits = _edits_from_view(view, _named_entries(view))
        # Rows render in _EDITOR_ROLE_ORDER; any role beyond it keeps plan order.
        self._edits = {role: edits.pop(role) for role in _EDITOR_ROLE_ORDER if role in edits}
        self._edits.update(edits)
        self._page = 0
        self._build_editor()
        self._refresh_title(dirty=False)
        self._update_fleet_panel(view)
        self.query_one("#placement-backend", Static).update(
            msg.backend_line(view.engine_backend, view.unanswered_engine)
        )
        self._render_skipped(view)
        if view.swap_classes:
            self.notify(swap_summary(view.swap_classes), severity="information")
        if view.unplaceable:
            names = ", ".join(role.value for role in view.unplaceable)
            self.notify(f"Does not fit: {names}", severity="warning")

    def _render_skipped(self, view: PlacementView) -> None:
        """Show a line per role skipped, why a saved spec is refused, and any hidden GPU."""
        widget = self.query_one(_SKIPPED_ID, Static)
        lines = [
            msg.FLEET_MODEL_NOT_DOWNLOADED.format(
                role=skipped.role.value, model=_clean_model_name(skipped.model)
            )
            for skipped in view.skipped_not_installed
        ]
        lines.extend(
            msg.FLEET_ROLE_WITHOUT_ENGINE.format(role=skipped.role.value, notice=skipped.notice)
            for skipped in view.skipped_no_engine
        )
        lines.extend(unknown.notice for unknown in view.size_unknown)
        lines.extend(tight.notice for tight in view.tight)
        lines.extend(short.notice for short in view.low_memory)
        if view.refusal:
            lines.append(view.refusal)
        if view.pins_dropped:
            lines.append(view.pins_dropped)
        if view.refusal and view.clear_instruction:
            lines.append(view.clear_instruction)
        if view.hidden_note:
            lines.append(view.hidden_note)
        widget.display = bool(lines)
        widget.update("\n".join(lines))

    def _page_devices(self) -> tuple[int, ...]:
        """The GPU indices visible on the current page."""
        start = self._page * _PLACEMENT_PAGE_SIZE
        return self._device_indices[start : start + _PLACEMENT_PAGE_SIZE]

    def _page_count(self) -> int:
        """Number of GPU pages at the current fleet size."""
        n = len(self._device_indices)
        return max(1, (n + _PLACEMENT_PAGE_SIZE - 1) // _PLACEMENT_PAGE_SIZE)

    def _build_editor(self) -> None:
        """Rebuild the placement grid: GPU header, one row per role, optional pager.

        Every card gets its controls, and only those of the current page show.
        A single-GPU fleet keeps the grid: every role can only live on that card,
        or on the CPU, so the cpu choice is what the drawer offers there.
        """
        container = self.query_one(_EDITOR_ID, Vertical)
        container.remove_children()
        if len(self._device_indices) == 1:
            container.mount(Label(msg.FLEET_SINGLE_GPU_NOTE, classes="single-gpu-note"))
        self._card_cells = {idx: [] for idx in self._device_indices}
        widgets: list[Horizontal] = [self._gpu_header_row()]
        for role, edit in self._edits.items():
            kind = _role_kind(role)
            children: list[FleetPill | Label] = [
                Label(f"{role.value:<7}", classes="role-name"),
                FleetPill(
                    _engine_cell(edit),
                    id=f"{_ENGINE_PILL_PREFIX}{role.value}",
                    classes="engine-pill",
                ),
            ]
            for idx in self._device_indices:
                on = " on" if idx in edit.devices else ""
                toggle = FleetPill(
                    f" {idx} ", id=f"dev-{role.value}-{idx}", classes=f"dev-toggle {kind}{on}"
                )
                self._card_cells[idx].append(toggle)
                children.append(toggle)
            for target in _TARGET_CHOICES:
                on = " on" if edit.target is target else ""
                children.append(
                    FleetPill(
                        f" {target.value} ",
                        id=f"tgt-{role.value}-{target.value}",
                        classes=f"dev-toggle {kind}{on}",
                    )
                )
            stepper: list[Horizontal] = []
            if role in _REPLICA_ROLES:
                stepper.append(_stepper(role, edit.replicas))
            elif role in _SINGLE_ROLES:
                children.append(Label(msg.FLEET_TAG_SINGLE, classes="role-tag"))
            else:
                tag = Label(msg.FLEET_TAG_SPLIT, id=f"split-{role.value}", classes="role-tag")
                tag.display = len(edit.devices) > 1
                children.append(tag)
            choices = Horizontal(*children, classes="role-choices")
            widgets.append(Horizontal(choices, *stepper, classes="role-row"))
        self._show_page()
        container.mount(*widgets)
        if self._page_count() > 1:
            container.mount(self._pager_row())

    def _gpu_header_row(self) -> Horizontal:
        """A header labelling the GPU columns."""
        cells: list[Label] = [
            Label("GPU", classes="role-name gpu-hdr-lead"),
            Label(msg.FLEET_ENGINE_HEADER, classes="engine-hdr"),
        ]
        for idx in self._device_indices:
            cell = Label(str(idx), classes="gpu-hdr")
            self._card_cells[idx].append(cell)
            cells.append(cell)
        return Horizontal(*cells, classes="gpu-header-row")

    def _show_page(self) -> None:
        """Show the columns of the cards on the current page, and name the page."""
        visible = self._page_devices()
        for idx, cells in self._card_cells.items():
            for cell in cells:
                cell.display = idx in visible
        # Queries for any number of matches: a new view replaces the rows in steps.
        for info in self.query(".pg-info").results(Label):
            info.update(self._page_info())

    def _page_info(self) -> str:
        """The pager text for the current page."""
        first = self._page * _PLACEMENT_PAGE_SIZE
        return msg.FLEET_PAGE_INFO.format(
            first=first,
            last=first + len(self._page_devices()) - 1,
            page=self._page + 1,
            pages=self._page_count(),
        )

    def _pager_row(self) -> Horizontal:
        """Prev/next controls and a page indicator for fleets past one page."""
        return Horizontal(
            FleetPill(" ◄ ", id="pg-prev", classes="pg-pill"),
            Label(self._page_info(), classes="pg-info"),
            FleetPill(" ► ", id="pg-next", classes="pg-pill"),
            classes="pager-row",
        )

    def _refresh_title(self, *, dirty: bool) -> None:
        """Reflect the placement mode in the state segment beside the title pill."""
        state = self.query_one(_STATE_ID, Static)
        if dirty:
            state.update(msg.FLEET_STATE_EDITED)
        else:
            state.update(msg.FLEET_STATE_MANUAL if self._view_manual else msg.FLEET_STATE_AUTO)
        state.set_class(dirty, "-edited")
        state.set_class(not dirty and self._view_manual, "-manual")
        state.set_class(False, "-rebuilding")

    def _update_fleet_panel(self, view: PlacementView) -> None:
        """Push the current device list and roles into the fleet panel."""
        try:
            panel = self.query_one(_FLEET_PANEL_ID, GpuFleetPanel)
        except NoMatches:
            return
        labels = {g.index: g.label for g in view.gpus}
        roles: dict[int, Badge] = {}
        for r in view.roles:
            short_model = _clean_model_name(r.model) if r.model else ""
            text = f"{r.role.value} - {short_model}" if short_model else r.role.value
            badge: Badge = (
                Content.assemble(engine_dot(r.engine), " ", (text, "$secondary"))
                if r.engine
                else text
            )
            for idx in r.devices:
                roles[idx] = badge
        panel.set_devices(view.gpus, labels=labels, roles=roles)

    # -- editor state ----------------------------------------------------

    def _draft(self) -> PlacementDraft:
        """The rows the user pressed, to lay on the saved placement.

        Raises PlacementError for a row that cannot be saved as it stands.
        """
        changed = {role: self._entry_of(edit) for role, edit in self._touched.items()}
        normalize_placement(PlacementSpec(roles=changed))
        released = frozenset(role for role, edit in self._touched.items() if edit.planned)
        return PlacementDraft(self._loaded, changed, released, tuple(self._edits))

    def _draft_or_notice(self) -> PlacementDraft | None:
        """The draft of the rows, or None after a message that says why there is none."""
        try:
            return self._draft()
        except PlacementError as exc:
            self.notify(str(exc), severity="error")
            return None

    def _entry_of(self, edit: _RoleEdit) -> RolePlacement:
        """The placement entry that the row *edit* stands for."""
        if edit.refuses_replicas and edit.replicas > (edit.plan_replicas or 1):
            raise PlacementError(msg.FLEET_AUTO_ROW_REPLICAS.format(role=edit.role.value))
        if edit.planned:
            return RolePlacement(devices=(), target=RoleTarget.AUTO)
        if edit.target in _TARGET_CHOICES:
            replicas = edit.replicas if edit.target is RoleTarget.CPU else 1
            return RolePlacement(devices=(), replicas=replicas, target=edit.target)
        if not edit.devices:
            raise PlacementError(f"{edit.role.value} needs at least one GPU")
        devices = tuple(sorted(edit.devices))
        # Keep a loaded manual split only while it still matches the device set;
        # a stale-length split would be rejected by the spec validator.
        split = (
            edit.tensor_split
            if edit.tensor_split and len(edit.tensor_split) == len(devices)
            else None
        )
        return RolePlacement(
            devices=devices, replicas=edit.replicas, tensor_split=split, target=edit.target
        )

    def _choose_target(self, key: str) -> None:
        """Toggle the cpu or auto choice named by *key* (``role-target``) on its role."""
        role_value, target_value = key.rsplit("-", 1)
        edit = self._edits[WorkerRole(role_value)]
        self._touched[edit.role] = edit
        chosen = RoleTarget(target_value)
        edit.planned = False
        edit.target = None if edit.target is chosen else chosen
        if edit.target is not None:
            edit.devices = set()
            edit.tensor_split = None
        if edit.target is RoleTarget.AUTO and edit.refuses_replicas:
            edit.replicas = edit.plan_replicas or 1
        edit.release_if_unchosen()
        self._repaint_row(edit)

    def _repaint_row(self, edit: _RoleEdit) -> None:
        """Show the choices and the count of *edit* on the controls its row already has."""
        role = edit.role.value
        lit = {f"dev-{role}-{idx}": idx in edit.devices for idx in self._device_indices}
        lit |= {f"tgt-{role}-{t.value}": edit.target is t for t in _TARGET_CHOICES}
        # One query for all the toggles: one for each card is slow on a host with many cards.
        for pill in self.query(".dev-toggle").results(FleetPill):
            on = lit.get(pill.id or "")
            if on is not None:
                pill.set_class(on, "on")
        # Queries for any number of matches: a new view replaces the rows in steps.
        for count in self.query(f"#repn-{role}").results(Label):
            count.update(f"x{edit.replicas}")
        for tag in self.query(f"#split-{role}"):
            tag.display = len(edit.devices) > 1

    def _toggle_card(self, key: str) -> None:
        """Toggle the card named by *key* (``role-index``) on its role."""
        role_value, idx_str = key.rsplit("-", 1)
        role = WorkerRole(role_value)
        edit = self._edits[role]
        self._touched[role] = edit
        idx = int(idx_str)
        edit.planned = False
        # A card the machine no longer has cannot stay beside the one just picked.
        edit.devices &= set(self._device_indices)
        # Editing the device set invalidates any loaded manual split (its
        # length was sized for the old cards); fall back to a capacity split.
        edit.tensor_split = None
        if edit.target in _TARGET_CHOICES:
            # A card pressed on a cpu or auto role puts the role on that card alone.
            edit.target = None
            edit.devices = {idx}
            edit.clamp_replicas()
        elif role in _SINGLE_ROLES:
            # Single pinned instance: the picked card becomes the only one.
            edit.devices = {idx}
        elif idx not in edit.devices:
            edit.devices.add(idx)
        elif len(edit.devices) > 1:  # keep at least one GPU per role
            edit.devices.discard(idx)
        self._repaint_row(edit)

    def on_fleet_pill_pressed(self, event: FleetPill.Pressed) -> None:
        """Handle a GPU toggle, a replica -/+ press, or a command pill."""
        bid = event.pill.id or ""
        command = self._command_actions.get(bid)
        if command is not None:
            command()
            return
        if bid.startswith(_ENGINE_PILL_PREFIX):
            self.pick_engine(WorkerRole(bid.removeprefix(_ENGINE_PILL_PREFIX)))
            return
        if bid in ("pg-prev", "pg-next"):
            step = -1 if bid == "pg-prev" else 1
            self._page = min(max(0, self._page + step), self._page_count() - 1)
            self._show_page()
            return
        if bid.startswith("tgt-"):
            self._choose_target(bid.removeprefix("tgt-"))
        elif bid.startswith("dev-"):
            self._toggle_card(bid.removeprefix("dev-"))
        elif bid.startswith("rep-"):
            role_value, op = bid.removeprefix("rep-").rsplit("-", 1)
            role = WorkerRole(role_value)
            edit = self._edits[role]
            if not edit.step_replicas(1 if op == "inc" else -1):
                self.notify(msg.FLEET_AUTO_ROW_REPLICAS.format(role=role.value), severity="warning")
                return
            self._touched[role] = edit
            self._repaint_row(edit)
        else:
            return
        self._refresh_title(dirty=True)

    # -- actions ---------------------------------------------------------

    def action_preview(self) -> None:
        """Resolve the edited placement against the hardware without applying it."""
        draft = self._draft_or_notice()
        if draft is not None:
            self._preview_worker(draft)

    @work(thread=True, exit_on_error=False)
    def _preview_worker(self, draft: PlacementDraft) -> None:
        try:
            view = preview_placement(draft.onto_saved())
            call_from_thread(self, self._render_preview, view, draft)
        except PlacementChangedError as exc:
            call_from_thread(self, self.notify, str(exc), severity="error")
            call_from_thread(self, self._load_worker)
        except Exception as exc:
            call_from_thread(self, self.notify, str(exc), severity="error")

    def _render_preview(self, view: PlacementView, draft: PlacementDraft) -> None:
        """Render the preview of *draft*, or preview again when the rows changed since.

        The editor control that had the focus gets it back.
        """
        current = self._draft_or_notice()
        if current is None:
            return
        if current != draft:
            self._preview_worker(current)
            return
        focused = self.app.focused
        editor = self.query_one(_EDITOR_ID, Vertical)
        kept = focused.id if focused is not None and editor in focused.ancestors else None
        if kept is not None:
            self.screen.set_focus(None)
        self._render_view(view)
        if kept is not None:
            self.call_after_refresh(self._restore_focus, kept)

    def action_apply(self) -> None:
        """Apply the edited placement (persists and reloads the fleet)."""
        if self.applying:
            return
        draft = self._draft_or_notice()
        if draft is None:
            return
        self.applying = True
        self._apply_worker(draft)

    @work(thread=True, exit_on_error=False)
    def _apply_worker(self, draft: PlacementDraft) -> None:
        self._change_placement(lambda: set_placement(*draft.onto_saved_for_write()))

    def action_clear(self) -> None:
        """Restore automatic placement."""
        if self.applying:
            return
        self.applying = True
        self._clear_worker()

    @work(thread=True, exit_on_error=False)
    def _clear_worker(self) -> None:
        self._change_placement(lambda: set_placement(None))

    def _change_placement(self, change: Callable[[], PlacementView]) -> None:
        """Apply a placement change off the UI thread, then render a view.

        ``applying`` (and with it the chat screen's submit hold) stays up until the
        restarted chat role actually serves: releasing when the reload returns
        still leaves the model warming, and a prompt sent then races the restart
        instead of getting an answer. A change that succeeds renders the view it
        returned: when the plan cannot be read, that view names the models the
        running fleet still serves, and a fresh read of the placement cannot.
        The live placement is read only after a change that raised, so a
        rejected or failed draft returns to the current read-only state instead
        of stranding the stale 'edited'/won't-fit editor.
        """
        error: str | None = None
        view: PlacementView | None = None
        try:
            view = change()
            wait_chat_ready()
        except Exception as exc:
            error = str(exc)
        try:
            if view is None:
                refresh_saved_placement()
                view = get_placement()
            call_from_thread(self, self._render_saved, view)
        except Exception as exc:
            error = error or str(exc)
        if error is not None:
            call_from_thread(self, self.notify, error, severity="error")
        call_from_thread(self, setattr, self, "applying", False)
