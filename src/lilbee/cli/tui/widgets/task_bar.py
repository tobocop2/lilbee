"""TaskBar widget: slim 1-line status indicator polling the shared TaskQueue."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from textual import work
from textual.app import ComposeResult
from textual.content import Content
from textual.timer import Timer
from textual.widgets import Label, Static

from lilbee.catalog.formatting import display_label_for_ref
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.task_queue import Task, TaskQueue, TaskStatus
from lilbee.cli.tui.thread_safe import call_from_thread
from lilbee.cli.tui.widgets.task_bar_controller import TaskBarController
from lilbee.providers.warm_progress import WarmPhase, WarmProgress

if TYPE_CHECKING:
    from lilbee.cli.tui.app import LilbeeApp

log = logging.getLogger(__name__)

_CSS_FILE = Path(__file__).parent / "task_bar.tcss"

_DONE_FLASH_SECONDS = 2.0
# Columns the bar keeps for its dot and the space around it, before a line's text.
_LINE_MARGIN = 4
_HINT_GAP = "    "
_ELLIPSIS = "…"
# The narrowest a task name is cut to so that the hint stays.
_HINT_NAME_CELLS = 12
# The narrowest a task name is cut to at all.
_CUT_NAME_CELLS = 3
_POLL_INTERVAL_ACTIVE_S = 0.1
_POLL_INTERVAL_IDLE_S = 1.0

# Flash outcome when several tasks finish together: the highest one wins.
_FLASH_PRIORITY: dict[TaskStatus, int] = {
    TaskStatus.DONE: 0,
    TaskStatus.PARTIAL: 1,
    TaskStatus.FAILED: 2,
}
# Dot colour and copy of the flash outcomes that name no count.
_FLASH_STEADY: dict[TaskStatus, tuple[str, str]] = {
    TaskStatus.DONE: ("$success", msg.TASKBAR_ALL_DONE),
    TaskStatus.PARTIAL: ("$warning", msg.TASKBAR_PARTIAL),
}

# Pulsing-dot cadence: on/off flip at half of this tick count.
# 10 Hz poll x 5 = 500 ms per half cycle, which is a 1 Hz dot pulse,
# matching the active-row rail pulse in the Task Center.
_DOT_PULSE_HALF_TICKS = 5
_DOT_GLYPH = "●"

# Warm bar width; fill/track glyphs come from msg.progress_bar_glyphs() at
# render time, matching the fleet panel bars.
_WARM_BAR_WIDTH = 12


# Indeterminate sweep (the engine-load phases have no byte signal): a lit window
# that walks the track so the bar reads as "working", not stalled. Advanced by the
# poll tick. Preferred over a spinner glyph: the moving bar reads as progress at a
# glance, which is what a multi-second model load needs.
_WARM_SWEEP_WIDTH = 3


def _progress_bar(fraction: float) -> str:
    """A determinate fill bar for the byte-progress (reading-weights) phase."""
    fill, track = msg.progress_bar_glyphs()
    filled = round(max(0.0, min(1.0, fraction)) * _WARM_BAR_WIDTH)
    return fill * filled + track * (_WARM_BAR_WIDTH - filled)


def _sweep_bar(tick: int) -> str:
    """An indeterminate bar with a lit window of fixed width walking (and wrapping)
    across the track, keyed to *tick*, so it always shows motion, never a blank."""
    fill, track = msg.progress_bar_glyphs()
    start = tick % _WARM_BAR_WIDTH
    lit = {(start + offset) % _WARM_BAR_WIDTH for offset in range(_WARM_SWEEP_WIDTH)}
    return "".join(fill if i in lit else track for i in range(_WARM_BAR_WIDTH))


def _warm_detail(progress: WarmProgress | None, tick: int = 0) -> str | None:
    """A moving bar plus the phase word for the warm line.

    A determinate byte bar while paging weights, an indeterminate sweep while the
    engine starts and loads (no byte signal). None once past an active phase, so
    the caller drops the line entirely instead of showing a stalled indicator.
    """
    if progress is None:
        return None
    if progress.phase is WarmPhase.STARTING:
        return f"{_sweep_bar(tick)}  {msg.TASKBAR_WARM_STARTING}"
    if progress.phase is WarmPhase.LOADING_ENGINE:
        return f"{_sweep_bar(tick)}  {msg.TASKBAR_WARM_LOADING}"
    if progress.phase is WarmPhase.READING_WEIGHTS:
        fraction = progress.bytes_done / progress.bytes_total if progress.bytes_total else 0.0
        pct = int(fraction * 100)
        return f"{_progress_bar(fraction)}  {msg.TASKBAR_WARM_READING.format(pct=pct)}"
    return None


def _clip(text: str, cells: int) -> str:
    """*text* in at most *cells* columns, one at least, ending in an ellipsis when cut."""
    return Content(text).truncate(max(cells, 1), ellipsis=True).plain


class TaskBar(Static):
    """Slim 1-line status indicator for background tasks.

    Shows a compact summary when tasks are active and hides when idle.
    Detailed progress (spinners, progress bars, task panels) lives in
    the Task Center screen, accessible via ``t``.
    """

    app: LilbeeApp  # type: ignore[assignment]

    # NOTE: no ``dock: bottom`` here. TaskBar is always mounted inside a
    # ``BottomBars`` container that owns the dock; multiple dock-bottom
    # siblings overlap at the same row in Textual (see BottomBars docstring).
    DEFAULT_CSS: ClassVar[str] = _CSS_FILE.read_text(encoding="utf-8")

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._tick_count = 0
        # Timestamp (tick count) at which the current flash started.
        # None when no flash is active. The 2 s completion/failure
        # flash holds the coloured dot + summary past queue drain.
        self._flash_until_tick: int | None = None
        self._flash_outcome: TaskStatus | None = None
        # Failures among the just-finished batch (not all of persistent history).
        self._flash_failed_count: int = 0
        # Task ids we've already flashed on. Task Center rows linger in
        # history after DONE/FAILED/CANCELLED so the user can review
        # recent work; without this gate the bar would re-flash the same
        # task every poll because ``history[-1]`` keeps matching.
        self._flashed_ids: set[str] = set()
        # Fingerprint of the most recently painted label state. Each
        # tick fires at 10 Hz; if nothing visible has changed (no new
        # tasks, no progress shift, no pulse-phase flip) the heavy
        # ``Label.update`` -- which re-segments + re-styles the line --
        # is skipped. Visible idle cost drops from "every tick" to "on
        # actual change", recovering ~5-8 ms/sec on idle screens.
        self._last_render_fingerprint: tuple[object, ...] | None = None
        # Poll handle. Set in on_mount and cleared in on_unmount; declared
        # here so on_unmount can read it directly without a getattr fallback.
        self._interval: Timer | None = None
        # True when no work is visible: the timer drops to 1 Hz here since
        # the fingerprint cache short-circuits the render path. Flips
        # back on the first non-idle event.
        self._idle_mode: bool = True
        # Answer of the last engine probe; the tick reads it, a worker refreshes it.
        self._engine_ready = False
        self._engine_probing = False

    def compose(self) -> ComposeResult:
        yield Label("", id="task-status-label")

    def on_mount(self) -> None:
        # Capture the handle so we can cancel the poll on unmount. Without
        # this, a screen push/pop cycle leaves the previous TaskBar's
        # interval firing against a detached widget, racing with the new
        # TaskBar and occasionally setting ``display=False`` on the live
        # instance. Arm the idle cadence before the first refresh, so a
        # refresh that finds work in flight replaces this one timer.
        self._interval = self.set_interval(_POLL_INTERVAL_IDLE_S, self._tick)
        self._refresh_display()

    def on_resize(self) -> None:
        # A hidden bar has no width, so its first line is composed again once it has one.
        self._refresh_display()

    def on_unmount(self) -> None:
        if self._interval is not None:
            self._interval.stop()
            self._interval = None

    @property
    def _controller(self) -> TaskBarController:
        return self.app.task_bar

    @property
    def queue(self) -> TaskQueue:
        """Expose the shared queue for callers that iterate or advance it."""
        return self._controller.queue

    def add_task(
        self,
        name: str,
        task_type: str,
        fn: Callable[[], None] | None = None,
        *,
        indeterminate: bool = False,
    ) -> str:
        """Enqueue a task via the app's controller. Returns the task_id."""
        return self._controller.add_task(name, task_type, fn, indeterminate=indeterminate)

    def update_task(
        self,
        task_id: str,
        progress: float,
        detail: str = "",
        *,
        indeterminate: bool | None = None,
    ) -> None:
        self._controller.update_task(task_id, progress, detail, indeterminate=indeterminate)

    def complete_task(self, task_id: str) -> None:
        self._controller.complete_task(task_id)

    def fail_task(self, task_id: str, detail: str = "") -> None:
        self._controller.fail_task(task_id, detail)

    def cancel_task(self, task_id: str) -> None:
        self._controller.cancel_task(task_id)

    def _tick(self) -> None:
        """Poll the shared queue and re-render."""
        self._tick_count += 1
        self._refresh_display()

    def _sync_poll_cadence(self, fully_idle: bool) -> None:
        """Re-arm the poll timer at idle/active cadence on state transitions."""
        if fully_idle == self._idle_mode:
            return
        self._idle_mode = fully_idle
        if self._interval is not None:
            self._interval.stop()
        interval = _POLL_INTERVAL_IDLE_S if fully_idle else _POLL_INTERVAL_ACTIVE_S
        self._interval = self.set_interval(interval, self._tick)

    def _refresh_display(self) -> None:
        """Rebuild the 1-line status label from the shared queue.

        Visual language:
        - Leading ``●`` pulses ``$primary`` <-> ``$primary-lighten-2`` at 1 Hz
          when anything is active. Dim ``$text-muted`` when only queued tasks
          remain, ``$success`` during a completion flash, ``$warning`` when a
          finished task left files partly read or unread, ``$error`` during a
          failure flash.
        - The text either reads ``{name} {pct}`` (one active, zero queued),
          ``{N} tasks running`` (plural), ``{N} queued`` (throttle mode),
          or the flash copy.
        - Right-aligned muted-italic ``Press t for Tasks`` hint.
        """
        queue = self.queue
        active = queue.active_tasks
        queued = queue.queued_tasks
        history = queue.history

        # Drop flashed-id entries for tasks the user has cleared from
        # history. Without this prune, the set grows unbounded over a
        # long session even though any id not in history can't re-flash.
        if self._flashed_ids:
            live_ids = {t.task_id for t in history}
            self._flashed_ids &= live_ids

        in_flash = self._flash_until_tick is not None and self._tick_count <= self._flash_until_tick
        if not in_flash:
            self._flash_until_tick = None
            self._flash_outcome = None
            # Flash on the freshest completion that hasn't been flashed
            # yet. History now persists (rows show as DONE in Task
            # Center until cleared), so we must gate by task_id instead
            # of "history is non-empty".
            if not active and not queued and history:
                new_done = [
                    t
                    for t in history
                    if t.task_id not in self._flashed_ids and t.status in _FLASH_PRIORITY
                ]
                if new_done:
                    for t in new_done:
                        self._flashed_ids.add(t.task_id)
                    self._flash_until_tick = self._tick_count + int(
                        _DONE_FLASH_SECONDS / _POLL_INTERVAL_ACTIVE_S
                    )
                    self._flash_failed_count = sum(
                        1 for t in new_done if t.status == TaskStatus.FAILED
                    )
                    self._flash_outcome = max(
                        (t.status for t in new_done), key=_FLASH_PRIORITY.__getitem__
                    )

        cancelling = self._controller.cancelling_tasks()
        idle = (
            not active
            and not queued
            and not cancelling
            and not in_flash
            and self._flash_outcome is None
        )
        pending = self._controller.pending_sync_count if idle else 0
        spawning_roles = sorted(self._controller.spawning_roles) if idle else []
        # Computed regardless of task activity: a chat warm holds the user's input
        # disabled, so it outranks a passive task summary (which stays in the Task
        # Center). Hiding it behind a background sync left a dead input unexplained.
        warm_line = self._warm_line()
        upgrade_line = self._upgrade_line()
        fully_idle = (
            idle
            and pending == 0
            and not spawning_roles
            and warm_line is None
            and upgrade_line is None
        )
        self._sync_poll_cadence(fully_idle)
        if fully_idle:
            self.display = False
            self._last_render_fingerprint = None
            return

        self.display = True
        dot_color, summary = self._status_line(
            active,
            queued,
            spawning_roles,
            pending,
            warm_line,
            upgrade_line,
            idle=idle,
            cancelling=cancelling,
        )
        hint_text = self._hint_copy()
        # Fingerprint captures every variable the label content depends
        # on. Recomputing it is essentially free; the win comes from
        # skipping ``Label.update`` when nothing visible has changed,
        # since update re-segments and re-styles the whole line.
        fingerprint: tuple[object, ...] = (
            dot_color,
            summary,
            hint_text,
            in_flash,
            self._flash_outcome,
            pending,
            tuple(spawning_roles),
            warm_line,
            upgrade_line,
            self.size.width,
        )
        if fingerprint == self._last_render_fingerprint:
            return
        self._last_render_fingerprint = fingerprint

        tail = Content.assemble(_HINT_GAP, Content.from_markup(f"[i dim]{hint_text}[/]"))
        room = self._line_room()
        # The hint shows whole or not at all, and the line takes the columns it needs first.
        if room is not None and summary.cell_length + tail.cell_length > room:
            summary, tail = summary.truncate(room, ellipsis=True), Content("")
        label_text = Content.assemble(
            " ",
            Content.from_markup(f"[{dot_color}]{_DOT_GLYPH}[/]"),
            "  ",
            summary,
            tail,
        )
        with contextlib.suppress(Exception):
            label = self.query_one("#task-status-label", Label)
            label.update(label_text)

    def _status_line(
        self,
        active: list,  # type: ignore[type-arg]
        queued: list,  # type: ignore[type-arg]
        spawning_roles: list[str],
        pending: int,
        warm_line: str | None,
        upgrade_line: str | None,
        *,
        idle: bool,
        cancelling: list[Task] | None = None,
    ) -> tuple[str, Content]:
        """Pick the dot color and summary text for the current bar state."""
        if upgrade_line is not None:
            return "$primary", Content(upgrade_line)
        if warm_line is not None:
            return "$primary", Content(warm_line)
        if idle and spawning_roles:
            return "$primary", Content(self._spawning_workers_template(spawning_roles))
        if idle and pending > 0:
            template = self._pending_sync_template(pending)
            return "$text-muted", Content.from_markup(template.format(count=pending))
        return self._compose_segments(active, queued, cancelling or [])

    @work(thread=True, group="engine-probe", exit_on_error=False)
    def _probe_engine(self) -> None:
        """Ask the engine whether chat is ready, off the UI thread."""
        from lilbee.app.placement import chat_engine_ready

        ready = False
        try:
            ready = chat_engine_ready()
        finally:
            call_from_thread(self, self._apply_engine_probe, ready)

    def _apply_engine_probe(self, ready: bool) -> None:
        self._engine_ready = ready
        self._engine_probing = False

    def _line_room(self) -> int | None:
        """The columns for a line and its hint; None before the bar has a width."""
        width = self.size.width
        return width - _LINE_MARGIN if width else None

    def _upgrade_line(self) -> str | None:
        """The running library upgrade's line, clipped to the bar; None when none runs."""
        line = self._controller.library_upgrade_line()
        room = self._line_room()
        if line is None or room is None or len(line) <= room:
            return line
        head, separator, seconds = line.rpartition(" · ")
        keep = room - len(separator) - len(seconds) - len(_ELLIPSIS)
        return f"{head[: max(keep, 0)]}{_ELLIPSIS}{separator}{seconds}"

    def _warm_line(self) -> str | None:
        """The cold-start chat warm line, or None when chat isn't warming.

        Reads the answer of the last engine probe; a worker refreshes it, so the UI
        thread never waits on the engine.
        """
        from lilbee.app.placement import active_chat_warm_snapshot

        progress = active_chat_warm_snapshot()
        if progress is None:
            self._engine_ready = False
        elif not self._engine_probing:
            self._engine_probing = True
            self._probe_engine()
        detail = _warm_detail(None if self._engine_ready else progress, self._tick_count)
        if detail is None:
            return None
        name = (
            display_label_for_ref(progress.model_ref)
            if progress is not None and progress.model_ref
            else msg.TASKBAR_WARM_FALLBACK_NAME
        )
        room = self._line_room()
        if room is not None:
            # The name gives way, so that the phase stays readable.
            rest = Content(msg.TASKBAR_WARM_LINE.format(name="", detail=detail))
            name = _clip(name, room - rest.cell_length)
        return msg.TASKBAR_WARM_LINE.format(name=name, detail=detail)

    def _spawning_workers_template(self, roles: list[str]) -> str:
        """Render the active worker-warmup hint for the bottom bar."""
        labels = ", ".join(role.replace("_", " ") for role in roles)
        template = msg.TASKBAR_STARTING_WORKER if len(roles) == 1 else msg.TASKBAR_STARTING_WORKERS
        return template.format(labels=labels)

    def _pending_sync_template(self, pending: int) -> str:
        """Pick the singular/plural hint, swapping in the Esc-prefixed copy
        when a text field swallows printable characters before bindings fire.
        """
        input_focused = self._typing_in_a_field()
        if pending == 1:
            return (
                msg.TASKBAR_SYNC_PENDING_ONE_INPUT
                if input_focused
                else msg.TASKBAR_SYNC_PENDING_ONE
            )
        return (
            msg.TASKBAR_SYNC_PENDING_PLURAL_INPUT
            if input_focused
            else msg.TASKBAR_SYNC_PENDING_PLURAL
        )

    def _typing_in_a_field(self) -> bool:
        """Whether a text field has the focus, so a printable key types into it."""
        from textual.widgets import Input, TextArea

        try:
            focused = self.app.focused
        except Exception:
            return False
        # The chat box is a TextArea, every other field an Input.
        return isinstance(focused, (Input, TextArea))

    def _hint_copy(self) -> str:
        """The hint that opens Tasks: ``Esc`` first while a text field takes the ``t``."""
        return msg.TASKBAR_HINT_INPUT if self._typing_in_a_field() else msg.TASKBAR_HINT

    def _compose_segments(
        self, active: list, queued: list, cancelling: list[Task] | None = None
    ) -> tuple[str, Content]:
        """Return (dot color, text summary) for the current state."""
        # Pulsing even/odd cadence, shared with TaskRow's rail pulse.
        on_beat = (self._tick_count // _DOT_PULSE_HALF_TICKS) % 2 == 0

        outcome = self._flash_outcome
        if outcome is not None and outcome in _FLASH_STEADY:
            color, text = _FLASH_STEADY[outcome]
            return color, Content.from_markup(text)
        if self._flash_outcome == TaskStatus.FAILED:
            count = self._flash_failed_count
            key = msg.TASKBAR_FAILED if count == 1 else msg.TASKBAR_FAILED_PLURAL
            return "$error", Content.from_markup(key.format(count=count))

        dot_color = ("$primary" if on_beat else "$primary-lighten-2") if active else "$text-muted"
        return dot_color, self._fitted_task_summary(active, queued, cancelling or [])

    def _fitted_task_summary(self, active: list, queued: list, cancelling: list[Task]) -> Content:
        """The task summary, the first name cut when that saves the hint or the rest of the line."""
        name = active[0].name if active else ""
        summary = self._task_summary(active, queued, cancelling, name)
        room = self._line_room()
        if room is None or not active:
            return summary
        width = Content(name).cell_length
        over = summary.cell_length + len(_HINT_GAP + self._hint_copy()) - room
        if over <= 0:
            return summary
        if width - over < min(width, _HINT_NAME_CELLS):
            # The hint goes, so the line counts without it. Cancelled tasks are cut first.
            lead = self._task_summary(active, queued, [], name)
            over = lead.cell_length + bool(cancelling) - room
            if over <= 0 or width - over < _CUT_NAME_CELLS:
                return summary
        return self._task_summary(active, queued, cancelling, _clip(name, width - over))

    def _task_summary(
        self, active: list, queued: list, cancelling: list[Task], name: str
    ) -> Content:
        """The text of the running, queued and cancelling tasks, the first called *name*."""
        parts: list[Content] = []
        if active:
            count = len(active)
            task = active[0]
            if count == 1 and not queued:
                pct = "" if task.indeterminate else f"  [b]{task.progress:.1f}%[/b]"
                parts.append(Content.from_markup(f"[b]$name[/b]{pct}", name=name))
            else:
                key = msg.TASKBAR_ONE if count == 1 else msg.TASKBAR_MULTIPLE
                parts.append(Content.from_markup(key.format(count=count)))
                parts.append(Content.from_markup("[b]$name[/b]", name=name))
        if queued:
            queued_text = msg.TASKBAR_QUEUED_COUNT.format(count=len(queued))
            parts.append(Content.from_markup(f"[dim]{queued_text}[/dim]"))
        for task in cancelling:
            parts.append(
                Content.from_markup(
                    "$label [b]$name[/b]", label=msg.TASKBAR_CANCELLING, name=task.name
                )
            )
        return Content("  ·  ").join(parts)
