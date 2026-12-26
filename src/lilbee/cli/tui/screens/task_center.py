"""Task Center screen: flight-deck-style background task monitor.

Each task renders as a ``TaskRow`` with a three-line body (title +
type, detail + percent, progress bar) and a heavy left rail in the
state's color. On the active row the rail pulses at ~1 Hz, which is
the only motion in the screen beyond the bar filling.

State refresh is event-driven: the screen subscribes to ``TaskQueue``
and ``_refresh_rows`` runs whenever a task is enqueued, advanced,
updated, completed, or cancelled. A separate slow timer advances the
spinner frame and the rail pulse so the visual heartbeat stays alive
while the queue is idle.
"""

from __future__ import annotations

import contextlib
import logging
from collections import Counter
from typing import TYPE_CHECKING, ClassVar

from textual.app import ComposeResult, ScreenStackError
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll
from textual.message import Message
from textual.screen import Screen
from textual.timer import Timer
from textual.widgets import Footer, Label

from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.browse_bindings import BROWSE_LIST_BINDINGS, browse_back_bindings
from lilbee.cli.tui.mount_guard import MountWhenAttached
from lilbee.cli.tui.screens.task_detail import TaskDetailModal
from lilbee.cli.tui.task_queue import COMPLETED_STATUSES, Task, TaskStatus
from lilbee.cli.tui.widgets.task_row import TaskRow

if TYPE_CHECKING:
    from lilbee.cli.tui.app import LilbeeApp

log = logging.getLogger(__name__)

# Spinner advance cadence. Decoupled from queue-state refresh: queue
# events drive _refresh_rows directly, this timer only advances the
# rotating glyph and the active-row pulse so they keep moving while
# the queue itself is idle.
_TICK_INTERVAL_SECONDS = 0.25


class TaskQueueChanged(Message):
    """Posted by TaskCenter._on_queue_change when the queue notifies.

    Posting a Textual Message is thread-safe, so the queue can call the
    subscriber from any thread; the message is processed on the
    screen's main-thread message pump.
    """


# Quarter-circle rotation cycles every 4 ticks (~0.4 s). Visible motion
# in the counts strip confirms background work is live when rows are
# running (bb-18y3).
_COUNTS_SPINNER_FRAMES = ("◐", "◓", "◑", "◒")


class TaskCenter(MountWhenAttached, Screen[None]):
    """Live view of active + queued + recently completed tasks."""

    CSS_PATH = "task_center.tcss"
    AUTO_FOCUS = "#task-rows"
    HELP = msg.TASK_CENTER_HELP

    app: LilbeeApp  # type: ignore[assignment]

    BINDINGS: ClassVar[list[BindingType]] = [
        *browse_back_bindings(),
        *BROWSE_LIST_BINDINGS,
        Binding("r", "refresh_tasks", "Refresh", show=False),
        # `c` shadows the app-wide jump to Chat here. Allowed because the
        # footer names it: Cancel is the reason you are on this screen, and
        # [ ] / q still leave. Never shadow `c` with a hidden binding.
        Binding("c", "cancel_task", "Cancel", show=True),
        Binding("C", "clear_history", "Clear done", show=False),
        Binding("i", "task_detail", msg.TASK_CENTER_DETAILS, show=False),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._tick: int = 0
        self._rows: dict[str, TaskRow] = {}
        self._tick_timer: Timer | None = None

    def compose(self) -> ComposeResult:
        from lilbee.cli.tui.widgets.bottom_bars import BottomBars
        from lilbee.cli.tui.widgets.status_bar import ViewTabs
        from lilbee.cli.tui.widgets.task_bar import TaskBar
        from lilbee.cli.tui.widgets.top_bars import TopBars

        with TopBars():
            yield ViewTabs()
        yield Label(msg.TASK_CENTER_TITLE, id="task-center-title")
        yield Label("", id="task-center-counts")
        yield VerticalScroll(id="task-rows")
        yield Label(
            f"{msg.TASK_CENTER_EMPTY_HEADLINE}\n{msg.TASK_CENTER_EMPTY_DETAIL}",
            id="task-center-empty",
        )
        with BottomBars():
            yield Label(msg.TASK_CENTER_HINT, id="task-center-hint")
            yield TaskBar()
            yield Footer()

    def action_go_back(self) -> None:
        self.app.go_back()

    def on_mount(self) -> None:
        self._refresh_rows()
        self._focus_initial_row()

    def on_screen_resume(self) -> None:
        # Subscribe + tick only while this is the current screen; switch_view keeps
        # the instance alive and sends it no Show or Hide.
        # The queue calls this under the controller lock, so it must not call the controller.
        self.app.task_bar.queue.subscribe(self._on_queue_change)
        # A worker's exit is not a queue change; the row leaves "cancelling" on this call.
        self.app.task_bar.subscribe_work_end(self._refresh_rows)
        if self._tick_timer is None:
            self._tick_timer = self.set_interval(_TICK_INTERVAL_SECONDS, self._advance_tick)
        self._refresh_rows()

    def on_screen_suspend(self) -> None:
        with contextlib.suppress(Exception):
            self.app.task_bar.queue.unsubscribe(self._on_queue_change)
        with contextlib.suppress(Exception):
            self.app.task_bar.unsubscribe_work_end(self._refresh_rows)
        if self._tick_timer is not None:
            self._tick_timer.stop()
            self._tick_timer = None

    def _on_queue_change(self) -> None:
        """Queue notification: post a thread-safe message to the screen."""
        self.post_message(TaskQueueChanged())

    def on_task_queue_changed(self, _event: TaskQueueChanged) -> None:
        """Reconcile rows when the queue posts a change."""
        self._refresh_rows()

    def _focus_initial_row(self) -> None:
        """Land initial focus on the topmost active/queued row.

        Users open the Task Center to manage live work, not to review
        history. Without this, focus lands on the first row regardless
        of status, so an accidental ``c`` on a terminal row is a
        no-op rather than a status flip.

        Falls back to the first row if there are no active/queued
        tasks; falls back to no-op if the screen has no rows at all.
        """
        queue = self.app.task_bar.queue
        for task in queue.active_tasks + queue.queued_tasks:
            row = self._rows.get(task.task_id)
            if row is not None:
                row.focus()
                return
        # No active/queued work: leave focus on whatever AUTO_FOCUS
        # picked (the scroll container, or the first row if one exists).

    def action_refresh_tasks(self) -> None:
        """Manual refresh (r). The subscription drives most updates; this
        gives the user a way to force a reconcile if anything ever drifts."""
        self._refresh_rows()

    def action_clear_history(self) -> None:
        """Drop all DONE/FAILED/CANCELLED rows (bound to capital ``C``).

        A cancelling task is not history yet: its worker still runs, so its row stays.
        ``clear_history`` itself emits a notification so the subscription
        triggers the row reconcile; no manual refresh needed here."""
        self.app.task_bar.queue.clear_history(keep=self._cancelling_ids())

    def action_cancel_task(self) -> None:
        """Cancel the task whose row currently has focus.

        Falls back to the first active task if no row has focus.
        """
        # cancel_task, not queue.cancel: only the controller aborts the transfer.
        focused = self.focused
        if isinstance(focused, TaskRow) and focused.id:
            self.app.task_bar.cancel_task(focused.id.removeprefix("task-"))
            return
        active = self.app.task_bar.queue.active_task
        if active is not None:
            self.app.task_bar.cancel_task(active.task_id)

    def action_task_detail(self) -> None:
        """Open the detail view of the task whose row has focus."""
        focused = self.focused
        # focus can rest on the scroll container, which has no task
        if isinstance(focused, TaskRow) and focused.id:
            self._show_task_detail(focused.id.removeprefix("task-"))

    def on_task_row_detail_requested(self, event: TaskRow.DetailRequested) -> None:
        """Open the detail view of a clicked row; a row with no report stays as it is."""
        self._show_task_detail(event.task_id, say_when_none=False)

    def _show_task_detail(self, task_id: str, *, say_when_none: bool = True) -> None:
        """Push the detail modal for *task_id*; *say_when_none* toasts when it has no report."""
        task = self.app.task_bar.queue.get_task(task_id)
        if task is not None and task.report is not None:
            self.app.push_screen(TaskDetailModal(task.name, task.report))
        elif say_when_none:
            self.notify(msg.TASK_DETAIL_NONE)

    def action_cursor_down(self) -> None:
        self.focus_next()

    def action_cursor_up(self) -> None:
        self.focus_previous()

    def action_jump_top(self) -> None:
        rows = list(self.query(TaskRow))
        if rows:
            rows[0].focus()

    def action_jump_bottom(self) -> None:
        rows = list(self.query(TaskRow))
        if rows:
            rows[-1].focus()

    def _all_tasks(self) -> list[Task]:
        """Tasks in display order: active first, then queued, then history."""
        queue = self.app.task_bar.queue
        return queue.active_tasks + queue.queued_tasks + list(reversed(queue.history))

    def _cancelling_ids(self) -> set[str]:
        """Ids of cancelled tasks whose worker still runs, from the record has_live_work reads."""
        return {t.task_id for t in self.app.task_bar.cancelling_tasks()}

    def _advance_tick(self) -> None:
        """Bump the spinner frame and re-render counts + active row pulse."""
        # The suspend handler stops this timer, but Textual sometimes drains
        # one final tick after the screen leaves the top of the stack and
        # before stop() takes effect (or while the stack is being torn
        # down on app shutdown, which makes ``self.app.screen`` itself
        # raise). Skip in either case so the tick can't hit a torn-down
        # DOM.
        try:
            if self.app.screen is not self:
                return
        except ScreenStackError:
            return
        self._tick += 1
        tasks = self._all_tasks()
        cancelling = self._cancelling_ids()
        for task in tasks:
            row = self._rows.get(task.task_id)
            if row is not None:
                row.update(task, self._tick, cancelling=task.task_id in cancelling)
        self._update_counts(tasks)

    def _refresh_rows(self) -> None:
        """Reconcile rows against the queue: add new, update existing, remove stale."""
        container = self.query_one("#task-rows", VerticalScroll)
        tasks = self._all_tasks()
        cancelling = self._cancelling_ids()
        seen: set[str] = set()
        for task in tasks:
            seen.add(task.task_id)
            row = self._rows.get(task.task_id)
            if row is None:
                row = TaskRow(task_id=task.task_id)
                self._rows[task.task_id] = row
                container.mount(row)
            row.update(task, self._tick, cancelling=task.task_id in cancelling)
        for tid in list(self._rows):
            if tid not in seen:
                row = self._rows.pop(tid)
                try:
                    row.remove()
                except Exception:
                    log.debug("Row %s already removed", tid, exc_info=True)
        self._update_counts(tasks)
        # Swap which widget occupies the 1fr row slot: scroll when
        # there are tasks, headline when the list is empty. Hiding one
        # of the pair (not both) keeps the empty-state headline centred
        # in the available height instead of crowded under a ghost
        # scroll that still claims the space.
        empty = self.query_one("#task-center-empty", Label)
        rows = self.query_one("#task-rows", VerticalScroll)
        has_tasks = bool(tasks)
        empty.display = not has_tasks
        rows.display = has_tasks

    def _update_counts(self, tasks: list[Task]) -> None:
        """Top-right status strip: N running · M queued · K done.

        Prepends a rotating spinner glyph when any task is active so
        the header visibly moves. The rail pulse alone is too subtle
        to communicate 'work in progress' at a glance (bb-18y3).
        """
        counts_label = self.query_one("#task-center-counts", Label)
        counts: Counter[TaskStatus] = Counter(t.status for t in tasks)
        active = counts[TaskStatus.ACTIVE]
        queued = counts[TaskStatus.QUEUED]
        done = sum(counts[status] for status in COMPLETED_STATUSES)
        body = msg.TASK_CENTER_COUNTS.format(active=active, queued=queued, done=done)
        cancelling = len(self._cancelling_ids())
        if cancelling:
            body += msg.TASK_CENTER_COUNTS_CANCELLING.format(cancelling=cancelling)
        if active > 0:
            spinner = _COUNTS_SPINNER_FRAMES[self._tick % len(_COUNTS_SPINNER_FRAMES)]
            counts_label.update(f"{spinner}  {body}")
        else:
            counts_label.update(body)
