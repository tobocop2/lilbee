"""TaskBarController and the per-task ProgressReporter."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from lilbee.app.download_label import download_target
from lilbee.app.models import empty_model_field
from lilbee.app.placement import chat_warm_error, request_engine_warm, wait_chat_ready
from lilbee.app.services import get_services
from lilbee.catalog.refs import ModelRef, parse_model_ref
from lilbee.catalog.runnable import TASK_ROLE
from lilbee.catalog.types import ModelFormat
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.task_queue import (
    CancelOrigin,
    Task,
    TaskQueue,
    TaskReport,
    TaskStatus,
    TaskType,
)
from lilbee.cli.tui.thread_safe import call_from_thread
from lilbee.core.client_text import full_text, joined
from lilbee.core.config import cfg
from lilbee.crawler import bootstrap_chromium, chromium_installed
from lilbee.providers.roles import WorkerRole
from lilbee.runtime import asyncio_loop
from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.runtime.progress import EventType, LibraryUpgradeEvent, SetupProgressEvent

if TYPE_CHECKING:
    from lilbee.catalog import CatalogModel
    from lilbee.cli.tui.app import LilbeeApp

log = logging.getLogger(__name__)

# Each download runs in its own child process (catalog.download_process), so
# transfers neither share a xet session nor die with a cancelled sibling.
_DOWNLOAD_CONCURRENCY = 4
_BYTES_PER_MB = 1024 * 1024
# Seconds the running tasks get, together, to unwind and end their workers at app exit.
_EXIT_STOP_BUDGET_S = 5.0
_EXIT_POLL_S = 0.01
_WARNING_TOAST_S = 10.0
_PULL_KEY_SEPARATOR = "::"


class TaskOutcome(StrEnum):
    """How a task terminated. Passed from worker thread to finalizer."""

    DONE = "done"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"


# The queue status a task takes when its worker returned normally.
_COMPLETED_STATUS: dict[TaskOutcome, TaskStatus] = {
    TaskOutcome.DONE: TaskStatus.DONE,
    TaskOutcome.PARTIAL: TaskStatus.PARTIAL,
}


class ProgressReporter:
    """Thread-safe handle a worker uses to report progress and check cancellation.

    The worker only sees this object; it never touches ``self.app``,
    ``call_from_thread``, or any screen. Writes to the lock-protected
    ``TaskQueue`` so updates survive any UI navigation.
    """

    def __init__(self, controller: TaskBarController, task: Task) -> None:
        self._controller = controller
        # The row itself, not its id: a cancel marks this object, and a cleared history
        # drops only the queue's reference to it, so the cancel still reaches the run.
        self._task = task

    @property
    def task_id(self) -> str:
        return self._task.task_id

    def is_set(self) -> bool:
        """True once this task is cancelled, by the user or at exit; the signal a run polls."""
        return self._task.status is TaskStatus.CANCELLED

    def cancelled_by_user(self) -> bool:
        """True once the user cancelled this task; a stop at app exit is not a user cancel."""
        return self._task.cancel_origin is CancelOrigin.USER

    def check_cancelled(self) -> None:
        """Raise ``TaskCancelledError`` if the task was cancelled, by the user or at exit."""
        if self.is_set():
            raise TaskCancelledError

    def update(
        self, progress: float, detail: str = "", *, indeterminate: bool | None = None
    ) -> None:
        """Write a progress snapshot to the shared queue.

        Raises ``TaskCancelledError`` first if the UI cancelled the task, so
        callers can use ``update`` as both a progress write and a cancel
        checkpoint.
        """
        self.check_cancelled()
        self._controller.queue.update_task(
            self._task.task_id, progress, detail, indeterminate=indeterminate
        )

    def warn(self, message: str) -> None:
        """Show *message* as a warning toast on the main thread."""
        app = self._controller.app
        call_from_thread(app, app.notify, message, severity="warning", timeout=_WARNING_TOAST_S)

    def set_report(self, report: TaskReport) -> None:
        """Attach the files this task did not fully index to its row."""
        self._controller.queue.set_report(self._task.task_id, report)


TaskTarget = Callable[[ProgressReporter], None]


class _TaskWorker(threading.Thread):
    """The worker thread of one task; it keeps the task's row for as long as it runs."""

    def __init__(self, controller: TaskBarController, task: Task) -> None:
        super().__init__(
            target=controller._run_task_worker,
            args=(task,),
            daemon=True,
            name=f"task-{task.task_id}",
        )
        self.task = task


def _chromium_bootstrap_target(reporter: ProgressReporter) -> None:
    """Worker target for the SETUP task: run bootstrap_chromium with progress forwarding.

    Module-level so ``TaskBarController.ensure_chromium`` stays short and
    tests can stub the target in isolation.
    """

    def _forward(event_type: EventType, data: Any) -> None:
        if event_type != EventType.SETUP_PROGRESS:
            return
        if not isinstance(data, SetupProgressEvent):
            return
        total = data.total_bytes or 0
        pct = int(data.downloaded_bytes * 100 / total) if total > 0 else 0
        mb = data.downloaded_bytes // _BYTES_PER_MB
        if total > 0:
            detail = msg.SETUP_CHROMIUM_DETAIL.format(done=mb, total=total // _BYTES_PER_MB)
        else:
            detail = msg.SETUP_CHROMIUM_DETAIL_UNKNOWN.format(done=mb)
        reporter.update(pct, detail)

    asyncio_loop.run(bootstrap_chromium(on_progress=_forward))


class TaskBarController:
    """App-level owner of the shared TaskQueue + all long-running work.

    The controller is attached as ``app.task_bar`` during
    ``LilbeeApp.__init__``. All task lifecycle methods
    (add/update/complete/fail/cancel) go through here so every ``TaskBar``
    widget sees the same state, and every long-running op is spawned by
    this controller: never by a screen that may dismiss mid-flight.
    """

    def __init__(self, app: LilbeeApp) -> None:
        self.app = app
        self.queue = TaskQueue(capacity={TaskType.DOWNLOAD.value: _DOWNLOAD_CONCURRENCY})
        # task_id -> (target, on_success), from the hold that enqueues the row until its
        # worker ends; a row cancelled with no worker loses its entry at the cancel.
        self._task_targets: dict[str, tuple[TaskTarget, Callable[[], None] | None]] = {}
        # task_id -> its started worker thread, joined by stop_all at exit.
        self._workers: dict[str, _TaskWorker] = {}
        # Workers that left _workers and have not returned yet: each still has its last
        # call into the app to make. Guarded by _lock; a finished thread is dropped on read.
        self._unwinding: set[threading.Thread] = set()
        # Held to enqueue a task with its target, to promote a row with the start of its
        # worker, to start a detection, to begin the stop, and for every use of _workers.
        self._lock = threading.Lock()
        # Number of files in documents/ that are out of date with the store.
        # Set by start_detect_pending; read by TaskBar to render the
        # "N docs to sync · S to sync" hint when no live tasks are running.
        # Atomic int writes are safe under the GIL; the bar polls at 10 Hz.
        self.pending_sync_count: int = 0
        self._detect_thread: threading.Thread | None = None
        # Set once, by begin_stop, in a lock hold; read only by _admission.
        self._stopped = False
        # The monotonic time by which the exit has spent its one budget; None until the
        # app starts its unmount wait. stop_all ends its drain and joins by it as well.
        self._exit_deadline: float | None = None
        # Roles whose worker is currently in the spawn window (1-3 s cold
        # start). Surfaced as a single TaskBar hint instead of one toast
        # per role so the chat screen isn't drowned in implementation
        # detail on first prompt.
        self.spawning_roles: set[str] = set()
        # The latest event of a library upgrade that runs, and when that upgrade began.
        self.library_upgrade: LibraryUpgradeEvent | None = None
        self._library_upgrade_started = 0.0
        # Called on the main thread once at each end of a task's work.
        self._work_end_listeners: list[Callable[[], None]] = []

    def subscribe_work_end(self, listener: Callable[[], None]) -> None:
        """Call *listener* on the main thread once at each end of a task's work.

        The end is the exit of the task's worker, or the end of a row that has no worker.

        A queue change cannot report this: a cancel ends the row, and the row's worker
        ends later with no further change to the queue.
        """
        if listener not in self._work_end_listeners:
            self._work_end_listeners.append(listener)

    def unsubscribe_work_end(self, listener: Callable[[], None]) -> None:
        """Stop calling *listener*; harmless if it is not subscribed."""
        if listener in self._work_end_listeners:
            self._work_end_listeners.remove(listener)

    def _work_ended(self, task_id: str) -> None:
        """Report the end of *task_id*'s work once: now, or when its worker exits if it has one."""
        with self._lock:
            if task_id in self._workers:
                return
        for listener in list(self._work_end_listeners):
            try:
                listener()
            except Exception:
                # A bad listener must not reach the caller of a cancel or starve the next one.
                log.exception("A work-end listener raised")

    def has_live_work(self, task_types: Collection[str]) -> bool:
        """True while a task of *task_types* is queued, active, or unwinding after a cancel.

        A cancel takes the row off the queue at once, but its worker keeps writing until
        its next checkpoint, so a live worker counts as well as a live row.
        """
        # Queued first: a row promoted between the two reads then shows as active.
        rows = self.queue.queued_tasks + self.queue.active_tasks
        if any(task.task_type in task_types for task in rows):
            return True
        with self._lock:
            workers = list(self._workers.values())
        return any(w.is_alive() and w.task.task_type in task_types for w in workers)

    def cancelling_tasks(self, task_types: Collection[str] | None = None) -> list[Task]:
        """Cancelled tasks whose worker is alive, read from the map that has_live_work reads."""
        with self._lock:
            workers = list(self._workers.values())
        return [
            w.task
            for w in workers
            if w.is_alive()
            and w.task.status is TaskStatus.CANCELLED
            and (task_types is None or w.task.task_type in task_types)
        ]

    def add_task(
        self,
        name: str,
        task_type: str,
        fn: Callable[[], None] | None = None,
        *,
        indeterminate: bool = False,
    ) -> str:
        """Enqueue a task. Returns the new task_id."""
        return self.queue.enqueue(
            fn or (lambda: None), name, task_type, indeterminate=indeterminate
        )

    def update_task(
        self,
        task_id: str,
        progress: float,
        detail: str = "",
        *,
        indeterminate: bool | None = None,
    ) -> None:
        """Update progress and detail text for a task."""
        self.queue.update_task(task_id, progress, detail, indeterminate=indeterminate)

    def complete_task(self, task_id: str) -> None:
        """Mark a task done. Row lingers in history until the user clears it."""
        task_type = self._task_type_of(task_id)
        self.queue.complete_task(task_id)
        self._after_done_hooks(task_type)
        self._advance_all(task_type)
        self._work_ended(task_id)

    def fail_task(self, task_id: str, detail: str = "") -> None:
        """Mark a task failed. Row lingers in history until the user clears it."""
        self.queue.fail_task(task_id, detail)
        self._advance_all(self._task_type_of(task_id))
        self._work_ended(task_id)

    def cancel_task(self, task_id: str) -> None:
        """Mark a task cancelled; its worker notices at the next cancel checkpoint.

        A download worker polls the row's status and terminates its child
        process, which stops the bytes; other workers raise out of their next
        progress update.
        """
        started = task_id in self._task_targets
        task_type = self._task_type_of(task_id)
        self._cancel(task_id, CancelOrigin.USER)
        if not started:
            # Rows put straight on the queue have no worker whose exit advances
            # it, so the cancel must. A started row either has a worker that
            # finalizes and advances when it exits, or is queued and holds no
            # slot worth freeing.
            self._advance_all(task_type)
        self._work_ended(task_id)

    def _after_done_hooks(self, task_type: str | None) -> None:
        """Side effects triggered by a DONE completion.

        Callable from both the direct ``complete_task`` convenience and
        the worker-thread ``_finalize_task`` path so every success route
        stays in sync. Does NOT advance the queue; each caller picks the
        advance strategy that fits its context (``_advance_all`` vs
        ``_try_start_next``).
        """
        if task_type == TaskType.DOWNLOAD.value:
            self.app.models_changed_signal.publish(None)
        elif task_type in (TaskType.SYNC.value, TaskType.WIKI.value):
            self.reload_wiki_screens()

    def _task_type_of(self, task_id: str) -> str | None:
        task = self.queue.get_task(task_id)
        return task.task_type if task else None

    def _advance_all(self, task_type: str | None) -> None:
        """Start the freed type's next task, then any other idle type's.

        Promotion has to spawn the worker. A task advanced without one sits
        ACTIVE with no thread behind it, which renders as a live row that never
        progresses.
        """
        if task_type:
            self._try_start_next(task_type)
        self._try_start_next(None)

    def downloading_label_for(self, ref: str) -> str | None:
        """Return the task name if *ref*'s download is queued or active, else None.

        ``ref`` is a model reference. A bare repo matches a download of any
        format; a file or format ref matches its own format only.
        """
        pulls = _pull_key_prefixes(ref)
        for task in self.queue.active_tasks + self.queue.queued_tasks:
            is_download = task.task_type == TaskType.DOWNLOAD.value
            if is_download and (task.dedupe_key or "").startswith(pulls):
                return task.name
        return None

    def set_pending_sync(self, count: int) -> None:
        """Update the pending-sync count surfaced in the TaskBar hint."""
        self.pending_sync_count = max(count, 0)

    def clear_pending_sync(self) -> None:
        """Drop the pending hint. Called when sync starts so the bar shows live progress instead."""
        self.pending_sync_count = 0

    def mark_role_spawning(self, role: str) -> None:
        """Add *role* to the set of workers whose pool process is starting."""
        self.spawning_roles.add(role)

    def mark_role_spawned(self, role: str) -> None:
        """Drop *role* from the spawn-in-progress set; harmless if already absent."""
        self.spawning_roles.discard(role)

    def show_library_upgrade(self, event: LibraryUpgradeEvent) -> None:
        """Keep *event* for the bar while its upgrade runs; an end event clears it."""
        if event.running:
            self.library_upgrade = event
            self._library_upgrade_started = time.monotonic() - event.elapsed_s
        else:
            self.library_upgrade = None

    def library_upgrade_line(self) -> str | None:
        """The progress line of the running upgrade, timed to now; None when none runs."""
        if self.library_upgrade is None:
            return None
        return self.library_upgrade.line_at(time.monotonic() - self._library_upgrade_started)

    def start_detect_pending(self) -> None:
        """Run the cheap sync-detection (filesystem walk + hash compare) on a daemon thread.

        Writes the result via ``set_pending_sync``. No-op if a detect job
        is already running or the exit stop began. Errors are logged and
        silently swallowed: a failed detect just leaves the previous count
        in place rather than blocking the UI.
        """
        thread = threading.Thread(
            target=self._run_detect_pending, daemon=True, name="detect-pending"
        )
        with self._admission() as admitted:
            running = self._detect_thread is not None and self._detect_thread.is_alive()
            if admitted and not running:
                self._detect_thread = thread
                thread.start()

    def _run_detect_pending(self) -> None:
        # Local import: lilbee.data.ingest pulls in lancedb + the embedder
        # transitively; the TUI shouldn't pay for that just to import the
        # task bar widget.
        from lilbee.data.ingest import detect_pending

        try:
            count = detect_pending()
        except Exception:
            log.warning("detect_pending failed", exc_info=True)
            return
        self.set_pending_sync(count)

    def ensure_chromium(self, on_ready: Callable[[], None]) -> None:
        """Kick off a Chromium bootstrap if missing, then call ``on_ready``.

        If Chromium is already installed, ``on_ready`` runs immediately on
        the caller's thread. Otherwise a single SETUP task is enqueued
        that runs ``bootstrap_chromium``; on success the controller
        invokes ``on_ready`` on the worker thread via the task's
        ``on_success`` hook. On failure the SETUP task surfaces as FAILED
        and ``on_ready`` is NOT called (the follow-up work shouldn't
        proceed against a missing browser).

        bb-wq8g: the on_ready hook is how callers like ``_do_crawl`` chain
        their real work behind the one-time bootstrap.
        """
        if chromium_installed():
            on_ready()
            return

        self.start_task(
            msg.SETUP_CHROMIUM_NAME,
            TaskType.SETUP,
            _chromium_bootstrap_target,
            indeterminate=False,
            on_success=on_ready,
        )

    def start_task(
        self,
        name: str,
        task_type: TaskType,
        target: TaskTarget,
        *,
        indeterminate: bool = False,
        on_success: Callable[[], None] | None = None,
        dedupe_key: str | None = None,
        reloads_model: str | None = None,
    ) -> str:
        """Enqueue a task, spawn its worker, return task_id.

        The *target* receives a ``ProgressReporter`` as its only argument.
        It should periodically call ``reporter.update(percent, detail)`` and
        may call ``reporter.check_cancelled()`` to cooperatively abort.

        On success (target returns normally) the queue marks the task DONE,
        or PARTIAL when the target reported files it did not fully index, and
        ``on_success`` (if provided) runs after on the same worker thread. On
        ``TaskCancelledError`` the task is marked CANCELLED. On any
        other exception the task is marked FAILED with ``str(exc)`` as
        detail. Rows linger in the Task Center under their final status
        until the user presses capital ``C`` to clear; the bottom bar
        flashes the outcome once and then hides when idle.

        Per-type capacity in ``TaskQueue`` (1 for every type) controls
        concurrency: a second task of the same type queues behind the first.
        A task started once the exit stop began is cancelled as an exit.
        """
        # The row and its target enter in one hold, so no promotion sees one without the other.
        with self._admission() as admitted:
            task_id = self.queue.enqueue(
                lambda: None,
                name,
                task_type.value,
                indeterminate=indeterminate,
                dedupe_key=dedupe_key,
                reloads_model=reloads_model,
            )
            if task_id in self._task_targets:
                # Deduplicated: the live task keeps its original target.
                return task_id
            if admitted:
                self._task_targets[task_id] = (target, on_success)
            else:
                self.queue.cancel(task_id, CancelOrigin.EXIT)
        self._try_start_next(task_type.value)
        return task_id

    @contextmanager
    def _admission(self) -> Iterator[bool]:
        """Hold the lock to admit a task, a promotion or a detection; False once the stop began."""
        with self._lock:
            yield not self._stopped

    def _try_start_next(self, task_type: str | None) -> None:
        """Promote queued tasks into free slots: of *task_type*, or of every type for None."""
        while self._promote_one(task_type):
            pass

    def _promote_one(self, task_type: str | None) -> bool:
        """Promote one due task and start its worker in one admitted hold; False if none starts."""
        with self._admission() as admitted:
            # Once the exit stop began a row stays queued, and the stop cancels it.
            if not admitted:
                return False
            task = self.queue.advance(task_type)
            if task is None:
                return False
            # A row put straight on the queue has no target and gets no worker.
            if task.task_id in self._task_targets:
                worker = _TaskWorker(self, task)
                # The map holds started threads only; a worker that ends at once waits here.
                worker.start()
                self._workers[task.task_id] = worker
            return True

    def _cancel(self, task_id: str, origin: CancelOrigin) -> None:
        """Cancel the row; with no worker to drop its target, the target goes here."""
        self.queue.cancel(task_id, origin)
        with self._lock:
            if task_id not in self._workers:
                self._task_targets.pop(task_id, None)

    def stop_all(self, budget_s: float = _EXIT_STOP_BUDGET_S) -> None:
        """Cancel every task as an exit, unwind their coroutines on the loop, then join the workers.

        Draining the loop cancels each task's pending await, so a sync waiting on
        a model page runs its cleanup now, while the executors still accept work.
        The drain and the joins spend from the one *budget_s*.
        """
        self.begin_stop()
        deadline = time.monotonic() + budget_s
        if self._exit_deadline is not None:
            # The unmount already spent part of the exit budget: the exit costs it once.
            deadline = min(deadline, self._exit_deadline)
        asyncio_loop.shutdown(max(0.0, deadline - time.monotonic()))
        with self._lock:
            threads = [*self._workers.values(), self._detect_thread]
        for thread in threads:
            if thread is not None:
                thread.join(max(0.0, deadline - time.monotonic()))

    def begin_stop(self) -> None:
        """Refuse new tasks and cancel every row as an exit; harmless to call again."""
        # Every start is whole before this hold or sees the stop after it.
        with self._lock:
            self._stopped = True
        for task in [*self.queue.queued_tasks, *self.queue.active_tasks]:
            self._cancel(task.task_id, CancelOrigin.EXIT)

    async def wait_for_exit(self) -> None:
        """Cancel every task, drain the loop, and wait for the started workers to return.

        The app calls this at its unmount, so no worker is left calling into a stopped app.
        It starts the one budget of the exit: ``stop_all`` stops at the same deadline, so a
        worker that ignores its cancel costs the quit the budget once and not twice. The
        drain runs off the app's loop, which keeps running the workers' calls into the app.
        """
        self.begin_stop()
        with self._lock:
            if self._exit_deadline is None:
                self._exit_deadline = time.monotonic() + _EXIT_STOP_BUDGET_S
            deadline = self._exit_deadline
        await asyncio.to_thread(asyncio_loop.shutdown, max(0.0, deadline - time.monotonic()))
        while self.has_running_workers() and time.monotonic() < deadline:
            await asyncio.sleep(_EXIT_POLL_S)

    def has_running_workers(self) -> bool:
        """True while a started worker has not returned, including one past its task.

        A worker that left the worker map has ended its task but still makes one call
        into the app, so the app must stay up until it returns.
        """
        with self._lock:
            self._unwinding = {thread for thread in self._unwinding if thread.is_alive()}
            return bool(self._unwinding) or any(w.is_alive() for w in self._workers.values())

    def _run_task_worker(self, task: Task) -> None:
        """Body of the daemon worker thread."""
        task_id = task.task_id
        entry = self._task_targets.get(task_id)
        if entry is None:
            return
        target, on_success = entry
        task_type = task.task_type
        reporter = ProgressReporter(self, task)
        try:
            target(reporter)
        except (TaskCancelledError, asyncio.CancelledError) as exc:
            log.info("Task %s cancelled", task_id)
            self._post_finalize(task_id, TaskOutcome.CANCELLED, str(exc), task_type)
        except Exception as exc:
            log.warning("Task %s failed: %s", task_id, exc)
            self._post_finalize(task_id, TaskOutcome.FAILED, str(exc), task_type)
        else:
            self._post_finalize(task_id, self._success_outcome(task_id), "", task_type)
            if on_success is not None:
                try:
                    on_success()
                except Exception:
                    log.warning("on_success for %s raised", task_id, exc_info=True)
        finally:
            self._task_targets.pop(task_id, None)
            with self._lock:
                if self._workers.pop(task_id, None) is not None:
                    self._unwinding.add(threading.current_thread())
            # After the pop, so a listener that asks has_live_work sees this worker gone.
            call_from_thread(self.app, self._work_ended, task_id)

    def _success_outcome(self, task_id: str) -> TaskOutcome:
        """``PARTIAL`` when the worker reported files it did not fully index, else ``DONE``."""
        task = self.queue.get_task(task_id)
        report = task.report if task is not None else None
        partial = report is not None and report.is_partial
        return TaskOutcome.PARTIAL if partial else TaskOutcome.DONE

    def _post_finalize(
        self, task_id: str, outcome: TaskOutcome, detail: str, task_type: str | None
    ) -> None:
        """Marshal finalization back to the main thread.

        Main-thread execution matters because ``set_timer`` (used for the
        flash-then-remove cycle) isn't safe from workers. ``call_from_thread``
        targets ``self.app``: the App is long-lived; screens are not.
        """
        call_from_thread(self.app, self._finalize_task, task_id, outcome, detail, task_type)

    def _finalize_task(
        self, task_id: str, outcome: TaskOutcome, detail: str, task_type: str | None
    ) -> None:
        """Mark the queue state, refresh dependents, promote next queued task.

        Runs on the main thread. Atomically: free the active slot, notify
        anything downstream that needs a repaint (e.g. model dropdowns
        after a download lands), and advance the queue. Rows stay in
        history; the bottom bar flash expires on its own. Users clear
        finished rows from the Task Center manually.
        """
        completed = _COMPLETED_STATUS.get(outcome)
        if completed is not None:
            self.queue.complete_task(task_id, completed)
            self._after_done_hooks(task_type)
        elif outcome is TaskOutcome.FAILED:
            self.queue.fail_task(task_id, detail)
        elif outcome is TaskOutcome.CANCELLED:
            self.queue.cancel(task_id)
            if detail:
                self.queue.set_cancel_reason(task_id, detail)
        if task_type:
            self._try_start_next(task_type)

    def _adopt_download(self, model: CatalogModel) -> None:
        """Make a downloaded model the active one when its role has none.

        A role that already has a model keeps it. Chat announces itself once the model
        has started, since the user's next step (start chatting) can be on another screen.
        """
        # circular: model_pick -> app -> task_bar_controller
        from lilbee.cli.tui.widgets.model_pick import assign_downloaded_model

        field = empty_model_field(model.task)
        if field is None:
            return

        def _announce() -> None:
            if field == "chat_model":
                picked = cfg.chat_model
                self.app.run_worker(
                    lambda: self._announce_chat_start(picked, model.display_name),
                    thread=True,
                    exit_on_error=False,
                )

        assign_downloaded_model(self.app, key=field, ref=model.pull_ref, on_done=_announce)

    def _announce_chat_start(self, ref: str, name: str) -> None:
        """Start the chat model *ref* and toast whether it serves; runs on a worker thread.

        Nothing is said when another model was picked meanwhile.
        """
        ready, error = False, None
        try:
            get_services().reload_role(WorkerRole.CHAT, wait=True)
            request_engine_warm()
            ready = wait_chat_ready()
            error = None if ready else chat_warm_error()
        except Exception as exc:  # any failure to start is what the toast reports
            log.warning("The chat model %s did not start", name, exc_info=True)
            error = str(exc)
        if cfg.chat_model != ref:
            return
        if error is not None:
            text = msg.CHAT_START_FAILED.format(name=name, error=error)
            call_from_thread(self.app, self.app.notify, text, severity="error")
            return
        text = (msg.CHAT_READY_TOAST if ready else msg.CHAT_START_UNKNOWN).format(name=name)
        call_from_thread(self.app, self.app.notify, text)

    def reload_wiki_screens(self) -> None:
        """Rescan open wiki and drafts screens after a task rewrote pages or drafts on disk."""
        from lilbee.cli.tui.screens.wiki import WikiScreen
        from lilbee.cli.tui.screens.wiki_drafts import WikiDraftsScreen

        for screen in self.app.screen_stack:
            # screen_stack is typed Screen[Any]; narrow at runtime to the
            # wiki views that expose a reload.
            if isinstance(screen, WikiScreen | WikiDraftsScreen):
                screen.reload()

    def start_download(
        self,
        model: CatalogModel,
        *,
        allow_unsupported: bool = False,
    ) -> str:
        """Enqueue a download; a finished one fills an empty role with the model.

        Re-requesting a download that is already queued or running returns that
        task's id and starts nothing.
        """

        def _pull(reporter: ProgressReporter) -> None:
            from lilbee.modelhub.pick_check import ModelNotLoadableError

            try:
                _download_target(reporter, model, allow_unsupported=allow_unsupported)
            except ModelNotLoadableError:
                call_from_thread(self.app, self.app.pick_refused_signal.publish, None)
                raise

        return self.start_task(
            download_label(model),
            TaskType.DOWNLOAD,
            _pull,
            on_success=lambda: call_from_thread(self.app, self._adopt_download, model),
            dedupe_key=download_key(model),
        )

    def pending_download(self, model: CatalogModel) -> Task | None:
        """Return the queued-or-active download for *model*, if there is one."""
        return self.queue.find_pending(TaskType.DOWNLOAD.value, download_key(model))


def download_key(model: CatalogModel) -> str:
    """Identity of a pull: repo plus filename, since one repo ships several quants."""
    return f"{model.pull_ref}{_PULL_KEY_SEPARATOR}{model.gguf_filename}"


def _pull_key_prefixes(ref: str) -> tuple[str, ...]:
    """The starts of the download keys that fetch *ref*; empty for a malformed ref."""
    try:
        parsed = parse_model_ref(ref)
    except ValueError:
        return ()
    pull_refs = [ModelRef(parsed.hf_repo, "", parsed.format).canonical]
    if parsed.format is ModelFormat.GGUF and not parsed.filename:
        pull_refs = [ModelRef(parsed.hf_repo, "", fmt).canonical for fmt in ModelFormat]
    return tuple(f"{pull_ref}{_PULL_KEY_SEPARATOR}" for pull_ref in pull_refs)


def download_label(model: CatalogModel) -> str:
    """The display name of *model* with the format and engine of its download."""
    role = TASK_ROLE.get(model.task)
    target = download_target(model.pull_ref, role, declared=model.declared)
    return target.label(model.display_name)


def _download_target(
    reporter: ProgressReporter, model: CatalogModel, *, allow_unsupported: bool = False
) -> None:
    """``start_task`` target for a HuggingFace model download.

    Re-raises ``PermissionError`` as a ``RuntimeError`` with the shared gated-repo text and
    ``UnsupportedArchError`` into a user-facing arch-mismatch message so
    every call site gets consistent error UX.
    """
    from lilbee.app.models import pull_model_data
    from lilbee.catalog import DownloadProgress
    from lilbee.catalog.compat import UnsupportedArchError
    from lilbee.catalog.types import ModelSource
    from lilbee.providers.fleet.engines.choice import NoEngineError

    percent = 0.0

    def _on_progress(p: DownloadProgress) -> None:
        nonlocal percent
        percent = p.percent
        reporter.update(p.percent, f"{model.display_name}: {p.detail}")

    def _on_retry(text: str) -> None:
        reporter.update(percent, joined(f"{model.display_name}: ", full_text(text)))

    try:
        result = pull_model_data(
            model.pull_ref,
            ModelSource.NATIVE,
            on_update=_on_progress,
            on_retry=_on_retry,
            allow_unsupported=allow_unsupported,
            cancel=reporter,
            # A download that fills a role reports the engine of that role after the save.
            report_no_engine=empty_model_field(model.task) is None,
        )
        if result.warning is not None:
            reporter.warn(result.warning)
    except PermissionError as exc:
        raise RuntimeError(str(exc)) from exc
    except NoEngineError as exc:
        raise RuntimeError(str(exc)) from exc
    except UnsupportedArchError as exc:
        raise RuntimeError(msg.PULL_UNSUPPORTED_ARCH.format(arch=exc.architecture)) from exc
