"""Process-lifetime background asyncio loops, each on a daemon thread.

The background loop runs the coroutines of the TUI's worker threads, such as a sync.
The request loop runs each request to a provider, and each request to an engine that a
stop can end, from the TUI, the CLI and the server alike.
"""

from __future__ import annotations

import _thread
import asyncio
import atexit
import concurrent.futures
import contextlib
import contextvars
import inspect
import logging
import select
import signal
import socket
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine, Iterator
from typing import Any, TypeVar

from lilbee.runtime.cancellation import (
    STOP_POLL_S,
    CancelSignal,
    SignalFlag,
    TaskCancelledError,
    stop_if_set,
)

T = TypeVar("T")
LoopWatch = Callable[[asyncio.AbstractEventLoop], contextlib.AbstractContextManager[object]]
"""Makes a block in which the signals of the process leave from the loop."""

log = logging.getLogger(__name__)

# concurrent.futures raises this exact RuntimeError message when submitting to
# a shutdown executor (Python 3.11+). There is no dedicated exception class to
# catch, so callers have to string-match the message. The constant + helper
# below give every caller one place to depend on instead of duplicating the
# string + isinstance check inline.
_EXECUTOR_SHUTDOWN_MSG = "cannot schedule new futures after shutdown"
# Seconds the pending tasks get to unwind when the loop shuts down.
_DRAIN_BUDGET_S = 10.0
# Seconds the tasks of a run that a stop ended get to end after their cancel.
_STOPPED_TASKS_S = 2.0
# Python writes one byte for each signal; what a read leaves wakes the loop again.
_WAKEUP_READ_BYTES = 4096


def is_executor_shutdown(exc: BaseException) -> bool:
    """True if ``exc`` is the concurrent.futures shutdown-race ``RuntimeError``."""
    return isinstance(exc, RuntimeError) and _EXECUTOR_SHUTDOWN_MSG in str(exc)


def _serve(made: concurrent.futures.Future[asyncio.AbstractEventLoop]) -> None:
    """Make a loop on this thread, put it in *made*, and run it; close it once it stops.

    The loop is made on the thread that runs and closes it. Made on the main thread,
    the Windows proactor loop takes the signal wakeup descriptor, and a close on this
    thread would leave the closed descriptor in place.

    A stop that comes late can leave tasks that never ran a step, such as the drain
    that the shutdown queued. They are cancelled and get one pass of the loop, which
    runs a step each, so none is dropped unscheduled. A task still pending after that
    pass, such as one that swallows its cancel, is dropped with the closed loop.
    """
    try:
        loop = asyncio.new_event_loop()
    except BaseException as exc:
        made.set_exception(exc)
        return
    made.set_result(loop)
    try:
        loop.run_forever()
    finally:
        for task in asyncio.all_tasks(loop):
            task.cancel()
        loop.run_until_complete(asyncio.sleep(0))
        loop.close()


class BackgroundLoop:
    """One asyncio loop on a daemon thread of its own, started on first use."""

    def __init__(self, thread_name: str) -> None:
        self._thread_name = thread_name
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._atexit_registered = False

    def get(self) -> asyncio.AbstractEventLoop:
        """Return the loop, starting it on its daemon thread if needed."""
        with self._lock:
            if self._loop is not None and not self._loop.is_closed():
                return self._loop
            made: concurrent.futures.Future[asyncio.AbstractEventLoop] = concurrent.futures.Future()
            thread = threading.Thread(
                target=_serve,
                args=(made,),
                name=self._thread_name,
                daemon=True,
            )
            thread.start()
            loop = made.result()
            self._loop = loop
            self._thread = thread
            if not self._atexit_registered:
                # Register once per loop object; the module's shutdown ends both loops in
                # order and is idempotent, so a restart needs no second registration.
                atexit.register(shutdown)
                self._atexit_registered = True
            return loop

    def run(self, coro: Coroutine[Any, Any, T], cancel: CancelSignal | None = None) -> T:
        """Submit *coro* to the loop from any other thread; block for its result.

        Exceptions raised inside *coro* propagate unchanged, including
        asyncio.CancelledError. A set *cancel* ends *coro* alone and raises
        ``TaskCancelledError``. On the loop's own thread the wait could never end, so
        the call raises ``RuntimeError``.
        """
        if cancel is not None and cancel.is_set():
            coro.close()
            raise TaskCancelledError
        if threading.current_thread() is self._thread:
            coro.close()
            raise RuntimeError("The background loop cannot wait for itself; await the work there.")
        future = asyncio.run_coroutine_threadsafe(coro, self.get())
        poll_s = None if cancel is None else STOP_POLL_S
        try:
            while not concurrent.futures.wait([future], poll_s).done:
                stop_if_set(cancel)
            return future.result()
        except concurrent.futures.CancelledError as exc:
            # run_coroutine_threadsafe re-raises cancellation as the concurrent
            # flavour; rewrap so `except asyncio.CancelledError` still matches.
            raise asyncio.CancelledError(*exc.args) from None
        finally:
            future.cancel()

    def shutdown(self, drain_budget_s: float = _DRAIN_BUDGET_S) -> None:
        """Cancel pending tasks, stop the loop, and wait *drain_budget_s* in all. Idempotent.

        The drain and the join of the loop thread share the one budget. A loop thread that a
        coroutine blocks outlives it as a daemon, and closes the loop when it stops.
        """
        deadline = time.monotonic() + drain_budget_s
        with self._lock:
            loop, self._loop = self._loop, None
            thread, self._thread = self._thread, None
        # get sets the loop and its thread together, so one is None only when both are.
        if loop is None or thread is None or loop.is_closed():
            return
        # Best-effort drain; always stop the loop even if drain raised.
        with contextlib.suppress(Exception):
            asyncio.run_coroutine_threadsafe(_drain(loop), loop).result(timeout=drain_budget_s)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=max(0.0, deadline - time.monotonic()))


_work_loop = BackgroundLoop("lilbee-bg-loop")
request_loop = BackgroundLoop("lilbee-request-loop")
"""Carries the requests to a provider, and those to an engine that a stop can end.

Only async I/O runs on it, never a blocking call. So a coroutine of the background loop
that waits for a request on its own thread never holds up that request.
"""
get_loop = _work_loop.get
run = _work_loop.run


async def close_logged(close: Callable[[], Awaitable[object]]) -> None:
    """Await *close*; a failure is logged and dropped."""
    try:
        await close()
    except Exception:
        log.debug("Closing a request failed", exc_info=True)


def close_soon(loop: asyncio.AbstractEventLoop, close: Callable[[], Awaitable[object]]) -> None:
    """Queue *close* on *loop* and return at once; the loop logs a failure.

    A garbage collection can close an abandoned stream on a thread that holds a lock the
    loop needs, so this never waits and takes no shared lock. A closed loop drops *close*.
    """
    closing = close_logged(close)
    try:
        asyncio.run_coroutine_threadsafe(closing, loop)
    except RuntimeError:
        closing.close()


def run_soon(loop: asyncio.AbstractEventLoop, step: Callable[[], object]) -> None:
    """Queue the plain function *step* on *loop* and return at once.

    Like ``close_soon`` this never waits and takes no shared lock. After the loop has closed,
    *step* runs on a bare thread; a ``threading.Thread`` would take a lock and wait to start.
    """
    try:
        loop.call_soon_threadsafe(step)
    except RuntimeError:
        # Python refuses a new thread at its exit, when nothing reads what *step* gives back.
        with contextlib.suppress(RuntimeError):
            _thread.start_new_thread(step, ())


@contextlib.contextmanager
def stream_ends(loop: asyncio.AbstractEventLoop) -> Iterator[contextlib.ExitStack]:
    """Hold the last steps of a generator: they run at its end, or on *loop* after a close.

    A garbage collection can make that close on a thread that holds any lock.
    """
    with contextlib.ExitStack() as ends:
        try:
            yield ends
        except GeneratorExit:
            run_soon(loop, ends.pop_all().close)
            raise


@contextlib.contextmanager
def _signals_wake(loop: asyncio.AbstractEventLoop) -> Iterator[None]:
    """Make each signal wake *loop*, which sleeps until a descriptor is ready.

    A signal interrupts only a sleep that has started. One that lands just before
    leaves its Python handler unrun until the loop wakes for something else. Python
    takes a wakeup descriptor on the main thread only, and the proactor loop of
    Windows sets its own.
    """
    if sys.platform == "win32" or threading.current_thread() is not threading.main_thread():
        yield
    else:  # pragma: posix only - the proactor loop of Windows has no add_reader
        reader, writer = socket.socketpair()
        with reader, writer:
            reader.setblocking(False)
            writer.setblocking(False)
            loop.add_reader(reader, _read_wakeups, reader)
            try:
                with _wakeup_set(writer):
                    yield
            finally:
                loop.remove_reader(reader)


@contextlib.contextmanager
def _wakeup_set(writer: socket.socket) -> Iterator[None]:
    """Make *writer* the signal wakeup; at the end put back the one found, or none if it is dead."""
    previous = saved_wakeup_fd()
    try:
        signal.set_wakeup_fd(writer.fileno())
        yield
    finally:
        restore_wakeup_fd(previous)


def saved_wakeup_fd() -> int:
    """The signal wakeup descriptor now set, left in place; none (-1) if Python refuses it.

    A caller reads it before its ``try`` and sets its own socket inside it, so a signal
    that raises just after the set still meets the ``finally`` that puts this one back.
    A descriptor that was closed or made blocking stays cleared, and counts as none.
    """
    fd = signal.set_wakeup_fd(-1)
    try:
        signal.set_wakeup_fd(fd)
    except (OSError, ValueError):
        return -1
    return fd


def restore_wakeup_fd(fd: int) -> None:
    """Make *fd* the signal wakeup again; if Python refuses it, set none."""
    try:
        signal.set_wakeup_fd(fd)
    except (OSError, ValueError):
        signal.set_wakeup_fd(-1)


def _read_wakeups(reader: socket.socket) -> None:
    """Read the bytes the wakeups left in *reader*; an empty socket has nothing left to read.

    A ready socket can be empty by the time its reader runs, so an empty read is the
    end of the read, not an error.
    """
    with contextlib.suppress(BlockingIOError):
        reader.recv(_WAKEUP_READ_BYTES)


def _send_wakeup(writer: socket.socket) -> None:
    """Wake a wait on *writer*'s pair; a full or closed socket has a wakeup or no wait."""
    with contextlib.suppress(OSError):
        writer.send(b"\0")


def _wait_for(done: concurrent.futures.Future[Any], cancel: SignalFlag) -> None:
    """Wait on this thread until *done* ends, while its signal handlers run at once.

    The wait sleeps on a socket that both the end of *done* and Python's signal
    wakeup write to. A lock wait does not wake for a signal that another thread
    took, and macOS can give a process signal to any thread. A handler that raises
    ends the wait with its exception. An interrupt of *cancel* ends it with
    KeyboardInterrupt, also one that came before the wait began.
    """
    reader, writer = socket.socketpair()
    with reader, writer:
        reader.setblocking(False)
        writer.setblocking(False)
        done.add_done_callback(lambda _done: _send_wakeup(writer))
        with _wakeup_set(writer):
            # A signal that another thread took before the line above left no byte. Its
            # handler runs once this thread takes the GIL again (CPython 3.11 and 3.12).
            time.sleep(0)
            while not cancel.interrupted:
                if done.done():
                    return
                select.select([reader], [], [])
                _read_wakeups(reader)
            raise KeyboardInterrupt


def run_waking_on_signals(func: Callable[[], T]) -> T:
    """Run *func* on a worker thread while this thread waits, so a signal's handler runs at once.

    A signal that lands just before a blocking call of *func* leaves its Python handler
    unrun until that call returns, and this wait has no such window. A handler that
    raises ends only the wait. The worker is not a daemon, so the bounded exit gives it
    the straggler budget. Off the main thread, *func* runs on this thread.
    """
    if threading.current_thread() is not threading.main_thread():
        return func()
    done: concurrent.futures.Future[T] = concurrent.futures.Future()
    context = contextvars.copy_context()

    def work() -> None:
        try:
            done.set_result(context.run(func))
        except BaseException as exc:
            done.set_exception(exc)

    worker = threading.Thread(target=work, name="lilbee-signalable")
    start_thread(worker)
    _wait_for(done, SignalFlag())
    worker.join()
    return done.result()


if sys.platform == "win32":  # pragma: windows only - the Windows CI lanes measure it

    def _block_sigint() -> None:
        """Do nothing: Windows runs the C handler of a Ctrl-C on a console thread of its own."""

else:  # pragma: posix only - Windows takes the branch above

    def _block_sigint() -> None:
        """Block SIGINT on this thread and on every thread it starts."""
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})


def _run_with_sigint_blocked(
    loop: asyncio.AbstractEventLoop,
    task: asyncio.Future[T],
    done: concurrent.futures.Future[T],
) -> None:
    """Run *task* on *loop* on this thread, where SIGINT is blocked, and put its end in *done*.

    The block holds for every thread this one starts, so no Ctrl-C handler runs on
    them and no signal lands inside the loop's own code. Windows has no block and
    needs none: its Ctrl-C reaches the main thread's wait through the wakeup socket.
    """
    _block_sigint()
    asyncio.set_event_loop(loop)
    try:
        # Tasks the run leaves are cancelled and awaited before its end, as run_without_join does.
        try:
            result = loop.run_until_complete(task)
        finally:
            loop.run_until_complete(_drain(loop))
        done.set_result(result)
    except BaseException as exc:
        done.set_exception(exc)
    finally:
        asyncio.set_event_loop(None)


def _cancel_all_tasks(loop: asyncio.AbstractEventLoop) -> None:
    for task in asyncio.all_tasks(loop):
        task.cancel()


def run_interruptible(coro: Awaitable[T], cancel: SignalFlag) -> T:
    """Run *coro* on its own loop on a worker thread; this thread only waits for the run.

    Python runs a signal handler only on the main thread, so a Ctrl-C never lands
    in the loop's code: a raise there could drop a task's wakeup. A stop of the run
    through *cancel* hands the cancel of the run's task to the loop. An interrupt of
    *cancel* during the run raises in the wait, never in the start of the run's thread,
    where a raise leaves a lock of the threading module released. A handler that raises
    during the run ends only the wait. The run's tasks then get a cancel, and the run is
    left to the process exit, so a run stuck in a sync step or a native call does
    not keep the command. Windows takes the same path, and the wait's wakeup socket
    wakes for a Ctrl-C there too. Off the main thread, *coro* runs on this thread as
    ``run_without_join`` runs it.
    """
    if threading.current_thread() is not threading.main_thread():
        return run_without_join(coro)
    loop = asyncio.new_event_loop()
    # The task takes this thread's context, as a run on this thread would.
    task = asyncio.ensure_future(coro, loop=loop)
    done: concurrent.futures.Future[T] = concurrent.futures.Future()
    cancel.bind_run(lambda: loop.call_soon_threadsafe(task.cancel))
    runner = threading.Thread(
        target=_run_with_sigint_blocked,
        args=(loop, task, done),
        name="lilbee-run",
        daemon=True,
    )
    try:
        start_thread(runner)
        _wait_for(done, cancel)
    except BaseException:
        loop.call_soon_threadsafe(_cancel_all_tasks, loop)
        raise
    finally:
        cancel.unbind_run()
    # The run has ended, so the thread only returns: the scope sees no thread of it.
    # A Ctrl-C from here on is in the wind-down, so no raise lands in the join.
    runner.join()
    loop.close()
    return done.result()


def run_blocking_interruptible(
    func: Callable[..., T], cancel: SignalFlag, /, *args: Any, **kwargs: Any
) -> T:
    """Run the plain function *func* as the bound run of *cancel*, and return its result.

    *func* holds the run's loop thread, so the first Ctrl-C only sets *cancel* and *func*
    stops at its own poll point. A later Ctrl-C raises in the wait on this thread, also
    while *func* sits in a native call that no signal ends.
    """

    async def in_run() -> T:
        return func(*args, **kwargs)

    return run_interruptible(in_run(), cancel)


def run_without_join(coro: Awaitable[T]) -> T:
    """Run *coro* on its own loop on this thread, then close the loop.

    ``asyncio.run`` joins the threads of ``asyncio.to_thread`` as it closes, so a
    Ctrl-C would wait there for a stuck one. A signal wakes the loop, so its handler
    runs at once. Tasks the run leaves are cancelled and awaited, as ``asyncio.run``
    does, so their own cleanup runs (the TUI's driver gives the terminal back). On the
    main thread, an exit that ``hold_exit`` kept leaves after that drain, as in ``run_main``.
    """
    _refuse_nested_run(coro)
    holds_exit = threading.current_thread() is threading.main_thread()
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        with _signals_wake(loop):
            try:
                return loop.run_until_complete(_main_run.as_main(coro) if holds_exit else coro)
            finally:
                held = _main_run.release() if holds_exit else None
                loop.run_until_complete(_drain(loop))
                if held is not None:
                    raise held
    finally:
        loop.close()
        # A closed loop left current poisons a later get_event_loop on this thread.
        asyncio.set_event_loop(None)


def _refuse_nested_run(coro: Awaitable[Any]) -> None:
    """Refuse a run started inside a running loop on this thread, before it builds a loop.

    The coroutine is closed, so the refusal leaves none that never ran.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    if inspect.iscoroutine(coro):
        coro.close()
    raise RuntimeError("A run cannot start inside a running event loop; await it there instead.")


async def _end_tasks() -> None:
    """Cancel the other tasks of the loop, and wait for them within a bound; name each left."""
    tasks = asyncio.all_tasks() - {asyncio.current_task()}
    for task in tasks:
        task.cancel()
    if tasks:
        _, left = await asyncio.wait(tasks, timeout=_STOPPED_TASKS_S)
        for task in left:
            log.warning("The stop did not end the task %r", task)
    closing = asyncio.ensure_future(asyncio.get_running_loop().shutdown_asyncgens())
    await asyncio.wait({closing}, timeout=_STOPPED_TASKS_S)


def _close_current(loop: asyncio.AbstractEventLoop) -> None:
    """Close *loop*, and leave no current loop on this thread; a closed loop stays closed."""
    asyncio.set_event_loop(None)
    loop.close()


class _MainRun:
    """The exit of a signal that the main thread holds back, and the run of its main task."""

    def __init__(self) -> None:
        self.task: asyncio.Task[Any] | None = None
        self.held: SystemExit | None = None
        self.watch: LoopWatch = contextlib.nullcontext
        self._holding = False

    def run(self, main: Coroutine[Any, Any, T], *, watched: bool) -> T:
        """Run *main* on a new loop; no exit leaves inside the build or the teardown of it."""
        _refuse_nested_run(main)
        if threading.current_thread() is not threading.main_thread():
            return asyncio.run(main)
        undo = contextlib.ExitStack()
        try:
            try:
                runner = self._build(undo, watched)
            except BaseException:
                main.close()
                raise
            return self._run_and_close(runner, main)
        finally:
            with self.holding():
                undo.close()

    def _build(self, undo: contextlib.ExitStack, watched: bool) -> asyncio.Runner:
        """A runner with its loop, wakeup and watch; *undo* ends them after the runner's close.

        So a signal during the runner's join of the worker threads still wakes the loop.
        """
        with self.holding():
            runner = asyncio.Runner()
            loop = runner.get_loop()
            undo.callback(_close_current, loop)
            undo.enter_context(_signals_wake(loop))
            if watched:
                undo.enter_context(self.watch(loop))
            return runner

    def _run_and_close(self, runner: asyncio.Runner, main: Coroutine[Any, Any, T]) -> T:
        """Run *main*, then end what it left; a stopped run joins no worker thread."""
        try:
            result = self._run_main_task(runner, main)
        except SystemExit:
            runner.get_loop().run_until_complete(_end_tasks())
            raise
        except BaseException:
            runner.close()
            raise
        runner.close()
        return result

    def _run_main_task(self, runner: asyncio.Runner, main: Coroutine[Any, Any, T]) -> T:
        try:
            return runner.run(self.as_main(main))
        finally:
            # Cleared first: from here on a signal raises its exit at once, so
            # one during the runner's close still cuts its join of the workers.
            held = self.release()
            if held is not None:
                raise held

    @contextlib.contextmanager
    def holding(self) -> Iterator[None]:
        """Hold an exit for the block, and raise it at the end of the outermost one."""
        outer, self._holding = self._holding, True
        try:
            yield
        finally:
            self._holding = outer
            # A finished main task keeps the exit for the end of its run.
            if not outer and self.held is not None and not self._main_task_done():
                held, self.held = self.held, None
                raise held

    def release(self) -> SystemExit | None:
        """End the record of the run and return the exit held for its end."""
        self.task = None
        held, self.held = self.held, None
        return held

    async def as_main(self, main: Awaitable[T]) -> T:
        """Await *main* as the main task of the run, recorded for ``hold``."""
        self.task = asyncio.current_task()
        return await main

    def _main_task_done(self) -> bool:
        return self.task is not None and self.task.done()

    def hold(self, stop: SystemExit) -> bool:
        if not self._holding and not self._main_task_done():
            return False
        self.held = stop
        return True


_main_run = _MainRun()


def start_thread(thread: threading.Thread) -> None:
    """Start *thread*; an exit that a signal raises meanwhile leaves once it has started.

    A raise inside ``Thread.start`` leaves a lock of the threading module released, and
    the RuntimeError of that lock replaces the exit. Handlers run on the main thread
    only, so another thread starts *thread* at once. An exit raised before the start
    leaves *thread* unstarted, so a caller's cleanup must not need it.
    """
    if threading.current_thread() is not threading.main_thread():
        thread.start()
        return
    with _main_run.holding():
        thread.start()


def watch_main_runs(watch: LoopWatch) -> None:
    """Make each later ``run_main`` on the main thread run inside *watch* of its loop."""
    _main_run.watch = watch


def run_main(main: Coroutine[Any, Any, T], *, watched: bool = True) -> T:
    """Run *main* as ``asyncio.run`` does; a stop signal ends it from between two steps.

    A finished *main* queues the stop of its run. An exit raised by a signal handler
    before that stop runs leaves it queued, the shutdown of the runner ends on it, and
    its RuntimeError replaces the exit. So on the main thread, the handler asks
    ``hold_exit`` first, and the exit leaves once the run of *main* has returned.

    An exit cancels the tasks of the run, waits for them within a bound, and joins no
    worker thread. *watched* False leaves the signals to the handlers that are set.
    """
    return _main_run.run(main, watched=watched)


def hold_exit(stop: SystemExit) -> bool:
    """Keep *stop* where a raise would break the main thread's run; True when kept.

    That is in a thread start, in the build and the teardown of a ``run_main``, and
    after its main task.
    """
    return _main_run.hold(stop)


def shutdown(drain_budget_s: float = _DRAIN_BUDGET_S) -> None:
    """Shut both loops down within *drain_budget_s* in all. Idempotent.

    The requests end first, so a coroutine that blocks on one is free for its own cancel.
    """
    deadline = time.monotonic() + drain_budget_s
    request_loop.shutdown(drain_budget_s)
    _work_loop.shutdown(max(0.0, deadline - time.monotonic()))


async def _drain(loop: asyncio.AbstractEventLoop) -> None:
    pending = [t for t in asyncio.all_tasks(loop) if t is not asyncio.current_task()]
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    # Give scheduled close callbacks a chance to run before we stop the loop.
    await asyncio.sleep(0.05)
