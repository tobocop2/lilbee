"""Acceptance script for #2040: no interrupt in the warm-up leaves the warm claim held or the report "starting".

Run from a worktree with the project's interpreter:

    PYTHONPATH=<worktree>/src python accept_2040.py

It runs each warm-up scenario once with no interrupt (the control), counts every bytecode the
warm-up code runs, then runs the scenario again once for each bytecode and raises a
KeyboardInterrupt before that bytecode runs. A real interrupt lands only at the points where the
interpreter checks for signals, so this is a superset of a signal or a thread stop.

After each interrupt has unwound, nothing runs a warm, so the oracle is:
  1. the report is absent, ready or error (never starting, reading or loading);
  2. the next request that finds the chat role cold owns a fresh warm;
  3. the shared scenario keeps the first request's warm and report untouched.

The script reads the provider only through its entry points (the lazy scope, the warm report, the
warm-up thread), so it runs unchanged at the base and at a fix.
Exit status 0 means zero red points, 1 means at least one.
"""

from __future__ import annotations

import contextlib
import dis
import faulthandler
import gc
import sys
import threading
import types
from collections import Counter
from collections.abc import Callable
from types import SimpleNamespace

from lilbee.core.config import cfg
from lilbee.providers.fleet import provider as prov
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from lilbee.providers.warm_progress import WarmPhase

ACTIVE = {WarmPhase.STARTING, WarmPhase.READING_WEIGHTS, WarmPhase.LOADING_ENGINE}
WATCHED = ("fleet/provider.py", "providers/warm_progress.py", "contextlib.py")


class Swap:
    """A stand-in swap: a role is ready when it is in ``ready``; reads run inline."""

    def __init__(self) -> None:
        self.ready: set[WorkerRole] = set()

    def role_ready(self, role: WorkerRole) -> bool:
        return role in self.ready

    def record_ready(self) -> None:
        pass

    def claim_loaded(self, ids: list[str]) -> Callable[[], None]:
        return lambda: None


CHECK_AT = {"RESUME", "JUMP_BACKWARD"}
CHECK_AFTER = {"CALL", "CALL_FUNCTION_EX"}


class Injector:
    """Counts the watched bytecodes and raises KeyboardInterrupt before number *target*."""

    def __init__(self, target: int) -> None:
        self.target = target
        self.count = 0
        self.site: tuple[str, int, str] | None = None
        self.previous: dict[int, str] = {}
        self.covered: Counter[str] = Counter()

    def global_trace(self, frame: types.FrameType, event: str, arg: object):  # type: ignore[no-untyped-def]
        if event == "call" and frame.f_code.co_filename.endswith(WATCHED):
            frame.f_trace_opcodes = True
            self.previous[id(frame)] = ""
            return self.local_trace
        return None

    def local_trace(self, frame: types.FrameType, event: str, arg: object):  # type: ignore[no-untyped-def]
        if event == "opcode":
            op = dis.opname[frame.f_code.co_code[frame.f_lasti]]
            # CPython 3.12 checks for a signal or a thread stop at RESUME, at JUMP_BACKWARD and at
            # the end of a call. Between those points no interrupt lands, so no point is injected
            # there (an injection at the opcode after BEFORE_WITH, or before the with block's
            # exit call, would leak a lock that no real interrupt can leak).
            after_call = self.previous.get(id(frame)) in CHECK_AFTER
            self.previous[id(frame)] = op
            if after_call or op in CHECK_AT:
                self.count += 1
                self.covered[frame.f_code.co_qualname] += 1
                if self.count == self.target:
                    self.site = (frame.f_code.co_qualname, frame.f_lineno, op)
                    raise KeyboardInterrupt
        return self.local_trace


class Window:
    """Arms the injector for the code run inside it, on this thread or on a thread started in it."""

    def __init__(self, injector: Injector) -> None:
        self.injector = injector

    def __enter__(self) -> Window:
        sys.settrace(self.injector.global_trace)
        threading.settrace(self.injector.global_trace)
        return self

    def __exit__(self, *exc: object) -> None:
        sys.settrace(None)
        threading.settrace(None)  # type: ignore[arg-type]


def fresh() -> tuple[FleetProvider, Swap, SimpleNamespace]:
    """A provider whose chat role is cold: one replica, a swap that reports no role ready."""
    cfg.chat_model = "owner/chat-GGUF/chat.Q4_K_M.gguf"
    p = FleetProvider()
    swap, client = Swap(), SimpleNamespace(model_id="chat-0")
    p._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
    p._swaps = {SwapGroup.CHAT: swap}  # type: ignore[dict-item]
    p._clients = {WorkerRole.CHAT: [client]}  # type: ignore[list-item]
    p._prewarm_chat_weights = lambda: None  # type: ignore[method-assign]
    return p, swap, client


def owns_a_fresh_warm(p: FleetProvider) -> bool:
    """True when a new request that finds the chat role cold owns the warm.

    The owner stamps ready when its scope ends; a request that shares a running warm stamps nothing.
    """
    with p._lazy_warm_scope():
        pass
    snapshot = p.warm_progress()
    return snapshot is not None and snapshot.phase is WarmPhase.READY


def phase_of(p: FleetProvider) -> str:
    snapshot = p.warm_progress()
    return "absent" if snapshot is None else str(snapshot.phase)


Runner = Callable[[FleetProvider, Swap, SimpleNamespace, Window], None]
Judge = Callable[[FleetProvider], list[str]]


def lazy(body: Callable[[FleetProvider, Swap, SimpleNamespace], None]) -> Runner:
    def run(p: FleetProvider, swap: Swap, client: SimpleNamespace, window: Window) -> None:
        with contextlib.suppress(KeyboardInterrupt, RuntimeError), window:
            with p._lazy_warm_scope():
                body(p, swap, client)

    return run


def answer(p: FleetProvider, swap: Swap, client: SimpleNamespace) -> None:
    answered = prov._answered_replicas.get()
    if answered is not None:
        answered.append(client)  # type: ignore[arg-type]


def body_ok(p: FleetProvider, swap: Swap, client: SimpleNamespace) -> None:
    answer(p, swap, client)


def body_fails(p: FleetProvider, swap: Swap, client: SimpleNamespace) -> None:
    raise RuntimeError("chat failed")


def body_fails_but_loaded(p: FleetProvider, swap: Swap, client: SimpleNamespace) -> None:
    swap.ready.add(WorkerRole.CHAT)
    raise RuntimeError("chat failed after the load")


def body_interrupted(p: FleetProvider, swap: Swap, client: SimpleNamespace) -> None:
    raise KeyboardInterrupt


def no_warm_left(p: FleetProvider) -> list[str]:
    """The oracle for a run that has fully unwound."""
    defects = []
    snapshot = p.warm_progress()
    if snapshot is not None and snapshot.phase in ACTIVE:
        defects.append(f"report {snapshot.phase} with no owner")
    if p.warm_pending():
        defects.append("warm-up flag held with no thread")
    if not owns_a_fresh_warm(p):
        defects.append("claim held: the next request skips its warm")
    return defects


def shared_scenario(p: FleetProvider, swap: Swap, client: SimpleNamespace, window: Window) -> None:
    """A second request shares the first request's load and is interrupted at each point."""
    outer = p._lazy_warm_scope()
    outer.__enter__()
    try:
        with contextlib.suppress(KeyboardInterrupt), window:
            with p._lazy_warm_scope():
                pass
        defects = []
        snapshot = p.warm_progress()
        if snapshot is None or snapshot.phase is not WarmPhase.STARTING:
            defects.append(f"the owner's report became {phase_of(p)}")
        if owns_a_fresh_warm(p):
            defects.append("the owner's claim was released by the sharing request")
        answer(p, swap, client)
    finally:
        outer.__exit__(None, None, None)
    SHARED_DEFECTS[:] = defects
    if phase_of(p) != str(WarmPhase.READY):
        SHARED_DEFECTS.append(f"the owner ended with {phase_of(p)}, not ready")


SHARED_DEFECTS: list[str] = []


def judge_shared(p: FleetProvider) -> list[str]:
    return list(SHARED_DEFECTS)


def warm_thread(
    ensure: Callable[[], None] | None = None, preload: Callable[[], None] | None = None
) -> Runner:
    """The fleet warm-up thread: ensure the fleet, pre-load the chat role, finalize."""

    def run(p: FleetProvider, swap: Swap, client: SimpleNamespace, window: Window) -> None:
        p._warm_role_clients = lambda role, clients: True  # type: ignore[method-assign,assignment]
        p._ensure_fleet = lambda *a, **k: ensure() if ensure else None  # type: ignore[method-assign,assignment]
        p._preload_roles = (  # type: ignore[method-assign]
            lambda *a, **k: preload() if preload else p._warm_chat_role([client])  # type: ignore[arg-type]
        )
        swallow = threading.excepthook
        threading.excepthook = lambda args: None
        try:
            with contextlib.suppress(KeyboardInterrupt), window:
                try:
                    p.warm_up_pool()
                finally:
                    # The thread ends before the window disarms: tracing is switched off
                    # only when no traced thread runs.
                    thread = p._warm_thread
                    if thread is not None:
                        thread.join(30)
        finally:
            threading.excepthook = swallow

    return run


def chat_warm_direct(p: FleetProvider, swap: Swap, client: SimpleNamespace, window: Window) -> None:
    p._warm_role_clients = lambda role, clients: True  # type: ignore[method-assign,assignment]
    with contextlib.suppress(KeyboardInterrupt), window:
        p._warm_chat_role([client])  # type: ignore[list-item]


def chat_warm_interrupted(
    p: FleetProvider, swap: Swap, client: SimpleNamespace, window: Window
) -> None:
    def boom(role: WorkerRole, clients: list[object]) -> bool:
        raise KeyboardInterrupt

    p._warm_role_clients = boom  # type: ignore[method-assign,assignment]
    with contextlib.suppress(KeyboardInterrupt), window:
        p._warm_chat_role([client])  # type: ignore[list-item]


def raise_interrupt() -> None:
    raise KeyboardInterrupt


def raise_error() -> None:
    raise RuntimeError("no engine")


SCENARIOS: list[tuple[str, Runner, Judge]] = [
    ("lazy-ok", lazy(body_ok), no_warm_left),
    ("lazy-failed", lazy(body_fails), no_warm_left),
    ("lazy-failed-but-loaded", lazy(body_fails_but_loaded), no_warm_left),
    ("lazy-body-interrupted", lazy(body_interrupted), no_warm_left),
    ("lazy-shared", shared_scenario, judge_shared),
    ("warm-thread-ok", warm_thread(), no_warm_left),
    ("warm-thread-ensure-fails", warm_thread(ensure=raise_error), no_warm_left),
    ("warm-thread-ensure-interrupted", warm_thread(ensure=raise_interrupt), no_warm_left),
    ("warm-thread-preload-interrupted", warm_thread(preload=raise_interrupt), no_warm_left),
    ("chat-warm-direct", chat_warm_direct, no_warm_left),
    ("chat-warm-interrupted", chat_warm_interrupted, no_warm_left),
]


def attempt(runner: Runner, judge: Judge, target: int) -> tuple[Injector, list[str]]:
    p, swap, client = fresh()
    injector = Injector(target)
    runner(p, swap, client, Window(injector))
    swap.ready.clear()  # a role the scenario loaded is evicted again before the check
    gc.collect()
    verdict: list[list[str]] = []
    checker = threading.Thread(target=lambda: verdict.append(judge(p)), daemon=True)
    checker.start()
    checker.join(20)
    if not verdict:
        return injector, ["a lock stayed held: the check could not run"]
    return injector, verdict[0]


def sweep(name: str, runner: Runner, judge: Judge) -> int:
    print(f"START {name}", flush=True)
    # One untraced pass first: the first traced run of a code object misses its early events.
    warm_p, warm_swap, warm_client = fresh()
    runner(warm_p, warm_swap, warm_client, contextlib.nullcontext())  # type: ignore[arg-type]
    gc.collect()
    # Two traced passes that never fire: the first traced runs of a code object miss events.
    attempt(runner, judge, -1)
    first, _ = attempt(runner, judge, -1)
    control, control_defects = attempt(runner, judge, 0)
    points = control.count
    if first.count != points:
        control_defects.append(f"the trace is unstable: {first.count} points, then {points}")
    print(f"CONTROL {name} points={points} defects={control_defects} covered={dict(control.covered)}", flush=True)
    red: Counter[tuple[str, tuple[str, int, str] | None]] = Counter()
    for target in range(1, points + 1):
        injector, defects = attempt(runner, judge, target)
        for defect in defects:
            red[(defect, injector.site)] += 1
    red_points = sum(red.values())
    print(f"ROW {name}: control={'ok' if not control_defects else control_defects} "
          f"points={points} red={red_points}")
    for (defect, site), count in sorted(red.items(), key=lambda item: str(item[0][1])):
        print(f"    RED x{count} {defect} <- interrupt before {site}")
    return red_points + len(control_defects) + (0 if points else 1)


def main() -> int:
    faulthandler.dump_traceback_later(600, exit=True)
    print(f"python {sys.version.split()[0]} head-under-test={prov.__file__}", flush=True)
    if len(sys.argv) == 2 and sys.argv[1] == "--list":
        print("\n".join(name for name, _r, _j in SCENARIOS))
        return 0
    chosen = sys.argv[1:] or [name for name, _r, _j in SCENARIOS]
    total = 0
    for name, runner, judge in SCENARIOS:
        if name in chosen:
            total += sweep(name, runner, judge)
    print(f"TOTAL red={total}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
