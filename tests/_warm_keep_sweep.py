"""Interrupt every point of a warm and keep the error, so its traceback holds the warm's frames.

Run as ``python tests/_warm_keep_sweep.py``. For each scenario the sweep counts the points where
CPython 3.12 checks for a signal (a function's first instruction, a backward jump, the end of a
call) inside the warm code. It then runs the scenario once per point, raises ``KeyboardInterrupt``
there and stores the error until the check has run, as a log record or a task result does. The
check is that the report is not active and that the next request owns a fresh warm.
Exit status 0 means no red point.
"""

from __future__ import annotations

import dis
import gc
import sys
import threading
import types
from collections.abc import Callable
from pathlib import PureWindowsPath
from types import SimpleNamespace
from typing import Any

from lilbee.core.config import cfg
from lilbee.providers.fleet import provider as provider_module
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from lilbee.providers.warm_progress import ACTIVE_WARM_PHASES, WarmPhase

WATCHED = ("fleet/provider.py", "providers/warm_progress.py", "contextlib.py")
CHECK_AT = {"RESUME", "JUMP_BACKWARD"}
CHECK_AFTER = {"CALL", "CALL_FUNCTION_EX"}
KEPT: list[BaseException] = []


def is_watched(filename: str) -> bool:
    """True when the code file is one of the watched modules, whichever separator the OS uses."""
    return PureWindowsPath(filename).as_posix().endswith(WATCHED)


class _Swap:
    """A swap whose chat role is ready once a scenario adds it to ``ready``."""

    def __init__(self) -> None:
        self.ready: set[WorkerRole] = set()

    def role_ready(self, role: WorkerRole) -> bool:
        return role in self.ready

    def record_ready(self) -> None:
        pass

    def claim_loaded(self, ids: list[str]) -> Callable[[], None]:
        return lambda: None


class _Injector:
    """Counts the signal-check points of the watched code; raises at point number ``target``."""

    def __init__(self, target: int) -> None:
        self.target = target
        self.count = 0
        self.previous: dict[int, str] = {}

    def global_trace(self, frame: types.FrameType, event: str, arg: object) -> Any:
        if event == "call" and is_watched(frame.f_code.co_filename):
            frame.f_trace_opcodes = True
            self.previous[id(frame)] = ""
            return self.local_trace
        return None

    def local_trace(self, frame: types.FrameType, event: str, arg: object) -> Any:
        if event == "opcode":
            op = dis.opname[frame.f_code.co_code[frame.f_lasti]]
            after_call = self.previous.get(id(frame)) in CHECK_AFTER
            self.previous[id(frame)] = op
            # A real interrupt never lands at the entry of a handler, so that point is skipped.
            if (after_call or op in CHECK_AT) and op != "PUSH_EXC_INFO":
                self.count += 1
                if self.count == self.target:
                    raise KeyboardInterrupt
        return self.local_trace


class _Armed:
    """Arms the injector for the code run inside it."""

    def __init__(self, injector: _Injector) -> None:
        self.injector = injector

    def __enter__(self) -> None:
        sys.settrace(self.injector.global_trace)

    def __exit__(self, *exc: object) -> bool:
        sys.settrace(None)
        if isinstance(exc[1], (KeyboardInterrupt, RuntimeError)):
            KEPT.append(exc[1])
            return True
        return False


Body = Callable[[FleetProvider, _Swap, SimpleNamespace], None]


def _fresh() -> tuple[FleetProvider, _Swap, SimpleNamespace]:
    cfg.chat_model = "owner/chat-GGUF/chat.Q4_K_M.gguf"
    provider = FleetProvider()
    swap, client = _Swap(), SimpleNamespace(model_id="chat-0")
    provider._role_group = {WorkerRole.CHAT: SwapGroup.CHAT}
    provider._swaps = {SwapGroup.CHAT: swap}  # type: ignore[dict-item]
    provider._clients = {WorkerRole.CHAT: [client]}  # type: ignore[list-item]
    provider._prewarm_chat_weights = lambda: None  # type: ignore[method-assign]
    return provider, swap, client


def _phase(provider: FleetProvider) -> WarmPhase | None:
    snapshot = provider.warm_progress()
    return None if snapshot is None else snapshot.phase


def _owns_a_fresh_warm(provider: FleetProvider) -> bool:
    with provider._lazy_warm_scope():
        provider._load_answered(WorkerRole.CHAT, cfg.chat_model)  # as the real client reports it
    return _phase(provider) is WarmPhase.READY


def _answer(client: SimpleNamespace) -> None:
    answered = provider_module._answered_replicas.get()
    if answered is not None:
        answered.append(client)  # type: ignore[arg-type]


def _lazy(body: Body) -> Callable[[FleetProvider, _Swap, SimpleNamespace, _Armed], None]:
    def run(provider: FleetProvider, swap: _Swap, client: SimpleNamespace, armed: _Armed) -> None:
        with armed, provider._lazy_warm_scope():
            body(provider, swap, client)

    return run


def _body_fails(provider: FleetProvider, swap: _Swap, client: SimpleNamespace) -> None:
    raise RuntimeError("chat failed")


def _body_fails_but_loaded(provider: FleetProvider, swap: _Swap, client: SimpleNamespace) -> None:
    swap.ready.add(WorkerRole.CHAT)
    raise RuntimeError("chat failed after the load")


def _body_interrupted(provider: FleetProvider, swap: _Swap, client: SimpleNamespace) -> None:
    raise KeyboardInterrupt


def _body_ok(provider: FleetProvider, swap: _Swap, client: SimpleNamespace) -> None:
    _answer(client)


def _chat_warm(
    provider: FleetProvider, swap: _Swap, client: SimpleNamespace, armed: _Armed
) -> None:
    provider._warm_role_clients = lambda role, clients: True  # type: ignore[method-assign,assignment]
    with armed:
        provider._warm_chat_role([client])  # type: ignore[list-item]


def _chat_warm_interrupted(
    provider: FleetProvider, swap: _Swap, client: SimpleNamespace, armed: _Armed
) -> None:
    def boom(role: WorkerRole, clients: list[object]) -> bool:
        raise KeyboardInterrupt

    provider._warm_role_clients = boom  # type: ignore[method-assign,assignment]
    with armed:
        provider._warm_chat_role([client])  # type: ignore[list-item]


SCENARIOS: dict[str, Callable[[FleetProvider, _Swap, SimpleNamespace, _Armed], None]] = {
    "lazy-ok": _lazy(_body_ok),
    "lazy-failed": _lazy(_body_fails),
    "lazy-failed-but-loaded": _lazy(_body_fails_but_loaded),
    "lazy-body-interrupted": _lazy(_body_interrupted),
    "chat-warm": _chat_warm,
    "chat-warm-interrupted": _chat_warm_interrupted,
}


def _defects(provider: FleetProvider) -> list[str]:
    found = []
    phase = _phase(provider)
    if phase in ACTIVE_WARM_PHASES:
        found.append(f"report {phase} with no runner")
    if not _owns_a_fresh_warm(provider):
        found.append("the next request skips its warm")
    return found


def _attempt(name: str, target: int) -> tuple[int, list[str]]:
    KEPT.clear()
    provider, swap, client = _fresh()
    injector = _Injector(target)
    SCENARIOS[name](provider, swap, client, _Armed(injector))
    swap.ready.clear()
    gc.collect()
    verdict: list[list[str]] = []
    checker = threading.Thread(target=lambda: verdict.append(_defects(provider)), daemon=True)
    checker.start()
    checker.join(20)
    return injector.count, verdict[0] if verdict else ["a lock stayed held"]


def sweep(name: str) -> int:
    """Interrupt each point of scenario *name*; return the number of red points."""
    # The first traced runs of a code object miss early events, so two passes never fire.
    _attempt(name, -1)
    _attempt(name, -1)
    points, control = _attempt(name, 0)
    red = len(control) + (0 if points else 1)
    for target in range(1, points + 1):
        _, defects = _attempt(name, target)
        for defect in defects:
            print(f"RED {name} point {target}: {defect}")
        red += len(defects)
    print(f"ROW {name} points={points} red={red}")
    return red


def main() -> int:
    total = sum(sweep(name) for name in SCENARIOS)
    print(f"TOTAL red={total}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
