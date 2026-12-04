"""The canary that an engine passes before it serves embed or rerank on a model file.

An engine that requantizes at load can change vectors without a sign. Before such an engine
serves a role, its answers on fixed inputs are compared with llama.cpp on the same file.
A fail refuses the role. Nothing falls back to llama.cpp without the operator's choice.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lilbee.data.store.canary import canary_distance
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.engines import canary_serve
from lilbee.providers.fleet.engines.base import EngineAdapter, EngineName
from lilbee.providers.fleet.engines.canary_serve import Answer, CanaryUnansweredError
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.roles import RoleTarget, WorkerRole

ENGINE_CANARY_MAX_DISTANCE = 2.5e-3
"""The largest cosine distance from llama.cpp that a passing engine keeps on every canary text."""
RERANK_GAP_FLOOR = 0.02
"""Two candidates that llama.cpp scores further apart than this keep their order."""

GATED_ROLES: Mapping[str, frozenset[WorkerRole]] = {
    EngineName.OPENVINO: frozenset({WorkerRole.EMBED, WorkerRole.RERANK}),
}
"""The roles that an engine serves only after the canary passes, beside its served roles."""

_REFERENCE_TARGET = RoleTarget.CPU
_NOT_FOUND = "the model file was not found"

Asker = Callable[[EngineAdapter, WorkerRole, Path, RoleTarget], Answer]


@dataclass(frozen=True)
class CanaryVerdict:
    """The result of one comparison: whether it passed and the plain words that say why."""

    ok: bool
    detail: str


@dataclass(frozen=True)
class CanaryKey:
    """What a result holds for: the engine build, the model file, the device and the limit."""

    engine: str
    build: str
    model: str
    size: int
    mtime_ns: int
    role: WorkerRole
    target: RoleTarget
    tolerance: float


class CanaryResults:
    """The results kept for this process; an unchanged key does not run the canary again."""

    def __init__(self) -> None:
        self._kept: dict[CanaryKey, CanaryVerdict] = {}

    def get(self, key: CanaryKey) -> CanaryVerdict | None:
        return self._kept.get(key)

    def keep(self, key: CanaryKey, verdict: CanaryVerdict) -> None:
        self._kept[key] = verdict


RESULTS = CanaryResults()


def gates(name: str, role: WorkerRole) -> bool:
    """True when engine *name* serves *role* only after the canary passes."""
    return role in GATED_ROLES.get(name, frozenset())


def serves(adapter: EngineAdapter, role: WorkerRole) -> bool:
    """True when *adapter* serves *role* outright or through the canary."""
    return role in adapter.served_roles or gates(adapter.name, role)


def _usable(vector: Sequence[float]) -> bool:
    return all(math.isfinite(x) for x in vector) and any(x != 0 for x in vector)


def embed_verdict(reference: Sequence[Sequence[float]], candidate: Answer | None) -> CanaryVerdict:
    """Pass when every candidate vector sits within the limit of the reference vector."""
    if candidate is None or not candidate:
        return CanaryVerdict(False, "the engine gave no vectors")
    if len(candidate) != len(reference):
        return CanaryVerdict(False, f"the engine gave {len(candidate)} of {len(reference)} vectors")
    if any(len(a) != len(b) for a, b in zip(reference, candidate, strict=True)):
        return CanaryVerdict(False, "the engine gave vectors of another width")
    if not all(_usable(v) for v in reference):
        return CanaryVerdict(False, "llama.cpp gave a vector that cannot be compared")
    if not all(_usable(v) for v in candidate):
        return CanaryVerdict(False, "the engine gave a vector that is empty or not a number")
    worst = canary_distance(
        [list(v) for v in reference], [np.asarray(v, dtype=np.float32) for v in candidate]
    )
    verdict = f"the largest distance from llama.cpp is {worst:.2e} and the limit is "
    return CanaryVerdict(
        worst <= ENGINE_CANARY_MAX_DISTANCE, f"{verdict}{ENGINE_CANARY_MAX_DISTANCE:.2e}"
    )


def rerank_verdict(reference: Sequence[float], candidate: Sequence[float] | None) -> CanaryVerdict:
    """Pass when the candidate keeps the order of every pair that the reference separates."""
    if candidate is None:
        return CanaryVerdict(False, "the engine gave no scores")
    if len(candidate) != len(reference):
        return CanaryVerdict(False, f"the engine gave {len(candidate)} of {len(reference)} scores")
    if not all(math.isfinite(x) for x in candidate):
        return CanaryVerdict(False, "the engine gave a score that is not a number")
    swapped = sum(
        1
        for i, a in enumerate(reference)
        for j, b in enumerate(reference)
        if a - b > RERANK_GAP_FLOOR and not candidate[i] > candidate[j]
    )
    if swapped:
        return CanaryVerdict(
            False,
            f"the engine swaps {swapped} pairs of candidates that llama.cpp separates "
            f"by more than {RERANK_GAP_FLOOR}",
        )
    return CanaryVerdict(True, "the order of the candidates matches llama.cpp")


def _compare(role: WorkerRole, reference: Answer, candidate: Answer) -> CanaryVerdict:
    """One verdict for the whole answer; the first failing set names the fault."""
    if role is WorkerRole.EMBED:
        return embed_verdict(reference, candidate)
    verdicts = [rerank_verdict(r, c) for r, c in zip(reference, candidate, strict=True)]
    return next((v for v in verdicts if not v.ok), verdicts[0])


def refusal_text(name: str, role: WorkerRole, detail: str) -> str:
    """The text that refuses *role* on *name*: the reason, and the engine to choose instead."""
    refusal = f"Engine {name} is refused for {role}: {detail}."
    return f"{refusal} Choose {EngineName.LLAMA.value} for this role."


def _key(
    adapter: EngineAdapter, role: WorkerRole, model: Path, target: RoleTarget
) -> CanaryKey | None:
    """The key of one run, or ``None`` when the model file cannot be read."""
    try:
        stat = model.stat()
    except OSError:
        return None
    return CanaryKey(
        engine=adapter.name,
        build=adapter.identity(adapter.binary()),
        model=model.as_posix(),
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        role=role,
        target=target,
        tolerance=ENGINE_CANARY_MAX_DISTANCE,
    )


def check(
    adapter: EngineAdapter,
    role: WorkerRole,
    model: Path,
    target: RoleTarget,
    ask: Asker | None = None,
    results: CanaryResults | None = None,
) -> CanaryVerdict:
    """The verdict of *adapter* for *role* on *model*; an unchanged key returns the kept result.

    *ask* runs one engine on the model file and returns its answer to the canary inputs.
    The reference is llama.cpp on the CPU.
    """
    asker = canary_serve.ask if ask is None else ask
    kept_results = RESULTS if results is None else results
    try:
        key = _key(adapter, role, model, target)
    except ProviderError as exc:
        return CanaryVerdict(False, f"the engine cannot start: {exc}")
    if key is None:
        return CanaryVerdict(False, _NOT_FOUND)
    kept = kept_results.get(key)
    if kept is not None:
        return kept
    verdict = _run(asker, adapter, role, model, target)
    kept_results.keep(key, verdict)
    return verdict


def _run(
    asker: Asker, adapter: EngineAdapter, role: WorkerRole, model: Path, target: RoleTarget
) -> CanaryVerdict:
    """Ask llama.cpp, then *adapter*, and compare; an engine that does not answer fails."""
    try:
        reference = asker(LLAMA, role, model, _REFERENCE_TARGET)
    except CanaryUnansweredError as exc:
        return CanaryVerdict(False, f"llama.cpp could not answer the canary: {exc}")
    try:
        candidate = asker(adapter, role, model, target)
    except CanaryUnansweredError as exc:
        return CanaryVerdict(False, str(exc))
    return _compare(role, reference, candidate)


def require_pass(
    adapter: EngineAdapter,
    role: WorkerRole,
    model: Path,
    target: RoleTarget,
    ask: Asker | None = None,
    results: CanaryResults | None = None,
) -> None:
    """Refuse a launch of *role* on a gated engine whose canary fails; other launches pass."""
    if role in adapter.served_roles or not gates(adapter.name, role):
        return
    verdict = check(adapter, role, model, target, ask, results)
    if not verdict.ok:
        raise ProviderError(refusal_text(adapter.name, role, verdict.detail))
