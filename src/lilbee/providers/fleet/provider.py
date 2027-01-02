"""FleetProvider: the local llama-server engine for every role.

On first use it plans GPU placement and starts one llama-swap process per swap
group, each fronting that group's llama-server(s); each call routes to its role's
proxy by replica model id. Per-group processes let a reload restart only the
groups whose launches changed, so a placement or model change never unloads an
untouched group's model. There is no in-process fallback, so a missing role
surfaces a user-facing ``ProviderError``. Model management
(list/show/capabilities) reads the registry and GGUF headers directly and needs no
running server. See docs/internals/engine.md for swap tenancy.
"""

from __future__ import annotations

import contextvars
import dataclasses
import functools
import json
import logging
import re
import sys
import threading
import time
from collections.abc import Collection, Hashable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Generic, Literal, NamedTuple, NoReturn, TypeVar, overload

import httpx

from lilbee.catalog import clean_display_name
from lilbee.catalog.refs import canonical_ref
from lilbee.core.client_text import client_words, for_client, full_text, split_text
from lilbee.core.config import active_config, config_scope
from lilbee.core.config.context import (
    library_config,
    published_config_scope,
    unpinned_config,
)
from lilbee.core.config.model import published_config
from lilbee.core.health_warnings import HealthWarning
from lilbee.core.remedy import Step, remedy
from lilbee.core.settings import read_persisted
from lilbee.core.vectors import Vector
from lilbee.modelhub.registry import ModelRegistry
from lilbee.providers import engine_params
from lilbee.providers.base import (
    GENERATION_RESERVE_TOKENS,
    PROVIDER_CLOSED_MESSAGE,
    SERVER_STOPPING_MESSAGE,
    VISION_CAPABILITY,
    CountUnavailableError,
    EmbeddingModelChangedError,
    PromptTooLongError,
    ProviderError,
    ProviderErrorKind,
    byte_token_estimate,
    client_message_of,
    ocr_page_text,
    prompt_token_budget,
    reply_of,
)
from lilbee.providers.cut_pages import note_cut_page
from lilbee.providers.fleet import planning
from lilbee.providers.fleet.adapters import FLAG_MMPROJ
from lilbee.providers.fleet.binary import engine_pin, installed_llama_server
from lilbee.providers.fleet.card_scope import pinned_cards
from lilbee.providers.fleet.client import (
    ChatDeadlineError,
    DeviceRefusedError,
    LlamaServerClient,
    ModelRefusedError,
    StreamInterruptedError,
    StreamSilentError,
    is_connection_failure,
    is_load_capacity_failure,
    is_rebuildable_failure,
    is_replica_failure,
    retry_on_gateway_error,
)
from lilbee.providers.fleet.contract import (
    NO_SETTINGS,
    chat_ctx_covers,
    contract_matches,
    decoded_launches,
    vision_slots_cover,
)
from lilbee.providers.fleet.count_gate import ChatCountGate
from lilbee.providers.fleet.engines.base import EngineAdapter, RequestProfile, serves
from lilbee.providers.fleet.engines.choice import shipped_adapter
from lilbee.providers.fleet.gpu_backends.process_memory import HeldMemory
from lilbee.providers.fleet.groups import SwapGroup, group_for
from lilbee.providers.fleet.ingest_warmth import ingest_keep_warm
from lilbee.providers.fleet.launch import MEASURED_STATE_KEYS, CtxStep, InstanceLaunch
from lilbee.providers.fleet.model_memory import memory_size_text
from lilbee.providers.fleet.placement import LowFreeMemory
from lilbee.providers.fleet.readback import engine_log_of
from lilbee.providers.fleet.repeat_guard import RepeatedLineGuard
from lilbee.providers.fleet.swap_config import cold_load_timeout_s
from lilbee.providers.fleet.swap_manager import (
    EngineLifetime,
    EngineReadiness,
    PlanOrigin,
    SwapManager,
    SwapState,
    engine_readiness,
    engine_record_exists,
    ensure_engine_reaper,
    keyless_engine_recorded,
    kill_engine,
    member_models,
    reap_stale,
    recorded_states,
    release_exited_watchers,
    start_limit_s,
    stop_engine,
)
from lilbee.providers.local_servers.spec import LocalServerSpec
from lilbee.providers.model_ref import parse_model_ref
from lilbee.providers.reload_keys import FLEET_RELOAD_KEYS
from lilbee.providers.roles import (
    MODEL_FIELD_TO_ROLE,
    ChatModelAdopt,
    RoleState,
    WorkerRole,
    chat_model_kept_message,
    chat_switch_refused_message,
    configured_model_message,
)
from lilbee.providers.warm_progress import (
    ModelAdvice,
    WarmLease,
    WarmPhase,
    WarmProgress,
    WarmProgressTracker,
    is_active_warm,
)
from lilbee.providers.windowing import (
    ChatCount,
    estimated_count,
    fit_chat_window,
    shorter_window,
)
from lilbee.runtime.asyncio_loop import request_loop, run_soon
from lilbee.runtime.cancellation import (
    CancelSignal,
    TaskCancelledError,
    shared_work,
    stop_if_set,
    stop_waits_on,
)
from lilbee.runtime.daemon_call import DaemonCall, call_unless_stopped
from lilbee.runtime.engine_lock import (
    ENGINE_DIR_ENV,
    DeferringLock,
    EngineUser,
    UserLockHold,
    build_lock,
    dirs_of_other_instances,
    hold_user_lock,
    keep_warm_requested,
    kernel_arbitrates_locks,
    live_users,
    live_users_exist,
    machine_engine_dir,
    private_engine_dir,
    request_keep_warm,
    withdraw_keep_warm,
)
from lilbee.runtime.lock import WRITE_REFUSED_ERRNOS, library_not_writable

log = logging.getLogger(__name__)

# How long a shutdown or a reload waits for running requests to finish before it stops the engine.
_SHUTDOWN_WORK_WAIT_S = 45.0
# How long a reload may take to start the new servers after it stopped the old ones.
_RELOAD_START_WAIT_S = 60.0
# Longest a read, a write or a request waits on fleet work, so no thread that exit joins waits
# longer. A reload takes the drain of the old server, then the start of the new one.
_FLEET_WAIT_S = _SHUTDOWN_WORK_WAIT_S + _RELOAD_START_WAIT_S
# The eager warm asks for every role, which plans each configured one.
_ALL_ROLES = frozenset(WorkerRole)
# How long a request waits for a reload that is restarting its role's server.
_RELOAD_GAP_WAIT_S = _FLEET_WAIT_S

# Longest a thread waits for the lock on the engine holds. A holder can wait once for the
# user lock files, whose own limit is shorter.
_HOLDS_LIMIT_S = 30.0

# The thread that opens a chat request which can be stopped.
_CHAT_THREAD = "lilbee-chat-open"

# How often a reload drain looks at the shutdown latch.
_DRAIN_POLL_S = 0.25
# One instance at a time reads the memory, checks it and records its engine, so no start
# misses the engine of another. Taken after the build lock, and never held across a load.
_START_LOCK = threading.Lock()
# A chat model under this many parameters repeats itself at the engine's default penalty
# of 1.0; 1.1 is the value measured to cut that (a 1.5B and a 3.2B model gained, a 7B did not).
_SMALL_MODEL_PARAMETER_LIMIT = 3_500_000_000
_SMALL_MODEL_REPEAT_PENALTY = 1.1

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
    from contextlib import AbstractContextManager

    from lilbee.core.config.model import Config
    from lilbee.providers.base import (
        ChatMessage,
        ChatResult,
        ChatStreamItem,
        ChatToolResult,
        ClosableIterator,
    )

RELOADING_NOTICE = "A change to the engines is being applied; roles may run their previous engine."
RELOAD_FAILED_NOTICE = "The last engine reload failed; a role may still run its previous engine."
NO_ENGINE_NOTICE = "The last engine start failed; no local engine group is running."
# No-healthy-replica message for a server that stopped answering at the transport.
_NOT_RESPONDING_MESSAGE = (
    "The model server is not responding and no healthy replica is available. "
    "It may be restarting; try again in a moment."
)
# Why a process has no fleet when the shared and the private engine both have a live user.
_ENGINES_IN_USE_MESSAGE = (
    "The shared and private engines are in use by other lilbee processes, so this "
    "process has no model server. Close the other lilbee processes, or set "
    f"{ENGINE_DIR_ENV} to a separate engine directory, then try again."
)
# The same when the live users, or some of them, are instances in this process. The variable
# is no way out for those, because every instance in one process reads the same value.
_ENGINES_IN_USE_BY_INSTANCES_MESSAGE = (
    "The shared and private engines are in use by other lilbee instances in this program, "
    "so this instance has no model server. Close one of the other instances, or give this "
    "one its own data folder, then try again."
)
_ENGINES_IN_USE_BY_BOTH_MESSAGE = (
    "The shared and private engines are in use by other lilbee processes and by other "
    "lilbee instances in this program, so this instance has no model server. Close one of "
    "them, or give this instance its own data folder, then try again."
)
# Tokens held back from the served context for the model's own generation when the
# request does not cap it, plus a margin for chat-template overhead and estimate drift.
# Minimal input used to pre-load a role's upstream during warm-up (llama-swap
# starts an upstream on its first request, so warming issues one cheap call).
_WARM_PROMPT = "warm"
_WARM_MAX_TOKENS = 1
# Read size for paging chat shards into the page cache during warm; large enough
# to keep sequential reads efficient without holding much resident at once.
_PREWARM_CHUNK_BYTES = 8 * 1024 * 1024
# Shards fully paged in this boot, keyed on (path, size, mtime_ns); a fleet
# rebuild (e.g. a placement change) skips re-reading a hot cache. Module-level so
# it survives reset_services() replacing the provider instance.
_PREWARMED_SHARDS: set[tuple[str, int, int]] = set()
# Per-role client request budget: the first request covers the lazy cold load plus
# generation, so the weights-scaled cold-load budget plus the margin raises this floor.
# The embedder generates nothing, so its budget is the cold load plus the margin alone.
_REQUEST_TIMEOUT_FLOOR_S = 900.0
_REQUEST_TIMEOUT_GENERATION_MARGIN_S = 120.0
# How long a peer waits for a live builder of its config root to rebuild on a newer
# config.toml before it overflows, and how often it looks at the slot meanwhile.
_OWNER_CATCH_UP_WAIT_S = 30.0
_OWNER_CATCH_UP_POLL_S = 0.5
# Jinja chat templates flag tool support by referencing one of these names as an
# identifier inside a ``{% ... %}`` / ``{{ ... }}`` block (not free-text prose).
# The server parses tool calls natively via ``--jinja``; this probe only decides
# whether to offer tools to a given model at all.
_TOOL_TEMPLATE_PATTERN = re.compile(r"\{[%{][^}]*\b(?:tools|tool_calls|functions|function_calls)\b")
# Attempt cap for the gateway retry only when a page has no deadline (ocr_timeout=0,
# "no limit"): it backstops the retry so a replica that never comes back can't spin
# forever. A page with a deadline retries until that deadline instead (see
# _ocr_dispatch), so the count doesn't bound the common case.
_VISION_GATEWAY_RETRIES = 18
# llama.cpp's repeat penalty on every vision OCR request: it damps tokens seen in
# the last window, which stops a page looping one line to the token cap.
_VISION_REPEAT_PENALTY = 1.1
_VISION_REPEAT_LAST_N = 64
# A page that repeats one line this many times in a row has looped (a blank ruled page
# repeats one empty table row to the token cap). A short line needs more copies, because
# a real column of values repeats one.
_VISION_REPEAT_LINES = 8
_VISION_REPEAT_SHORT_LINES = 50
_VISION_REPEAT_SHORT_LINE_CHARS = 8
# How often a waiter blocked on full replicas re-polls their health: an
# unhealthy replica re-admits itself by cool-down expiry, which notifies nobody.
_DISPATCH_HEALTH_RECHECK_S = 0.5
# How often a prompt that the engine refuses as too long is cut by its size; the next
# cut leaves the smallest prompt.
_LENGTH_CUTS = 3
_T = TypeVar("_T")
_Item = TypeVar("_Item")
# The replicas that answered inside a lazy warm owner's scope; None outside one.
_answered_replicas: contextvars.ContextVar[list[LlamaServerClient] | None] = contextvars.ContextVar(
    "lilbee_answered_replicas", default=None
)


def installed_model_refs() -> list[str]:
    """The refs of the installed models, sorted; reads the registry and builds no engine."""
    from lilbee.app.services import get_services

    return sorted(m.ref for m in get_services().registry.list_installed())


def _read_logging_errors(read: Callable[[], None], role: WorkerRole) -> None:
    """Run a memory report *read*; log an error, which no caller waits to see."""
    try:
        read()
    except Exception as exc:
        log.warning("The %s memory report could not be read: %s", role.value, exc)
        log.debug("Memory report read failure detail.", exc_info=True)


def _note_answered(client: LlamaServerClient) -> None:
    """Record that *client* answered, for the lazy warm owner that this call runs under."""
    answered = _answered_replicas.get()
    if answered is not None:
        answered.append(client)


class _LazyWarmScope:
    """The ``with`` scope of a request-triggered chat load; see ``_lazy_warm_scope``."""

    def __init__(self, provider: FleetProvider) -> None:
        self._provider = provider
        self._lease = WarmLease()
        self._answered: list[LlamaServerClient] = []
        self._token: contextvars.Token[list[LlamaServerClient] | None] | None = None

    def __enter__(self) -> None:
        try:
            if self._provider._claim_lazy_warm(self._lease):
                self._token = _answered_replicas.set(self._answered)
        except BaseException:
            self._end()
            raise

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: object
    ) -> None:
        try:
            stopped = exc is not None and self._provider._request_stopped(exc)
            if self._lease.held and not stopped:
                self._provider._settle_lazy_warm(exc, self._answered)
        finally:
            self._end()

    def _end(self) -> None:
        """Reset the replica list and release the lease, whichever ran."""
        try:
            if self._token is not None:
                _answered_replicas.reset(self._token)
        finally:
            self._lease.release()


def _prewarm_key(shard: Path) -> tuple[str, int, int]:
    """The prewarm identity of *shard*: same path, size, and mtime -> same pages."""
    stat = shard.stat()
    return (str(shard), stat.st_size, stat.st_mtime_ns)


def _request_timeout_s(launch: InstanceLaunch) -> float:
    """Per-client request budget: the role's cold load plus margin, floored when it generates."""
    budget = (
        cold_load_timeout_s(launch.weights_bytes, launch.role, launch.read_bytes_per_s)
        + _REQUEST_TIMEOUT_GENERATION_MARGIN_S
    )
    if launch.role is WorkerRole.EMBED:
        return budget
    return max(_REQUEST_TIMEOUT_FLOOR_S, budget)


def _launches_by_group(
    plan: planning.FleetPlan,
) -> dict[SwapGroup, tuple[InstanceLaunch, ...]]:
    """Group a plan's launches by swap group, replica order preserved within each group.

    Co-tenant roles land in one group, so llama-swap evicts between them rather
    than holding both resident.
    """
    grouped: dict[SwapGroup, list[InstanceLaunch]] = {}
    for launch in plan.launches:
        grouped.setdefault(group_for(launch.role, plan.co_tenants), []).append(launch)
    return {group: tuple(group_launches) for group, group_launches in grouped.items()}


def _sum_held(first: HeldMemory | None, second: HeldMemory | None) -> HeldMemory | None:
    """The readings of two replicas of one role added per card.

    A replica without a reading makes the total unknown: a sum that leaves out a running
    replica reads as the whole hold, which it is not.
    """
    if first is None or second is None:
        return None
    cards = dict(first.bytes_by_pci)
    for address, used in second.bytes_by_pci.items():
        cards[address] = cards.get(address, 0) + used
    return HeldMemory(cards)


def _by_role(launches: list[InstanceLaunch]) -> dict[WorkerRole, list[InstanceLaunch]]:
    """Split one group's launches per role, replica order preserved."""
    grouped: dict[WorkerRole, list[InstanceLaunch]] = {}
    for launch in launches:
        grouped.setdefault(launch.role, []).append(launch)
    return grouped


def _least_in_flight(clients: Sequence[LlamaServerClient]) -> LlamaServerClient:
    """Pick the healthy client with the fewest in-flight requests.

    Falls back to the full pool when every client is marked unhealthy, so a
    fully-dead pool still gets a call (which surfaces the error and lets a
    recovered replica mark itself healthy again).
    """
    healthy = [client for client in clients if client.healthy]
    return min(healthy or clients, key=lambda c: c.in_flight)


class _DirUse:
    """One user's count on an engine dir's hold; see ``FleetProvider._use_dir``.

    Ending a use twice ends it once, so a client that goes idle and then closes
    gives its count back once.
    """

    def __init__(self, owner: FleetProvider, engine_dir: Path) -> None:
        self.engine_dir = engine_dir
        self.live = True
        self._owner = owner

    def end(self) -> None:
        self._owner._end_use(self)


@dataclasses.dataclass(frozen=True)
class _LivePool(Generic[_Item]):
    """A role's replicas, read fresh at each pick under the lock that retires them.

    *read* returns the live members (the caller holds *lock*); *wait* blocks while
    the role has no members, or raises when it will get none. A pick and its
    reservation are one critical section, so concurrent pickers spread out.
    """

    lock: AbstractContextManager[object]
    read: Callable[[], Sequence[_Item]]
    wait: Callable[[], object]

    def pick(self, choose: Callable[[Sequence[_Item]], _T]) -> _T:
        """Run *choose* on the live members; a client it reserves is never closed under it."""
        while True:
            self.wait()
            with self.lock:
                live = self.read()
                if live:
                    return choose(live)


class _HeldInOrder:
    """Two locks as one context manager: taken first to second, given back in reverse.

    Each ``with`` takes them again, so one instance serves every pick of a pool.
    """

    def __init__(
        self, first: AbstractContextManager[object], second: AbstractContextManager[object]
    ) -> None:
        self._first = first
        self._second = second

    def __enter__(self) -> None:
        self._first.__enter__()
        self._second.__enter__()

    def __exit__(self, *exc: object) -> None:
        self._second.__exit__(None, None, None)
        self._first.__exit__(None, None, None)


class _ChatHold:
    """A request's hold of the chat switch lock for *wanted*; no model holds nothing.

    Release is idempotent, so the first pick and the request's own exit can both end it.
    """

    def __init__(self, wanted: str | None, lock: threading.RLock) -> None:
        self.wanted = wanted
        self._lock = lock
        self._held = wanted is not None

    def release(self) -> None:
        if self._held:
            self._held = False
            self._lock.release()


@dataclasses.dataclass(frozen=True, eq=False)
class _ChatTrial:
    """A chat model that a request asked for and the config does not name yet.

    Two trials are equal only when they are one object, so a later trial of the
    same model is another trial.
    """

    model: str


@dataclasses.dataclass(frozen=True, eq=False)
class _PlanBase:
    """The Config a fleet thread plans from: a library call's own, or None for the published one."""

    library: Config | None


# Bound for a fleet step and, by the context copy, for each thread the step starts. Fleet
# work that such a thread starts later plans from this base, never from the Config that
# the step bound.
_plan_base: contextvars.ContextVar[_PlanBase | None] = contextvars.ContextVar(
    "lilbee_fleet_plan_base", default=None
)


@dataclasses.dataclass(frozen=True)
class _KeptChat:
    """The chat model that stays served because the config's chat model did not load."""

    model: str
    notice: str


@dataclasses.dataclass
class _SwitchOutcome:
    """What a chat model switch leaves for a chat model write that lands during it."""

    # Set when the running switch ends; None when none runs.
    ended: threading.Event | None = None
    # Planned in place of a config's chat model that did not load. A chat model write empties it.
    kept: _KeptChat | None = None


@contextmanager
def _plan_scope(chat_model: str | None) -> Iterator[None]:
    """Bind the Config one fleet step plans, with *chat_model* in place of its own when given.

    The Config is a library call's own, else the published one.
    """
    base = _plan_base.get() or _PlanBase(library_config())
    token = _plan_base.set(base)
    config = base.library
    if chat_model is not None:
        config = (published_config() if config is None else config).model_copy()
        config.chat_model = chat_model
    scope = published_config_scope() if config is None else config_scope(config)
    try:
        with scope:
            yield
    finally:
        _plan_base.reset(token)


def _adopt_in_place(ref: str, still_wanted: Callable[[], bool]) -> bool:
    """Name *ref* as the chat model on the active config when *still_wanted* answers true."""
    if not still_wanted():
        return False
    active_config().chat_model = ref
    return True


@dataclasses.dataclass(frozen=True)
class _HeldPool(_LivePool[_Item]):
    """A live pool whose pick ends the request's hold of the chat switch lock."""

    hold: _ChatHold

    def pick(self, choose: Callable[[Sequence[_Item]], _T]) -> _T:
        """Run *choose* on the live members, then end the hold, also on a failed pick."""
        try:
            return super().pick(choose)
        finally:
            self.hold.release()


def _reserve_least_busy(clients: Sequence[LlamaServerClient]) -> LlamaServerClient:
    """Reserve a slot on the least-loaded healthy client; the caller releases it."""
    client = _least_in_flight(clients)
    client.reserve()
    return client


def _wait_for_failover(wait: Callable[[], object], cause: Exception) -> None:
    """Run a failover pick's *wait*; a no-server error there surfaces the failover's *cause*."""
    try:
        wait()
    except ProviderError:
        _raise_no_healthy_replica(cause)


def _reserve_other_than(
    clients: Sequence[LlamaServerClient], failed: LlamaServerClient
) -> LlamaServerClient | None:
    """Reserve the least-loaded client other than *failed*, or None when no other is left."""
    others = [client for client in clients if client is not failed]
    return _reserve_least_busy(others) if others else None


def _launch_moves(old: tuple[InstanceLaunch, ...], new: tuple[InstanceLaunch, ...]) -> list[str]:
    """The ``to_state`` launch-plan fields that differ, as ``field before -> after``.

    A measured field is recorded, not planned, so a new reading moves no launch.
    """
    if len(old) != len(new):
        return [f"replicas {len(old)} -> {len(new)}"]
    moves: list[str] = []
    for before, after in zip(old, new, strict=True):
        after_plan = after.to_state()
        moves.extend(
            f"{name} {value!r} -> {after_plan[name]!r}"
            for name, value in before.to_state().items()
            if name not in MEASURED_STATE_KEYS and value != after_plan[name]
        )
    return moves


def _launch_changes(old: tuple[InstanceLaunch, ...], new: tuple[InstanceLaunch, ...]) -> str:
    """The restart log text for a group: its moved plan fields, or that none moved."""
    return ", ".join(_launch_moves(old, new)) or "no launch field moved"


def _healthy_states(engine_dir: Path, *, in_use: bool = False) -> dict[SwapGroup, SwapState]:
    """One probe pass over *engine_dir*: the recorded group states that are bindable.

    A group's newest record that answers is its engine; a newer record of a dead
    engine never hides an older live one.

    The ladder's single view of a dir. Bind eligibility and the replaceability
    check both read this snapshot, so they cannot disagree about an engine that
    died between them, and one wedged proxy port is paid for once per ladder
    pass rather than once per decision -- all of it under the build lock, which
    every other lilbee start is waiting on. An answering engine that never
    loaded is not bindable, unless *in_use*: a live user holds it, and a user
    that never asked for a load leaves no proof of one.
    """
    found: dict[SwapGroup, SwapState] = {}
    now = time.time()
    for group in SwapGroup:
        for state in recorded_states(engine_dir, group):
            readiness = engine_readiness(state, now=now)
            if readiness is None:
                continue
            if in_use or readiness is not EngineReadiness.FAILED:
                found[group] = state
            break
    return found


class _SlotOwed(NamedTuple):
    """A ladder pass found the slot's builder owes config.toml a rebuild; *states* is the slot."""

    states: dict[SwapGroup, SwapState]


def _reload_view(values: Mapping[str, object], held: frozenset[str]) -> str:
    """The fleet reload keys in *values*, a key in *held* at the value this process runs on.

    Only the keys whose change makes the fleet owner rebuild count, so a write of any
    other key never makes a fleet look older than the file.
    """
    current = active_config()
    picked = {
        key: getattr(current, key) if key in held and value != getattr(current, key) else value
        for key, value in values.items()
        if key in FLEET_RELOAD_KEYS
    }
    return json.dumps(picked, sort_keys=True, default=str)


def _plan_origin(followed: frozenset[str]) -> PlanOrigin:
    """The origin a fleet this process plans now is stamped with; *followed* is its builder's.

    The file view is config.toml's, as every version records it. The planned view holds
    the value this process runs on for each reload key it does not follow (a flag, or
    a start value it holds). A torn or unreadable file gives no view.
    """
    _stamp, values = read_persisted(active_config().data_root)
    if values is None:
        return PlanOrigin(str(active_config().data_root), None)
    return PlanOrigin(
        str(active_config().data_root),
        _reload_view(values, frozenset()),
        _reload_view(values, FLEET_RELOAD_KEYS - followed),
        followed,
    )


def _file_origin() -> PlanOrigin:
    """The origin a fleet planned on config.toml as it is now would carry."""
    _stamp, values = read_persisted(active_config().data_root)
    view = None if values is None else _reload_view(values, frozenset())
    return PlanOrigin(str(active_config().data_root), view)


def _owner_owes_the_file(states: dict[SwapGroup, SwapState]) -> bool:
    """True when a fleet of this config root differs from config.toml on a key its builder takes.

    Its builder takes the write and rebuilds soon, so a peer on the new value waits for
    that rather than load a second fleet beside it. A key the builder holds never moves
    its fleet, so a change of it gives no wait.
    """
    now = _file_origin()
    if now.fleet_view is None:
        return False
    return any(
        state.origin is not None
        and state.origin.config_root == now.config_root
        and state.origin.fleet_view is not None
        and _differs_on_a_followed_key(state.origin, now.fleet_view)
        for state in states.values()
    )


def _differs_on_a_followed_key(origin: PlanOrigin, file_view: str) -> bool:
    """Whether *origin* differs from *file_view* on a key its builder takes.

    A stamp with a planned view and a followed list compares those keys, and a key set on
    one side only differs. A stamp of an older version has neither: it compares its whole
    file view, as that version does.
    """
    if origin.planned_view is None or origin.followed is None:
        return origin.fleet_view != file_view
    planned = json.loads(origin.planned_view)
    file_values = json.loads(file_view)
    return any(
        (key in planned, planned.get(key)) != (key in file_values, file_values.get(key))
        for key in origin.followed
    )


def _planned_on_the_file_now(states: dict[SwapGroup, SwapState]) -> bool:
    """True when a fleet of this config root was planned on config.toml as it is now.

    A stamp of an older version has no planned view, so its file view stands in for it.
    """
    now = _file_origin()
    return now.fleet_view is not None and any(
        state.origin is not None
        and state.origin.config_root == now.config_root
        and (state.origin.planned_view or state.origin.fleet_view) == now.fleet_view
        for state in states.values()
    )


def _held_write_message(writes: Mapping[str, object]) -> str:
    """The error of a one-off command whose held settings config.toml changed during its run."""
    changed = ", ".join(f"{key} to {value}" for key, value in writes.items())
    return f"config.toml changed {changed} while this command ran. Run the command again."


def _await_slot_change(
    engine_dir: Path,
    before: dict[SwapGroup, SwapState],
    deadline: float,
    own: UserLockHold | None,
) -> None:
    """Wait, holding no lock, until *engine_dir*'s fleet changes or loses its users.

    *own* is the caller's hold, which is no user to wait for. The wait ends at
    *deadline* (a ``time.monotonic`` value) at the latest.
    """
    while time.monotonic() < deadline:
        time.sleep(_OWNER_CATCH_UP_POLL_S)
        if not live_users_exist(engine_dir, own=own):
            return
        if _healthy_states(engine_dir, in_use=True) != before:
            return


class _PeerLoads(NamedTuple):
    """What the engines of other instances have not loaded, and how long a load can take."""

    unloaded: list[InstanceLaunch]
    limit_s: float
    """The longest start limit of the engines with a model in *unloaded*; 0 with none."""
    loading: bool
    """Whether one of them loads a model now."""


def _peer_loads(engine_dirs: Iterable[Path]) -> _PeerLoads:
    """Read the running engines of *engine_dirs* once each."""
    unloaded: list[InstanceLaunch] = []
    limit_s = 0.0
    loading = False
    for engine_dir in engine_dirs:
        for state in _healthy_states(engine_dir, in_use=True).values():
            models = member_models(state)
            launches = decoded_launches(state) or []
            waiting = [launch for launch in launches if launch.model_id not in models.ready]
            if waiting:
                unloaded += waiting
                limit_s = max(limit_s, start_limit_s(state))
            loading = loading or bool(models.starting)
    return _PeerLoads(unloaded, limit_s, loading)


class _PeerLoadingError(Exception):
    """A start does not fit by a memory reading during which another instance loads a model.

    The memory of such a model is partly taken already, so the check counts it twice.
    """

    def __init__(self, short: planning.RoomShortfall, limit_s: float) -> None:
        super().__init__(_no_room_message(short))
        self.limit_s = limit_s


def _model_advice(cause: BaseException | None) -> ModelAdvice | None:
    """What a change of model can do about a load that *cause* ended."""
    # A warm can end on any exception; only a provider's error names its kind.
    if isinstance(cause, ModelRefusedError):
        return ModelAdvice.PICK
    if isinstance(cause, ProviderError) and cause.kind is ProviderErrorKind.CAPACITY:
        return ModelAdvice.SMALLER
    return None


def _warm_failure(exc: BaseException) -> ProviderError:
    """*exc* as a new error that holds no traceback and keeps what the advice reads."""
    # A warm can end on any exception; only a provider's error names its kind.
    kind = exc.kind if isinstance(exc, ProviderError) else ProviderErrorKind.UNKNOWN
    error = ModelRefusedError if isinstance(exc, ModelRefusedError) else ProviderError
    return error(str(exc), kind=kind, public_message=client_message_of(exc))


def _no_room_message(short: planning.RoomShortfall) -> str:
    """The refusal of a model setup that does not fit beside another instance's engine."""
    return (
        f"This model setup needs {memory_size_text(short.needed)} of memory beside the engine "
        f"of another lilbee instance in this program, and {memory_size_text(short.free)} is "
        "free. Close the other instance, or use the same models in both, then try again."
    )


def _bindable_group(
    state: SwapState, pin: str, demand: _EngineDemand
) -> tuple[SwapState, list[InstanceLaunch], set[tuple[WorkerRole, str]]] | None:
    """*state*'s launches and the wanted pairs it covers, or ``None``.

    ``None`` for every reason an already-healthy group is not bindable by us:
    a foreign pin, other settings, an undecodable contract, or serving nothing
    we want.
    """
    if not contract_matches(state, (), pin, demand.settings):
        return None
    launches = decoded_launches(state)
    if launches is None:
        return None
    pairs = {(launch.role, launch.model) for launch in launches} & demand.pairs
    return (state, launches, pairs) if pairs else None


class _Candidate(NamedTuple):
    """A live group this process can bind: its record, launches and the demanded pairs it serves."""

    group: SwapGroup
    state: SwapState
    launches: list[InstanceLaunch]
    pairs: set[tuple[WorkerRole, str]]


class _PlannedFleet(NamedTuple):
    """A plan with the origin it is stamped with and the engines it was sized for."""

    plan: planning.FleetPlan
    origin: PlanOrigin
    engines: Mapping[WorkerRole, EngineAdapter]
    peers: _PeerLoads
    """The engines of the other instances, read before the memory."""
    reading: planning.PlanReading
    """The devices and the free memory that the plan was sized for."""


def _live_cover(
    states: dict[SwapGroup, SwapState], pin: str, demand: _EngineDemand
) -> tuple[list[_Candidate], set[tuple[WorkerRole, str]]] | None:
    """The bindable live groups and the demanded pairs they cover; ``None`` when one is too small.

    A live chat window or vision slot count below the demand makes the group unusable.
    """
    candidates: list[_Candidate] = []
    covered: set[tuple[WorkerRole, str]] = set()
    for group, state in states.items():
        found = _bindable_group(state, pin, demand)
        if found is None:
            continue
        bindable, launches, pairs = found
        if not chat_ctx_covers(launches, demand.chat_ctx) or not vision_slots_cover(
            launches, demand.vision_slots
        ):
            return None
        candidates.append(_Candidate(group, bindable, launches, pairs))
        covered |= pairs
    return candidates, covered


def _serves_a_role_of(states: dict[SwapGroup, SwapState], roles: Collection[WorkerRole]) -> bool:
    """Whether any live group in *states* serves one of *roles*, whatever its model."""
    return any(
        launch.role in roles
        for state in states.values()
        for launch in decoded_launches(state) or ()
    )


def _adopted_engines(
    launches: Iterable[InstanceLaunch],
    book: Callable[[], Mapping[WorkerRole, EngineAdapter]],
) -> dict[WorkerRole, EngineAdapter]:
    """The engine of each launch's role, from its record.

    *book* is read once, and only when a record names no engine.
    """
    launches = list(launches)
    engines = {
        launch.role: engine
        for launch in launches
        if (engine := shipped_adapter(launch.engine)) is not None
    }
    unrecorded = {launch.role for launch in launches} - engines.keys()
    if unrecorded:
        engines.update({role: e for role, e in book().items() if role in unrecorded})
    return engines


def _log_adopted_launches(
    candidates: list[_Candidate],
    book: Callable[[], Mapping[WorkerRole, EngineAdapter]],
) -> None:
    """Name the engine every bound instance now runs on, and the pid that owns it."""
    for candidate in candidates:
        planning.log_role_launches(
            candidate.launches,
            engines=_adopted_engines(candidate.launches, book),
            owner_pid=candidate.state.pid,
        )


class _PrimedStream(Iterator["ChatStreamItem"]):
    """A stream re-fronted with its eagerly-pulled first frame.

    close() always reaches the source stream, even before any iteration, so a
    caller that truncates immediately still releases the fleet's in-flight
    request slot (an unstarted chaining generator would silently drop it).
    """

    def __init__(self, first: ChatStreamItem, source: ClosableIterator[ChatStreamItem]) -> None:
        self._first: list[ChatStreamItem] = [first]
        self._source = source

    def __next__(self) -> ChatStreamItem:
        if self._first:
            return self._first.pop()
        return next(self._source)

    def close(self) -> None:
        self._source.close()


def _primed_stream(items: ClosableIterator[ChatStreamItem]) -> ClosableIterator[ChatStreamItem]:
    """Pull the first frame of *items* now, so a dead engine raises to the caller.

    The stream connects lazily on first iteration; without priming, a proxy
    that died raises only inside the consumer's loop, past any rediscovery.
    """
    try:
        first = next(items)
    except StopIteration:
        return items  # already exhausted; still closable
    return _PrimedStream(first, items)


class _ReservedStream:
    """A stream that holds its client's reservation until it ends, fails or closes."""

    def __init__(self, client: LlamaServerClient, source: ClosableIterator[ChatStreamItem]) -> None:
        self._client = client
        self._source = source
        self._loop = request_loop.get()
        self._held = True

    def __iter__(self) -> _ReservedStream:
        return self

    def __next__(self) -> ChatStreamItem:
        try:
            return next(self._source)
        except BaseException as exc:
            self.close()
            _raise_if_restarted(self._client, exc)
            raise

    def close(self) -> None:
        try:
            self._source.close()
        finally:
            if self._held:
                self._held = False
                self._client.release()

    def __del__(self) -> None:
        if self._held:
            self._held = False
            run_soon(self._loop, self._client.release)


def _stream_reserved(
    pool: _LivePool[LlamaServerClient],
    open_stream: Callable[[LlamaServerClient], ClosableIterator[ChatStreamItem]],
) -> ClosableIterator[ChatStreamItem]:
    """Open a stream on the least-busy client; its reservation lasts until the stream ends."""
    client = pool.pick(_reserve_least_busy)
    try:
        stream = _ReservedStream(client, _primed_stream(open_stream(client)))
    except BaseException as exc:
        client.release()
        if isinstance(exc, DeviceRefusedError):
            return _stream_on_other_replica(pool, client, open_stream, exc)
        _raise_if_restarted(client, exc)
        raise
    _note_answered(client)
    return stream


def _stream_on_other_replica(
    pool: _LivePool[LlamaServerClient],
    failed: LlamaServerClient,
    open_stream: Callable[[LlamaServerClient], ClosableIterator[ChatStreamItem]],
    cause: Exception,
) -> ClosableIterator[ChatStreamItem]:
    """Open the stream on a replica other than *failed*, which the device check refused.

    The refusal comes before any byte is sent, so the sibling takes the whole request.
    With no other replica, the refusal surfaces.
    """
    failover = dataclasses.replace(pool, wait=lambda: _wait_for_failover(pool.wait, cause))
    retry = failover.pick(lambda clients: _reserve_other_than(clients, failed))
    if retry is None:
        _raise_no_healthy_replica(cause)
    try:
        stream = _ReservedStream(retry, _primed_stream(open_stream(retry)))
    except BaseException:
        retry.release()
        raise
    _note_answered(retry)
    return stream


def _call_reserved(
    pool: _LivePool[LlamaServerClient], call: Callable[[LlamaServerClient], _T]
) -> _T:
    """Run *call* on the least-busy client, holding its reservation for the whole call.

    A replica whose device check refuses the request hands it to a sibling through
    the same retry as a dead replica, after the refused replica gives its slot back.
    """
    client = pool.pick(_reserve_least_busy)
    try:
        result = call(client)
    except DeviceRefusedError as exc:
        refusal = exc
    except Exception as exc:
        _raise_if_restarted(client, exc)
        raise
    else:
        _note_answered(client)
        return result
    finally:
        client.release()
    return _retry_on_other_replica(pool, client, call, refusal)


def _call_with_failover(
    pool: _LivePool[LlamaServerClient],
    call: Callable[[LlamaServerClient], _T],
) -> _T:
    """Run *call* on the least-busy healthy client, retrying once on another replica.

    The client is reserved at selection so concurrent ingest threads spread
    across replicas. A connection-level failure marks the client unhealthy and
    retries once on a different replica; with no other replica the failure
    surfaces. The reservation is released once the call resolves.
    """
    client = pool.pick(_reserve_least_busy)
    try:
        result = call(client)
    except Exception as exc:
        if not is_replica_failure(exc):
            raise
        client.mark_unhealthy()
        return _retry_on_other_replica(pool, client, call, exc)
    else:
        client.mark_healthy()
        return result
    finally:
        client.release()


def _retry_on_other_replica(
    pool: _LivePool[LlamaServerClient],
    failed: LlamaServerClient,
    call: Callable[[LlamaServerClient], _T],
    cause: Exception,
) -> _T:
    """Retry *call* once on a replica other than *failed*, marking its health."""
    failover = dataclasses.replace(pool, wait=lambda: _wait_for_failover(pool.wait, cause))
    retry = failover.pick(lambda clients: _reserve_other_than(clients, failed))
    if retry is None:
        _raise_no_healthy_replica(cause)
    try:
        retry_result = call(retry)
    except Exception as retry_exc:
        if is_replica_failure(retry_exc):
            retry.mark_unhealthy()
            _raise_no_healthy_replica(retry_exc)
        raise
    else:
        retry.mark_healthy()
        _note_answered(retry)
        return retry_result
    finally:
        retry.release()


def _chat_model_file(role: WorkerRole, launch: InstanceLaunch) -> Path | None:
    """The model file of a chat *launch*, or None for another role or an unresolved model."""
    if role is not WorkerRole.CHAT:
        return None
    from lilbee.providers.engine_params import resolve_model_path

    try:
        return resolve_model_path(launch.model)
    except ProviderError:
        return None


class _ModelFileHeader:
    """The header values of a chat model file, kept from the first read that has them.

    The first read may install the metadata reader. A later one, made for a request,
    uses only what is here.
    """

    def __init__(self, model_file: Path | None) -> None:
        self._model_file = model_file
        self._values = self._read(install=True)

    def __call__(self) -> dict[str, str] | None:
        if self._values is None:
            self._values = self._read(install=False)
        return self._values

    def _read(self, *, install: bool) -> dict[str, str] | None:
        from lilbee.providers.gguf_meta import read_gguf_metadata, starts_with_gguf_magic

        if self._model_file is None or not starts_with_gguf_magic(self._model_file):
            return None
        return read_gguf_metadata(self._model_file, install=install)


def _file_sampling_of(profile: RequestProfile, header: _ModelFileHeader) -> dict[str, float | int]:
    """The model file's sampling values, for a chat engine that does not apply them itself."""
    if profile.applies_file_sampling:
        return {}
    from lilbee.providers.gguf_meta import file_sampling_options

    return file_sampling_options(header())


def _default_options_of(header: _ModelFileHeader) -> dict[str, float]:
    """The options a user chat request gets from a small model file that sets no penalty itself.

    A file that is not a GGUF, or that has no readable parameter count, gets none.
    """
    meta = header()
    if meta is None or "sampling_repeat_penalty" in meta:
        return {}
    count = meta.get("parameter_count")
    if count is None or int(count) >= _SMALL_MODEL_PARAMETER_LIMIT:
        return {}
    return {"repeat_penalty": _SMALL_MODEL_REPEAT_PENALTY}


def _output_log_of(engine: EngineAdapter, launch: InstanceLaunch, swap_log: Path) -> Path:
    """The file with *launch*'s engine output: its own log, else the group's llama-swap log.

    The caller passes the engine of the role's first launch for every replica,
    because one role runs one engine.
    """
    return engine_log_of(engine, launch, swap_log.parent) or swap_log


def _fleet_wait_error(*, stopped: str | None) -> ProviderError:
    """The error for a caller whose wait on the fleet work ended before the work.

    *stopped* is the sentence of the stop that ended the wait; None means the wait
    reached ``_FLEET_WAIT_S``.
    """
    message = stopped or f"The engines are still starting after {_FLEET_WAIT_S:.0f} s."
    return ProviderError(message, kind=ProviderErrorKind.STARTING, public_message=stopped)


def _raise_no_healthy_replica(cause: Exception) -> NoReturn:
    """Raise the user-facing error for a call with no healthy replica left to retry on.

    A ``ProviderError`` cause is the client's own plain line for an engine that
    died (model name, cause, engine log), so it surfaces unchanged. A stream that
    went silent after its headers keeps its own line, which names the wait. Any
    other transport error has no such line and reads as an unresponsive server.
    """
    if isinstance(cause, ProviderError):
        raise cause
    message = str(cause) if isinstance(cause, StreamSilentError) else _NOT_RESPONDING_MESSAGE
    raise ProviderError(
        message, kind=ProviderErrorKind.CONNECTION, public_message=message
    ) from cause


def _restart_message(role: WorkerRole) -> str:
    """User-facing reason a request ended because *role*'s stuck server was restarted."""
    return (
        f"The {role.value} model server stopped answering and was restarted. "
        "Send your request again."
    )


def _reload_message(role: WorkerRole) -> str:
    """User-facing reason a request ended because a settings change reloaded *role*'s model."""
    return (
        f"The {role.value} model is reloading after a settings change, so this request "
        "was cut. Send your request again."
    )


def _switch_cut_message(role: WorkerRole) -> str:
    """User-facing reason a request ended because a chat model switch restarted *role*'s server."""
    return (
        f"The {role.value} model server restarted for a chat model switch, so this request "
        "was cut. Send your request again."
    )


def _cut_message(role: WorkerRole, *, stuck: bool, replanned: bool, switching: bool) -> str | None:
    """The error line for a request that the stop of *role*'s server breaks.

    A server that stopped answering names the restart, and a server that a new plan
    replaces names the chat model switch while one runs, else the reload. A dead
    server that is only rebuilt gets no line: its requests keep their own error.
    """
    if stuck:
        return _restart_message(role)
    if not replanned:
        return None
    return _switch_cut_message(role) if switching else _reload_message(role)


class _EngineRestartedError(ProviderError):
    """A request ended because the fleet restarted its server, which is named in the message.

    A request with no answer yet takes one retry on the new server; a stream that has
    sent frames is not retried.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, kind=ProviderErrorKind.CONNECTION, public_message=message)


def _raise_if_restarted(client: LlamaServerClient, exc: BaseException) -> None:
    """Raise the restart error when *exc* broke a request on *client*'s restarted server."""
    message = client.restart_message
    if message is None or not isinstance(exc, Exception):
        return
    if isinstance(exc, StreamInterruptedError) or is_connection_failure(exc):
        raise _EngineRestartedError(message) from exc


def _request_of(err: BaseException) -> httpx.Request | None:
    """The request that *err*, or the HTTP error behind it, failed on; None if unnamed."""
    cause: BaseException | None = err
    # isinstance: a ProviderError keeps the HTTP error it reports as its cause.
    while cause is not None and not isinstance(cause, httpx.HTTPError):
        cause = cause.__cause__
    if cause is None:
        return None
    try:
        return cause.request
    except RuntimeError:
        return None


def _final_attempt(call: Callable[[], _T]) -> _T:
    """Run *call* as the last attempt: a connection failure becomes the no-healthy-replica error."""
    try:
        return call()
    except Exception as exc:
        if is_connection_failure(exc):
            _raise_no_healthy_replica(exc)
        raise


def _peer_launches(
    by_group: Mapping[SwapGroup, Sequence[InstanceLaunch]], group: SwapGroup
) -> list[InstanceLaunch]:
    """The launches of every group but *group*: they load beside it, each in its own router."""
    return [
        launch for other, launches in by_group.items() if other is not group for launch in launches
    ]


def _role_device_sets(
    launches: Iterable[InstanceLaunch],
) -> dict[WorkerRole, frozenset[str]]:
    """Backend-qualified device tokens each role's launches pin, by role.

    A role's set is the union across its replicas. Roles whose launches carry
    no visibility env (Metal, or an unpinned backend) are absent: without
    pinning there is no proof of sharing, so they keep the concurrent warm.
    """
    sets: dict[WorkerRole, set[str]] = {}
    for launch in launches:
        cards = pinned_cards(launch.env_overrides)
        if cards:
            sets.setdefault(launch.role, set()).update(card.token for card in cards)
    return {role: frozenset(tokens) for role, tokens in sets.items()}


def _warm_chains(
    warm_roles: list[WorkerRole], device_sets: dict[WorkerRole, frozenset[str]]
) -> list[list[WorkerRole]]:
    """Group *warm_roles* into chains warmed sequentially; chains run in parallel.

    Roles with overlapping device sets land in one chain, merged transitively.
    Within a chain chat goes last: it sizes its KV against the headroom the
    settled residents leave, so it must not race their loads. A role with no
    device set shares nothing provable and gets its own chain.
    """
    chains: list[tuple[set[str], list[WorkerRole]]] = []
    ordered = sorted(warm_roles, key=lambda r: (r is WorkerRole.CHAT, list(WorkerRole).index(r)))
    for role in ordered:
        tokens = device_sets.get(role)
        if not tokens:
            chains.append((set(), [role]))
            continue
        merged_tokens, merged_roles = set(tokens), [role]
        kept: list[tuple[set[str], list[WorkerRole]]] = []
        for chain_tokens, chain_roles in chains:
            if chain_tokens & merged_tokens:
                merged_tokens |= chain_tokens
                merged_roles = chain_roles + merged_roles
            else:
                kept.append((chain_tokens, chain_roles))
        kept.append((merged_tokens, merged_roles))
        chains = kept
    return [roles for _tokens, roles in chains]


def _warm_role(role: WorkerRole, client: LlamaServerClient) -> None:
    """Load *role*'s upstream behind llama-swap.

    Vision is skipped (its load is heavy and it warms on the first OCR). A client
    that has not read its device yet loads through its device gate, which reads the
    device after the load.
    """
    if role is WorkerRole.VISION:
        return
    if client.needs_device_check:
        client.ensure_device()
    else:
        load_role(role, client)


def load_role(role: WorkerRole, client: LlamaServerClient) -> None:
    """Send the cheapest request that loads *role*'s upstream behind llama-swap.

    Chat, embed, and rerank each issue a minimal call to trigger the upstream start.
    Each warm ends when its client closes, so a shutdown never waits out a load.
    A failed load raises the reason the engine reports for it, when it reports one.
    """
    try:
        if role is WorkerRole.CHAT:
            client.chat_abortable(
                [{"role": "user", "content": _WARM_PROMPT}],
                options={"max_tokens": _WARM_MAX_TOKENS},
            )
        elif role is WorkerRole.EMBED:
            client.warm_embed(_WARM_PROMPT)
        else:
            client.warm_rerank(_WARM_PROMPT, _WARM_PROMPT)
    except ProviderError as exc:
        client.explain_load_failure(exc)
        raise


def _tell_listeners(listeners: tuple[Callable[[WorkerRole], None], ...], role: WorkerRole) -> None:
    """Call each of *listeners* with *role*; a listener that raises is logged and skipped.

    One bad listener must not mute the others or stop the warm of *role*.
    """
    for listener in listeners:
        try:
            listener(role)
        except Exception:
            log.warning("A spawn listener failed for the %s role", role.value, exc_info=True)


def _template_supports_tools(path: Path) -> bool:
    """Whether the chat template of the GGUF at *path* renders tools."""
    from lilbee.providers.gguf_meta import read_gguf_metadata

    meta = read_gguf_metadata(path)
    if not isinstance(meta, dict):
        return False
    template = meta.get("chat_template")
    if not isinstance(template, str):
        return False
    return _TOOL_TEMPLATE_PATTERN.search(template) is not None


class _VisionReplica(NamedTuple):
    """One vision server paired with its fitted ``--parallel`` slot count."""

    client: LlamaServerClient
    slots: int


class _BoundGroupChanged(Exception):  # noqa: N818 - internal control flow, not an error API
    """A reload plan changes a group this process only binds, which it cannot restart."""


class _PageBudgetExhausted(Exception):  # noqa: N818 - internal control flow, not an error API
    """A page's document-wide OCR budget ran out before its slot came up."""


class _VisionDispatcher:
    """Process-wide per-replica slot assignment for vision requests.

    The ingest file fan-out runs many OCR requests at once; each request is
    assigned one specific replica and only while that replica has a free
    continuous-batching slot, so lilbee's own traffic never queues past a
    vision server's slots (an aggregate cap plus racy least-busy routing
    can). Requests past capacity wait in-process until any usable replica
    frees a slot; unhealthy replicas take no new work until their half-open
    cool-down re-admits them.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._assigned: dict[LlamaServerClient, int] = {}
        # Counts releases, so a slot freed between a waiter's pick and its wait wakes it.
        self._releases = 0

    @contextmanager
    def slot(
        self, pool: _LivePool[_VisionReplica], cancel: CancelSignal | None = None
    ) -> Iterator[LlamaServerClient]:
        """Hold a slot and a reservation on the best live replica; a set *cancel* ends the wait."""
        client = self._acquire(pool, cancel)
        try:
            yield client
        finally:
            self._release(client)
            client.release()  # outside the condition: its idle callback runs on this thread

    def _acquire(
        self, pool: _LivePool[_VisionReplica], cancel: CancelSignal | None
    ) -> LlamaServerClient:
        """Pick from the live pool after each wait, so a reload in the wait is never picked."""
        while True:
            if cancel is not None and cancel.is_set():
                raise TaskCancelledError
            with self._cond:
                releases = self._releases
            # The pool's lock comes first and the condition second, on every path.
            client = pool.pick(self._take)
            if client is not None:
                return client
            with self._cond:
                if self._releases == releases:
                    # The timed wait re-polls health: a replica can become routable
                    # again by cool-down expiry alone, which notifies no waiter.
                    self._cond.wait(timeout=_DISPATCH_HEALTH_RECHECK_S)

    def _take(self, pool: Sequence[_VisionReplica]) -> LlamaServerClient | None:
        """Assign and reserve a slot on the best replica of *pool*, or None while all are full."""
        with self._cond:
            client = self._pick(pool)
            if client is not None:
                self._assigned[client] = self._assigned.get(client, 0) + 1
                client.reserve()
            return client

    def _pick(self, pool: Sequence[_VisionReplica]) -> LlamaServerClient | None:
        """The usable replica with the most free slots, or None while all are full.

        Falls back to the full pool when every replica is unhealthy (mirrors
        ``_least_in_flight``), so a dead pool surfaces the error instead of
        queueing forever.
        """
        usable = [replica for replica in pool if replica.client.healthy] or list(pool)
        best = max(usable, key=self._free_slots)
        return best.client if self._free_slots(best) > 0 else None

    def _free_slots(self, replica: _VisionReplica) -> int:
        return replica.slots - self._assigned.get(replica.client, 0)

    def _release(self, client: LlamaServerClient) -> None:
        with self._cond:
            remaining = self._assigned.get(client, 0) - 1
            if remaining <= 0:
                self._assigned.pop(client, None)
            else:
                self._assigned[client] = remaining
            self._releases += 1
            self._cond.notify_all()


_VISION_DISPATCHER = _VisionDispatcher()


def _others_than(
    replicas: Sequence[_VisionReplica], failed: LlamaServerClient, cause: Exception
) -> list[_VisionReplica]:
    """The replicas other than *failed*; with none left, the no-healthy-replica error."""
    others = [replica for replica in replicas if replica.client is not failed]
    if not others:
        _raise_no_healthy_replica(cause)
    return others


def _dispatch_vision(
    pool: _LivePool[_VisionReplica],
    call: Callable[[LlamaServerClient], _T],
    cancel: CancelSignal | None = None,
) -> _T:
    """Run *call* on a replica with a free batching slot, failing over once.

    Blocks until a slot frees rather than racing requests at a full server. A
    connection-level failure marks the replica unhealthy and retries once on
    another replica's slot; with no other replica the failure surfaces.
    """
    with _VISION_DISPATCHER.slot(pool, cancel) as client:
        try:
            result = call(client)
        except Exception as exc:
            if not is_replica_failure(exc):
                raise
            client.mark_unhealthy()
            failed, cause = client, exc
        else:
            client.mark_healthy()
            return result
    others = dataclasses.replace(
        pool,
        read=lambda: _others_than(pool.read(), failed, cause),
        wait=lambda: _wait_for_failover(pool.wait, cause),
    )
    with _VISION_DISPATCHER.slot(others, cancel) as retry_client:
        try:
            retry_result = call(retry_client)
        except Exception as retry_exc:
            if is_replica_failure(retry_exc):
                retry_client.mark_unhealthy()
                _raise_no_healthy_replica(retry_exc)
            raise
        retry_client.mark_healthy()
        return retry_result


def _vision_call(
    client: LlamaServerClient,
    messages: Sequence[Mapping[str, Any]],
    timeout: float | None,
    cancel: CancelSignal | None = None,
) -> str:
    """Run a vision chat on *client*, bounded by a total *timeout* (``None`` or 0: no limit).

    The repeat penalty damps a page looping one line, and the stream ends after a run of
    identical lines; ``cfg.vision_ocr_max_tokens`` caps generation if a loop still escapes.
    A timeout or a reply cut at that cap surfaces as a ``ProviderError`` so the page-level
    OCR caller can fail just that page.
    Callers hold a dispatcher slot, so queue time isn't billed against the timeout.
    A set *cancel* aborts the request at once, before or after its first token.
    """
    options = {
        "max_tokens": active_config().vision_ocr_max_tokens,
        "repeat_penalty": _VISION_REPEAT_PENALTY,
        "repeat_last_n": _VISION_REPEAT_LAST_N,
    }
    deadline_s = timeout if timeout and timeout > 0 else None
    guard = RepeatedLineGuard(
        run_length=_VISION_REPEAT_LINES,
        short_run_length=_VISION_REPEAT_SHORT_LINES,
        short_line_chars=_VISION_REPEAT_SHORT_LINE_CHARS,
    )
    try:
        result = client.chat_abortable(
            messages,
            options=options,
            deadline_s=deadline_s,
            cancel=cancel,
            repeat_guard=guard,
        )
    except ChatDeadlineError:
        raise for_client(
            ProviderError(
                f"Vision OCR timed out after {timeout:g}s.",
            )
        ) from None
    except StreamInterruptedError as exc:
        # No part of a page reaches the user, so a page cut after a frame fails over
        # on the transport error that cut it, as one cut before a frame does.
        cause = exc.__cause__
        raise (cause if isinstance(cause, httpx.TransportError) else exc) from None
    text = ocr_page_text(result)
    if guard.cut_at is not None:
        note_cut_page(text)
    return text


def _ocr_dispatch(
    pool: _LivePool[_VisionReplica],
    messages: Sequence[Mapping[str, Any]],
    deadline: float | None,
    cancel: CancelSignal | None = None,
) -> str:
    """OCR *messages* on a free replica slot, retrying gateway errors until *deadline*.

    Backpressure (the dispatcher blocking until a slot frees) keeps lilbee's own
    traffic within the slots; a gateway error is a replica restarting mid-run,
    and a 429 is foreign overload that is reported, not re-sent. The retry is
    deadline-bound rather than attempt-bound so a page keeps riding out a
    restart until its own budget passes instead of dropping after a fixed count. Each attempt
    is bounded by the budget remaining before *deadline*; an exhausted budget
    raises :class:`_PageBudgetExhausted`. A ``None`` deadline (no limit) falls
    back to a bounded attempt count so the retry can't spin forever.
    """

    def _attempt(client: LlamaServerClient) -> str:
        remaining = max(0.0, deadline - time.monotonic()) if deadline is not None else None
        if remaining == 0.0:
            raise _PageBudgetExhausted
        return _vision_call(client, messages, remaining, cancel)

    return retry_on_gateway_error(
        lambda: _dispatch_vision(pool, _attempt, cancel),
        retries=_VISION_GATEWAY_RETRIES,
        deadline=deadline,
    )


def _pdf_drain_budget(total_pages: int, per_page_timeout_s: float | None) -> float | None:
    """Total OCR wall-clock budget = pages*per_page + load grace, or None for no cap.

    Mirrors the in-process drain budget: one document-wide deadline rather than a
    per-page cap, so a slow page borrows from fast ones and the vision model's cold
    first-inference is absorbed by the grace instead of tripping a fixed page limit.
    """
    from lilbee.core.config import active_config

    if not per_page_timeout_s or per_page_timeout_s <= 0:
        return None
    return total_pages * per_page_timeout_s + active_config().vision_load_budget_s


def _ocr_deadline(per_page_timeout_s: float | None) -> float | None:
    """Absolute monotonic deadline for one image OCR, or None when uncapped.

    An image is a one-page document, so it gets the same budget as a PDF page:
    the per-page timeout plus the cold-load grace, spanning queue wait and
    generation together.
    """
    budget = _pdf_drain_budget(1, per_page_timeout_s)
    return None if budget is None else time.monotonic() + budget


_ROLE_TO_MODEL_FIELD = {role: field for field, role in MODEL_FIELD_TO_ROLE.items()}


def _configured_model_for(role: WorkerRole) -> str:
    """The cfg model ref for *role*, empty when the role is unset."""
    field = _ROLE_TO_MODEL_FIELD.get(role)
    return getattr(active_config(), field) or "" if field else ""


def _chat_needs_local_engine() -> bool:
    """Whether the configured chat model is one this host has to serve itself.

    A chat ref routed to an SDK backend runs without any local engine, so a
    missing one is not its failure and must not be stamped on its warm.
    """
    ref = _configured_model_for(WorkerRole.CHAT)
    return bool(ref) and not parse_model_ref(ref).is_remote


def _no_server_message(role: WorkerRole, reason: str | None) -> str:
    """User-facing reason *role* has no server, engine state first.

    A missing engine and a model that never placed both arrive as an empty pool,
    and reading the second onto the first sends the reader to a model
    configuration that is already correct.
    """
    if reason is not None:
        return f"No {role.value} model server is running: " + reason
    ref = _configured_model_for(role)
    if role is WorkerRole.VISION and ref and planning.vision_mmproj(ref) is None:
        return (
            f"No vision model server is running: {ref} has no mmproj (CLIP projector) "
            "file beside it. Put the projector next to the model file, then try again."
        )
    return (
        f"No {role.value} model server is running. Make sure the {role.value} "
        "model is installed and configured, then try again."
    )


def _reload_timeout_message(role: WorkerRole) -> str:
    """User-facing reason a request gave up waiting for *role*'s restarting server."""
    return (
        f"The {role.value} model server is still restarting after a settings change. "
        "Wait for the restart to finish, then try again."
    )


_OTHER_EMBED_MODEL = (
    "The embedding model changed, and the running engine serves another model than this "
    "request needs. Try again. If the message comes back, restart lilbee."
)

_SWITCH_NOT_APPLIED = "another chat model started in its place; try again"


def _switch_wait_message(requested: str) -> str:
    """User-facing reason a request gave up waiting for another chat model switch."""
    return (
        f"The chat model is still switching, so '{requested}' could not start yet. "
        "Wait for the switch to finish, then try again."
    )


def _failed_start_message(role: WorkerRole, cause: str) -> str:
    """User-facing reason *role* has no server after its restart did not start it again."""
    return (
        f"The {role.value} model server was restarted and did not start again: {cause}\n"
        "Send your request again to try the start once more. If it fails again, "
        "read the engine log."
    )


class _EngineDemand(NamedTuple):
    """What this process needs an engine to serve: pairs plus its chat window."""

    pairs: set[tuple[WorkerRole, str]]
    # Per-slot chat tokens this process needs; 0 demands nothing.
    chat_ctx: int
    # Configured roles the plan skipped because their model is not installed.
    # Carried out of the demand plan so the warm tracker can name the missing
    # model even when the ladder never reaches _plan_and_spawn (zero installed
    # models fail _can_build_engine first) or binds an existing engine.
    skipped_not_installed: dict[WorkerRole, str]
    # Launches the demand plan refused for an unusable window (role -> reason);
    # recorded even when the ladder binds an engine or never builds one.
    refused_roles: dict[WorkerRole, str]
    # Vision slots this process needs at once; 0 demands nothing.
    vision_slots: int = 0
    # The settings the demand plan gives each role's launch.
    settings: Mapping[WorkerRole, str] = NO_SETTINGS


def _placeable_demand(
    engine: EngineAdapter,
    engines: Mapping[WorkerRole, EngineAdapter],
    roles: Collection[WorkerRole],
) -> _EngineDemand:
    """Configured (role, model) pairs of *roles* a fresh plan would serve, and the chat window.

    A configured role is wanted only when the planner would place it. The plan
    is the co-placement authority: a role that fits alone but cannot co-tenant (a
    unified-memory box past its budget) gets no launch, so it is dropped here too,
    and bind matches a running engine instead of judging it a partial cover and
    restarting the shared engine on every process start. The per-role check stays
    as the cheap gate for the reasons in its own docstring. Empty when no engine
    binary resolves: nothing is placeable, so the ladder serves nothing.
    """
    from lilbee.providers.fleet.planning import (
        placeable_total_vram,
        plan_all_launches,
        role_model_placeable,
        role_unplaceable_reason,
    )

    try:
        plan = plan_all_launches(engines=engines, roles=roles)
    except ProviderError as exc:
        if exc.kind is ProviderErrorKind.NOT_FOUND:
            return _EngineDemand(set(), 0, {}, {})
        raise
    placed = {launch.role for launch in plan.launches}
    total_vram = placeable_total_vram(engine)
    pairs: set[tuple[WorkerRole, str]] = set()
    left_out: dict[WorkerRole, str] = {}
    for role in WorkerRole:
        if role not in placed or not (model := _configured_model_for(role)):
            continue
        if role_model_placeable(role, model, total_vram, engine=engines[role]):
            pairs.add((role, model))
        else:
            reason = role_unplaceable_reason(role, model, total_vram, engine=engines[role])
            log.warning("%s", full_text(reason))
            left_out[role] = reason
    return _EngineDemand(
        pairs,
        _demanded_chat_ctx(plan.launches, pairs),
        dict(plan.skipped_not_installed),
        {**left_out, **plan.refused_roles},
        _demanded_vision_slots(pairs),
        {launch.role: launch.settings for launch in plan.launches},
    )


def _demanded_vision_slots(pairs: set[tuple[WorkerRole, str]]) -> int:
    """Vision slots this process needs an engine to serve at once; 0 for none."""
    if not any(role is WorkerRole.VISION for role, _ in pairs):
        return 0
    return max(1, active_config().vision_ocr_concurrency)


def _demanded_chat_ctx(
    launches: Iterable[InstanceLaunch], pairs: set[tuple[WorkerRole, str]]
) -> int:
    """Per-slot chat window this process needs an engine to serve; 0 for none.

    The cfg target (a ``num_ctx`` pin, else ``chat_n_ctx_target``) capped by
    this process's own planned chat window: a window the plan itself cannot
    reach (model ceiling, hardware) is not a demand a rebuild could satisfy,
    so capping keeps the fit check from rebuilding the engine in a loop.

    The cap applies only to a single-device chat plan, whose window is sized
    against device totals and holds regardless of what is resident. A
    tensor-split plan is sized against live free VRAM, which a resident
    incumbent deflates; capping by it would shrink the demand to whatever the
    incumbent left free and let the fit check pass vacuously.
    """
    if not any(role is WorkerRole.CHAT for role, _model in pairs):
        return 0
    chat_launches = [launch for launch in launches if launch.role is WorkerRole.CHAT]
    planned = max((launch.ctx for launch in chat_launches), default=0)
    if planned <= 0:
        return 0
    # Always positive: num_ctx validates ge=1 and chat_n_ctx_target ge=512.
    target = planning.pinned_or_target_chat_ctx()
    split = any(len(launch.est_vram_by_device) > 1 for launch in chat_launches)
    return target if split else min(target, planned)


def _stopped_in_library(exc: OSError, private: Path) -> bool:
    """Whether *exc* names a file in the data folder that holds the *private* engine dir."""
    return exc.filename is not None and Path(exc.filename).is_relative_to(private.parent)


def _can_build_engine(wanted: set[tuple[WorkerRole, str]], engine: EngineAdapter) -> bool:
    """Preconditions for a viable build, checked before stopping a warm engine.

    A process that can serve nothing (no placeable model, an unresolvable engine
    binary) must not stop an engine another setup left warm and then spawn nothing.
    Probing the engine here resolves the binary AND enumerates devices, so a wedged
    GPU probe or an unusable CUDA runtime raises loud at this point -- before the
    caller stops a replaceable incumbent. Were the probe left to run only inside
    ``_plan_and_spawn`` (after the stop), that raise would kill an engine other
    members still hold and then skip the overflow build, leaving zero engines. This
    takes no memory snapshot (device enumeration reads no residency); the clean-box
    sizing snapshot is captured by ``_plan_and_spawn`` after the stop.
    """
    from lilbee.providers.fleet import planning

    if not wanted:
        return False
    try:
        planning.assert_engine_probeable(engine)
    except ProviderError as exc:
        # A genuinely-missing engine binary keeps the quiet serve-nothing path;
        # every other probe failure must propagate (fail loud) rather than be read
        # as "cannot build" and silently stand down.
        if exc.kind is not ProviderErrorKind.NOT_FOUND:
            raise
        return False
    except OSError:
        return False
    return True


def _engine_lifetime(engine_dir: Path) -> EngineLifetime:
    """What ends an engine this process builds in *engine_dir*.

    A keep-warm engine outlives lilbee; its reaper only unloads its weights.
    Otherwise shared ownership needs kernel-arbitrated user locks; without them
    the engine dies with its builder.
    """
    if active_config().keep_engine_warm:
        return EngineLifetime.DETACHED
    if kernel_arbitrates_locks(engine_dir):
        return EngineLifetime.USERS
    return EngineLifetime.BUILDER


def _reap_stale_engines(data_dir: Path) -> None:
    """Reap dead or unhealthy engines in *data_dir*, and forget any device reading it outdates."""
    if reap_stale(data_dir):
        # A reaped engine held the card, so a reading taken before it is stale.
        planning.clear_read_device_cache()


def _clear_engine_dir(engine_dir: Path) -> None:
    """Reap dead leftovers in *engine_dir* and stop its recorded engine; caller holds its lock."""
    _reap_stale_engines(engine_dir)
    if engine_record_exists(engine_dir):
        stop_engine(engine_dir)
        # The stop frees the card the engine held, so a reading taken before it is stale.
        planning.clear_read_device_cache()


def _stop_unused_older_engine(engine_dir: Path, own: UserLockHold | None) -> None:
    """Stop an engine that an older lilbee left in *engine_dir* when nobody uses it.

    *own* is the caller's hold, which does not count as a use.
    """
    if not (keyless_engine_recorded(engine_dir) and kernel_arbitrates_locks(engine_dir)):
        return
    with build_lock(engine_dir):
        # Read again under the lock: another start can have replaced the engine meanwhile.
        if keyless_engine_recorded(engine_dir) and not live_users_exist(engine_dir, own=own):
            log.info("Stopping the unused engine of an older lilbee at %s", engine_dir)
            _clear_engine_dir(engine_dir)


def _watch_bound_engine(engine_dir: Path) -> None:
    """Make sure a reaper watches the engine this process just bound in *engine_dir*.

    A reaper can die (killed, or a failed start) while its engine serves. Every
    bind repairs that, so the users of a live engine leave a reaper behind them:
    it stops a shared engine, or unloads a kept-warm one's weights after the idle time.
    """
    if not kernel_arbitrates_locks(engine_dir):
        return
    if not ensure_engine_reaper(engine_dir):
        log.warning(
            "No reaper watches the engine at %s; it stops at a clean last exit only.", engine_dir
        )


def _warm_ttl_seconds(
    lifetime: EngineLifetime, engine_dir: Path, *, hold_warm_for_session: bool = False
) -> int:
    """llama-swap idle-unload timer in seconds for the fleet spawned in *engine_dir*.

    A ttl of 0 keeps weights resident until the engine is stopped; otherwise an
    idle engine releases its weights after ``engine_idle_ttl_minutes`` and reloads
    transparently on the next prompt. The timer is held off (ttl 0) for an engine
    bound to its builder (*lifetime* ``BUILDER``) while the builder depends on an
    instant response: an interactive session (*hold_warm_for_session*), or a bulk
    ingest whose unevenly loaded replicas must not idle-unload and reload cold.

    An engine that outlives its builder takes no such hold: llama-swap's ttl is
    fixed at launch, so a hold baked into it would keep the weights loaded after
    the session or ingest ended. A kept-warm engine (this process's setting or
    any user's marker) also gets ttl 0 when its users can be counted and a reaper
    is confirmed running, because that reaper unloads the weights after the last
    user leaves. Without a confirmed reaper the idle ttl stays.
    """
    if lifetime is EngineLifetime.BUILDER and (hold_warm_for_session or ingest_keep_warm()):
        return 0
    if _reaper_unloads_weights(engine_dir) and ensure_engine_reaper(engine_dir):
        return 0
    return active_config().engine_idle_ttl_minutes * 60


def _reaper_unloads_weights(engine_dir: Path) -> bool:
    """Whether a reaper, not llama-swap's timer, unloads the weights of *engine_dir*'s engine."""
    kept_warm = active_config().keep_engine_warm or keep_warm_requested(engine_dir)
    return kept_warm and kernel_arbitrates_locks(engine_dir)


def _prompt_budget(ctx: int, options: Mapping[str, Any] | None) -> int:
    """The tokens a prompt may take of the *ctx* window, for a request with *options*.

    A ``num_predict`` past the default is a ceiling on the answer, not a claim on prompt
    space: the server stops at the context edge. So it is capped to the default room;
    an agent that reserves most of the window would otherwise lose its whole history.
    """
    requested = (options or {}).get("num_predict")
    reserve = min(requested, GENERATION_RESERVE_TOKENS) if requested else None
    return prompt_token_budget(ctx, reserve)


class FleetProvider:
    """Routes every role to the managed llama-server fleet (a fleet-of-one on one box)."""

    # Roles whose running server was started past the memory free at that time.
    # Replaced whole and never changed in place.
    _low_memory: Mapping[WorkerRole, LowFreeMemory] = MappingProxyType({})
    _low_memory_listeners: tuple[Callable[[WorkerRole, LowFreeMemory], None], ...] = ()
    # The sentence of the first stop; set before ``_stopped`` and never changed.
    _stop_sentence: str | None = None

    def __init__(
        self,
        *,
        hold_warm: bool = False,
        config_refresh: Callable[[], None] | None = None,
        held_writes: Callable[[], Mapping[str, object]] | None = None,
        followed_keys: Callable[[], frozenset[str]] | None = None,
        adopt_chat_model: ChatModelAdopt | None = None,
    ) -> None:
        # Names a chat model that a request loaded on the config. The process with a
        # settings layer injects it, so the write is in order with each settings write.
        self._adopt_chat_model = adopt_chat_model or _adopt_in_place
        # Takes config.toml changes now. The process that follows the file injects it,
        # so a retry plans on the settings an owner restarted its fleet with.
        self._config_refresh = config_refresh
        # Names the held keys config.toml changed during this run. The same process
        # injects it, so a fleet this process cannot bind only for such a write ends
        # the command with an error instead of a private fleet beside it.
        self._held_writes = held_writes
        # Names the fleet reload keys this process takes from config.toml. The same process
        # injects it; a fleet's stamp records it, so a peer waits only for a rebuild that
        # comes. With no follower, this process takes none.
        self._followed_keys = followed_keys
        # An interactive session (the TUI) owns this process for its whole
        # lifetime, so a fleet bound to it stays resident instead of idle-unloading
        # under a user who is still in the app; closing lilbee releases it. A
        # fleet that outlives the session (shared or keep-warm) takes no hold, so
        # _warm_ttl_seconds ignores it there. Set by the container that built this provider, never
        # mutated afterwards.
        self._hold_warm_for_session = hold_warm
        # One llama-swap per placed group, so restarting one group's servers (a
        # placement or per-role model change) never unloads another group's. A
        # co-tenant group holds chat and vision, which evict each other on load.
        self._swaps: dict[SwapGroup, SwapManager] = {}
        # The group each placed role runs in, so a role's clients and its swap
        # process can be reached from the role alone.
        self._role_group: dict[WorkerRole, SwapGroup] = {}
        # The launches each running group was started with, kept so a reload can
        # diff the fresh plan against what is running and restart only the groups
        # whose launches actually changed. Launch argv is port-free (ports are
        # injected at config render), so the comparison is stable across starts.
        self._launches: dict[SwapGroup, tuple[InstanceLaunch, ...]] = {}
        # Engine dirs this provider holds membership in (machine slot and/or
        # the private overflow), and the dir each running group lives in.
        self._engine_holds: dict[Path, UserLockHold] = {}
        # The users of each engine dir: a group bound there, a retired client with a
        # request in flight, a rediscover retry, a start, a reload pass, a settings
        # change or a shutdown. The last user to end releases the dir's hold. This
        # lock guards the counts and the hold map and is taken last. A use ends on
        # whatever thread ends it, a finalizer's included, so its end never waits for
        # this lock or the provider lock: it is deferred to the holder.
        self._holds_lock = DeferringLock(_HOLDS_LIMIT_S)
        self._dir_users: dict[Path, int] = {}
        self._group_uses: dict[SwapGroup, _DirUse] = {}
        self._client_uses: dict[LlamaServerClient, _DirUse] = {}
        # Engine dirs whose start runs now under this process's build lock.
        self._starting_dirs: set[Path] = set()
        self._group_dirs: dict[SwapGroup, Path] = {}
        # Latched once shutdown runs. A discarded provider (reset_services swaps
        # in a new one) can still have an in-flight warm-up or reload daemon
        # thread; without this latch that thread could start a llama-swap after
        # shutdown already ran, leaving a process no live provider owns.
        # The build step checks it under ``_lock`` so a post-shutdown build is
        # refused (the swap_manager reaper is the backstop if one slips through).
        self._shut_down = False
        self._stopped = threading.Event()
        # A pool of OpenAI clients per placed role (one per data-parallel replica),
        # all pointed at the llama-swap endpoint and routed by replica model id;
        # rebuilt whenever the swap process (re)starts. Requests round-robin the pool.
        self._clients: dict[WorkerRole, list[LlamaServerClient]] = {}
        # Clients retired by a reload, awaiting close. A reload's old clients may
        # still be held by an in-flight reader, so they are closed at the *next*
        # reload (by when those readers have finished) or at shutdown, never while
        # potentially in use. See _retire_clients.
        self._retiring_clients: list[LlamaServerClient] = []
        # Chat batching slots and per-slot context from the chat launch, surfaced to
        # the concurrency gate and clients; defaults until the chat group is up.
        self._chat_slots = 1
        self._chat_ctx: int | None = None
        self._chat_ctx_steps: tuple[CtxStep, ...] = ()
        # Latest chat prefill progress reported by a streaming client, cleared
        # by the same stream when generation starts or the stream ends.
        self._chat_prefill: tuple[int, int] | None = None
        # Single-flight guard: the HTTP/MCP servers route concurrently, so two
        # first-requests must not each start a swap (double GPU allocation) or
        # tear one down mid-route.
        self._lock = threading.RLock()
        # Single-flight for starting vision on request: concurrent OCR pages wait
        # for the first page's re-plan instead of each re-planning.
        self._vision_request_lock = threading.Lock()
        # Held by a chat model switch, by each chat request from its model check to
        # its client reservation, and by every chat pick, so no switch runs between the
        # check and the reservation, and no chat request starts while a switch waits.
        # Reentrant, because the request's pick takes it again. Lock order: this lock,
        # the lock of a settings write, ``_lock``. A settings write is never started
        # while ``_lock`` is held.
        self._chat_switch = threading.RLock()
        # True while a chat model switch reloads, so a request its stop cuts names the switch.
        self._chat_switching = False
        # The chat model a switch loads now. A fleet step plans it in place of the
        # config's chat model. A chat model write empties it. Guarded by ``_lock``.
        self._chat_trial: _ChatTrial | None = None
        # Counts the chat model writes, so a switch sees one that lands before its trial.
        # Guarded by ``_lock``.
        self._chat_writes = 0
        # What a switch leaves for a chat model write that lands during it. Guarded
        # by ``_lock``.
        self._after_write = _SwitchOutcome()
        # Spawn-lifecycle listeners, every one that add_spawn_listener was given, in
        # the order given. Warm-up calls each as it pre-loads each upstream.
        self._on_spawning: list[Callable[[WorkerRole], None]] = []
        self._on_spawned: list[Callable[[WorkerRole], None]] = []
        # Granular cold-load progress for the chat role, streamed to a launcher so
        # the user sees real read/engine-load progress instead of a frozen spinner.
        self._warm_tracker = WarmProgressTracker()
        # The engine's own reason a role's model failed to warm, so the launcher and
        # the TUI report the real cause instead of a generic "did not load".
        self._warm_errors: dict[WorkerRole, ProviderError] = {}
        # Configured roles the last plan left unplaced because their model isn't
        # installed (role -> ref). The warm finalizer reads it to fail a not-installed
        # chat with a named reason instead of clearing to a silent "not ready" retry.
        self._skipped_not_installed: dict[WorkerRole, str] = {}
        # Launches the last plan refused for an unusable window (role -> reason);
        # read by the warm finalizer and _require_clients.
        self._refused_roles: dict[WorkerRole, str] = {}
        # Why the last acquisition left this process without a fleet because the
        # private dir has a live user; shown before any generic no-server line.
        self._engine_refusal: str | None = None
        # The thread of the off-thread warm-up. It is the single-flight guard: a second
        # warm_up_pool while it lives never starts a second swap and double-allocates
        # GPU memory. A thread that ends is no guard, so no cleanup clears it.
        # Guarded by ``_lock``.
        self._eager_warm: threading.Thread | None = None
        # The roles a caller has asked this provider for. Every plan covers these and
        # no other role, so a command that never chats neither sizes nor books chat.
        # A role asked for after the fleet is up replans once. Guarded by ``_lock``.
        self._asked_roles: set[WorkerRole] = set()
        # The running fleet work, set exactly while work is in flight: one daemon
        # loop runs every build and reload pass. Guarded by ``_lock``.
        self._fleet_work: DaemonCall[None] | None = None
        # The latest warm thread, boot or reload; each waits for the one before it, and
        # shutdown joins it. Guarded by ``_lock``.
        self._warm_thread: threading.Thread | None = None
        # A write bumps the first count. A step that succeeds sets the second to the
        # first count as it read it before it read cfg, so a differing pair is a
        # write no step has applied, including one that landed mid-plan.
        self._writes_wanted = 0
        self._writes_done = 0
        # A read needs a fleet; clears when the build step ends.
        self._build_wanted = False
        # Roles whose group the next pass restarts with an unchanged plan. True: the
        # server stopped answering, so the pass drains it before the build lock and a
        # request still running on it ends with the restart error.
        self._forced_roles: dict[WorkerRole, bool] = {}
        # The roles of the stuck servers that the running pass restarts; a request
        # that gives up waiting for one of them gets the restart error.
        self._stuck_roles: frozenset[WorkerRole] = frozenset()
        # Roles whose server a reload pass stopped and then could not start again
        # (role -> the start exception). A request for such a role starts it again.
        self._failed_starts: dict[WorkerRole, Exception] = {}
        # How the last fleet work ended.
        self._reload_failed = False
        # Roles the running fleet work may still bring a server for: every role during
        # a build and from the start of a reload pass until its plan is known, then
        # the planned restarts. Empty when no work runs. A request for any other role
        # does not wait for the work.
        self._reload_owed: frozenset[WorkerRole] = frozenset()
        # Notified when a pass ends, when it publishes its plan and when it adopts
        # a group, so a request waiting for its role's server wakes at the change
        # it waits for.
        self._reload_done = threading.Condition(self._lock)

    def _host_engine(self) -> EngineAdapter:
        """The engine whose device snapshot a plan reads; raises when no role has an engine."""
        return planning.snapshot_engine(self._engines())

    def _engines(self) -> dict[WorkerRole, EngineAdapter]:
        """The adapter of each role now, read from the engine book at this call."""
        from lilbee.app.engine_choice import EngineBook

        return EngineBook(active_config()).adapters()

    def _engine_for(self, role: WorkerRole) -> EngineAdapter:
        """The adapter of *role* now, from the engine book; raises when no engine loads it."""
        from lilbee.app.engine_choice import EngineBook

        return EngineBook(active_config()).for_role(role).adapter

    def _engine_of(self, launch: InstanceLaunch) -> EngineAdapter:
        """The engine *launch* was planned with; the book answers only for a record with none.

        Adopting a group runs under ``_lock``. This takes no lock and reads no PATH when
        the record names its engine.
        """
        recorded = shipped_adapter(launch.engine)
        return recorded if recorded is not None else self._adopt_engine(launch.role)

    def _adopt_engine(self, role: WorkerRole) -> EngineAdapter:
        """The adapter of *role* now; raises with the engine text when its engine went."""
        from lilbee.app.engine_choice import EngineBook

        engines = self._engines()
        if role in engines:
            return engines[role]
        return EngineBook(active_config()).for_role(role).adapter

    def _engine_problem(self) -> ProviderError | None:
        """Why no server can start on this host, or None once the engine resolves.

        Planning drops an engine-less host to serving nothing and says so only at
        debug, so by the time a surface has an empty pool the engine is the one cause
        it cannot see. Re-resolving here is also what keeps an engine installed
        mid-session from being reported as still missing. It reads installed state
        only: an error text never installs the llama.cpp pack.
        """
        try:
            for engine in planning.distinct_engines(self._engines()):
                if engine.bundled:
                    installed_llama_server()
                else:
                    engine.binary()
        except ProviderError as exc:
            return exc
        return None

    def _asked(self) -> tuple[WorkerRole, ...]:
        """The roles asked for or served so far, in enum order; every role when none is.

        A role that runs stays in the plan, so a replan never drops it. A plan that no
        role call started plans every configured role, and never an empty set.
        """
        with self._lock:
            held = self._asked_roles | self._role_group.keys()
        return tuple(role for role in WorkerRole if role in held) or tuple(WorkerRole)

    def _ensure_fleet(self, roles: Collection[WorkerRole], *, bounded: bool = True) -> bool:
        """Start one llama-swap per placed role exactly once across concurrent callers.

        *roles* are the roles the caller needs; the plan covers the roles asked for so
        far and no other. A role asked for while the fleet is up, or while its build
        runs, wants one replan, which restarts only the groups that moved. A group whose
        llama-swap stopped on its own leaves the fleet here, so a caller that needs one
        of its roles wants the same replan, or a build when no group is left.

        Returns whether any role group is running afterwards; ``False`` when no
        role is configured and installed (nothing to serve), leaving no process
        spawned. The startup runs in the fleet work, so every caller joins one build
        and hears its outcome, which would otherwise double-allocate GPU and parse the
        same GGUF twice. A group failing to start tears down the groups already
        started in this build, so a partial fleet never leaks past the failure.
        *bounded* caps the wait at ``_FLEET_WAIT_S``; only a daemon thread waits longer.
        """
        with self._lock:
            self._drop_stopped_groups()
            new = set(roles) - self._asked_roles
            self._asked_roles |= new
            # A role that a group already serves, or that has no model, needs no plan.
            unserved = {
                role for role in new if role not in self._role_group and _configured_model_for(role)
            }
            if self._swaps and not unserved:
                return True
            if self._shut_down:
                # A discarded provider must not spawn a llama-swap nothing would reap.
                return False
            late = unserved if self._swaps else set()
            if unserved and (self._swaps or self._fleet_work is not None):
                self._writes_wanted += 1
            # Owed in the hold that decides the replan, so a caller that finds the role
            # asked already waits for the replan instead of reading it as absent.
            self._reload_owed |= late
            if not self._swaps:
                self._build_wanted = True
            work = self._start_fleet_work()
        joined = False
        try:
            self._join_fleet_work(work, bounded=bounded)
            joined = True
        finally:
            if late and not joined:
                # A replan that failed leaves the role unasked, so its next ask plans again.
                with self._lock:
                    self._asked_roles -= late
        with self._lock:
            return bool(self._swaps)

    def _start_fleet_work(self) -> DaemonCall[None]:
        """The running fleet work, started when none runs; caller holds ``_lock``."""
        if self._fleet_work is None:
            # A launch reads the starter's context: an ingest keeps its weights warm.
            context = contextvars.copy_context()
            self._fleet_work = DaemonCall(
                lambda: context.run(self._run_fleet_work), name="fleet-work"
            )
            if self._stopped.is_set():
                self._fleet_work.wake()
        return self._fleet_work

    def _join_fleet_work(self, work: DaemonCall[None], *, bounded: bool = True) -> None:
        """Wait for *work* and hear its outcome; a bounded wait raises at the bound or at a stop."""
        if not bounded:
            work.result()
            return
        if not work.wait_unless_woken(_FLEET_WAIT_S):
            raise _fleet_wait_error(stopped=self._stop_sentence)
        work.result()

    def stop_waiting(self) -> None:
        """Answer every caller that waits for an engine now, and each that asks later."""
        self._end_waits(SERVER_STOPPING_MESSAGE)

    def _end_waits(self, sentence: str) -> None:
        """End every wait for an engine; the first caller of this picks *sentence*."""
        with self._lock:
            self._stop_sentence = self._stop_sentence or sentence
            self._stopped.set()
            self._reload_done.notify_all()
            work = self._fleet_work
        if work is not None:
            work.wake()

    def _next_fleet_step(self) -> Callable[[], None] | None:
        """The step that the wanted state asks for, or None; caller holds ``_lock``.

        A write with no group up is no step: nothing runs an old choice, and the
        next build reads the current one.
        """
        if self._shut_down:
            return None
        if self._forced_roles:
            return self._forced_pass
        if self._swaps:
            return self._forced_pass if self._writes_wanted != self._writes_done else None
        return self._build_fleet if self._build_wanted else None

    def _forced_pass(self) -> None:
        """One reload pass that restarts the forced roles, which stay forced if it fails."""
        with self._lock:
            force = frozenset(self._forced_roles)
        self._reload_pass(force=force)
        with self._lock:
            for role in force:
                self._forced_roles.pop(role, None)

    def _build_fleet(self) -> None:
        """Run the acquisition ladder unless a group came up or a shutdown latched."""
        try:
            with self._lock:
                if self._swaps or self._shut_down:
                    return
            self._acquire_engine(active_config().data_root)
        finally:
            with self._lock:
                self._build_wanted = False

    @shared_work()
    def _run_fleet_work(self) -> None:
        """Run fleet steps until none is wanted; a final failure is the call's result.

        The exit test and the clear of ``_fleet_work`` are one lock hold, and a caller
        changes what it wants and reads the field in one lock hold, so a request either
        reaches this loop or starts the next one. A failed pass with a later write runs
        again, since the fresh plan can succeed; any other failure ends the work. The
        owed roles clear in the lock hold that ends the work. Each step reads the
        published Config, or the Config of a library call, with the chat model of a
        running trial in place of its own.
        """
        step: Callable[[], None] | None = None
        failure: BaseException | None = None
        seen = 0
        while True:
            with self._lock:
                if failure is None:
                    step = self._next_fleet_step()
                elif step != self._forced_pass or self._writes_wanted == seen or self._shut_down:
                    if step != self._build_fleet:
                        log.error("The engine reload failed: %s", failure)
                    step = None
                # Every step can bring a server for any role, a build as well as a reload pass.
                self._reload_owed = frozenset() if step is None else frozenset(WorkerRole)
                if step is None:
                    self._reload_done.notify_all()
                    self._end_fleet_work(failure)
                    break
                seen = self._writes_wanted
                chat_model = self._chat_model_in_place()
            try:
                # A write from any request is planned, not the config of the starter.
                with _plan_scope(chat_model):
                    step()
            except BaseException as exc:  # the waiters hear it through result()
                failure = exc
            else:
                failure = None
                with self._lock:
                    self._writes_done = seen
            finally:
                with self._lock:
                    self._reload_done.notify_all()
        if failure is not None:
            raise failure

    def _end_fleet_work(self, failure: BaseException | None) -> None:
        """Clear the field, and after a failure the dead groups; caller holds ``_lock``."""
        self._fleet_work = None
        self._build_wanted = False
        self._forced_roles.clear()
        if failure is not None:
            self._drop_stopped_groups()
        self._reload_failed = failure is not None

    def _acquire_engine(self, config_root: Path) -> bool:
        """The acquisition ladder: bind to a compatible engine, else build one.

        Machine slot first. An incumbent is replaced in place only when no live
        user holds it, and a matching fleet in the private dir is bound before
        any build in a free slot. A live engine that serves part of the demand is
        extended in place: its groups are bound and the missing roles start beside
        them. A live engine that conflicts with the demand sends the build to the
        config root's private overflow dir. A dir with no live user is bound whole
        or built fresh. Runs under the cross-process build lock, so two starts
        never both build and stop-if-last never races an arrival.
        """
        pin = engine_pin()
        demand = _placeable_demand(self._host_engine(), self._engines(), self._asked())
        # Record the demand plan's skips before walking the ladder: a bind or an
        # early serve-nothing exit never reaches _plan_and_spawn, and the warm
        # tracker must still be able to say "chat model X is not installed"
        # rather than a retryable not-ready.
        self._skipped_not_installed = dict(demand.skipped_not_installed)
        self._refused_roles = dict(demand.refused_roles)
        # A build plans every role afresh, so no earlier failed start applies.
        self._failed_starts = {}
        self._engine_refusal = None
        for engine_dir in (machine_engine_dir(), private_engine_dir(config_root)):
            _stop_unused_older_engine(engine_dir, self._own_hold(engine_dir))
        # One bound for the start: a wait on the slot leaves the private dir only the rest.
        wait_until = time.monotonic() + _OWNER_CATCH_UP_WAIT_S
        return self._past_peer_loads(
            functools.partial(self._walk_ladder, config_root, pin, demand, wait_until)
        )

    def _walk_ladder(
        self, config_root: Path, pin: str, demand: _EngineDemand, wait_until: float
    ) -> bool:
        """One pass over the machine slot and then the private dir; see ``_acquire_engine``."""
        machine_dir = machine_engine_dir()
        private = private_engine_dir(config_root)
        if kernel_arbitrates_locks(machine_dir):
            machine = self._acquire_in_dir(
                machine_dir, pin, demand, overflow_dir=private, wait_until=wait_until
            )
            if machine is not None:
                return machine
            log.warning(
                "The engine in %s serves another setup; starting a private engine for this one.",
                machine_dir,
            )
        else:
            # Without kernel-arbitrated locks the membership refcount cannot be
            # trusted, and sharing is exactly what needs it: a probe would
            # destroy a live member's lock, so the slot would look free while
            # another setup is serving from it. Keep to our own dir instead.
            log.warning(
                "Engine dir %s is on a filesystem without working file locks; "
                "using a private engine instead of the shared one. Set %s to a "
                "path on a local filesystem to share one engine across lilbees.",
                machine_dir,
                ENGINE_DIR_ENV,
            )
        # The machine slot is out; use this config root's private engine dir.
        try:
            return (
                self._acquire_in_dir(private, pin, demand, overflow_dir=None, wait_until=wait_until)
                or False
            )
        except OSError as exc:
            if not _stopped_in_library(exc, private) or exc.errno not in WRITE_REFUSED_ERRNOS:
                raise
            raise library_not_writable(
                active_config().lancedb_dir, exc, name_the_file=True
            ) from exc

    def _bind_private(self, private: Path, pin: str, demand: _EngineDemand) -> bool | None:
        """Bind a fleet in the private dir; a library that cannot be written holds none."""
        try:
            with build_lock(private):
                return self._bind_held_dir(private, pin, demand)
        except OSError as exc:
            if not _stopped_in_library(exc, private):
                raise
            log.debug("Not looking for a private engine in %s: %s", private, exc)
            return False

    def _acquire_in_dir(
        self,
        engine_dir: Path,
        pin: str,
        demand: _EngineDemand,
        *,
        overflow_dir: Path | None,
        wait_until: float,
    ) -> bool | None:
        """Bind or build one engine dir; ``None`` on the slot means overflow next.

        When the live fleet there is of this config root and differs from config.toml on
        a key its builder takes, its builder rebuilds on that write soon. The ladder then lets the
        build lock go, waits until the fleet changes or *wait_until*, and runs once more,
        so this process does not load a second fleet beside the rebuilt one. The caller
        holds this provider's in-process build lock across the wait, so this process's
        other starts wait the same bound.
        """
        attempt = functools.partial(
            self._acquire_in_dir_locked, engine_dir, pin, demand, overflow_dir=overflow_dir
        )
        outcome = attempt(may_wait=time.monotonic() < wait_until)
        if isinstance(outcome, _SlotOwed):
            _await_slot_change(engine_dir, outcome.states, wait_until, self._own_hold(engine_dir))
            outcome = attempt(may_wait=False)
        return None if isinstance(outcome, _SlotOwed) else outcome

    def _past_peer_loads(self, attempt: Callable[[], bool]) -> bool:
        """Run *attempt* again after each load of another instance that it has to wait for.

        A new attempt plans on a new memory reading. The wait holds no build lock and no
        start lock. The first wait sets the limit of all of them, and the start is refused
        after it.
        """
        until: float | None = None
        while True:
            try:
                return attempt()
            except _PeerLoadingError as loading:
                if until is None:
                    until = time.monotonic() + loading.limit_s
                if not self._await_peer_loads(until):
                    self._engine_refusal = str(loading)
                    return False

    def _await_peer_loads(self, until: float) -> bool:
        """Wait until no other instance loads a model; False at *until* or at a shutdown."""
        while time.monotonic() < until:
            with self._lock:
                if self._shut_down:
                    return False
            if not _peer_loads(self._dirs_of_other_instances()).loading:
                return True
            time.sleep(_DRAIN_POLL_S)
        return False

    def _acquire_in_dir_locked(
        self,
        engine_dir: Path,
        pin: str,
        demand: _EngineDemand,
        *,
        overflow_dir: Path | None,
        may_wait: bool,
    ) -> bool | None | _SlotOwed:
        """One ladder pass over one engine dir under its build lock; see ``_acquire_in_dir``.

        *overflow_dir* is the private dir behind the machine slot, and ``None`` when
        *engine_dir* is that private dir. Before a build in the slot, a matching
        fleet in *overflow_dir* is bound instead, so the card never holds the
        same models twice.

        Binds a compatible running engine. Whether an incumbent may be replaced
        is decided by kernel-refcounted membership, not the proxy HTTP probe: an
        engine with a live user is never reaped or stopped, so a transient probe
        failure (fd exhaustion, host thrash) cannot kill a busy engine. Replace in
        place only when no live user holds it. An engine with a live user that serves
        part of the demand is extended with the missing roles. An engine with a live
        user that conflicts with the demand is never evicted or stacked on: on the
        machine slot it returns ``None`` (overflow), and in the overflow dir it serves
        nothing rather than duplicate weights beside it. Before building, any recorded engine is
        cleared -- keyed on the state file, not the probe -- so an unprobeable
        incumbent is stopped rather than double-built beside. The stop is gated on
        ``_can_build_engine`` so a process that can serve nothing never destroys a
        warm engine it can't replace. Held under the cross-process build lock.
        """
        wanted = demand.pairs
        with build_lock(engine_dir):
            # This provider's own hold is no reason to overflow: the ladder runs only
            # when this provider serves no group, so the hold is all that is left.
            in_use = live_users_exist(engine_dir, own=self._own_hold(engine_dir))
            # One probe pass serves the bind and the owed-rebuild check.
            states = _healthy_states(engine_dir, in_use=in_use) if wanted else {}
            if self._bind_held_dir(engine_dir, pin, demand, states):
                return True
            if in_use:
                if may_wait and _owner_owes_the_file(states):
                    return _SlotOwed(states)
                return self._serve_beside_live(engine_dir, overflow_dir, pin, demand, states)
            # Lock order: the slot's build lock, then the private dir's. No
            # path takes the slot's build lock while it holds a private one.
            if overflow_dir is not None and self._bind_private(overflow_dir, pin, demand):
                # No live user holds the slot, so its engine is stopped, as
                # before a build, and its weights do not stay beside the private fleet.
                _clear_engine_dir(engine_dir)
                return True
            if not _can_build_engine(wanted, self._host_engine()):
                return False
            # No live user holds this dir now: reap dead leftovers and stop any
            # recorded engine so planning sees true free VRAM and the build never
            # lands beside an unprobeable incumbent.
            _clear_engine_dir(engine_dir)
            return self._start_and_hold(engine_dir)

    def _start_and_hold(self, engine_dir: Path) -> bool:
        """Start the fleet in *engine_dir* and join its users; caller holds its build lock."""
        # Membership comes first: an exit while the start waits on the engine
        # must still find this engine's hold and stop it as the last user out.
        # The hold and the registration are one lock hold, so a shutdown either
        # releases the hold or leaves it to this start, never both.
        # The start uses the dir until its groups use it, so a start that fails
        # gives the dir back as any other user does.
        with self._lock:
            starting = self._hold_and_use(engine_dir)
            self._starting_dirs.add(engine_dir)
        try:
            spawned = False
            try:
                spawned = self._plan_and_spawn(engine_dir)
            finally:
                # Cleared before the build lock is freed, so no peer binds an engine
                # that the shutdown stops as a start.
                with self._lock:
                    self._starting_dirs.discard(engine_dir)
                    cancelled = self._shut_down
                if cancelled:
                    # A cancelled start kills its own engine. The end of its use drops
                    # the hold, which the shutdown left to it.
                    kill_engine(engine_dir)
            if cancelled or not spawned:
                return False
            self._hold_membership(engine_dir)
        finally:
            starting.end()
        _watch_bound_engine(engine_dir)
        return True

    def _stamp_origin(self) -> PlanOrigin:
        """The origin a fleet this process plans now carries, with the keys it follows."""
        followed = self._followed_keys() if self._followed_keys is not None else frozenset()
        return _plan_origin(followed)

    def _refuse_live_engine(
        self,
        engine_dir: Path,
        overflow_dir: Path | None,
        states: dict[SwapGroup, SwapState],
    ) -> bool | None:
        """Leave a live engine this process cannot bind: overflow (None) or serve nothing.

        A live engine is never evicted or stacked on. On the machine slot that means
        overflow; in the overflow dir there is nowhere further to go, so serve nothing
        rather than kill the incumbent or load a second fleet's weights beside it (an
        OOM on a small-VRAM box). On the slot, a fleet of this config root planned on
        config.toml as it is now, which this process cannot bind only because the file
        changed a key it holds, also serves nothing: the error names the write.
        """
        log.info("The engine at %s has a live user and cannot serve this setup", engine_dir)
        if overflow_dir is None:
            self._engine_refusal = self._engines_in_use_message(engine_dir)
            return False
        writes = self._held_writes() if self._held_writes is not None else {}
        if writes and _planned_on_the_file_now(states):
            self._engine_refusal = _held_write_message(writes)
            return False
        return None

    def _engines_in_use_message(self, engine_dir: Path) -> str:
        """The refusal text for the live users of *engine_dir* and of the machine slot."""
        dirs = {engine_dir}
        # A probe of a slot without kernel locks destroys a live user's lock.
        if kernel_arbitrates_locks(machine_engine_dir()):
            dirs.add(machine_engine_dir())
        users = {user for path in dirs for user in live_users(path, own=self._own_hold(path))}
        if EngineUser.INSTANCE not in users:
            return _ENGINES_IN_USE_MESSAGE
        if EngineUser.OTHER_PROCESS in users:
            return _ENGINES_IN_USE_BY_BOTH_MESSAGE
        return _ENGINES_IN_USE_BY_INSTANCES_MESSAGE

    def _bind_held_dir(
        self,
        engine_dir: Path,
        pin: str,
        demand: _EngineDemand,
        states: dict[SwapGroup, SwapState] | None = None,
    ) -> bool:
        """Bind *engine_dir*'s running engine and join its users; caller holds its build lock.

        The user lock taken here is what a peer's last-user stop counts, so a
        bound engine is never stopped under this process. *states* is the caller's
        probe of the dir, when it has one.
        """
        if not demand.pairs:
            return False
        if states is None:
            states = _healthy_states(engine_dir)
        if not self._bind_all_in_dir(engine_dir, states, pin, demand):
            return False
        self._hold_membership(engine_dir)
        _watch_bound_engine(engine_dir)
        return True

    def _bind_all_in_dir(
        self,
        engine_dir: Path,
        states: dict[SwapGroup, SwapState],
        pin: str,
        demand: _EngineDemand,
    ) -> bool:
        """Bind every group needed to cover the demanded pairs; False leaves nothing bound.

        Binding never touches groups serving models outside the demand; the dir
        matches only when healthy, contract-equal groups cover every wanted pair and
        the served chat window covers the demanded per-slot ctx. (Whether an
        unmatched dir's engine is then replaced, extended or overflowed around is the
        ladder's call, based on live users.)
        """
        found = _live_cover(states, pin, demand)
        if found is None or found[1] != demand.pairs:
            return False
        bound = self._bind_candidates(engine_dir, found[0])
        if bound is None:
            return False
        self._adopt_bound(engine_dir, bound, found[0])
        return True

    def _bind_candidates(
        self, engine_dir: Path, candidates: list[_Candidate]
    ) -> dict[SwapGroup, tuple[SwapManager, list[InstanceLaunch]]] | None:
        """Bind each of *candidates* without adopting it; ``None`` leaves nothing bound."""
        bound: dict[SwapGroup, tuple[SwapManager, list[InstanceLaunch]]] = {}
        for candidate in candidates:
            swap = SwapManager(engine_dir, candidate.group)
            if not swap.bind(candidate.state):
                for prior, _launches in bound.values():
                    prior.shutdown()
                return None
            bound[candidate.group] = (swap, candidate.launches)
        return bound

    def _adopt_bound(
        self,
        engine_dir: Path,
        bound: dict[SwapGroup, tuple[SwapManager, list[InstanceLaunch]]],
        candidates: list[_Candidate],
    ) -> None:
        """Serve the bound groups of *engine_dir* from this process."""
        with self._lock:
            for group, (swap, launches) in bound.items():
                self._adopt_group(group, swap, launches)
                self._set_group_dir(group, engine_dir)
        log.info("Bound to the running engine at %s", engine_dir)
        _log_adopted_launches(candidates, self._engines)

    def _bind_live_peer(
        self, engine_dir: Path, group: SwapGroup, launches: list[InstanceLaunch]
    ) -> bool:
        """Bind a peer's live *group* in *engine_dir* when it serves all of *launches*.

        Caller holds the dir's build lock. A late role of this process joins the group
        a peer started, so the dir never holds two groups of one name.
        """
        state = _healthy_states(engine_dir, in_use=True).get(group)
        if state is None:
            return False
        pairs = {(launch.role, launch.model) for launch in launches}
        demand = _EngineDemand(
            pairs, 0, {}, {}, settings={launch.role: launch.settings for launch in launches}
        )
        found = _bindable_group(state, engine_pin(), demand)
        if found is None or found[2] != pairs:
            return False
        candidate = _Candidate(group, *found)
        bound = self._bind_candidates(engine_dir, [candidate])
        if bound is None:
            return False
        self._adopt_bound(engine_dir, bound, [candidate])
        return True

    def _serve_beside_live(
        self,
        engine_dir: Path,
        overflow_dir: Path | None,
        pin: str,
        demand: _EngineDemand,
        states: dict[SwapGroup, SwapState],
    ) -> bool | None:
        """Serve the demand beside a live user's engine: extend it, else refuse or overflow."""
        extended = self._extend_live_fleet(engine_dir, pin, demand, states)
        if extended is not None:
            return extended
        return self._refuse_live_engine(engine_dir, overflow_dir, states)

    def _extend_live_fleet(
        self,
        engine_dir: Path,
        pin: str,
        demand: _EngineDemand,
        states: dict[SwapGroup, SwapState],
    ) -> bool | None:
        """Bind the live groups that serve part of the demand and start the roles none serves.

        Caller holds the dir's build lock and a live user holds the dir. ``None`` when
        the live groups conflict with the demand (another model or setting for a
        needed role, a group name already live, a window below the need): the caller
        overflows. ``False`` when a missing role does not fit beside the live groups.
        The missing roles are planned alone, against the memory as read now, so the
        resident groups are charged once.
        """
        found = _live_cover(states, pin, demand)
        if found is None or not found[0]:
            return None
        candidates, covered = found
        missing = {role for role, _model in demand.pairs - covered}
        if not missing or _serves_a_role_of(states, missing):
            return None
        with _START_LOCK:
            try:
                planned = self._plan_fleet(missing)
                if planned is None or missing - {launch.role for launch in planned.plan.launches}:
                    self._engine_refusal = self._engines_in_use_message(engine_dir)
                    return False
                if _launches_by_group(planned.plan).keys() & states.keys():
                    return None
                return self._start_beside_live(engine_dir, candidates, planned)
            finally:
                # The snapshot holds the resident groups' memory as used, and a later plan
                # of every role would charge them a second time.
                planning.clear_plan_probe()

    def _start_beside_live(
        self, engine_dir: Path, candidates: list[_Candidate], planned: _PlannedFleet
    ) -> bool | None:
        """Start *planned*'s groups in *engine_dir* and bind *candidates* beside them.

        ``None`` when a live group no longer answers a bind. A start that fails
        leaves the live groups as they were and raises.
        """
        use = self._hold_and_use(engine_dir)
        try:
            bound = self._bind_candidates(engine_dir, candidates)
            if bound is None:
                return None
            live = [launch for candidate in candidates for launch in candidate.launches]
            try:
                started = self._spawn_planned(engine_dir, planned, live=live)
            except BaseException:
                for swap, _launches in bound.values():
                    swap.shutdown()
                raise
            if not started:
                for swap, _launches in bound.values():
                    swap.shutdown()
                return False
            self._adopt_bound(engine_dir, bound, candidates)
            self._hold_membership(engine_dir)
        finally:
            use.end()
        _watch_bound_engine(engine_dir)
        return True

    def _reload_dir(self) -> Path:
        """The engine dir a reload rebuilds into: where our groups already live.

        All this provider's groups share one dir by construction (the ladder serves
        one dir); an empty provider rebuilds into the machine slot.
        """
        with self._lock:
            dirs = set(self._group_dirs.values())
        return next(iter(dirs)) if dirs else machine_engine_dir()

    def _hold_membership(self, engine_dir: Path) -> None:
        """Record this provider as a user of *engine_dir*'s engine.

        The single point every acquisition passes through, bind and build alike,
        so it is also where this user's persistence opt-in is recorded against
        the engine. Marking on bind (not only on build) is what makes the
        setting mean what it says on a shared slot: a user who asked for a warm
        engine keeps it warm even when a default-config sibling is last out.
        """
        from lilbee.core.config import active_config

        self._take_user_lock(engine_dir)
        current = active_config()
        if current.keep_engine_warm:
            request_keep_warm(engine_dir, current.data_root, current.engine_idle_ttl_minutes)

    def _own_hold(self, engine_dir: Path) -> UserLockHold | None:
        """This provider's hold on *engine_dir*, or None."""
        with self._holds_lock:
            return self._engine_holds.get(engine_dir)

    def _take_user_lock(self, engine_dir: Path) -> None:
        """Hold a user lock on *engine_dir*, unless this provider has one already."""
        with self._holds_lock:
            self._take_user_lock_locked(engine_dir)

    def _take_user_lock_locked(self, engine_dir: Path) -> None:
        """``_take_user_lock`` for a caller that has ``_holds_lock``."""
        if engine_dir not in self._engine_holds:
            self._engine_holds[engine_dir] = hold_user_lock(engine_dir)

    def _hold_and_use(self, engine_dir: Path) -> _DirUse:
        """Hold *engine_dir*'s user lock and count the caller as a user of the dir."""
        with self._holds_lock:
            self._take_user_lock_locked(engine_dir)
            return self._use_dir_locked(engine_dir)

    def _use_dir(self, engine_dir: Path) -> _DirUse:
        """Count one more user of *engine_dir*; the returned use gives the count back."""
        with self._holds_lock:
            return self._use_dir_locked(engine_dir)

    def _use_dir_locked(self, engine_dir: Path) -> _DirUse:
        """``_use_dir`` for a caller that has ``_holds_lock``."""
        self._dir_users[engine_dir] = self._dir_users.get(engine_dir, 0) + 1
        return _DirUse(self, engine_dir)

    def _end_use(self, use: _DirUse) -> None:
        """Give *use*'s count back; the last user of the dir releases the dir's hold.

        This runs on the thread that ends the use, which can hold any lock of its
        caller, or in a finalizer. So it waits for no lock, starts no thread and stops
        no engine: a peer's stop runs under the dir's build lock, and this process's
        last-user stop is the release step's. While another step has the hold lock,
        the thread of that step gives the count back when it releases the lock.
        """
        self._holds_lock.defer(lambda: self._give_back(use))

    def _give_back(self, use: _DirUse) -> None:
        """Take *use* off its dir's count, once; caller has ``_holds_lock``.

        The hold leaves the map before its file is released, so a new user of the same
        dir takes a lock file of its own.
        """
        if not use.live:
            return
        use.live = False
        left = self._dir_users[use.engine_dir] - 1
        if left:
            self._dir_users[use.engine_dir] = left
            return
        del self._dir_users[use.engine_dir]
        hold = self._engine_holds.pop(use.engine_dir, None)
        if hold is not None:
            hold.release()

    @contextmanager
    def _dirs_held(self) -> Iterator[None]:
        """Count the block as a user of every dir held now, so none is released inside it."""
        with self._holds_lock:
            uses = [self._use_dir_locked(engine_dir) for engine_dir in self._engine_holds]
        try:
            yield
        finally:
            for use in uses:
                use.end()

    def _set_group_dir(self, group: SwapGroup, engine_dir: Path) -> None:
        """Record that *group* runs in *engine_dir*, as a user of that dir.

        Caller holds ``self._lock``. The new use starts before an old one ends, so
        a group that stays in its dir never lets the hold drop.
        """
        old = self._group_uses.get(group)
        self._group_dirs[group] = engine_dir
        self._group_uses[group] = self._use_dir(engine_dir)
        if old is not None:
            old.end()

    def _use_dir_while_busy(self, client: LlamaServerClient, engine_dir: Path | None) -> None:
        """Count retired *client* as a user of *engine_dir* until it runs no request.

        Caller holds ``self._lock``. The use ends on the first of: the client's last
        request ends, the client closes, or a failed pass gives it back to dispatch.
        The callback is set before the count is read, so a request that ends between
        the two still ends the use.
        """
        if engine_dir is None:
            return
        use = self._use_dir(engine_dir)
        self._client_uses[client] = use
        client.notify_when_idle(use.end)
        if client.in_flight == 0:
            use.end()

    def _close_retired(self, client: LlamaServerClient) -> None:
        """Close retired *client* and end its use of its dir. Caller holds ``self._lock``."""
        client.close()
        use = self._client_uses.pop(client, None)
        if use is not None:
            use.end()

    def _plan_and_spawn(self, data_dir: Path) -> bool:
        """Plan placement against the clean box and start one swap per group.

        Caller holds the build lock. False when the engine binary is missing or
        nothing is installed/configured, so the provider serves nothing.
        """
        with _START_LOCK:
            planned = self._plan_fleet(self._asked())
            # No plan (no engine binary) keeps the demand-time record from
            # _acquire_engine instead of wiping it.
            if planned is not None:
                self._skipped_not_installed = dict(planned.plan.skipped_not_installed)
                self._refused_roles = dict(planned.plan.refused_roles)
            if planned is None or not planned.plan.launches:
                # No engine binary, or no installed/configured model: serve nothing.
                return False
            return self._spawn_planned(data_dir, planned)

    def _plan_fleet(self, roles: Collection[WorkerRole]) -> _PlannedFleet | None:
        """Plan *roles* against a fresh snapshot of the box; ``None`` without an engine binary.

        Caller holds ``_START_LOCK`` until the engines of the plan are recorded.
        The snapshot is what every later reload sizes against. Capturing resolves the
        engine binary, and a binary-less host serves nothing instead of raising. Any
        other planning failure (a wedged GPU probe, an unusable CUDA runtime) raises,
        so the warm tracker and the caller report the real reason (#540).
        """
        try:
            origin = self._stamp_origin()
            engines = self._engines()
            # Read before the memory, so a model that loads in between is charged.
            peers = _peer_loads(self._dirs_of_other_instances())
            reading = planning.capture_plan_probe(engines)
            plan = planning.plan_all_launches(engines=engines, roles=roles, reading=reading)
        except ProviderError as exc:
            if exc.kind is not ProviderErrorKind.NOT_FOUND:
                raise
            log.debug("Engine binary unavailable; no swap started")
            return None
        return _PlannedFleet(plan, origin, engines, peers, reading)

    def _spawn_planned(
        self,
        data_dir: Path,
        planned: _PlannedFleet,
        *,
        live: Sequence[InstanceLaunch] = (),
    ) -> bool:
        """Start one swap per group of *planned* in *data_dir*; *live* load beside them.

        False when a shutdown ran while the start planned, and when the groups do not fit
        beside the engine of another instance of this process. A group that fails to start
        stops the groups this call started, and the failure raises.
        """
        with self._lock:
            if self._shut_down:
                # A shutdown ran while this start planned: spawn nothing for it.
                return False
        short = self._shortfall_beside_instances(planned)
        if short is not None:
            self._engine_refusal = _no_room_message(short)
            return False
        by_group = _launches_by_group(planned.plan)
        launches = planned.plan.launches
        started_short = self._warn_low_memory(planned.plan, launches, launches)
        started: dict[SwapGroup, SwapManager] = {}
        try:
            lifetime = _engine_lifetime(data_dir)
            ttl_seconds = _warm_ttl_seconds(
                lifetime, data_dir, hold_warm_for_session=self._hold_warm_for_session
            )
            for group, group_launches in by_group.items():
                swap = SwapManager(data_dir, group)
                swap.start(
                    list(group_launches),
                    engines=planned.engines,
                    ttl_seconds=ttl_seconds,
                    lifetime=lifetime,
                    origin=planned.origin,
                    peers=[*_peer_launches(by_group, group), *live],
                )
                started[group] = swap
        except BaseException:
            for swap in started.values():
                swap.shutdown()
            raise
        with self._lock:
            for group, swap in started.items():
                self._adopt_group(group, swap, list(by_group[group]))
                self._set_group_dir(group, data_dir)
            self._low_memory = {**self._low_memory, **started_short}
        return True

    def _shortfall_beside_instances(self, planned: _PlannedFleet) -> planning.RoomShortfall | None:
        """The memory *planned* lacks beside the engines of this process's other instances.

        Another process can leave or unload at any moment, so an engine that one uses is
        not counted, and neither is one with no other instance. Raises
        ``_PeerLoadingError`` when the memory lacks only by the charge of engines that
        loaded a model during the reading. No load gives memory back, so a plan that needs
        more than the free memory is refused with no wait.
        """
        dirs = self._dirs_of_other_instances()
        if not dirs:
            return None
        launches, reading = planned.plan.launches, planned.reading
        short = planning.room_shortfall(launches, planned.peers.unloaded, reading)
        if short is None or planning.room_shortfall(launches, [], reading) is not None:
            return short
        now = _peer_loads(dirs)
        if now.loading or now != planned.peers:
            raise for_client(_PeerLoadingError(short, max(now.limit_s, planned.peers.limit_s)))
        return short

    def _dirs_of_other_instances(self) -> list[Path]:
        """The engine dirs that only other instances of this process use."""
        with self._holds_lock:
            own = list(self._engine_holds.values())
        return dirs_of_other_instances(own)

    def _warn_low_memory(
        self,
        plan: planning.FleetPlan,
        starting: Sequence[InstanceLaunch],
        new: Sequence[InstanceLaunch],
    ) -> dict[WorkerRole, LowFreeMemory]:
        """Read the free memory before the servers of *new* load, and tell the listeners."""
        short = planning.warn_low_free_memory(plan, starting, {launch.role for launch in new})
        for listener in self._low_memory_listeners:
            for role, found in short.items():
                listener(role, found)
        return short

    def add_low_memory_listener(
        self, listener: Callable[[WorkerRole, LowFreeMemory], None]
    ) -> None:
        """Add a callback for each start past the free memory."""
        with self._lock:
            self._low_memory_listeners = (*self._low_memory_listeners, listener)

    def _forget_low_memory(self, roles: Collection[WorkerRole]) -> None:
        """Drop what was recorded for *roles*. Caller holds ``self._lock``."""
        self._low_memory = {r: s for r, s in self._low_memory.items() if r not in roles}

    def low_memory(self) -> dict[WorkerRole, LowFreeMemory]:
        """Each running role that was started past the memory free at that time."""
        with self._lock:
            return dict(self._low_memory)

    def _adopt_group(
        self, group: SwapGroup, swap: SwapManager, launches: list[InstanceLaunch]
    ) -> None:
        """Record *group*'s freshly started swap and build a client pool per role.

        Caller holds ``self._lock``. Each launch (one per replica) becomes a client
        keyed by its replica model id against this group's own proxy endpoint;
        the chat launch carries the slots/ctx so the capacity and served context
        come from the launch, not a probe.
        """
        self._swaps[group] = swap
        self._launches[group] = tuple(launches)
        endpoint = swap.endpoint()
        for role, role_launches in _by_role(launches).items():
            # Retire the role's previous clients (a reload re-adopts over an existing
            # pool): closing them now would error a reader still mid-call on an old
            # client snapshot, and never closing leaks an httpx pool per replica.
            old_clients = list(self._clients.get(role, []))
            old_dir = self._role_dir(role)
            self._role_group[role] = group
            # A role that a group served stays in every later plan.
            self._asked_roles.add(role)
            engine = self._engine_of(role_launches[0])
            profile = engine.request_profile(role)
            header = _ModelFileHeader(_chat_model_file(role, role_launches[0]))
            # token_cap truncates oversize embed/rerank inputs to the per-slot context
            # (the in-process backstop); the longer timeout covers a cold upstream load.
            self._clients[role] = [
                LlamaServerClient(
                    endpoint,
                    launch.model_id,
                    api_key=swap.api_key,
                    token_cap=launch.token_cap,
                    chat_ctx=launch.ctx if role is WorkerRole.CHAT else None,
                    timeout=_request_timeout_s(launch),
                    rerank_mode=launch.rerank_mode,
                    rerank_pair=launch.rerank_pair,
                    lift_reasoning=role is WorkerRole.CHAT,
                    on_prefill=self._record_chat_prefill if role is WorkerRole.CHAT else None,
                    engine_log=_output_log_of(engine, launch, swap.log_path),
                    model_ref=launch.model,
                    profile=profile,
                    file_sampling=functools.partial(_file_sampling_of, profile, header),
                    default_options=functools.partial(_default_options_of, header),
                    load=functools.partial(load_role, role),
                    # One gate for each client, so a new launch or model has the whole limit.
                    count_gate=ChatCountGate(functools.partial(self.role_ready, role)),
                    on_answer=functools.partial(self._load_answered, role, launch.model),
                )
                for launch in role_launches
            ]
            if role is WorkerRole.CHAT:
                self._chat_slots = role_launches[0].slots
                self._chat_ctx = role_launches[0].ctx
                self._chat_ctx_steps = role_launches[0].ctx_steps
                # Every serving process passes through adoption (fresh launch,
                # reload, guest bind), so the warning fires in each of them.
                planning.warn_when_chat_downsized(role_launches[0])
            # An engine that reports its own window serves it, not the planned cap, so its
            # warning comes from the health route once the engine is up.
            if role is WorkerRole.EMBED and profile.input_limit_path is None:
                planning.warn_when_embed_window_below_chunk(role_launches[0], engine=engine)
            self._retire_clients(old_clients, old_dir)
        self._reload_done.notify_all()

    def _swap_for(self, role: WorkerRole) -> SwapManager | None:
        """The swap process serving *role*, or None when the role has no server.

        Caller holds ``self._lock``.
        """
        group = self._role_group.get(role)
        return None if group is None else self._swaps.get(group)

    def _role_launches(self, role: WorkerRole) -> tuple[InstanceLaunch, ...]:
        """*role*'s launch snapshot, empty when it has no server.

        A co-tenant group holds more than one role's launches, so the group's
        snapshot is filtered down to this role's replicas.
        """
        group = self._role_group.get(role)
        if group is None:
            return ()
        return tuple(launch for launch in self._launches.get(group, ()) if launch.role is role)

    def _drop_group(
        self, group: SwapGroup, *, keep_open: Collection[LlamaServerClient] = ()
    ) -> SwapManager | None:
        """Forget *group*'s swap/launches and every member role's clients, and the last failure.

        Caller holds ``self._lock``. Member clients are retired (closed at a later
        reload or shutdown, never while a reader could still hold one) and the chat
        capacity falls back to its defaults when chat's group is dropped. The retired
        clients in *keep_open* stay open; see ``_retire_clients``.
        """
        swap = self._swaps.pop(group, None)
        self._reload_failed = False
        self._launches.pop(group, None)
        self._forget_low_memory([r for r, g in self._role_group.items() if g is group])
        # Prune the dir map with the group: a stale entry outliving its group makes
        # _reload_dir see two dirs and pick one arbitrarily, splitting the provider.
        engine_dir = self._group_dirs.pop(group, None)
        for role in [r for r, g in self._role_group.items() if g is group]:
            del self._role_group[role]
            self._retire_clients(self._clients.pop(role, []), engine_dir, keep_open=keep_open)
            if role is WorkerRole.CHAT:
                self._chat_slots = 1
                self._chat_ctx = None
                self._chat_ctx_steps = ()
        # Ended after the retired clients took their own uses, so a busy client keeps the dir.
        use = self._group_uses.pop(group, None)
        if use is not None:
            use.end()
        return swap

    def _drop_stopped_groups(self) -> None:
        """Forget each group whose llama-swap does not run; the next ask of a role plans it again.

        Caller holds ``self._lock``. A running group is never dropped. The next start in
        the engine dir stops the servers left behind through their record.
        """
        for group in [g for g, swap in self._swaps.items() if not swap.running]:
            self._asked_roles -= {role for role, g in self._role_group.items() if g is group}
            self._drop_group(group)

    def _role_dir(self, role: WorkerRole) -> Path | None:
        """The engine dir *role*'s group runs in, or None. Caller holds ``self._lock``."""
        group = self._role_group.get(role)
        return None if group is None else self._group_dirs.get(group)

    def _retire_clients(
        self,
        old_clients: list[LlamaServerClient],
        engine_dir: Path | None = None,
        *,
        keep_open: Collection[LlamaServerClient] = (),
    ) -> None:
        """Close the previously-retired clients, then retire *old_clients*.

        Caller holds ``self._lock``. Retired clients are never handed to new
        readers (they are out of ``self._clients``), so by this reload any reader
        that held one from a prior reload has finished; an ``in_flight == 0``
        check confirms it before close, and any still-busy client stays retired
        for the next reload. This closes idle reloaded-away pools without ever
        closing one a reader could still use. Shutdown closes whatever remains.

        A client in *keep_open* stays retired and open: a reload took it out of
        dispatch for a group that has not stopped yet, and a failed pass gives it back.
        Each of *old_clients* uses *engine_dir*, the dir its server runs in, until its
        last request ends.
        """
        still_busy: list[LlamaServerClient] = []
        for client in self._retiring_clients:
            if client.in_flight == 0 and client not in keep_open:
                self._close_retired(client)
            else:
                still_busy.append(client)
        for client in old_clients:
            self._use_dir_while_busy(client, engine_dir)
        self._retiring_clients = still_busy + old_clients

    def _require_clients(self, role: WorkerRole) -> list[LlamaServerClient]:
        """The client pool for *role*, or a user-facing error when it has no server.

        A configured, placeable role gets one or more replica clients; their absence
        means the role is unconfigured or did not fit memory. llama-swap loads each
        upstream on its first request, so a returned client may still be cold. No
        in-process fallback, so a missing pool is a hard error.

        When the pool is empty but a swap was previously built and its process has
        since exited (detected via ``is_live()``), a one-shot rebuild is attempted
        before raising so a transient llama-swap restart recovers transparently.
        The same rebuild runs for a role whose server a reload stopped and could
        not start again. A start that fails while the request waits for it is the answer
        of the request, so requests at the same moment share one failed start.
        A request that lands while a reload or a build owes the role waits, up to
        ``_RELOAD_GAP_WAIT_S``, until the role has clients or the work will not
        bring the role. Another thread can lose the fleet after the check below
        passes, so a fleet that was running and is now empty goes through the check
        and the wait once more. A fleet that never started does not.
        """
        had_fleet = self._ensure_fleet((role,))
        with self._lock:
            earlier_failure = self._failed_starts.get(role)
        clients = self._owed_clients(role)
        with self._lock:
            swap = self._swap_for(role)
            fleet_is_empty = not self._swaps
            failure = self._failed_starts.get(role)
        if not clients and failure is not None and failure is not earlier_failure:
            raise failure
        if not clients and fleet_is_empty and had_fleet:
            self._ensure_fleet((role,))
            clients = self._owed_clients(role)
        if not clients and (failure is not None or (swap is not None and not swap.is_live())):
            self._rebuild_role(role)
            with self._lock:
                clients = self._clients.get(role, [])
        if not clients:
            self._raise_no_clients(role)
        return list(clients)

    def _owed_clients(self, role: WorkerRole) -> list[LlamaServerClient]:
        """*role*'s clients, after a wait while the fleet work owes them; empty when none come."""
        with self._lock:
            settled = self._reload_done.wait_for(
                lambda: bool(self._clients.get(role)) or role not in self._reload_owed,
                _RELOAD_GAP_WAIT_S,
            )
            clients = self._clients.get(role, [])
            if not clients and not settled:
                self._raise_reload_timeout(role)
            return list(clients)

    def _raise_reload_timeout(self, role: WorkerRole) -> NoReturn:
        """Raise for a request that waited too long for *role*'s server; caller holds ``_lock``."""
        stuck = role in self._stuck_roles
        message = _restart_message(role) if stuck else _reload_timeout_message(role)
        raise for_client(ProviderError(message))

    def _raise_no_clients(self, role: WorkerRole) -> NoReturn:
        """Raise the user-facing error for *role* having no server."""
        # A refused launch's recorded reason wins over the generic line.
        # BAD_REQUEST so the HTTP surfaces return this deterministic,
        # actionable refusal in a 4xx body instead of a generic 500.
        reason = self._engine_refusal or self._refused_roles.get(role)
        if reason is not None:
            refusal = ProviderError(reason, kind=ProviderErrorKind.BAD_REQUEST)
            raise for_client(refusal)
        # A missing engine binary is ENGINE_MISSING, a 503 that names the cause. Only
        # a model that is not installed is NOT_FOUND, a 404.
        problem = self._engine_problem()
        reason, shown = (None, None) if problem is None else (str(problem), client_words(problem))
        raise for_client(
            ProviderError(
                _no_server_message(role, reason),
                kind=(
                    ProviderErrorKind.NOT_FOUND
                    if problem is None
                    else ProviderErrorKind.ENGINE_MISSING
                ),
            ),
            _no_server_message(role, shown),
        )

    def _await_vision_clients(
        self, cancel: CancelSignal | None, page_deadline: float | None
    ) -> None:
        """Wait while a reload or a build owes vision clients; never starts a build.

        The wait ends at *page_deadline* (a ``time.monotonic`` value), or, for a page
        with no limit, ``vision_load_budget_s`` after the wait starts (0: no wait).
        Raises when *cancel* is set, when vision has no clients and no fleet work
        brings any, or when the work still owes them at the end of the wait.
        """
        deadline: float | None = None
        with self._lock:
            while True:
                if cancel is not None and cancel.is_set():
                    raise TaskCancelledError
                if self._clients.get(WorkerRole.VISION):
                    return
                if WorkerRole.VISION not in self._reload_owed:
                    self._raise_no_clients(WorkerRole.VISION)
                now = time.monotonic()
                if deadline is None:
                    deadline = page_deadline
                    if deadline is None:
                        deadline = now + active_config().vision_load_budget_s
                if now >= deadline:
                    raise for_client(
                        ProviderError(
                            "The vision model did not come back from its reload in time.",
                            kind=ProviderErrorKind.STARTING,
                        )
                    )
                # Each slice re-checks the cancel and never runs past the deadline.
                self._reload_done.wait(min(_DISPATCH_HEALTH_RECHECK_S, deadline - now))

    def _with_rediscover(self, call: Callable[[], _T], *, role: WorkerRole | None = None) -> _T:
        """Run *call*; on a connection-kind or load-capacity failure, retry once.

        A vanished engine (it died, or its owner restarted its group) surfaces as
        ProviderErrorKind.CONNECTION, or as a raw httpx transport error when the
        proxy itself is gone (nothing listening to answer with a status). Membership
        is still held, so one build replaces the fleet: it rediscovers the new proxy
        ports or starts new servers. One retry only; a second failure surfaces to the
        caller.

        A ProviderErrorKind.CAPACITY failure is the engine dying on load because
        the estimate was too optimistic. Retrying it unchanged respawns the same
        launch into the same death, so *role*'s auto context steps down first and
        the role is rebuilt against the smaller plan. When there is no step left
        to take (a user-pinned context, or already at the floor) the failure
        surfaces instead: a retry that asks for the same thing is a crash loop.

        A stop of lilbee, or a close of this provider, ends the wait with its sentence.
        """
        try:
            with stop_waits_on(self._stopped):
                return self._rediscovering(call, role)
        except Exception as exc:
            # A stop closes the clients under a call, whose own error says nothing of that.
            sentence = self._stop_sentence
            if sentence is None:
                raise
            raise ProviderError(
                sentence, kind=ProviderErrorKind.STARTING, public_message=sentence
            ) from exc

    def _rediscovering(self, call: Callable[[], _T], role: WorkerRole | None) -> _T:
        """One attempt and its one retry, for :meth:`_with_rediscover`."""
        with self._lock:
            asked = [] if role is None else list(self._clients.get(role, []))
        try:
            return call()
        except (ProviderError, httpx.TransportError) as err:
            if is_rebuildable_failure(err) and role is not None:
                return self._retry_rebuilt(call, role, err)
            if isinstance(err, _EngineRestartedError):
                # The restart owns the old server, so nothing is rediscovered: the
                # retry waits for the new server.
                return _final_attempt(call)
            if role is not None and self._left_working(err, role):
                self._restart_left_working(role)
                _raise_no_healthy_replica(err)
            if not is_connection_failure(err):
                raise
            log.info("Engine unreachable; rediscovering before one retry")
            # The holds stay through the retry: a stream on a retired client and a
            # second thread's rebuild both need the dir held, and the ladder does not
            # count this provider's own hold as a live user. The retry uses every dir
            # held now, so a dir it did not bind again is released when it ends.
            with self._dirs_held():
                # An owner that restarted its fleet for new settings wrote them first.
                # The take comes before the drop, so the build that the drop starts plans
                # on the new settings and binds the restarted fleet. When it reaches the
                # slot before the owner rebuilds, the ladder waits for that rebuild (see
                # _acquire_in_dir) instead of overflowing.
                if self._config_refresh is not None:
                    self._config_refresh()
                retry = functools.partial(self._call_replaced, call, err, role, asked)
                return _final_attempt(retry)

    def _left_working(self, err: BaseException, role: WorkerRole) -> bool:
        """Whether *err* timed out on a server that keeps working on the request it left.

        Only a server that still serves *role* counts: a reload drops a replaced server's
        clients first, so a late timeout from it restarts nothing. The profile is the one
        of that server's clients, not the engine choice, which can change or be gone.
        """
        if not isinstance(err, httpx.TimeoutException):
            return False
        try:
            request = err.request
        except RuntimeError:
            # A timeout that names no request names no server to restart.
            return False
        with self._lock:
            clients = self._clients.get(role, [])
            return any(
                client.sent(request) and client.profile.works_on_after_disconnect
                for client in clients
            )

    def _restart_left_working(self, role: WorkerRole) -> None:
        """Start the restart of *role*'s server, which still works on a timed-out request.

        A retry would wait behind that request and time out the same way, so the
        timeout surfaces to the caller. New requests wait for the new server. The old
        server stops once its other requests end, or at the drain limit; a request
        still running then ends with the restart error.
        """
        log.warning(
            "A %s request timed out on a server that keeps working on it after the client "
            "goes; restarting the %s server",
            role.value,
            role.value,
        )
        self._force_restart(role, stopped_answering=True)

    def _retry_rebuilt(self, call: Callable[[], _T], role: WorkerRole, err: BaseException) -> _T:
        """Rebuild *role* so the retry is a different launch, and run *call* again.

        A held port just needs the rebuild, which picks a new one. A memory
        shortfall needs the plan to come back smaller too, so the context steps
        down first; when there is no step left to take, *err* is re-raised
        untouched rather than rebuilding into the same death.
        """
        from lilbee.providers.fleet.planning import record_ctx_downshift

        if is_load_capacity_failure(err):
            if not record_ctx_downshift(role):
                log.warning(
                    "%s ran out of device memory on load and its context cannot be "
                    "reduced further; lower num_ctx or use a smaller model",
                    role.value,
                )
                raise err
            log.warning(
                "%s ran out of device memory on load; re-planning it with a smaller "
                "context where its window has room to give",
                role.value,
            )
        else:
            log.warning("%s could not claim its port; rebuilding it on a new one", role.value)
        self._rebuild_role(role)
        return _final_attempt(call)

    def _rebuild_role(self, role: WorkerRole) -> None:
        """Restart just *role*'s dead group (new port) from a fresh plan.

        Other roles' groups keep serving; only the dead group is torn down and
        respawned. The fleet work runs the same diff-driven pass as a reload, forcing
        *role* into the restart set so an unchanged plan still replaces its dead swap.
        When the error is the start failure that this pass recorded for *role*, the
        error says that the start failed. Every other error keeps its own message.
        """
        work = self._force_restart(role, stopped_answering=False)
        if work is None:
            return
        try:
            self._join_fleet_work(work)
        except ProviderError as err:
            with self._lock:
                if self._failed_starts.get(role) is not err:
                    raise
            raise ProviderError(
                _failed_start_message(role, str(err)),
                kind=err.kind,
                public_message=_failed_start_message(role, err.client_message),
            ) from err

    def _force_restart(
        self, role: WorkerRole, *, stopped_answering: bool
    ) -> DaemonCall[None] | None:
        """Start the fleet work that restarts *role*'s group; None after a shutdown.

        With *stopped_answering*, the pass drains the old server before the build lock,
        and a request still running at the drain limit ends with the restart error. A
        later restart of the same role before the pass runs keeps that mark.
        """
        with self._lock:
            if self._shut_down:
                return None
            self._forced_roles[role] = self._forced_roles.get(role, False) or stopped_answering
            return self._start_fleet_work()

    def role_ready(self, role: WorkerRole) -> bool:
        """Whether *role*'s upstream is loaded and ready, without starting the swap.

        A read-only probe for surfaces (HTTP status, SSE warming event) that want
        to report cold-start state without triggering a load. False before the swap
        is up or while the role's upstream is still loading.
        """
        with self._lock:
            swap = self._swap_for(role)
        return swap is not None and swap.role_ready(role)

    def role_state(self, role: WorkerRole) -> RoleState:
        """Where *role* stands, from the fleet records and its server; it starts nothing."""
        configured = _configured_model_for(role)
        warm = self._warm_tracker.failure() if role is WorkerRole.CHAT else None
        with self._lock:
            swap = self._swap_for(role)
            owed = role in self._reload_owed
            # A server still up for the previous model does not serve this role yet.
            current = self._serves_configured(role)
            recorded = self._has_failure_record(role) or (
                warm is not None and warm.model_ref == configured
            )
        if current and swap is not None and swap.role_ready(role):
            if recorded:
                self._load_answered(role, configured)
            return RoleState.RUNNING
        if recorded or (swap is not None and not owed and not swap.answers()):
            return RoleState.FAILED
        return RoleState.NOT_STARTED

    def _serves_configured(self, role: WorkerRole) -> bool:
        """Whether each launch of *role* runs its configured model. Caller holds ``_lock``."""
        configured = canonical_ref(_configured_model_for(role))
        return all(
            canonical_ref(launch.model) == configured for launch in self._role_launches(role)
        )

    def _has_failure_record(self, role: WorkerRole) -> bool:
        """Whether a start, a load or a request failed for *role*. Caller holds ``_lock``."""
        return (
            self._engine_refusal is not None
            or role in self._failed_starts
            or role in self._warm_errors
            or role in self._refused_roles
            or role in self._skipped_not_installed
            # A switch that did not load leaves the previous chat model served.
            or (role is WorkerRole.CHAT and self._after_write.kept is not None)
        )

    def _forget_failures(self, role: WorkerRole) -> None:
        """Drop what was recorded against the model *role* had before."""
        with self._lock:
            self._failed_starts.pop(role, None)
            self._refused_roles.pop(role, None)
            self._skipped_not_installed.pop(role, None)
            self._forget_load_failure(role)

    def _forget_load_failure(self, role: WorkerRole) -> None:
        """Drop the record of a load of *role* that failed. Caller holds ``_lock``."""
        self._warm_errors.pop(role, None)
        if role is WorkerRole.CHAT:
            self._warm_tracker.clear_failure()

    def max_concurrent_chats(self) -> int:
        """The chat server's batching-slot capacity, so the gate admits that many.

        Falls back to ``1`` before the chat group is up, so chat is serialized
        until the slot count is known (the launcher warms the engine before a
        client connects, so the real capacity is in effect by the first chat).
        """
        with self._lock:
            if WorkerRole.CHAT not in self._role_group:
                return 1
            return self._chat_slots

    def served_chat_ctx(self) -> int | None:
        """Per-slot context the chat server runs with, or None if not up."""
        with self._lock:
            return self._chat_ctx if WorkerRole.CHAT in self._role_group else None

    def served_chat_ctx_steps(self) -> tuple[CtxStep, ...]:
        """The steps that lowered the chat window below the setting; empty if none or not up."""
        with self._lock:
            return self._chat_ctx_steps if WorkerRole.CHAT in self._role_group else ()

    def served_chat_slots(self) -> int | None:
        """Batching slots the chat server runs with, or None if not up."""
        with self._lock:
            return self._chat_slots if WorkerRole.CHAT in self._role_group else None

    def embed_token_cap(self, *, known_only: bool = False) -> int | None:
        """The served embed launch's token cap, or the planned one before it is up.

        An engine that reports its own input limit (TEI's ``max_input_length``) serves
        that window and ignores the planned context, so its window is the limit its live
        clients report, and None (not known) while it is not up. With *known_only* the
        clients send no request and report only a limit they have already read.
        """
        with self._lock:
            launches = self._role_launches(WorkerRole.EMBED)
            clients = list(self._clients.get(WorkerRole.EMBED, []))
        if launches:
            if any(client.profile.input_limit_path is not None for client in clients):
                limits = (
                    client.known_input_limit if known_only else client.input_limit()
                    for client in clients
                )
                known = [limit for limit in limits if limit is not None]
                return min(known) if known else None
            return launches[0].token_cap
        try:
            engine = self._engine_for(WorkerRole.EMBED)
        except ProviderError:
            return None
        if engine.request_profile(WorkerRole.EMBED).input_limit_path is not None:
            return None
        return planning.planned_embed_token_cap(active_config().embedding_model, engine=engine)

    def embed_train_window(self) -> int | None:
        """The embedding model's window from its metadata; None when it cannot be read."""
        try:
            engine = self._engine_for(WorkerRole.EMBED)
        except ProviderError:
            return None
        return planning.embed_model_window(active_config().embedding_model, engine=engine)

    def reload_notice(self) -> str | None:
        """What is true of the engines while a write is applied or after work failed, else None."""
        with self._lock:
            if self._fleet_work is not None and self._writes_wanted != self._writes_done:
                return RELOADING_NOTICE
            if self._after_write.kept is not None:
                return self._after_write.kept.notice
            if self._reload_failed and not self._shut_down:
                return RELOAD_FAILED_NOTICE if self._swaps else NO_ENGINE_NOTICE
        return None

    def health_warnings(self) -> list[HealthWarning]:
        """Serving degradations: the embed window and any placement divergences."""
        warnings: list[HealthWarning] = []
        cap = self.embed_token_cap()
        if cap is not None:
            config = active_config()
            size = engine_params.chunk_size_for(self.embed_train_window(), config)
            warning = engine_params.embed_window_warning(cap, size)
            if warning is not None:
                warnings.append(warning)
        with self._lock:
            swaps = list(self._swaps.values())
        for swap in swaps:
            warnings.extend(swap.health_warnings())
        return warnings

    def held_by_role(self) -> dict[WorkerRole, HeldMemory | None]:
        """What the OS says each running role's engines hold, summed over its replicas.

        A role with no launch has no entry. A role none of whose engines gave a
        reading maps to ``None``, never to zero.
        """
        with self._lock:
            groups = [(swap, self._launches.get(group, ())) for group, swap in self._swaps.items()]
        held: dict[WorkerRole, HeldMemory | None] = {}
        for swap, launches in groups:
            by_model = swap.held()
            for launch in launches:
                if launch.model_id not in by_model:
                    continue
                reading = by_model[launch.model_id]
                held[launch.role] = (
                    _sum_held(held[launch.role], reading) if launch.role in held else reading
                )
        return held

    def chat_prefill_progress(self) -> tuple[int, int] | None:
        """``(processed, total)`` of a chat prefill in flight, or None when idle."""
        with self._lock:
            return self._chat_prefill

    def _record_chat_prefill(self, progress: tuple[int, int] | None) -> None:
        """Store a stream's prefill reading. Latest writer wins across concurrent
        streams; a live prefill rewrites itself on its next engine batch."""
        with self._lock:
            self._chat_prefill = progress

    def warm_pending(self) -> bool:
        """Whether a requested warm is still running.

        The tracker only stamps a phase once the chat role starts loading, which is
        seconds after the swap is spawned, so ``warm_progress`` alone cannot tell a
        not-yet-started warm from no warm at all.
        """
        with self._lock:
            return self._eager_warm_running()

    def _eager_warm_running(self) -> bool:
        """Whether the off-thread warm-up thread lives; caller holds ``_lock``."""
        return self._eager_warm is not None and self._eager_warm.is_alive()

    def warm_progress(self) -> WarmProgress | None:
        """Live cold-load progress for the chat role, or None before warm begins."""
        return self._warm_tracker.snapshot()

    def _shutdown_swap(self) -> None:
        """Latch the shutdown and release this process's engine use.

        The latch stops a discarded provider's fleet work from spawning an orphan
        swap. The engine stops only when this was the last user and persistence was
        not opted into.
        """
        self._end_waits(PROVIDER_CLOSED_MESSAGE)
        # The latch and the read are one lock hold, so the loop ends at its next step.
        with self._lock:
            self._shut_down = True
            with self._holds_lock:
                for hold in self._engine_holds.values():
                    hold.leaving = True
            work = self._fleet_work
            # A started engine makes its pending start fail at once when it dies; an
            # engine whose start never finished holds no state worth a TERM grace.
            for engine_dir in self._starting_dirs:
                kill_engine(engine_dir)
        # Bounded, because a wedged engine start would hang process exit. At the bound
        # the teardown proceeds: the loop is a daemon thread that exit never joins, and
        # the next start reaps from the engine dir's state files what it leaves behind.
        if work is not None and not work.wait(_SHUTDOWN_WORK_WAIT_S):
            log.warning(
                "Engine work still in progress after %.0fs; shutting down without "
                "waiting for it. Leftovers are reaped from their records on the next start.",
                _SHUTDOWN_WORK_WAIT_S,
            )
        # The shutdown uses every held dir until the release step, so the group drop
        # releases no hold that the release step must stop as the last user.
        with self._dirs_held():
            self._drop_swap_refs(close_all=True)
            # The close above ends a running warm of any role; the latch stops any later
            # one. The warm needs no engine past the latch, because it starts nothing and
            # reports no failure.
            self._release_engines()
        with self._lock:
            warm = self._warm_thread
        if warm is not None:
            warm.join(_SHUTDOWN_WORK_WAIT_S)
            if warm.is_alive():
                log.warning(
                    "Model warm-up still in progress after %.0fs; shutting down without "
                    "waiting for it.",
                    _SHUTDOWN_WORK_WAIT_S,
                )

    def _release_engines(self) -> None:
        """Drop membership in every used engine dir; stop each engine we leave last.

        Runs under each dir's cross-process build lock so a departing last user
        can never race an arriving binder: the arrival either sees the engine
        (and its bind holds it live) or sees the slot empty and builds.

        Whether the engine outlives us is the union of every user's opt-in, not
        just the exiting process's config: the machine slot is shared by
        installations that configure it differently, and which one leaves last
        is arbitrary.

        The hold map is cleared either way. Leaving a stale hold behind is not
        benign: after a lazy rebuild overflows to a private dir (a foreign
        process having claimed the machine slot in the gap), the next release
        would iterate the stale machine hold and stop that foreign engine
        mid-use, and the stale flock would keep live_users_exist true so the
        foreign engine's real last user could never reap it.
        """
        from lilbee.core.config import active_config

        # Taken in one lock hold, so a signal's shutdown and the lifespan's release once.
        # A pending start keeps its hold: it holds the build lock this release would
        # wait on, and it drops the hold itself when it returns.
        with self._lock, self._holds_lock:
            holds = self._engine_holds
            self._engine_holds = {
                engine_dir: holds.pop(engine_dir)
                for engine_dir in list(self._starting_dirs)
                if engine_dir in holds
            }
        for engine_dir, hold in holds.items():
            with build_lock(engine_dir, best_effort=True):
                last = hold.release_and_check_last()
                # A flip after binding never re-acquires, so reconcile our own mark
                # here. A withdrawn opt-in turns a detached engine into one its
                # remaining users share, so a reaper must watch it as after a bind.
                current = active_config()
                if current.keep_engine_warm:
                    request_keep_warm(
                        engine_dir, current.data_root, current.engine_idle_ttl_minutes
                    )
                else:
                    withdraw_keep_warm(engine_dir, current.data_root)
                    if not last:
                        _watch_bound_engine(engine_dir)
                # Any remaining opt-in keeps the engine, including a peer's.
                if last and not keep_warm_requested(engine_dir):
                    stop_engine(engine_dir)
                    log.info("Engine stopped at %s (last user out)", engine_dir)
                elif last:
                    _watch_bound_engine(engine_dir)
                    log.info("Engine left warm at %s (last user out)", engine_dir)

    def _call_replaced(
        self,
        call: Callable[[], _T],
        err: BaseException,
        role: WorkerRole | None,
        asked: list[LlamaServerClient],
    ) -> _T:
        """Replace the fleet that *err* lost, unless it is replaced already, and run *call*.

        A build that finds no server ends the request, so one loss costs one build.
        """
        work = self._replace_lost_fleet(err, role, asked)
        if work is not None:
            self._join_fleet_work(work)
            with self._lock:
                absent = not self._swaps and self._fleet_work is None
            if absent and role is not None:
                self._raise_no_clients(role)
        return call()

    def _replace_lost_fleet(
        self, err: BaseException, role: WorkerRole | None, asked: list[LlamaServerClient]
    ) -> DaemonCall[None] | None:
        """Drop the fleet and start the build that replaces it, in one lock hold.

        So a request never finds an empty fleet that no work fills. The drop waits for
        the running fleet work, which owns the map; a wait that ends on a server stop or
        at the limit raises and keeps the map. None when *role* has another server than
        the one that failed: the retry reaches it. An error that names no request failed
        on one of *asked*, the clients of *role* before the call.
        """
        request = _request_of(err)

        def replaced() -> bool:
            now = [] if role is None else self._clients.get(role, [])
            if not now:
                return role in self._reload_owed
            if request is not None:
                return not any(client.sent(request) for client in now)
            return bool(asked) and not any(client in asked for client in now)

        with self._lock:
            self._reload_done.wait_for(
                lambda: self._fleet_work is None or self._stopped.is_set() or replaced(),
                _FLEET_WAIT_S,
            )
            if replaced() or not self._swaps or self._shut_down:
                return None
            if self._fleet_work is not None:
                raise _fleet_wait_error(stopped=self._stop_sentence)
            self._drop_swap_refs()
            self._reload_owed = frozenset(WorkerRole)
            self._build_wanted = True
            return self._start_fleet_work()

    def _drop_swap_refs(self, *, close_all: bool = False) -> None:
        """Clear every group's swap/clients and the chat capacity so the next call rebuilds.

        Live pools are RETIRED through the ``in_flight`` check rather than closed
        outright: ``_with_rediscover`` reaches this on any connection blip, so a
        chat proxy hiccup must not sever the client another thread is mid-embed or
        mid-stream on (a streamed response is handed out after the retry returns,
        and failures past the first frame are not retried). Idle clients close now,
        busy ones stay retired for a later pass.

        *close_all* is the terminal-shutdown path, where nothing will read again and
        whatever remains must actually be closed. Any other drop runs in a hold of
        ``_lock`` that found no fleet work: a reload or a build owns the map while it
        runs, and a drop inside its drain would orphan the groups it keeps.
        """
        doomed: list[LlamaServerClient] = []
        with self._lock:
            live = [client for pool in self._clients.values() for client in pool]
            pools = [(self._role_dir(role), pool) for role, pool in self._clients.items()]
            self._swaps = {}
            self._launches = {}
            self._role_group = {}
            self._group_dirs = {}
            self._clients = {}
            self._low_memory = {}
            # No group is left to have failed: the next build records its own result.
            self._reload_failed = False
            if close_all:
                doomed = live + self._retiring_clients
                self._retiring_clients = []
            else:
                self._retire_clients(live)
                for engine_dir, pool in pools:
                    for client in pool:
                        self._use_dir_while_busy(client, engine_dir)
            # The groups' uses end after the retired clients took theirs.
            ended = list(self._group_uses.values())
            ended += [self._client_uses.pop(c) for c in doomed if c in self._client_uses]
            self._group_uses = {}
            self._chat_slots = 1
            self._chat_ctx = None
            self._chat_ctx_steps = ()
            # A torn-down fleet's load failures describe servers that no longer
            # exist; the next warm records its own.
            self._warm_errors = {}
        # Full teardown: the next build starts from a clean box, so it must
        # re-snapshot memory rather than plan against this boot's probe.
        planning.clear_plan_probe()
        release_exited_watchers()
        for client in doomed:
            client.close()
        for use in ended:
            use.end()

    def _require_configured_model(
        self, model: str | None, configured: str, role: WorkerRole
    ) -> None:
        """Reject a per-call model that differs from the server's configured one.

        Vision serves its configured model, and a chat token count counts on the
        served chat model; neither switches the model per call. An empty/None
        ``model`` means "use the configured one" and is always accepted.
        """
        if model and canonical_ref(model) != configured:
            raise for_client(
                ProviderError(
                    configured_model_message(role, configured, model),
                    kind=ProviderErrorKind.BAD_REQUEST,
                )
            )

    def _hold_chat_model(self, model: str | None, cancel: CancelSignal | None = None) -> _ChatHold:
        """Take ``_chat_switch`` with the chat role serving *model*; no model takes no hold.

        A request that names no model gets the model served at that moment. A switch
        waits behind a running switch and then for the running chat requests, both
        within one ``_RELOAD_GAP_WAIT_S``. A set *cancel* ends the request before its
        switch starts to load, never during the load. The hold ends at the request's
        client reservation, or when the caller releases it.
        """
        if not model:
            return _ChatHold(None, self._chat_switch)
        wanted = canonical_ref(model)
        deadline = time.monotonic() + _RELOAD_GAP_WAIT_S
        if not self._chat_switch.acquire(timeout=_RELOAD_GAP_WAIT_S):
            raise for_client(
                ProviderError(_switch_wait_message(wanted), kind=ProviderErrorKind.STARTING)
            )
        hold = _ChatHold(wanted, self._chat_switch)
        try:
            stop_if_set(cancel)
            self._switch_chat_model(wanted, deadline, cancel)
        except BaseException:
            hold.release()
            raise
        return hold

    @contextmanager
    def _chat_model_held(
        self, model: str | None, cancel: CancelSignal | None = None
    ) -> Iterator[_ChatHold]:
        """Hold the chat role on *model* for the block, or until a pick reserves a client."""
        hold = self._hold_chat_model(model, cancel)
        try:
            yield hold
        finally:
            hold.release()

    def _switch_chat_model(
        self, wanted: str, deadline: float, cancel: CancelSignal | None = None
    ) -> None:
        """Serve *wanted* as the chat model of this run; the caller holds ``_chat_switch``.

        The model is a trial until it loaded: the fleet work plans it and the config
        keeps its own chat model. The reload starts only once no chat request runs,
        so the old model's requests end whole; the wait for them ends at *deadline*.
        The config takes the model once it loaded, for this process only, never in
        config.toml. A model the plan refuses, or one that fails to load, raises a
        ``ProviderError`` that names it and the config's model, which the fleet work
        then serves. A chat model write during the trial ends it with a retryable
        error, and the written model is served. If the written model does not load,
        the model that ran before the switch is served.
        """
        with self._lock:
            writes = self._chat_writes
            previous = str(unpinned_config().chat_model)
            if canonical_ref(previous) == wanted and self._chat_serves(wanted):
                return
            before = self._loaded_chat_model()
            ended = self._after_write.ended = threading.Event()
        try:
            self._try_chat_model(wanted, previous, writes, deadline, cancel)
        finally:
            self._end_chat_switch(before, writes, ended)

    def _try_chat_model(
        self,
        wanted: str,
        previous: str,
        writes: int,
        deadline: float,
        cancel: CancelSignal | None = None,
    ) -> None:
        """Load *wanted* as a trial and name it on the config; raises when it is not served."""
        self._wait_chat_idle(wanted, deadline, cancel)
        started = time.monotonic()
        trial = _ChatTrial(wanted)
        try:
            self._load_chat_trial(trial, self._start_chat_trial(trial, writes))
            self._adopt_chat_trial(trial)
        except ProviderError as exc:
            stays = str(unpinned_config().chat_model)
            with self._lock:
                replaced = self._chat_trial is not trial
            # An error of a model that a write put in place of the trial is not the asker's.
            reason = _SWITCH_NOT_APPLIED if replaced else str(exc)
            shown = _SWITCH_NOT_APPLIED if replaced else exc.client_message
            kind = ProviderErrorKind.STARTING if replaced else exc.kind
            raise ProviderError(
                chat_switch_refused_message(wanted, stays, reason),
                kind=kind,
                public_message=chat_switch_refused_message(wanted, stays, shown),
            ) from exc
        finally:
            self._end_chat_trial(trial)
        log.info(
            "Chat model switched from %s to %s in %.1f s",
            previous,
            wanted,
            time.monotonic() - started,
        )

    def _end_chat_switch(self, before: str | None, writes: int, ended: threading.Event) -> None:
        """Keep *before* served if a chat model written during the switch did not load."""
        try:
            if before is not None:
                self._keep_chat_served(before, writes)
        finally:
            with self._lock:
                self._after_write.ended = None
            ended.set()

    def _keep_chat_served(self, before: str, writes: int) -> None:
        """Plan *before* in place of a chat model that was written since *writes* and did not load.

        The config keeps the written model.
        """
        with self._lock:
            seen = self._chat_writes
            work = self._fleet_work
        if seen == writes:
            return
        reason = self._chat_not_loaded(work)
        written = str(unpinned_config().chat_model)
        same = canonical_ref(written) == canonical_ref(before)
        with self._lock:
            if reason is None or same or self._chat_writes != seen:
                return
            notice = chat_model_kept_message(written, before, reason.client_message)
            self._after_write.kept = _KeptChat(before, notice)
            work = self._want_pass()
        log.warning("%s", chat_model_kept_message(written, before, str(reason)))
        self._join_quietly(work)

    def _chat_not_loaded(self, work: DaemonCall[None] | None) -> ProviderError | None:
        """Why no chat model answers once *work* and its load end; None when one answers.

        None also while the engines still start, when nothing is known yet.
        """
        try:
            self._await_chat_load(work)
        except ProviderError as exc:
            return None if exc.kind is ProviderErrorKind.STARTING else exc
        with self._lock:
            loaded = self._chat_answers()
        return None if loaded else self._chat_load_failure()

    def _await_chat_load(self, work: DaemonCall[None] | None) -> None:
        """Wait for *work*, for the chat clients and for the load that the work started."""
        if work is not None:
            self._join_fleet_work(work)
        self._require_clients(WorkerRole.CHAT)
        with self._lock:
            warm = self._warm_thread
        if warm is not None:
            warm.join()

    def _join_quietly(self, work: DaemonCall[None] | None) -> None:
        """Wait for *work*; a failure is logged, and the fleet work goes on to the next plan."""
        try:
            if work is not None:
                self._join_fleet_work(work)
        except Exception as exc:
            log.warning("The chat model did not start after a switch ended: %s", exc)

    def _chat_answers(self) -> bool:
        """Whether a chat client is healthy. Caller holds ``_lock``."""
        return any(client.healthy for client in self._clients.get(WorkerRole.CHAT, ()))

    def _loaded_chat_model(self) -> str | None:
        """The model that every chat launch runs while a chat client answers, else None.

        Caller holds ``_lock``.
        """
        models = {launch.model for launch in self._role_launches(WorkerRole.CHAT)}
        answers = self._chat_answers()
        return min(models) if answers and len(models) == 1 else None

    def _chat_model_in_place(self) -> str | None:
        """The chat model a fleet step plans in place of the config's, or None.

        Caller holds ``_lock``.
        """
        if self._chat_trial is not None:
            return self._chat_trial.model
        return None if self._after_write.kept is None else self._after_write.kept.model

    def chat_write_refusal(self) -> str | None:
        """Why the chat model of the config is not the one served, after a running switch ends."""
        with self._lock:
            ended = self._after_write.ended
        if ended is not None:
            ended.wait(_FLEET_WAIT_S)
        with self._lock:
            return None if self._after_write.kept is None else self._after_write.kept.notice

    def _start_chat_trial(self, trial: _ChatTrial, writes: int) -> DaemonCall[None] | None:
        """Make *trial* the model the fleet work plans, and return the work that plans it.

        Raises the retryable error when a chat model write landed since the switch
        read *writes*: that write is served, not the trial.
        """
        with self._lock:
            if self._chat_writes != writes:
                raise for_client(
                    ProviderError(_SWITCH_NOT_APPLIED, kind=ProviderErrorKind.STARTING)
                )
            self._chat_trial = trial
            self._chat_switching = True
            return self._want_pass()

    def _load_chat_trial(self, trial: _ChatTrial, work: DaemonCall[None] | None) -> None:
        """Wait until the model of *trial* has loaded.

        Raises ``ProviderError`` with the plan's refusal, the engine's load failure, or
        a retryable error when the chat launches run another model, as after a chat
        model write. A write of the trial's own model is refused at the adopt.
        """
        self._await_chat_load(work)
        with self._lock:
            served = bool(self._role_launches(WorkerRole.CHAT)) and self._chat_serves(trial.model)
            loaded = self._chat_answers()
        if not served:
            raise for_client(ProviderError(_SWITCH_NOT_APPLIED, kind=ProviderErrorKind.STARTING))
        if not loaded:
            raise self._chat_load_failure()

    def _adopt_chat_trial(self, trial: _ChatTrial) -> None:
        """Name the loaded model of *trial* on the config, unless a write replaced the trial."""

        def still_wanted() -> bool:
            with self._lock:
                return self._chat_trial is trial

        if not self._adopt_chat_model(trial.model, still_wanted):
            raise for_client(ProviderError(_SWITCH_NOT_APPLIED, kind=ProviderErrorKind.STARTING))
        with self._lock:
            if self._chat_trial is trial:
                # The config names the model now, so its plan is the plan of the trial.
                self._chat_trial = None
                self._after_write.kept = None

    def _end_chat_trial(self, trial: _ChatTrial) -> None:
        """Drop *trial* if it is still the planned model, and wait for the plan without it."""
        work: DaemonCall[None] | None = None
        with self._lock:
            if self._chat_trial is trial:
                self._chat_trial = None
                work = self._want_pass()
        try:
            # The caller hears why the trial ended.
            self._join_quietly(work)
        finally:
            with self._lock:
                self._chat_switching = False

    def _wait_chat_idle(
        self, wanted: str, deadline: float, cancel: CancelSignal | None = None
    ) -> None:
        """Wait until no chat request runs; the caller holds ``_chat_switch``, so none starts.

        Every chat pick takes ``_chat_switch``, so the reload that follows finds no chat
        request to drain or cut. Past *deadline* the request for *wanted* gets the
        still-switching error and the served model stays.
        """
        with self._lock:
            clients = list(self._clients.get(WorkerRole.CHAT, ()))
        self._drain_clients(clients, deadline, cancel)
        stop_if_set(cancel)
        if any(client.in_flight for client in clients):
            raise for_client(
                ProviderError(_switch_wait_message(wanted), kind=ProviderErrorKind.STARTING)
            )

    def _chat_serves(self, wanted: str) -> bool:
        """Whether every chat launch runs *wanted*; true with no launch. Caller holds ``_lock``."""
        launches = self._role_launches(WorkerRole.CHAT)
        return all(canonical_ref(launch.model) == wanted for launch in launches)

    def _chat_pool(
        self, hold: _ChatHold, cancel: CancelSignal | None = None
    ) -> _LivePool[LlamaServerClient]:
        """The chat pool for the request of *hold*; a pick reserves only on its model.

        The first pick ends *hold*. Each pick reads the pool under ``_chat_switch``
        and ``_lock``, and a switch waits until no reservation runs before it
        reloads, so a request never runs on another model. A later pick that finds
        another model served switches back first. A hold with no model takes any
        served model.
        """
        pool = self._live_pool(WorkerRole.CHAT)
        wanted = hold.wanted
        if wanted is None:
            return pool

        def read() -> Sequence[LlamaServerClient]:
            return pool.read() if self._chat_serves(wanted) else ()

        def wait() -> None:
            self._hold_chat_model(wanted, cancel).release()
            pool.wait()

        return _HeldPool(pool.lock, read, wait, hold)

    @overload
    def chat(
        self,
        messages: list[ChatMessage],
        *,
        stream: Literal[False] = False,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ChatResult: ...

    @overload
    def chat(
        self,
        messages: list[ChatMessage],
        *,
        stream: Literal[True],
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ClosableIterator[ChatStreamItem]: ...

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        stream: bool = False,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ChatResult | ClosableIterator[ChatStreamItem]:
        """Route a chat turn to the least-busy chat server.

        Non-streaming returns a :class:`ChatResult` (text, tool calls, finish
        reason); streaming yields :data:`ChatStreamItem` frames. ``--jinja`` on
        the server parses native tool calls, so tool support needs no per-family
        parser here. An *internal* call, one that lilbee makes for itself, gets no
        default sampling value. A set *cancel* ends this request in any phase; an
        engine that it started goes on to load.
        """

        def ask() -> ChatResult:
            return self._open_chat(
                messages,
                stream=False,
                options=options,
                model=model,
                tools=tools,
                tool_choice=tool_choice,
                internal=internal,
                cancel=cancel,
            )

        def ask_stream() -> ClosableIterator[ChatStreamItem]:
            return self._open_chat(
                messages,
                stream=True,
                options=options,
                model=model,
                tools=tools,
                tool_choice=tool_choice,
                internal=internal,
                cancel=cancel,
            )

        if not stream:
            return call_unless_stopped(ask, cancel, name=_CHAT_THREAD)
        return call_unless_stopped(
            ask_stream, cancel, name=_CHAT_THREAD, dispose=lambda late: late.close()
        )

    @overload
    def _open_chat(
        self,
        messages: list[ChatMessage],
        *,
        stream: Literal[False],
        options: dict[str, Any] | None,
        model: str | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        internal: bool,
        cancel: CancelSignal | None,
    ) -> ChatResult: ...

    @overload
    def _open_chat(
        self,
        messages: list[ChatMessage],
        *,
        stream: Literal[True],
        options: dict[str, Any] | None,
        model: str | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        internal: bool,
        cancel: CancelSignal | None,
    ) -> ClosableIterator[ChatStreamItem]: ...

    def _open_chat(
        self,
        messages: list[ChatMessage],
        *,
        stream: bool,
        options: dict[str, Any] | None,
        model: str | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        internal: bool,
        cancel: CancelSignal | None,
    ) -> ChatResult | ClosableIterator[ChatStreamItem]:
        """The reply of one chat request, or its stream once the first frame came."""
        from lilbee.providers.engine_params import chat_options_to_kwargs

        with self._chat_model_held(model, cancel) as hold, self._lazy_warm_scope():
            self._require_clients(WorkerRole.CHAT)
            # Translate options exactly as the in-process path did (validate via
            # LLMOptions, num_predict -> max_tokens, drop num_ctx) so the server
            # honors the same generation settings; a raw passthrough would drop
            # num_predict and leak the load-only num_ctx.
            server_options = chat_options_to_kwargs(options) or None

            def _stream(kept: list[ChatMessage]) -> ClosableIterator[ChatStreamItem]:
                # The first frame is pulled eagerly so a dead proxy fails inside
                # _with_rediscover; a failure past the first frame surfaces to the
                # caller as a retry error, and rediscovery covers the next call.
                return _stream_reserved(
                    self._chat_pool(hold, cancel),
                    lambda client: client.chat_stream_items(
                        kept,
                        tools=tools,
                        tool_choice=tool_choice,
                        options=server_options,
                        with_defaults=not internal,
                        cancel=cancel,
                    ),
                )

            def _answer(kept: list[ChatMessage]) -> ChatResult:
                return _call_reserved(
                    self._chat_pool(hold, cancel),
                    lambda client: reply_of(
                        functools.partial(
                            client.chat_result,
                            kept,
                            tools=tools,
                            tool_choice=tool_choice,
                            options=server_options,
                            with_defaults=not internal,
                            cancel=cancel,
                        ),
                        internal=internal,
                    ),
                )

            served = model or str(active_config().chat_model)
            if stream:
                return self._send_fitted(
                    _stream, messages, tools, options, served, tool_choice, cancel
                )
            return self._send_fitted(_answer, messages, tools, options, served, tool_choice, cancel)

    def chat_with_tools(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]],
        tool_choice: str | dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ChatToolResult:
        """Route a tool-enabled chat turn to the least-busy chat server."""
        ask = functools.partial(
            self._ask_with_tools,
            messages,
            tools=tools,
            tool_choice=tool_choice,
            options=options,
            model=model,
            internal=internal,
            cancel=cancel,
        )
        return call_unless_stopped(ask, cancel, name=_CHAT_THREAD)

    def _ask_with_tools(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]],
        tool_choice: str | dict[str, Any] | None,
        options: dict[str, Any] | None,
        model: str | None,
        internal: bool,
        cancel: CancelSignal | None,
    ) -> ChatToolResult:
        """The reply of one tool-enabled chat request."""
        from lilbee.providers.engine_params import chat_options_to_kwargs

        with self._chat_model_held(model, cancel) as hold, self._lazy_warm_scope():
            self._require_clients(WorkerRole.CHAT)
            server_options = chat_options_to_kwargs(options) or None

            def _answer(kept: list[ChatMessage]) -> ChatToolResult:
                return _call_reserved(
                    self._chat_pool(hold, cancel),
                    lambda client: client.chat_tools(
                        kept,
                        tools=tools,
                        tool_choice=tool_choice,
                        options=server_options,
                        with_defaults=not internal,
                        cancel=cancel,
                    ),
                )

            served = model or str(active_config().chat_model)
            return self._send_fitted(_answer, messages, tools, options, served, tool_choice, cancel)

    def _send_fitted(
        self,
        send: Callable[[list[ChatMessage]], _T],
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
        options: dict[str, Any] | None,
        model: str,
        tool_choice: str | dict[str, Any] | None,
        cancel: CancelSignal | None = None,
    ) -> _T:
        """*send* the turns that fit the window, fewer again when the engine finds them too long.

        *send* raises a refusal before it returns a reply or a stream, so no word has
        reached the caller. The refusal surfaces once the smallest prompt has it.
        """
        kept = self._fit_chat_context(messages, tools, options, model, tool_choice, cancel)
        cuts = 0
        while True:
            try:
                return self._with_rediscover(functools.partial(send, kept), role=WorkerRole.CHAT)
            except PromptTooLongError as refusal:
                shorter = self._cut_refused(
                    kept, tools, options, refusal, smallest=cuts >= _LENGTH_CUTS
                )
                if shorter is None:
                    raise
                log.info("The engine refused the prompt as too long; sending fewer turns")
                kept = shorter
                cuts += 1

    def _cut_refused(
        self,
        sent: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
        options: dict[str, Any] | None,
        refusal: PromptTooLongError,
        *,
        smallest: bool,
    ) -> list[ChatMessage] | None:
        """Fewer turns of the refused prompt *sent*, or None when none can go."""
        if not self._chat_ctx:
            return None
        budget = 0 if smallest else _prompt_budget(self._chat_ctx, options)
        return shorter_window(sent, tools, budget, refusal.prompt_tokens)

    def _fit_chat_context(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
        options: dict[str, Any] | None,
        model: str,
        tool_choice: str | dict[str, Any] | None = None,
        cancel: CancelSignal | None = None,
    ) -> list[ChatMessage]:
        """Drop oldest turns so the prompt fits the served context.

        :func:`fit_chat_window` owns the order: an oversize floor is refused before any
        request, and an engine with a tokenize route is held to its own count of the
        rendered prompt. An engine with no render route is held to the bytes bound.

        A ``num_predict`` reservation larger than the default generation room is
        capped to it, so an agent client that over-reserves keeps its history
        instead of having it evicted; llama-server stops at the context edge
        anyway. A smaller reservation is honored as-is and widens the prompt.
        Raises ``ProviderError(CONTEXT_OVERFLOW)`` only when system messages,
        tools, and the final turn exceed the window even with the capped
        reserve (mapped to a 400 by the chat-completions route).
        """
        # 0/None means the served context is unknown (no chat launch adopted yet);
        # a real per-slot context is always positive, so skip windowing.
        if not self._chat_ctx:
            return messages
        budget = _prompt_budget(self._chat_ctx, options)
        count = self._chat_count(tools, tool_choice, options, cancel)
        try:
            result = fit_chat_window(messages, tools, budget, count)
        except NotImplementedError:
            result = fit_chat_window(messages, tools, budget, None)
        except CountUnavailableError as exc:
            log.debug("Fitting the turns by an estimate: %s", exc)
            # Only the engine refuses a prompt that an estimate finds too long.
            return fit_chat_window(messages, tools, budget, estimated_count(tools)).messages
        if not result.fits:
            raise for_client(
                ProviderError(
                    f"Prompt of about {result.prompt_tokens} tokens exceeds the "
                    f"{budget}-token prompt budget for '{model}' "
                    f"({self._chat_ctx}-token window minus reserve and margin). "
                    "Shorten the conversation or the system prompt.",
                    kind=ProviderErrorKind.CONTEXT_OVERFLOW,
                )
            )
        return result.messages

    def _chat_count(
        self,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        options: dict[str, Any] | None,
        cancel: CancelSignal | None = None,
    ) -> ChatCount | None:
        """The chat engine's count of a rendered prompt, None when its profile has no route.

        With no chat client the count is offered, and asking it reports the missing engine.
        """
        clients = self._clients.get(WorkerRole.CHAT) or []
        if any(client.profile.tokenize_path is None for client in clients):
            return None
        return lambda kept: self._render_count(kept, tools, tool_choice, options, cancel)

    def _render_count(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        options: dict[str, Any] | None,
        cancel: CancelSignal | None = None,
    ) -> int:
        """Tokens the chat server prefills for *messages* with *tools*, template applied."""
        from lilbee.providers.engine_params import chat_options_to_kwargs

        server_options = chat_options_to_kwargs(options) or None
        return self._with_rediscover(
            lambda: _call_reserved(
                self._live_pool(WorkerRole.CHAT),
                lambda client: client.count_chat_prompt_tokens(
                    messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    options=server_options,
                    cancel=cancel,
                ),
            ),
            role=WorkerRole.CHAT,
        )

    @contextmanager
    def _load_recorded(self, role: WorkerRole) -> Iterator[None]:
        """Record a request that fails before *role* loaded."""
        asked = _configured_model_for(role)
        try:
            yield
        except BaseException as exc:
            if not self._request_stopped(exc) and not self.role_ready(role):
                with self._lock:
                    # A switch ends the requests of the model before; the new one did not fail.
                    if _configured_model_for(role) == asked:
                        self._warm_errors[role] = _warm_failure(exc)
            raise

    def _request_stopped(self, exc: BaseException) -> bool:
        """Whether *exc* says nothing of the load: a shutdown, a cancel or an engine not asked."""
        # Only the type of the error tells these ends from a failure; the engine got no
        # request for a route that it does not have, or for a model that it does not serve.
        no_result = (TaskCancelledError, NotImplementedError, EmbeddingModelChangedError)
        stopped = isinstance(exc, no_result) or not isinstance(exc, Exception)
        return stopped or self._shut_down or self._stopped.is_set()

    def _load_answered(self, role: WorkerRole, model: str) -> None:
        """Drop the load failure of *role* if *model*, which runs, is its configured model."""
        with self._lock:
            configured = canonical_ref(_configured_model_for(role))
            if canonical_ref(model) == configured and self._serves_configured(role):
                self._forget_load_failure(role)

    def embed(self, texts: list[str]) -> list[Vector]:
        with self._load_recorded(WorkerRole.EMBED):
            return self._with_rediscover(lambda: self._embed_once(texts), role=WorkerRole.EMBED)

    def _embed_once(self, texts: list[str]) -> list[Vector]:
        return _call_with_failover(self._embed_pool(), lambda client: client.embed(texts))

    def embed_count_key(self) -> Hashable | None:
        """The embed clients' serials; None with no client or with estimated counts."""
        with self._lock:
            clients = self._clients.get(WorkerRole.EMBED, [])
            if not clients or not all(client.counts_tokens for client in clients):
                return None
            return tuple(client.serial for client in clients)

    def count_tokens(self, text: str) -> int:
        """Exact token count of *text* under the embedding model's tokenizer.

        Routes to the embed server's ``/tokenize`` so chunk sizing counts the same
        tokens the embedder consumes, with the same rediscovery retry as embedding.
        """
        with self._load_recorded(WorkerRole.EMBED):
            return self._with_rediscover(lambda: self._count_once(text), role=WorkerRole.EMBED)

    def _count_once(self, text: str) -> int:
        return _call_with_failover(self._embed_pool(), lambda client: client.count_tokens(text))

    def count_chat_text_tokens(self, text: str, cancel: CancelSignal | None = None) -> int | None:
        """Tokens in *text* under the configured chat model's tokenizer, or None.

        Runs against the chat role, not the embed role that :meth:`count_tokens` uses, so
        retrieval budgets with the tokenizer of the model that reads the prompt. None with
        no tokenize route and while another model is served. ``CountUnavailableError``
        when the engine gives no count.
        """
        with self._lock:
            if not self._chat_serves(canonical_ref(str(active_config().chat_model))):
                return None

        def count() -> int | None:
            with self._lazy_warm_scope():
                return self._with_rediscover(
                    lambda: _call_reserved(
                        self._live_pool(WorkerRole.CHAT),
                        lambda client: client.count_chat_text_tokens(text, cancel),
                    ),
                    role=WorkerRole.CHAT,
                )

        return call_unless_stopped(count, cancel, name=_CHAT_THREAD)

    def count_chat_prompt_tokens(
        self,
        messages: list[ChatMessage],
        *,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> int:
        """Tokens the chat server prefills for this prompt, template applied.

        Takes the arguments :meth:`chat` takes and sends the same body. The
        conversation is not fitted to the served window first, so the count
        covers the whole prompt the caller asked about. A count never switches the
        chat model: one that names another model is refused.
        """
        self._require_configured_model(model, str(active_config().chat_model), WorkerRole.CHAT)
        with self._lazy_warm_scope():
            return self._render_count(messages, tools, tool_choice, options)

    def estimate_chat_tokens(self, text: str, *, model: str | None = None) -> int:
        """UTF-8 bytes of *text*: an engine that cannot render a prompt is not asked again."""
        return byte_token_estimate(text)

    def vision_ocr(
        self,
        png_bytes: bytes,
        model: str,
        prompt: str = "",
        *,
        timeout: float | None = None,
        cancel: CancelSignal | None = None,
    ) -> str:
        from lilbee.vision import build_vision_messages, resolve_ocr_prompt

        self._require_configured_model(model, str(active_config().vision_model), WorkerRole.VISION)
        self._serve_vision_on_request()
        # The one fleet check of the call: a failing build surfaces here, never retried.
        self._require_clients(WorkerRole.VISION)
        deadline = _ocr_deadline(timeout)
        pool = self._live_vision_pool(deadline, cancel)
        effective = model or str(active_config().vision_model)
        messages = build_vision_messages(prompt or resolve_ocr_prompt(effective), png_bytes)
        with self._load_recorded(WorkerRole.VISION):
            try:
                return _ocr_dispatch(pool, messages, deadline, cancel)
            except _PageBudgetExhausted:
                raise for_client(
                    ProviderError(
                        "Vision OCR timed out waiting for a free vision slot.",
                    )
                ) from None

    def vision_slot_capacity(self) -> int | None:
        """Total fitted ``--parallel`` slots across the running vision replicas, else None."""
        launches = self._role_launches(WorkerRole.VISION)
        if not launches:
            return None
        return max(1, sum(launch.slots for launch in launches))

    def _live_pool(self, role: WorkerRole) -> _LivePool[LlamaServerClient]:
        """*role*'s clients, read under the lock a reload retires them under.

        A chat pick also takes ``_chat_switch`` first, so no chat request reserves a
        client while a chat model switch waits for the running ones to end.
        """
        lock: AbstractContextManager[object] = (
            _HeldInOrder(self._chat_switch, self._lock) if role is WorkerRole.CHAT else self._lock
        )
        return _LivePool(
            lock, lambda: self._clients.get(role, []), lambda: self._require_clients(role)
        )

    def _embed_pool(self) -> _LivePool[LlamaServerClient]:
        """The embed clients that serve the model the caller's Config names."""
        return _LivePool(self._lock, self._named_embed_clients, self._await_named_embed_clients)

    def _named_embed_clients(self) -> list[LlamaServerClient]:
        """The embed clients of the configured model; caller holds ``_lock``."""
        configured = canonical_ref(_configured_model_for(WorkerRole.EMBED))
        return [
            client
            for client in self._clients.get(WorkerRole.EMBED, [])
            if client.model_ref is None or canonical_ref(client.model_ref) == configured
        ]

    def _await_named_embed_clients(self) -> None:
        """Wait while fleet work can still bring an embed server of the configured model.

        Raises ``EmbeddingModelChangedError`` when the work is over and the server has
        another model. The wait ends at ``_RELOAD_GAP_WAIT_S`` and at a stop of lilbee.
        """
        self._require_clients(WorkerRole.EMBED)
        with self._lock:
            settled = self._reload_done.wait_for(
                lambda: (
                    self._stopped.is_set()
                    or self._fleet_work is None
                    or bool(self._named_embed_clients())
                ),
                _RELOAD_GAP_WAIT_S,
            )
            if not settled:
                self._raise_reload_timeout(WorkerRole.EMBED)
            if self._clients.get(WorkerRole.EMBED) and not self._named_embed_clients():
                raise EmbeddingModelChangedError(_OTHER_EMBED_MODEL)

    def _live_vision_pool(
        self, page_deadline: float | None, cancel: CancelSignal | None = None
    ) -> _LivePool[_VisionReplica]:
        """Vision replicas with fitted slot counts; a pick waits out a reload and never builds.

        A reload wait ends at *page_deadline*, or for a page with no limit at the load budget.
        """
        return _LivePool(
            self._lock,
            lambda: self._vision_replicas(self._clients.get(WorkerRole.VISION, [])),
            lambda: self._await_vision_clients(cancel, page_deadline),
        )

    def _vision_replicas(self, clients: list[LlamaServerClient]) -> list[_VisionReplica]:
        """Each vision client paired with its fitted ``--parallel`` slot count.

        The fitted count can be lower than ``vision_ocr_concurrency`` when memory
        forced a smaller fit; dispatching at the configured ceiling instead
        over-subscribes that server. The configured ceiling applies per replica
        only when no matching launch snapshot exists (a reload can momentarily
        drop it between two reads).
        """
        launches = self._role_launches(WorkerRole.VISION)
        if launches and len(launches) == len(clients):
            return [
                _VisionReplica(client, max(1, launch.slots))
                for client, launch in zip(clients, launches, strict=True)
            ]
        fallback_slots = max(1, active_config().vision_ocr_concurrency)
        return [_VisionReplica(client, fallback_slots) for client in clients]

    def _serve_vision_on_request(self) -> None:
        """Re-plan the fleet with vision for an OCR call that ``ocr`` off left out.

        Only a request that turned OCR on reaches vision OCR while the setting is
        off, so the call itself is the demand. The re-plan is the diff-driven pass
        a vision model change runs: it restarts the groups whose launches change,
        which includes chat where chat and vision share one group. A failed
        re-plan drops the grant, so the next page tries again.
        """
        ref = str(active_config().vision_model)
        if not ref:
            return
        with self._vision_request_lock:
            if planning.vision_role_wanted(ref):
                return
            planning.grant_vision_on_request()
            try:
                self._dispatch_reload(wait=True)
            except BaseException:
                planning.revoke_vision_on_request()
                # Work that read the grant can still end with a vision role; this write
                # stays wanted past that work, so a further pass plans without it.
                self._dispatch_reload(wait=False)
                raise

    # PDF/image OCR now runs inside xberg via the registered lilbee-vision
    # backend (see data.extract.backends.vision_ocr); this provider only exposes
    # single-image vision_ocr, which that backend calls.

    def rerank(self, query: str, candidates: list[str]) -> list[float]:
        with self._load_recorded(WorkerRole.RERANK):
            return self._with_rediscover(
                lambda: self._rerank_once(query, candidates), role=WorkerRole.RERANK
            )

    def _rerank_once(self, query: str, candidates: list[str]) -> list[float]:
        pool = self._live_pool(WorkerRole.RERANK)
        return _call_with_failover(pool, lambda client: client.rerank(query, candidates))

    # --- model management: registry / GGUF reads, no running server needed ---

    def supports_rerank(self) -> bool:
        """Report whether the engine serves the rerank role."""
        try:
            engine = self._engines()[WorkerRole.RERANK]
        except (ProviderError, KeyError):
            return False
        return serves(engine, WorkerRole.RERANK)

    def list_models(self, *, server: LocalServerSpec | None = None) -> list[str]:
        """List installed models from the registry, which no *server* lists."""
        return installed_model_refs() if server is None else []

    def list_chat_models(self, provider: str) -> list[str]:
        """The local engine has no frontier-provider catalog; always ``[]``."""
        del provider
        return []

    def pull_model(self, model: str, *, on_progress: Callable[..., Any] | None = None) -> None:
        """Not supported directly: ``lilbee.catalog`` handles GGUF downloads."""
        del on_progress
        raise for_client(
            NotImplementedError(
                f"The local engine cannot pull model '{model}'. Download GGUF files through "
                + remedy(Step.DOWNLOAD_GGUF, "the catalog or 'lilbee model pull'")
                + "."
            )
        )

    def show_model(self, model: str) -> dict[str, Any] | None:
        """Return model metadata from GGUF headers, or ``None`` if unresolved."""
        from lilbee.providers.engine_params import resolve_model_path
        from lilbee.providers.gguf_meta import read_gguf_metadata

        try:
            path = resolve_model_path(model)
        except ProviderError:
            return None
        return read_gguf_metadata(path)

    def get_capabilities(self, model: str) -> list[str]:
        """Return the capabilities of the chat model served from the local files.

        Cross-encoder rerank GGUFs report ``["rerank"]`` (they cannot generate).
        The configured chat model also reports ``vision`` when its server launched
        with a vision projector. Every other model reports ``["completion"]``.
        """
        from lilbee.catalog import is_rerank_ref

        if model and is_rerank_ref(model):
            return ["rerank"]
        if self._chat_launched_with_projector(model):
            return ["completion", VISION_CAPABILITY]
        return ["completion"]

    def _chat_launched_with_projector(self, model: str) -> bool:
        """Whether the chat server for *model* runs with ``--mmproj``, as launched."""
        if not model or canonical_ref(model) != str(active_config().chat_model):
            return False
        self._ensure_fleet((WorkerRole.CHAT,))
        return any(FLAG_MMPROJ in launch.argv for launch in self._role_launches(WorkerRole.CHAT))

    def supports_tools(self, model_ref: str) -> bool:
        """True iff *model_ref*'s GGUF chat template references tool tokens.

        The server parses native tool calls via ``--jinja``; a template that
        declares tools is the signal that the model was trained to emit them.
        Cached on ``(path, mtime, size)`` so a tool-bearing chat doesn't re-read the
        GGUF header each request; a re-quantised file at the same path
        invalidates because its mtime or size changes. A model folder has no GGUF
        header, so it passes to its engine, and raises ``NoEngineError`` when
        no installed engine loads it.
        """
        from lilbee.providers.engine_params import resolve_model_path

        try:
            path = resolve_model_path(model_ref)
        except (ProviderError, OSError):
            log.debug("supports_tools: resolve_model_path failed for %s", model_ref, exc_info=True)
            return False
        if path.is_dir():
            self._adopt_engine(WorkerRole.CHAT)
            return True
        return _template_supports_tools(path)

    def warm_up_pool(self) -> None:
        """Pre-load every configured role off the caller's thread (idempotent).

        Starting the swap and loading each role's model (seconds on a cold large
        model) runs on a background thread and this returns at once: the eager-start
        at TUI mount must not freeze the UI. The spawn listeners fire per role as it
        loads, so the UI shows progress. A second call while warm-up is in flight
        (or once the fleet is up) is a no-op.
        """
        with self._lock:
            if self._eager_warm_running() or self._shut_down:
                return
            # A fleet planned for fewer roles than the warm covers is not yet warm.
            fleet_up = bool(self._swaps) and self._asked_roles >= _ALL_ROLES
        # A live swap whose model llama-swap idle-unloaded (its ttl stops only the
        # llama-server child, leaving the swap handle in _swaps) reports its role
        # cold. Re-warm so a prompt sent into that gap drives llama-swap's
        # on-demand reload; bailing on "swaps exist" alone stranded every later
        # prompt on a stale not-ready. A fully-loaded fleet still short-circuits.
        # The probe runs off the lock (role_ready may hit the proxy).
        if fleet_up and self._roles_ready():
            return
        with self._lock:
            if self._eager_warm_running() or self._shut_down:
                return
            previous = self._warm_thread
            try:
                self._start_warm("fleet-warm-up", self._warm_up_blocking)
            finally:
                # An interrupt can land after the thread runs; it still guards the next call.
                if self._warm_thread is not previous:
                    self._eager_warm = self._warm_thread

    def _start_warm(self, name: str, target: Callable[[], None]) -> None:
        """Run *target* on a daemon thread after the previous warm ends; caller holds ``_lock``."""
        # The warm reads the context of the call that starts it: a library
        # call's Config names its models.
        thread = threading.Thread(
            target=contextvars.copy_context().run,
            args=(self._run_after, self._warm_thread, target),
            name=name,
            daemon=True,
        )
        try:
            thread.start()
        finally:
            # An interrupt can land after the thread is running; shutdown must still join it.
            if thread.ident is not None:
                self._warm_thread = thread

    @shared_work()
    def _run_after(self, previous: threading.Thread | None, target: Callable[[], None]) -> None:
        """Run *target* once *previous* ends, unless shutdown latched while it waited."""
        if previous is not None:
            previous.join()
        if self._shut_down:
            return
        target()

    def _roles_ready(self) -> bool:
        """Whether every configured role's upstream is loaded (fleet fully warm)."""
        with self._lock:
            roles = list(self._role_group)
        return bool(roles) and all(self.role_ready(role) for role in roles)

    def _warm_up_blocking(self) -> None:
        """Start the fleet and pre-load every role on a background thread.

        Runs on a daemon thread with no caller to catch failures, so a startup
        error is logged and swallowed: a role that can't load surfaces a
        user-facing ProviderError on the next call, not a thread traceback.

        The tracker is stamped STARTING before the fleet spawn so surfaces
        show the engine coming up from the first moment (spawn plus health
        check takes seconds and previously reported nothing), and stamped
        ERROR with the real reason when the warm fails before the chat warm
        proper begins.
        """
        lease = WarmLease()
        try:
            self._warm_tracker.begin(lease, str(active_config().chat_model))
            self._ensure_fleet(_ALL_ROLES, bounded=False)
            self._preload_roles()
            self._finalize_warm_if_chat_never_ran()
        except Exception as exc:
            if isinstance(exc, RuntimeError) and sys.is_finalizing():
                # A fast CLI exit can tear down the interpreter while this daemon
                # thread is still warming; the process is leaving, so drop it quietly.
                log.debug("Engine warm-up abandoned during interpreter shutdown: %s", exc)
            else:
                # A warm-up failure is handled (roles lazy-load on first use), so
                # keep the full traceback at debug: a WARNING carrying exc_info
                # reads like a crash for a condition the next real call recovers
                # from.
                log.warning("Engine warm-up failed: %s", exc)
                log.debug("Engine warm-up failure detail.", exc_info=True)
            self._fail_warm_unless_ready(exc)
        finally:
            lease.release()

    def _fail_warm_unless_ready(self, cause: BaseException) -> None:
        """Stamp the warm tracker ERROR unless the chat warm already finished.

        A failure in a later role's preload must not clobber a chat warm that
        reached READY; every earlier failure leaves the tracker mid-phase,
        where surfaces would spin forever and the prompt path could not name
        the reason.
        """
        snapshot = self._warm_tracker.snapshot()
        if snapshot is None or snapshot.phase is not WarmPhase.READY:
            self._warm_tracker.fail(
                split_text(str(cause), client_message_of(cause)), _model_advice(cause)
            )

    def _finalize_warm_if_chat_never_ran(self) -> None:
        """Terminate the early STARTING stamp when no chat instance was placed.

        ``_warm_chat_role`` always ends in READY or ERROR when it runs, so a
        snapshot still on STARTING after a successful preload means the plan had
        no chat instance. A chat model that isn't installed, one whose launch the
        plan refused for an unusable window, and one with no engine to run it all
        fail the warm with a user-facing reason so the prompt path renders
        "failed to load" instead of spinning a "not ready" retry that can never
        succeed; any other reason (a remote-routed chat has no local server to
        warm) clears the stamp.
        """
        snapshot = self._warm_tracker.snapshot()
        if snapshot is None or snapshot.phase is not WarmPhase.STARTING:
            return
        missing = self._skipped_not_installed.get(WorkerRole.CHAT)
        if missing is not None:
            self._warm_tracker.fail(
                f"chat model {clean_display_name(missing)} is not installed", ModelAdvice.PICK
            )
            return
        needs_engine = _chat_needs_local_engine()
        if needs_engine and self._engine_refusal:
            self._warm_tracker.fail(self._engine_refusal)
            return
        refused = self._refused_roles.get(WorkerRole.CHAT)
        if refused is not None:
            self._warm_tracker.fail(refused, ModelAdvice.PICK)
            return
        if needs_engine and (problem := self._engine_problem()) is not None:
            self._warm_tracker.fail(split_text(str(problem), client_words(problem)))
            return
        self._warm_tracker.clear()

    def _preload_roles(self, roles: frozenset[WorkerRole] | None = None) -> None:
        """Issue a cheap request per replica so llama-swap loads each upstream now.

        llama-swap starts an upstream on its first request, so warming sends a
        minimal call to every replica of every role (firing the spawn listeners
        around each role). A per-replica failure is logged and skipped; that replica
        still loads on its first real use. The chat role routes through
        :meth:`_warm_chat_role` so a launcher gets granular progress. *roles*
        narrows the warm to just those roles (a reload warms only what restarted).

        Roles on separate devices warm concurrently: chat is the long pole (a
        large model's load dominates), so the light roles load alongside it
        instead of before it. Roles whose launches pin overlapping devices warm
        one at a time instead, chat last: two engines loading into the same
        card at once race each other for VRAM, and the loser's first load can
        OOM even though both fit once settled.
        """
        with self._lock:
            pools = {
                role: list(clients)
                for role, clients in self._clients.items()
                if roles is None or role in roles
            }
            listeners = (tuple(self._on_spawning), tuple(self._on_spawned))
            device_sets = _role_device_sets(
                launch for launches in self._launches.values() for launch in launches
            )

        calls = [
            DaemonCall(
                # One context copy per chain: a context runs on one thread at a time.
                functools.partial(
                    contextvars.copy_context().run, self._warm_chain, chain, pools, listeners
                ),
                name=f"fleet-preload-{'+'.join(role.value for role in chain)}",
            )
            for chain in _warm_chains(list(pools), device_sets)
        ]
        # Every chain finishes before the first chain's error, in chain order, is raised.
        for call in calls:
            call.wait()
        for call in calls:
            call.result()

    def _warm_chain(
        self,
        chain: list[WorkerRole],
        pools: dict[WorkerRole, list[LlamaServerClient]],
        listeners: tuple[
            tuple[Callable[[WorkerRole], None], ...], tuple[Callable[[WorkerRole], None], ...]
        ],
    ) -> None:
        """Warm *chain*'s roles one at a time; every role gets its attempt.

        An unexpected error warming one role must not rob the roles behind it of
        their warm, so the first error is re-raised only after the chain finishes.
        """
        on_spawning, on_spawned = listeners
        first_exc: Exception | None = None
        for role in chain:
            warmed = False
            _tell_listeners(on_spawning, role)
            try:
                if role is WorkerRole.CHAT:
                    warmed = self._warm_chat_role(pools[role])
                else:
                    warmed = self._warm_role_clients(role, pools[role])
            except Exception as exc:
                first_exc = first_exc or exc
            _tell_listeners(on_spawned, role)
            if warmed:
                # A replica that failed its warm was marked unhealthy, so it is not read.
                self._read_reports(role, [client for client in pools[role] if client.healthy])
        if first_exc is not None:
            raise first_exc

    def _warm_role_clients(self, role: WorkerRole, clients: list[LlamaServerClient]) -> bool:
        """Warm every replica of *role*; return whether at least one loaded.

        A replica that fails to load is reported at warning level with the engine's
        own message (an unsupported architecture, a corrupt file). Warm-up stays
        best-effort, but the failure must not be silent: the role then serves
        nothing, and a caller that never reaches it would otherwise see only an
        unexplained empty answer.
        """
        warmed = False
        self._warm_errors.pop(role, None)
        for client in clients:
            try:
                _warm_role(role, client)
                client.mark_healthy()
                warmed = True
            except Exception as exc:
                # Shutdown closes the client under an in-flight warm request. The
                # model did not fail, so there is nothing to report.
                if self._shut_down:
                    return warmed
                # A replica that cannot load is not routable. Marking it takes it
                # out of the pool so calls go to a sibling on a device that works,
                # instead of every request picking the dead one again. It is a
                # device fault as often as a model one: an adapter that enumerates
                # but cannot allocate fails here and nowhere else. The health flag
                # carries its own cool-down, so a device that recovers rejoins
                # without anything having to remember it was bad.
                client.mark_unhealthy()
                # A new error holds no traceback, so no frame of the load stays alive.
                self._warm_errors[role] = _warm_failure(exc)
                log.warning(
                    "The %s model failed to load: %s",
                    role.value,
                    exc,
                    exc_info=log.isEnabledFor(logging.DEBUG),
                )
        if warmed:
            self._warm_errors.pop(role, None)
            with self._lock:
                swap = self._swap_for(role)
            if swap is not None:
                swap.record_ready()
        return warmed

    def _read_reports(self, role: WorkerRole, loaded: list[LlamaServerClient]) -> None:
        """Start the read of each *loaded* replica's memory report on a daemon thread.

        The load is claimed here, on the caller's thread, so a read begun for an
        older load records nothing. No caller waits for the read itself, so a slow
        engine delays no warm and no request.
        """
        with self._lock:
            swap = self._swap_for(role)
        if swap is None or not loaded:
            return
        read = swap.claim_loaded([client.model_id for client in loaded])
        threading.Thread(
            target=_read_logging_errors,
            args=(read, role),
            name=f"fleet-report-{role.value}",
            daemon=True,
        ).start()

    def _warm_chat_role(self, clients: list[LlamaServerClient]) -> bool:
        """Warm the chat role through read -> load -> ready/fail; return whether one loaded.

        Readiness is decided by whether a warm request actually returned, not by
        re-probing llama-swap (which can transiently report empty right after a
        successful load). The terminal phase is stamped in ``finally`` so an
        unexpected error mid-warm still ends the launcher's progress stream.
        """
        lease = WarmLease()
        warmed = False
        try:
            self._warm_tracker.begin(lease, str(active_config().chat_model))
            self._prewarm_chat_weights()
            self._warm_tracker.loading_engine()
            warmed = self._warm_role_clients(WorkerRole.CHAT, clients)
        finally:
            try:
                if warmed:
                    self._warm_tracker.ready()
                else:
                    failure = self._chat_load_failure()
                    self._warm_tracker.fail(
                        split_text(str(failure), failure.client_message),
                        _model_advice(self._warm_errors.get(WorkerRole.CHAT)),
                    )
            finally:
                lease.release()
        return warmed

    def _lazy_warm_scope(self) -> _LazyWarmScope:
        """Report a request-triggered chat load on the warm tracker.

        The request that finds the chat role cold with no warm in flight owns
        the warm: its lease holds the report, and it stamps READY or ERROR when
        the request ends. An interrupt unwinds the scope, the lease is released and
        the report shows no warm. Concurrent requests share the load and touch
        nothing. The owner reads the report of each chat replica that answered it.
        """
        return _LazyWarmScope(self)

    def _claim_lazy_warm(self, lease: WarmLease) -> bool:
        """Claim the warm under *lease* when the chat role is cold and none runs."""
        with self._lock:
            if self._eager_warm_running():
                return False
        if is_active_warm(self._warm_tracker.snapshot()) or self.role_ready(WorkerRole.CHAT):
            return False
        return self._warm_tracker.claim(lease, str(active_config().chat_model))

    def _settle_lazy_warm(
        self, error: BaseException | None, answered: list[LlamaServerClient]
    ) -> None:
        """Stamp the end of a warm that ran to its end, then read the replicas that answered."""
        if error is not None and not self.role_ready(WorkerRole.CHAT):
            self._warm_tracker.fail(
                split_text(str(error), client_message_of(error)), _model_advice(error)
            )
            return
        if error is None and self._warm_tracker.failure() is not None:
            return  # an answer drops the failure, so no engine answered
        self._warm_tracker.ready()
        with self._lock:
            chat = list(self._clients.get(WorkerRole.CHAT, ()))
        loaded = [client for client in chat if client in answered]
        self._read_reports(WorkerRole.CHAT, loaded)

    def _chat_load_failure(self) -> ProviderError:
        """Why the chat model did not load, with the engine's own reason when it gave one."""
        cause = self._warm_errors.get(WorkerRole.CHAT)
        if cause is None or not str(cause):
            full = shown = "The chat model did not finish loading."
        else:
            lead = "The chat model did not load: "
            full, shown = f"{lead}{cause}", f"{lead}{client_message_of(cause)}"
        return ProviderError(full, kind=ProviderErrorKind.BAD_REQUEST, public_message=shown)

    def _prewarm_chat_weights(self) -> None:
        """Page the chat model's GGUF shards into the OS cache, reporting byte progress.

        Reading the shards before llama-swap loads them does two things: it gives a
        true read-phase percentage for the warm tracker, and it warms the page cache
        so the engine's mmap faults hit memory (a large win on a network filesystem,
        where random mmap faults stalled cold loads). Best-effort: any failure to
        resolve or size the shards (unregistered ref, cache miss, I/O error) is
        skipped, and the model still loads on the warm request.
        """
        try:
            current = active_config()
            shards = ModelRegistry(current.models_dir).shard_paths(str(current.chat_model))
            total = sum(shard.stat().st_size for shard in shards)
        except Exception:
            log.debug("Prewarm skipped; could not resolve chat shards.", exc_info=True)
            return
        if total <= 0:
            return
        keys = [_prewarm_key(shard) for shard in shards]
        if all(key in _PREWARMED_SHARDS for key in keys):
            # Already paged in this boot (e.g. a placement rebuild); the cache is hot.
            self._warm_tracker.reading(total, total)
            return
        done = 0
        self._warm_tracker.reading(0, total)
        chunk = bytearray(_PREWARM_CHUNK_BYTES)
        for index, (shard, key) in enumerate(zip(shards, keys, strict=True)):
            detail = f"shard {index + 1}/{len(shards)}" if len(shards) > 1 else None
            try:
                with shard.open("rb", buffering=0) as handle:
                    while True:
                        # A large model reads for minutes; shutdown must not wait on it.
                        if self._shut_down:
                            return
                        read = handle.readinto(chunk)
                        if not read:
                            break
                        done += read
                        self._warm_tracker.reading(done, total, detail=detail)
                _PREWARMED_SHARDS.add(key)
            except OSError:
                # A partial/locked shard just shortens the read bar; the engine load
                # surfaces any real fault as a user-facing error on the warm request.
                log.debug("Prewarm read of %s stopped early.", shard, exc_info=True)

    def reload_role(self, role: WorkerRole, *, wait: bool = False) -> None:
        """Apply a model/settings change for *role* with current cfg.

        The whole fleet is re-planned, but only the roles whose launches changed
        restart, so the other roles' loaded models stay resident (the diff decides
        what restarts). A vision setting change drops any on-request vision, so the
        plan follows the setting.
        """
        if role is WorkerRole.VISION:
            planning.revoke_vision_on_request()
        self._forget_failures(role)
        self._dispatch_reload(wait=wait, chat_model_write=role is WorkerRole.CHAT)

    def replan_fleet(self, *, wait: bool = False) -> None:
        """Apply a placement or load-setting change with current cfg, restarting only moved roles.

        The fresh plan is diffed per role against the running fleet: a role whose
        launch did not change keeps serving through the change -- moving the
        embedder never unloads a 100GB chat model. When no fleet is up, the next
        use plans fresh, so this returns at once.
        """
        self._dispatch_reload(wait=wait)

    def _dispatch_reload(self, *, wait: bool, chat_model_write: bool = False) -> None:
        """Ask the fleet work to apply current cfg; join it when *wait*.

        With no group up and no work running, this returns at once and the next use
        plans from current cfg. A caller on *wait* returns once the proxies answer
        (a restarted role's model still loads lazily), hears the outcome of the work
        it joined, and hears ``ProviderError`` at ``_FLEET_WAIT_S``; its write stays
        wanted, so the work applies it if it ends with a group up. A *chat_model_write*
        ends the trial of a chat model switch, and a model kept in place of the
        config's, in the same lock hold, so the work plans the written model.
        """
        with self._lock:
            if chat_model_write:
                self._chat_trial = None
                self._after_write.kept = None
                self._chat_writes += 1
            work = self._want_pass()
        if wait and work is not None:
            self._join_fleet_work(work)

    def _want_pass(self) -> DaemonCall[None] | None:
        """Count one write and return the fleet work that applies it; caller holds ``_lock``.

        None with no group up or after a shutdown: the next build reads the config.
        """
        self._writes_wanted += 1
        work = self._fleet_work
        if work is None and self._swaps and not self._shut_down:
            work = self._start_fleet_work()
        return work

    def _rebind_or_overflow(self) -> list[WorkerRole]:
        """Re-acquire a bound engine after a config change; runs as a step of the fleet work.

        A provider that only binds owns none of its groups and cannot restart them; so
        does one whose reload changes a group it binds (it may own other groups, which
        this step drops too). Restarting "in place" would spawn a duplicate fleet
        into the shared slot (a bound manager's ``shutdown`` only detaches, leaving
        the incumbent resident) and size it blind against VRAM the incumbent still
        holds. Instead drop every binding and this process's membership, then re-run
        the acquisition ladder: it rebinds to the reconfigured shared engine, builds
        fresh in the machine slot if we were its last user, or overflows to a private
        engine sized against a fresh probe. Returns the roles now served (to preload).
        """
        from lilbee.core.config import active_config

        with self._lock:
            groups = list(self._swaps)
        # The change uses every held dir until the release step, which stops the
        # engine of a dir this process leaves last.
        with self._dirs_held():
            for group in groups:
                with self._lock:
                    swap = self._drop_group(group)  # also prunes _group_dirs
                if swap is not None:
                    swap.shutdown()  # bound: detaches; the shared engine keeps running
            self._release_engines()  # a shared engine's builder keeps it live; no stop here
        if not self._acquire_engine(active_config().data_root):
            return []
        with self._lock:
            return list(self._role_group)

    def _reload_pass(self, force: frozenset[WorkerRole] = frozenset()) -> None:
        """One re-plan from current cfg, restarting only the groups that changed.

        The fresh plan is diffed per swap group against the launches each running
        group was started with; a group restarts only when its launches differ
        (covers added and removed groups too), so an untouched group's loaded model
        stays resident through a placement or per-role model change. *force* adds a
        role's group to the restart set even when its plan is unchanged (dead-swap
        recovery). Changed groups stop before the new ones start, so the planned
        VRAM is actually free when the new servers spawn. Runs as a step of the fleet
        work, so a racing shutdown or build can't interleave with the restart and leak
        a live llama-swap holding GPU memory.
        """

        restarted: list[WorkerRole] = []
        # The device list is structural and was captured once at boot, so a
        # card that has since left keeps being planned onto. The memory
        # figures beside it are deliberately not re-taken: this fleet is
        # resident, and charging it against itself is what the snapshot exists
        # to prevent.
        planning.refresh_plan_devices(self._engines())
        with self._lock:
            if self._shut_down:
                # Terminal shutdown landed before this step; a rebuild here would
                # spawn a fleet no live provider owns.
                return
            running = set(self._swaps)
            old = dict(self._launches)
            # A provider that only binds rides another process's engine. One that also
            # started groups (an extension) restarts those in place; a change to a group
            # it only binds ends the pass early and takes the rebind step.
            bound = bool(self._swaps) and all(swap.bound for swap in self._swaps.values())
        if bound:
            # Cannot restart a shared engine's groups in place (that duplicates
            # the fleet into the slot); drop the bindings and re-acquire.
            restarted = self._rebind_or_overflow()
            self._preload_restarted(restarted)
            return
        reload_dir = self._reload_dir()
        # Every drain runs with the build lock free, so a peer can take the lock
        # during the wait. A server that stopped answering drains before the plan.
        # The pass keeps each server it takes out of dispatch and stops that one. A
        # rediscover waits for the fleet work, so the fleet's map holds through a drain.
        owned: dict[SwapGroup, SwapManager] = {}
        drained = self._drain_stuck_groups(force, owned)
        try:
            restarted = self._restart_changed(reload_dir, running, old, force, drained, owned)
        except _BoundGroupChanged:
            self._give_back_clients(drained)
            restarted = self._rebind_or_overflow()
        except BaseException:
            self._give_back_clients(drained)
            raise
        finally:
            with self._lock:
                self._stuck_roles = frozenset()
        self._preload_restarted(restarted)

    def _restart_changed(
        self,
        reload_dir: Path,
        running: set[SwapGroup],
        old: dict[SwapGroup, tuple[InstanceLaunch, ...]],
        force: frozenset[WorkerRole],
        drained: dict[WorkerRole, list[LlamaServerClient]],
        owned: dict[SwapGroup, SwapManager],
    ) -> list[WorkerRole]:
        """Re-plan, drain the changed groups, stop them and start their replacements.

        The plan, the stop and the start are one hold of the build lock, and no hold
        waits for a request. A hold that finds a changed group with a running request
        ends there: the group is out of dispatch, its requests drain with the lock
        free, and the next hold plans again. Each group drains once, so a request
        still running at the drain limit ends when its server stops.

        *drained* holds the clients that ``_drain_stuck_groups`` took out of dispatch,
        and *owned* the servers of their groups; those groups restart whatever the plan
        says. Every group this pass takes out of dispatch adds its server to *owned*,
        and the stop phase stops that server. Returns the restarted roles, or none when
        a shutdown lands during the drain.
        """
        restarted: list[WorkerRole] = []
        stuck = frozenset(drained)
        busy: list[LlamaServerClient] = []
        taken_for_replan: set[SwapGroup] = set()
        while True:
            self._drain_clients(busy, time.monotonic() + _SHUTDOWN_WORK_WAIT_S)
            # Serialize the reload against peer acquisitions with the same
            # cross-process lock a build takes. Without it, this reap_stale can kill
            # a peer's swap that is spawned but not yet answering its proxy, and the
            # stop-then-spawn gap lets a peer's ladder see a half-stopped slot and
            # build a second fleet into the same dir, double-allocating VRAM.
            with build_lock(reload_dir):
                # Reap dead engines in our dirs before re-planning, as a build would.
                _reap_stale_engines(reload_dir)
                origin = self._stamp_origin()
                # A planning failure (a missing engine binary, a wedged GPU probe, an
                # unusable CUDA runtime) propagates: the change was not applied, and a
                # caller that wrote the choice must hear that. The raise lands before
                # the stop phase, so a running fleet is left intact rather than half
                # torn down.
                if not running:
                    # Nothing loaded (a resurrect after a failed pass): the box is
                    # clean, so refresh the plan snapshot like a first build would.
                    planning.capture_plan_probe(self._engines())
                engines = self._engines()
                plan = planning.plan_all_launches(engines=engines, roles=self._asked())
                # Keep the skip reasons in step with the fresh plan.
                self._skipped_not_installed = dict(plan.skipped_not_installed)
                self._refused_roles = dict(plan.refused_roles)
                new = _launches_by_group(plan)
                # A group restarts when its launches changed OR its running/planned
                # presence disagrees (covers a group the new plan drops or adds).
                replanned = {
                    group
                    for group in running | set(new)
                    if (group in running) != (group in new)
                    or _launch_moves(old.get(group, ()), new.get(group, ()))
                }
                # A group that a plan of this pass replaced left dispatch for that
                # plan, so its requests get the reload line even when a later plan
                # no longer differs.
                taken_for_replan |= replanned
                changed = (
                    replanned | {group_for(role, plan.co_tenants) for role in force} | set(owned)
                )
                with self._lock:
                    if changed & {g for g, swap in self._swaps.items() if swap.bound}:
                        raise _BoundGroupChanged
                with self._lock:
                    self._reload_owed = frozenset(
                        role for group in changed & set(new) for role in _by_role(list(new[group]))
                    )
                    # Every planned role that has no server is in a changed group, so
                    # this pass starts it again and records its own failures.
                    self._failed_starts = {}
                    self._warm_errors = {
                        role: error
                        for role, error in self._warm_errors.copy().items()
                        if role not in self._reload_owed
                    }
                    busy = [
                        client
                        for client in self._take_out_of_dispatch(changed, drained, owned)
                        if client.in_flight
                    ]
                    self._reload_done.notify_all()
                if busy:
                    continue
                self._log_dropped_groups(changed, old, new)
                # The pass keeps the stopped groups' uses of their dir through its
                # last start, so the dir stays held while no group runs in it. Its
                # own use holds the dir when no group ran there, as after a failed pass.
                stopped = self._stop_groups(changed, taken_for_replan, stuck, drained, owned)
                try:
                    stopped.append(self._hold_and_use(reload_dir))
                    # Start phase: spawn the changed groups present in the new plan.
                    to_start = sorted(changed & set(new), key=lambda g: g.value)
                    started = self._start_changed_groups(
                        reload_dir, to_start, plan, running, engines=engines, origin=origin
                    )
                    if started is None:
                        return []
                    restarted.extend(started)
                    self._restamp_kept(running - changed, origin)
                    return restarted
                finally:
                    for use in stopped:
                        use.end()

    def _start_changed_groups(
        self,
        reload_dir: Path,
        to_start: list[SwapGroup],
        plan: planning.FleetPlan,
        running: set[SwapGroup],
        *,
        engines: Mapping[WorkerRole, EngineAdapter],
        origin: PlanOrigin,
    ) -> list[WorkerRole] | None:
        """Start or join each group of *to_start*; ``None`` when a shutdown ends it."""
        new = _launches_by_group(plan)
        roles: list[WorkerRole] = []
        spawned: list[InstanceLaunch] = []
        for index, group in enumerate(to_start):
            with self._lock:
                if self._shut_down:
                    # A shutdown during the drain: a server started now has no owner.
                    return None
            group_launches = list(new[group])
            try:
                if group in running or not self._bind_live_peer(reload_dir, group, group_launches):
                    spawned += group_launches
                    short = self._warn_low_memory(plan, spawned, group_launches)
                    self._start_reloaded_group(
                        reload_dir,
                        group,
                        group_launches,
                        engines=engines,
                        origin=origin,
                        peers=_peer_launches(new, group),
                        short=short,
                    )
            except Exception as exc:
                self._record_failed_starts(to_start[index:], new, exc)
                raise
            roles.extend(_by_role(group_launches))
        return roles

    def _stop_groups(
        self,
        changed: set[SwapGroup],
        replanned: set[SwapGroup],
        stuck: frozenset[WorkerRole],
        drained: dict[WorkerRole, list[LlamaServerClient]],
        owned: dict[SwapGroup, SwapManager],
    ) -> list[_DirUse]:
        """Stop the *changed* groups, so their VRAM is free before a replacement spawns.

        The clients in *drained* have drained already. Each leaves *drained* with the
        error line of its restart, so a request still running on one ends with that
        line when its server stops. A client stays open until its own group stops: if
        a stop raises, the pass gives the clients of the later groups back to dispatch.
        The server stopped is the one in *owned*, which the pass took with the group.

        Returns the stopped groups' uses of their dir, which the caller ends after its
        start phase; a stop that raises ends them first.
        """
        stopped: list[_DirUse] = []
        try:
            for group in sorted(changed, key=lambda g: g.value):
                with self._lock:
                    for role in [r for r, g in self._role_group.items() if g is group]:
                        message = _cut_message(
                            role,
                            stuck=role in stuck,
                            replanned=group in replanned,
                            switching=self._chat_switching,
                        )
                        for client in drained.pop(role, []):
                            client.restart_message = message
                    later = [client for pool in drained.values() for client in pool]
                    use = self._group_uses.pop(group, None)
                    if use is not None:
                        stopped.append(use)
                    self._drop_group(group, keep_open=later)
                    swap = owned.pop(group, None)
                if swap is not None:
                    swap.shutdown()
        except BaseException:
            for use in stopped:
                use.end()
            raise
        return stopped

    def _start_reloaded_group(
        self,
        reload_dir: Path,
        group: SwapGroup,
        launches: list[InstanceLaunch],
        *,
        engines: Mapping[WorkerRole, EngineAdapter],
        origin: PlanOrigin,
        peers: list[InstanceLaunch],
        short: Mapping[WorkerRole, LowFreeMemory],
    ) -> None:
        """Start *group* in *reload_dir* with its own server and adopt it."""
        swap = SwapManager(reload_dir, group)
        lifetime = _engine_lifetime(reload_dir)
        with _START_LOCK:
            swap.start(
                launches,
                engines=engines,
                ttl_seconds=_warm_ttl_seconds(
                    lifetime,
                    reload_dir,
                    hold_warm_for_session=self._hold_warm_for_session,
                ),
                lifetime=lifetime,
                origin=origin,
                peers=peers,
            )
        with self._lock:
            self._adopt_group(group, swap, launches)
            self._set_group_dir(group, reload_dir)
            self._low_memory = {**self._low_memory, **short}

    def _record_failed_starts(
        self,
        unstarted: list[SwapGroup],
        new: dict[SwapGroup, tuple[InstanceLaunch, ...]],
        exc: Exception,
    ) -> None:
        """Record the roles of the *unstarted* groups with *exc* as the cause of the failed start.

        These groups have no server now, so a request for one of their roles starts it again.
        """
        with self._lock:
            for group in unstarted:
                for role in _by_role(list(new[group])):
                    self._failed_starts[role] = exc

    def _drain_stuck_groups(
        self, force: frozenset[WorkerRole], owned: dict[SwapGroup, SwapManager]
    ) -> dict[WorkerRole, list[LlamaServerClient]]:
        """Take the groups of the *force* roles that stopped answering out of dispatch, and drain.

        A timeout on such a server means it is stuck, and the requests behind it often
        wait on it too, so the drain ends at the drain limit, as for a dead-server
        rebuild. It runs before the pass takes the build lock. New requests wait for
        the new server. The clients are retired as a reload retires them, so a cancel
        and a shutdown reach their requests during the drain. Returns the clients by
        role; the servers of their groups go into *owned*.
        """
        drained: dict[WorkerRole, list[LlamaServerClient]] = {}
        with self._lock:
            groups = {
                self._role_group[role]
                for role in force
                if self._forced_roles.get(role) and role in self._role_group
            }
            taken = self._take_out_of_dispatch(groups, drained, owned)
            self._stuck_roles = frozenset(drained)
        self._drain_clients(taken, time.monotonic() + _SHUTDOWN_WORK_WAIT_S)
        return drained

    def _take_out_of_dispatch(
        self,
        groups: set[SwapGroup],
        drained: dict[WorkerRole, list[LlamaServerClient]],
        owned: dict[SwapGroup, SwapManager],
    ) -> list[LlamaServerClient]:
        """Move the clients of *groups* from dispatch into *drained*; return the moved ones.

        Caller holds ``self._lock``. A role already in *drained* is left alone, so a
        group drains once. A pick reserves its client under the same lock, so a
        moved client gets no new request. The clients join the retired list, where a
        cancel and a shutdown reach them, and no earlier retired client is closed
        here: a pass that fails gives the clients of *drained* back to dispatch, so
        the stop phase keeps them open until their own group stops.

        The server of each group goes into *owned*, and the pass stops that server.
        """
        owned.update((group, self._swaps[group]) for group in groups if group in self._swaps)
        taken: list[LlamaServerClient] = []
        for role in [r for r, g in self._role_group.items() if g in groups and r not in drained]:
            drained[role] = self._clients.pop(role, [])
            taken.extend(drained[role])
            for client in drained[role]:
                self._use_dir_while_busy(client, self._role_dir(role))
        self._retiring_clients = self._retiring_clients + taken
        return taken

    def _give_back_clients(self, drained: dict[WorkerRole, list[LlamaServerClient]]) -> None:
        """Put *drained* clients back in dispatch after a pass that failed before its stop phase.

        A failed pass leaves the running fleet as it was; the next timeout restarts again.
        The clients leave the retired list, so no later retire closes them in use. A role
        that left the fleet meanwhile keeps its clients retired, for a later close.
        """
        with self._lock:
            for role, pool in drained.items():
                if role in self._role_group:
                    self._retiring_clients = [c for c in self._retiring_clients if c not in pool]
                    for client in pool:
                        client.notify_when_idle(None)
                        use = self._client_uses.pop(client, None)
                        if use is not None:
                            use.end()
                    self._clients[role] = pool

    def _drain_clients(
        self, clients: list[LlamaServerClient], until: float, cancel: CancelSignal | None = None
    ) -> None:
        """Wait until *clients* run no request, the time *until* passes, or a shutdown starts.

        A set *cancel* ends the wait with ``TaskCancelledError``.
        """
        for client in clients:
            while True:
                stop_if_set(cancel)
                with self._lock:
                    if self._shut_down:
                        return
                remaining = max(0.0, until - time.monotonic())
                if client.wait_idle(min(remaining, _DRAIN_POLL_S)) or remaining == 0.0:
                    break

    def _restamp_kept(self, kept: set[SwapGroup], origin: PlanOrigin) -> None:
        """Record *origin* on the *kept* groups: their plan matches the file, so no peer waits."""
        with self._lock:
            swaps = [self._swaps[group] for group in kept if group in self._swaps]
        for swap in swaps:
            try:
                swap.restamp(origin)
            except OSError as exc:
                # Best effort: the restamp only lets waiting peers stop sooner. On Windows a
                # peer that holds the state file open makes the write fail.
                log.warning(
                    "Could not record the new config on a running engine group (%s); "
                    "waiting peers use their time limit instead.",
                    exc,
                )

    @staticmethod
    def _log_dropped_groups(
        changed: set[SwapGroup],
        old: dict[SwapGroup, tuple[InstanceLaunch, ...]],
        new: dict[SwapGroup, tuple[InstanceLaunch, ...]],
    ) -> None:
        """Log what moved in each restarted group's launches, before and after."""
        for group in sorted(changed, key=lambda g: g.value):
            log.debug(
                "Reload restarts group %s: %s",
                group.value,
                _launch_changes(old.get(group, ()), new.get(group, ())),
            )

    def _preload_restarted(self, restarted: list[WorkerRole]) -> None:
        """Load the restarted roles' models off-thread (a no-op for none).

        llama-swap spawns an upstream on its first request, so the reload returns
        once the proxies answer and the UI's spawn listeners track the model loads.
        """
        if not restarted:
            return
        with self._lock:
            if self._shut_down:
                return
            self._start_warm(
                "fleet-reload-warm",
                functools.partial(self._preload_roles, roles=frozenset(restarted)),
            )

    def add_spawn_listener(
        self,
        *,
        on_spawning: Callable[[WorkerRole], None] | None = None,
        on_spawned: Callable[[WorkerRole], None] | None = None,
    ) -> None:
        """Add spawn-lifecycle callbacks; warm-up fires every added one as each role loads."""
        with self._lock:
            if on_spawning is not None:
                self._on_spawning.append(on_spawning)
            if on_spawned is not None:
                self._on_spawned.append(on_spawned)

    def shutdown(self) -> None:
        # The on-request vision grant is process-wide; the next provider starts from the setting.
        planning.revoke_vision_on_request()
        self._shutdown_swap()
