"""Generate one swap group's llama-swap config.

Each group runs behind its own llama-swap process with its own config, so a
reload of one group never touches another's loaded servers. See
docs/internals/engine.md (llama-swap) for the supervisor/proxy design.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from typing import TYPE_CHECKING

from lilbee.providers.fleet.card_scope import HOST_LOCK_NAME, CardKey, card_scope
from lilbee.providers.fleet.engines.base import PORT_SLOT
from lilbee.providers.fleet.launch_gate import (
    ANY_LOCK_FLAG,
    HEALTH_PATH_FLAG,
    LOCK_FLAG,
    STALL_FLAG,
    SWEEP_FLAG,
)
from lilbee.providers.fleet.readback import MEMORY_FLAG, engine_log_env
from lilbee.providers.roles import WorkerRole

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    from lilbee.providers.fleet.engine_key import EngineKey
    from lilbee.providers.fleet.launch import InstanceLaunch

# Prefix of every group name. Without swap one group holds the process's members
# co-resident (a role's replicas); with swap each residency class is a group.
_GROUP_NAME = "lilbee"
# Cold-load ceiling floor per role; the member's weights scale it up from here.
# An embedder's weights stream in seconds, so its floor covers only process start
# and backend init: waiting out a chat-sized ten minutes on a crash-looping or
# wedged embed server holds every ingest caller for that long.
_COLD_LOAD_FLOOR_S: dict[WorkerRole, int] = {
    WorkerRole.CHAT: 600,
    WorkerRole.VISION: 600,
    WorkerRole.RERANK: 600,
    WorkerRole.EMBED: 120,
}
# Conservative cold-load disk rate; a slow network volume streams well under this.
_COLD_LOAD_BYTES_PER_S = 150 * 1024 * 1024
# The wait scales at this fraction of the measured rate when that fraction is below
# the conservative rate: the sample is one short sequential read, and the load maps
# tensors out of order.
_MEASURED_RATE_DIVISOR = 2
# The slowest rate a measured wait uses. A sample that stalls reads as a few KiB/s,
# and the wait it set would never call a hung load failed.
_MIN_MEASURED_BYTES_PER_S = 10 * 1024 * 1024
# The longest wait a measured rate can set. The base wait at the conservative rate
# stays the floor, so a very large model keeps its own longer wait.
_MEASURED_WAIT_CAP_S = 3600
# The longest wait for a load that still makes progress. The launch gate ends a load
# that makes none after its cold-load wait.
_START_CEILING_S = 3600
_LOG_LEVEL = "info"
# The streams llama-swap copies to its stdout, which lilbee writes to the group
# log. The upstream stream is the engines' own output, and it is one setting for
# the whole llama-swap process. It goes in only when a member's engine writes no
# log file of its own (TEI, MLX, OVMS and the other engines that read no log
# variables), and only for a router that reads a list (ROUTER_FLOOR). A
# llama-server also prints every line of its own log to its console, so in a group
# that also holds such an engine, each llama member's output is in both files, at
# trace verbosity for a member that reports its load. A group of llama-servers
# alone keeps upstream off. The http stream (one line per request) never goes in.
_STDOUT_PROXY = "proxy"
_STDOUT_PROXY_AND_UPSTREAM = "proxy,upstream"
# The first llama-swap release that reads a list of streams in logToStdout
# (ParseLogToStdout in internal/config/config.go). v258 and older accept only
# proxy, upstream, both or none, and refuse a list at load, so an older router
# gets proxy alone. No single value copies upstream on both sides: from v259 on,
# "both" also turns on the http stream.
ROUTER_FLOOR = 259
# Matches the --host every server argv binds (adapters); "localhost" would have
# llama-swap dial [::1] first, where another process could hold the same port.
_PROXY_URL_TEMPLATE = "http://127.0.0.1:{port}"
# Shared with the swap manager, whose orphan-server sweep matches this flag's
# value in survivor cmdlines.
PORT_FLAG = "--port"

# llama-swap refuses a request with HTTP 429 once this many are in flight for
# one model (its default is 10), and a request held through a cold load counts.
# One engine serves every lilbee process the user runs (the TUI, serve with its
# HTTP clients, MCP, an ingest run), and llama-server queues requests past its
# slots by itself, so the limit only has to stop runaway load. It is one fixed
# number for every model: it reads no slot count, pool size or other process. It
# covers the reference load of 432 requests in flight (an 8-process fanout, a TUI,
# a server and MCP) with room for 10 processes at httpx's 100 connections each.
CONCURRENCY_LIMIT = 1024
# Part of the engine pin, so a peer never binds an engine launched under another
# contract. Raise it when a launch rule changes. 1: every model carries
# concurrencyLimit. 2: an equal split across cards runs tensor parallel. 3: a swap
# process keeps a residency class loaded together. 4: the llama-swap log holds the
# output of every engine that writes no log of its own, and a --memory launch
# writes its own log at the default verbosity. 5: every model carries the fixed
# CONCURRENCY_LIMIT, and llama-swap starts with an open-file limit that covers it.
# 6: every launch command runs under the launch gate, which holds the lock of each card
# the launch allocates on until the engine answers health. 7: the gate takes a host-wide
# lock around taking its card locks, and a launch that pins no card reads the card list
# when it starts. 8: a chat server is launched with the reasoning limit message. 9: every
# launch runs under the gate with a stall window, and the health timeout is the start ceiling.
# 10: the config holds the key of the start for the router and for each engine with a key
# option, and mistral.rs listens on a port of its own list.
SWAP_CONFIG_REVISION = 10
# The launch gate module (see launch_gate); llama-swap runs it in place of the engine.
GATE_MODULE = "lilbee.providers.fleet.launch_gate"
_DEFAULT_CHECK_ENDPOINT = "/health"
_KEY_CHECK_ENDPOINT = "checkEndpoint"

# llama-swap config keys.
_KEY_API_KEYS = "apiKeys"
_KEY_HEALTH_TIMEOUT = "healthCheckTimeout"
_KEY_LOG_LEVEL = "logLevel"
_KEY_LOG_TO_STDOUT = "logToStdout"
_KEY_MODELS = "models"
_KEY_CMD = "cmd"
_KEY_PROXY = "proxy"
_KEY_TTL = "ttl"
_KEY_CONCURRENCY_LIMIT = "concurrencyLimit"
_KEY_ENV = "env"
_KEY_GROUPS = "groups"
_KEY_SWAP = "swap"
_KEY_EXCLUSIVE = "exclusive"
_KEY_PERSISTENT = "persistent"
_KEY_MEMBERS = "members"


def build_swap_config(
    launches: list[InstanceLaunch],
    member_ports: Mapping[str, int],
    *,
    swap: bool = False,
    ttl_seconds: int = 0,
    engine_logs: Mapping[str, Path],
    key: EngineKey,
    router_reads_streams: bool = True,
    lock_dir: Path | None = None,
    peers: Sequence[InstanceLaunch] = (),
) -> str:
    """Render a llama-swap config (JSON, which is valid YAML) for *launches*.

    Each launch becomes a model whose id is its replica model id and whose
    command is the llama-server argv plus the explicit port from *member_ports*;
    one group holds them behind this group's proxy endpoint. ``swap`` makes one
    group of each residency class (``InstanceLaunch.swap_class``): members of a
    class stay loaded together, and loading a member evicts every other class;
    the default keeps all members co-resident. ``ttl_seconds`` is llama-swap's idle unload
    timer per member; 0 keeps weights loaded forever. Ports are allocated fresh per start (never
    llama-swap's fixed ``startPort`` range) so a previous instance's lingering
    server can't collide with the new fleet's bind.

    ``engine_logs`` maps a model id to the file its engine writes its own log to
    (:func:`lilbee.providers.fleet.readback.engine_log_of`); the caller passes it,
    so a config never comes from a log map that production does not build. A
    launch without ``--memory`` logs at the verbosity that reports what it
    allocated: for an engine without ``GET /memory`` that file is the only
    place those numbers exist, and reading them back is what tells the planner whether its estimate
    held. A ``--memory`` launch serves the numbers over HTTP and logs at the
    default verbosity. A member with no entry writes no file, so llama-swap
    copies its output into the group log instead; without that copy the output
    of a member that fails to start is lost when the group stops. llama-swap
    copies that output from :data:`ROUTER_FLOOR` on. ``router_reads_streams``
    says the router is that release or later; when it is false, the config
    writes the proxy stream alone, which every release reads.

    ``key`` is the key of this start: the router asks for it, and each member's server
    gets it as its option in ``key.options`` says, in a file or in its environment.

    ``lock_dir`` is the folder of the card launch locks. Each launch command then runs
    under the launch gate, which holds the locks of the cards the launch allocates on
    until the engine answers health; without it the command is the bare engine argv.
    ``peers`` are the launches of the other groups, which run in their own llama-swap
    process: they take the same locks, so a launch waits out their loads and the
    health-check timeout covers that wait.
    """
    plan_cards = {
        card for launch in (*launches, *peers) for card in card_scope(launch.env_overrides).cards
    }
    models: dict[str, object] = {}
    for launch in launches:
        port = member_ports[launch.model_id]
        gate = _gate_argv(launch, port, lock_dir, plan_cards)
        option = key.options[launch.model_id]
        entry: dict[str, object] = {
            _KEY_CMD: _command_line([*launch.argv, *option.argv(key.file)], port, gate),
            _KEY_PROXY: _PROXY_URL_TEMPLATE.format(port=port),
            _KEY_TTL: ttl_seconds,
            _KEY_CONCURRENCY_LIMIT: CONCURRENCY_LIMIT,
        }
        env = dict(launch.env_overrides)
        log_path = engine_logs.get(launch.model_id)
        if log_path is not None:
            env.update(engine_log_env(log_path, load_report=MEMORY_FLAG not in launch.argv))
        env.update(option.environ(key.value))
        if env:
            entry[_KEY_ENV] = [f"{name}={value}" for name, value in env.items()]
        entry.update(launch.swap_extras)
        models[launch.model_id] = entry
    config: dict[str, object] = {
        _KEY_API_KEYS: [key.value],
        _KEY_HEALTH_TIMEOUT: health_check_timeout_s(launches, peers),
        _KEY_LOG_LEVEL: _LOG_LEVEL,
        _KEY_LOG_TO_STDOUT: (
            _STDOUT_PROXY_AND_UPSTREAM
            if router_reads_streams
            and any(launch.model_id not in engine_logs for launch in launches)
            else _STDOUT_PROXY
        ),
        _KEY_MODELS: models,
        _KEY_GROUPS: _evicting_groups(launches) if swap else _resident_group(launches),
    }
    return json.dumps(config, indent=2)


def _resident_group(launches: list[InstanceLaunch]) -> dict[str, object]:
    """One group whose members stay loaded together."""
    return {
        _GROUP_NAME: {
            _KEY_SWAP: False,
            _KEY_EXCLUSIVE: False,
            _KEY_PERSISTENT: True,
            _KEY_MEMBERS: [launch.model_id for launch in launches],
        }
    }


def _evicting_groups(launches: list[InstanceLaunch]) -> dict[str, object]:
    """One group per residency class; loading a member unloads every other group."""
    members: dict[str, list[str]] = {}
    for launch in launches:
        members.setdefault(launch.swap_class or launch.model_id, []).append(launch.model_id)
    return {
        f"{_GROUP_NAME}-{name}": {
            _KEY_SWAP: False,
            _KEY_EXCLUSIVE: True,
            _KEY_PERSISTENT: False,
            _KEY_MEMBERS: ids,
        }
        for name, ids in members.items()
    }


def cold_load_timeout_s(weights_bytes: int, role: WorkerRole, read_bytes_per_s: int) -> int:
    """Cold-load wait for one member's weights at its volume's read rate, floored per role.

    *read_bytes_per_s* is the measured read rate of the volume that holds the
    weights, or 0 when it was not measured. The base wait uses the conservative
    disk rate. When half the measured rate is slower (a sample under 300 MiB/s),
    the wait uses that half instead, floored at 10 MiB/s, and stops at one hour.
    The base wait stays the floor, so a measurement never shortens the wait.

    The single source of the scaling formula: the time a load may go without
    progress, the start ceiling and the provider's per-client request timeout
    all derive from it.
    """
    base = max(_COLD_LOAD_FLOOR_S[role], weights_bytes // _COLD_LOAD_BYTES_PER_S)
    if read_bytes_per_s <= 0:
        return base
    rate = max(_MIN_MEASURED_BYTES_PER_S, read_bytes_per_s // _MEASURED_RATE_DIVISOR)
    stretched = min(_MEASURED_WAIT_CAP_S, weights_bytes // rate)
    return max(base, stretched)


def health_check_timeout_s(
    launches: list[InstanceLaunch], peers: Iterable[InstanceLaunch] = ()
) -> int:
    """Longest wait for one member: its start ceiling plus those of the peers it waits for.

    The timeout is proxy-global in llama-swap, so the slowest possible load sets it. A
    member waits for the launch gate while a peer holds a card it allocates on; the
    wait is at most that peer's start. The members of one group never wait for each
    other: replicas pin different cards, and a swap group loads one class at a time.
    """
    waits = [(launch, card_scope(launch.env_overrides)) for launch in peers]
    return max(
        (
            _start_ceiling_s(launch)
            + sum(
                _start_ceiling_s(peer)
                for peer, peer_scope in waits
                if peer_scope.overlaps(card_scope(launch.env_overrides))
            )
            for launch in launches
        ),
        default=_START_CEILING_S,
    )


def cold_load_wait_s(launches: list[InstanceLaunch]) -> int:
    """The longest time one of *launches* may load without progress."""
    return max(map(_stall_window_s, launches), default=max(_COLD_LOAD_FLOOR_S.values()))


def _start_ceiling_s(launch: InstanceLaunch) -> int:
    """Longest one launch may take to start while it makes progress."""
    return max(_START_CEILING_S, _stall_window_s(launch))


def _stall_window_s(launch: InstanceLaunch) -> int:
    """Seconds one launch may load without progress."""
    return cold_load_timeout_s(launch.weights_bytes, launch.role, launch.read_bytes_per_s)


def _command_line(argv: Sequence[str], port: int, gate: Sequence[str] = ()) -> str:
    """Shell command for a member: *gate* words, then the role argv plus its explicit port.

    Quoting must match how llama-swap splits the command back into argv: MS
    rules on Windows (POSIX single quotes would stay literal in the paths and
    the spawn fails with "file does not exist"), POSIX everywhere else.
    """
    slotted = PORT_SLOT in argv
    full = [str(port) if arg == PORT_SLOT else arg for arg in argv]
    if not slotted:
        full += [PORT_FLAG, str(port)]
    full = [*gate, *full]
    return subprocess.list2cmdline(full) if sys.platform == "win32" else shlex.join(full)


def _gate_argv(
    launch: InstanceLaunch, port: int, lock_dir: Path | None, plan_cards: set[CardKey]
) -> list[str]:
    """The launch gate's command line up to the engine argv.

    A launch that allocates on no card (a CPU launch, or Metal) takes no lock. A launch that
    pins no card sees every card: the gate reads the card list when it starts and takes
    the lock of each card that exists, of each card in the plan, and of each card lock
    file in *lock_dir*. Every launch with a lock takes the host-wide lock while it takes them.
    """
    endpoint = launch.swap_extras.get(_KEY_CHECK_ENDPOINT, _DEFAULT_CHECK_ENDPOINT)
    gate = [sys.executable, "-m", GATE_MODULE, PORT_FLAG, str(port), HEALTH_PATH_FLAG, endpoint]
    gate += [STALL_FLAG, str(_stall_window_s(launch))]
    scope = card_scope(launch.env_overrides)
    if lock_dir is None or scope.is_empty:
        return [*gate, "--"]
    cards = plan_cards if scope.every_card else scope.cards
    names = sorted({card.lock_name for card in cards})
    gate += [ANY_LOCK_FLAG, (lock_dir / HOST_LOCK_NAME).as_posix()]
    for name in names:
        gate += [LOCK_FLAG, (lock_dir / name).as_posix()]
    if scope.every_card:
        gate += [SWEEP_FLAG, lock_dir.as_posix()]
    return [*gate, "--"]
