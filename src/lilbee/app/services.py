"""Typed service container: single point of access for all singletons.

All runtime dependencies (provider, store, embedder, reranker, concepts,
clusterer, searcher, worker pool) are created lazily on first call to
``get_services()`` and cached for the process lifetime. Tests call
``reset_services()`` between runs.

``build_services(config)`` is the construction seam: it builds a full container
against an arbitrary Config without touching the process-global singleton. The
library API (:class:`lilbee.Lilbee`) builds one per instance and installs it for
the duration of each call via :func:`services_scope`, so ingest code reaching for
``get_services()`` resolves the caller's container. The override is a ContextVar,
so ``reset_services`` / ``set_services`` / ``peek_services`` (which operate only
on the global singleton) never see it.
"""

from __future__ import annotations

import _thread
import asyncio
import atexit
import concurrent.futures.thread
import logging
import multiprocessing
import os
import queue
import signal
import sys
import threading
import time
import weakref
from collections.abc import Callable, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, NoReturn, TypeVar

from lilbee.runtime.add_registry import AddRegistry
from lilbee.runtime.asyncio_loop import hold_exit, restore_wakeup_fd, saved_wakeup_fd
from lilbee.runtime.cancellation import INTERRUPTED_EXIT_STATUS
from lilbee.runtime.exit_removals import exit_removals

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from lilbee.app.config_follow import ConfigFileFollower
    from lilbee.app.engine_choice import EngineBook
    from lilbee.catalog.hf_client import HfClient
    from lilbee.core.config import Config
    from lilbee.core.profile_files import ProfileStore
    from lilbee.data.store import Store
    from lilbee.data.store.canary import CanaryProbe
    from lilbee.modelhub.model_manager import ModelManager
    from lilbee.modelhub.model_manager.discovery import KnownModelCache
    from lilbee.modelhub.registry import ModelRegistry
    from lilbee.providers.base import LLMProvider
    from lilbee.providers.roles import ChatModelAdopt, WorkerRole
    from lilbee.retrieval.clustering import Clusterer
    from lilbee.retrieval.concepts import ConceptGraph
    from lilbee.retrieval.embedder import Embedder
    from lilbee.retrieval.query import Searcher
    from lilbee.retrieval.reranker import Reranker
    from lilbee.runtime.ingest_lock import IngestLockRegistry
    from lilbee.runtime.progress import DetailedProgressCallback, EventType, ProgressEvent
    from lilbee.sessions import SessionStore


log = logging.getLogger(__name__)

_T = TypeVar("_T")

_SIGNAL_EXIT_BASE = 128

SERVICES_STOPPING_MESSAGE = "lilbee is stopping."


class ServicesStoppingError(RuntimeError):
    """The engine stop has begun; no new container is built."""

    def __init__(self) -> None:
        super().__init__(SERVICES_STOPPING_MESSAGE)


@contextmanager
def logged_services_build(logger: logging.Logger) -> Iterator[None]:
    """Log, on *logger*, why a server does not start when the services build raises.

    Both the HTTP server and the stdio MCP server run their startup build inside this
    block, so a failed build ends the start with the same plain error. A stop signal
    that ends the build with a system exit gets the same stop line as a raised stop.
    """
    try:
        yield
    except (ServicesStoppingError, SystemExit) as exc:
        if isinstance(exc, ServicesStoppingError) or _lifecycle.stop_requested:
            logger.info("A stop arrived during the services build, so the server does not start")
        raise
    except Exception:
        logger.error(
            "The services build failed (the chat-model fill or the build), "
            "so the server does not start",
            exc_info=True,
        )
        raise


def _default_session_store() -> SessionStore:
    """Build the file-backed session store, importing it lazily.

    ``lilbee.sessions`` pulls in the config/catalog import chain, so importing it
    at this module's top would form a cycle during CLI config load.
    """
    from lilbee.sessions import SessionStore

    return SessionStore()


def _default_profile_store() -> ProfileStore:
    """Build the profile store, importing it lazily."""
    # circular: core.config -> catalog (model-ref validator) -> app.services -> core.profile_files
    from lilbee.core.profile_files import ProfileStore

    return ProfileStore()


@dataclass
class CrawlerSyncState:
    """Process-wide sync coordination state (lock + last-run timestamp)."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    last_run: float = 0.0


@dataclass(frozen=True)
class Services:
    """Holds all runtime service instances.

    Inference lifecycle (cancel, per-role reload, spawn notifications) is owned
    by the provider, which manages the llama-server fleet. Services exposes thin
    pass-throughs so callers (Ctrl+C, the chat-stream cancel action, the settings
    and model-bar pickers, the TUI task bar) need not reach into the provider's
    API. ``cancel_inference()`` is the canonical cancel entry point.
    """

    provider: LLMProvider
    engines: EngineBook
    store: Store
    embedder: Embedder
    reranker: Reranker
    concepts: ConceptGraph
    clusterer: Clusterer
    searcher: Searcher
    registry: ModelRegistry
    hf_client: HfClient
    ingest_lock_registry: IngestLockRegistry
    model_manager: ModelManager
    crawler_semaphore: asyncio.Semaphore | None
    crawler_sync_state: CrawlerSyncState
    known_models: KnownModelCache
    session_store: SessionStore = field(default_factory=_default_session_store)
    profile_store: ProfileStore = field(default_factory=_default_profile_store)
    add_registry: AddRegistry = field(default_factory=AddRegistry)
    engine_install_registry: AddRegistry = field(default_factory=AddRegistry)
    """The engine installs that run, keyed by engine name, with the function that stops each."""
    background_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    """The tasks a request starts and outlives; each holds its own reference until it ends."""
    image_ingest_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    """Held by one chat image ingest at a time, from its file check to its file cleanup."""
    background_stopped: threading.Event = field(default_factory=threading.Event)
    """Set by the stop before its first cancel; a background task starts no new work after it."""

    def cancel_background_tasks(self) -> None:
        """Cancel each running background task on its own loop. Safe from any thread.

        A task whose loop is closed ended with it, so there is nothing to cancel.
        """
        self.background_stopped.set()
        for task in tuple(self.background_tasks):
            if not task.done():
                with suppress(RuntimeError):
                    task.get_loop().call_soon_threadsafe(task.cancel)

    def cancel_inference(self) -> None:
        """Interrupt any in-flight generation. Idempotent.

        The fleet engine severs its live chat streams (llama-server stops
        generating when the connection drops); providers with nothing in
        flight treat this as a no-op.
        """
        self.provider.cancel_inference()

    def reload_role(self, role_name: WorkerRole, *, wait: bool = False) -> None:
        """Respawn only *role_name*'s model server so it picks up changed cfg.

        Other roles' servers and any in-flight stream they own are untouched. Use
        when one role-bound model setting changed (e.g. embedding_model). The
        respawn runs off the caller's thread, so this returns immediately, unless
        ``wait=True`` (the caller is already off the event loop and wants to block
        until the new model has loaded).
        """
        self.provider.reload_role(role_name, wait=wait)

    def add_pool_listener(
        self,
        *,
        on_spawning: Callable[[WorkerRole], None] | None = None,
        on_spawned: Callable[[WorkerRole], None] | None = None,
    ) -> None:
        """Subscribe to server spawn lifecycle events.

        Forwards to :meth:`LLMProvider.add_spawn_listener`. The TUI uses this to
        surface "Starting <role>..." / "<role> ready" notifications when a role's
        server (re)spawns (cold start after a non-eager boot, or a reload).
        """
        self.provider.add_spawn_listener(on_spawning=on_spawning, on_spawned=on_spawned)


class _ServicesState:
    """The cached process-global singleton plus the per-task scoped override.

    ``singleton`` is set on first ``get_services()`` call. Concurrency
    contract: creation is serialized by ``_singleton_create_lock`` (several
    worker threads can first-touch services at once, and a duplicate build
    would collide in xberg's process-global backend registry), and the
    Services dataclass is logically immutable post-construction, so concurrent
    reads are safe without a lock. Tests that need a custom container call
    ``set_services(make_mock_services(...))``; ``peek_services()`` is the
    read-only inspector for cleanup fixtures.

    ``override`` shadows the singleton for the entering task: set by
    :func:`services_scope` (the library API's per-call binding), read by
    :func:`get_services`, and invisible to ``reset_services`` /
    ``set_services`` / ``peek_services``, which only touch the singleton.
    """

    def __init__(self) -> None:
        self.singleton: Services | None = None
        self.override: ContextVar[Services | None] = ContextVar(
            "lilbee_services_override", default=None
        )
        # Whether this process is an interactive session (the TUI). Recorded by
        # the interactive entry point before anything builds the container, and
        # read once at build so the provider it creates holds its fleet resident
        # for the session. Build-time intent only; the state that matters after
        # that lives on the provider itself.
        self.interactive: bool = False
        # Where this process shows a library upgrade; each surface sets its own.
        self.on_upgrade: DetailedProgressCallback | None = None
        # This process's one config.toml follower, built by its entry point (the CLI,
        # serve, the stdio MCP server, the TUI); the engine's retry looks it up at each
        # take. None in a process with no entry point, such as a host of the library API.
        self.follower: ConfigFileFollower | None = None
        self.follower_lock = threading.Lock()
        # Every store this process built, so the exit can wait for any library open
        # (the first, the one /reset makes, a lazy one) without each path telling it.
        self.stores: weakref.WeakSet[Store] = weakref.WeakSet()
        self.stores_lock = threading.Lock()
        # Spawn watchers, kept here because each container's provider forgets its own
        # when ``reset_services`` discards it. Taken before ``_reset_swap_lock``.
        self.pool_watchers: list[
            tuple[Callable[[WorkerRole], None] | None, Callable[[WorkerRole], None] | None]
        ] = []
        self.pool_watchers_lock = threading.Lock()
        # Callbacks run once each time ``get_services`` publishes a new container.
        self.built_watchers: list[Callable[[], None]] = []

    def report_upgrade(self, event_type: EventType, event: ProgressEvent) -> None:
        """Pass a library upgrade event to the reporter the surface set last, if any."""
        if self.on_upgrade is not None:
            self.on_upgrade(event_type, event)


_state = _ServicesState()


def _new_store(config: Config, probe: CanaryProbe | None = None) -> Store:
    """Build a Store and record it, so ``wait_for_opens`` sees its open; the one way to make one."""
    from lilbee.data.store import Store

    store = Store(config, on_upgrade=_state.report_upgrade, canary_probe=probe)
    with _state.stores_lock:
        _state.stores.add(store)
    return store


def wait_for_opens(timeout: float) -> bool:
    """Wait up to *timeout* seconds in all, for every library open still running.

    Return False when an open is still running at the deadline.
    """
    deadline = time.monotonic() + timeout
    with _state.stores_lock:
        stores = list(_state.stores)
    done = True
    for store in stores:
        if not store.wait_for_open(max(0.0, deadline - time.monotonic())):
            done = False
    return done


def _run_cleanup(step: Callable[[], None]) -> None:
    """Run one cleanup step of a failed build; log its error so the build's own error stays."""
    try:
        step()
    except Exception:
        log.warning("Cleanup after a failed services build failed", exc_info=True)


def build_services(
    config: Config,
    *,
    provider: LLMProvider | None = None,
    registry: ModelRegistry | None = None,
    interactive: bool = False,
    config_refresh: Callable[[], None] | None = None,
    held_writes: Callable[[], Mapping[str, object]] | None = None,
    followed_keys: Callable[[], frozenset[str]] | None = None,
    adopt_chat_model: ChatModelAdopt | None = None,
) -> Services:
    """Build a full Services container bound to *config*, without caching it.

    *config_refresh* is what the local engine runs before it retries a call;
    ``get_services`` passes a take through the process's current config.toml
    follower. *held_writes* is what the engine asks before it starts a private
    fleet beside a fleet it cannot bind: the held keys config.toml changed during
    this run. *followed_keys* names the fleet reload keys the follower takes, which
    the engine records on the fleets it plans. *adopt_chat_model* names a chat model
    that a request loaded on the config, in order with the settings writes. A
    container of the library API gets none of them, so its engine takes nothing
    from the file and names such a model on its own Config.

    ``get_services()`` calls this with the process-global cfg; the library API
    calls it per instance. Service modules are imported inside the function to
    keep CLI startup fast (they transitively pull in lancedb / xberg). Pass
    *provider* to reuse a caller-supplied one; otherwise it is built from
    *config* via the provider factory. Pass *registry* to reuse one already built
    (get_services builds it for embedding-dim reconciliation). Embedding-dim
    reconciliation is a global-cfg concern owned by :func:`get_services`, not
    done here.

    Side effect: binds *provider* into xberg's process-global OCR and embedding
    backends (the chunker binds the tokenizer on demand). The registry is one
    process-wide slot, so every container (singleton or per-instance library)
    binds its own, not only get_services.
    """
    from lilbee.app.engine_choice import EngineBook
    from lilbee.catalog.hf_client import HfClient
    from lilbee.modelhub.model_manager import ModelManager
    from lilbee.modelhub.model_manager.discovery import KnownModelCache
    from lilbee.modelhub.registry import ModelRegistry
    from lilbee.modelhub.role_validator import warn_unregistered_role_refs
    from lilbee.providers.factory import create_provider
    from lilbee.retrieval.canary_probe import canary_probe
    from lilbee.retrieval.clustering import Clusterer
    from lilbee.retrieval.concepts import ConceptGraph
    from lilbee.retrieval.embedder import Embedder
    from lilbee.retrieval.query import Searcher
    from lilbee.retrieval.reranker import Reranker
    from lilbee.runtime.ingest_lock import IngestLockRegistry

    engines = EngineBook(config)
    owns_provider = provider is None
    provider = provider or create_provider(
        config,
        hold_warm=interactive,
        config_refresh=config_refresh,
        held_writes=held_writes,
        followed_keys=followed_keys,
        adopt_chat_model=adopt_chat_model,
    )
    store: Store | None = None
    try:
        from lilbee.data.extract.backends import sync_xberg_backends

        sync_xberg_backends(provider)
        registry = registry or ModelRegistry(config.models_dir)
        # The first point that sees env vars, --model and config.toml together.
        warn_unregistered_role_refs(config, registry)
        embedder = Embedder(config, provider)
        store = _new_store(config, canary_probe(config, embedder, registry))
        reranker = Reranker(config)
        concepts = ConceptGraph(config, store)
        clusterer = Clusterer(config, store)
        searcher = Searcher(config, provider, store, embedder, reranker, concepts)
        hf_client = HfClient(config)
        ingest_lock_registry = IngestLockRegistry()
        model_manager = ModelManager(config.models_dir, config, hf_client=hf_client)
        crawler_semaphore = (
            asyncio.Semaphore(config.crawl_max_concurrent)
            if config.crawl_max_concurrent > 0
            else None
        )
        crawler_sync_state = CrawlerSyncState()
        known_models = KnownModelCache()
        return Services(
            provider=provider,
            engines=engines,
            store=store,
            embedder=embedder,
            reranker=reranker,
            concepts=concepts,
            clusterer=clusterer,
            searcher=searcher,
            registry=registry,
            hf_client=hf_client,
            ingest_lock_registry=ingest_lock_registry,
            model_manager=model_manager,
            crawler_semaphore=crawler_semaphore,
            crawler_sync_state=crawler_sync_state,
            known_models=known_models,
        )
    except BaseException:
        # A failed build leaves nothing open: the store it made and the provider it
        # created (a caller-supplied provider stays the caller's).
        if store is not None:
            _run_cleanup(store.close)
        if owns_provider:
            _run_cleanup(provider.shutdown)
        raise


# Serializes first-touch singleton creation: several worker threads (e.g.
# concurrent downloads) can call get_services() before the singleton exists,
# and a duplicate build re-registers xberg's process-global backends mid-flight,
# raising 'already registered' in the losing thread.
_singleton_create_lock = threading.Lock()


def get_services() -> Services:
    """Return the active container: a scoped override if set, else the cached singleton.

    Creates the singleton on first call (against the process-global cfg). A
    config-file embedding_model with no embedding_dim would otherwise build the
    store at the stale 768 default, so the width is pinned to the embedder before
    the store is built. Once the engine stop has begun it builds nothing and
    raises ServicesStoppingError, so no container outlives the stop.
    """
    override = _state.override.get()
    if override is not None:
        return override
    if _state.singleton is not None:
        return _state.singleton

    from lilbee.core.config import cfg

    with _singleton_create_lock:
        if _state.singleton is not None:
            return _state.singleton
        if _lifecycle.stop_requested:
            raise ServicesStoppingError

        from lilbee.app.settings import adopt_chat_model, reconcile_embedding_dim
        from lilbee.modelhub.registry import ModelRegistry

        registry = ModelRegistry(cfg.models_dir)
        # Pin the store width to the embedder before Store(); pass the registry so
        # resolution doesn't re-enter this half-built get_services.
        reconcile_embedding_dim(registry)
        services = build_services(
            cfg,
            registry=registry,
            interactive=_state.interactive,
            config_refresh=_take_through_the_process_follower,
            held_writes=_held_writes_of_the_process_follower,
            followed_keys=_followed_keys_of_the_process_follower,
            adopt_chat_model=adopt_chat_model,
        )
        # A stop asked for during the build may already have swapped the singleton
        # out, so this container is shut down here instead of outliving the stop.
        with _state.pool_watchers_lock, _reset_swap_lock:
            stopping = _lifecycle.stop_requested
            if not stopping:
                # Attached before the container is visible, so a thread on the unlocked
                # fast path above cannot spawn a role while the watchers are missing.
                for on_spawning, on_spawned in _state.pool_watchers:
                    services.add_pool_listener(on_spawning=on_spawning, on_spawned=on_spawned)
                _state.singleton = services
        if stopping:
            services.provider.shutdown()
            services.store.close()
            raise ServicesStoppingError
        _notify_built_watchers()
        # Eager start is the default for a process that runs until it is stopped (the
        # TUI, serve, the MCP server): pay the spawn cost per role server at mount so
        # the first user action lands on a warm fleet. Roles whose model is unset are
        # skipped. A one-shot command starts no fleet here; its role calls start only
        # the roles it uses. Set ``cfg.worker_pool_eager_start = false`` to skip it
        # in a long-running process too.
        follower = _state.follower
        long_running = _state.interactive or (follower is not None and follower.long_running)
        if cfg.worker_pool_eager_start and long_running:
            from contextlib import suppress

            with suppress(Exception):
                services.provider.warm_up_pool()
        return services


def watch_pool(
    *,
    on_spawning: Callable[[WorkerRole], None] | None = None,
    on_spawned: Callable[[WorkerRole], None] | None = None,
) -> None:
    """Hear server spawn events from the active container and every one built after it.

    A watcher given twice (equal callbacks) is heard once. Never builds the container.
    """
    watcher = (on_spawning, on_spawned)
    with _state.pool_watchers_lock:
        if watcher in _state.pool_watchers:
            return
        _state.pool_watchers.append(watcher)
        current = _state.singleton
        if current is not None:
            current.add_pool_listener(on_spawning=on_spawning, on_spawned=on_spawned)


def _notify_built_watchers() -> None:
    """Run each built watcher; one that raises is logged and the rest still run."""
    for on_built in list(_state.built_watchers):
        try:
            on_built()
        except Exception:
            log.exception("a services-built watcher failed")


def watch_built(on_built: Callable[[], None]) -> None:
    """Call *on_built* each time a container is built, from the building thread.

    A callback given twice is heard once. Never builds the container.
    """
    with _state.pool_watchers_lock:
        if on_built not in _state.built_watchers:
            _state.built_watchers.append(on_built)


@contextmanager
def services_scope(services: Services) -> Iterator[None]:
    """Bind *services* as the container ``get_services()`` returns for this block.

    Isolated to the entering task via a ContextVar (it propagates into
    ``to_ingest_thread`` workers), and never affects the global singleton, so
    ``reset_services`` is unnecessary and unused around a scoped call.
    """
    token = _state.override.set(services)
    try:
        yield
    finally:
        _state.override.reset(token)


def mark_interactive_session() -> None:
    """Record that this process is an interactive session before services build.

    The TUI owns the process for its whole lifetime, so an engine bound to it
    keeps its weights resident rather than idle-unloading under a user who is
    still in the app; closing lilbee releases it. An engine that outlives the
    session (shared with its other users, or kept warm) keeps its idle window
    instead. Called by the interactive entry point before anything touches
    ``get_services``, so the provider is constructed with that intent; a
    one-shot CLI or the MCP server never calls it.
    """
    _state.interactive = True


def _take_through_the_process_follower() -> None:
    """Take config.toml through this process's follower as it is now; nothing without one.

    The engine runs this before it retries a call. It looks the follower up at each
    take, so a follower that replaced another after the services were built is the
    one that takes. The take also moves the caller's request pin to the published
    Config, so a retry inside a request plans on the newest settings.
    """
    follower = _state.follower
    if follower is not None:
        follower.refresh_now()


def _held_writes_of_the_process_follower() -> dict[str, object]:
    """The held keys config.toml changed during this run, by this process's follower."""
    follower = _state.follower
    return {} if follower is None else follower.held_writes()


def _followed_keys_of_the_process_follower() -> frozenset[str]:
    """The fleet reload keys this process's follower takes from config.toml; none without one."""
    follower = _state.follower
    return frozenset() if follower is None else follower.followed_reload_keys()


def follow_config_long_running(hold: frozenset[str], *, keeper: str) -> ConfigFileFollower:
    """The config.toml follower of a process that runs until it is stopped.

    serve, the stdio MCP server and the TUI call it; their follower takes every key
    but *hold*. *keeper* names the process in the log line of a failed take. It
    replaces the follower of the CLI command that started the process, and a second
    call returns the first follower.
    """
    from lilbee.app.config_follow import ConfigFileFollower

    with _state.follower_lock:
        current = _state.follower
        if current is None or not current.long_running:
            current = ConfigFileFollower(hold, long_running=True, keeper=keeper)
            _state.follower = current
        return current


def follow_config_one_off(flag_keys: frozenset[str]) -> None:
    """Build the config.toml follower of a one-off CLI command.

    It takes only the engine tuning keys, and holds *flag_keys*, the keys the
    command's flags set, so a flag wins over a write to config.toml. A follower of a
    long-running process stays.
    """
    from lilbee.app.config_follow import ONE_OFF_HOLD, ConfigFileFollower

    with _state.follower_lock:
        current = _state.follower
        if current is None or not current.long_running:
            _state.follower = ConfigFileFollower(
                ONE_OFF_HOLD | flag_keys,
                long_running=False,
                keeper="the command",
                flags=flag_keys,
            )


def report_library_upgrade(callback: DetailedProgressCallback | None) -> None:
    """Show this process's library upgrades through *callback* (None: nowhere), for every store."""
    _state.on_upgrade = callback


def set_services(services: Services | None) -> None:
    """Replace the cached Services singleton (for testing)."""
    _state.singleton = services


def bound_services() -> Services | None:
    """The container ``get_services()`` would return without building one, else None."""
    return _state.override.get() or _state.singleton


def _ask_store(question: Callable[[Store], _T]) -> _T:
    """The answer of the bound store to *question*, or of a short-lived one when none is bound.

    The short-lived store builds no provider, so the question starts no model warm-up.
    """
    from lilbee.core.config import cfg

    bound = bound_services()
    if bound is not None:
        return question(bound.store)
    store = _new_store(cfg)
    try:
        return question(store)
    finally:
        store.close()


def chunks_in_store() -> bool:
    """True when the index holds a chunk, asked of the store alone."""
    return _ask_store(lambda store: store.has_chunks())


def chunk_drift_in_store(values: Mapping[str, Any]) -> list[str]:
    """The keys of *values* that differ from the chunk settings the index records."""
    return _ask_store(lambda store: store.chunk_drift(values))


def peek_services() -> Services | None:
    """Return the cached Services container, or None if not yet initialized.

    Public read-only accessor for test cleanup helpers that need to
    inspect the singleton without forcing initialization.
    """
    return _state.singleton


def answer_provider_waiters() -> None:
    """Mark the server as stopping and answer the callers that wait on the provider."""
    _server_exit.mark_stopping()
    services = peek_services()
    if services is not None:
        services.provider.stop_waiting()


# Serializes the singleton swap in reset_services: the engine stop thread
# and another caller can race, and both tearing down the same container
# would double-close the store.
_reset_swap_lock = threading.Lock()

# Serializes reset_store builds; taken before _reset_swap_lock, never inside it.
_store_rebuild_lock = threading.Lock()


def reset_services() -> None:
    """Shut down and discard all cached instances.

    Swap the module reference to ``None`` *before* tearing the old instances
    down, so a new caller never observes a half-closed container. The swap is
    locked so concurrent callers (the engine stop thread plus another one)
    tear the container down exactly once. On ``lilbee serve``, SIGINT,
    SIGTERM and SIGHUP run it on the engine stop thread while requests
    are still open; the shutdown route runs it after those requests end.
    """
    with _reset_swap_lock:
        old = _state.singleton
        _state.singleton = None
    if old is not None:
        old.cancel_background_tasks()
        old.provider.shutdown()
        old.store.close()


def reset_store() -> None:
    """Close and rebuild only the Store and its dependents; keep providers loaded.

    Used after a data-dir wipe (``/reset``) where the LanceDB handle is invalid
    but the running provider/embedder/reranker are still good. Avoids the
    multi-second reload cost of ``reset_services()``.
    """
    from dataclasses import replace

    from lilbee.core.config import cfg
    from lilbee.retrieval.canary_probe import canary_probe
    from lilbee.retrieval.clustering import Clusterer
    from lilbee.retrieval.concepts import ConceptGraph
    from lilbee.retrieval.query import Searcher

    # One rebuild at a time, so two resets never build from the same container. This
    # lock is taken before _reset_swap_lock and never inside it; get_services and
    # reset_services never take it, so the stop is not held up by a build.
    with _store_rebuild_lock:
        svc = _state.singleton
        if svc is None:
            return
        # Build the replacement, swap the reference, then close the old store last so
        # a new caller never observes a closed handle mid-swap.
        store = _new_store(cfg, canary_probe(cfg, svc.embedder, svc.registry))
        try:
            concepts = ConceptGraph(cfg, store)
            clusterer = Clusterer(cfg, store)
            searcher = Searcher(cfg, svc.provider, store, svc.embedder, svc.reranker, concepts)
            rebuilt = replace(
                svc, store=store, concepts=concepts, clusterer=clusterer, searcher=searcher
            )
        except BaseException:
            store.close()
            raise
        # Same lock and stop check as get_services: a rebuild must not bring back a
        # container that the stop cleared, nor one that reset_services replaced.
        with _reset_swap_lock:
            stopping = _lifecycle.stop_requested
            swapped = not stopping and _state.singleton is svc
            if swapped:
                _state.singleton = rebuilt
    if swapped:
        svc.store.close()
        return
    store.close()
    if stopping:
        raise ServicesStoppingError


class _ServerExit:
    """Holds the running server's graceful-exit callback while it serves."""

    def __init__(self) -> None:
        self._hook: Callable[[int], None] | None = None
        self.stopping = False

    def set(self, hook: Callable[[int], None] | None) -> None:
        self._hook = hook
        if hook is not None:
            self.stopping = False

    def mark_stopping(self) -> None:
        self.stopping = True

    def request(self, status: int) -> bool:
        """Run the hook with the exit *status*; False when no server registered one."""
        if self._hook is None:
            return False
        self._hook(status)
        return True


_server_exit = _ServerExit()


def set_server_exit_hook(hook: Callable[[int], None] | None) -> None:
    """Register the running server's graceful-exit callback (None clears it)."""
    _server_exit.set(hook)


def server_is_stopping() -> bool:
    """Whether the running server has begun to stop."""
    return _server_exit.stopping


def request_server_exit(status: int = 0) -> bool:
    """Ask the running server to exit with *status*; False when none registered.

    A nonzero *status* is a hard exit: responses in flight get a short wait, then cancel.
    """
    return _server_exit.request(status)


class _ExitLimit:
    """A thread that ends the process ``_EXIT_LIMIT_S`` after a signal, whatever the others do.

    A signal handler may call :meth:`count_down`: a put on a SimpleQueue takes no lock
    that the interrupted code can hold.
    """

    def __init__(self) -> None:
        self.counting = False
        self._requests: queue.SimpleQueue[int | None] = queue.SimpleQueue()
        self._ended = threading.Event()
        self._thread = threading.Thread(target=self._run, name="exit-limit", daemon=True)

    def start(self) -> None:
        """Start the thread, in ordinary context; a count asked for before it is not lost."""
        self._thread.start()

    def count_down(self, status: int) -> None:
        """Start the count; at its end the process ends with *status*."""
        self.counting = True
        self._requests.put(status)

    def end(self) -> None:
        """End the thread, and a count that runs. Not for a signal handler: it takes locks."""
        self._ended.set()
        self._requests.put(None)
        self._thread.join()

    def _run(self) -> None:
        status = self._requests.get()
        # Only end() ends the count: a second count stays in the queue, unread.
        if status is None or self._ended.wait(_EXIT_LIMIT_S - _EXIT_FLUSH_S):
            return
        # The flush can wait for a log lock that the blocked thread holds, so it gets a bound.
        flush = threading.Thread(
            target=_exit_now, args=(status, _LIMIT_NOTE), name="exit-flush", daemon=True
        )
        flush.start()
        flush.join(_EXIT_FLUSH_S)
        os._exit(status)


class _StopStep(StrEnum):
    """The teardown step the stop runs."""

    STARTING = "starting the stop"
    ANSWER_WAITERS = "answering the callers that wait on the provider"
    RESET_SERVICES = "stopping the services"


class _EngineLifecycle:
    """Owns the hard-exit hooks and the one thread that stops the engine fleet."""

    def __init__(self) -> None:
        self._installed = False
        self._reset_in_forked_child()

    def _reset_in_forked_child(self) -> None:
        """Drop the stop thread and its queue, which a fork does not copy."""
        self._start_lock = threading.Lock()
        self._requests: queue.SimpleQueue[int] = queue.SimpleQueue()
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None
        self._exit_limit: _ExitLimit | None = None
        self._forget_stop()

    def _forget_stop(self) -> None:
        """Clear every stop request, so the next request runs a new stop."""
        self._stopped.clear()
        self.stop_requested = False
        self.boot_started = False
        self._signalled = False
        self._callbacks_due = 0
        self._due_exit: SystemExit | None = None
        self.owed_status: int | None = None
        self.stop_step = _StopStep.STARTING

    def _ensure_stop_thread(self) -> None:
        """Start the stop thread once, in ordinary context, before any handler can ask for it."""
        with self._start_lock:
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._serve_stops, name="engine-stop", daemon=True
                )
                self._thread.start()

    def _serve_stops(self) -> None:
        while True:
            self._run_stop(self._requests.get())

    def _run_stop(self, signum: int) -> None:
        try:
            self._stop(signum)
        finally:
            self._stopped.set()

    def _stop(self, signum: int) -> None:
        """Log the signal (0: an exit asked), answer the provider's waiters, stop the services."""
        if signum:
            log.info(
                "Received signal %s; stopping the engine fleet before exit",
                signal.Signals(signum).name,
            )
        self.stop_step = _StopStep.ANSWER_WAITERS
        answer_provider_waiters()
        self.stop_step = _StopStep.RESET_SERVICES
        reset_services()

    def stop_for_exit(self) -> bool:
        """Ask the stop thread for the stop; True when the caller must wait for it.

        With no stop thread (no handler installed: library use, or atexit) the stop
        runs on the calling thread, which starts no thread at interpreter shutdown.
        """
        if self._thread is None:
            self.stop_requested = True
            self._run_stop(0)
            return False
        self.request_stop(0)
        return True

    def request_stop(self, signum: int) -> None:
        """Queue the stop once; a later request joins the stop already asked for."""
        if not self.stop_requested:
            self.stop_requested = True
            self._requests.put(signum)

    def wait_stopped(self, timeout: float) -> bool:
        """Wait for the stop to finish; False when *timeout* ran out first."""
        return self._stopped.wait(timeout)

    @staticmethod
    def _hard_exit_signals() -> tuple[signal.Signals, ...]:  # pragma: no cover - platform split
        """Signals whose default disposition kills us without running atexit."""
        if sys.platform == "win32":
            # No SIGHUP. Nothing delivers SIGTERM there either: the launcher's stop is
            # CTRL_BREAK, which arrives as SIGBREAK.
            return (signal.SIGTERM, signal.SIGBREAK)
        return (signal.SIGTERM, signal.SIGHUP)

    @staticmethod
    def _ignored_at_launch(sig: signal.Signals) -> bool:
        """Whether the launch left *sig* ignored (nohup does it for SIGHUP)."""
        return signal.getsignal(sig) == signal.SIG_IGN

    @classmethod
    def _routed_signals(cls, *, interrupt: bool) -> tuple[signal.Signals, ...]:
        """Signals to route: SIGTERM always; SIGHUP, and SIGINT when *interrupt*, unless ignored."""
        wanted = cls._hard_exit_signals()
        if interrupt:
            wanted = (signal.SIGINT, *wanted)
        return tuple(
            sig for sig in wanted if sig == signal.SIGTERM or not cls._ignored_at_launch(sig)
        )

    def install(self) -> None:
        """Route hard-exit signals through teardown. Idempotent; no-op off the main thread."""
        if self._installed:
            return
        self._ensure_stop_thread()
        try:
            for sig in self._routed_signals(interrupt=False):
                signal.signal(sig, self._on_hard_exit)
        except ValueError:
            return
        self._installed = True

    def route_interrupt(self) -> None:
        """Send Ctrl-C through the hard-exit path; a second press ends the process at once.

        An inherited ignore of SIGINT stays in place.
        """
        if signal.SIGINT not in self._routed_signals(interrupt=True):
            return
        self._ensure_stop_thread()
        signal.signal(signal.SIGINT, self._on_hard_exit)

    def routed_in_loop(self) -> tuple[signal.Signals, ...]:
        """Signals a running loop takes over: the ones install and route_interrupt routed.

        A signal they left alone keeps its handler, so an outside SIGINT stays a
        KeyboardInterrupt. The TUI's Ctrl-C key is a Textual key binding, not a signal.
        """
        return tuple(
            sig
            for sig in (signal.SIGINT, *self._hard_exit_signals())
            if signal.getsignal(sig) == self._on_hard_exit
        )

    def make_exit_limit(self) -> _ExitLimit:
        """Return a new limit that a routed signal counts down, also before its thread starts."""
        self._exit_limit = _ExitLimit()
        return self._exit_limit

    def give_back_signals(self) -> None:
        """End a limit that no signal started, and raise the exit that no callback raised."""
        if self._exit_limit is not None and not self._exit_limit.counting:
            self._exit_limit.end()
        self._raise_due_exit()

    def on_signal_in_loop(self, signum: int, frame: object) -> None:
        """Record *signum* at once, also while the loop's thread waits; its callback raises."""
        del frame
        self._callbacks_due += 1
        self._record_in_loop(signum)

    def on_loop_signal(self, signum: int) -> None:
        """Raise the exit of *signum* as a loop callback, with no interrupted frame.

        Python can run one handler for two signals, or none before the handler is set,
        and the loop still runs a callback for each: one that no handler ran for counts.
        """
        if self._callbacks_due:
            self._callbacks_due -= 1
        else:
            self._record_in_loop(signum)
        self._raise_due_exit()

    def _record_in_loop(self, signum: int) -> None:
        self._record(signum)
        if self._exit_limit is not None:
            self._exit_limit.count_down(_SIGNAL_EXIT_BASE + signum)

    def stop_for_parent_death(self) -> None:
        """Run the SIGTERM handler on the main thread, unless a signal already started the stop.

        A second run of the handler is the force quit, so a stop under way gets no other.
        """
        if not self._signalled:
            _thread.interrupt_main(signal.SIGTERM)

    def reset(self) -> None:
        """Forget that handlers were installed and every stop request."""
        self._installed = False
        self._forget_stop()
        if self._exit_limit is not None and self._exit_limit.counting:
            self._exit_limit.end()
        self._exit_limit = None

    def _on_hard_exit(self, signum: int, frame: object) -> None:
        """Queue the stop and exit with the signal status."""
        del frame
        self._record(signum)
        self._raise_due_exit()

    def _raise_due_exit(self) -> None:
        """Raise the exit of a recorded signal once; no-op with none due.

        After the main task of a ``run_main`` finished, the exit waits for the
        end of that run (``hold_exit``).
        """
        stop, self._due_exit = self._due_exit, None
        if stop is not None and not hold_exit(stop):
            raise stop

    def _record(self, signum: int) -> None:
        """Queue the stop and keep the exit that it owes; a handler may run it.

        It starts no thread, takes no lock and logs nothing: a signal can land
        while the main thread holds one of threading's own locks. A second
        routed signal ends the process at once: the exit after the first one
        joins the executor threads, and a stuck worker never ends that join.
        """
        status = _SIGNAL_EXIT_BASE + signum
        if self._signalled:
            _force_quit_from_handler(status)
            return
        # Set before any call: a signal inside the rest of this handler is a second one.
        self._signalled = True
        server_took = request_server_exit(status)
        joining = server_took or server_is_stopping() or self.stop_requested
        if joining and not server_took:
            self.owed_status = status
        self.request_stop(signum)
        if not joining:
            self._due_exit = SystemExit(status)


_STOPPING_NOTE = "lilbee: stopping the engine. Press Ctrl-C again to force quit.\n"

_STOPPING_NOTE_GRACE_S = 1.0
"""Seconds a teardown may run silently; a fast exit stays as quiet as ever."""

_SIGNAL_CHECK_S = 0.1
"""Seconds between the exit wait's checks for a signal that another thread took.

That thread's C handler only sets a flag, and a lock wait on the main thread does
not wake for it, so the Python handler runs when the main thread next runs code.
"""

_FORCE_QUIT_NOTE = "lilbee: force quit. The engine stops with it.\n"

_FORCE_QUIT_NOTE_BYTES = _FORCE_QUIT_NOTE.encode()

_STRAGGLER_BUDGET_S = 5.0
"""Seconds every leftover thread that the exit joins gets, together, before the exit."""

_EXIT_LIMIT_S = 30.0
"""Seconds from a signal that a loop took to the end of the process, whatever it waits for."""

_EXIT_FLUSH_S = 2.0
"""Seconds of the limit kept for the note and the log flush."""

_LIMIT_NOTE = "lilbee: the stop took too long; exiting now.\n"

_STRAGGLER_NOTE = "lilbee: a background task would not stop; exiting anyway.\n"

_OPEN_EXIT_NOTE = "lilbee: the library is still opening; exiting now. The next start finishes it.\n"


def _write_exit_note(note: str) -> None:
    """Print an exit-path status line; stderr may already be gone at exit."""
    try:
        sys.stderr.write(note)
        sys.stderr.flush()
    except (OSError, ValueError):
        pass


def _flush_logs() -> None:
    """Flush every log handler and stdio; ``os._exit`` drops what a buffer still holds."""
    logging.shutdown()
    for stream in (sys.stdout, sys.stderr):
        with suppress(AttributeError, OSError, ValueError):
            stream.flush()


def _exit_now(status: int, note: str) -> None:
    """Kill the worker processes, write *note*, flush the logs, then end with *status*.

    It skips atexit, so it also skips multiprocessing's end of the daemonic workers.
    """
    _kill_worker_processes()
    exit_removals.remove_all()
    _write_exit_note(note)
    _flush_logs()
    os._exit(status)


def _kill_worker_processes() -> None:
    """Kill the worker processes: only Linux ends one with its parent, and a forced exit joins none.

    A signal handler may run it: it takes no lock and starts no thread.
    """
    for worker in multiprocessing.active_children():
        # One that another thread ended first must not stop the exit.
        with suppress(OSError, ValueError):
            worker.kill()


def _force_quit_from_handler(status: int) -> None:
    """End the process with *status* from a signal handler: a bare write of the note to fd 2."""
    _kill_worker_processes()
    exit_removals.remove_all()
    with suppress(OSError):
        os.write(2, _FORCE_QUIT_NOTE_BYTES)
    os._exit(status)


def force_quit_from_handler() -> None:
    """End the process from a Ctrl-C handler, with the Ctrl-C status."""
    _force_quit_from_handler(INTERRUPTED_EXIT_STATUS)


def force_quit() -> None:
    """End the process with the Ctrl-C status; a normal exit joins a stuck worker thread."""
    _exit_now(INTERRUPTED_EXIT_STATUS, _FORCE_QUIT_NOTE)


@contextmanager
def _interrupt_force_quits() -> Iterator[None]:
    """Turn a Ctrl-C during an exit wait into the force quit."""
    try:
        yield
    except KeyboardInterrupt:
        force_quit()


def _all_threads() -> list[threading.Thread]:
    """Seam over threading.enumerate, so tests never patch the stdlib global."""
    return threading.enumerate()


def _wait_for_stop() -> None:
    """Wait for the stop thread's teardown; silent for the grace, then the stopping note.

    An interrupt while waiting force-quits the process: waiting is the only
    thing left, and the engine reaper (or, without kernel file locks, the
    child guard) stops the engine once this was its last user.
    """
    with _interrupt_force_quits():
        if not _lifecycle.wait_stopped(_STOPPING_NOTE_GRACE_S):
            _write_exit_note(_STOPPING_NOTE)
            while not _lifecycle.wait_stopped(_SIGNAL_CHECK_S):
                pass


def wait_for_hard_exit_teardown() -> None:
    """Block until a stop that a signal or an exit asked for finishes; else return.

    Lets ``serve`` hold its OS locks through the fleet stop, so a successor
    cannot acquire them while this server's models still occupy memory.
    """
    if _lifecycle.stop_requested:
        _wait_for_stop()


def reset_services_on_exit() -> None:
    """Run the teardown and wait for it; no-op with nothing to stop.

    A started boot counts as something to stop: it may build the container after this
    call, and the stop makes that build shut itself down.

    With signal handlers installed the stop thread runs it, since a Ctrl-C on the
    main thread would skip the engine release and atexit cannot retry. Without
    them it runs here, and a Ctrl-C during it force-quits.
    """
    if peek_services() is None and not _lifecycle.stop_requested and not _lifecycle.boot_started:
        return
    with _interrupt_force_quits():
        if _lifecycle.stop_for_exit():
            _wait_for_stop()


def note_boot_started() -> None:
    """Record that a boot may build the container, so the exit stop covers it."""
    _lifecycle.boot_started = True


def straggler_threads() -> list[threading.Thread]:
    """The threads the interpreter's exit would join, besides us.

    The exit joins every non-daemon thread, and the thread pools' exit hook joins
    every pool worker. A pool worker takes the daemon flag of the thread that started
    it, so a worker of a run on a daemon thread is joined although it is a daemon.
    """
    pool_workers = concurrent.futures.thread._threads_queues
    return [
        thread
        for thread in _all_threads()
        if thread.is_alive()
        and (not thread.daemon or thread in pool_workers)
        and thread is not threading.main_thread()
        and thread is not threading.current_thread()
    ]


def exit_when_stragglers_would_hang(status: int) -> None:
    """Exit rather than let interpreter shutdown join a wedged thread forever.

    The exit joins every non-daemon thread and every pool worker, so one worker
    blocked in an unbounded network read hangs the process after all real
    work is done. The pools' own exit hook first ends their idle workers, as
    ``end_command`` does. Stragglers share a short budget; whatever remains cannot
    finish, and the child guard reaps the engine when the process dies, with
    *status*. Called from the TUI's own exit path and inert elsewhere: a test process
    or embedding host owns its threads, and an exit would take them with it.
    """
    if not _state.interactive:
        return
    if straggler_threads():
        status = _end_pool_workers(status)
    _exit_if_stragglers(status, time.monotonic() + _STRAGGLER_BUDGET_S)


def _exit_if_stragglers(status: int, deadline: float) -> None:
    """Join the leftover threads the exit would join before *deadline*, else exit with *status*.

    A signal that joined the stop meanwhile sets the status instead.
    """
    with _interrupt_force_quits():
        for thread in straggler_threads():
            thread.join(max(0.0, deadline - time.monotonic()))
        if straggler_threads():
            _exit_now(exit_status_after_stop(status), _STRAGGLER_NOTE)


def exit_if_opens_remain(status: int) -> None:
    """End the process with *status* when a library open still runs; else return."""
    # A daemon thread inside LanceDB at finalization aborts Python 3.11 and 3.12
    # (CPython gh-87135). The exit skips atexit, so the teardown runs first.
    if wait_for_opens(0.0):
        return
    reset_services_on_exit()
    _exit_now(status, _OPEN_EXIT_NOTE)


def stop_on_interrupt() -> None:
    """Make Ctrl-C stop a serving process as SIGTERM does; a second press ends it at once."""
    _lifecycle.route_interrupt()


def stop_for_parent_death() -> None:
    """Stop a server whose parent died, as one SIGTERM does, in any phase of its run."""
    _lifecycle.stop_for_parent_death()


def exit_after_signal(status: int) -> None:
    """Finish the engine stop, then exit with *status* even past a wedged thread.

    The stdio MCP server reads stdin on a non-daemon thread that no signal
    wakes, so the interpreter would wait on it forever after the main thread
    unwound. The stop and the stragglers share one budget; a cut names its step.
    A one-shot command with a leftover worker ends here too (``end_command``).
    """
    deadline = time.monotonic() + _STRAGGLER_BUDGET_S
    with _interrupt_force_quits():
        if _lifecycle.stop_for_exit() and not _lifecycle.wait_stopped(_STRAGGLER_BUDGET_S):
            log.warning("The exit cut the engine stop while %s", _lifecycle.stop_step)
            _exit_now(exit_status_after_stop(status), _STRAGGLER_NOTE)
    _exit_if_stragglers(status, deadline)


def exit_code_of(stop: SystemExit) -> int:
    """The status the interpreter ends with for *stop*: None is 0, a message 1."""
    code = stop.code
    return 0 if code is None else code if isinstance(code, int) else 1


def end_command(stop: SystemExit) -> NoReturn:
    """End a one-shot command with *stop*, past a leftover thread that would hang the exit.

    The interpreter joins every non-daemon thread and every pool worker before atexit,
    with no bound, and a signal during that join loses its status. With such a thread
    left, the pools' own exit hook first ends their idle workers (``_end_pool_workers``).
    A thread still busy after that takes the bounded exit: the engine stop, the straggler
    budget, then the end of the process. A signal meanwhile sets the status. With no
    thread left, it raises *stop*, so the interpreter's exit and atexit run as before.
    """
    if straggler_threads():
        code = exit_code_of(stop)
        status = _end_pool_workers(code)
        if straggler_threads():
            exit_after_signal(status)
        owed = exit_status_after_stop(status)
        if owed != code:
            raise SystemExit(owed) from None
    raise stop


def _end_pool_workers(status: int) -> int:
    """Run the thread pools' exit hook within the straggler budget; return the exit status.

    concurrent.futures registers ``_python_exit`` through ``threading._register_atexit``,
    and the interpreter runs it before it joins the other threads: it wakes every idle
    pool worker so it ends, then joins the pool threads. It runs on a daemon thread
    here, so a busy worker cannot hold the exit past the budget. It also runs at the
    interpreter's exit, where it finds the workers gone. A signal during the wait
    gives its status.
    """
    hook = threading.Thread(
        target=concurrent.futures.thread._python_exit, name="pool-exit", daemon=True
    )
    hook.start()
    try:
        with _interrupt_force_quits():
            hook.join(_STRAGGLER_BUDGET_S)
    except SystemExit as signalled:
        return exit_code_of(signalled)
    return status


_lifecycle = _EngineLifecycle()


def install_engine_lifecycle_hooks() -> None:
    """Make a terminal close or ``kill`` stop the engine fleet instead of orphaning it."""
    _lifecycle.install()


@contextmanager
def loop_takes_signals(loop: asyncio.AbstractEventLoop) -> Iterator[None]:
    """Deliver the routed signals as callbacks of *loop* while it runs.

    A plain handler raises at whatever bytecode the main thread is running. That can
    be inside the loop's own bookkeeping or a library's ``except BaseException``, and
    then the exit is lost and the loop idles. A loop callback runs between steps, so
    the SystemExit it raises always leaves ``run_forever``. The handlers that were
    installed before return when the loop ends, so a late signal still reaches the stop.
    The loop's last remove clears the signal wakeup descriptor, so the one set before
    (the writer that ``run_without_join`` sets) returns too.

    A step that waits for ever keeps the loop from its callbacks. So a plain handler
    records the signal at once, which starts the stop and the exit limit, and the callback
    raises the exit. The limit outlives the block only when a signal started it.

    A Windows loop has no signal handlers. There the plain handler also queues the same
    callback with ``call_soon_threadsafe``, as the Ctrl-C handler of ``asyncio.Runner``
    reaches its loop, and the proactor's wakeup descriptor wakes the loop to run it.
    """
    routed = _lifecycle.routed_in_loop()
    previous = {sig: signal.getsignal(sig) for sig in routed}
    added: list[signal.Signals] = []
    queued: list[signal.Signals] = []
    woken_by = -1
    exit_limit: _ExitLimit | None = None
    try:
        if routed:
            exit_limit = _lifecycle.make_exit_limit()
            woken_by = saved_wakeup_fd()
        for sig in routed:
            (added if _give_to_loop(loop, sig) else queued).append(sig)
    except (RuntimeError, ValueError):  # pragma: no cover - a closed loop, off the main thread
        pass
    taken = (*added, *queued)
    if taken and exit_limit is not None:
        exit_limit.start()
    try:
        yield
    finally:
        for sig in added:  # pragma: posix only - empty on Windows
            loop.remove_signal_handler(sig)
        for sig in taken:
            signal.signal(sig, previous[sig])
        if added:  # pragma: posix only - empty on Windows
            restore_wakeup_fd(woken_by)
        if taken:
            _lifecycle.give_back_signals()


def _give_to_loop(loop: asyncio.AbstractEventLoop, sig: signal.Signals) -> bool:
    """Record *sig* at once and raise its exit from *loop*; False when *loop* has no handlers."""
    try:
        loop.add_signal_handler(sig, _lifecycle.on_loop_signal, sig)
    except NotImplementedError:
        signal.signal(sig, _queue_for(loop))
        return False
    # signal.signal also turns off the restart of system calls that the loop turned on:
    # a lock wait that restarts never lets Python run the handler.
    signal.signal(sig, _lifecycle.on_signal_in_loop)  # pragma: posix only - Windows loops raise
    return True  # pragma: posix only - Windows loops raise


def _queue_for(loop: asyncio.AbstractEventLoop) -> Callable[[int, object], None]:
    """Return a signal handler that records the signal and queues its callback on *loop*.

    It raises nothing, so the exit never lands inside a step, as a loop's own handler.
    """

    def queue_stop(signum: int, frame: object) -> None:
        _lifecycle.on_signal_in_loop(signum, frame)
        loop.call_soon_threadsafe(_lifecycle.on_loop_signal, signum)

    return queue_stop


def exit_status_after_stop(status: int) -> int:
    """Return the status of a first signal that joined an exit's stop, else *status*."""
    owed = _lifecycle.owed_status
    return status if owed is None else owed


if hasattr(os, "register_at_fork"):  # pragma: no cover - absent on Windows
    os.register_at_fork(after_in_child=_lifecycle._reset_in_forked_child)

atexit.register(reset_services_on_exit)
