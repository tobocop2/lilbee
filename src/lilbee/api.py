"""Programmatic access to lilbee's retrieval pipeline.

Retrieval only -- no LLM chat. Search your indexed documents from Python.
Optional features (concept graph, reranker) activate automatically when
their dependencies are installed.

Usage::

    from lilbee import Lilbee

    bee = Lilbee("./docs")
    bee.sync()
    results = bee.search("authentication")
    bee.close()

Each instance binds its own Config and Services for the duration of every call
via contextvar scopes, so it runs against its own data root without mutating the
process-global cfg or the shared services singleton. The scope is per task, so
two instances may be driven from different threads or asyncio tasks without
clobbering one another, and the global HTTP daemon's fleet is untouched. An
instance holds a live engine between calls; call :meth:`Lilbee.close` to release
it.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

# app.ingest stays at module top: registering source roots is a locked
# config.toml read-modify-write over the config singleton (no copy, no symlink),
# cheap to import. data.ingest is deferred at each callsite below because it
# transitively imports spaCy via the wiki package and adds ~3s on first touch.
from lilbee.app.ingest import (
    register_sources,
    remove_documents_durably,
    temporary_ocr_config,
)
from lilbee.app.services import build_services, services_scope
from lilbee.app.settings import reconcile_embedding_dim
from lilbee.app.status import STATUS_RECENT_LIMIT
from lilbee.core.config import (
    Config,
    cfg,
    config_scope,
    refuse_environment,
    validate_ocr_options,
)
from lilbee.core.config.context import library_config
from lilbee.core.system import canonical_data_root
from lilbee.data.extract.backends import release_instance_backends
from lilbee.data.store import (
    DOCUMENTS_PAGE_DEFAULT,
    DOCUMENTS_PAGE_MAX,
    LOCAL_OWNER,
    MemoryKind,
    MemoryRow,
    SearchScope,
    scope_to_chunk_type,
)
from lilbee.modelhub.registry import ModelRegistry
from lilbee.providers.roles import MODEL_FIELD_TO_ROLE
from lilbee.runtime.asyncio_loop import run_main
from lilbee.runtime.cancellation import TaskCancelledError

if TYPE_CHECKING:
    from collections.abc import Iterator

    from lilbee.app.services import Services
    from lilbee.core.config.enums import OcrMode
    from lilbee.data.ingest import SyncResult
    from lilbee.data.store import SearchChunk, SourceRecord, Store
    from lilbee.providers.base import LLMProvider
    from lilbee.retrieval.embedder import Embedder
    from lilbee.retrieval.query import Searcher
    from lilbee.retrieval.query.searcher import SearchReport

log = logging.getLogger(__name__)

# What a sync of this API is called in the notice of a sync that waits for it.
_SYNC_STARTER = "the lilbee Python API"
_CLOSED_DURING_SYNC = "The lilbee instance was closed during the sync."

# The model settings each kind of call uses; a sync adds the chat model when it calls it.
_MEMORY_MODELS = ("embedding_model",)
_SEARCH_MODELS = ("chat_model", "embedding_model", "reranker_model")
_SYNC_MODELS = ("embedding_model", "vision_model")


class InstanceClosedError(RuntimeError):
    """A call needs a Lilbee instance that is closed, or that closed during the call."""


class Lilbee:
    """Programmatic access to lilbee's retrieval pipeline.

    Usage::

        from lilbee import Lilbee

        bee = Lilbee("./docs")
        bee.sync()
        results = bee.search("authentication")

    Retrieval only. Wiki building and browsing stay off this surface by design:
    they are interactive, long-running operations that belong to the CLI, TUI,
    HTTP API, and MCP tools. ``search(scope=...)`` is the library's whole wiki
    story, since scoping a query is retrieval.
    """

    def __init__(
        self,
        documents_dir: str | Path | None = None,
        *,
        config: Config | None = None,
        provider: LLMProvider | None = None,
    ) -> None:
        """Create a lilbee instance.
        Args:
            documents_dir: Path to documents folder. Creates a default Config
                with derived data and lancedb directories.
            config: Full Config instance for complete control.
            provider: LLM provider instance. If not given, creates one from config.

        Pass documents_dir or config, not both. If neither is given, uses
        ``Config()`` (same defaults as the CLI). Raises RefusedVariableError when the
        environment sets a value its setting refuses.
        """
        refuse_environment()
        if documents_dir is not None and config is not None:
            raise ValueError("Pass documents_dir or config, not both")

        if config is not None:
            self._config = config
        elif documents_dir is not None:
            root = canonical_data_root(documents_dir)
            self._config = cfg.model_copy(
                update={
                    "data_root": root,
                    "documents_dir": root / "documents",
                    "data_dir": root / "data",
                    "lancedb_dir": root / "data" / "lancedb",
                },
            )
        else:
            self._config = Config()

        self._config.documents_dir.mkdir(parents=True, exist_ok=True)
        self._config.data_dir.mkdir(parents=True, exist_ok=True)

        self._registry = ModelRegistry(self._config.models_dir)
        # A caller's own provider gives vectors that the model file does not describe.
        self._own_provider = provider is None
        if self._own_provider:
            with config_scope(self._config):
                reconcile_embedding_dim(self._registry, self._config, install=False)
        self._services: Services = build_services(
            self._config, provider=provider, registry=self._registry
        )
        # The model settings the engine serves; a reload that did not end has no entry.
        self._engine_models: dict[str, Any] = self._config.model_dump(
            include=set(MODEL_FIELD_TO_ROLE)
        )
        self._closing = threading.Event()
        self._released = False
        # The condition guards the count of running syncs, _release_deferred and
        # each model reload.
        self._syncing = 0
        # Set by a close from inside a sync: the last sync releases the instance.
        self._release_deferred = False
        self._idle = threading.Condition()
        # Held for the whole release, so a second caller returns after it ended.
        self._release_lock = threading.RLock()

    @property
    def config(self) -> Config:
        """The Config instance backing this Lilbee."""
        return self._config

    @property
    def store(self) -> Store:
        """The Store component."""
        return self._services.store

    @property
    def embedder(self) -> Embedder:
        """The Embedder component."""
        return self._services.embedder

    @property
    def searcher(self) -> Searcher:
        """The Searcher component."""
        return self._services.searcher

    def sync(
        self,
        *,
        quiet: bool = True,
        ocr: OcrMode | str | None = None,
        ocr_timeout: float | None = None,
    ) -> SyncResult:
        """Sync documents to the vector store. Returns what changed."""
        # heavy: data.ingest transitively imports spaCy via wiki
        from lilbee.data.ingest import sync as _sync

        with config_scope(self._config), services_scope(self._services):
            mode = validate_ocr_options(ocr, ocr_timeout)
            with self._running_sync(), temporary_ocr_config(mode, ocr_timeout):
                return run_main(_sync(quiet=quiet, cancel=self._closing, started_by=_SYNC_STARTER))

    def search(
        self, query: str, *, top_k: int = 0, scope: SearchScope = SearchScope.BOTH
    ) -> list[SearchChunk]:
        """Search indexed documents. Returns ranked chunks.

        ``scope`` selects raw document chunks, generated wiki chunks, or both.
        This returns the rows only. To learn that a search step failed (for
        example the rerank), call ``search_report``.
        """
        return self.search_report(query, top_k=top_k, scope=scope).rows

    def search_report(
        self, query: str, *, top_k: int = 0, scope: SearchScope = SearchScope.BOTH
    ) -> SearchReport:
        """Search indexed documents. Returns the rows and the search steps that failed.

        A failed step (a widening step or the rerank) does not fail the search.
        ``degraded`` holds one warning for each, with a ``code``, a ``message``
        and a ``remedy``, the same list REST, MCP and the CLI show.
        """
        with self._model_scope(_SEARCH_MODELS):
            return self._services.searcher.search_report(
                query, top_k=top_k, chunk_type=scope_to_chunk_type(scope)
            )

    def add(
        self,
        paths: list[str | Path],
        *,
        ocr: OcrMode | str | None = None,
        ocr_timeout: float | None = None,
    ) -> SyncResult:
        """Add files to the knowledge base and sync.
        Registers each path as a source root (indexed in place), then syncs. A
        folder that contains registered sources takes them in. The result is
        the sync's: it names no source that was registered or taken in.
        """
        # heavy: data.ingest transitively imports spaCy via wiki
        from lilbee.data.ingest import SyncResult
        from lilbee.data.ingest import sync as _sync

        resolved = [Path(p).resolve() for p in paths]
        with config_scope(self._config), services_scope(self._services):
            mode = validate_ocr_options(ocr, ocr_timeout)
            with self._running_sync():
                registration = register_sources(resolved, force=True)
                for reason in registration.refused:
                    log.warning("%s", reason)
                if not registration.reached_corpus:
                    return SyncResult()
                with temporary_ocr_config(mode, ocr_timeout):
                    return run_main(
                        _sync(quiet=True, cancel=self._closing, started_by=_SYNC_STARTER)
                    )

    def remove(self, name: str) -> None:
        """Remove a document from the index by source name (source bytes are kept).

        Raises ``LockTimeoutError`` with nothing removed when another lilbee
        process holds the index write lock past its timeout.
        """
        with config_scope(self._config), services_scope(self._services):
            remove_documents_durably([name])

    def status(self) -> dict[str, object]:
        """Return index stats: the real document count and the newest source names.

        ``sources`` holds at most ``STATUS_RECENT_LIMIT`` names; ``documents`` pages the rest.
        """
        with config_scope(self._config), services_scope(self._services):
            summary = self._services.store.source_summary(STATUS_RECENT_LIMIT)
            return {
                "documents_dir": str(self._config.documents_dir),
                "data_dir": str(self._config.data_dir),
                "document_count": summary.document_count,
                "sources": [head["filename"] for head in summary.newest],
            }

    def documents(
        self,
        *,
        search: str | None = None,
        limit: int = DOCUMENTS_PAGE_DEFAULT,
        offset: int = 0,
    ) -> list[SourceRecord]:
        """Return one page of indexed documents, filtered by a filename *search*.

        Reads the same store listing as ``GET /api/documents``. Raises ``ValueError``
        when *limit* is outside 1 to ``DOCUMENTS_PAGE_MAX`` or *offset* is negative.
        """
        if not 1 <= limit <= DOCUMENTS_PAGE_MAX:
            raise ValueError(f"limit must be from 1 to {DOCUMENTS_PAGE_MAX}, got {limit}")
        if offset < 0:
            raise ValueError(f"offset must be 0 or more, got {offset}")
        with config_scope(self._config), services_scope(self._services):
            return self._services.store.get_sources(search=search, limit=limit, offset=offset)

    def rebuild(
        self, *, ocr: OcrMode | str | None = None, ocr_timeout: float | None = None
    ) -> SyncResult:
        """Rebuild the entire index from scratch."""
        # heavy: data.ingest transitively imports spaCy via wiki
        from lilbee.data.ingest import sync as _sync

        with config_scope(self._config), services_scope(self._services):
            mode = validate_ocr_options(ocr, ocr_timeout)
            with self._running_sync(), temporary_ocr_config(mode, ocr_timeout):
                return run_main(
                    _sync(
                        force_rebuild=True,
                        quiet=True,
                        cancel=self._closing,
                        started_by=_SYNC_STARTER,
                    )
                )

    def remember(
        self,
        text: str,
        *,
        kind: MemoryKind = MemoryKind.FACT,
        shared: bool = False,
    ) -> str:
        """Store a fact or preference in long-term memory; returns its id.

        This library primitive does not consult ``memory_enabled``: that flag
        gates the interactive surfaces (TUI/CLI/MCP/REST) and the chat-prompt
        injection, not direct programmatic access. ``remember`` and ``recall``
        operate as a pair regardless of the flag.
        """
        from lilbee.app.memory import make_memory_row

        with self._model_scope(_MEMORY_MODELS):
            record = make_memory_row(text, self._services.embedder.embed, kind=kind, shared=shared)
            return self._services.store.add_memory(record)

    def recall(self, query: str, *, top_k: int | None = None) -> list[MemoryRow]:
        """Recall facts relevant to *query* (own memories plus agent-shared)."""
        from lilbee.data.store import human_recall_predicate

        with self._model_scope(_MEMORY_MODELS):
            self._services.store.ensure_servable()
            return self._services.store.search_memories(
                self._services.embedder.embed_query(query),
                owner_predicate=human_recall_predicate(),
                top_k=self._config.memory_top_k if top_k is None else top_k,
                max_distance=self._config.memory_max_distance,
            )

    def memories(self) -> list[MemoryRow]:
        """List your memories and the ones agents share with you, newest first."""
        from lilbee.data.store import listed_predicate

        with config_scope(self._config), services_scope(self._services):
            return self._services.store.get_memories(owner_predicate=listed_predicate(LOCAL_OWNER))

    def forget(self, memory_id: str) -> bool:
        """Delete a memory that :meth:`memories` lists; True when it was removed."""
        with config_scope(self._config), services_scope(self._services):
            return self._services.store.delete_memory(memory_id, owner=LOCAL_OWNER)

    def close(self) -> None:
        """Stop each running sync, then release the engine and store. Idempotent.

        Waits for the syncs to end. Called from inside a running sync, by its
        provider for example, it returns at once and the release follows the end
        of that sync.
        """
        self._closing.set()
        with self._idle:
            # The threads of a sync carry the Config of its instance.
            if self._syncing and library_config() is self._config:
                self._release_deferred = True
                return
            self._idle.wait_for(lambda: not self._syncing)
        self._release()

    @contextmanager
    def _model_scope(self, models: tuple[str, ...]) -> Iterator[None]:
        """Scope a call that uses *models*, on the ones the config names now."""
        with config_scope(self._config), services_scope(self._services):
            with self._idle:
                self._apply_model_changes(models)
            yield

    def _sync_models(self) -> tuple[str, ...]:
        """The model settings a sync uses with this config."""
        config = self._config
        if config.contextual_enrichment or (config.wiki and config.wiki_auto_update):
            return ("chat_model", *_SYNC_MODELS)
        return _SYNC_MODELS

    def _changed_models(self, models: tuple[str, ...]) -> dict[str, Any]:
        """Each of *models* whose setting the engine did not take, with its value."""
        wanted = self._config.model_dump(include=set(models))
        applied = self._engine_models
        return {
            name: wanted[name]
            for name in models
            if name not in applied or applied[name] != wanted[name]
        }

    def _apply_model_changes(self, models: tuple[str, ...]) -> None:
        """Reload the server of each of *models* that changed. The caller holds ``_idle``.

        A failed reload does not stop the reload of the other models. The first error is raised.
        """
        # A reload under a running sync gives its later files another model.
        if self._syncing:
            return
        failure: Exception | None = None
        for name, value in self._changed_models(models).items():
            self._engine_models.pop(name, None)
            try:
                if self._own_provider and name == "embedding_model":
                    reconcile_embedding_dim(self._registry, self._config, install=False)
                self._services.reload_role(MODEL_FIELD_TO_ROLE[name], wait=True)
            except Exception as exc:
                failure = failure or exc
            else:
                self._engine_models[name] = value
        if failure is not None:
            raise failure

    @contextmanager
    def _running_sync(self) -> Iterator[None]:
        """Apply the model changes and count one sync as running.

        A close during the sync raises InstanceClosedError.
        """
        with self._idle:
            models = self._sync_models()
            # A sync that brings a model change waits for the running syncs, then reloads.
            if self._changed_models(models):
                self._idle.wait_for(lambda: not self._syncing)
            if self._closing.is_set():
                raise InstanceClosedError(
                    "This lilbee instance is closed. Create a new Lilbee instance to sync."
                )
            self._apply_model_changes(models)
            self._syncing += 1
        try:
            yield
            # The passes after the last file do not stop for a close.
            if self._closing.is_set():
                raise InstanceClosedError(_CLOSED_DURING_SYNC)
        except (asyncio.CancelledError, TaskCancelledError):
            if not self._closing.is_set():
                raise
            raise InstanceClosedError(_CLOSED_DURING_SYNC) from None
        finally:
            with self._idle:
                self._syncing -= 1
                self._idle.notify_all()
                release_is_due = self._release_deferred and not self._syncing
            if release_is_due:
                self._release_after_sync()

    def _release_after_sync(self) -> None:
        """Release for a close from inside a sync; its error must not replace the sync's."""
        try:
            self._release()
        except Exception:
            log.warning("Releasing the closed lilbee instance failed", exc_info=True)

    def _release(self) -> None:
        """Release what the instance holds, once."""
        with self._release_lock:
            if self._released:
                return
            self._released = True
            try:
                with config_scope(self._config):
                    self._services.provider.shutdown()
            finally:
                release_instance_backends(self._services.serial)
            self._services.store.close()
