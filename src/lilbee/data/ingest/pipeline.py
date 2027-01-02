"""Top-level sync orchestration: discovery, dispatch, batching, post-sync hooks."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import os
import threading
import time
from collections import deque
from collections.abc import (
    AsyncGenerator,
    Callable,
    Collection,
    Coroutine,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import accumulate, count
from pathlib import Path
from typing import Any, ParamSpec, TypeVar, cast

from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    SpinnerColumn,
    TimeElapsedColumn,
)

from lilbee.app.services import ServicesStoppingError, get_services
from lilbee.core import settings
from lilbee.core.client_text import for_client, full_text, rewritten
from lilbee.core.config import Config, active_config
from lilbee.core.config.context import one_config_scope
from lilbee.core.remedy import Step, remedy
from lilbee.core.system import DiskSpelling
from lilbee.core.vectors import Vector
from lilbee.core.web_names import is_web_source
from lilbee.data.extract.chunk import (
    ChunkLimitError,
    EmbedWarmError,
    check_embed_window,
    chunk_tokens,
    count_embed_tokens,
)
from lilbee.data.extract.document import (
    extract_batching,
    ingest_archive,
    ingest_document,
    ingest_markdown,
    warn_if_table_model_ignored,
)
from lilbee.data.extract.trace import configure_from_env as configure_trace_from_env
from lilbee.data.ingest.adaptive import (
    AdaptiveController,
    ResizableGate,
    enumerate_fleet_devices,
    make_signal_sampler,
    profile_for,
    resolve_mode,
)
from lilbee.data.ingest.code import ingest_code_sync
from lilbee.data.ingest.discovery import (
    CorpusScan,
    ExclusionReason,
    archive_content_types,
    classify_file,
    discover_corpus,
    discover_files,
    file_hash,
    resolve_source_path,
    resolve_source_root,
)
from lilbee.data.ingest.errors import (
    OVERFLOW_REASON,
    NoEmbeddingModelError,
    error_reason,
    log_reason,
)
from lilbee.data.ingest.fanout import (
    WORKER_LOG_NAME,
    ShardDone,
    ShardOptions,
    ShardSpec,
    aggregate_results,
    plan_fanout,
    run_workers,
)
from lilbee.data.ingest.ignore import IgnoreRules
from lilbee.data.ingest.own_paths import OwnPaths
from lilbee.data.offload import (
    embed_inflight_target,
    ingest_thread_future,
    max_workers,
    owns_ingest_pool,
    to_executor,
    to_ingest_thread,
)
from lilbee.data.store import (
    SOURCE_STAT_UNKNOWN,
    ChunkWrite,
    ConceptRecords,
    FailedPage,
    HeldOut,
    HeldRecord,
    IndexMismatch,
    PageTextRecord,
    SourceMeta,
    SourceMove,
    SourceRecord,
    SourceStat,
    SourceStatBackfill,
    SourceType,
    Store,
    failed_pages,
    source_stat,
)
from lilbee.data.title import derive_title
from lilbee.data.types import (
    CODE_CONTENT_TYPE,
    ChunkRecord,
    DocumentRecords,
    FileChangePlan,
    FileToProcess,
    MemberRecords,
    OcrReport,
    PartialFile,
    ShardId,
    SkippedSource,
    SyncResult,
    _IngestResult,
    failed_page_messages,
)
from lilbee.modelhub.model_availability import model_fix
from lilbee.providers.base import (
    EngineStalledError,
    ProviderError,
    ProviderErrorKind,
    WarmTimeoutError,
)
from lilbee.providers.fleet.gpu_stats import DeviceLike
from lilbee.providers.roles import WorkerRole
from lilbee.providers.truncation import cut_inputs_in_scope, one_truncation_warning
from lilbee.runtime.asyncio_loop import is_executor_shutdown
from lilbee.runtime.cancellation import CancelSignal, TaskCancelledError, stop_waits_on
from lilbee.runtime.console import PlainConsole, ProgressDisplay, live_progress
from lilbee.runtime.cpu import available_cpu_count, cpu_quota
from lilbee.runtime.lock import (
    LibraryRefusedError,
    LockTimeoutError,
    SyncTurnOwner,
    sync_running,
    sync_turn,
    sync_wait_message,
)
from lilbee.runtime.progress import (
    ENGINE_LOAD_MESSAGE,
    ENGINE_LOAD_NOTICE_S,
    BatchProgressEvent,
    BatchStatus,
    ConceptEvent,
    DetailedProgressCallback,
    EmbedEvent,
    EngineLoadEvent,
    EventType,
    ExtractEvent,
    FileDoneEvent,
    FileStartEvent,
    FileStatus,
    OcrBackendUsed,
    OcrStartEvent,
    PlanProgressEvent,
    ProgressEvent,
    SyncDoneEvent,
    SyncWaitEvent,
    noop_callback,
)
from lilbee.runtime.progress.columns import literal_text_column

log = logging.getLogger(__name__)


def _max_concurrent() -> int:
    """Files allowed in their compute phase at once.

    ``cpu_quota()`` (cpu_count // 2) keeps worker storms from starving the TUI's asyncio
    main thread. Vision requests are bounded separately, by the gate around each request.
    """
    config = active_config()
    if config.ingest_max_inflight > 0:
        return config.ingest_max_inflight  # explicit override
    # Auto: keep every embed replica fed. The CPU-bound quota alone leaves a
    # many-core multi-GPU box starved (~4 files/card), so scale admission with
    # the detected fleet size -- no manual cap needed.
    return max(cpu_quota(), embed_inflight_target())


async def _update_concept_graph(
    added: Collection[str] = (),
    updated: Collection[str] = (),
    removed: Collection[str] = (),
    *,
    full: bool = False,
    cancel: CancelSignal | None = None,
    on_progress: DetailedProgressCallback,
) -> None:
    """Backfill the sources ingest did not cover, then re-run Leiden. No-op if disabled.

    The backfill gives concept rows to each source indexed while the setting
    was off (see :mod:`lilbee.retrieval.concepts.backfill`), and says when the
    stored rows owe a full pass: rows it wrote, or rows an earlier sync wrote
    and never reclustered. Removals force one too: their rows are already
    gone, so the touched communities are unrecoverable, and so does a rebuild,
    which re-ingests every source. Adds and updates recluster incrementally.
    The backfill's checkpoint is the last step, recorded only after the
    recluster succeeds, so a sync that stops before it leaves the rows owing a
    recluster and the next sync runs it. The backfill reports each batch of
    sources to *on_progress*; a cancel that callback raises ends the sync, and the
    next sync resumes the backfill. A sync that changed nothing, at the
    checkpoint, returns before the graph dependencies are imported.
    """
    if not active_config().concept_graph:
        return
    from lilbee.retrieval.concepts import concepts_available
    from lilbee.retrieval.concepts.backfill import backfill_concepts, concepts_current

    try:
        services = get_services()
        if not (added or updated or removed or full) and concepts_current(services.store):
            return
        if not concepts_available():
            return
        cg = services.concepts
        backfill = await to_ingest_thread(
            backfill_concepts,
            services.store,
            cg,
            [*added, *updated],
            cancel,
            on_batch=lambda done, total: on_progress(
                EventType.CONCEPT_PROGRESS, ConceptEvent(done=done, total=total)
            ),
        )
        owed = backfill is not None and backfill.recluster
        if (owed or added or updated or removed) and cg.get_graph():
            if removed or full or owed:
                await to_ingest_thread(cg.rebuild_clusters)
            else:
                await to_ingest_thread(cg.rebuild_clusters, set(added), set(updated))
        if backfill is not None and backfill.checkpoint is not None:
            services.store.record_concepts_covered(backfill.checkpoint)
    except TaskCancelledError:
        raise
    except ServicesStoppingError:
        return
    except Exception:
        log.warning("Concept graph update failed", exc_info=True)


async def build_entity_records(records: list[ChunkRecord], source_name: str) -> list[dict] | None:
    """Extract typed entities for ingested chunks. None when the mode is off.

    Gated twice: the ``entity_extraction`` config flag, and a schema already
    induced into the index; absent either, syncs cost nothing. Extraction
    failures degrade to no rows for the file, mirroring concept extraction.
    """
    config = active_config()
    if not config.entity_extraction or not records:
        return None
    from lilbee.retrieval.entities import ExtractorKind, extract_entities, load_schema

    schema = load_schema(get_services().store)
    if schema is None:
        return None
    nlp = None
    if any(t.kind is ExtractorKind.SPACY for t in schema.types):
        from lilbee.retrieval.concepts import concepts_available
        from lilbee.retrieval.concepts.nlp import load_spacy_pipeline

        if concepts_available():
            try:
                nlp = load_spacy_pipeline()
            except ImportError:
                log.warning("spaCy model unavailable; spacy-kind entity types skipped")
    provider = None
    if any(t.kind is ExtractorKind.LLM for t in schema.types):
        provider = get_services().provider
    try:
        return await to_ingest_thread(
            extract_entities,
            cast("list[Mapping[str, Any]]", records),
            schema,
            provider=provider,
            nlp=nlp,
        )
    except Exception:
        log.warning("Entity extraction failed for %s", source_name, exc_info=True)
        return None


async def build_concept_records(
    records: list[ChunkRecord], source_name: str
) -> ConceptRecords | None:
    """Extract concepts for ingested chunks and build their table rows. None if disabled.

    Pure record building, no store access: the rows are buffered on the file's
    ingest result and written once per flush (see :func:`_flush_concept_records`),
    so a large sync pays one concept-table write per flush, not per file.
    """
    if not active_config().concept_graph or not records:
        return None
    from lilbee.retrieval.concepts import concepts_available

    if not concepts_available():
        return None
    try:
        cg = get_services().concepts
        texts = [r["chunk"] for r in records]
        concept_lists = await to_ingest_thread(cg.extract_concepts_batch, texts)
        chunk_ids = [(source_name, r["chunk_index"]) for r in records]
        return await to_ingest_thread(cg.build_concept_records, chunk_ids, concept_lists)
    except ServicesStoppingError:
        return None
    except Exception:
        log.warning("Concept extraction failed for %s", source_name, exc_info=True)
        return None


async def produce_records(
    path: Path,
    source_name: str,
    content_type: str,
    *,
    quiet: bool = False,
    on_progress: DetailedProgressCallback = noop_callback,
    page_texts_out: list[PageTextRecord] | None = None,
    cancel: CancelSignal | None = None,
) -> DocumentRecords:
    """Extract, chunk, and embed a single file into its records, metadata and OCR report.

    The LanceDB write is deferred: records are returned to the caller and written
    in a batched flush (see :func:`_flush_writes`), so bulk ingest pays one
    write-lock acquisition per batch instead of one per file. The per-page text
    dataset rows land in ``page_texts_out`` and are written by the same flush.
    The returned metadata (extraction-provided when available, stem-derived title
    otherwise) stamps every record's ``title`` and updates the source row. The OCR
    report is ``None`` for code and markdown, which never reach OCR. The failed
    pages are the ones whose OCR failed.
    """
    records: list[ChunkRecord]
    ocr: OcrReport | None = None
    failed_pages: tuple[FailedPage, ...] = ()
    page_texts: list[PageTextRecord] = page_texts_out if page_texts_out is not None else []
    if content_type == CODE_CONTENT_TYPE:
        records = await to_ingest_thread(ingest_code_sync, path, source_name, on_progress)
        meta = SourceMeta(title=derive_title(source_name))
    elif path.suffix.lower() == ".md":
        records, meta = await ingest_markdown(
            path, source_name, on_progress, page_texts_out=page_texts
        )
    else:
        records, meta, ocr, failed_pages = await ingest_document(
            path,
            source_name,
            content_type,
            quiet=quiet,
            on_progress=on_progress,
            page_texts_out=page_texts,
            cancel=cancel,
        )

    _stamp_title(records, meta)
    return DocumentRecords(records, meta, ocr, failed_pages)


def _stamp_title(records: Iterable[ChunkRecord], meta: SourceMeta) -> None:
    """Give every record of one source the title of that source's *meta*.

    NULL (not "") for an absent title, so chunk rows match the migration and
    the _sources table, which both persist absence as NULL. Every record
    carries the key: the chunk table takes its columns from the first record
    of a flush batch, so a record without it would drop the title column of
    its neighbours.
    """
    for record in records:
        record["title"] = meta.title or None


def _disk_stat(path: Path) -> SourceStat | None:
    """Current size/mtime of *path* stamped with now, or None when it cannot be stat'd."""
    try:
        st = path.stat()
    except OSError:
        return None
    return SourceStat(st.st_size, st.st_mtime_ns, time.time_ns())


def _stat_unchanged(stored: SourceStat, current: SourceStat) -> bool:
    """Whether the stored stat proves the file unchanged without hashing it.

    Git-style racily-clean guard: a matching (size, mtime) only counts when the
    mtime is strictly older than the time the stat was recorded; a same-size
    edit landing in the same mtime tick is otherwise missed forever.
    """
    if (stored.size_bytes, stored.mtime_ns) != (current.size_bytes, current.mtime_ns):
        return False
    # Unknown capture or mtime >= capture hashes anyway; clock skew can only widen
    # hashing, never widen skipping past the pre-existing same-tick window.
    return stored.captured_ns != SOURCE_STAT_UNKNOWN and current.mtime_ns < stored.captured_ns


def _stat_write_arms_skip(stored: SourceStat | None, current: SourceStat) -> bool:
    """Whether writing *current* lets the next sync skip the hash.

    A file dated ahead of the clock keeps its mtime at or past every capture, so a
    rewrite of the same (size, mtime) never arms the skip; it is not written again.
    """
    drifted = (
        stored is None
        or stored.size_bytes != current.size_bytes
        or stored.mtime_ns != current.mtime_ns
    )
    return drifted or _stat_unchanged(current, current)


@dataclass(frozen=True)
class _FileChangeVerdict:
    """One file's sync verdict: process it, hold it out on its record, or unchanged.

    A held file is not in the index, so it is never counted as unchanged.
    """

    to_process: FileToProcess | None = None
    backfill: SourceStatBackfill | None = None
    is_update: bool = False
    held: bool = False


def _page_titles() -> dict[str, str]:
    """The title of each crawled page, read once for a whole plan pass."""
    return get_services().store.crawl_pages.titles()


def _title_is_stale(name: str, record: SourceRecord, titles: Mapping[str, str]) -> bool:
    """Whether the crawl page table gives the crawled page *name* a title its source row lacks."""
    if not is_web_source(name):
        return False
    title = titles.get(name)
    return title is not None and record.get("title") != title


def _classify_file_change(
    name: str,
    path: Path,
    record: SourceRecord | None,
    held_hashes: dict[str, str],
    titles: Mapping[str, str],
) -> _FileChangeVerdict:
    """Decide one file's verdict: stat-unchanged, hash-unchanged, held out, or process."""
    content_type = classify_file(path)
    if content_type is None:
        raise for_client(ValueError(f"Unsupported file slipped through discovery: {name}"))
    stored_stat = source_stat(record) if record is not None else None
    current_stat = _disk_stat(path)
    stale = record is not None and _title_is_stale(name, record, titles)
    if (
        record is not None
        and not stale
        and stored_stat is not None
        and current_stat is not None
        and _stat_unchanged(stored_stat, current_stat)
    ):
        return _FileChangeVerdict()
    old_hash = record["file_hash"] if record is not None else None
    current_hash = file_hash(path)
    if old_hash == current_hash and not stale:
        # Content verified unchanged; persist the stat pair when that lets the
        # next sync skip the hash.
        backfill = (
            SourceStatBackfill(record, current_stat)
            if record is not None
            and current_stat is not None
            and _stat_write_arms_skip(stored_stat, current_stat)
            else None
        )
        return _FileChangeVerdict(backfill=backfill)
    if held_hashes.get(name) == current_hash:
        # Failed last sync at this exact hash; skip the retry.
        return _FileChangeVerdict(held=True)
    # needs_cleanup=True unconditionally: delete_by_source is idempotent,
    # and this closes the race where a prior ingest wrote chunks but died
    # before upsert_source, leaving orphaned chunks that would duplicate.
    return _FileChangeVerdict(
        to_process=FileToProcess(
            name, path, content_type, current_hash, needs_cleanup=True, stat=current_stat
        ),
        is_update=old_hash is not None,
    )


def _plan_workers() -> int:
    """Worker count for the parallel planning pass: config override, else auto.

    ``config.ingest_workers`` (also set per run by ``add --max-cpus``) wins when
    positive; otherwise size to the container-aware CPU budget so a big corpus
    hashes on every core the pod actually has, not the host's vCPU count.
    """
    configured = active_config().ingest_workers
    return configured if configured > 0 else available_cpu_count()


# How often the plan pass logs progress. The pass can run for tens of minutes on
# a multi-million-file corpus while the Rich bar renders nothing without a TTY
# and stdout is block-buffered when piped; a periodic line (which logging flushes
# per record) keeps a headless run observable instead of looking hung.
_PLAN_LOG_INTERVAL_S = 10.0


class _PlanProgress:
    """Periodic progress for the plan/hash pass: a log line with rate and ETA, and an event.

    The rate counts only the time spent inside plan batches (see :meth:`planning`), not the
    waits while the planner idles for ingest to drain its buffer.

    The log line is emitted at warning level, not info: the default LILBEE_LOG_LEVEL is WARNING,
    so an info line would be filtered before any handler and a headless
    ``lilbee sync`` would show nothing during the plan pass and still look hung.
    """

    def __init__(self, total: int, on_progress: DetailedProgressCallback = noop_callback) -> None:
        self._total = total
        self._on_progress = on_progress
        self._done = 0
        self._planning_s = 0.0
        self._batch_started = time.monotonic()
        self._last = self._batch_started

    @contextlib.contextmanager
    def planning(self) -> Iterator[None]:
        """Count the time inside the block as planning time."""
        self._batch_started = time.monotonic()
        yield
        self._planning_s += time.monotonic() - self._batch_started

    def tick(self) -> None:
        self._done += 1
        now = time.monotonic()
        if now - self._last < _PLAN_LOG_INTERVAL_S:
            return
        self._last = now
        # A cancelled run raises from the callback; the plan stops on its own cancel signal.
        with contextlib.suppress(TaskCancelledError):
            self._on_progress(
                EventType.PLAN_PROGRESS, PlanProgressEvent(examined=self._done, total=self._total)
            )
        elapsed = self._planning_s + (now - self._batch_started)
        rate = self._done / elapsed if elapsed > 0 else 0.0
        remaining = (self._total - self._done) / rate if rate > 0 else 0.0
        log.warning(
            "Planning: examined %d/%d files (%.0f%%, %.0f files/s, ~%.0fs left)",
            self._done,
            self._total,
            100.0 * self._done / self._total,
            rate,
            remaining,
        )


class _StreamStop:
    """Stop signal for a streamed plan: the caller's cancel, or the stream closing.

    Closing the stream has to reach the plan batch in flight, not just the next one.
    Build-vs-buy: the hashers run in a thread pool, so the flag must be a
    thread-visible ``threading.Event``; ``anyio.CancelScope`` is async-only.
    """

    def __init__(self, cancel: CancelSignal | None) -> None:
        self._cancel = cancel
        self._closed = threading.Event()

    def close(self) -> None:
        self._closed.set()

    def is_set(self) -> bool:
        return self._closed.is_set() or (self._cancel is not None and self._cancel.is_set())


def _classify_pooled(
    pool: ThreadPoolExecutor,
    items: list[tuple[str, Path]],
    classify: Callable[[str, Path], _FileChangeVerdict],
    cancel: CancelSignal | None,
    progress: _PlanProgress,
) -> dict[str, _FileChangeVerdict]:
    """Fan *items* across *pool*, returning name -> verdict for what completed."""
    verdicts: dict[str, _FileChangeVerdict] = {}
    futures: dict[Future[_FileChangeVerdict], str] = {}
    for name, path in items:
        if cancel and cancel.is_set():
            break
        futures[pool.submit(classify, name, path)] = name
    for future in as_completed(futures):
        if cancel and cancel.is_set():
            # Drop queued-but-unstarted work; running tasks drain on their own.
            for pending in futures:
                pending.cancel()
            break
        verdicts[futures[future]] = future.result()
        progress.tick()
    return verdicts


def _classify_changes(
    items: list[tuple[str, Path]],
    existing_sources: dict[str, SourceRecord],
    held_hashes: dict[str, str],
    titles: Mapping[str, str],
    cancel: CancelSignal | None,
    *,
    progress: _PlanProgress | None = None,
    pool: ThreadPoolExecutor | None = None,
) -> dict[str, _FileChangeVerdict]:
    """Classify each file (stat + hash) by name, fanning across a thread pool.

    Independent per file and side-effect-free, so pooled classification matches a
    serial pass; ``hashlib`` releases the GIL during digest, giving real speedup
    on a large corpus. Returns name -> verdict. A set ``cancel`` stops promptly:
    submission halts and queued-but-unstarted work is cancelled, so a mid-pass
    cancel over a huge corpus does not hash every remaining file. A *pool* and
    *progress* passed in are shared across the batches of a streamed plan, so the
    ETA covers the whole corpus and the workers are spun up once.
    """

    def _classify(name: str, path: Path) -> _FileChangeVerdict:
        return _classify_file_change(name, path, existing_sources.get(name), held_hashes, titles)

    total = len(items)
    progress = progress or _PlanProgress(total)
    with progress.planning():
        if pool is not None:
            return _classify_pooled(pool, items, _classify, cancel, progress)
        workers = _plan_workers()
        if workers <= 1 or total <= 1:
            verdicts: dict[str, _FileChangeVerdict] = {}
            for name, path in items:
                if cancel and cancel.is_set():
                    break
                verdicts[name] = _classify(name, path)
                progress.tick()
            return verdicts
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lilbee-plan") as owned:
            return _classify_pooled(owned, items, _classify, cancel, progress)


def _plan_file_changes(
    disk_files: dict[str, Path],
    existing_sources: dict[str, SourceRecord],
    cancel: CancelSignal | None,
    held_hashes: dict[str, str] | None = None,
) -> FileChangePlan:
    """Diff every disk file against the store in one pass (see :func:`_plan_items`)."""
    return _plan_items(
        sorted(disk_files.items()), existing_sources, cancel, held_hashes or {}, _page_titles()
    )


def _plan_items(
    items: list[tuple[str, Path]],
    existing_sources: dict[str, SourceRecord],
    cancel: CancelSignal | None,
    held_hashes: dict[str, str],
    titles: Mapping[str, str],
    *,
    progress: _PlanProgress | None = None,
    pool: ThreadPoolExecutor | None = None,
) -> FileChangePlan:
    """Diff *items* (sorted name -> path) against the store, hashing only drifted files.

    A tracked file whose stored (size, mtime) matches the disk stat, and whose
    mtime predates the stat capture (see :func:`_stat_unchanged`), is unchanged
    without reading its bytes; everything else is SHA-256 hashed. A file whose
    current hash matches its record in ``held_hashes`` (set by a prior failed
    attempt) is held out rather than retried every sync, and is reported as held
    out rather than counted unchanged. Edit the file or run
    ``/sync --retry-skipped`` to release the record and try again.

    Classification fans across a thread pool (see :func:`_classify_changes`); the
    plan is assembled from the results in the original sorted order, so a partial
    or reordered completion never yields a wrong or reordered plan -- only a
    shorter one when cancelled mid-pass.
    """
    verdicts = _classify_changes(
        items, existing_sources, held_hashes, titles, cancel, progress=progress, pool=pool
    )

    files_to_process: list[FileToProcess] = []
    added: dict[str, None] = {}
    updated: dict[str, None] = {}
    stat_backfills: list[SourceStatBackfill] = []
    held_out: list[str] = []
    unchanged = 0
    # Assemble in the original sorted order so a partial (cancelled) or reordered
    # completion never changes the plan the serial pass would have produced.
    for name, _path in items:
        verdict = verdicts.get(name)
        if verdict is None:
            continue  # cancelled before this file was classified
        if verdict.to_process is None:
            if verdict.held:
                held_out.append(name)
            else:
                unchanged += 1
            if verdict.backfill is not None:
                stat_backfills.append(verdict.backfill)
            continue
        files_to_process.append(verdict.to_process)
        if verdict.is_update:
            updated[name] = None
        else:
            added[name] = None
    return FileChangePlan(files_to_process, added, updated, unchanged, stat_backfills, held_out)


class _MovePool:
    """Absent sources indexed by content hash, offered to the new files of that content.

    Built once per sync and read across the streamed plan's batches. The store
    gives each moved file one candidate under its write lock, in name order, so
    a file takes the old key a single-pass plan pairs it with however the corpus
    is sharded and whichever writer asks first.
    """

    def __init__(
        self,
        absent: list[str],
        existing_sources: dict[str, SourceRecord],
        failed: Mapping[str, str] | None = None,
    ) -> None:
        by_hash: dict[str, list[str]] = {}
        for name in absent:
            record = existing_sources.get(name)
            if record is not None:
                by_hash.setdefault(record["file_hash"], []).append(name)
        # An absent failed file is offered at the hash it failed at.
        for name, digest in (failed or {}).items():
            by_hash.setdefault(digest, []).append(name)
        # One tuple for each content: every new file of that content is offered the same one.
        self._by_hash = {digest: tuple(sorted(names)) for digest, names in by_hash.items()}

    def load(self, hashes: Iterable[str]) -> None:
        """Make the absent sources with these content hashes known; all are from the start."""

    def candidates(self, file_hash: str) -> tuple[str, ...]:
        """The absent sources with this content hash, in name order."""
        return self._by_hash.get(file_hash, ())


class _IndexMovePool(_MovePool):
    """Absent sources of every slice, found by content hash in the index.

    A fan-out worker holds the source rows of its own slice, and the old name of
    a moved file can belong to any slice. The lookup reads the source table as
    the sync found it: a row written since belongs to a file that is on disk.
    """

    def __init__(self, store: Store, is_absent: Callable[[str], bool]) -> None:
        super().__init__([], {})
        self._store = store
        self._version = store.sources_version()
        self._is_absent = is_absent
        self._loaded: set[str] = set()

    def load(self, hashes: Iterable[str]) -> None:
        """Look up the absent sources with these content hashes, once for each hash."""
        wanted = sorted(set(hashes) - self._loaded)
        self._loaded.update(wanted)
        if self._version is None or not wanted:
            return
        found = self._store.sources_by_hash(wanted, version=self._version)
        for digest, names in found.items():
            absent = tuple(sorted(name for name in names if self._is_absent(name)))
            if absent:
                self._by_hash[digest] = absent


def _moved_failures(store: Store, relocated: list[str]) -> set[str]:
    """The *relocated* files a failure holds out: they moved with their record and stay out."""
    held = store.held_records()
    return {name for name in relocated if name in held and held[name].kind is HeldOut.FAILED}


def _detect_moves(
    files_to_process: list[FileToProcess],
    added: dict[str, None],
    pool: _MovePool,
) -> list[SourceMove]:
    """Offer each brand-new file the absent sources of the same content hash.

    Only additions (files with a new name) can be moves; an update keeps its name.
    When several absent sources share a hash, the store pairs them with the new
    files one-to-one in name order, so a duplicated file that moved takes exactly
    one old key and any leftovers stay indexed under their old key.
    """
    moves: list[SourceMove] = []
    for entry in files_to_process:
        if entry.name not in added:
            continue
        if candidates := pool.candidates(entry.file_hash):
            moves.append(SourceMove(candidates, entry.name, entry.stat))
    return moves


def _apply_moves(
    moved_new: Collection[str],
    files_to_process: list[FileToProcess],
    added: dict[str, None],
) -> tuple[list[FileToProcess], list[str]]:
    """Fold the files a relocation re-keyed out of the add set.

    Drops each moved file from the ingest list and the added set: its chunks were
    re-keyed onto the new source name, not rebuilt. Returns the trimmed
    ``(files_to_process, relocated)``.
    """
    for name in moved_new:
        added.pop(name, None)
    remaining = [e for e in files_to_process if e.name not in moved_new]
    return remaining, sorted(moved_new)


def _in_archive(name: str, on_disk: Callable[[str], bool]) -> bool:
    """Whether source *name* is a member of an archive that *on_disk* finds.

    A member's key is its archive's key, a slash, and its path in the archive.
    """
    cut = name.find("/")
    while cut != -1:
        if on_disk(name[:cut]):
            return True
        cut = name.find("/", cut + 1)
    return False


def _absent_sources(sources: list[SourceRecord], disk_files: dict[str, Path]) -> list[str]:
    """Document sources whose backing file is not on disk this sync.

    A vanished file is never removed on its own (its chunks stay searchable, a
    dead path-link discovered at open time); this set exists only to pair a
    reappeared identical file to its old key in move detection. Imported sources
    have no backing file, so they are excluded. An archive member has no file
    of its own and carries its archive's hash: it is absent only when its
    archive is.
    """
    return [
        s["filename"]
        for s in sources
        if s["filename"] not in disk_files
        and s["source_type"] != SourceType.IMPORTED
        and not _in_archive(s["filename"], disk_files.__contains__)
    ]


def _worker_move_pool(
    store: Store,
    shard: ShardId,
    disk_files: dict[str, Path],
    gone: Collection[str],
    rules: IgnoreRules,
) -> _IndexMovePool:
    """The move pool of one fan-out worker, over the absent sources of every slice.

    The worker walked its own slice, so for a source of another slice it asks the
    disk: the source is absent when no file is at its path or a pattern excludes it.
    An archive member is absent only when its archive is.
    """

    def _on_disk(name: str) -> bool:
        if shard.owns(name):
            return name in disk_files
        resolved = resolve_source_root(name)
        if resolved is None:
            return resolve_source_path(name).is_file()
        base, path = resolved
        return path.is_file() and not rules.excludes_path(path, base=base)

    def _is_absent(name: str) -> bool:
        return name not in gone and not _on_disk(name) and not _in_archive(name, _on_disk)

    return _IndexMovePool(store, _is_absent)


def _move_pool(
    store: Store,
    shard: ShardId | None,
    sources: list[SourceRecord],
    disk_files: dict[str, Path],
    gone: Collection[str],
    rules: IgnoreRules,
) -> _MovePool:
    """The absent sources a brand-new file of this sync can be paired with as a move.

    A failed file moves with its folder, so it stays held out at its new path.
    """
    if shard is not None:
        return _worker_move_pool(store, shard, disk_files, gone, rules)
    absent = [name for name in _absent_sources(sources, disk_files) if name not in gone]
    failed = {
        name: record.file_hash
        for name, record in store.held_records().items()
        if record.kind is HeldOut.FAILED
        and name not in disk_files
        and name not in gone
        and not _in_archive(name, disk_files.__contains__)
    }
    return _MovePool(absent, {source["filename"]: source for source in sources}, failed)


# A plan batch is only done when its slowest hash is, so the first one is small (work
# reaches the fleet within a second) and later ones amortize that barrier.
_PLAN_SHARD_MIN_FILES = 256
_PLAN_SHARD_MAX_FILES = 8192


def _plan_batch_bounds(total: int) -> Iterator[tuple[int, int]]:
    """(start, stop) slices covering *total* files, doubling up to the cap.

    Build-vs-buy: ``itertools.batched`` is the stock slicer but is 3.12+ (floor is
    3.11) and fixed-size, so it cannot ramp the batch size.
    """
    start = 0
    size = _PLAN_SHARD_MIN_FILES
    while start < total:
        stop = min(start + size, total)
        yield start, stop
        start = stop
        size = min(size * 2, _PLAN_SHARD_MAX_FILES)


@dataclass
class _StreamedPlan:
    """Bookkeeping a streamed plan accumulates across its batches.

    ``added`` and ``updated`` are the dicts the ingest pass mutates as files land.
    """

    added: dict[str, None] = field(default_factory=dict)
    updated: dict[str, None] = field(default_factory=dict)
    # Processed files' content hashes, for the held-out records written after the run.
    pending_hashes: dict[str, str] = field(default_factory=dict)
    relocated: list[str] = field(default_factory=list)
    unchanged: int = 0
    # Files a held-out record held out of this run, in plan order (ordered set).
    held_out: dict[str, None] = field(default_factory=dict)
    # Planned file → the sources it wrote with pages whose OCR failed.
    partial: dict[str, list[PartialFile]] = field(default_factory=dict)
    planned: int = 0
    # Files this pass's slice holds, from the discovery walk. Fixed before the
    # first batch is planned, so it is what progress is measured against: the
    # plan's own running totals grow as batches land and cannot say how much of
    # the corpus is left. Summed across a fan-out's workers it is the corpus.
    corpus_total: int = 0

    @property
    def resolved(self) -> int:
        """Files the plan disposed of without ingest, as it disposes of them.

        Unchanged files, held-out held-out files and repointed moves are done
        as far as the corpus is concerned, and nothing downstream ingests them,
        so an incremental sync would otherwise show a handful of changed files
        against the whole corpus. Files a cancelled plan never classified are
        absent from every count and so are not claimed as done.
        """
        return self.unchanged + len(self.held_out) + len(self.relocated)


async def _absorb_plan_batch(
    plan: FileChangePlan, state: _StreamedPlan, moves: _MovePool
) -> list[FileToProcess]:
    """Fold one batch's plan into *state* and return the files it queues for ingest.

    Relocations and stat backfills are written per batch, so they contend with the
    batch flushes and take the same one-shot lock retry.
    """
    store = get_services().store
    entries = plan.files_to_process
    state.unchanged += plan.unchanged
    state.held_out.update(dict.fromkeys(plan.held_out))
    state.added.update(plan.added)
    state.updated.update(plan.updated)

    if new_hashes := [e.file_hash for e in entries if e.name in plan.added]:
        await to_ingest_thread(moves.load, new_hashes)
    detected = _detect_moves(entries, plan.added, moves)
    if detected:
        taken = await to_ingest_thread(_relocate_in_holds, store, detected)
        # A file whose candidates other writers all took is an add.
        entries, relocated = _apply_moves(taken.keys(), entries, plan.added)
        for name in relocated:
            state.added.pop(name, None)
        failures = await to_ingest_thread(_moved_failures, store, relocated)
        state.held_out.update(dict.fromkeys(failures))
        state.relocated.extend(name for name in relocated if name not in failures)
    if plan.stat_backfills:
        backfills = plan.stat_backfills
        await to_ingest_thread(
            _retry_after_lock_timeout, lambda: store.update_source_stats(backfills)
        )

    state.pending_hashes.update((entry.name, entry.file_hash) for entry in entries)
    state.planned += len(entries)
    return entries


async def _plan_batches(
    disk_files: dict[str, Path],
    existing_sources: dict[str, SourceRecord],
    held_hashes: dict[str, str],
    moves: _MovePool,
    state: _StreamedPlan,
    cancel: CancelSignal | None,
    on_progress: DetailedProgressCallback = noop_callback,
) -> AsyncGenerator[list[FileToProcess]]:
    """Plan the corpus batch by batch, yielding each batch's files to ingest.

    Shards are contiguous slices of one sorted item list consumed in order, so
    this delivers the single-pass plan of :func:`_plan_items` in pieces. The next
    batch is planned while the current one ingests, on a dedicated thread: the
    shared ingest pool is saturated by extraction and would stall the stream it
    feeds. Empty batches are not yielded, so the first yield means there is work.
    """
    items = sorted(disk_files.items())
    titles = await to_ingest_thread(_page_titles)
    progress = _PlanProgress(len(items), on_progress)
    stop = _StreamStop(cancel)
    workers = _plan_workers()
    hashers = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lilbee-plan")
    driver = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lilbee-plan-driver")

    def _plan(lo: int, hi: int) -> FileChangePlan:
        return _plan_items(
            items[lo:hi],
            existing_sources,
            stop,
            held_hashes,
            titles,
            progress=progress,
            pool=hashers if workers > 1 else None,
        )

    bounds = list(_plan_batch_bounds(len(items)))
    try:
        ahead = asyncio.ensure_future(to_executor(driver, _plan, *bounds[0])) if bounds else None
        for index, _bound in enumerate(bounds):
            if ahead is None:
                break
            plan = await ahead
            ahead = (
                asyncio.ensure_future(to_executor(driver, _plan, *bounds[index + 1]))
                if index + 1 < len(bounds) and not stop.is_set()
                else None
            )
            entries = await _absorb_plan_batch(plan, state, moves)
            if entries:
                yield entries
    finally:
        stop.close()
        if ahead is not None:
            ahead.cancel()
            # Retrieve the outcome: a prefetch that had already failed would
            # otherwise surface as an unretrieved task exception.
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await ahead
        # No wait: the running batch notices the stop and exits on its own, and a
        # generator being closed must not block the event loop on a hash in flight.
        hashers.shutdown(wait=False)
        driver.shutdown(wait=False)


def detect_pending() -> int:
    """Count files in documents/ that are out of sync with the store.

    Cheap operation: filesystem walk + stat-gated SHA-256 hashing + a single
    sources-table read. No embedding, no writes. Returns the count of files that
    would be ingested (added + updated), which is what the TaskBar hint surfaces.
    A vanished file is not pending work: sync leaves it indexed, so it is not
    counted. Reuses ``_plan_file_changes`` so the diff logic stays single-sourced.
    Honors the held-out records: a file that failed last time at this hash does
    not show up as pending. Blocking: callers on the event loop run it via
    ``asyncio.to_thread``.
    """
    disk_files = discover_files()
    if not disk_files:
        return 0
    store = get_services().store
    existing_sources = {s["filename"]: s for s in store.get_sources()}
    held_hashes = _held_hashes(store)
    plan = _plan_file_changes(disk_files, existing_sources, cancel=None, held_hashes=held_hashes)
    return len(plan.files_to_process)


def _corpus_has_changes(cancel: CancelSignal | None) -> bool:
    """Whether any file would be added or updated; reads the index a batch at a time."""
    disk_files = discover_files()
    store = get_services().store
    held_hashes = _held_hashes(store)
    titles = _page_titles()
    progress = _PlanProgress(len(disk_files))

    def stopped() -> bool:
        return cancel is not None and cancel.is_set()

    def would_process(items: list[tuple[str, Path]], records: dict[str, SourceRecord]) -> bool:
        verdicts = _classify_changes(items, records, held_hashes, titles, cancel, progress=progress)
        return any(verdict.to_process is not None for verdict in verdicts.values())

    indexed: set[str] = set()
    for batch in store.iter_source_records():
        if stopped():
            return False
        indexed.update(record["filename"] for record in batch)
        records = {r["filename"]: r for r in batch if r["filename"] in disk_files}
        if would_process([(name, disk_files[name]) for name in records], records):
            return True
    if stopped():
        return False
    new = sorted((name, path) for name, path in disk_files.items() if name not in indexed)
    return any(would_process(new[lo:hi], {}) for lo, hi in _plan_batch_bounds(len(new)))


# Refused files named in the log line before it falls back to a count.
_EXCLUDED_LOG_SAMPLE = 5
# The reason held out with a failed file whose failure named none.
_NO_REASON = "ingestion produced nothing"
# The cause a retried file keeps when its write to the index failed.
_NOT_WRITTEN = "the write to the index failed"
# The cause a retried file keeps when the engine's error had no message.
_ENGINE_SILENT = "the model engine failed without a message"
# The longest cause a retried file keeps.
_RETRY_REASON_LIMIT = 200
# The text a rebuild embeds once to prove the embedder answers before it drops an index.
_REBUILD_PROBE = "lilbee"
# How often the wait for that check reads the cancel.
_CHECK_POLL_S = 0.2
# The chunk settings in force when the running sync started. Each sync sets it before
# it chunks, and the ingest threads copy it, so the index records the settings the
# sync cut with, not the ones a settings change made current before the write.
_SYNC_CHUNK_SETTINGS: ContextVar[Mapping[str, Any] | None] = ContextVar(
    "lilbee_sync_chunk_settings", default=None
)


def _log_excluded(excluded: dict[str, ExclusionReason]) -> None:
    """Warn once per exclusion reason, naming at most ``_EXCLUDED_LOG_SAMPLE`` files."""
    by_reason: dict[ExclusionReason, list[str]] = {}
    for name, why in excluded.items():
        by_reason.setdefault(why, []).append(name)
    for why, names in by_reason.items():
        shown = sorted(names)[:_EXCLUDED_LOG_SAMPLE]
        more = f" and {len(names) - len(shown)} more" if len(names) > len(shown) else ""
        log.warning("Skipped %d file(s), %s: %s%s", len(names), why.value, ", ".join(shown), more)


def _describe_failures(store: Store, names: Iterable[str]) -> list[SkippedSource]:
    """Each of *names* a failure holds out, with its reason, in order."""
    held = store.held_records()
    return [
        SkippedSource.held(name, record)
        for name in names
        if (record := held.get(name)) is not None and record.kind is HeldOut.FAILED
    ]


def _overflow_inputs() -> str:
    """The settings that decide whether a piece of a file fits the embedding window."""
    c = active_config()
    # An embedder with a token cap cuts to it and never reads max_embed_chars.
    capped = get_services().provider.embed_token_cap(known_only=True) is not None
    chars = "" if capped else f"max_embed_chars={c.max_embed_chars};"
    return (
        f"chunk_size={chunk_tokens()};{chars}"
        f"embedding_model={c.embedding_model};num_ctx={c.num_ctx}"
    )


def _held_hashes(store: Store) -> dict[str, str]:
    """The content hash each held-out path is still held out at, by path.

    A retry holds nothing out. A hold written under the overflow settings is dropped
    once any of them changes, so the next sync plans that file again.
    """
    inputs = _overflow_inputs()
    return {
        path: record.file_hash
        for path, record in store.held_records().items()
        if record.kind is not HeldOut.RETRY and (not record.inputs or record.inputs == inputs)
    }


def _sources_to_plan(
    existing: dict[str, SourceRecord], disk_files: Mapping[str, Path], *, reread_partial: bool
) -> dict[str, SourceRecord]:
    """The source rows to plan against; *reread_partial* makes partly read files plan as changed.

    An archive member's row names its archive as a path prefix, so the archive
    is read again when any member was partly read.
    """
    if not reread_partial:
        return existing
    reread = {
        prefix
        for row in existing.values()
        if failed_pages(row)
        for prefix in accumulate(row["filename"].split("/"), "{}/{}".format)
    } & disk_files.keys()
    return {name: _as_changed(row) if name in reread else row for name, row in existing.items()}


def _as_changed(row: SourceRecord) -> SourceRecord:
    """*row* with no stored hash or stat, so the plan processes its file as an update."""
    changed: SourceRecord = {**row, "file_hash": "", "size_bytes": SOURCE_STAT_UNKNOWN}
    return changed


def _written_partial(
    partial: dict[str, list[PartialFile]], added: Collection[str], updated: Collection[str]
) -> list[PartialFile]:
    """The partly read sources whose planned file reached the index."""
    return [
        source
        for name, sources in partial.items()
        if name in added or name in updated
        for source in sources
    ]


async def _corpus_root(store: Store, shard: ShardId | None, *, retry_skipped: bool) -> Path:
    """The data root whose ``.lilbeeignore`` this sync uses, after a retry released the failures.

    Only a sync that is not a worker releases them, so a fan-out releases them once.
    """
    if shard is not None:
        return shard.corpus_root
    if retry_skipped:
        await to_ingest_thread(store.release_failed)
    return active_config().data_root


def _retry_reason(reason: str) -> str:
    """The cause a retried file keeps: its first line of text, no exception type, bounded."""
    kind, separator, message = reason.partition(": ")
    if separator and kind.isidentifier():
        reason = message
    line = next((text.strip() for text in reason.splitlines() if text.strip(" .")), "")
    return line.rstrip(".")[:_RETRY_REASON_LIMIT] or _ENGINE_SILENT


def _failure_record(digest: str, reason: str, inputs: str) -> HeldRecord:
    """The hold of a failed file; an embedding overflow keeps the settings it overflowed under."""
    kept = inputs if reason == OVERFLOW_REASON else ""
    return HeldRecord(HeldOut.FAILED, digest, full_text(reason), kept, str(reason))


def _retry_record(digest: str, cause: str) -> HeldRecord:
    """The hold of a file the next sync tries again."""
    reason = rewritten(cause, _retry_reason)
    return HeldRecord(HeldOut.RETRY, digest, full_text(reason), client_reason=str(reason))


def _persist_failures(
    store: Store,
    pending_hashes: dict[str, str],
    reasons: dict[str, str],
    failed: Iterable[str],
    retry: Mapping[str, str],
    shard: ShardId | None,
) -> None:
    """Hold each of *failed* out of later syncs, and mark each of *retry* to try again.

    Each record is at the hash this sync planned the file at. A file that ingests
    cleanly needs no step: its new source row records nothing. Every other retry
    record of the *shard*'s paths (all paths with no shard) is released, so no
    record outlives a moved or deleted file. A write that cannot take the lock is
    logged, and those files are tried again next sync.
    """
    owns = shard.owns if shard is not None else None
    inputs = _overflow_inputs()
    held = {
        name: _failure_record(fhash, reasons.get(name, _NO_REASON), inputs)
        for name in failed
        if (fhash := pending_hashes.get(name))
    }
    held |= {
        name: _retry_record(fhash, cause)
        for name, cause in retry.items()
        if (fhash := pending_hashes.get(name))
    }
    try:
        _retry_after_lock_timeout(lambda: store.hold_failed(held))
    except LockTimeoutError as error:
        log.error("Could not hold %d failed file(s) out of the next sync: %s", len(held), error)
    try:
        _retry_after_lock_timeout(lambda: store.release_retries(retry.keys(), owns))
    except LockTimeoutError as error:
        log.error("Could not release the retry records this sync did not renew: %s", error)


def _report_index_mismatch(store: Store) -> IndexMismatch | None:
    """Name an index built with another embedder than cfg; the sync leaves it as it is.

    An unchanged corpus never reaches the write gate that refuses such an index,
    so without this a sync finishes green over an index search refuses. Wiping
    it is the caller's decision, never the sync's.
    """
    mismatch = store.embedding_mismatch()
    if mismatch is None:
        return None
    log.warning("Sync left the index as it is: %s", mismatch)
    return mismatch.describe()


def _prepare_forced_rebuild(store: Any) -> bool:
    """Ready the index for a forced rebuild; True when the rebuild runs in place (blocking).

    A store with chunks and no embedder mismatch (name or engine), with or without a stamp,
    is rebuilt in place and a file that fails keeps its chunks. An empty store, or one built
    by another embedder or engine, is dropped after its memories are re-embedded. Nothing is
    dropped when the embedder cannot embed the memories. One embed call first measures the
    width the embedder serves and sets ``embedding_dim`` to it, so a rebuild after a width
    change is judged and written at that width, and a silent embedder stops the rebuild
    before it changes the index. Run off the event loop.
    """
    config = active_config()
    width_before = config.embedding_dim
    try:
        return _forced_rebuild_at_served_width(store)
    except Exception:
        config.embedding_dim = width_before
        raise


def _forced_rebuild_at_served_width(store: Any) -> bool:
    """Adopt the width the embedder serves, then drop or keep the index (see the caller)."""
    embedder = get_services().embedder
    if embedder.embedding_available():
        try:
            embedder.adopt_served_width(_REBUILD_PROBE)
        except Exception as error:
            raise _rebuild_stopped(error) from error
    in_place = store.embedding_mismatch() is None and (
        store.get_meta() is not None or store.count_chunks() > 0
    )
    if not in_place:
        _require_embedding_model()

    def embed(texts: list[str]) -> list[Vector]:
        try:
            if not embedder.embedding_available():
                raise for_client(
                    ProviderError(
                        "The embedding model is not available, so the memories cannot be "
                        "re-embedded.",
                        kind=ProviderErrorKind.NOT_FOUND,
                    )
                )
            return embedder.embed_batch(texts)
        except Exception as error:
            raise _rebuild_stopped(error) from error

    if in_place:
        if embedder.embedding_available():
            store.rebuild_memory_embeddings(embed)
    else:
        store.drop_all(embed)
    return in_place


def _rebuild_stopped(error: Exception) -> RuntimeError:
    return for_client(
        RuntimeError(
            "Rebuild stopped and the index is unchanged: the embedding model did not answer "
            f"({error})."
        )
    )


def _reconcile_missing(
    disk_files: dict[str, Path],
    sources: list[SourceRecord],
    failed: Iterable[str],
    skipped: Iterable[str],
    held: Iterable[str],
) -> list[str]:
    """On-disk document files absent from the store that no mechanism accounts for.

    A file discovery found and classified that ended up in neither the sources table
    nor any of the accounting sets was dropped with no signal -- the silent
    data-loss case (a scanned PDF that never made it into the index yet reported no
    error). Everything legitimately not indexed is excluded: a failed extraction is in
    ``failed``, a zero-text file this run attempted is in ``skipped``, a file this run
    held out on its record is in ``held``, and an unsupported type was never
    returned by discovery in the first place. ``held`` is the run's held-out set, not
    every record: a stale record (file edited since it failed) must not hide a drop.
    """
    accounted = {s["filename"] for s in sources} | set(failed) | set(skipped) | set(held)
    return sorted(name for name in disk_files if name not in accounted)


def _missing_from_index(
    store: Store,
    shard: ShardId | None,
    disk_files: dict[str, Path],
    failed: Iterable[str],
    skipped: Iterable[str],
    held: Iterable[str],
) -> list[str]:
    """The files of this sync's scope that :func:`_reconcile_missing` names.

    A worker asks the index for names alone, in one pass over the name column:
    it does not read the source rows of its slice a second time.
    """
    if shard is None:
        return _reconcile_missing(disk_files, store.get_sources(), failed, skipped, held)
    waived = {*failed, *skipped, *held}
    return sorted(store.missing_sources(name for name in disk_files if name not in waived))


def _ignored_sources(sources: list[SourceRecord], rules: IgnoreRules) -> list[str]:
    """Indexed sources a ``.lilbeeignore`` now excludes.

    Asked of the patterns rather than of discovery, which cannot tell an excluded
    file from a lost one -- both simply stop being yielded, and the two need
    opposite handling. Reading every source rather than only the undiscovered
    ones keeps the answer independent of which slice of the corpus this pass
    walked. Imported sources have no file to match a pattern against.
    """
    ignored = []
    for source in sources:
        if source["source_type"] == SourceType.IMPORTED:
            continue
        resolved = resolve_source_root(source["filename"])
        if resolved is not None and rules.excludes_path(resolved[1], base=resolved[0]):
            ignored.append(source["filename"])
    return ignored


def _forget_ignored(sources: list[SourceRecord], rules: IgnoreRules) -> list[str]:
    """Drop sources the patterns now exclude from the index. Returns what went.

    A corpus-wide pass: it reads every source, so one worker of a fan-out must
    not run it. No held-out record is written either, because the ignore file is
    itself the durable statement -- a record could only outlive it and hold a
    source out after its pattern was deleted. Deleting the pattern brings the
    source back on the next sync.
    """
    names = _ignored_sources(sources, rules)
    if not names:
        return []
    removed = list(get_services().store.remove_documents(names).removed)
    _forget_in_wiki(removed)
    return removed


def _own_file_sources(
    sources: list[SourceRecord], disk_files: dict[str, Path], corpus_root: Path
) -> list[str]:
    """Indexed sources whose file is one of lilbee's own; no walk yields one."""
    own = OwnPaths(corpus_root, DiskSpelling())
    absent = _absent_sources(sources, disk_files)
    return [name for name in absent if own.holds_listed(resolve_source_path(name))]


def _forget_refused(names: list[str], *, forget_in_wiki: bool) -> list[str]:
    """Drop the indexed sources *names*, which discovery refuses. Returns what went."""
    if not names:
        return []
    removed = list(get_services().store.remove_documents(names).removed)
    if forget_in_wiki:
        _forget_in_wiki(removed)
    return removed


def _finish_in_place_rebuild(store: Store, rules: IgnoreRules, any_failed: bool) -> list[str]:
    """Drop the sources of vanished files; stamp the store when every file was rebuilt."""
    if not any_failed:
        store.restamp_meta(_SYNC_CHUNK_SETTINGS.get())
    return _forget_vanished(rules)


def _forget_vanished(rules: IgnoreRules) -> list[str]:
    """Drop the document sources whose file is gone, as a rebuild that dropped the index would.

    A corpus-wide pass, run by the parent after the files were ingested again.
    """
    store = get_services().store
    names = _absent_sources(store.get_sources(), discover_corpus(None, rules).files)
    if not names:
        return []
    removed = list(store.remove_documents(names).removed)
    _forget_in_wiki(removed)
    return removed


def _forget_in_wiki(removed: list[str]) -> None:
    """Drop removed sources from the wiki's browse index."""
    # circular: lilbee.app.ingest imports this module for sync
    from lilbee.app.ingest import forget_removed_from_wiki_index

    forget_removed_from_wiki_index(removed, get_services().store)


def _show_current_paths_in_wiki() -> None:
    """Render again each wiki page that shows a path its cited source no longer has."""
    # circular: lilbee.app.ingest imports this module for sync
    from lilbee.app.ingest import show_current_paths_in_wiki

    show_current_paths_in_wiki()


def _forget_missing_in_wiki() -> None:
    """Drop from the wiki's browse index what the workers of a fan-out that stopped removed."""
    # circular: lilbee.app.ingest imports this module for sync
    from lilbee.app.ingest import forget_missing_from_wiki_index

    forget_missing_from_wiki_index(get_services().store)


def _sources_in_scope(store: Store, shard: ShardId | None) -> list[SourceRecord]:
    """The source rows this sync plans against: all of them, or a worker's own slice."""
    if shard is None:
        return store.get_sources()
    return store.get_sources_where(shard.owns)


@dataclass(frozen=True)
class _ScannedCorpus:
    """What a sync reads off the disk and the index before it plans: blocking work."""

    scan: CorpusScan
    existing_sources: dict[str, SourceRecord]
    ignored: list[str]
    refused: list[str]
    moves: _MovePool


def _scan_corpus(
    store: Store,
    shard: ShardId | None,
    rules: IgnoreRules,
    *,
    force_rebuild: bool,
    prune_ignored: bool,
) -> _ScannedCorpus:
    """Walk the corpus, read the sources and drop the ones the corpus now refuses.

    Blocking: a sync calls it on the ingest pool so the loop keeps answering requests.
    """
    if shard is None:
        store.finish_removals()
    scan = discover_corpus(shard, rules)
    sources = _sources_in_scope(store, shard)
    # A rebuild plans every file as new: nothing is unchanged, held out or moved, so each
    # file is chunked and embedded again and replaces its own chunks when its write lands.
    existing_sources = {} if force_rebuild else {s["filename"]: s for s in sources}
    # Opt-in, and corpus-wide: a worker reads one slice of the sources, so it
    # leaves this pass to the parent.
    ignored = _forget_ignored(sources, rules) if prune_ignored and shard is None else []
    # A worker removes only keys from its own slice; the parent reconciles the wiki index.
    corpus_root = active_config().data_root if shard is None else shard.corpus_root
    own_files = _own_file_sources(sources, scan.files, corpus_root)
    unindexed = [name for name in scan.excluded if name in existing_sources]
    refused = _forget_refused([*unindexed, *own_files], forget_in_wiki=shard is None)
    # Sources whose backing file is not on disk this pass. A vanished file is NOT
    # removed: it stays indexed and searchable, a dead path-link the user
    # discovers only when they try to open it, and the set pairs a reappeared
    # identical file to its old key below. What was just removed leaves the set,
    # where it could otherwise capture a real move.
    gone = set(ignored) | set(refused)
    moves = (
        _MovePool([], {})
        if force_rebuild
        else _move_pool(store, shard, sources, scan.files, gone, rules)
    )
    return _ScannedCorpus(scan, existing_sources, ignored, refused, moves)


async def _await_embedding_model(
    on_progress: DetailedProgressCallback, cancel: CancelSignal | None
) -> None:
    """Require the embedding model, and report a check that waits for the engine to load.

    A cancel ends the wait, and tells the check in its thread to stop waiting too.
    """
    stop = _StreamStop(cancel)
    with stop_waits_on(stop):
        check = ingest_thread_future(_require_embedding_model)
    # An abandoned check still ends with an error that nothing else reads.
    check.add_done_callback(lambda done: done.cancelled() or done.exception())
    loop = asyncio.get_running_loop()
    notice_at: float | None = loop.time() + ENGINE_LOAD_NOTICE_S
    poll_s = min(_CHECK_POLL_S, ENGINE_LOAD_NOTICE_S)
    try:
        while not stop.is_set() and not (await asyncio.wait([check], timeout=poll_s))[0]:
            if notice_at is not None and loop.time() >= notice_at:
                notice_at = None
                on_progress(EventType.ENGINE_LOAD, EngineLoadEvent(message=ENGINE_LOAD_MESSAGE))
        # The check gives up on a cancel too; its error must not replace the cancel.
        if stop.is_set():
            raise asyncio.CancelledError
        await check
    finally:
        stop.close()


def _require_embedding_model() -> None:
    """Refuse ingest without an embedding model, or with a window smaller than one chunk.

    Ingest has no degraded mode: without one, every chunk fails to embed after
    the run has already paid the parse and OCR cost. Search and chat fall back
    to keyword via embedding_available() and carry on.
    """
    if not get_services().embedder.validate_model():
        ref = active_config().embedding_model
        found = f"'{ref}' is not available: " if ref else "None is configured: "
        advice = "pull one and set embedding_model."
        if ref:
            fix = model_fix(ref)
            advice = f"{fix[0].lower()}{fix[1:]}, or set a different embedding_model."
        detail = found + remedy(Step.PICK_EMBEDDING_MODEL, advice)
        raise for_client(NoEmbeddingModelError("Ingest needs an embedding model. " + detail))
    # A count through the embedder starts its engine, as the first chunk would, so the
    # window read next is the one the engine serves (TEI's /info), not the launch plan.
    # When the count fails, the engine is not up: each file then fails on its own count
    # and the next sync adds it, so the failure here does not stop the sync. An engine
    # that cannot finish starting at chunk_size stops the sync: every file would fail
    # the same way. A known window smaller than one chunk is still the first refusal; that
    # read sends no request, since any request starts the same slow launch again.
    try:
        count_embed_tokens("\n")
    except EngineStalledError:
        raise
    except WarmTimeoutError as exc:
        check_embed_window(known_only=True)
        config = active_config()
        raise EmbedWarmError(config.embedding_model, chunk_tokens(), exc.wait_s) from exc
    except ProviderError:
        pass
    check_embed_window()


async def _run_post_ingest_passes(
    store: Any,
    *,
    indexed_anything: bool,
    cluster_added: Collection[str],
    cluster_updated: Collection[str],
    cluster_removed: Collection[str],
    touched: set[str],
    cancel: CancelSignal | None,
    on_progress: DetailedProgressCallback,
    recluster_all: bool = False,
) -> None:
    """Index maintenance, concept clusters, the wiki hook, and the entity lifecycle.

    The index pass runs when this sync indexed something or the store reports chunk
    rows its indexes do not cover, so a stopped sync's files get them next. The concept
    clusters are recomputed only when a source was added, updated or removed,
    or the stored concept rows owe a recluster: a relocation changes no
    co-occurrence. The concept backfill runs every sync and costs nothing once
    it is current, so turning the concept setting on needs no separate
    operation. Every sync renders again each wiki page that shows a path its
    cited source no longer has, so the next sync repairs a page a stopped one
    left. The wiki hook and the entity lifecycle run every sync (a cheap no-op
    when off or already current): the wiki index takes what any sync wrote and
    no refresh read, and turning the entity setting on takes effect without a
    separate operation.
    """
    if indexed_anything or not store.indexes_current():
        store.ensure_fts_index()
        store.ensure_scalar_indexes()
        store.ensure_vector_index()
        store.optimize_sources()
    await _update_concept_graph(
        cluster_added,
        cluster_updated,
        cluster_removed,
        full=recluster_all,
        cancel=cancel,
        on_progress=on_progress,
    )
    await to_ingest_thread(_show_current_paths_in_wiki)
    await _update_wiki(touched, active_config())

    from lilbee.retrieval.entities.lifecycle import ensure_entities

    await to_ingest_thread(ensure_entities, cancel)


async def _update_wiki(named: set[str], config: Config) -> None:
    """Refresh the wiki index, and regenerate pages when auto-update is on.

    The index refresh runs whenever the wiki is enabled, because it spends no
    LLM call and it is what lets the browse tree list a page the moment its
    document lands. It takes *named* and every source the store holds that no
    refresh has read, whichever sync wrote it. Regeneration is the expensive
    half and stays behind wiki_auto_update.

    Best effort: the ingest itself already succeeded and `lilbee wiki update`
    re-runs the regeneration, so a wiki failure must not skip the post-ingest
    entity pass or the reconciliation guard.
    """
    if not config.wiki:
        return
    # circular: lilbee.wiki imports lilbee.data.ingest.file_hash, so the
    # post-ingest hook stays function-local at this boundary.
    from lilbee.wiki.ingest import incremental_update
    from lilbee.wiki.stubs import refresh_owed_sources

    changed = named
    try:
        changed = named | await to_ingest_thread(
            refresh_owed_sources, get_services().store, config, named
        )
    except Exception:
        log.warning("Wiki index refresh failed after sync", exc_info=True)

    if not config.wiki_auto_update or not changed:
        return
    try:
        await incremental_update(changed, config)
    except Exception:
        log.warning("Wiki auto-update failed after sync", exc_info=True)


class IngestWorkersError(ProviderError, RuntimeError):
    """A fan-out whose workers failed; the full text names their logs."""


def _worker_failure_message(failures: list[ShardDone], specs: list[ShardSpec]) -> str:
    """What a failed fan-out reports; the files its workers finished are in the index."""
    detail = "; ".join(
        f"worker {failure.index} ({specs[failure.index].config.data_root / WORKER_LOG_NAME}): "
        f"{failure.error}"
        for failure in failures
    )
    return (
        f"{len(failures)} ingest worker(s) failed: {detail}. "
        "The files the workers finished are in the index: "
        "re-running sync continues from where they stopped."
    )


async def _sync_across_workers(
    specs: list[ShardSpec],
    store: Store,
    *,
    prune_ignored: bool = False,
    rebuild: bool = False,
    options: ShardOptions,
    quiet: bool,
    on_progress: DetailedProgressCallback,
    cancel: CancelSignal | None,
) -> SyncResult:
    """Ingest on one worker per GPU, each writing the one index, then run the corpus-wide passes."""
    await to_ingest_thread(store.finish_removals)
    try:
        verdicts = await run_workers(
            specs, options=options, quiet=quiet, on_progress=on_progress, cancel=cancel
        )
        if cancel is not None and cancel.is_set():
            raise asyncio.CancelledError
        if failures := [verdict for verdict in verdicts if verdict.error is not None]:
            raise IngestWorkersError(
                _worker_failure_message(failures, specs),
                public_message=(
                    f"{len(failures)} ingest worker(s) failed. Check the server logs for details. "
                    "Re-running sync continues from where they stopped."
                ),
            )
    except BaseException:
        await to_ingest_thread(_forget_missing_in_wiki)
        raise
    result = aggregate_results(verdicts)
    if rebuild:
        rules = IgnoreRules.for_corpus(active_config().data_root)
        vanished = await to_ingest_thread(
            _finish_in_place_rebuild, store, rules, bool(result.failed)
        )
        result.removed = [*vanished, *result.removed]
    touched = set(result.added) | set(result.updated) | set(result.relocated)
    # No worker tells the wiki index what it removed, and a pass with no extractor drops nothing.
    await to_ingest_thread(_forget_in_wiki, result.removed)
    # No worker sees the whole corpus, so each one leaves this pass to the parent.
    if prune_ignored:
        ignored = await to_ingest_thread(
            _forget_ignored, store.get_sources(), IgnoreRules.for_corpus(active_config().data_root)
        )
        result.removed = [*ignored, *result.removed]
    await _run_post_ingest_passes(
        store,
        indexed_anything=bool(touched),
        cluster_added=result.added,
        cluster_updated=result.updated,
        cluster_removed=result.removed,
        touched=touched,
        cancel=cancel,
        on_progress=on_progress,
        recluster_all=rebuild,
    )
    on_progress(
        EventType.SYNC_DONE,
        SyncDoneEvent(
            added=len(result.added),
            updated=len(result.updated),
            removed=len(result.removed),
            failed=len(result.failed),
            skipped=len(result.skipped),
            relocated=len(result.relocated),
            partial=len(result.partial),
        ),
    )
    return result


_SyncParams = ParamSpec("_SyncParams")
# What a sync that names no starter is called in the message of a sync that waits for it.
DEFAULT_SYNC_STARTER = "lilbee"


def _marks_sync_running(
    run: Callable[_SyncParams, Coroutine[Any, Any, SyncResult]],
) -> Callable[_SyncParams, Coroutine[Any, Any, SyncResult]]:
    """Hold the data root's sync mark for the whole run, so a reset refuses meanwhile.

    Under the mark, the sync also takes the data root's sync turn before it plans, so
    syncs run one after another and none syncs the files of another that runs. A
    fan-out worker runs under its parent's turn, and a data root that cannot hold the
    mark cannot hold the turn either; neither takes it.
    """

    @functools.wraps(run)
    async def _marked(*args: _SyncParams.args, **kwargs: _SyncParams.kwargs) -> SyncResult:
        data_root = active_config().data_root
        # ``cancel``, ``shard``, ``on_progress`` and ``started_by`` are keyword-only on a
        # sync, so they are never in *args*.
        cancel = cast("CancelSignal | None", kwargs.get("cancel"))
        worker = kwargs.get("shard") is not None
        # The services come before the mark.
        store = (await asyncio.to_thread(get_services)).store

        async def _run() -> SyncResult:
            # The sync walks and names sources by the registry config.toml holds at its
            # start; a worker keeps its parent's.
            if not worker:
                await asyncio.to_thread(settings.overlay_persisted_roots, active_config())
            with store.registry_pinned():
                return await run(*args, **kwargs)

        async with sync_running(data_root, cancel) as marked:
            if not marked or worker:
                return await _run()
            async with _sync_turn_for(data_root, cancel, kwargs):
                return await _run()

    return _marked


def _sync_turn_for(
    data_root: Path, cancel: CancelSignal | None, kwargs: dict[str, Any]
) -> contextlib.AbstractAsyncContextManager[None]:
    """The sync turn of *data_root* for the sync called with *kwargs*; a wait is reported."""
    on_progress = cast("DetailedProgressCallback", kwargs.get("on_progress", noop_callback))
    started_by = cast("str", kwargs.get("started_by", DEFAULT_SYNC_STARTER))

    def _report_wait(owner: SyncTurnOwner | None) -> None:
        message = sync_wait_message(owner)
        log.info(message)
        on_progress(
            EventType.SYNC_WAIT,
            SyncWaitEvent(
                message=message,
                holder=owner.started_by if owner else None,
                pid=owner.pid if owner else None,
            ),
        )

    return sync_turn(data_root, cancel, started_by=started_by, on_wait=_report_wait)


@_marks_sync_running
@owns_ingest_pool
@one_truncation_warning
async def sync(
    force_rebuild: bool = False,
    quiet: bool = False,
    *,
    on_progress: DetailedProgressCallback = noop_callback,
    cancel: CancelSignal | None = None,
    retry_skipped: bool = False,
    prune_ignored: bool = False,
    shard: ShardId | None = None,
    started_by: str = DEFAULT_SYNC_STARTER,
) -> SyncResult:
    """Sync documents/ with the vector store.
    Returns a SyncResult with the added/updated/removed/unchanged/failed/skipped lists.
    When *quiet* is True, the Rich progress bar is suppressed (for JSON output).
    When *cancel* is set, planning and processing stop between files without
    data loss (completed work is flushed) and CancelledError is raised.
    When *retry_skipped* is set, the records of failed files are released so this
    sync attempts those files again, and partly read files are read again;
    *force_rebuild* clears removals too.
    When *prune_ignored* is set, sources a ``.lilbeeignore`` now excludes are
    dropped from the index. Off by default: the patterns govern what sync takes
    in, and removing what a past sync already indexed is the caller's decision.
    A *shard* runs this sync as one worker of a multi-GPU fan-out: it writes its
    slice of the corpus to the index and leaves the corpus-wide passes to the parent.
    *started_by* names what started this sync, for the message a sync that waits for
    it shows; ``_marks_sync_running`` reads it.
    The sync keeps the settings it starts with, except the ones it writes itself.
    """
    from lilbee.app.settings import reindex_values

    with one_config_scope():
        token = _SYNC_CHUNK_SETTINGS.set(reindex_values(active_config()))
        try:
            return await _sync(
                force_rebuild,
                quiet,
                on_progress=on_progress,
                cancel=cancel,
                retry_skipped=retry_skipped,
                prune_ignored=prune_ignored,
                shard=shard,
                started_by=started_by,
            )
        finally:
            _SYNC_CHUNK_SETTINGS.reset(token)


async def _sync(
    force_rebuild: bool,
    quiet: bool,
    *,
    on_progress: DetailedProgressCallback,
    cancel: CancelSignal | None,
    retry_skipped: bool,
    prune_ignored: bool,
    shard: ShardId | None,
    started_by: str,
) -> SyncResult:
    """The body of ``sync``, run while the sync's chunk settings snapshot is set."""
    from lilbee.app.settings import chunk_drift

    config = active_config()
    _store = get_services().store

    in_place = force_rebuild and (
        shard is not None or await to_ingest_thread(_prepare_forced_rebuild, _store)
    )

    await to_ingest_thread(config.documents_dir.mkdir, parents=True, exist_ok=True)
    index_mismatch = await to_ingest_thread(_report_index_mismatch, _store)
    corpus_root = await _corpus_root(_store, shard, retry_skipped=retry_skipped)
    # The plan probes the devices and walks the corpus for its size. A sync with
    # nothing to ingest starts no workers; a rebuild or a retry always has work.
    if (
        shard is None
        and (specs := await to_ingest_thread(plan_fanout))
        and (force_rebuild or retry_skipped or await to_ingest_thread(_corpus_has_changes, cancel))
    ):
        merged = await _sync_across_workers(
            specs,
            _store,
            prune_ignored=prune_ignored,
            options=ShardOptions(
                parent_pid=os.getpid(), rebuild=force_rebuild, retry_skipped=retry_skipped
            ),
            rebuild=in_place,
            quiet=quiet,
            on_progress=on_progress,
            cancel=cancel,
        )
        drift = await to_ingest_thread(chunk_drift, config)
        return merged.model_copy(update={"index_mismatch": index_mismatch, "chunk_drift": drift})

    rules = await to_ingest_thread(IgnoreRules.for_corpus, corpus_root)
    # The disk walk and the index reads and drops before planning block, so they run
    # on the ingest pool, not on the loop.
    corpus = await to_ingest_thread(
        _scan_corpus, _store, shard, rules, force_rebuild=force_rebuild, prune_ignored=prune_ignored
    )
    scan, disk_files, ignored, refused, moves = (
        corpus.scan,
        corpus.scan.files,
        corpus.ignored,
        corpus.refused,
        corpus.moves,
    )
    existing_sources = corpus.existing_sources
    held_hashes = {} if force_rebuild else await to_ingest_thread(_held_hashes, _store)

    failed: dict[str, None] = {}
    # Refused formats start the run skipped; they get no held-out record (no planned hash).
    skipped: dict[str, OcrReport | None] = dict.fromkeys(scan.excluded)
    # filename → why it was skipped/failed (for reporting)
    reasons: dict[str, str] = {name: why.value for name, why in scan.excluded.items()}
    # filename → the cause of the engine or write failure the next sync retries
    retry_next: dict[str, str] = {}
    _log_excluded(scan.excluded)

    # The planning pass stats (and where needed hashes) every file on disk, batch by
    # batch off the event loop and overlapped with ingest. A brand-new file whose
    # content hash matches an absent source is folded in per batch as a move, not an
    # add: repointed in place so its chunks and embeddings are reused, not rebuilt.
    state = _StreamedPlan(corpus_total=len(disk_files))
    added, updated, pending_hashes = state.added, state.updated, state.pending_hashes
    plan_batches = _plan_batches(
        disk_files,
        _sources_to_plan(existing_sources, disk_files, reread_partial=retry_skipped),
        held_hashes,
        moves,
        state,
        cancel,
        on_progress,
    )

    # Ingest files (with optional progress bar). Only non-empty batches are yielded,
    # so the first one arriving is what proves there is work to do.
    try:
        first = await anext(plan_batches, None)
        if first is not None:
            # Hold the embed fleet resident for the whole batch: an unevenly loaded
            # replica must not idle-unload and reload cold mid-run (which snowballs
            # into a fleet collapse). The ContextVar propagates into the ingest
            # thread pool, where the fleet actually spawns on the first embed.
            from lilbee.providers.fleet.ingest_warmth import keep_fleet_warm

            with keep_fleet_warm():
                await _await_embedding_model(on_progress, cancel)
                await ingest_stream(
                    _chain_plan_batches(first, plan_batches),
                    added,
                    updated,
                    failed,
                    skipped,
                    plan=state,
                    quiet=quiet,
                    on_progress=on_progress,
                    cancel=cancel,
                    retry_next=retry_next,
                    reasons=reasons,
                    partial=state.partial,
                )
        if cancel is not None and cancel.is_set():
            # The stream stops feeding on cancel, so ingest can drain its
            # admitted files and return without raising. A cancelled run must
            # not go on to write held-out records or reconcile an unplanned corpus.
            raise asyncio.CancelledError
    finally:
        # Idempotent, and the only close when the stream is never consumed.
        await plan_batches.aclose()
    relocated = state.relocated

    # A flush or engine failure is not a verdict on the file: it is planned again next sync.
    held = [name for name in (*failed, *skipped) if name not in retry_next]
    await to_ingest_thread(
        _persist_failures,
        _store,
        pending_hashes,
        reasons,
        held,
        retry_next,
        shard,
    )

    vanished = (
        await to_ingest_thread(_finish_in_place_rebuild, _store, rules, bool(failed))
        if in_place and shard is None
        else []
    )
    if shard is None:
        # The passes are corpus-wide, so a fan-out runs them once, in the parent.
        await _run_post_ingest_passes(
            _store,
            indexed_anything=bool(state.planned or relocated),
            cluster_added=added,
            cluster_updated=updated,
            cluster_removed=[*ignored, *refused, *vanished],
            touched=set(added) | set(updated) | set(relocated),
            cancel=cancel,
            on_progress=on_progress,
            recluster_all=in_place,
        )

    # Reconciliation guard against silent data loss: any on-disk document file that
    # ended up in neither the index nor an accounting set was dropped without a
    # signal. Surface it loudly instead of letting a whole dataset vanish quietly.
    missing = await to_ingest_thread(
        _missing_from_index, _store, shard, disk_files, failed, skipped, state.held_out
    )
    if missing:
        log.warning(
            "Sync reconciliation: %d document file(s) on disk are absent from the index "
            "with no failure reported (possible silent drop): %s",
            len(missing),
            ", ".join(missing[:20]),
        )

    held_out = await to_ingest_thread(_describe_failures, _store, state.held_out)
    result = SyncResult(
        added=list(added),
        updated=list(updated),
        removed=ignored + refused + vanished,
        unchanged=state.unchanged,
        relocated=relocated,
        failed=list(failed),
        skipped=list(skipped),
        partial=_written_partial(state.partial, added, updated),
        reasons={name: reasons[name] for name in (*failed, *skipped) if name in reasons},
        skipped_ocr={name: ocr for name, ocr in skipped.items() if ocr is not None},
        held_out=held_out,
        truncated=cut_inputs_in_scope(),
        unreadable_folders=list(scan.unreadable),
        index_mismatch=index_mismatch,
        chunk_drift=await to_ingest_thread(chunk_drift, config),
    )
    on_progress(
        EventType.SYNC_DONE,
        SyncDoneEvent(
            added=len(result.added),
            updated=len(result.updated),
            removed=len(result.removed),
            failed=len(result.failed),
            skipped=len(result.skipped),
            relocated=len(result.relocated),
            partial=len(result.partial),
        ),
    )
    return result


def _phase_progress_callback(
    progress: ProgressDisplay, ptask: Any, chain: DetailedProgressCallback
) -> DetailedProgressCallback:
    """Wrap *chain*, updating the bar's description on per-page / per-chunk events.

    EXTRACT (page i/N, named for the OCR backend that ran), OCR_START (Tesseract
    running on a file) and EMBED (chunk i/N) events would otherwise leave the bar
    frozen between file completions; surfacing them on the spinner description
    keeps a single large file's row visibly moving. All events still forward to
    *chain* so the caller's own callback (TUI / JSON) is unaffected.
    """

    def _callback(event_type: EventType, data: ProgressEvent) -> None:
        if event_type is EventType.EXTRACT and isinstance(data, ExtractEvent):
            progress.update(
                ptask, description=f"{data.step} {data.file} (page {data.page}/{data.total_pages})"
            )
        elif event_type is EventType.OCR_START and isinstance(data, OcrStartEvent):
            progress.update(ptask, description=data.status_text)
        elif event_type is EventType.EMBED and isinstance(data, EmbedEvent):
            progress.update(
                ptask, description=f"Embedding {data.file} ({data.chunk}/{data.total_chunks})"
            )
        chain(event_type, data)

    return _callback


def _ingest_progress_bar(quiet: bool) -> ProgressDisplay:
    """The transient bar an in-process ingest reports on, disabled when *quiet*."""
    return live_progress(
        SpinnerColumn(),
        literal_text_column("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=PlainConsole(),
        transient=True,
        disable=quiet,
    )


# In-flight task cap, as a multiple of _max_concurrent(): enough queued tasks to
# keep every compute slot fed, without materializing one task object per file.
_TASK_WINDOW_MULTIPLIER = 2


def _admission_sizing() -> tuple[int, Sequence[DeviceLike], int]:
    """The admission baseline, the adaptive devices and the pool's worker count.

    It probes, so run it off the loop. The worker count comes back with the rest so
    the admission never has to read it on the loop.
    """
    profile = profile_for(resolve_mode())
    devices = (
        enumerate_fleet_devices(get_services().engines.for_role(WorkerRole.EMBED).adapter)
        if profile is not None
        else []
    )
    return _max_concurrent(), devices, max_workers()


def _build_admission(
    baseline: int, pages_done: list[int], devices: Sequence[DeviceLike], permit_max: int
) -> tuple[asyncio.Semaphore | ResizableGate, int, asyncio.Task[None] | None]:
    """The batch's admission control, plus its task-window size and controller task.

    Static mode (the default) returns a fixed semaphore and no controller. Adaptive
    mode, when a GPU fleet is present to feed, returns a resizable gate and a running
    :class:`AdaptiveController` that tunes it toward this box's throughput knee; with
    no fleet it falls back to the static path so a GPU-less host is never affected.
    """
    profile = profile_for(resolve_mode())
    if profile is None or not devices:
        return asyncio.Semaphore(baseline), baseline * _TASK_WINDOW_MULTIPLIER, None
    gate = ResizableGate(min(baseline, permit_max))
    controller = AdaptiveController(
        gate,
        profile,
        make_signal_sampler(devices),
        lambda: pages_done[0],
        permit_min=1,
        permit_max=permit_max,
    )
    task = asyncio.ensure_future(controller.run())
    # warning, not info: the default LILBEE_LOG_LEVEL is WARNING, so the
    # auto-chosen concurrency would otherwise never surface on a headless sync.
    log.warning(
        "Adaptive ingest concurrency (%s): start %d, max %d", profile.name, gate.limit, permit_max
    )
    return gate, permit_max * _TASK_WINDOW_MULTIPLIER, task


def _done_status(has_failed_pages: bool) -> FileStatus:
    """The FILE_DONE status of an indexed file: partial when OCR failed on some pages."""
    return FileStatus.PARTIAL if has_failed_pages else FileStatus.OK


def _failed_result(
    exc: Exception,
    entry: FileToProcess,
    *,
    pages_done: list[int],
    on_progress: DetailedProgressCallback,
    cancel: CancelSignal | None,
) -> _IngestResult:
    """A file's failure as a result, or cancellation when the run is stopping.

    During shutdown, worker pools raise RuntimeError from submit(). That error
    is cancellation, not an ingest failure, and stays silent. Any other error
    that lands after the cancel is a real failure: it is logged here, because
    the collector replaces this cancel with its own and no result carries the
    error to :func:`_classify_result`.
    """
    if is_executor_shutdown(exc):
        raise asyncio.CancelledError from exc
    if cancel and cancel.is_set():
        _log_failure(entry.name, exc)
        raise asyncio.CancelledError from exc
    # Suppress TaskCancelledError on the FILE_DONE notice: the user already
    # cancelled, and re-raising here would strand sibling tasks awaiting in
    # _collect_results.
    with contextlib.suppress(TaskCancelledError):
        on_progress(
            EventType.FILE_DONE, FileDoneEvent(file=entry.name, status=FileStatus.ERROR, chunks=0)
        )
    pages_done[0] += 1  # cleared the gate (as a failure); still a throughput tick
    return _IngestResult(entry.name, entry.path, 0, error=exc)


async def _archive_result(
    entry: FileToProcess,
    on_progress: DetailedProgressCallback,
    pages_done: list[int],
    cancel: CancelSignal | None,
) -> _IngestResult:
    """Ingest an archive: its members become sources, the archive row keeps the disk stat."""
    members = await ingest_archive(
        entry.path, entry.name, entry.content_type, on_progress=on_progress, cancel=cancel
    )
    concept_batches = [await build_concept_records(m.records, m.name) for m in members]
    entity_rows = [
        row for m in members for row in (await build_entity_records(m.records, m.name) or [])
    ]
    chunk_total = sum(len(m.records) for m in members)
    status = _done_status(any(m.failed_pages and m.records for m in members))
    on_progress(
        EventType.FILE_DONE, FileDoneEvent(file=entry.name, status=status, chunks=chunk_total)
    )
    pages_done[0] += max(1, sum(len(m.page_texts) for m in members))
    found = [batch for batch in concept_batches if batch is not None]
    return _IngestResult(
        entry.name,
        entry.path,
        chunk_total,
        error=None,
        file_hash=entry.file_hash,
        records=[],
        needs_cleanup=entry.needs_cleanup,
        page_texts=[],
        stat=entry.stat,
        concept_records=ConceptRecords.merged(found) if found else None,
        entity_rows=entity_rows or None,
        meta=SourceMeta(title=derive_title(entry.name)),
        members=members,
    )


def _over_limit_result(
    exc: ChunkLimitError,
    entry: FileToProcess,
    *,
    pages_done: list[int],
    on_progress: DetailedProgressCallback,
) -> _IngestResult:
    """A file over the per-file chunk limit, recorded as skipped and held out at its hash."""
    log.warning("Skipped %s: %s", entry.name, exc)
    with contextlib.suppress(TaskCancelledError):
        on_progress(
            EventType.FILE_DONE,
            FileDoneEvent(file=entry.name, status=FileStatus.SKIPPED, chunks=0),
        )
    pages_done[0] += 1
    return _IngestResult(
        entry.name,
        entry.path,
        0,
        error=None,
        file_hash=entry.file_hash,
        skip_reason=str(exc),
        needs_cleanup=entry.needs_cleanup,
    )


async def _stream_tasks(
    plan_batches: AsyncGenerator[list[FileToProcess]],
    make_task: Callable[[FileToProcess, int], Coroutine[Any, Any, _IngestResult]],
) -> AsyncGenerator[list[Coroutine[Any, Any, _IngestResult]]]:
    """Each plan batch's per-file coroutines, in plan order."""
    index = count(1)
    async for plan_batch in plan_batches:
        yield [make_task(entry, next(index)) for entry in plan_batch]


async def _chain_plan_batches(
    first: list[FileToProcess], rest: AsyncGenerator[list[FileToProcess]]
) -> AsyncGenerator[list[FileToProcess]]:
    """Yield an already-pulled plan batch, then the remainder of its stream."""
    yield first
    async for plan_batch in rest:
        yield plan_batch


async def ingest_stream(
    plan_batches: AsyncGenerator[list[FileToProcess]],
    added: dict[str, None],
    updated: dict[str, None],
    failed: dict[str, None],
    skipped: dict[str, OcrReport | None],
    *,
    plan: _StreamedPlan | None = None,
    quiet: bool = False,
    on_progress: DetailedProgressCallback = noop_callback,
    cancel: CancelSignal | None = None,
    retry_next: dict[str, str] | None = None,
    reasons: dict[str, str] | None = None,
    partial: dict[str, list[PartialFile]] | None = None,
) -> None:
    """Ingest a stream of planned file batches, optionally showing a Rich progress bar.

    Files are admitted as their batch is planned, so ingest starts on the first
    batch instead of waiting for the whole corpus to be diffed. Old chunks are
    deleted in the same transaction as the new write, so the two are atomic per
    file. When *cancel* is set, pending files raise CancelledError before starting.

    *plan* is the bookkeeping the batches were planned into; it carries the corpus
    the run is measured against. Without it progress is reported with no total,
    since a bare stream of batches does not say what corpus it came from.

    When *partial* is given, each planned file with pages whose OCR failed is
    recorded there with the sources it wrote and their failed pages.
    """
    # Honor LILBEE_INGEST_TRACE once per batch: it raises the trace loggers above
    # the default WARNING so per-file extraction lines actually surface.
    configure_trace_from_env()
    warn_if_table_model_ignored()
    # Throughput is measured in OCR pages, not documents: a document's cost scales
    # with its page count (a 500-page scan is 500x a memo), so pages are the unbiased
    # unit of GPU-feeding work for the adaptive controller to hill-climb on.
    pages_done = [0]
    # Sized off the files with no source row yet, not the planned count: the plan
    # streams in batches and its total is unknown until the stream drains, but the
    # pool has to be decided before the first batch is dispatched. Unindexed files
    # are the one part of the plan that is known without diffing, exact for a first
    # ingest or a rebuild and near zero for an incremental sync, so a small sync
    # over a large corpus stays in-process. Undercounting only keeps a run
    # in-process, which is the safe direction.
    baseline, devices, permit_max = await to_ingest_thread(_admission_sizing)
    admission, window, controller_task = _build_admission(baseline, pages_done, devices, permit_max)
    progress = _ingest_progress_bar(quiet)
    # The corpus the discovery walk found, known before the first batch is planned.
    corpus_total = plan.corpus_total if plan is not None else 0
    ptask = progress.add_task("Ingesting documents...", total=corpus_total or None)
    # Rebound once, so every event the run emits, per file or per batch, passes the
    # bar: a single large file's OCR and embed phases move it between completions.
    on_progress = _phase_progress_callback(progress, ptask, on_progress)

    async def _process_one(entry: FileToProcess, file_index: int) -> _IngestResult:
        name = entry.name
        async with admission:
            if cancel and cancel.is_set():
                raise asyncio.CancelledError

            try:
                on_progress(
                    EventType.FILE_START,
                    FileStartEvent(file=name, total_files=feed.planned, current_file=file_index),
                )
            except TaskCancelledError as exc:
                # FILE_START itself can raise the cooperative cancel signal;
                # normalize so _collect_results can drain siblings cleanly.
                raise asyncio.CancelledError from exc
            try:
                # The source's old chunks are deleted in the same locked
                # transaction as the new write (see _flush_writes), so cleanup is
                # carried on the result rather than run eagerly here.
                if entry.content_type in archive_content_types():
                    return await _archive_result(entry, on_progress, pages_done, cancel)
                page_texts: list[PageTextRecord] = []
                records, meta, ocr, failed_pages = await produce_records(
                    entry.path,
                    name,
                    entry.content_type,
                    quiet=quiet,
                    on_progress=on_progress,
                    page_texts_out=page_texts,
                    cancel=cancel,
                )
                concept_records = await build_concept_records(records, name)
                entity_rows = await build_entity_records(records, name)
                on_progress(
                    EventType.FILE_DONE,
                    FileDoneEvent(
                        file=name,
                        status=_done_status(bool(failed_pages and records)),
                        chunks=len(records),
                    ),
                )
                pages_done[0] += max(1, len(page_texts))  # OCR pages cleared: the throughput signal
                return _IngestResult(
                    name,
                    entry.path,
                    len(records),
                    error=None,
                    file_hash=entry.file_hash,
                    records=records,
                    needs_cleanup=entry.needs_cleanup,
                    page_texts=page_texts,
                    stat=entry.stat,
                    concept_records=concept_records,
                    entity_rows=entity_rows,
                    meta=meta,
                    ocr=ocr,
                    failed_pages=list(failed_pages),
                )
            except ChunkLimitError as exc:
                return _over_limit_result(
                    exc, entry, pages_done=pages_done, on_progress=on_progress
                )
            except (asyncio.CancelledError, TaskCancelledError) as exc:
                # TaskCancelledError is the TUI's cooperative cancel signal raised
                # by reporter.check_cancelled() inside on_progress; treat it as
                # asyncio cancellation so _collect_results can drain siblings
                # cleanly instead of orphaning their pending exceptions.
                raise asyncio.CancelledError from exc
            except Exception as exc:
                return _failed_result(
                    exc, entry, pages_done=pages_done, on_progress=on_progress, cancel=cancel
                )

    feed = _ResultFeed(_stream_tasks(plan_batches, _process_one), plan)
    try:
        # extract_batching coalesces extractions into xberg batch calls when the
        # toggle is on (off by default); the per-file collect contract is unchanged.
        with progress:
            async with extract_batching():
                await _collect_results(
                    feed,
                    added,
                    updated,
                    failed,
                    skipped,
                    window=window,
                    on_progress=on_progress,
                    progress=progress,
                    ptask=ptask,
                    retry_next=retry_next,
                    reasons=reasons,
                    cancel=cancel,
                    partial=partial,
                )
    finally:
        # Stop the adaptive controller (if any) before returning: its background
        # loop must not outlive the batch it was tuning.
        if controller_task is not None:
            controller_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await controller_task


# Accumulate roughly this many chunks across documents before one batched
# LanceDB write. Bounds buffered-vector memory while amortizing the write lock
# and per-transaction overhead over many documents instead of one write per file.
_WRITE_FLUSH_CHUNKS = 2000


class _ResultFeed:
    """Pull-based source of per-file ingest coroutines over a streamed plan.

    ``take(wait=False)`` hands back an already-planned file without blocking, so
    the collector waits on the planner only when it has nothing left to run.
    Build-vs-buy: an ``asyncio.Queue`` is the stock bounded channel, but it would
    need a separate producer task to pump the plan-batch generator into it and a
    sentinel to close it; pulling ``anext`` on demand keeps the plan stream the
    single driver and needs neither. ``planned`` is the file count seen so far:
    the run's total once the stream is drained.
    """

    def __init__(
        self,
        plan_batches: AsyncGenerator[list[Coroutine[Any, Any, _IngestResult]]],
        plan: _StreamedPlan | None = None,
    ) -> None:
        self._plan_batches = plan_batches
        self._buffer: deque[Coroutine[Any, Any, _IngestResult]] = deque()
        self._pull: asyncio.Task[list[Coroutine[Any, Any, _IngestResult]] | None] | None = None
        self._drained = False
        self._plan = plan if plan is not None else _StreamedPlan()
        self.planned = 0

    @property
    def corpus_total(self) -> int:
        """Files the run's slice holds, or 0 when the caller declared no corpus."""
        return self._plan.corpus_total

    @property
    def resolved(self) -> int:
        """Files already disposed of by the plan, which never reach this feed."""
        return self._plan.resolved

    def pull(self) -> asyncio.Task[list[Coroutine[Any, Any, _IngestResult]] | None] | None:
        """The in-flight plan-batch prefetch, so a waiting collector wakes when it lands."""
        return self._pull

    async def take(self, *, wait: bool) -> Coroutine[Any, Any, _IngestResult] | None:
        """The next planned file, or None when the stream is drained (or, with
        *wait* False, when the next batch is not planned yet)."""
        while not self._buffer:
            if self._drained:
                return None
            if self._pull is None:
                self._pull = asyncio.ensure_future(anext(self._plan_batches, None))
            if not wait and not self._pull.done():
                return None
            plan_batch = await self._pull
            self._pull = None
            if plan_batch is None:
                self._drained = True
                return None
            self._buffer.extend(plan_batch)
            self.planned += len(plan_batch)
        return self._buffer.popleft()

    async def aclose(self) -> None:
        """Close the plan stream and discard files that were never started."""
        if self._pull is not None:
            self._pull.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                # A batch that landed before the cancel took effect still owns
                # coroutines; recover it so they are closed rather than leaked.
                plan_batch = await self._pull
                if plan_batch:
                    self._buffer.extend(plan_batch)
            self._pull = None
        for coro in self._buffer:
            coro.close()
        self._buffer.clear()
        await self._plan_batches.aclose()


async def _refill_window(
    in_flight: set[asyncio.Task[_IngestResult]],
    feed: _ResultFeed,
    window: int,
) -> None:
    """Top up the in-flight task set from *feed*, capped at *window* tasks.

    Waits on the planner only when nothing is running, so a slow batch never
    stalls files that are already planned.
    """
    while len(in_flight) < window:
        coro = await feed.take(wait=not in_flight)
        if coro is None:
            return
        in_flight.add(asyncio.ensure_future(coro))


async def _next_completions(
    in_flight: set[asyncio.Task[_IngestResult]], prefetch: asyncio.Future[Any] | None
) -> tuple[Iterable[asyncio.Future[Any]], set[asyncio.Task[_IngestResult]]]:
    """Wait for the next file to finish, returning (completed, still running).

    The feed's plan-batch prefetch waits alongside the running files, so work is
    admitted as soon as it is planned rather than on the next file completion,
    and it is filtered out of the still-running set here since it is not a file.
    """
    waiting: set[asyncio.Future[Any]] = set(in_flight)
    if prefetch is not None:
        waiting.add(prefetch)
    done, still_running = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
    # Explicit loop, like _cancel_in_flight: Nuitka miscompiled the comprehension
    # form of this task-set filtering.
    remaining: set[asyncio.Task[_IngestResult]] = set()
    for task in still_running:
        if task is not prefetch:
            remaining.add(cast("asyncio.Task[_IngestResult]", task))
    return done, remaining


async def _collect_results(
    feed: _ResultFeed,
    added: dict[str, None],
    updated: dict[str, None],
    failed: dict[str, None],
    skipped: dict[str, OcrReport | None],
    *,
    window: int,
    on_progress: DetailedProgressCallback = noop_callback,
    progress: ProgressDisplay | None = None,
    ptask: Any = None,
    retry_next: dict[str, str] | None = None,
    reasons: dict[str, str] | None = None,
    cancel: CancelSignal | None = None,
    partial: dict[str, list[PartialFile]] | None = None,
) -> None:
    """Run *feed* through a bounded task window, batching writes and progress.

    At most *window* tasks exist at once: results are consumed as they complete
    and the window is refilled from the feed, so memory stays flat however many
    files a sync covers. Successful files are buffered and flushed to LanceDB in
    batches (one locked transaction per batch) rather than one write per file.
    The buffer is flushed on the way out too -- even on cancel -- so
    completed-but-unwritten work is persisted. On exception (typically
    asyncio.CancelledError from a user cancel), cancel every in-flight sibling
    and await them with ``return_exceptions=True`` so their pending
    CancelledErrors don't surface as "Task exception was never retrieved".
    """
    buffer: list[_IngestResult] = []
    buffered_chunks = 0
    completed_count = 0
    to_purge: list[str] = []
    in_flight: set[asyncio.Task[_IngestResult]] = set()
    try:
        await _refill_window(in_flight, feed, window)
        while in_flight:
            prefetch = feed.pull()
            done, in_flight = await _next_completions(in_flight, prefetch)
            saw_cancel = False
            for fut in done:
                if fut is prefetch:
                    continue  # a planned batch landing, not a file result
                try:
                    result = fut.result()
                except asyncio.CancelledError:
                    # A user cancel completes several futures together. Flag it but
                    # keep draining `done` so a sibling that genuinely finished in
                    # the same batch is still buffered and flushed (the
                    # cancel-persists contract), then propagate after the loop. A
                    # non-cancel exception still propagates immediately, as before,
                    # so a genuine ingest bug surfaces and cancels the siblings.
                    saw_cancel = True
                    continue
                completed_count += 1
                status = _classify_result(result, added, updated, failed, skipped, reasons, partial)

                if (
                    retry_next is not None
                    and isinstance(result.error, ProviderError)
                    and not result.error.repeats_on_retry
                ):
                    # The model engine failed, not the file: a later sync tries it again.
                    retry_next[result.name] = error_reason(result.error)
                if status in _WRITTEN_STATUSES:
                    buffered_chunks = await _buffer_and_maybe_flush(
                        result,
                        buffer,
                        buffered_chunks,
                        added,
                        updated,
                        failed,
                        skipped,
                        retry_next,
                        cancel,
                    )
                elif status is BatchStatus.SKIPPED and result.needs_cleanup:
                    # Zero-text result is never buffered; collect it for the
                    # purge pass (see _purge_emptied_sources).
                    to_purge.append(result.name)
                _report_file_progress(
                    result,
                    status,
                    feed.resolved + completed_count,
                    feed.corpus_total,
                    on_progress,
                    progress,
                    ptask,
                )
            if saw_cancel:
                # Completed siblings in this batch are now buffered; propagate the
                # cancel so the finally flushes them and cancels still-running work.
                raise asyncio.CancelledError
            await _refill_window(in_flight, feed, window)
    finally:
        # The inner finally guarantees the sibling cancel even if the flush
        # itself raises (e.g. a cancellation landing on the to_thread await).
        try:
            await _flush_to_end(buffer, added, updated, failed, skipped, retry_next, cancel)
            await to_ingest_thread(_purge_emptied_sources, to_purge)
        finally:
            try:
                await _cancel_in_flight(in_flight)
            finally:
                # Closing the feed stops the planner behind it, so a cancelled
                # sync does not keep hashing the rest of the corpus.
                await feed.aclose()


async def _cancel_in_flight(in_flight: set[asyncio.Task[_IngestResult]]) -> None:
    """Cancel still-running tasks and await them so their CancelledErrors are retrieved."""
    # Explicit loop: Nuitka miscompiled the comprehension form of this cleanup.
    still_pending = []
    for t in in_flight:
        if not t.done():
            still_pending.append(t)
    for task in still_pending:
        task.cancel()
    if still_pending:
        await asyncio.gather(*still_pending, return_exceptions=True)


async def _buffer_and_maybe_flush(
    result: _IngestResult,
    buffer: list[_IngestResult],
    buffered_chunks: int,
    added: dict[str, None],
    updated: dict[str, None],
    failed: dict[str, None],
    skipped: dict[str, OcrReport | None],
    retry_next: dict[str, str] | None,
    cancel: CancelSignal | None = None,
) -> int:
    """Buffer one ingested file, flushing at the chunk threshold; returns the new count."""
    buffer.append(result)
    # Zero-chunk files count one unit so the buffer stays bounded.
    buffered_chunks += max(result.chunk_count, 1)
    if buffered_chunks >= _WRITE_FLUSH_CHUNKS:
        await _flush_to_end(buffer, added, updated, failed, skipped, retry_next, cancel)
        buffered_chunks = 0
    return buffered_chunks


async def _flush_to_end(
    buffer: list[_IngestResult],
    added: dict[str, None],
    updated: dict[str, None],
    failed: dict[str, None],
    skipped: dict[str, OcrReport | None],
    retry_next: dict[str, str] | None,
    cancel: CancelSignal | None = None,
) -> None:
    """Run :func:`_flush_writes` on the ingest pool; a cancel waits for it, then propagates.

    The write thread owns *buffer* until it returns, so a flush the cancel abandoned
    would run beside the next flush of the same buffer. The flush is a plain future:
    a cancel of every task on the loop reaches this caller and never the write.
    A write that fails under a cancel, of this caller or a set *cancel*, leaves as
    the cause of the cancel; one that escaped :func:`_flush_writes` is logged here.
    """
    flush = ingest_thread_future(_flush_writes, buffer, added, updated, failed, skipped, retry_next)
    cancelled = False
    while not flush.done():
        try:
            await asyncio.wait([flush])
        except asyncio.CancelledError:
            cancelled = True
    escaped = flush.exception()
    error = flush.result() if escaped is None else escaped
    if cancelled or (error is not None and cancel is not None and cancel.is_set()):
        if escaped is not None:
            log.warning("The write of a cancelled sync failed", exc_info=escaped)
        raise asyncio.CancelledError from error
    if escaped is not None:
        raise escaped


def _report_file_progress(
    result: _IngestResult,
    status: BatchStatus,
    completed_count: int,
    total: int,
    on_progress: DetailedProgressCallback,
    progress: ProgressDisplay | None,
    ptask: Any,
) -> None:
    """Advance the Rich bar (when present) and emit one BATCH_PROGRESS event.

    *completed_count* counts every file the pass has disposed of and *total* is
    the corpus the discovery walk found, so the pair answers how much of the
    corpus is done rather than how much of the plan so far is.
    """
    if progress is not None and ptask is not None:
        desc = f"Ingested {result.name}" if result.error is None else f"Failed {result.name}"
        # Set, not advanced: files the plan resolved without ingest produce no
        # result of their own and would otherwise never reach the bar.
        progress.update(ptask, description=desc, completed=completed_count)
    with contextlib.suppress(TaskCancelledError):
        on_progress(
            EventType.BATCH_PROGRESS,
            BatchProgressEvent(
                file=result.name,
                status=status,
                current=completed_count,
                total=total,
            ),
        )


# Statuses whose result is buffered for the batched store write.
_WRITTEN_STATUSES = frozenset({BatchStatus.INGESTED, BatchStatus.PARTIAL})


def _partial_files(result: _IngestResult) -> list[PartialFile]:
    """The sources an indexed *result* wrote with chunks and with failed pages.

    The file itself, or the archive members that have records. A member with
    failed pages and no records is not partly read: nothing of it is searchable.
    """
    own = [PartialFile(result.name, result.failed_pages)] if result.failed_pages else []
    members = [
        PartialFile(m.name, list(m.failed_pages))
        for m in result.members or []
        if m.failed_pages and m.records
    ]
    return own + members


def _classify_indexed(
    result: _IngestResult, partial: dict[str, list[PartialFile]] | None
) -> BatchStatus:
    """``PARTIAL`` when OCR failed on pages of an indexed file, else ``INGESTED``."""
    partial_files = _partial_files(result)
    if not partial_files:
        return BatchStatus.INGESTED
    if partial is not None:
        partial[result.name] = partial_files
    return BatchStatus.PARTIAL


def _zero_chunk_reason(result: _IngestResult) -> str:
    """Why a file with no chunks is skipped, followed by its failed pages when it has any."""
    if result.page_texts:
        reason = "stored page text only (0 searchable chunks)"
    elif result.ocr is not None and result.ocr.backend is OcrBackendUsed.NONE:
        reason = "no text extracted, OCR is off (0 chunks)"
    else:
        reason = "no text extracted (0 chunks)"
    return "; ".join([reason, *failed_page_messages(result.failed_pages, name=result.name)])


def _log_failure(name: str, error: BaseException) -> None:
    """Log a file's ingest failure, with its traceback at DEBUG only."""
    # A traceback here would bleed into the TUI chat pane; the full trace stays at DEBUG.
    log.warning("Failed to ingest %s: %s", name, log_reason(error))
    log.debug("Traceback for failed ingest of %s", name, exc_info=error)


def _classify_result(
    result: _IngestResult,
    added: dict[str, None],
    updated: dict[str, None],
    failed: dict[str, None],
    skipped: dict[str, OcrReport | None],
    reasons: dict[str, str] | None = None,
    partial: dict[str, list[PartialFile]] | None = None,
) -> BatchStatus:
    """Record a completed file's outcome and return its batch status.

    Failures, refusals and zero-chunk files are tracked here; a successful file is
    reported as ``INGESTED``, or ``PARTIAL`` when OCR failed on some of its pages,
    and its chunks are persisted by the batched flush, so it stays in ``added`` /
    ``updated`` until then. When *reasons* is given, the human-readable cause is
    recorded there (filename → reason) for reporting. When *partial* is given, a
    partly read file's sources and failed pages are recorded there under its name.
    """
    if result.skip_reason is not None:
        added.pop(result.name, None)
        updated.pop(result.name, None)
        skipped[result.name] = None
        if reasons is not None:
            reasons[result.name] = result.skip_reason
        return BatchStatus.SKIPPED
    if result.error is not None:
        _log_failure(result.name, result.error)
        added.pop(result.name, None)
        updated.pop(result.name, None)
        failed[result.name] = None
        if reasons is not None:
            reasons[result.name] = error_reason(result.error)
        return BatchStatus.FAILED
    if result.chunk_count == 0:
        # No searchable chunks: never report it as added/updated. With no page
        # texts either, nothing is persisted and the file retries next sync. With
        # page texts, it stays INGESTED so its pages persist (export/recon) and it
        # stops replanning, but it is reported as skipped since search can't see it.
        added.pop(result.name, None)
        updated.pop(result.name, None)
        skipped[result.name] = result.ocr
        if reasons is not None:
            reasons[result.name] = _zero_chunk_reason(result)
        return BatchStatus.SKIPPED if not result.page_texts else BatchStatus.INGESTED
    return _classify_indexed(result, partial)


# Back off briefly before the single flush retry: the usual contender is a
# search-triggered FTS optimize holding the store lock past its 30s timeout.
_FLUSH_RETRY_DELAY_SECONDS = 2.0

# Twice the poll of the store's file lock: a writer that waits looks at least
# once between two holds of a re-key.
_RELOCATE_PAUSE_SECONDS = 0.1

_Written = TypeVar("_Written")


def _retry_after_lock_timeout(write: Callable[[], _Written]) -> _Written:
    """Run one store write, retrying once after a lock timeout."""
    try:
        return write()
    except LockTimeoutError:
        log.warning(
            "Store write lock busy; retrying batch flush in %.0fs", _FLUSH_RETRY_DELAY_SECONDS
        )
        time.sleep(_FLUSH_RETRY_DELAY_SECONDS)
        return write()


def _relocate_in_holds(store: Store, moves: list[SourceMove]) -> dict[str, str]:
    """Re-key *moves* one hold of the write lock at a time; the old name each new name took.

    Each hold takes the one-shot lock retry, so a timeout keeps what earlier
    holds re-keyed. The pause between two holds lets a writer that waits take
    the lock.
    """
    taken: dict[str, str] = {}
    settled = 0
    while settled < len(moves):
        if settled:
            time.sleep(_RELOCATE_PAUSE_SECONDS)
        hold = functools.partial(store.relocate_sources, moves[settled:])
        step = _retry_after_lock_timeout(hold)
        taken.update(step.taken)
        settled += step.settled
    return taken


def _flush_batch(buffer: list[_IngestResult]) -> None:
    """Persist one flush unit in a single locked ``write_chunks_batch`` transaction.

    Page texts travel inside each :class:`ChunkWrite` so the store writes them
    after the cleanup delete (which clears the source's old page-text rows) and
    before the source row: a page-text failure leaves the row stale and the file
    replans next sync instead of losing its pages forever behind the stat
    short-circuit. The write retries once on a lock timeout. A file that is
    gone when the write takes the lock is left out, its concepts and entities
    with it: a crawl that retired it after this sync read it removed its source.
    """
    store = get_services().store
    items: list[ChunkWrite] = []
    stale: list[str] = []
    for r in buffer:
        digest = r.file_hash or file_hash(r.path)
        items.append(
            ChunkWrite(
                source=r.name,
                file_hash=digest,
                records=cast(list[dict], r.records or []),
                needs_cleanup=r.needs_cleanup,
                stat=r.stat,
                page_texts=cast(list[dict], r.page_texts or []),
                meta=r.meta,
                ocr_page_failures=r.failed_pages if r.records else [],
            )
        )
        if r.members is None:
            continue
        items.extend(_member_write(m, digest, r.stat) for m in r.members)
        current = {m.name for m in r.members}
        stale.extend(n for n in store.member_sources(r.name) if n not in current)
    if stale:
        store.remove_documents(stale)
    paths = {r.name: r.path for r in buffer}
    paths.update((m.name, r.path) for r in buffer for m in r.members or [])
    gone: set[str] = set()

    def present(name: str) -> bool:
        if paths[name].is_file():
            return True
        gone.add(name)
        return False

    write = functools.partial(
        store.write_chunks_batch, items, present, chunk_settings=_SYNC_CHUNK_SETTINGS.get()
    )
    _retry_after_lock_timeout(write)
    if gone:
        log.info("Not indexed, the file is gone: %s", ", ".join(sorted(gone)))
    kept = [r for r in buffer if r.name not in gone]
    _flush_concept_records(kept)
    _flush_entity_rows(kept)


def _member_write(member: MemberRecords, digest: str, stat: SourceStat | None) -> ChunkWrite:
    """A member's write item: its own source row, keyed to the archive's hash and stat."""
    _stamp_title(member.records, member.meta)
    return ChunkWrite(
        source=member.name,
        file_hash=digest,
        records=cast(list[dict], member.records),
        needs_cleanup=True,
        stat=stat,
        page_texts=cast(list[dict], member.page_texts),
        meta=member.meta,
        ocr_page_failures=list(member.failed_pages) if member.records else [],
    )


def _flush_concept_records(buffer: list[_IngestResult]) -> None:
    """Write the flush unit's buffered concept rows in one batched pass.

    Runs after the chunk write so a failed flush (files moved to ``failed``
    and replanned) never lands concept rows for unwritten chunks. A concept
    write failure is logged and never fails the files, matching the
    per-file extraction failure semantics.
    """
    batches = [r.concept_records for r in buffer if r.concept_records is not None]
    if not batches:
        return
    try:
        get_services().concepts.write_concept_records(ConceptRecords.merged(batches))
    except ServicesStoppingError:
        return
    except Exception:
        log.warning("Concept indexing failed for %d-file batch", len(batches), exc_info=True)


def _flush_entity_rows(buffer: list[_IngestResult]) -> None:
    """Write the flush unit's buffered entity rows in one batched pass.

    Runs after the chunk write, which also performed the per-source deletes,
    so replacement never leaves a source's stale entity rows behind. A write
    failure is logged and never fails the files, matching concept semantics.
    """
    rows = [row for r in buffer if r.entity_rows for row in r.entity_rows]
    if not rows:
        return
    try:
        get_services().store.add_entities(rows)
    except ServicesStoppingError:
        log.warning(
            "lilbee stopped before it wrote %d entity rows. Run `lilbee rebuild` to add them.",
            len(rows),
        )
        return
    except Exception:
        log.warning("Entity indexing failed for a %d-row batch", len(rows), exc_info=True)


def _purge_emptied_sources(names: list[str]) -> None:
    """Remove the prior index entry for files that now extract to nothing.

    An already-indexed file edited to yield zero chunks and zero page texts is
    classified SKIPPED and never buffered, so the batched cleanup delete never
    runs and its old chunks and source row would linger in search results. Full
    removal here keeps the index consistent; ``remove_documents`` is a no-op for
    never-indexed (brand-new empty) files, so unindexed inputs cost nothing.
    """
    if not names:
        return
    get_services().store.remove_documents(names)


def _flush_writes(
    buffer: list[_IngestResult],
    added: dict[str, None],
    updated: dict[str, None],
    failed: dict[str, None],
    skipped: dict[str, OcrReport | None],
    retry_next: dict[str, str] | None = None,
) -> Exception | None:
    """Flush the buffered documents to the store; track and return a write failure.

    Each buffered file's page texts, chunks, cleanup delete, and source upsert
    are written by :func:`_flush_batch`. If that fails, every file in the batch
    is moved to ``failed`` since its source row did not land, and recorded in
    *retry_next* with the write as its cause, so the caller replans them next
    sync instead of holding them out; only a ``LibraryRefusedError`` escapes, which ends
    the run, because no later write can succeed. The buffer is cleared either way.
    """
    if not buffer:
        return None
    try:
        _flush_batch(buffer)
    except LibraryRefusedError:
        raise
    except Exception as exc:
        for r in buffer:
            log.warning("Failed to write %s: %s", r.name, exc)
            added.pop(r.name, None)
            updated.pop(r.name, None)
            # A page-text-only file was pre-marked skipped at classification; on a
            # flush failure it belongs in failed only, never both.
            skipped.pop(r.name, None)
            failed[r.name] = None
            if retry_next is not None:
                retry_next[r.name] = _NOT_WRITTEN
        return exc
    finally:
        buffer.clear()
    return None
