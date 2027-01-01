"""Status snapshot of the local knowledge base."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from lilbee.app.embedder_health import embedder_warning
from lilbee.app.engine_choice import EngineBook
from lilbee.app.services import get_services
from lilbee.app.settings import chunk_drift, scanned_pages_state
from lilbee.core.client_text import TwoSided
from lilbee.core.config import cfg
from lilbee.core.config.enums import KvCacheType, OcrMode
from lilbee.core.health_warnings import HealthWarning
from lilbee.core.system import LOCAL_ROOT_DIRNAME, default_data_dir
from lilbee.data.extract.chunk import chunk_tokens
from lilbee.data.store import HeldOut
from lilbee.data.types import PartialFile, SkippedSource
from lilbee.providers.fleet.launch import CtxStep, ctx_steps_text
from lilbee.providers.fleet.swap_manager import recorded_chat_launch
from lilbee.providers.roles import WorkerRole
from lilbee.providers.serving import (
    UNKNOWN_ENGINE,
    UNKNOWN_VERSION,
    ServingEngine,
    role_serving,
    routes_native,
)
from lilbee.runtime.engine_lock import machine_engine_dir

log = logging.getLogger(__name__)

LILBEE_LABEL_MAX_LEN = 40
"""Hard cap on the compact-label width. The leaf gets its own internal
ellipsis when even the leaf alone would breach the cap."""

STATUS_SKIPPED_LIMIT = 50
"""Cap on held-out files in one status response; ``skipped_total`` carries the real count."""

STATUS_RECENT_LIMIT = 10
"""Cap on the newest sources in one status response; ``document_count`` carries the real count."""

_ELLIPSIS = "…"


def _project_root() -> Path:
    """Walk past a trailing ``.lilbee`` marker to the project dir that owns it."""
    root = cfg.data_root
    if root.name == LOCAL_ROOT_DIRNAME:
        return root.parent
    return root


def _truncate_leaf(leaf: str, max_len: int) -> str:
    """Shrink an over-long leaf to fit a budget, with an internal ellipsis."""
    if len(leaf) <= max_len:
        return leaf
    if max_len <= 1:
        return _ELLIPSIS
    keep = max_len - 1
    head = keep // 2
    tail = keep - head
    return f"{leaf[:head]}{_ELLIPSIS}{leaf[-tail:] if tail else ''}"


def _compact_path(full: str) -> str:
    """Render *full* with ``~`` substituted for ``$HOME`` when it leads."""
    home = str(Path.home())
    if full == home:
        return "~"
    home_prefix = f"{home}{os.sep}"
    return f"~{os.sep}{full[len(home_prefix) :]}" if full.startswith(home_prefix) else full


def lilbee_label() -> str:
    """Status-bar pill text for the active lilbee.

    Precedence: ``lilbee_name`` override > ``"global"`` (when data_root
    is the platform default) > project path. ``show_lilbee_path``
    (toggled by F4) returns the full absolute path instead of the
    compact / "global" form.
    """
    if cfg.lilbee_name:
        return cfg.lilbee_name
    is_global = cfg.data_root.expanduser().resolve() == default_data_dir().resolve()
    if cfg.show_lilbee_path:
        return str(default_data_dir() if is_global else _project_root().expanduser().resolve())
    if is_global:
        return "global"
    full = str(_project_root().expanduser().resolve())
    compact = _compact_path(full)
    if len(compact) <= LILBEE_LABEL_MAX_LEN:
        return compact
    leaf = _project_root().name or compact
    leaf_budget = LILBEE_LABEL_MAX_LEN - 1 - len(os.sep)
    return f"{_ELLIPSIS}{os.sep}{_truncate_leaf(leaf, leaf_budget)}"


class StatusConfig(BaseModel):
    """Configuration section of a status response.

    Exposes all four role-bound model fields (chat, embedding, vision,
    reranker) so the TUI status screen and plugin callers can show
    what's active per role.
    """

    documents_dir: str
    data_dir: str
    chat_model: str
    embedding_model: str
    vision_model: str = ""
    reranker_model: str = ""
    ocr: OcrMode = OcrMode.AUTO
    chunk_size: int | None = None
    """The chunk size in force, in tokens: the set one, else one that fits the embedder."""
    num_ctx: int | None = None
    num_ctx_max: int | None = None
    chat_n_ctx_target: int | None = None
    flash_attention: bool | None = None
    kv_cache_type: KvCacheType | None = None
    n_gpu_layers: int | None = None
    cpu_moe: bool | None = None
    n_cpu_moe: int | None = None
    ngram_speculation: bool | None = None
    mtp_speculation: bool | None = None
    gpu_devices: str | None = None


class IndexStatus(BaseModel):
    """The embedder that built the persisted index."""

    embedding_model: str
    embedding_dim: int
    engine_mismatch: str | None = None
    """Why search and ingest stop when the embedding engine gives other vectors; None otherwise."""
    chunk_drift: list[str] = []
    """The settings now in force that differ from the ones the chunks were cut with."""


class SourceInfo(BaseModel):
    """A single indexed source in a status response."""

    filename: str
    file_hash: str
    chunk_count: int
    ingested_at: str


class EntityStatus(BaseModel):
    """Entity-extraction section of a status response (present when enabled)."""

    types: list[str]
    rows: int


class ServingStatus(BaseModel):
    """The engine that serves one configured role."""

    role: WorkerRole
    model: str
    engine: str
    version: str
    notice: TwoSided | None = None
    """Why the role has no engine; None when it has one."""


class StatusResult(BaseModel):
    """Full status response for the knowledge base."""

    command: str = "status"
    config: StatusConfig
    sources: list[SourceInfo]
    """The newest sources, at most ``STATUS_RECENT_LIMIT``; ``document_count`` is the real count."""
    source_kinds: dict[str, int] = {}
    """How many sources each kind holds, over the whole library."""
    document_count: int
    total_chunks: int
    index: IndexStatus | None = None
    """The embedder that built the index; None before the first sync."""
    entities: EntityStatus | None = None
    skipped: list[SkippedSource] = []
    """Files a held-out record holds out of the index, capped at ``STATUS_SKIPPED_LIMIT``."""
    skipped_total: int = 0
    partly_read: list[PartialFile] = []
    """Indexed sources with pages whose OCR failed, the first ``STATUS_SKIPPED_LIMIT`` by name."""
    partial_total: int = 0
    """How many indexed sources have pages whose OCR failed."""
    warnings: list[HealthWarning] = []
    """Degradations that the caller can act on."""
    ocr_note: str = ""
    """What happens to scanned pages: skipped, or read by which engine."""
    serving: list[ServingStatus] = []
    """The engine and version that serve each configured role."""
    chat_ctx: int | None = None
    """Per-slot context the chat engine serves; None when no chat engine is up."""
    chat_ctx_steps: list[CtxStep] | None = None
    """The steps that lowered ``chat_ctx`` below the settings; empty when none did.

    None when no chat engine is up.
    """
    chat_ctx_reason: str | None = None
    """The steps in ``chat_ctx_steps`` as display text; None when there are none."""


def serving_roles() -> list[ServingStatus]:
    """The engine for each configured role, from the ref each role routes by."""
    configured = (
        (WorkerRole.CHAT, cfg.chat_model),
        (WorkerRole.EMBED, cfg.embedding_model),
        (WorkerRole.RERANK, cfg.reranker_model),
        (WorkerRole.VISION, cfg.vision_model),
    )
    rows: list[ServingStatus] = []
    for role, model in configured:
        if not model:
            continue
        notice = None
        try:
            served = role_serving(role, model)
            if served.engine == UNKNOWN_ENGINE and routes_native(model):
                notice = EngineBook(cfg).read().notices.get(role)
        except OSError:
            log.warning("Cannot read the engine of the %s role", role.value, exc_info=True)
            served = ServingEngine(UNKNOWN_ENGINE, UNKNOWN_VERSION)
        rows.append(
            ServingStatus(
                role=role,
                model=model,
                engine=served.engine,
                version=served.version,
                notice=notice,
            )
        )
    return rows


def chat_ctx_display(ctx: int, steps: Sequence[CtxStep]) -> str:
    """The served chat window with the reason it was lowered, as one status value."""
    reason = ctx_steps_text(tuple(steps))
    return f"{ctx} tokens. {reason}" if reason else f"{ctx} tokens"


def provider_chat_context() -> tuple[int, tuple[CtxStep, ...]] | None:
    """The chat window this process's own provider serves, with its steps, or None if not up."""
    provider = get_services().provider
    ctx = provider.served_chat_ctx()
    return None if ctx is None else (ctx, provider.served_chat_ctx_steps())


def served_chat_context() -> tuple[int, tuple[CtxStep, ...]] | None:
    """The chat window being served and the steps that lowered it, or None with no engine up.

    This process's own engine answers first. A process that runs none reads the chat launch
    that the engine slot of this host records.
    """
    own = provider_chat_context()
    if own is not None:
        return own
    launch = recorded_chat_launch(machine_engine_dir())
    if launch is None or launch.ctx <= 0:
        return None
    return launch.ctx, launch.ctx_steps


def role_engine(role: WorkerRole) -> str | None:
    """The engine name that serves *role*, or None when no model is configured for it."""
    return next((row.engine for row in serving_roles() if row.role is role), None)


def chat_engine() -> str | None:
    """The engine name that serves the chat model, or None when it names none."""
    return role_engine(WorkerRole.CHAT)


def _index_status() -> IndexStatus | None:
    """The persisted index identity, or None when nothing has been indexed."""
    meta = get_services().store.get_meta()
    if meta is None:
        return None
    store = get_services().store
    mismatch = store.canary_mismatch() if store.index_mismatch() is None else None
    return IndexStatus(
        embedding_model=meta["embedding_model"],
        embedding_dim=meta["embedding_dim"],
        engine_mismatch=str(mismatch) if mismatch is not None else None,
        chunk_drift=chunk_drift(),
    )


def gather_status() -> StatusResult:
    """Collect status data as a typed model (shared by human + JSON output)."""
    summary = get_services().store.source_summary(STATUS_RECENT_LIMIT)
    skipped, skipped_total = held_out_sources()
    # The summary pass counts the partly read sources; the listing query runs only for one.
    partly_read, partial_total = (
        get_services().store.partly_read_sources(STATUS_SKIPPED_LIMIT)
        if summary.partly_read
        else ({}, 0)
    )
    served = served_chat_context()
    embedder = embedder_warning()
    return StatusResult(
        warnings=[embedder] if embedder else [],
        index=_index_status(),
        config=StatusConfig(
            documents_dir=str(cfg.documents_dir),
            data_dir=str(cfg.data_dir),
            chat_model=cfg.chat_model,
            embedding_model=cfg.embedding_model,
            vision_model=cfg.vision_model,
            reranker_model=cfg.reranker_model,
            ocr=cfg.ocr,
            chunk_size=chunk_tokens(),
            num_ctx=cfg.num_ctx,
            num_ctx_max=cfg.num_ctx_max,
            chat_n_ctx_target=cfg.chat_n_ctx_target,
            flash_attention=cfg.flash_attention,
            kv_cache_type=cfg.kv_cache_type,
            n_gpu_layers=cfg.n_gpu_layers,
            cpu_moe=cfg.cpu_moe,
            n_cpu_moe=cfg.n_cpu_moe,
            ngram_speculation=cfg.ngram_speculation,
            mtp_speculation=cfg.mtp_speculation,
            gpu_devices=cfg.gpu_devices,
        ),
        sources=[
            SourceInfo(
                filename=head["filename"],
                file_hash=head["file_hash"][:12],
                chunk_count=head["chunk_count"],
                ingested_at=head["ingested_at"][:19],
            )
            for head in summary.newest
        ],
        source_kinds=summary.kinds,
        document_count=summary.document_count,
        total_chunks=summary.total_chunks,
        entities=entity_status(),
        skipped=skipped,
        skipped_total=skipped_total,
        partly_read=[PartialFile(name, pages) for name, pages in partly_read.items()],
        partial_total=partial_total,
        ocr_note=scanned_pages_state(),
        serving=serving_roles(),
        chat_ctx=None if served is None else served[0],
        chat_ctx_steps=None if served is None else list(served[1]),
        chat_ctx_reason=None if served is None else ctx_steps_text(served[1]),
    )


def held_out_sources() -> tuple[list[SkippedSource], int]:
    """Failed files with reasons, capped at ``STATUS_SKIPPED_LIMIT``, and the real count."""
    held = get_services().store.held_records()
    failed = sorted(name for name, record in held.items() if record.kind is HeldOut.FAILED)
    shown = [SkippedSource.held(name, held[name]) for name in failed]
    return shown[:STATUS_SKIPPED_LIMIT], len(failed)


def entity_status() -> EntityStatus | None:
    """Entity types + extracted row count; None while the feature is off."""
    if not cfg.entity_extraction:
        return None
    from lilbee.core.config import ENTITIES_TABLE
    from lilbee.retrieval.entities import load_schema

    store = get_services().store
    schema = load_schema(store)
    table = store.open_table(ENTITIES_TABLE)
    rows = table.count_rows() if table is not None else 0
    return EntityStatus(types=[t.name for t in schema.types] if schema else [], rows=rows)
