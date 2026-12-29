"""Request and response models for the lilbee HTTP API.

Typed pydantic models so Litestar's OpenAPI schema has field-level detail.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator

from lilbee.app.agent_configs.document import AgentClient, AgentSurface, ConfigFormat
from lilbee.app.engine_service import EngineState, InstallRoute
from lilbee.app.model_description import ModelDescription
from lilbee.app.model_facts import ModelFacts
from lilbee.app.models import ModelEntry
from lilbee.app.placement import PlacementRefusal
from lilbee.app.profiles import (
    ActiveProfile,
    ApplyResult,
    ChangeRow,
    DiffRow,
    DiscardResult,
    ProfileDiff,
    ProfileEffect,
    ProfileLocation,
    ProfileStatus,
    SaveResult,
    credit_line,
)
from lilbee.app.settings import SettingInfo, SettingsUpdateResult
from lilbee.app.settings_map import SettingGroup
from lilbee.catalog.types import KeyStatus, ModelCompat, ModelFormat, ModelSource, ModelTask
from lilbee.core.client_text import for_client, text_for_client
from lilbee.core.config.defaults import MAX_CRAWL_DEPTH, MAX_CRAWL_PAGES
from lilbee.core.config.enums import (
    CrawlRenderMode,
    FtsLanguage,
    KvCacheType,
    OcrMode,
    SettingSource,
)
from lilbee.core.health_warnings import HealthWarning
from lilbee.core.profile_files import ProfileEntry, ProfileFolder, ProfileValidation
from lilbee.data.store import ChunkType, IndexMismatch, MemoryKind, scope_to_chunk_type
from lilbee.data.types import SkippedSource
from lilbee.providers.fleet.binary import EngineSource
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.llama_build import BuildState
from lilbee.providers.fleet.launch import CtxStep
from lilbee.providers.roles import EngineBackend, RoleTarget, WorkerRole
from lilbee.providers.server_registry import RerankWire
from lilbee.runtime.hardware import FitLevel, SizeVariantInfo
from lilbee.runtime.progress import LibraryUpgradeEvent
from lilbee.sessions import MessageRole
from lilbee.wiki.entity_extractor import EntityKind

if TYPE_CHECKING:
    from lilbee.app.agent_configs.detect import ClientDetection
    from lilbee.app.agent_configs.document import AgentConfigDocument
    from lilbee.app.analyze import (
        AnalyzeReport,
        LanguageRow,
        Recommendation,
        SavedProfile,
        TipState,
    )
    from lilbee.app.placement import PlacementView
    from lilbee.app.presets import ServerPreset
    from lilbee.data.analyze import PdfSignals


def decode_chunk_type(value: str | None) -> ChunkType | None:
    """Decode a ``chunk_type`` string into a ``ChunkType`` at the HTTP boundary.

    Delegates to the canonical :func:`scope_to_chunk_type` so query-param and
    request-body routes share one decoder: only ``"raw"`` or ``"wiki"`` filter
    the pool; everything else (including ``None`` and the UI-side ``"both"``)
    means no filter. Any other string raises ``ValueError`` with boundary-
    friendly guidance.
    """
    try:
        return scope_to_chunk_type(value)
    except ValueError as exc:
        raise for_client(
            ValueError(
                f"chunk_type must be one of 'raw', 'wiki', 'both', or omitted; got {value!r}"
            )
        ) from exc


class AskRequest(BaseModel):
    """Request body for /api/ask."""

    question: str
    top_k: int = Field(default=0, ge=0, le=100)
    options: dict[str, Any] | None = None
    chunk_type: ChunkType | None = None

    @field_validator("chunk_type", mode="before")
    @classmethod
    def _check_chunk_type(cls, v: str | None) -> ChunkType | None:
        return decode_chunk_type(v)


class ChatRequest(BaseModel):
    """Request body for /api/chat."""

    question: str
    history: list[ChatMessage] = []
    # None (unspecified) grounds with the configured top_k; an explicit 0 is a
    # pure-LLM call that skips retrieval entirely.
    top_k: int | None = Field(default=None, ge=0, le=100)
    options: dict[str, Any] | None = None
    chunk_type: ChunkType | None = None
    summary: str = ""
    """Carry-forward notes from earlier compactions, folded into the prompt."""
    session_id: str | None = None
    """Session that receives the new summary when this turn compacts."""

    @field_validator("chunk_type", mode="before")
    @classmethod
    def _check_chunk_type(cls, v: str | None) -> ChunkType | None:
        return decode_chunk_type(v)


class _OcrRequest(BaseModel):
    """Per-request OCR fields shared by /api/sync and /api/add."""

    ocr: OcrMode | None = None
    ocr_timeout: float | None = None


class SyncRequest(_OcrRequest):
    """Request body for /api/sync.

    ``force_rebuild`` triggers a full re-ingest equivalent to ``lilbee rebuild``.
    Use it to recover from an embedding-model switch (when the store refuses search
    or ingest because ``cfg.embedding_model`` no longer matches the persisted vectors).
    ``retry_skipped`` is the lighter recovery: it clears the markers for files that
    failed a previous sync (Tesseract timeout, decode failure, no usable text) so this
    sync attempts them again, and it reads partly read files again, without dropping
    the existing store. The default is an incremental sync.
    ``prune_ignored`` drops sources a ``.lilbeeignore`` now excludes. Off by default:
    the patterns govern what sync takes in, not what a past sync already indexed.
    """

    force_rebuild: bool = False
    retry_skipped: bool = False
    prune_ignored: bool = False


ADD_ID_PATTERN = r"^[A-Za-z0-9_-]+$"
ADD_ID_MAX_LENGTH = 64
AddId = Annotated[str, Field(min_length=1, max_length=ADD_ID_MAX_LENGTH, pattern=ADD_ID_PATTERN)]
"""The id a client gives an add, so ``POST /api/add/cancel`` can name it."""


class AddRequest(_OcrRequest):
    """Request body for /api/add."""

    paths: list[str]
    force: bool = False
    add_id: AddId | None = None


class AddCancelRequest(BaseModel):
    """Request body for /api/add/cancel."""

    add_id: AddId


class AddCancelResponse(BaseModel):
    """Answer of /api/add/cancel: the add stops, and its stream ends with a ``done`` event."""

    add_id: str
    cancelling: bool


class SetModelRequest(BaseModel):
    """Request body for /api/models/chat."""

    model: str


class ShowModelRequest(SetModelRequest):
    """Request body for /api/models/show."""

    description_part: int | None = Field(default=None, ge=1)


class SourceContentResponse(BaseModel):
    """JSON body for ``GET /api/source`` (``raw=0``); empty ``markdown`` for binary types."""

    markdown: str
    content_type: str
    title: str | None = None


class ChatMessage(BaseModel):
    """A single message in a chat conversation."""

    role: Literal["user", "assistant"]
    content: str


class CleanedChunk(BaseModel):
    """A search result chunk with vector stripped and distance renamed."""

    source: str
    content_type: str
    chunk: str
    distance: float | None = None
    relevance_score: float | None = None
    rerank_score: float | None = None
    # Canonical [0, 1] relevance from retrieval fusion; the ranking signal
    # HTTP clients should sort and threshold on (relevance_score is legacy).
    score: float | None = None
    page_start: int = 0
    page_end: int = 0
    line_start: int = 0
    line_end: int = 0
    chunk_index: int = 0
    # Vault-relative path when ``cfg.vault_base`` is set and the source file
    # lives inside the vault. Absent when the server is running headless or
    # the source isn't resolvable as a vault file. Clients use this to open
    # the source in a native editor instead of fetching ``/api/source``.
    vault_path: str | None = None
    title: str | None = None
    """The document title stored with the chunk; null when none was stored."""
    # Set only on recalled-memory sources (``source`` is ``memory:<id>``), so
    # clients can mark them as memory and link them to ``GET /api/memories``.
    memory_id: str | None = None
    # The plain one-line name of the source a client shows (``host · title`` for a
    # crawled page). Never escaped: a client shows it as text.
    label: str | None = None
    # The ``[n]`` the answer cites this source by. Absent on a dropped chunk whose
    # source no chunk in the answer's context holds.
    citation_number: int | None = None


class FailedPageInfo(BaseModel):
    """One page whose OCR failed."""

    page: int
    """The page number, starting at 1."""
    error: str
    """The kind of failure in lilbee's words, such as "OCR failed"; never the parser's text."""
    recovered: bool
    """Whether the page still has native text or text from an embedded image."""


class PartialFileInfo(BaseModel):
    """An indexed file with at least one page whose OCR failed."""

    name: str
    pages: list[FailedPageInfo]


class StatusSourceInfo(BaseModel):
    """A single indexed source in a status response."""

    filename: str
    file_hash: str
    chunk_count: int
    ingested_at: str


class StatusConfigInfo(BaseModel):
    """Configuration section of a status response.

    Exposes all four role-bound model fields so plugins/TUI can show
    what's active per role without a second round trip.
    """

    documents_dir: str
    data_dir: str
    chat_model: str
    embedding_model: str
    vision_model: str = ""
    reranker_model: str = ""
    ocr: OcrMode = OcrMode.AUTO
    chunk_size: int | None = None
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


class StatusEntityInfo(BaseModel):
    """Entity-extraction section of a status response (present when enabled)."""

    types: list[str]
    rows: int


class StatusIndexInfo(BaseModel):
    """The embedder that built the persisted index."""

    embedding_model: str
    embedding_dim: int
    engine_mismatch: str | None = None
    """Why search and ingest stop when the embedding engine gives other vectors."""
    chunk_drift: list[str] = []
    """The settings now in force that differ from the ones the chunks were cut with."""


class ServingInfo(BaseModel):
    """The engine and version that serve one configured role."""

    role: WorkerRole
    model: str
    engine: str
    version: str


class StatusResponse(BaseModel):
    """Response for GET /api/status."""

    command: str = "status"
    config: StatusConfigInfo
    sources: list[StatusSourceInfo]
    """The newest sources, capped; ``document_count`` is the real count."""
    source_kinds: dict[str, int] = {}
    """How many sources each kind holds, over the whole library."""
    document_count: int
    total_chunks: int
    index: StatusIndexInfo | None = None
    """The embedder that built the index; absent before the first sync. Compare it
    with ``config.embedding_model`` to tell a stale index before a search refuses it."""
    entities: StatusEntityInfo | None = None
    skipped: list[SkippedSource] = []
    """Failed files held out of the index, capped; ``skipped_total`` is the real count."""
    skipped_total: int = 0
    partly_read: list[PartialFileInfo] = []
    """Indexed sources with pages whose OCR failed, capped; ``partial_total`` is the real count."""
    partial_total: int = 0
    ocr_note: str = ""
    """What happens to scanned pages: skipped, or read by which engine."""
    serving: list[ServingInfo] = []
    """The engine and version that serve each configured role."""
    chat_ctx: int | None = None
    """Per-slot context the chat engine serves; absent when no chat engine is up."""
    chat_ctx_steps: list[CtxStep] | None = None
    """The steps that lowered ``chat_ctx``, as in ``/api/health``; absent when no engine is up."""
    chat_ctx_reason: str | None = None
    """The steps in ``chat_ctx_steps`` as display text; absent when none lowered the window."""


class ShutdownResponse(BaseModel):
    """Response for /api/shutdown."""

    status: Literal["shutting_down"]


class HealthResponse(BaseModel):
    """Response for /api/health."""

    status: str
    version: str
    chat_engine: str | None = None
    """The engine that serves the chat model; absent when no chat model resolves."""
    chat_ready: bool = False
    """True once the chat engine is loaded and ready to serve a first token.

    A launcher polls this to wait out the cold model load before handing off to
    a client, so the client never lands on an apparently-dead stream.
    """
    chat_status: Literal["ready", "loading", "not_started", "error"] = "not_started"
    """Finer-grained chat readiness than the ``chat_ready`` bool.

    Lets a polling client tell a fleet that is still loading (wait) apart from one
    that never started warming (``not_started`` -- no chat model resolved / planned,
    so it will not come up on its own) or failed (``error``). Without this a bare
    ``chat_ready:false`` reads the same for "loading" and "hung", which looked like a
    silent hang on a fresh box with no chat model installed."""
    chat_error: str | None = None
    """The reason the chat engine failed to come up when ``chat_status`` is
    ``error`` (e.g. a wedged GPU device probe), so a polling client can report
    the cause instead of retrying forever."""
    chat_ctx: int | None = None
    """Per-slot context the chat engine serves, so a launcher can tell the client
    its window and the client trims history to fit. None until the engine is up."""
    chat_ctx_steps: list[CtxStep] = Field(default_factory=list)
    """The steps that lowered the per-slot context below the settings, in order: each has a
    ``limit`` code (trained_window, num_ctx_max, load_retry or npu_cap) and a ``value`` (the
    window it set, or the halvings of a retry). Empty when none did, and until the engine is up."""
    chat_ctx_reason: str | None = None
    """The steps in ``chat_ctx_steps`` as display text; None when there are none."""
    chat_slots: int | None = None
    """Batching slots the chat engine serves (its real request concurrency), so a
    script driving parallel agents can read the granted shape instead of assuming
    the configured one. None until the engine is up."""
    chat_prefill_processed: int | None = None
    """Prompt tokens the chat engine has processed for a prefill in flight. A
    large model's first agent turn can spend minutes here with nothing streamed;
    polling this tells a working engine apart from a hung one. None when idle."""
    chat_prefill_total: int | None = None
    """Prompt tokens the in-flight chat prefill will process in total. None when
    no prefill is running."""
    embed_engine: str | None = None
    """The engine that serves the embedding model; null when no embedding model is set."""
    embed_ready: bool = False
    """True once the embedding engine is loaded; independent of ``chat_ready``."""
    embed_token_cap: int | None = None
    """Tokens the embedding engine truncates one input to. The chunker bounds its
    budget to this, so it is the largest chunk that reaches the index whole. None
    when no managed embedder is configured."""
    warnings: list[HealthWarning] = []
    """Degradations that answer correctly but worse, and a library upgrade that runs.

    Retrieval falling back to vector-only, or an index whose documents predate
    the embedder's prefixes, both return results and look healthy."""
    upgrade: LibraryUpgradeEvent | None = None
    """The one-time library upgrade while it runs: its phase, tables done of the
    total, the table in progress and the seconds since it began. None otherwise."""


class CompactionInfo(BaseModel):
    """What one pre-turn compaction folded out of a conversation."""

    summary: str
    condensed: int
    """Turns folded into the notes."""
    stranded: int
    """Turns dropped with no notes; a client must say so rather than hide it."""


class AskResponse(BaseModel):
    """Response for /api/ask and /api/chat.

    ``sources`` is the full retrieved set; ``cited_sources`` is the subset the answer
    actually cited, so a client can tell a grounded answer from an off-corpus one.
    """

    answer: str
    sources: list[CleanedChunk]
    cited_sources: list[CleanedChunk] = Field(default_factory=list)
    compaction: CompactionInfo | None = None
    """Set when a /api/chat turn compacted its history before answering."""
    retrieval_query: str | None = None
    """The standalone rewrite retrieval ran on, when a follow-up was rewritten."""
    dropped_sources: list[CleanedChunk] = Field(default_factory=list)
    """Chunks the budget fit shed, so a client can say what was trimmed."""
    warnings: list[HealthWarning] = Field(default_factory=list)
    """Search steps that failed, so a client can say the answer used fewer matches.

    On /api/chat, a ``notes_not_saved`` entry says the turn's notes did not reach
    the session; the answer and ``compaction`` still stand.
    """


class SetModelResponse(BaseModel):
    """Response for PUT /api/models/{chat|embedding|vision|reranker}.

    ``reindex_required`` is ``True`` only when the new embedding model differs from
    the model that built the persisted vector store. The chat, vision, and reranker
    handlers always return ``False`` because their changes do not invalidate stored
    vectors. Mirrors the ``reindex_required`` flag on ``ConfigUpdateResponse``.
    ``warnings`` holds notices about the result, such as a vision model that
    ``ocr = off`` leaves unused.
    """

    model: str
    reindex_required: bool = False
    warnings: list[str] = []


class ConfigResetRequest(BaseModel):
    """Request body for POST /api/config/reset."""

    keys: list[str]


class ConfigUpdateResponse(BaseModel):
    """Response for PATCH /api/config and POST /api/config/reset."""

    updated: list[str]
    reindex_required: bool
    warnings: list[str] = []

    @classmethod
    def from_result(cls, result: SettingsUpdateResult) -> ConfigUpdateResponse:
        """The canonical serialized settings update, shared by REST and the CLI."""
        return cls(
            updated=result.updated,
            reindex_required=result.reindex_required,
            warnings=[text_for_client(w) for w in result.warnings],
        )


class CrawlLoginBody(BaseModel):
    """The login a crawl sends to its seed host: an authorization header or a username and
    password, and a cookie header. An empty field is unset."""

    authorization: str = ""
    username: str = ""
    password: str = ""
    cookie: str = ""


class CrawlRequest(BaseModel):
    """Request body for /api/crawl.

    depth: null / omitted = whole-site unbounded recursion. 0 = single URL
    only. Positive int = max depth. max_pages: null / omitted = the protective
    safety cap. 0 = explicitly unlimited (the CRAWL_PAGES_UNLIMITED sentinel the
    TUI and crawler honor). Positive int = explicit page cap. render_mode: null /
    omitted = configured default; "http" is browserless, "browser" runs Chromium
    with JavaScript.
    """

    url: str
    depth: int | None = Field(default=None, ge=0, le=MAX_CRAWL_DEPTH)
    max_pages: int | None = Field(default=None, ge=0, le=MAX_CRAWL_PAGES)
    render_mode: CrawlRenderMode | None = Field(default=None)
    include_subdomains: bool = Field(default=False)
    login: CrawlLoginBody | None = Field(default=None)


class DocumentInfo(BaseModel):
    """A single indexed document in a list response."""

    filename: str
    chunk_count: int = 0
    ingested_at: str = ""
    ocr_page_failures: list[FailedPageInfo] = []
    """The pages whose OCR failed; empty when every page was read."""


class DocumentListResponse(BaseModel):
    """Response for GET /api/documents."""

    documents: list[DocumentInfo]
    total: int
    limit: int
    offset: int
    has_more: bool = False


class DocumentRemoveResponse(BaseModel):
    """Response for POST /api/documents/remove."""

    removed: list[str] = Field(
        description="Names removed: indexed sources, files an ingestion failure held out, "
        "and registered root labels."
    )
    not_found: list[str] = Field(description="Names that matched nothing removable.")


class ConfigResponse(BaseModel):
    """Response for GET /api/config."""

    model_config = {"extra": "allow"}


class ConfigSourcesResponse(BaseModel):
    """Response for GET /api/config/sources: the layer that supplies each GET /api/config key."""

    sources: dict[str, SettingSource]


class ConfigFieldSchema(BaseModel):
    """Metadata for one configuration field, so a client can render its control.

    Field names match the MCP ``settings_list`` wire shape, which carries the
    same metadata for agents.
    """

    key: str
    type: str
    nullable: bool
    writable: bool
    reindex_required: bool
    group: SettingGroup
    help: str
    choices: list[str] | None
    advanced: bool


class ConfigSchemaResponse(BaseModel):
    """Response for GET /api/config/schema."""

    fields: list[ConfigFieldSchema]


class SettingValueResponse(BaseModel):
    """One setting's current value and source, for the CLI's ``lilbee settings`` JSON output.

    Field names match the MCP ``settings_list``/``settings_get`` wire shape.
    """

    key: str
    value: Any
    default: Any
    type: str
    nullable: bool
    group: SettingGroup
    help: str
    choices: list[str] | None
    reindex_required: bool
    source: SettingSource
    advanced: bool

    @classmethod
    def from_info(cls, info: SettingInfo) -> SettingValueResponse:
        return cls(
            key=info.key,
            value=info.value,
            default=info.default,
            type=info.type,
            nullable=info.nullable,
            group=info.group,
            help=info.help_text,
            choices=list(info.choices) if info.choices else None,
            reindex_required=info.reindex_required,
            source=info.source,
            advanced=info.advanced,
        )


class SettingsListResponse(BaseModel):
    """Response for the CLI's ``lilbee settings list --json``."""

    settings: list[SettingValueResponse]

    @classmethod
    def from_infos(cls, infos: list[SettingInfo]) -> SettingsListResponse:
        return cls(settings=[SettingValueResponse.from_info(info) for info in infos])


class ModelsShowResponse(BaseModel):
    """Response for POST /api/models/show.

    Keys of the model file or the model server sit beside ``facts``. ``facts`` is null
    for a model lilbee knows nothing about. A stranger wrote ``description.text``.
    """

    model_config = {"extra": "allow"}

    facts: ModelFacts | None = None
    description: ModelDescription | None = None


class EngineOptionResponse(BaseModel):
    """One engine a model can run on, or ``auto``, and how to get it when it has no build."""

    name: str
    installed: bool
    bundled: bool
    backend: str
    download_bytes: int | None
    route: InstallRoute
    docs_url: str


class FormatEngineResponse(BaseModel):
    """The engine of one format of a catalog row.

    ``engine`` runs the format now, or is null when no engine loads it. ``missing`` is the
    engine to install first, or null when the engine is installed or none loads the format.
    """

    format: str
    engine: str | None
    missing: EngineOptionResponse | None


class CatalogEntryResponse(BaseModel):
    """A single model in the catalog browser.

    ``fit`` and ``size_variants`` carry server-computed hardware-fit
    data so clients (TUI, plugin) can render fit chips and size strips
    without probing local memory themselves. ``fit`` is ``None`` when
    the row's footprint cannot be assessed against host memory (e.g.
    a future cloud-only entry whose weights live off-host).
    """

    hf_repo: str
    gguf_filename: str
    task: ModelTask
    display_name: str
    param_count: str
    size_gb: float
    min_ram_gb: float
    description: str
    quality_tier: str
    featured: bool
    downloads: int
    installed: bool
    source: ModelSource
    fit: FitLevel | None = None
    size_variants: list[SizeVariantInfo] = []
    architecture: str = ""
    compat: ModelCompat = ModelCompat.UNKNOWN
    safety_stripped: bool = False
    formats: list[str] = Field(default_factory=lambda: [ModelFormat.GGUF.value])
    """The weight formats this host can run for the row; a pull takes one of them."""
    format_engines: list[FormatEngineResponse] = Field(default_factory=list)
    """The engine of each of ``formats``; empty for a hosted row, which has no format."""
    listed_by: EngineName | None = None
    """The engine whose own model list names the row; null for any other row."""
    provider: str = ""
    key_status: KeyStatus | None = None


class HiddenEntryResponse(BaseModel):
    """A catalog row the listing left out, and why."""

    hf_repo: str
    reason: str
    text: str


class ModelsCatalogResponse(BaseModel):
    """Response for GET /api/models/catalog.

    Filters apply before paging. ``next_offset`` names the offset to request
    next, None on the last page. ``truncated`` is True when the HuggingFace scan
    stopped at its bound with rows left unread, so the listing is cut short.
    """

    total: int | None
    limit: int
    offset: int
    models: list[CatalogEntryResponse]
    has_more: bool = False
    next_offset: int | None
    truncated: bool = False
    hidden: list[HiddenEntryResponse] = Field(default_factory=list)
    hidden_summary: str = ""


class ModelsInstalledResponse(BaseModel):
    """Response for GET /api/models/installed."""

    models: list[ModelEntry]


class ModelsDeleteResponse(BaseModel):
    """Response for DELETE /api/models/{model}."""

    deleted: bool
    model: str
    freed_gb: float
    kept_files: list[str] = []


class ExternalModelsResponse(BaseModel):
    """Response for GET /api/models/external."""

    models: list[str]
    error: str | None = None


class SyncSummary(BaseModel):
    """Embedded sync result within an add-files response."""

    added: list[str] = []
    updated: list[str] = []
    removed: list[str] = []
    unchanged: int = 0
    relocated: list[str] = []
    failed: list[str] = []
    skipped: list[str] = []
    partial: list[PartialFileInfo] = []
    """Indexed files with pages whose OCR failed."""
    reasons: dict[str, str] = {}
    """Why each failed or skipped file was not indexed, by filename."""
    held_out: list[SkippedSource] = []
    truncated: int = 0
    unreadable_folders: list[str] = []
    index_mismatch: IndexMismatch | None = None
    chunk_drift: list[str] = []


class AddSummary(BaseModel):
    """Summary returned by the add-files handler."""

    copied: list[str]
    errors: list[str]
    name_taken: list[str] = []
    """Labels held by a different source; nothing was registered and no sync ran."""
    overlapping: list[str] = []
    """Paths inside a registered source, or around the documents directory; none is registered."""
    absorbed: list[str] = []
    """Registered sources a path in ``copied`` took in; their documents moved below its name."""
    tracked: list[str] = []
    """Named sources the knowledge base already tracks, so nothing was registered.

    These need no action from the caller: the sync in the same request covers them.
    """
    sync: SyncSummary | None = None
    already_ingesting: list[str] = []
    """Sources another ingest held a lock on, so this run never attempted them.

    Distinct from ``skipped``, which means the file was examined and needed no
    work. These were not looked at and are worth retrying. Carried on the
    terminal event so a client that missed the earlier ``already_ingesting``
    frames can still tell the batch was partial.
    """
    cancelled: bool = False
    """True when ``POST /api/add/cancel`` stopped the add."""
    not_added: list[str] = []
    """The names a cancelled add did not add: nothing of them stays in the knowledge base."""


class WikiCitationRecord(BaseModel):
    """A citation record from the store, used in reverse lookup responses."""

    wiki_source: str = ""
    wiki_chunk_index: int = 0
    citation_key: str = ""
    claim_type: str = "fact"
    source_filename: str = ""
    source_hash: str = ""
    page_start: int = 0
    page_end: int = 0
    line_start: int = 0
    line_end: int = 0
    excerpt: str = ""
    created_at: str = ""


class WikiEntityCandidateResponse(BaseModel):
    """One NER entity candidate, with the evidence a page would be built from."""

    slug: str
    label: str = ""
    kind: EntityKind = EntityKind.ENTITY
    type_hint: str = ""
    mentions: int = 0
    sources: list[str] = []


class WikiBuildDryRunResult(BaseModel):
    """Entity candidates a build would cover, with no LLM call made."""

    dry_run: bool = True
    entities: list[WikiEntityCandidateResponse] = []
    count: int = 0
    note: str = ""


class WikiPageDetail(BaseModel):
    """Full content of a single wiki page, with its parsed frontmatter."""

    slug: str
    title: str = ""
    content: str = ""
    frontmatter: dict[str, Any] = {}


class WikiCitationsResult(BaseModel):
    """Citations attached to a single wiki page."""

    slug: str
    citations: list[WikiCitationRecord] = []


class WikiLintIssueItem(BaseModel):
    """A single lint finding on a wiki page."""

    wiki_source: str = ""
    issue_type: str = ""
    severity: str = ""
    message: str = ""


class WikiLintResult(BaseModel):
    """Result of a wiki lint run, whole-wiki or single-page."""

    issues: list[WikiLintIssueItem] = []
    total: int = 0
    errors: int = 0
    warnings: int = 0


class WikiPruneRecordResponse(BaseModel):
    """A single pruning action."""

    wiki_source: str
    action: str
    reason: str


class WikiPruneResult(BaseModel):
    """Result of wiki pruning."""

    records: list[WikiPruneRecordResponse] = []
    archived: int = 0
    flagged: int = 0
    reconciled: int = 0


class WikiIndexResult(BaseModel):
    """Result of rebuilding the browse index. Costs no LLM call."""

    entries: int = 0


class WikiGenerateResult(BaseModel):
    """Result of generating one indexed page."""

    slug: str
    path: str


class WikiWipeResult(BaseModel):
    """Result of wiping the wiki.

    ``rows_deleted`` is false when the pages went but the store delete failed,
    so a client is never told the wiki is gone while its rows still answer.
    """

    pages_removed: int = 0
    sources_cleared: int = 0
    rows_deleted: bool = True


class WikiStatusResult(BaseModel):
    """Wiki layer status counters."""

    wiki_enabled: bool
    summaries: int = 0
    drafts: int = 0
    pages: int = 0
    lint_errors: int = 0
    lint_warnings: int = 0


class DraftInfoResponse(BaseModel):
    """Metadata about a single wiki draft, mirroring ``DraftInfo.to_dict()``.

    ``pending_kind`` distinguishes drift drafts (``None``) from
    batched-generation markers (``"parse"``, ``"collision"``).
    """

    slug: str
    path: str
    drift_ratio: float | None = None
    faithfulness_score: float | None = None
    bad_title: bool = False
    published_path: str | None = None
    published_exists: bool = False
    mtime: float = 0.0
    pending_kind: str | None = None


class WikiDraftDiffResponse(BaseModel):
    """Unified diff of a draft against its published counterpart."""

    slug: str
    diff: str


class WikiDraftAcceptResponse(BaseModel):
    """Outcome of accepting a draft: where it landed and how many chunks reindexed.

    ``slug`` is the slug where the content was published.
    ``requested_slug`` is the slug the client asked to accept. The two
    differ for PENDING-COLLISION drafts, where the request slug carries
    a ``-collision-<hash>`` suffix that is stripped on publish.
    """

    slug: str
    requested_slug: str
    moved_to: str
    reindexed_chunks: int


class WikiDraftRejectResponse(BaseModel):
    """Outcome of rejecting a draft."""

    slug: str


class RememberRequest(BaseModel):
    """Request body for ``POST /api/memories``."""

    text: str
    kind: MemoryKind = MemoryKind.FACT
    shared: bool = False


class RememberResponse(BaseModel):
    """Outcome of storing a memory."""

    id: str
    kind: MemoryKind


class MemoryItem(BaseModel):
    """A single stored memory in a list response."""

    id: str
    kind: MemoryKind
    shared: bool
    text: str


class MemoryListResponse(BaseModel):
    """Body for ``GET /api/memories``."""

    memories: list[MemoryItem]


class MemorySharedRequest(BaseModel):
    """Request body for ``PATCH /api/memories/{memory_id}``."""

    shared: bool


class MemoryFlagsResponse(BaseModel):
    """Outcome of a flag update; ``updated`` is False when the id was unknown."""

    id: str
    updated: bool


class MemoryRemoveResponse(BaseModel):
    """Outcome of deleting a memory; ``deleted`` is False when the id was unknown."""

    id: str
    deleted: bool


class MemoryExtractedItem(BaseModel):
    """A single memory created by auto-extraction during a chat turn."""

    id: str
    kind: MemoryKind
    text: str


class MemoryExtractedEvent(BaseModel):
    """``memory_extracted`` SSE payload: how many memories a turn auto-saved.

    Emitted on the chat stream after ``done`` when auto-extraction is on and the
    turn produced at least one memory, so a REST client (the Obsidian plugin) can
    toast the count and refresh its memories view without a separate fetch.
    """

    count: int
    items: list[MemoryExtractedItem]


class GpuInfoResponse(BaseModel):
    """One GPU as returned by GET /api/gpus and embedded in PlacementResponse."""

    index: int
    backend: str
    label: str
    name: str
    total_bytes: int
    free_bytes: int


class GpusResponse(BaseModel):
    """GET /api/gpus envelope: detected GPUs plus the host-level util notice."""

    gpus: list[GpuInfoResponse]
    notice: str | None = None


class RolePlacementResponse(BaseModel):
    """Where one role's model is placed in the resolved plan."""

    role: WorkerRole
    model: str
    engine: str
    devices: list[int]
    tensor_split: list[int] | None
    replicas: int
    target: RoleTarget = RoleTarget.GPU
    charge_bytes: int | None = Field(
        default=None,
        description=(
            "Bytes the planner charges for one instance of the role, on the memory the role "
            "runs in: card memory for a GPU role, system memory for a CPU role. Multiply by "
            "replicas for the total. Null when the planner has no charge for the role."
        ),
    )


class SkippedRoleResponse(BaseModel):
    """A configured role left unplaced because its model isn't downloaded."""

    role: WorkerRole
    model: str


class SkippedNoEngineResponse(BaseModel):
    """A configured role left unplaced because no installed engine loads its model."""

    role: WorkerRole
    model: str
    notice: str


class SizeUnknownResponse(BaseModel):
    """A placed role whose model has no known size, and the reserve it is charged."""

    role: WorkerRole
    model: str
    notice: str


class LowMemoryRoleResponse(BaseModel):
    """A placed role that needs more memory than is free now; it still loads."""

    role: WorkerRole
    model: str
    needed_bytes: int
    free_bytes: int
    notice: str


class TightRoleResponse(BaseModel):
    """A placed role whose estimate exceeds the memory on its card, and what to do about it."""

    role: WorkerRole
    model: str
    shortfall_bytes: int
    notice: str


class PlacementResponse(BaseModel):
    """Response for placement read, preview, set, and clear routes."""

    gpus: list[GpuInfoResponse]
    roles: list[RolePlacementResponse]
    unplaceable: list[str]
    manual: bool
    spec_json: str | None
    skipped_not_installed: list[SkippedRoleResponse] = []
    skipped_no_engine: list[SkippedNoEngineResponse] = []
    co_tenants: list[str] = []
    swap_classes: list[list[str]] = []
    notice: str | None = None
    rejected_spec_json: str | None = None
    refusal: str | None = None
    # waiting: the saved spec applies once an engine or model is installed; unreadable: the
    # saved text cannot be parsed; refused: an engine refuses roles, the spec places no role
    # on this machine, or a saved spec does not fit the hardware. Null without a refusal.
    refusal_kind: PlacementRefusal | None = None
    # Where each pinned role runs after the auto plan replaced the saved spec; empty otherwise.
    pins_dropped: str = ""
    # The backend the engine selected, reported rather than inferred. ``gpus``
    # being empty does not mean ``cpu``: a host whose device probe never answered
    # reports ``unknown``, so a client never mislabels a GPU box as a CPU one.
    engine_backend: EngineBackend = EngineBackend.UNKNOWN
    # Vendors whose GPU is in this machine but hidden from the engine at launch, so
    # ``gpus`` has no row for them and no pin can name them. Empty when none is hidden.
    hidden_gpus: list[str] = []
    # Roles placed on the unknown-size reserve; empty when every size is known.
    size_unknown: list[SizeUnknownResponse] = []
    # Roles placed on a card that cannot hold them; empty when every role fits.
    tight: list[TightRoleResponse] = []
    # Roles that fit this machine but not the memory free now; empty when all fit.
    low_memory: list[LowMemoryRoleResponse] = []

    @classmethod
    def from_view(cls, view: PlacementView) -> PlacementResponse:
        """The canonical serialized placement view, shared by the HTTP, MCP, and CLI surfaces."""
        return cls(
            gpus=[GpuInfoResponse(**vars(g)) for g in view.gpus],
            roles=[
                RolePlacementResponse(
                    role=r.role,
                    model=r.model,
                    engine=r.engine,
                    devices=list(r.devices),
                    tensor_split=list(r.tensor_split) if r.tensor_split else None,
                    replicas=r.replicas,
                    target=r.target,
                    charge_bytes=r.charge_bytes,
                )
                for r in view.roles
            ],
            unplaceable=[r.value for r in view.unplaceable],
            manual=view.manual,
            spec_json=view.spec_json,
            skipped_not_installed=[
                SkippedRoleResponse(role=s.role, model=s.model) for s in view.skipped_not_installed
            ],
            skipped_no_engine=[
                SkippedNoEngineResponse(
                    role=s.role, model=s.model, notice=text_for_client(s.notice)
                )
                for s in view.skipped_no_engine
            ],
            co_tenants=[r.value for r in view.co_tenants],
            swap_classes=[sorted(r.value for r in members) for members in view.swap_classes],
            rejected_spec_json=view.rejected_spec_json,
            refusal=None if view.refusal is None else text_for_client(view.refusal),
            refusal_kind=view.refusal_kind,
            pins_dropped=view.pins_dropped,
            engine_backend=view.engine_backend,
            hidden_gpus=list(view.hidden_gpus),
            size_unknown=[
                SizeUnknownResponse(role=s.role, model=s.model, notice=s.notice)
                for s in view.size_unknown
            ],
            tight=[
                TightRoleResponse(
                    role=t.role, model=t.model, shortfall_bytes=t.shortfall_bytes, notice=t.notice
                )
                for t in view.tight
            ],
            low_memory=[
                LowMemoryRoleResponse(
                    role=m.role,
                    model=m.model,
                    needed_bytes=m.needed_bytes,
                    free_bytes=m.free_bytes,
                    notice=m.notice,
                )
                for m in view.low_memory
            ],
        )


class PresetResponse(BaseModel):
    """One server preset: whether a key is set, never the key."""

    name: str
    base_url: str
    roles: list[WorkerRole]
    has_key: bool
    valid: bool
    rerank_wire: RerankWire | None
    memory_reserve_gb: float | None
    reserve_note: str | None

    @classmethod
    def from_view(cls, view: ServerPreset) -> PresetResponse:
        """The canonical serialized preset, shared by the CLI, HTTP and MCP surfaces."""
        return cls(
            name=view.name,
            base_url=view.base_url,
            roles=list(view.roles),
            has_key=view.has_key,
            valid=view.valid,
            rerank_wire=view.rerank_wire,
            memory_reserve_gb=view.memory_reserve_gb,
            reserve_note=view.reserve_note,
        )


class PresetListResponse(BaseModel):
    """Response for the preset list."""

    presets: list[PresetResponse]


class PresetRemovedResponse(BaseModel):
    """Response for a preset removal."""

    removed: str


class EngineRoleResponse(BaseModel):
    """The engine of one role: its model, the engine it runs on and the notice, if any."""

    role: WorkerRole
    model: str
    format: str
    engine: str | None
    notice: str | None


class EngineRolesResponse(BaseModel):
    """Response for the engine of every role."""

    roles: list[EngineRoleResponse]


class EngineBuildResponse(BaseModel):
    """One installed engine build."""

    engine: str
    version: str
    backend: str
    not_run_on: list[str] = []
    differs_from_pin: bool = False


class EngineDamagedResponse(BaseModel):
    """One engine folder that cannot be used, with the error that names the fix."""

    folder: str
    error: str


class EngineServerBuildResponse(BaseModel):
    """The llama-server that runs and how its build compares with the pinned one."""

    source: EngineSource
    file: str
    build: str | None
    pinned_build: str
    state: BuildState
    remedy: str | None


class EngineBuildsResponse(BaseModel):
    """Response for the installed engine builds."""

    builds: list[EngineBuildResponse]
    damaged: list[EngineDamagedResponse]
    not_installed: list[str]
    experimental: dict[str, list[str]]
    engines_folder: str
    notice: str | None = None
    server_build: EngineServerBuildResponse | None = None


class EngineRemovedResponse(BaseModel):
    """Response for a build removal: the build as one line."""

    removed: str


class EngineUseBody(BaseModel):
    """Request body that chooses the engine for the model of one role."""

    model: str
    engine: str
    confirm_embed_change: bool = False


class EnginePreferBody(BaseModel):
    """Request body that sets the global engine preference."""

    engine: str
    confirm_embed_change: bool = False


class EngineChosenResponse(BaseModel):
    """Response for an engine write: the engine now stored."""

    engine: str


class EngineRowResponse(BaseModel):
    """One row of the engine table: a build, the bundled engine, a user install or a download."""

    engine: str
    state: EngineState
    version: str
    backend: str
    download_bytes: int | None
    size_bytes: int | None
    roles: list[str]


class EngineRowsResponse(BaseModel):
    """Response for the rows of the engine table."""

    rows: list[EngineRowResponse]


class EngineChoicesResponse(BaseModel):
    """Response for the stored engine choices: the preferred engine and the engine per model."""

    preferred_engine: str
    models: dict[str, str]


class EngineOptionsResponse(BaseModel):
    """Response for the engines a model can run on."""

    model: str
    format: str
    saved: str | None
    auto_now: str | None
    options: list[EngineOptionResponse]


ARCHIVE_CLI_ONLY = "The archive option works only with the lilbee engine install command."


class RefusesArchive(BaseModel):
    """Mixin for a remote engine install input: an ``archive`` entry is refused."""

    @model_validator(mode="before")
    @classmethod
    def _refuse_archive(cls, data: Any) -> Any:
        if isinstance(data, dict) and "archive" in data:
            raise for_client(ValueError(ARCHIVE_CLI_ONLY))
        return data


_M = TypeVar("_M", bound=BaseModel)


def refusing_archive(model: type[_M]) -> type[_M]:
    """A subclass of *model* that refuses an ``archive`` entry."""
    return cast("type[_M]", create_model(model.__name__, __base__=(model, RefusesArchive)))


class HidesInput(BaseModel):
    """Mixin for an input model whose validation errors never echo the rejected input."""

    model_config = ConfigDict(hide_input_in_errors=True)


def hiding_input(model: type[_M]) -> type[_M]:
    """A subclass of *model* whose validation errors leave out the rejected input."""
    return cast("type[_M]", create_model(model.__name__, __base__=(model, HidesInput)))


class EngineInstallBody(RefusesArchive):
    """Request body for installing an engine build from its pack."""

    engine: str


class EngineInstalledResponse(BaseModel):
    """Response for an engine install: the build now in the store."""

    engine: str
    version: str
    backend: str
    note: str = ""
    not_run_on: list[str] = []
    engines_folder: str


class EngineInstallCancelBody(BaseModel):
    """Request body for stopping the install of one engine."""

    engine: str


class EngineInstallCancelResponse(BaseModel):
    """Answer of the install cancel: the install stops, and its stream ends with ``done``."""

    engine: str
    cancelling: bool


class PresetAddBody(BaseModel):
    """Request body for adding a server preset. The key is write only."""

    name: str
    url: str
    roles: list[str]
    api_key: str | None = None
    rerank_wire: str = RerankWire.V1
    memory_reserve_gb: float | None = None


class PresetEditBody(BaseModel):
    """Request body for changing a server preset. Send only what changes."""

    url: str | None = None
    roles: list[str] | None = None
    api_key: str | None = None
    rerank_wire: str | None = None
    memory_reserve_gb: float | None = None
    clear_reserve: bool = False
    clear_key: bool = False


class PlacementSpecBody(BaseModel):
    """Request body for placement routes that accept a manual spec."""

    spec: dict[str, dict[str, object]] | None = None


class SessionMetaItem(BaseModel):
    """A session's metadata in a list or detail response."""

    id: str
    title: str
    created_at: str
    updated_at: str
    model_ref: str
    scope: str
    message_count: int
    origin: str = "tui"
    """Owning surface. tui/http/cli are one domain and append freely to each
    other's sessions; appends across the human/agent (mcp) boundary are 409."""
    forked_from: str = ""
    """Id of the session this one was forked from; empty when it is not a fork."""


class SessionListResponse(BaseModel):
    """Body for ``GET /api/sessions``."""

    sessions: list[SessionMetaItem]


class SessionSourceRefInput(BaseModel):
    """One entry of a turn's Sources list as a client saves it."""

    source: str
    # The ``[n]`` the answer cites the source by; null when unknown.
    citation_number: int | None = None
    # The page or line span the answer read, such as "page 3"; "" when none.
    locator: str = ""


class SessionSourceRef(SessionSourceRefInput):
    """One entry of a turn's Sources list, with the label to show computed at read time."""

    # The plain one-line name of the source. Never escaped: a client shows it as text.
    label: str


class SessionMessageItem(BaseModel):
    """One message in a session transcript.

    ``source_refs`` carries lilbee's Sources list; ``content`` holds it only in a turn
    saved before ``source_refs`` existed, which has an empty ``source_refs``.
    """

    role: MessageRole
    content: str
    sources: list[str]
    ts: str
    source_refs: list[SessionSourceRef] = []


class SessionDetailResponse(BaseModel):
    """Body for ``GET /api/sessions/{session_id}``: metadata plus transcript.

    ``summary`` carries what compaction folded the oldest turns into (empty when
    a conversation has not been compacted). A client that resumes and continues
    the conversation needs it: without it, it rebuilds history from the raw
    transcript, re-sending turns the summary had already condensed and risking
    the context overflow compaction exists to prevent.
    """

    meta: SessionMetaItem
    messages: list[SessionMessageItem]
    summary: str = ""


class SessionCreateRequest(BaseModel):
    """Request body for ``POST /api/sessions``."""

    model_ref: str
    scope: str


class SessionMessageCreateRequest(BaseModel):
    """Request body for ``POST /api/sessions/{session_id}/messages``."""

    role: MessageRole
    content: str
    sources: list[str] = []
    # The answer's Sources list. When given, ``sources`` is derived from it.
    source_refs: list[SessionSourceRefInput] | None = None


class SessionForkRequest(BaseModel):
    """Request body for ``POST /api/sessions/{session_id}/fork``.

    ``message_count`` is the number of leading messages to copy; null copies all.
    """

    message_count: int | None = None

    @field_validator("message_count", mode="before")
    @classmethod
    def _check_message_count(cls, value: object) -> object:
        """Refuse ``true``, ``"2"`` and ``1.0`` rather than coerce them into a count."""
        # isinstance: the raw JSON value, before pydantic's lax coercion runs.
        if value is None or (isinstance(value, int) and not isinstance(value, bool)):
            return value
        raise for_client(ValueError("message_count must be a whole number or null"))


class SessionSummaryRequest(BaseModel):
    """Request body for ``PUT /api/sessions/{session_id}/summary``."""

    summary: str


class SessionRenameRequest(BaseModel):
    """Request body for ``PATCH /api/sessions/{session_id}``."""

    title: str


class SessionRenameResponse(BaseModel):
    """Outcome of a rename."""

    id: str
    title: str


class SessionDeleteResponse(BaseModel):
    """Outcome of a delete."""

    id: str
    deleted: bool


class AgentClientDetection(BaseModel):
    """Whether one agent client's CLI is installed on the machine lilbee runs on."""

    client: AgentClient
    cli_detected: bool
    cli_path: str | None


class AgentConfigIndexResponse(BaseModel):
    """Response for ``GET /api/agent-config``: every client lilbee can configure."""

    clients: list[AgentClientDetection]

    @classmethod
    def from_detections(cls, detections: list[ClientDetection]) -> AgentConfigIndexResponse:
        """Serialize the probe results one entry per supported client."""
        return cls(
            clients=[
                AgentClientDetection(
                    client=found.client,
                    cli_detected=found.cli_detected,
                    cli_path=found.cli_path,
                )
                for found in detections
            ]
        )


class AgentConfigResponse(BaseModel):
    """Response for ``GET /api/agent-config/{client}``: one client's live config.

    ``config`` carries the block for a JSON client, ``content`` the rendered text
    for a YAML one. ``stdio_config`` is the alternative block for a client that
    can also run lilbee as a subprocess instead of calling this server.
    """

    client: AgentClient
    format: ConfigFormat
    surfaces: list[AgentSurface]
    config: dict[str, Any] | None = None
    content: str | None = None
    stdio_config: dict[str, Any] | None = None

    @classmethod
    def from_document(cls, document: AgentConfigDocument) -> AgentConfigResponse:
        """The canonical serialized config document, shared by the HTTP and CLI surfaces."""
        return cls(
            client=document.client,
            format=document.format,
            surfaces=list(document.surfaces),
            config=document.config,
            content=document.content,
            stdio_config=document.stdio_config,
        )


class ProfileAuthorResponse(BaseModel):
    """One credited author of a profile."""

    name: str
    github: str | None


class ProfileEntryResponse(BaseModel):
    """One profile file; ``error`` names why a broken file cannot be used."""

    name: str
    folder: ProfileFolder
    path: str
    valid: bool
    error: str | None
    shadowed_by: ProfileFolder | None
    description: str | None
    authors: list[ProfileAuthorResponse]
    credit: str | None
    tested_on: str | None
    evidence: str | None
    min_lilbee: str | None
    values: dict[str, Any]

    @classmethod
    def from_entry(cls, entry: ProfileEntry, words: Callable[[str], str]) -> ProfileEntryResponse:
        """The canonical serialized profile, shared by the HTTP, MCP, and CLI surfaces.

        *words* gives the reason a file is broken for its reader: ``text_for_client`` for a
        client, ``str`` for the terminal.
        """
        profile = entry.file
        authors = profile.authors if profile is not None else ()
        return cls(
            name=entry.name,
            folder=entry.folder,
            path=entry.path.as_posix(),
            valid=profile is not None,
            error=None if entry.error is None else words(entry.error),
            shadowed_by=entry.shadowed_by,
            description=profile.description if profile is not None else None,
            authors=[ProfileAuthorResponse(name=a.name, github=a.github) for a in authors],
            credit=credit_line(authors),
            tested_on=profile.tested_on if profile is not None else None,
            evidence=profile.evidence if profile is not None else None,
            min_lilbee=profile.min_lilbee if profile is not None else None,
            values=dict(profile.values) if profile is not None else {},
        )


class ProfileListResponse(BaseModel):
    """Response for GET /api/profiles: every profile file, Default first, built-ins next."""

    profiles: list[ProfileEntryResponse]


class ProfileChangeRowResponse(BaseModel):
    """A profile setting you set, and the value and source it falls back to without you."""

    key: str
    yours: Any
    profile_value: Any
    profile_source: SettingSource
    effect: ProfileEffect

    @classmethod
    def from_row(cls, row: ChangeRow) -> ProfileChangeRowResponse:
        """One serialized change row."""
        return cls(
            key=row.key,
            yours=row.yours,
            profile_value=row.profile_value,
            profile_source=row.profile_source,
            effect=row.effect,
        )


class ActiveProfileResponse(BaseModel):
    """The project's applied profile, its recorded values, your changes, and its file's state."""

    name: str
    status: ProfileStatus
    error: str | None
    values: dict[str, Any]
    changes: list[ProfileChangeRowResponse]
    profile: ProfileEntryResponse | None

    @classmethod
    def from_active(
        cls, current: ActiveProfile, words: Callable[[str], str]
    ) -> ActiveProfileResponse:
        """The canonical serialized active profile; *words* as in ``ProfileEntryResponse``."""
        entry = current.entry
        return cls(
            name=current.name,
            status=current.status,
            error=None if current.error is None else words(current.error),
            values=dict(current.values),
            changes=[ProfileChangeRowResponse.from_row(row) for row in current.changes],
            profile=None if entry is None else ProfileEntryResponse.from_entry(entry, words),
        )


class ProfileDiffRowResponse(BaseModel):
    """One setting a profile apply changes, and when the change takes effect."""

    key: str
    current: Any
    current_source: SettingSource
    new: Any
    effect: ProfileEffect

    @classmethod
    def from_row(cls, row: DiffRow) -> ProfileDiffRowResponse:
        """One serialized diff row."""
        return cls(
            key=row.key,
            current=row.current,
            current_source=row.current_source,
            new=row.new,
            effect=row.effect,
        )


class ProfileDiffResponse(BaseModel):
    """Response for GET /api/profiles/{name}/diff."""

    name: str
    changes: list[ProfileDiffRowResponse]
    kept: list[str]
    untouched_count: int

    @classmethod
    def from_diff(cls, diff: ProfileDiff) -> ProfileDiffResponse:
        """The canonical serialized diff, shared by every surface."""
        return cls(
            name=diff.name,
            changes=[ProfileDiffRowResponse.from_row(row) for row in diff.changes],
            kept=list(diff.kept),
            untouched_count=diff.untouched_count,
        )


class ProfileApplyResponse(BaseModel):
    """Response for POST /api/profiles/{name}/apply."""

    name: str
    changes: list[ProfileDiffRowResponse]
    reindex_required: bool
    new_files_only: list[str]
    kept: list[str]
    warnings: list[str] = []

    @classmethod
    def from_result(cls, result: ApplyResult) -> ProfileApplyResponse:
        """The canonical serialized apply result, shared by every surface."""
        return cls(
            name=result.name,
            changes=[ProfileDiffRowResponse.from_row(row) for row in result.changes],
            reindex_required=result.reindex_required,
            new_files_only=list(result.new_files_only),
            kept=list(result.kept),
            warnings=[text_for_client(w) for w in result.warnings],
        )


class ProfileLocationResponse(BaseModel):
    """A profile file an operation wrote or removed."""

    name: str
    folder: ProfileFolder
    path: str

    @classmethod
    def from_location(cls, location: ProfileLocation) -> ProfileLocationResponse:
        """One serialized profile location."""
        return cls(name=location.name, folder=location.folder, path=location.path.as_posix())


class ProfileSaveResponse(ProfileLocationResponse):
    """A saved profile file, the settings of yours it took over, and any notice the write
    raises."""

    absorbed: list[str]
    warnings: list[str] = []

    @classmethod
    def from_save(cls, result: SaveResult) -> ProfileSaveResponse:
        """The canonical serialized save or update result, shared by every surface."""
        location = result.location
        return cls(
            name=location.name,
            folder=location.folder,
            path=location.path.as_posix(),
            absorbed=list(result.absorbed),
            warnings=[text_for_client(w) for w in result.warnings],
        )


class ProfileDiscardResponse(BaseModel):
    """Response for POST /api/profiles/discard: your settings removed, whether to rebuild,
    and any notice the discard raises."""

    dropped: list[str]
    reindex_required: bool
    warnings: list[str] = []

    @classmethod
    def from_result(cls, result: DiscardResult) -> ProfileDiscardResponse:
        """The canonical serialized discard result, shared by every surface."""
        return cls(
            dropped=list(result.dropped),
            reindex_required=result.reindex_required,
            warnings=[text_for_client(w) for w in result.warnings],
        )


class ProfileValidationResponse(BaseModel):
    """Every problem found in one profile file; ``valid`` when there is none."""

    name: str
    valid: bool
    problems: list[str]

    @classmethod
    def from_validation(cls, result: ProfileValidation) -> ProfileValidationResponse:
        """The canonical serialized validation, shared by every surface."""
        return cls(name=result.name, valid=result.valid, problems=list(result.problems))


class ProfileSaveRequest(BaseModel):
    """Request body for POST /api/profiles: save the project's settings as a new profile."""

    name: str
    target: ProfileFolder = ProfileFolder.GLOBAL


class ProfileNewRequest(BaseModel):
    """Request body for POST /api/profiles/new: a template, optionally from a profile."""

    name: str
    from_profile: str | None = None
    target: ProfileFolder = ProfileFolder.GLOBAL


class ProfileDuplicateRequest(BaseModel):
    """Request body for POST /api/profiles/{name}/duplicate."""

    new_name: str
    target: ProfileFolder = ProfileFolder.GLOBAL


class ProfileRenameRequest(BaseModel):
    """Request body for PATCH /api/profiles/{name}."""

    new_name: str


class ProfileImportRequest(BaseModel):
    """Request body for POST /api/profiles/import: a profile file's text and its file name."""

    content: str
    filename: str
    target: ProfileFolder = ProfileFolder.GLOBAL
    overwrite: bool = False


class ProfileValidateRequest(BaseModel):
    """Request body for POST /api/profiles/validate: a profile file's text and its file name."""

    content: str
    filename: str
    folder: ProfileFolder = ProfileFolder.GLOBAL


class AnalyzeFailureResponse(BaseModel):
    """A sampled file analyze could not read."""

    file: str
    error: str


class AnalyzePdfResponse(BaseModel):
    """PDF pages, scans and tables; ``scanned_share`` is scanned pages over all pages.

    A non-PDF file counts as one page.
    """

    files: int
    pages: int
    scanned_pages: int
    scanned_share: float
    files_with_tables: int
    tables: int
    median_pages: float | None

    @classmethod
    def from_signals(cls, pdf: PdfSignals) -> AnalyzePdfResponse:
        """The serialized PDF signals."""
        return cls(
            files=pdf.files,
            pages=pdf.pages,
            scanned_pages=pdf.scanned_pages,
            scanned_share=pdf.scanned_share,
            files_with_tables=pdf.files_with_tables,
            tables=pdf.tables,
            median_pages=pdf.median_pages,
        )


class AnalyzeLanguageResponse(BaseModel):
    """A detected language (ISO 639-3), its share of text files, its stemmer, and OCR support."""

    code: str
    share: float
    fts_language: FtsLanguage | None
    ocr_supported: bool

    @classmethod
    def from_row(cls, row: LanguageRow) -> AnalyzeLanguageResponse:
        """One serialized language row."""
        return cls(
            code=row.code,
            share=row.share,
            fts_language=row.fts_language,
            ocr_supported=row.ocr_supported,
        )


class AnalyzeReasonResponse(BaseModel):
    """Why the recommendation sets a setting; the key ``profile`` explains the built-in pick."""

    key: str
    text: str


class AnalyzeRecommendationResponse(BaseModel):
    """The picked built-in, the derived profile, and what applying it changes."""

    builtin: str
    name: str | None
    values: dict[str, Any]
    changes: list[ProfileDiffRowResponse]
    kept: list[str]
    reasons: list[AnalyzeReasonResponse]
    notes: list[str]

    @classmethod
    def from_recommendation(cls, rec: Recommendation) -> AnalyzeRecommendationResponse:
        """The serialized recommendation."""
        return cls(
            builtin=rec.builtin,
            name=rec.name,
            values=dict(rec.values),
            changes=[ProfileDiffRowResponse.from_row(row) for row in rec.changes],
            kept=list(rec.kept),
            reasons=[AnalyzeReasonResponse(key=r.key, text=r.text) for r in rec.reasons],
            notes=list(rec.notes),
        )


class AnalyzeSavedResponse(ProfileLocationResponse):
    """The profile analyze saved or switched to, its file, whether the project now uses it,
    and any notice it raises."""

    applied: bool
    warnings: list[str] = []

    @classmethod
    def from_saved(cls, saved: SavedProfile, words: Callable[[str], str]) -> AnalyzeSavedResponse:
        """The serialized saved profile; *words* gives the text of a notice for its reader."""
        return cls(
            name=saved.name,
            folder=saved.folder,
            path=saved.path.as_posix(),
            applied=saved.applied,
            warnings=[words(w) for w in saved.warnings],
        )


class AnalyzeResponse(BaseModel):
    """One analyze run: what it read and what it recommends; the shape every surface returns.

    ``files_read`` counts the documents extracted without error, out of ``documents_total``;
    ``files_counted`` code, image and archive files are counted and never read.
    """

    files_total: int
    documents_total: int
    files_read: int
    files_counted: int
    cap: int
    failed: list[AnalyzeFailureResponse]
    unreadable_folders: list[str]
    file_types: dict[str, int]
    code_share: float
    pdf: AnalyzePdfResponse
    median_chars: float | None
    languages: list[AnalyzeLanguageResponse]
    recommendation: AnalyzeRecommendationResponse
    saved: AnalyzeSavedResponse | None

    @classmethod
    def from_report(cls, report: AnalyzeReport, words: Callable[[str], str]) -> AnalyzeResponse:
        """The canonical serialized analyze report, shared by every surface.

        *words* gives the text of a failure for its reader: ``text_for_client`` for a client,
        ``str`` for the terminal.
        """
        signals = report.signals
        return cls(
            files_total=signals.files_total,
            documents_total=signals.documents_total,
            files_read=signals.files_read,
            files_counted=signals.files_counted,
            cap=signals.cap,
            failed=[
                AnalyzeFailureResponse(file=f.file, error=words(f.error)) for f in signals.failed
            ],
            unreadable_folders=list(signals.unreadable_folders),
            file_types=dict(signals.file_types),
            code_share=signals.code_share,
            pdf=AnalyzePdfResponse.from_signals(signals.pdf),
            median_chars=signals.median_chars,
            languages=[AnalyzeLanguageResponse.from_row(row) for row in report.languages],
            recommendation=AnalyzeRecommendationResponse.from_recommendation(report.recommendation),
            saved=(
                None
                if report.saved is None
                else AnalyzeSavedResponse.from_saved(report.saved, words)
            ),
        )


class AnalyzeRequestBody(BaseModel):
    """Request body for POST /api/analyze.

    No ``directory`` reads the corpus; otherwise an absolute folder on the server.
    ``save`` names the saved profile, ``apply`` also switches to it, and ``target``
    (project or global) needs one of them.
    """

    directory: str | None = None
    apply: bool = False
    save: str | None = None
    target: ProfileFolder | None = None


class AnalyzeStateResponse(BaseModel):
    """Whether the project was analyzed, hid the analyze tip, and would see the tip now."""

    analyzed: bool
    tip_dismissed: bool
    tip_shows: bool

    @classmethod
    def from_state(cls, state: TipState) -> AnalyzeStateResponse:
        """The tip state as sent over HTTP and MCP."""
        return cls(
            analyzed=state.analyzed, tip_dismissed=state.tip_dismissed, tip_shows=state.tip_shows
        )
