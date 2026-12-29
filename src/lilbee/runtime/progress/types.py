"""Event type enums and Pydantic models for the progress protocol."""

from enum import StrEnum

from pydantic import BaseModel, Field, computed_field

from lilbee.core.config.enums import OcrMode


class EventType(StrEnum):
    """Progress event types emitted during sync/ingest.

    No value may repeat one in :class:`SseEvent`. The HTTP layer writes a
    progress event's value straight into the SSE ``event:`` field, so a shared
    value reaches a client as one event name carrying two payload shapes.
    """

    FILE_START = "file_start"
    FILE_DONE = "file_done"
    BATCH_PROGRESS = "batch_progress"
    PLAN_PROGRESS = "plan_progress"
    SYNC_DONE = "sync_done"
    SYNC_WAIT = "sync_wait"
    ENGINE_LOAD = "engine_load"
    EMBED = "embed"
    EXTRACT = "extract"
    OCR_START = "ocr_start"
    CRAWL_START = "crawl_start"
    CRAWL_PAGE = "crawl_page"
    CRAWL_PAGE_FAILED = "crawl_page_failed"
    CRAWL_DONE = "crawl_done"
    SETUP_START = "setup_start"
    SETUP_PROGRESS = "setup_progress"
    SETUP_DONE = "setup_done"
    WIKI_PHASE = "wiki_phase"
    WIKI_PAGE = "wiki_page"
    ANALYZE = "analyze"
    CONCEPT_PROGRESS = "concept_progress"
    LIBRARY_UPGRADE = "library_upgrade"


class SseEvent(StrEnum):
    """SSE event names used in the HTTP streaming protocol.

    ``DONE`` is terminal and a stream emits it at most once.
    """

    TOKEN = "token"  # noqa: S105 -- SSE event name, not a credential
    REASONING = "reasoning"
    SOURCES = "sources"
    RETRIEVAL_QUERY = "retrieval_query"
    SEARCH_DEGRADED = "search_degraded"
    ERROR = "error"
    DONE = "done"
    PROGRESS = "progress"
    HEARTBEAT = "heartbeat"
    ALREADY_INGESTING = "already_ingesting"
    WARMING = "warming"
    WARM = "warm"
    COMPACTING = "compacting"
    COMPACTION = "compaction"
    MEMORY_EXTRACTED = "memory_extracted"
    GPU_STATS = "gpu_stats"
    RETRY = "retry"


class SseErrorCode(StrEnum):
    """Stable ``code`` values on SSE error events for clients to branch on."""

    MODEL_TOO_LARGE = "model_too_large"
    MODEL_NOT_INSTALLED = "model_not_installed"
    INDEX_EMBEDDER_MISMATCH = "index_embedder_mismatch"
    EMBEDDING_MISMATCH = "embedding_mismatch"
    ENGINE_INSTALL_REFUSED = "engine_install_refused"
    NOTES_NOT_SAVED = "notes_not_saved"
    """Sent after done: the answer stands, but the session did not save the chat notes."""


class FileStartEvent(BaseModel):
    """Emitted when a file begins ingestion."""

    file: str
    total_files: int
    current_file: int


class PlanProgressEvent(BaseModel):
    """Emitted at intervals while the plan pass examines the corpus."""

    examined: int
    total: int


class FileStatus(StrEnum):
    """How one file's ingestion ended, as FileDoneEvent.status reports it."""

    OK = "ok"
    PARTIAL = "partial"
    SKIPPED = "skipped"
    ERROR = "error"


class FileDoneEvent(BaseModel):
    """Emitted when a file finishes ingestion (success, partly read, skipped or error)."""

    file: str
    status: FileStatus
    chunks: int


class BatchStatus(StrEnum):
    """Status values for BatchProgressEvent.status."""

    INGESTED = "ingested"
    PARTIAL = "partial"
    SKIPPED = "skipped"
    FAILED = "failed"
    RASTERIZING = "rasterizing"


class BatchProgressEvent(BaseModel):
    """Emitted after each file completes during batch ingestion."""

    file: str
    status: BatchStatus
    current: int
    total: int


class OcrBackendUsed(StrEnum):
    """The OCR backend an extraction ran with: none (OCR off), Tesseract, or the vision model."""

    NONE = "none"
    TESSERACT = "tesseract"
    VISION = "vision"

    @classmethod
    def chosen(cls, ocr: OcrMode, vision_model: str) -> "OcrBackendUsed":
        """The backend a configuration picks: none when OCR is off, else vision or Tesseract."""
        if ocr is OcrMode.OFF:
            return cls.NONE
        return cls.VISION if vision_model else cls.TESSERACT


_EXTRACT_STEP_NAMES: dict[OcrBackendUsed, str] = {
    OcrBackendUsed.NONE: "Extracted",
    OcrBackendUsed.TESSERACT: "Tesseract OCR",
    OcrBackendUsed.VISION: "Vision OCR",
}


class ExtractEvent(BaseModel):
    """Emitted with page-level extraction progress.

    OCR on a PDF or image fires one event per page as xberg finishes it, with
    ``page`` the distinct pages xberg has OCR'd so far and ``total_pages`` the
    total xberg reports for the file. An archive's members fire none. Extraction
    then fires once per file with ``page == total_pages`` so subscribers see
    "extracted N pages" before the embed phase ticks. ``ocr_backend`` is the OCR
    backend that produced the pages, or ``none`` when no page was OCR'd.
    """

    file: str
    page: int
    total_pages: int
    ocr_backend: OcrBackendUsed

    @property
    def step(self) -> str:
        """The step that produced these pages, as a progress line names it."""
        return _EXTRACT_STEP_NAMES[self.ocr_backend]


class OcrStartEvent(BaseModel):
    """Emitted once when Tesseract starts OCR on a file, before its first page completes.

    ``total_pages`` is the file's page count, read before extraction.
    """

    file: str
    total_pages: int

    @property
    def status_text(self) -> str:
        """The progress line for this event, naming the file's page count."""
        return f"Tesseract OCR on {self.file} ({self.total_pages} pages in the file)"


class EmbedEvent(BaseModel):
    """Emitted per batch during embedding."""

    file: str
    chunk: int
    total_chunks: int


class CrawlStartEvent(BaseModel):
    """Emitted when a crawl operation begins."""

    url: str
    depth: int


# Sentinel used in CrawlPageEvent.total when the crawl's final page count is
# not yet known (BFS streaming, page N emitted before N+1 is discovered).
# Consumers (plugin, TUI, CLI) treat total <= 0 as indeterminate progress.
CRAWL_TOTAL_UNKNOWN = -1


class CrawlPageEvent(BaseModel):
    """Emitted per page during crawling."""

    url: str
    current: int
    total: int


class CrawlPageFailedEvent(BaseModel):
    """Emitted when a crawled page yields nothing to save, with the reason why."""

    url: str
    reason: str
    client_reason: str | None = Field(default=None, exclude=True)

    @property
    def shown_reason(self) -> str:
        """The reason as a client gets it."""
        return self.reason if self.client_reason is None else self.client_reason


class CrawlDoneEvent(BaseModel):
    """Emitted when a crawl operation completes."""

    pages_crawled: int
    files_written: int


class SyncDoneEvent(BaseModel):
    """Emitted when the sync operation completes."""

    added: int
    updated: int
    removed: int
    failed: int
    skipped: int = 0
    relocated: int = 0
    partial: int = 0


class SyncWaitEvent(BaseModel):
    """Emitted once when a sync starts to wait for another sync on the same library.

    *holder* and *pid* name the running sync; both are None when it cannot be read.
    """

    message: str
    holder: str | None = None
    pid: int | None = None


# A wait for the embedding engine that lasts longer than this is announced.
ENGINE_LOAD_NOTICE_S = 5.0
ENGINE_LOAD_MESSAGE = (
    "Loading the embedding model. This can take several minutes on a slow computer."
)
CHAT_LOAD_MESSAGE = "Loading the chat model. This can take several minutes on a slow computer."
ANY_ENGINE_LOAD_MESSAGE = (
    "An engine is still loading. This can take several minutes on a slow computer."
)


class EngineLoadEvent(BaseModel):
    """Emitted when a sync starts to wait for the embedding engine to load."""

    message: str


class SetupStartEvent(BaseModel):
    """Emitted when a setup/bootstrap operation begins."""

    component: str
    size_estimate_bytes: int | None = None


class SetupProgressEvent(BaseModel):
    """Emitted periodically during a setup/bootstrap operation."""

    component: str
    downloaded_bytes: int
    total_bytes: int | None = None
    detail: str = ""


class SetupDoneEvent(BaseModel):
    """Emitted when a setup/bootstrap operation completes."""

    component: str
    success: bool
    error: str | None = None
    client_error: str | None = Field(default=None, exclude=True)


class WikiPhase(StrEnum):
    """Stage of a wiki build or synthesis run."""

    EXTRACT = "extract"
    GENERATE = "generate"
    INDEX = "index"


class WikiPhaseEvent(BaseModel):
    """Emitted when a wiki run enters a new phase.

    ``total`` is the number of units the phase will process (sources for a
    build, clusters for synthesis), 0 where the phase has no unit count.
    """

    phase: WikiPhase
    total: int = 0


class WikiPageEvent(BaseModel):
    """Emitted after each source (build) or cluster (synthesis) is written."""

    label: str
    pages: int
    current: int
    total: int


class AnalyzeEvent(BaseModel):
    """Emitted after each batch of files corpus analysis reads."""

    done: int
    total: int
    file: str


class ConceptEvent(BaseModel):
    """Emitted as the concept graph backfill builds concept rows for the sources that lack them.

    ``done`` of ``total`` counts the sources built so far. The first event has ``done`` 0,
    so a client sees the phase start before the first batch ends.
    """

    done: int
    total: int

    @property
    def status_text(self) -> str:
        """The progress line for this event, naming the sources built."""
        return f"Building the concept graph: {self.done} of {self.total} sources"


class UpgradePhase(StrEnum):
    """Stage of a first open that upgrades the library's format."""

    WAITING = "waiting"
    TABLE = "table"
    DONE = "done"
    FAILED = "failed"


class TableWork(StrEnum):
    """What an upgrade does to the table in progress. The values are stable for clients."""

    UPDATING = "updating"
    CHECKING = "checking"
    ADDING_IDS = "adding_ids"


class UpgradeTable(StrEnum):
    """The table an upgrade works on. The values are stable for clients."""

    SOURCES = "sources"
    CHUNKS = "chunks"
    PAGE_TEXTS = "page_texts"
    CHUNK_CONCEPTS = "chunk_concepts"
    ENTITIES = "entities"
    CITATIONS = "citations"
    WIKI_MENTIONS = "wiki_mentions"


_WORK_WORDS: dict[TableWork, str] = {
    TableWork.UPDATING: "updating",
    TableWork.CHECKING: "checking",
    TableWork.ADDING_IDS: "adding ids to",
}
_TABLE_WORDS: dict[UpgradeTable, str] = {
    UpgradeTable.SOURCES: "source list",
    UpgradeTable.CHUNKS: "search chunks",
    UpgradeTable.PAGE_TEXTS: "page text",
    UpgradeTable.CHUNK_CONCEPTS: "concept links",
    UpgradeTable.ENTITIES: "entities",
    UpgradeTable.CITATIONS: "citations",
    UpgradeTable.WIKI_MENTIONS: "wiki mentions",
}


UPGRADE_HEADLINE = (
    "Upgrading your library (one time). "
    "Large libraries take about a minute; nothing is re-embedded."
)

_UPGRADE_START_TEXT = "Upgrading the library · {seconds} s"
_UPGRADE_TEXT: dict[UpgradePhase, str] = {
    UpgradePhase.WAITING: (
        "Waiting for another lilbee process to finish with the library · {seconds} s"
    ),
    UpgradePhase.TABLE: (
        "Tables done: {tables_done} of {tables_total} · {work} {table} · {seconds} s"
    ),
    UpgradePhase.DONE: "Library upgrade finished in {elapsed_s:.1f} s.",
    UpgradePhase.FAILED: "Library upgrade stopped after {elapsed_s:.1f} s.",
}
_RUNNING_PHASES = frozenset({UpgradePhase.WAITING, UpgradePhase.TABLE})


class LibraryUpgradeEvent(BaseModel):
    """Emitted while an open upgrades the library: the wait, each table, then the end.

    ``tables_done`` of ``tables_total`` counts finished tables, so it only rises;
    ``work``, ``table`` and ``rows`` say what is done to the one in progress, as stable
    machine values; ``text`` is the display line for them. ``elapsed_s`` is the time
    since the upgrade began, wait included. A table event that names no table says the
    upgrade runs a step that reports no table.
    """

    phase: UpgradePhase
    work: TableWork | None = None
    table: UpgradeTable | None = None
    rows: int = 0
    tables_done: int = 0
    tables_total: int = 0
    elapsed_s: float = 0.0

    @property
    def running(self) -> bool:
        """Whether the upgrade is still going, so its time keeps rising."""
        return self.phase in _RUNNING_PHASES

    def line_at(self, elapsed_s: float) -> str:
        """The line every surface shows for this event, *elapsed_s* into the upgrade."""
        if self.phase is UpgradePhase.TABLE and self.table is None:
            return _UPGRADE_START_TEXT.format(seconds=int(elapsed_s))
        return _UPGRADE_TEXT[self.phase].format(
            tables_done=self.tables_done,
            tables_total=self.tables_total,
            work="" if self.work is None else _WORK_WORDS[self.work],
            table="" if self.table is None else _TABLE_WORDS[self.table],
            seconds=int(elapsed_s),
            elapsed_s=elapsed_s,
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def text(self) -> str:
        """The line every surface shows for this event, at the time it was emitted."""
        return self.line_at(self.elapsed_s)
