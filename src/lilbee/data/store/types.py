"""Public dataclasses, TypedDicts, enums, and constants for the store package."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from typing import Final, NamedTuple, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, SkipValidation, field_validator

from lilbee.core.client_text import ClientFacing
from lilbee.core.remedy import Step, remedy

# How often readers re-check the manifest for new versions from other processes.
# Zero means strong consistency (every read checks); higher values reduce disk I/O
# on slow media (HDD) at the cost of serving slightly stale data.
READ_CONSISTENCY_INTERVAL = timedelta(seconds=5)


@dataclass
class ConceptRecords:
    """Rows for the three concept tables, built from one or more files' chunks."""

    nodes: list[dict]
    edges: list[dict]
    chunk_concepts: list[dict]

    @classmethod
    def merged(cls, batches: list[ConceptRecords]) -> ConceptRecords:
        """Concatenate several record sets into one batched write unit."""
        return cls(
            nodes=[row for batch in batches for row in batch.nodes],
            edges=[row for batch in batches for row in batch.edges],
            chunk_concepts=[row for batch in batches for row in batch.chunk_concepts],
        )


class SourceType(StrEnum):
    """Values for the ``_sources.source_type`` column.

    ``DOCUMENT`` mirrors a file under ``documents/`` and is managed by the
    file-driven sync. ``IMPORTED`` is detached: it came from ``lilbee import``
    and has no backing file, so sync must not treat it as a missing document.
    ``WIKI`` is an indexed wiki page; no listing shows it.
    """

    DOCUMENT = "document"
    IMPORTED = "imported"
    WIKI = "wiki"


class HeldOut(StrEnum):
    """Why a ``_sources`` row records that its path is not indexed at its content.

    ``REMOVED``: the user removed it; the row also keeps the path a citation names.
    ``FAILED``: ingestion produced nothing at that content; a row that holds a
    document keeps it listed.
    ``RETRY``: the model engine or the index write failed on it; the next sync
    tries it again, and a row that holds a document keeps it listed.
    """

    FAILED = "failed"
    REMOVED = "removed"
    RETRY = "retry"


# The records whose row keeps the document it holds, and that count as a failed ingest.
INGEST_FAILURES = frozenset({HeldOut.FAILED, HeldOut.RETRY})


class HeldRecord(NamedTuple):
    """Why a sync holds a path out, the content hash and the settings it holds it out at."""

    kind: HeldOut
    file_hash: str
    reason: str
    inputs: str = ""
    client_reason: str = ""


# The reason a removal records, shown with the held-out file.
REMOVED_REASON = "removed via remove (add the source again to restore)"


class SourceMeta(NamedTuple):
    """Document-level metadata captured at extraction time.

    ``title`` is always derivable (extraction metadata or the cleaned filename
    stem); ``authors`` and ``created_at`` are only present when the extractor
    reports them. Empty strings persist as NULL so old and new rows read alike.
    """

    title: str = ""
    authors: str = ""
    created_at: str = ""


class PageFailureKind(StrEnum):
    """The kind of failure a failed page records, in lilbee's words."""

    # The parser lists a page only when its OCR failed.
    OCR = "OCR failed"


@dataclass(frozen=True)
class FailedPage:
    """One page whose OCR failed; ``recovered`` when the page still has other content.

    ``error`` names the kind of failure. The parser's own text goes to the debug log
    where the page is extracted and never into this record.
    """

    page: int
    error: PageFailureKind
    recovered: bool

    @classmethod
    def ocr(cls, page: int, *, recovered: bool) -> FailedPage:
        """A page whose OCR failed."""
        return cls(page=page, error=PageFailureKind.OCR, recovered=recovered)


class FailedPageRow(TypedDict):
    """A ``FailedPage`` as the ``_sources`` table stores it."""

    page: int
    error: str
    recovered: bool


class ChunkWrite(NamedTuple):
    """One document's chunks plus its source-table update, for a batched write.

    ``Store.write_chunks_batch`` folds many of these into a single locked
    transaction so bulk ingest doesn't pay a write-lock acquisition per document.
    ``page_texts`` rows land in the same transaction, after the cleanup delete
    and before the source row. ``source_type`` lets the detached import path
    reuse the same atomic write while still tagging its rows ``IMPORTED``.
    """

    source: str
    file_hash: str
    records: list[dict]
    needs_cleanup: bool
    stat: SourceStat | None = None
    page_texts: list[dict] | None = None
    source_type: SourceType = SourceType.DOCUMENT
    meta: SourceMeta | None = None
    # The pages whose OCR failed; empty when every page was read.
    ocr_page_failures: list[FailedPage] | None = None


class ChunkType(StrEnum):
    """Values for the ``chunk_type`` column.

    Documents ingest as ``RAW``, extracted tables as ``TABLE`` (when table
    extraction is on), the text of figures as ``FIGURE`` (when figure captions
    are on), and wiki pages written by the wiki producer as ``WIKI``. Callers
    filter with ``Store.search(chunk_type=...)``; a ``RAW`` filter also covers
    table and figure chunks, since all three are document content.
    """

    RAW = "raw"
    TABLE = "table"
    FIGURE = "figure"
    WIKI = "wiki"


def source_type_of(chunk_type: str) -> SourceType:
    """The type of the source a chunk of *chunk_type* is of: a wiki page, else a document."""
    return SourceType.WIKI if chunk_type == ChunkType.WIKI else SourceType.DOCUMENT


# ``schema_version`` is an integer for forward-compat. Bump only if we ever need to
# add or rename a meta column without forcing every store to drop_all.
# 2: nomic-embed document prefixes are stamped at ingest (see
# lilbee.retrieval.embedding_profiles doc_prefix_since).
# 3: every table keys a source by ``source_id``; ``_sources`` alone holds its path.
# 4: the meta row holds canary vectors (see lilbee.data.store.canary).
# 5: the meta row holds the chunk settings the library's chunks were cut with.
KEYED_SCHEMA_VERSION = 3
META_SCHEMA_VERSION = 5


class EntitySchemaState(TypedDict):
    """Single-row state of the induced entity schema.

    ``applied`` records whether a full extraction pass completed under this
    schema; an interrupted pass leaves it False so the next sync redoes the
    (idempotent) pass. ``source_count`` is how many documents the index held
    when the schema was induced, which is what the next sync compares against
    to decide the corpus has drifted far enough to re-induce.
    """

    schema_json: str
    applied: bool
    source_count: int
    updated_at: str


class SearchScope(StrEnum):
    """What the user wants to search over.

    Values are used as-is on CLI flags, MCP params, and HTTP query strings.
    ``BOTH`` resolves to a ``None`` ``chunk_type`` (no filter); the two
    others map 1:1 to the chunks-table values.
    """

    RAW = ChunkType.RAW
    WIKI = ChunkType.WIKI
    BOTH = "both"


def scope_to_chunk_type(scope: SearchScope | str | None) -> ChunkType | None:
    """Translate a user-facing scope into a ``Store.search`` ``chunk_type`` arg.

    ``None``/``"both"`` → no filter. ``"raw"`` / ``"wiki"`` → the matching
    ``ChunkType``. Raises ``ValueError`` on any other string.
    """
    if scope is None:
        return None
    normalized = SearchScope(scope)
    if normalized is SearchScope.BOTH:
        return None
    return ChunkType(normalized.value)


class SearchChunk(BaseModel):
    """A search result from LanceDB.
    Every store search path sets ``score``: canonical [0, 1] relevance,
    higher = better. Ranking, filtering, and selection compare only this
    field; the arm-specific fields below it are provenance.
    Vector-arm rows carry ``distance``; FTS-arm rows carry ``bm25_score``;
    reranked rows additionally carry ``rerank_score`` (higher = better).
    Memory pseudo-rows carry ``memory_id`` and a ``memory:<id>`` source.
    """

    model_config = ConfigDict(populate_by_name=True)

    source: str
    content_type: str
    chunk_type: ChunkType = ChunkType.RAW

    @field_validator("chunk_type", mode="before")
    @classmethod
    def _coerce_none_chunk_type(cls, v: str | None) -> str:
        """LanceDB rows from before the chunk_type column was added return None."""
        return v if v is not None else ChunkType.RAW

    # Document title at ingest time; None on rows written before the column
    # existed (or by writers that carry no title, e.g. wiki pages).
    title: str | None = None

    page_start: int
    page_end: int
    line_start: int
    line_end: int
    chunk: str
    chunk_index: int
    vector: list[float] = Field(repr=False)
    distance: float | None = Field(None, alias="_distance")
    # Legacy ``_relevance_score`` passthrough. No store path populates it and
    # no ranking code reads it; it survives only as a display-compatible field
    # for rows produced by external LanceDB rerankers.
    relevance_score: float | None = Field(None, validation_alias="_relevance_score")
    # FTS/BM25-only rows carry a raw, unbounded ``_score``. It lives in its own
    # field so it never contaminates the canonical ``score``; the
    # confidence-based expansion-skip reads it (squashed to [0, 1]), and the
    # relevance filter treats its presence as lexical support.
    bm25_score: float | None = Field(None, validation_alias="_score")
    rerank_score: float | None = None
    # Canonical relevance in [0, 1], set by the store on every search path:
    # normalized reciprocal-rank fusion on the hybrid path, clamped cosine
    # similarity on vector-only, list-normalized BM25 on FTS-only probes.
    score: float | None = None
    # Set only on memory pseudo-rows built from a recalled MemoryRow (never by
    # the store): the memory id, so consumers can tell a memory source apart
    # from a retrieved passage and link it back to /api/memories.
    memory_id: str | None = None

    @property
    def source_type(self) -> SourceType:
        """The type of the source this chunk is read from."""
        return source_type_of(self.chunk_type)


class SourceRecord(TypedDict):
    """A tracked source document record.

    The stat columns are absent on rows read from stores created before they
    existed; ``source_stat`` is the accessor that folds absence and the
    ``SOURCE_STAT_UNKNOWN`` sentinel into ``None``.
    """

    filename: str
    file_hash: str
    ingested_at: str
    chunk_count: int
    source_type: str
    size_bytes: NotRequired[int]
    mtime_ns: NotRequired[int]
    stat_captured_ns: NotRequired[int]
    # Extraction-time document metadata; absent or None on rows written
    # before the columns existed, and None when the extractor reported none.
    title: NotRequired[str | None]
    authors: NotRequired[str | None]
    created_at: NotRequired[str | None]
    # The pages whose OCR failed, read through ``failed_pages``; absent or None
    # when every page was read.
    ocr_page_failures: NotRequired[list[FailedPageRow] | None]
    # Whether ``ocr_page_failures`` holds a page; an index serves the status query.
    partly_read: NotRequired[bool]


class SourceHead(TypedDict):
    """The columns of a tracked source that a listing shows."""

    filename: str
    file_hash: str
    chunk_count: int
    ingested_at: str


@dataclass(frozen=True)
class SourceSummary:
    """Totals over the tracked sources and the most recently ingested few."""

    document_count: int
    total_chunks: int
    kinds: dict[str, int]
    newest: list[SourceHead]
    partly_read: int = 0
    """How many of the sources have a page whose OCR failed."""


FAILED_PAGES_COLUMN: Final = "ocr_page_failures"
"""The ``_sources`` column of the pages whose OCR failed."""

PARTLY_READ_COLUMN: Final = "partly_read"
"""The ``_sources`` column that says whether a row has a page whose OCR failed."""

DOCUMENTS_PAGE_DEFAULT = 50
"""Rows in one page of the document listing when the caller names no limit."""

DOCUMENTS_PAGE_MAX = 1000
"""The most rows one page of the document listing may hold."""


# Sentinel for the stat columns on rows written before they existed (or for
# detached imports with no backing file). Planning treats it as "unknown: re-hash".
SOURCE_STAT_UNKNOWN = -1


class SourceStat(NamedTuple):
    """File size and mtime captured when a source was hashed, plus the capture time.

    ``captured_ns`` is the wall-clock time the stat was taken; the sync planner
    hashes a file whose mtime is not strictly older than it (racily clean).
    """

    size_bytes: int
    mtime_ns: int
    captured_ns: int = SOURCE_STAT_UNKNOWN


def failed_pages(record: SourceRecord) -> list[FailedPage]:
    """The pages of *record* whose OCR failed; empty when the column is absent or NULL."""
    return [failed_page_from_row(row) for row in record.get(FAILED_PAGES_COLUMN) or []]


def failed_page_from_row(row: FailedPageRow) -> FailedPage:
    """The failed page a stored row records.

    The stored error is not read: the parser lists a page only when its OCR failed, so
    every row gives the one kind lilbee has. A row written by an older lilbee holds the
    parser's text there, and that text is never shown.
    """
    return FailedPage.ocr(row["page"], recovered=row["recovered"])


def source_stat(record: SourceRecord) -> SourceStat | None:
    """Stored stat for a source row, or None when unknown.

    The stat columns are nullable ``int64``, so a row can carry an explicit
    ``None`` (an import, or a write before the columns existed) as well as a
    missing key or the ``SOURCE_STAT_UNKNOWN`` sentinel. All three mean "no
    usable stat": return None so the caller re-hashes instead of crashing on
    ``int(None)``.
    """
    size = record.get("size_bytes")
    mtime = record.get("mtime_ns")
    captured = record.get("stat_captured_ns")
    if size is None or mtime is None or size == SOURCE_STAT_UNKNOWN or mtime == SOURCE_STAT_UNKNOWN:
        return None
    captured_ns = SOURCE_STAT_UNKNOWN if captured is None else int(captured)
    return SourceStat(int(size), int(mtime), captured_ns)


class SourceStatBackfill(NamedTuple):
    """An already-tracked source row paired with its freshly verified stat."""

    record: SourceRecord
    stat: SourceStat


class SourceMove(NamedTuple):
    """A file under a new name, and the absent sources of its content it can take the rows of."""

    candidates: tuple[str, ...]
    new: str
    stat: SourceStat | None


class SourceRelocation(NamedTuple):
    """One hold of a re-key: the old name each new name took, and how many moves it settled."""

    taken: dict[str, str]
    settled: int


class SourcesCheckpoint(NamedTuple):
    """A point in the life of the source table.

    Every source row stamped before ``time`` is committed, and every later
    commit moves the table off ``version``, which is None with no table.
    """

    time: str
    version: int | None


class PageTextRecord(TypedDict):
    """One row of the per-page text dataset, matching ``_page_texts``.

    The export dataset additionally carries the source's extraction metadata
    (denormalized onto every page row) so an export/import cycle preserves it;
    these are absent on rows read from the ``_page_texts`` table and on datasets
    exported before the columns existed.
    """

    source: str
    page: int
    text: str
    content_type: str
    title: NotRequired[str | None]
    authors: NotRequired[str | None]
    created_at: NotRequired[str | None]


class CitationRecord(TypedDict):
    """A citation of a source location; an absent source_type cites a document."""

    wiki_source: str
    wiki_chunk_index: int
    citation_key: str
    claim_type: str
    source_filename: str
    source_hash: str
    page_start: int
    page_end: int
    line_start: int
    line_end: int
    excerpt: str
    created_at: str
    source_type: NotRequired[SourceType]


class MemoryKind(StrEnum):
    """Whether a memory is an always-injected preference or a similarity-recalled fact."""

    PREFERENCE = "preference"
    FACT = "fact"


class MemorySource(StrEnum):
    """Provenance of a memory: user-typed, LLM-extracted, or agent-written."""

    MANUAL = "manual"
    EXTRACTED = "extracted"
    AGENT = "agent"


# Memory owner namespaces. ``"local"`` is the single human (TUI/CLI/REST); agents own
# ``"agent:<id>"`` namespaces. The prefix lives only here so it is never hand-spliced.
LOCAL_OWNER = "local"
AGENT_OWNER_PREFIX = "agent:"
# Parts the readable start of an agent's owner from the digest of its exact id.
OWNER_DIGEST_MARK = "#"
_OWNER_DIGEST_CHARS = 12
# The one owner of the agents that give no id.
ANONYMOUS_OWNER = f"{AGENT_OWNER_PREFIX}{OWNER_DIGEST_MARK}anonymous"
# The ids a slug names in full: ASCII words with one separator between two of them.
_PLAIN_AGENT_ID = re.compile(r"[A-Za-z0-9]+(?:[ ._-][A-Za-z0-9]+)*")
# The slug of an id with no ASCII letter and no digit.
_NO_SLUG = "generic"

# Memory pseudo-source values on SearchChunk: ``"memory:<id>"`` with a
# ``"memory"`` content type. Built by retrieval, never stored in the chunks
# table, so recalled facts show in sources without a backing document.
MEMORY_SOURCE_PREFIX = "memory:"
MEMORY_CONTENT_TYPE = "memory"


def agent_owner(agent_id: str) -> str:
    """Owner string for an agent identity (``"Open Code"`` -> ``"agent:open-code"``).

    An id that a slug does not name in full also carries a digest of the exact id.
    """
    if not agent_id:
        return ANONYMOUS_OWNER
    slug = re.sub(r"[^a-z0-9]+", "-", agent_id.lower()).strip("-") or _NO_SLUG
    owner = f"{AGENT_OWNER_PREFIX}{slug}"
    if _PLAIN_AGENT_ID.fullmatch(agent_id):
        return owner
    digest = hashlib.sha256(agent_id.encode("utf-8", "surrogatepass")).hexdigest()
    return f"{owner}{OWNER_DIGEST_MARK}{digest[:_OWNER_DIGEST_CHARS]}"


def agent_name(owner: str) -> str:
    """The name in an agent's owner; empty for the agents that gave no id."""
    return owner.removeprefix(AGENT_OWNER_PREFIX).partition(OWNER_DIGEST_MARK)[0]


def is_agent_owner(owner: str) -> bool:
    """True when *owner* is an agent namespace rather than the local human."""
    return owner.startswith(AGENT_OWNER_PREFIX)


def memory_source(memory_id: str) -> str:
    """Source value for a recalled memory (``"abc"`` -> ``"memory:abc"``)."""
    return f"{MEMORY_SOURCE_PREFIX}{memory_id}"


def is_memory_source(source: str) -> bool:
    """True when *source* names a recalled memory rather than a document."""
    return source.startswith(MEMORY_SOURCE_PREFIX)


class MemoryRow(BaseModel):
    """A long-term memory entry in the per-library ``_memories`` table.

    Built from a LanceDB row via ``MemoryRow(**row)`` (which coerces the ``kind``
    and ``source`` strings to enums) and written back via ``model_dump(mode="json")``.
    Extra keys like a search ``_distance`` are ignored on construction.
    ``owner_exact`` is None on a row whose owner more than one agent id can share.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    owner: str
    shared: bool
    kind: MemoryKind
    source: MemorySource
    text: str
    vector: list[float] = Field(repr=False)
    created_at: str
    updated_at: str
    owner_exact: bool | None = None


class StoreMeta(TypedDict):
    """Single-row store metadata recording the embedding model used to build the store.

    Compatibility is checked before every read and write. When ``cfg.embedding_model``
    or ``cfg.embedding_dim`` drifts from the persisted row, the store refuses to serve
    until ``lilbee rebuild`` (CLI) or ``POST /api/sync {"force_rebuild": true}`` (HTTP)
    rewrites the chunks under the new model.

    ``updated_at`` is an ISO 8601 UTC timestamp produced by ``datetime.isoformat()``;
    kept as ``str`` to match the LanceDB ``utf8`` schema column.
    """

    embedding_model: str
    embedding_dim: int
    schema_version: int
    updated_at: str


class IndexMismatch(BaseModel):
    """The embedder drift between a persisted index and the configured model.

    ``adoptable`` is true when the dimensions agree, so switching the embedding
    model back to ``persisted_model`` makes the index searchable without a rebuild.
    """

    persisted_model: str
    persisted_dim: int
    current_model: str
    current_dim: int
    adoptable: bool
    message: SkipValidation[str]


class EmbeddingModelMismatchError(ClientFacing, RuntimeError):
    """Raised when stored vectors were built with a different embedder than ``cfg``.

    Carries the persisted and configured refs and dims so each surface renders its
    own recovery affordance (TUI prompt, CLI command, REST body) from the facts.
    """

    def __init__(
        self,
        *,
        persisted_model: str,
        persisted_dim: int,
        current_model: str,
        current_dim: int,
    ) -> None:
        self.persisted_model = persisted_model
        self.persisted_dim = persisted_dim
        self.current_model = current_model
        self.current_dim = current_dim
        super().__init__(self._build_message())

    @property
    def dims_match(self) -> bool:
        """True when the index is adoptable by switching embedder alone (same dim)."""
        return self.persisted_dim == self.current_dim

    def describe(self) -> IndexMismatch:
        """The drift as a serializable record for sync results and status payloads."""
        return IndexMismatch(
            persisted_model=self.persisted_model,
            persisted_dim=self.persisted_dim,
            current_model=self.current_model,
            current_dim=self.current_dim,
            adoptable=self.dims_match,
            message=str(self),
        )

    def _build_message(self) -> str:
        if self.dims_match:
            return (
                f"This index was built with embedding model '{self.persisted_model}', "
                f"but lilbee is configured to use '{self.current_model}'. Configure lilbee "
                f"to use '{self.persisted_model}' to search this index, or run "
                + remedy(Step.REBUILD, "`lilbee rebuild`")
                + f" to rebuild it under '{self.current_model}'."
            )
        return (
            f"This index was built with embedding model '{self.persisted_model}' "
            f"(dim {self.persisted_dim}), which differs from the current "
            f"'{self.current_model}' (dim {self.current_dim}). The dimensions differ. "
            "Run "
            + remedy(Step.REBUILD, "`lilbee rebuild`")
            + f" to rebuild the index under '{self.current_model}'."
        )


class EmbeddingEngineChangedError(EmbeddingModelMismatchError):
    """Raised when the configured embedder gives vectors that differ from the stored ones."""

    def __init__(self, *, model: str, dim: int, distance: float, verified: bool) -> None:
        self.distance = distance
        self.verified = verified
        super().__init__(
            persisted_model=model, persisted_dim=dim, current_model=model, current_dim=dim
        )

    @property
    def dims_match(self) -> bool:
        """An engine change is never fixed by switching the embedder name."""
        return False

    def _build_message(self) -> str:
        message = (
            "The embedding engine now gives different vectors than the ones stored in this "
            f"index (distance {self.distance:.3f}), so search and ingest stop. Rebuild the "
            "index with "
            + remedy(Step.REBUILD, "`lilbee rebuild`")
            + ", or switch back to the earlier engine."
        )
        if not self.verified:
            message += (
                " This index has no verified baseline: it was made before this check "
                "existed, so the engine that made it is not known."
            )
        return message


@dataclass
class RemoveResult:
    """Result of a remove: *removed* can also name held-out files and root labels."""

    removed: list[str]
    not_found: list[str]
