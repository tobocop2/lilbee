"""The ``Store`` class: high-level LanceDB read/write API used across lilbee."""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, ExitStack, contextmanager, suppress
from dataclasses import asdict
from datetime import UTC, datetime
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, cast

import pyarrow as pa
import pyarrow.compute as pc

from lilbee.core import settings
from lilbee.core.client_text import for_client
from lilbee.core.config import (
    CHUNK_CONCEPTS_TABLE,
    CHUNKS_TABLE,
    CITATIONS_TABLE,
    CRAWL_PAGES_TABLE,
    ENTITIES_TABLE,
    ENTITY_SCHEMA_TABLE,
    MEMORIES_TABLE,
    META_TABLE,
    PAGE_TEXTS_TABLE,
    SOURCES_TABLE,
    WIKI_MENTIONS_TABLE,
    Config,
)
from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.core.remedy import Step, remedy
from lilbee.core.security import write_private_text
from lilbee.core.structural import is_structural_chunk
from lilbee.core.vectors import Vector
from lilbee.core.web_names import is_web_source
from lilbee.providers.base import ProviderError
from lilbee.retrieval.embedding_profiles import resolve_embedding_profile
from lilbee.runtime.lock import (
    LOCK_TIMEOUT,
    LibraryUnlockableError,
    LockingUnsupportedError,
    LockTimeoutError,
    library_not_writable,
    write_lock,
)
from lilbee.runtime.progress import (
    UPGRADE_HEADLINE,
    DetailedProgressCallback,
    EventType,
    LibraryUpgradeEvent,
    TableWork,
    UpgradePhase,
    UpgradeTable,
    noop_callback,
)

from .canary import CANARY_MAX_DISTANCE, CANARY_TEXTS, CanaryProbe, CanaryState, canary_distance
from .crawl_pages import CrawlPages, import_legacy_crawl_files, legacy_crawl_files
from .draft_keying import key_drafts
from .fusion import adaptive_weight_scale, fuse_arms, normalized_bm25, vector_similarity
from .held_import import legacy_files, read_legacy_records, remove_legacy_files
from .lance_helpers import (
    _CHUNK_COLUMN,
    OWNER_EXACT_COLUMN,
    _chunk_type_predicate,
    _has_fts_index,
    _has_scalar_index,
    _has_vector_index,
    _index_registry,
    _listed_indices,
    _safe_delete_unlocked,
    _scalar_index_dangling,
    _vector_index_dangling,
    ensure_table,
    escape_sql_string,
    has_owner_exact,
    newest_meta_row,
    open_committed,
    owned_predicate,
    prune_old_versions,
    readable_predicate,
    refs_compatible,
    stored_width,
    table_names,
)
from .locations import SourceLocations, root_location, under_sql
from .ranking import mmr_rerank
from .schema import (
    CANARY_VECTORS_COLUMN,
    CHUNK_SETTINGS_COLUMN,
    _citations_schema,
    _entity_schema_state_schema,
    _meta_schema,
    _page_texts_schema,
    _sources_failed_pages_field,
    _sources_schema,
    _wiki_mentions_schema,
)
from .types import (
    FAILED_PAGES_COLUMN,
    INGEST_FAILURES,
    KEYED_SCHEMA_VERSION,
    META_SCHEMA_VERSION,
    PARTLY_READ_COLUMN,
    READ_CONSISTENCY_INTERVAL,
    SOURCE_STAT_UNKNOWN,
    ChunkType,
    ChunkWrite,
    CitationRecord,
    EmbeddingEngineChangedError,
    EmbeddingModelMismatchError,
    EntitySchemaState,
    FailedPage,
    HeldOut,
    HeldRecord,
    MemoryKind,
    MemoryRow,
    PageTextRecord,
    RemoveResult,
    SearchChunk,
    SourceHead,
    SourceMeta,
    SourceMove,
    SourceRecord,
    SourceRelocation,
    SourcesCheckpoint,
    SourceStat,
    SourceStatBackfill,
    SourceSummary,
    SourceType,
    StoreMeta,
    failed_page_from_row,
    is_agent_owner,
    source_type_of,
)

if TYPE_CHECKING:
    from lancedb.db import LanceDBConnection
    from lancedb.expr import Expr
    from lancedb.index import FTS, IndexConfig
    from lancedb.query import FullTextQuery, LanceQueryBuilder, MatchQuery
    from lancedb.table import LanceTable, Table

log = logging.getLogger(__name__)

# Batched ingest flushes contend with long store operations (a search-triggered
# FTS optimize can hold the lock past the interactive 30s), and failing the
# flush replans and re-embeds the whole batch. Give the batch path more
# patience than interactive writes before it gives up.
BATCH_LOCK_TIMEOUT = 120.0
# Lock budget for index builds reached from the read path: a query must not
# stall behind a long ingest, so it skips the build and retries next search.
_READ_LOCK_TIMEOUT = 2.0
# What makes a read-path index build skip rather than fail the query: a busy lock, a file
# system that cannot lock, a folder that cannot be written.
_UPKEEP_SKIPPED = (OSError, LockingUnsupportedError, LibraryUnlockableError)
# What the file system or LanceDB raises for a library that cannot be written now.
_CANNOT_WRITE = (OSError, RuntimeError)
# What a check of the library writes, so that a full disk refuses it.
_WRITE_PROBE_BYTES = 4096
# Small fragments a table gathers before an optimize pays for itself. One batched write adds one
# fragment and two versions, so 10 fragments are the 20 modifications LanceDB advises to clear.
_OPTIMIZE_MIN_SMALL_FRAGMENTS = 10


# Rows an index may miss before an optimize runs; one large write adds a single fragment.
_OPTIMIZE_MIN_UNINDEXED_ROWS = 1000


def _optimize_when_due(table: LanceTable, *, force: bool = False) -> bool:
    """Optimize *table* once it piled up small fragments or unindexed rows, or when *force*."""
    if not force and not _optimize_is_due(table):
        return False
    prune_old_versions(table, keep_version=table.version)
    return True


def _optimize_is_due(table: LanceTable) -> bool:
    """Whether *table* holds enough small fragments, or rows outside an index, to optimize."""
    # The binding returns plain dicts although it types them as dataclasses.
    stats = cast("Mapping[str, Any]", table.stats())
    if stats["fragment_stats"]["num_small_fragments"] >= _OPTIMIZE_MIN_SMALL_FRAGMENTS:
        return True
    behind = (_unindexed_rows(table, index.name) for index in table.list_indices())
    return max(behind, default=0) >= _OPTIMIZE_MIN_UNINDEXED_ROWS


def _drop_unsupported_far_rows(
    results: list[SearchChunk], max_distance: float
) -> list[SearchChunk]:
    """Apply ``max_distance`` to rows whose only signal is the vector arm.

    A row the BM25 arm also matched keeps lexical support regardless of its
    vector distance; dropping it on distance alone would re-bury exactly the
    identifier hits rank fusion exists to preserve.
    """
    if max_distance <= 0:
        return results
    return [
        r
        for r in results
        if r.bm25_score is not None or r.distance is None or r.distance <= max_distance
    ]


_MAX_THRESHOLD = 1.0
_MAX_FILTER_ITERATIONS = 20  # safety cap to prevent runaway loops


def _is_fts_position_overflow(exc: Exception) -> bool:
    """True when *exc* is LanceDB's positional-FTS list-encoding overflow.

    A positional index (built by an intermediate dev commit) raises e.g.
    "Max offset N exceeds length of values M" on optimize(); a positionless
    rebuild is the remediation. Matched on message because LanceDB raises it
    as a generic error type.
    """
    msg = str(exc).lower()
    return "offset" in msg and "exceeds" in msg


def _stable_top(
    table: LanceTable,
    query: LanceQueryBuilder,
    limit: int,
    score: str,
    *,
    ascending: bool = False,
) -> list[dict[str, Any]]:
    """The best *limit* rows of *query*, one set in one order on every call.

    LanceDB returns equal scores in an arbitrary order that changes between calls,
    and its limit cuts them at an arbitrary row. Rank fusion turns that order into
    different scores and so into different results. A tie that crosses the cut is
    widened until it ends, and ties then rank by source and chunk.

    The vector and text columns cost a wide fetch 50 times its time. Widening so
    reads only the score and the ranking key, and whole rows only for the winners.

    A tie past ``_TIE_FETCH_CEILING`` rows keeps the stable order, but the rows
    inside the tie are the ones LanceDB returned.
    """

    def tie_crosses_cut(found: list[dict[str, Any]], width: int) -> bool:
        return (
            len(found) == width
            and width < _TIE_FETCH_CEILING
            and found[limit - 1][score] == found[-1][score]
        )

    def best(found: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sign = 1 if ascending else -1
        ranked = sorted(found, key=lambda r: (sign * r[score], r[_SOURCE_ID], r[_CHUNK_INDEX]))
        return ranked[:limit]

    width = limit + 1
    rows = query.limit(width).to_list()
    if not tie_crosses_cut(rows, width):
        return best(rows)
    query = query.select([_SOURCE_ID, _CHUNK_INDEX, score])
    while tie_crosses_cut(rows, width):
        width = min(width * _TIE_WIDEN_FACTOR, _TIE_FETCH_CEILING)
        rows = query.limit(width).to_list()
    return _whole_rows(table, best(rows), score)


def _whole_rows(table: LanceTable, keys: list[dict[str, Any]], score: str) -> list[dict[str, Any]]:
    """The whole row of each of *keys*, in that order, with its *score*.

    The read is by source and chunk rather than by row id: a row id changes when a
    compaction lands between the fetch of the keys and this read. A row deleted in
    that time drops out.
    """
    if not keys:
        return []
    indexes: dict[str, list[int]] = {}
    for key in keys:
        indexes.setdefault(key[_SOURCE_ID], []).append(key[_CHUNK_INDEX])
    where = " OR ".join(
        f"({_SOURCE_ID} = '{escape_sql_string(source)}'"
        f" AND {_CHUNK_INDEX} IN ({', '.join(map(str, chunks))}))"
        for source, chunks in indexes.items()
    )
    found = {
        (row[_SOURCE_ID], row[_CHUNK_INDEX]): row
        for row in table.search().where(where).limit(None).to_list()
    }
    return [
        {**found[place], score: key[score]}
        for key in keys
        if (place := (key[_SOURCE_ID], key[_CHUNK_INDEX])) in found
    ]


def _match_clause(word: str, column: str, edits: int = 0, prefix: int = 0) -> MatchQuery:
    """A ``MatchQuery`` for *word* on *column*: *edits* allowed, *prefix* first letters exact."""
    from lancedb.query import MatchQuery

    # lancedb's stubs read MatchQuery's kw-only defaults as required.
    return MatchQuery(word, column, fuzziness=edits, prefix_length=prefix)  # type: ignore[call-arg]


def _fts_search(table: Table, query: FullTextQuery) -> LanceQueryBuilder:
    """A keyword search of *table* by *query*."""
    # lancedb's stubs omit FullTextQuery from the fts overload; the call is the documented FTS form.
    return table.search(query, query_type="fts")  # type: ignore[call-overload]


def _mark_fts_config() -> FTS:
    """The FTS settings of the mark index: the mark is one literal token, kept as written."""
    from lancedb.index import FTS

    return FTS(with_position=False, remove_stop_words=False, stem=False, lower_case=False)


def _demoting_marked(query: FullTextQuery) -> FullTextQuery:
    """*query*, with the score of each marked chunk lowered. The table must have a mark index."""
    from lancedb.query import BoostQuery

    mark = _match_clause(_STRUCTURAL_MARK, _STRUCTURE_COLUMN)
    return BoostQuery(query, mark, negative_boost=_STRUCTURAL_PENALTY)


def _match_query(
    table: LanceTable,
    query: FullTextQuery,
    limit: int,
    chunk_type: ChunkType | None,
    *,
    demote: bool,
) -> list[dict[str, Any]]:
    """Stable top rows of one full-text *query* over the chunks table.

    Every full-text path ends here, so a marked chunk is demoted, never dropped, on all of them.
    *demote* is true when the table has its mark index; the store knows that without a listing.
    """
    builder = _fts_search(table, _demoting_marked(query) if demote else query)
    if chunk_type:
        builder = builder.where(_chunk_type_predicate(chunk_type))
    return _stable_top(table, builder, limit, _SCORE_COLUMN)


def _exact_rows(
    table: LanceTable,
    query_text: str,
    limit: int,
    chunk_type: ChunkType | None,
    column: str = _CHUNK_COLUMN,
    *,
    demote: bool = False,
) -> list[dict[str, Any]]:
    """Exact BM25 rows for *query_text* over a single FTS *column*.

    ``MatchQuery`` pins the column and matches plain terms, so an unpinned search
    cannot widen to the title index and a quoted span cannot reach LanceDB as a
    phrase (which the positionless index rejects).
    """
    clause = _match_clause(query_text, column)
    return _match_query(table, clause, limit, chunk_type, demote=demote)


def _fuzzy_edits(word: str) -> int:
    """Edits a fuzzy clause allows for *word*, by its length."""
    for longest, edits in _FUZZY_EDIT_STEPS:
        if len(word) <= longest:
            return edits
    return _FUZZY_MAX_EDITS


def _words_the_index_keeps(words: Iterable[str], fts: FTS) -> list[str]:
    """The *words* the index analyzer keeps: each is found in a scratch index built with *fts*."""
    import lancedb

    candidates = list(words)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch_dir:
        scratch = lancedb.connect(scratch_dir).create_table(
            _SCRATCH_TABLE, pa.table({_SCRATCH_COLUMN: candidates})
        )
        scratch.create_index(_SCRATCH_COLUMN, config=fts)
        return [
            word
            for word in candidates
            if _fts_search(scratch, _match_clause(word, _SCRATCH_COLUMN)).limit(1).to_list()
        ]


def _index_analyzer(table: LanceTable, column: str) -> FTS:
    """The analyzer settings of the FTS index on *column*, as an FTS config."""
    from lancedb.index import FTS

    index = next(idx for idx in table.list_indices() if _has_fts_index([idx], column))
    # The stubs type the details as optional; every FTS index carries them.
    details = cast("dict[str, Any]", index.index_details)
    return FTS(**{key: details[key] for key in _ANALYZER_SETTINGS})


def _fuzzy_rows(
    table: LanceTable,
    query_text: str,
    limit: int,
    chunk_type: ChunkType | None,
    column: str,
    demote: bool,
) -> list[dict[str, Any]]:
    """Rows where every word the index keeps has a near neighbour in *column*."""
    from lancedb.query import BooleanQuery, Occur

    words = list(dict.fromkeys(_WORD_RUN.findall(query_text.lower())))
    kept = _words_the_index_keeps(words, _index_analyzer(table, column)) if words else []
    if not kept:
        return []
    clauses: list[tuple[Occur, FullTextQuery]] = [
        (Occur.MUST, _match_clause(word, column, _fuzzy_edits(word), _FUZZY_PREFIX))
        for word in kept
    ]
    return _match_query(table, BooleanQuery(clauses), limit, chunk_type, demote=demote)


def _lexical_rows(
    table: LanceTable,
    query_text: str,
    limit: int,
    chunk_type: ChunkType | None,
    column: str = _CHUNK_COLUMN,
    *,
    demote: bool = False,
) -> list[dict[str, Any]]:
    """Exact BM25 rows, or a fuzzy match of the same column when the exact query has no row."""
    rows = _exact_rows(table, query_text, limit, chunk_type, column, demote=demote)
    if rows:
        return rows
    return _fuzzy_rows(table, query_text, limit, chunk_type, column, demote)


# Vector ANN index. IVF_PQ compresses vectors so search scales to millions;
# refine_factor re-ranks the PQ candidates against full vectors to recover recall.
# The index type is carried by the lancedb IvfPq config at build time.
_VECTOR_METRIC: Final = "cosine"
# The scalar index kinds lilbee builds on the columns its queries filter by.
ScalarIndexType = Literal["BTREE", "BITMAP"]
_ANN_NPROBES_FLOOR = 20
# Fraction of IVF partitions probed per query. 0.05 was the "fast" end of the
# recall/latency curve and measurably cost recall at scale: on the 8.8M-passage
# MS MARCO index it gave recall@100 of 67%, where probing more partitions
# reached 87% (docs/benchmarks/retrieval-msmarco.md). 0.15 is the "balanced /
# high-recall" range for IVF and recovers most of that gap; refine_factor below
# still re-ranks the survivors against full vectors.
_ANN_NPROBES_PARTITION_FRACTION = 0.15
_ANN_REFINE_FACTOR = 10

# Stat columns of ``_sources``; mirrors the field names in ``schema._sources_schema``
# and ``types.SourceRecord``. Legacy tables that predate these columns are migrated
# in place with the SOURCE_STAT_UNKNOWN sentinel.
_SOURCE_STAT_COLUMNS = ("size_bytes", "mtime_ns", "stat_captured_ns")

# Extraction-metadata columns of ``_sources``; nullable strings, so legacy
# tables migrate in place with NULL (meaning "extractor reported nothing").
_SOURCE_META_COLUMNS = ("title", "authors", "created_at")

# Document-title column of the chunks table; nullable so pre-title rows and
# writers that carry no title (wiki pages) read as NULL.
_TITLE_COLUMN = "title"

# The column that names a source in every table; ``_sources`` alone maps it to a path.
_SOURCE_ID = "source_id"
_CHUNK_INDEX = "chunk_index"
# The columns LanceDB adds to a keyword row and to a vector row.
_SCORE_COLUMN = "_score"
# Edits a fuzzy clause allows by word length, as (longest word, edits). The first letter is exact.
_FUZZY_EDIT_STEPS = ((2, 0), (5, 1))
_FUZZY_MAX_EDITS = 2
_FUZZY_PREFIX = 1
# A query word is a run of letters and digits.
_WORD_RUN = re.compile(r"[^\W_]+")
# The index settings that decide which words an FTS index keeps.
_ANALYZER_SETTINGS = (
    "base_tokenizer",
    "language",
    "max_token_length",
    "lower_case",
    "stem",
    "remove_stop_words",
    "ascii_folding",
    "custom_stop_words",
)
# Structure column of the chunks table: the mark text of a chunk that lists page references
# (contents, index, running header), NULL for any other chunk. Its own full-text index lets a
# query lower the score of a marked chunk. The mark is never a word of any document.
_STRUCTURE_COLUMN = "structure"
_STRUCTURAL_MARK = "structural"
# Score taken from a marked chunk: the mark's own BM25 score times this factor.
_STRUCTURAL_PENALTY = 64.0
# Chunk rows read per batch when marking the rows of a pre-mark table.
_MARK_BACKFILL_BATCH_ROWS = 10_000
# The scratch index that tells which query words the index analyzer keeps.
_SCRATCH_TABLE = "words"
_SCRATCH_COLUMN = "word"
_DISTANCE_COLUMN = "_distance"
# The name of each thread an upgrade adds a table's id column on.
_UPGRADE_THREAD_PREFIX = "library-upgrade"
# The ``_sources`` column that holds a source's path.
_PATH = "path"
# The ``_sources`` column that names why a sync holds a row's path out (``HeldOut``).
_HELD_OUT = "held_out"
# The content hash a sync holds the path out at, the reason shown, and the settings of the hold.
_HELD_HASH = "held_hash"
_HELD_REASON = "held_reason"
_HELD_INPUTS = "held_inputs"
_HELD_CLIENT_REASON = "held_client_reason"
_HELD_COLUMNS = (_HELD_OUT, _HELD_HASH, _HELD_REASON, _HELD_INPUTS, _HELD_CLIENT_REASON)
_HELD_RECORD_COLUMNS = (_HELD_HASH, _HELD_REASON, _HELD_INPUTS, _HELD_CLIENT_REASON)
# A retry is stored as a failure with this in ``held_inputs``: 0.6.90 reads no other kind.
_RETRY_INPUTS = "retry"
_FAILED_PAGES = FAILED_PAGES_COLUMN
_PARTLY_READ = PARTLY_READ_COLUMN

# Tables that hold a source's rows, deleted with the source. The concept
# nodes/edges tables carry no source column (corpus-level aggregates).
_PER_SOURCE_TABLES = (
    CHUNKS_TABLE,
    PAGE_TEXTS_TABLE,
    CHUNK_CONCEPTS_TABLE,
    ENTITIES_TABLE,
    WIKI_MENTIONS_TABLE,
)

# Each table that named a source by its path before ``source_id``, and that column.
_PATH_KEY_COLUMNS = (
    (CHUNKS_TABLE, "source"),
    (PAGE_TEXTS_TABLE, "source"),
    (CHUNK_CONCEPTS_TABLE, "chunk_source"),
    (ENTITIES_TABLE, "source"),
    (CITATIONS_TABLE, "source_filename"),
    (WIKI_MENTIONS_TABLE, "source"),
)
_PATH_KEY_BY_TABLE = dict(_PATH_KEY_COLUMNS)
# The tables an upgrade visits, in its order: ``_sources`` first.
_UPGRADE_ORDER = (SOURCES_TABLE, *_PATH_KEY_BY_TABLE)
# The machine name an upgrade reports each table by.
_UPGRADE_TABLES = {
    SOURCES_TABLE: UpgradeTable.SOURCES,
    CHUNKS_TABLE: UpgradeTable.CHUNKS,
    PAGE_TEXTS_TABLE: UpgradeTable.PAGE_TEXTS,
    CHUNK_CONCEPTS_TABLE: UpgradeTable.CHUNK_CONCEPTS,
    ENTITIES_TABLE: UpgradeTable.ENTITIES,
    CITATIONS_TABLE: UpgradeTable.CITATIONS,
    WIKI_MENTIONS_TABLE: UpgradeTable.WIKI_MENTIONS,
}
# The path column of ``_sources`` before it was renamed.
_OLD_PATH = "filename"
# The ``_meta`` rows an upgrade has yet to stamp; a store stamped 1 keeps 1.
_UNSTAMPED = f"schema_version >= 2 AND schema_version < {KEYED_SCHEMA_VERSION}"

# The type column of ``_sources``, and of the chunks table.
_SOURCE_TYPE = "source_type"
_CHUNK_TYPE = "chunk_type"
# The rows whose held kind is a failed ingest, which keep the document they hold.
_INGEST_FAILED_KINDS = ", ".join(f"'{kind}'" for kind in sorted(INGEST_FAILURES))
_INGEST_FAILED = f"{_HELD_OUT} IN ({_INGEST_FAILED_KINDS})"
# The rows that hold a retry record, and those that hold a failure of the file itself.
_RETRY_ROW = f"{_HELD_OUT} = '{HeldOut.FAILED}' AND {_HELD_INPUTS} = '{_RETRY_INPUTS}'"
_FAILED_ROW = (
    f"{_HELD_OUT} = '{HeldOut.FAILED}'"
    f" AND ({_HELD_INPUTS} IS NULL OR {_HELD_INPUTS} != '{_RETRY_INPUTS}')"
)
# The rows a release candidate gave a kind that 0.6.90 cannot read.
_RETRY_KIND = f"{_HELD_OUT} = '{HeldOut.RETRY}'"
# The source rows a listing shows: each that holds a document, failed at a later edit or not.
_LISTED = (
    f"{_SOURCE_TYPE} != '{SourceType.WIKI}' AND ({_HELD_OUT} IS NULL"
    f" OR {_INGEST_FAILED} AND file_hash IS NOT NULL)"
)
# The source rows stored at their location; every other source is stored by its key.
_DOCUMENT = f"{_SOURCE_TYPE} = '{SourceType.DOCUMENT}'"
# The source rows of wiki pages, which share no row with a source of another type.
_WIKI = f"{_SOURCE_TYPE} = '{SourceType.WIKI}'"
# The chunks of wiki pages; an upgrade gives them the id of a page, never of a document.
_WIKI_CHUNK = f"{_CHUNK_TYPE} = '{ChunkType.WIKI}'"
# Every other chunk, whose key names a document.
_NOT_WIKI_CHUNK = f"({_CHUNK_TYPE} IS NULL OR NOT ({_WIKI_CHUNK}))"
# What a wiki page's key is joined with before its md5 gives the page its id at an upgrade.
_WIKI_ID_SUFFIX = "wiki"
_WIKI_ID_SQL = "md5(concat({key}, chr(0), '" + _WIKI_ID_SUFFIX + "'))"
# The source rows a move found by a sync carries: the listed ones and every failure.
_MOVABLE = f"{_SOURCE_TYPE} != '{SourceType.WIKI}' AND ({_HELD_OUT} IS NULL OR {_INGEST_FAILED})"
# The source rows an upgrade compares a document key with: any row whose type is not wiki.
_NOT_WIKI_SOURCE = f"({_SOURCE_TYPE} IS NULL OR NOT ({_WIKI}))"

# Sentinel: relocation must leave the stored title untouched (extraction-derived).
_KEEP_TITLE = "\x00keep"

# The key columns a batched flush deletes, looks up or merges by in each table it writes.
_FLUSH_KEY_COLUMNS = (
    (CHUNKS_TABLE, _SOURCE_ID),
    (PAGE_TEXTS_TABLE, _SOURCE_ID),
    (SOURCES_TABLE, _PATH),
    (SOURCES_TABLE, _SOURCE_ID),
)

# A filtered delete scans every row its key index does not cover. The index is
# rebuilt once this many flushes of rows sit past it.
_KEY_INDEX_STALE_FLUSHES = 32

# Source rows per locked write or per ``IN`` list: the first sync after a
# stat-column upgrade backfills every source, and an unchunked replace would
# join millions of paths into one predicate.
_SOURCE_STAT_BATCH_ROWS = 2000

# One hold of the write lock moves at most this many sources, so a writer that
# waits is not kept out for the length of a whole plan batch.
_RELOCATE_HOLD_MOVES = 2000

_NULL_TEXT_SQL = "CAST(NULL AS STRING)"

# What a dropped source row a citation names keeps: its path, and no record a sync reads.
_CITED_ONLY_SQL = {
    _HELD_OUT: f"'{HeldOut.REMOVED}'",
    "chunk_count": "0",
    _HELD_HASH: _NULL_TEXT_SQL,
    _HELD_REASON: _NULL_TEXT_SQL,
    _HELD_INPUTS: _NULL_TEXT_SQL,
    _HELD_CLIENT_REASON: _NULL_TEXT_SQL,
}

# Rows a location fill reads and writes back in one batch: bounds its memory at any row count.
_FILL_BATCH_ROWS = 8192
# The address LanceDB gives a row in one version of its table.
_ROW_ID = "_rowid"
# The scratch table a fill pairs each row already at a new place with the row moving onto it in.
_FILL_PAIRS_TABLE = "_fill_pairs"
_LANDING_ID = "landing_id"
_MOVED_ID = "moved_id"
_FILL_PAIRS_SCHEMA = pa.schema(
    [pa.field(_PATH, pa.utf8()), pa.field(_LANDING_ID, pa.utf8()), pa.field(_MOVED_ID, pa.utf8())]
)
# Ids one citation update re-points: its lookup list is built again for every row it reads.
_CITATION_LOOKUP_IDS = 128

# Beside the tables: the checkpoint up to which the wiki's page index covers the source rows.
_WIKI_REFRESHED_NAME = ".wiki_refreshed"
_WIKI_REFRESHED_UNREADABLE = "Cannot read %s (%s): the wiki index reads every source again"
# Beside the tables: a token that changes each time the wiki mention table is cleared.
_WIKI_MENTIONS_CLEARED_NAME = ".wiki_mentions_cleared"
_WIKI_MENTIONS_CLEARED_UNREADABLE = "Cannot read %s (%s): read as never cleared"
# Beside the tables: it marks that the upgrade has recorded the source ids of the wiki drafts.
_WIKI_DRAFTS_KEYED_NAME = ".wiki_drafts_keyed"
# The folder of the wiki's drafts under the wiki folder; a test pins it to the wiki's own name.
_WIKI_DRAFTS_SUBDIR = "drafts"
# Beside the tables: the checkpoint up to which the concept graph covers the source rows.
_CONCEPTS_COVERED_NAME = ".concepts_covered"
_CONCEPTS_COVERED_UNREADABLE = "Cannot read %s (%s): the concept graph reads every source again"

# Rows per Arrow batch when a filtered read walks the whole source table.
_SOURCE_SCAN_BATCH_ROWS = 20_000

_HEAD_COLUMNS = [_OLD_PATH, "file_hash", "chunk_count", "ingested_at"]
_SUMMARY_COLUMNS = [*_HEAD_COLUMNS, "source_type", _PARTLY_READ]


def _source_heads(rows: pa.RecordBatch | pa.Table) -> list[SourceHead]:
    """The listing columns of *rows* as dicts."""
    return [
        SourceHead(
            filename=row[_OLD_PATH],
            file_hash=row["file_hash"],
            chunk_count=row["chunk_count"],
            ingested_at=row["ingested_at"],
        )
        for row in rows.select(_HEAD_COLUMNS).to_pylist()
    ]


# Rows per Arrow batch when the aggregate scan walks the whole chunks table;
# bounds the decoded-text working set while the scan stays columnar.
_TERM_SCAN_BATCH_ROWS = 20_000

# The title arm collapses each matched document to one row, so it over-fetches
# to gather enough distinct documents before deduping. Bounded so a title that
# hits a huge document can't scan the whole corpus.
_TITLE_FETCH_FACTOR = 20
_TITLE_MIN_FETCH = 200
_TITLE_FETCH_CEILING = 4096


def _title_representatives(
    rows: Iterable[SearchChunk], *, skip_structural: bool
) -> dict[str, SearchChunk]:
    """The first chunk of each source, or its first non-structural chunk when asked."""
    first: dict[str, SearchChunk] = {}
    prose: dict[str, SearchChunk] = {}
    for row in rows:
        seen = first.get(row.source)
        if seen is None or row.chunk_index < seen.chunk_index:
            first[row.source] = row
        if skip_structural and not is_structural_chunk(row.chunk, row.title):
            seen = prose.get(row.source)
            if seen is None or row.chunk_index < seen.chunk_index:
                prose[row.source] = row
    return {source: prose.get(source, row) for source, row in first.items()}


# Bounds the fetch that settles a tie across a search limit, so a term in every
# chunk of a huge corpus cannot make one query read all of them.
_TIE_FETCH_CEILING = 4096
# A widening reads keys only and costs 11 to 22 ms at any width up to the ceiling, so
# few wide steps beat many narrow ones: a full tie takes three steps instead of nine.
_TIE_WIDEN_FACTOR = 8


def _ann_nprobes(row_count: int) -> int:
    """Partitions to probe: a fixed fraction of the IVF partition count (~sqrt(N)), floored."""
    partitions = math.isqrt(max(row_count, 0))
    return max(_ANN_NPROBES_FLOOR, math.ceil(partitions * _ANN_NPROBES_PARTITION_FRACTION))


def _check_vector_dims(records: list[dict], embedding_dim: int) -> None:
    """Raise ``ValueError`` when any record's vector is not *embedding_dim* wide."""
    for rec in records:
        vec = rec.get("vector", [])
        if len(vec) != embedding_dim:
            raise for_client(
                ValueError(
                    f"Vector dimension mismatch: expected {embedding_dim}, "
                    f"got {len(vec)} (source={rec.get('source', '?')})"
                )
            )


def _meta_of(row: dict[str, Any] | None) -> StoreMeta | None:
    """The identity a ``_meta`` *row* holds, or ``None`` when there is no row or no width."""
    width = None if row is None else stored_width(row["embedding_dim"])
    if row is None or width is None:
        return None
    return StoreMeta(
        embedding_model=row["embedding_model"],
        embedding_dim=width,
        schema_version=int(row["schema_version"]),
        updated_at=row["updated_at"],
    )


def _stamp_of(row: dict[str, Any] | None) -> dict[str, Any] | None:
    """The chunk settings a ``_meta`` *row* records; a row older than the record has none."""
    text = None if row is None else row.get(CHUNK_SETTINGS_COLUMN)
    return None if text is None else cast("dict[str, Any]", json.loads(text))


def _warn_unrecorded_chunks() -> None:
    """Warn that a library whose chunks carry no record now gets one, assumed, not known."""
    log.warning(
        "The index records no chunk settings. Recording the settings in force "
        "as the ones its chunks were cut with. If you changed a chunk setting "
        "since the last full sync, run `lilbee rebuild`."
    )


def _meta_drift(
    meta: StoreMeta | None, current_model: str, current_dim: int
) -> EmbeddingModelMismatchError | None:
    """The drift between the *meta* row and the current embedder, or ``None``."""
    if meta is None or refs_compatible(
        meta["embedding_model"], current_model, meta["embedding_dim"], current_dim
    ):
        return None
    return EmbeddingModelMismatchError(
        persisted_model=meta["embedding_model"],
        persisted_dim=meta["embedding_dim"],
        current_model=current_model,
        current_dim=current_dim,
    )


def _citations_for_wiki_predicate(wiki_source: str) -> str:
    """SQL predicate selecting every citation row belonging to *wiki_source*."""
    return f"wiki_source = '{escape_sql_string(wiki_source)}'"


def _swap_head_sql(column: str, old_head: str, new_head: str) -> str:
    """The SQL value of *column* with *new_head* in place of the characters of *old_head*."""
    return f"concat('{escape_sql_string(new_head)}', substr({column}, {len(old_head) + 1}))"


def _in_list(names: Iterable[str]) -> str:
    """The body of a SQL ``IN`` list that holds *names*."""
    return ", ".join(f"'{escape_sql_string(name)}'" for name in names)


def _claimed_names(moves: Sequence[SourceMove], unclaimed: set[str]) -> list[str | None]:
    """The old name each of *moves* takes out of *unclaimed*: its first candidate still there.

    Moves that share one candidates tuple share one cursor into it, so files
    of one content cost one pass over their old names and not one for each file.
    """
    cursors: dict[int, int] = {}
    claimed: list[str | None] = []
    for move in moves:
        pool = move.candidates
        at = cursors.get(id(pool), 0)
        while at < len(pool) and pool[at] not in unclaimed:
            at += 1
        cursors[id(pool)] = at
        if at == len(pool):
            claimed.append(None)
            continue
        unclaimed.discard(pool[at])
        claimed.append(pool[at])
    return claimed


def _located_moves(
    moves: Sequence[SourceMove], locations: SourceLocations
) -> tuple[list[SourceMove], dict[str, str]]:
    """*moves* with every name as its location, and the name of each location.

    Moves that share one candidates tuple still share one, which the claim reads.
    """
    names: dict[str, str] = {}

    def _at(name: str) -> str:
        names[location := locations.location(name)] = name
        return location

    pools = {id(move.candidates): tuple(map(_at, move.candidates)) for move in moves}
    located = [SourceMove(pools[id(move.candidates)], _at(move.new), move.stat) for move in moves]
    return located, names


def _title_after_move(
    row: Mapping[str, Any], old: str, new: str, derive: Callable[[str], str]
) -> str | None:
    """The title the source *row* takes when *old* becomes *new*, or ``_KEEP_TITLE``.

    A title that came from the old name follows the new one; any other title stays,
    and so does a title the new name derives again, so that no row is written for it.
    """
    stored = row[_TITLE_COLUMN] or ""
    if stored != (derive(old) or "") or stored == (derive(new) or ""):
        return _KEEP_TITLE
    return derive(new) or None


def _moved_source_row(row: dict[str, Any], move: SourceMove, title: str | None) -> dict[str, Any]:
    """The source *row* under *move*'s new name, with *title* and the stat of the file."""
    moved = {**row, _PATH: move.new}
    if title is not _KEEP_TITLE:
        moved[_TITLE_COLUMN] = title
    if move.stat is not None:
        moved["size_bytes"] = move.stat.size_bytes
        moved["mtime_ns"] = move.stat.mtime_ns
        moved["stat_captured_ns"] = move.stat.captured_ns
    return moved


def _member_rows(rows: Iterable[dict[str, Any]], moves: Mapping[str, str]) -> list[dict[str, Any]]:
    """The *rows* below a moved archive, each under the archive's new name."""
    members = _members_by_archive(moves, (row[_PATH] for row in rows))
    paths = {
        path: moves[archive] + path[len(archive) :]
        for archive, found in members.items()
        for path in found
    }
    return [{**row, _PATH: paths[row[_PATH]]} for row in rows if row[_PATH] in paths]


def _new_source_id() -> str:
    """An id for a source no row holds: random, so a new file at a vacated path takes none."""
    return uuid.uuid4().hex


def _structure_mark(row: Mapping[str, Any]) -> str | None:
    """The mark of a chunk *row*: set when its text is a contents, index or running header."""
    structural = is_structural_chunk(row[_CHUNK_COLUMN], row.get(_TITLE_COLUMN))
    return _STRUCTURAL_MARK if structural else None


def _chunk_rows(table: LanceTable, rows: list[dict]) -> pa.Table:
    """*rows* as an Arrow table of the chunk table's own schema, each marked by its shape.

    LanceDB takes the columns of a list of dicts from the first dict. Built
    against the schema, a row that lacks an optional column gets NULL for that
    row only, and never decides the columns of the rows after it. The mark is
    computed here, once, for every writer of chunk rows.
    """
    marked = [{**row, _STRUCTURE_COLUMN: _structure_mark(row)} for row in rows]
    return pa.Table.from_pylist(marked, schema=table.schema)


def _keyed(rows: Iterable[Mapping[str, Any]], key: str, ids: Mapping[str, str]) -> list[dict]:
    """*rows* with the id of the path under *key* in its place."""
    return [
        {**{name: value for name, value in row.items() if name != key}, _SOURCE_ID: ids[row[key]]}
        for row in rows
    ]


def _mentions_by_source(rows: Iterable[Mapping[str, Any]]) -> dict[str, frozenset[tuple]]:
    """Each source path of mention *rows* with the set of its rows, as comparable tuples."""
    by_source: dict[str, set[tuple]] = {}
    for row in rows:
        by_source.setdefault(row["source"], set()).add(
            (
                row["slug"],
                row["label"],
                row["kind"],
                row["type_hint"],
                row["mention_count"],
                tuple(row["chunk_indices"]),
            )
        )
    return {source: frozenset(found) for source, found in by_source.items()}


def _pathed(rows: Iterable[Mapping[str, Any]], key: str, paths: Mapping[str, str]) -> list[dict]:
    """*rows* with the path of their source id under *key*; a row of no source row drops."""
    return [
        {
            **{name: value for name, value in row.items() if name != _SOURCE_ID},
            key: paths[row[_SOURCE_ID]],
        }
        for row in rows
        if row[_SOURCE_ID] in paths
    ]


def _id_chunks(rows: list[dict[str, Any]]) -> list[SearchChunk]:
    """Search results of chunk *rows* that name their source by id until the search ends."""
    return [
        SearchChunk(
            **{name: value for name, value in row.items() if name != _SOURCE_ID},
            source=row[_SOURCE_ID],
        )
        for row in rows
    ]


def _source_record(row: Mapping[str, Any], locations: SourceLocations) -> SourceRecord:
    """The ``SourceRecord`` a ``_sources`` row shows: its shown name as ``filename``, no id."""
    shown = {name: value for name, value in row.items() if name not in (_SOURCE_ID, *_HELD_COLUMNS)}
    shown[_OLD_PATH] = locations.name(shown.pop(_PATH))
    return cast("SourceRecord", shown)


class MentionSnapshot(NamedTuple):
    """The wiki mention table as a rebuild first saw it.

    *by_source* holds each source's rows; *cleared* is the token of the last clear.
    """

    by_source: Mapping[str, frozenset[tuple]]
    cleared: str


class _SourceWrite(NamedTuple):
    """One source row a write puts in ``_sources``, by the name and type of its source.

    With *fields* the row holds them; without, a found row keeps its own and a new
    row only names the source. A *record* holds the source out of a sync.
    """

    name: str
    source_type: SourceType
    fields: Mapping[str, Any] | None = None
    record: HeldRecord | None = None
    new_id: str | None = None


class _TableStep(NamedTuple):
    """What an upgrade does to the table in progress, and how many tables of all are done."""

    work: TableWork
    table: UpgradeTable
    rows: int
    tables_done: int
    tables_total: int


def _documents(names: Iterable[str]) -> Iterator[tuple[str, SourceType]]:
    """Each of *names* as the name of a document."""
    return ((name, SourceType.DOCUMENT) for name in names)


# The order a lookup by a name with no type tries the types in.
_READ_ORDER = (SourceType.WIKI, SourceType.IMPORTED, SourceType.DOCUMENT)

# Calls to the embedder in one rebuild of the memories: one for the memories there are, and
# two for those that other writers add meanwhile.
_REEMBED_PASSES = 3


def _is_wiki(source_type: str) -> bool:
    """Whether *source_type* is a wiki page's, the one type no other source shares a row with."""
    return source_type == SourceType.WIKI


def _cited_type(record: CitationRecord) -> SourceType:
    """The type of the source *record* cites; a record that names none cites a document."""
    return record.get("source_type", SourceType.DOCUMENT)


def _write_paths(write: _SourceWrite, locations: SourceLocations) -> tuple[str, ...]:
    """Where the row *write* finds can be: its key, then, for a non-wiki source, its other form."""
    if _is_wiki(write.source_type):
        return (write.name,)
    return tuple(
        dict.fromkeys(
            (
                locations.key(write.name, write.source_type),
                write.name,
                locations.location(write.name),
            )
        )
    )


def _found_rows(
    sources: LanceTable, writes: Sequence[_SourceWrite], locations: SourceLocations
) -> dict[str, dict[str, Any]]:
    """The row of its type class each of *writes* finds, by name; the key is looked at first."""
    paths = sorted({path for write in writes for path in _write_paths(write, locations)})
    held: dict[tuple[str, bool], dict[str, Any]] = {}
    for start in range(0, len(paths), _SOURCE_STAT_BATCH_ROWS):
        where = f"{_PATH} IN ({_in_list(paths[start : start + _SOURCE_STAT_BATCH_ROWS])})"
        for row in sources.search().where(where).limit(None).to_list():
            held[row[_PATH], _is_wiki(row[_SOURCE_TYPE])] = row
    found: dict[str, dict[str, Any]] = {}
    for write in writes:
        wiki = _is_wiki(write.source_type)
        rows = [held[path, wiki] for path in _write_paths(write, locations) if (path, wiki) in held]
        if rows:
            found[write.name] = rows[0]
    return found


def _stat_write(backfill: SourceStatBackfill) -> _SourceWrite:
    """The write that gives a tracked source its verified stat; a record names no held-out one."""
    record, stat = backfill
    fields = {name: value for name, value in record.items() if name != _OLD_PATH}
    fields |= {
        "size_bytes": stat.size_bytes,
        "mtime_ns": stat.mtime_ns,
        "stat_captured_ns": stat.captured_ns,
    }
    return _SourceWrite(record["filename"], SourceType(record["source_type"]), fields)


def _at_or_below(path: str, roots: set[str]) -> bool:
    """Whether *path* is one of *roots* or lies below one, on whole path segments."""
    if path in roots:
        return True
    cut = path.find("/")
    while cut != -1:
        if path[:cut] in roots:
            return True
        cut = path.find("/", cut + 1)
    return False


def _members_by_archive(names: Iterable[str], filenames: Iterable[str]) -> dict[str, list[str]]:
    """The *filenames* under ``name/`` for each of *names*, in one pass over *filenames*."""
    wanted = set(names)
    members: dict[str, list[str]] = {}
    for filename in filenames:
        cut = filename.find("/")
        while cut != -1:
            if filename[:cut] in wanted:
                members.setdefault(filename[:cut], []).append(filename)
            cut = filename.find("/", cut + 1)
    return members


def _held_sources(sources: LanceTable, names: Iterable[str]) -> set[str]:
    """The *names* that hold a row a move carries in the source table."""
    wanted = sorted(names)
    held: set[str] = set()
    for start in range(0, len(wanted), _SOURCE_STAT_BATCH_ROWS):
        quoted = _in_list(wanted[start : start + _SOURCE_STAT_BATCH_ROWS])
        query = sources.search().where(f"{_PATH} IN ({quoted}) AND {_MOVABLE}").select([_PATH])
        held.update(row[_PATH] for row in query.limit(None).to_list())
    return held


def _source_rows(sources: LanceTable, names: list[str]) -> dict[str, dict[str, Any]]:
    """The row a move carries that the source table holds for each of *names*, by path."""
    if not names:
        return {}
    query = sources.search().where(f"{_PATH} IN ({_in_list(names)}) AND {_MOVABLE}")
    return {row[_PATH]: row for row in query.limit(None).to_list()}


def _listed_matching(search: str | None, locations: SourceLocations) -> str:
    """The listed source rows whose shown name or title holds *search*."""
    if not search:
        return _LISTED
    return f"{_LISTED} AND {locations.search_filter(search, _PATH, _TITLE_COLUMN)}"


def _keyed_ids(db: LanceDBConnection, names: Iterable[str]) -> dict[str, str]:
    """The id the keying of an older library gave each of *names*, when a row of *db* holds it."""
    keyed = {name: _md5(name) for name in names}
    sources = open_committed(db, SOURCES_TABLE)
    if sources is None or not keyed:
        return {}
    query = sources.search().where(f"{_SOURCE_ID} IN ({_in_list(sorted(set(keyed.values())))})")
    held = {row[_SOURCE_ID] for row in query.select([_SOURCE_ID]).limit(None).to_list()}
    return {name: source_id for name, source_id in keyed.items() if source_id in held}


def _md5(text: str) -> str:
    """The id the migration gives the source at *text*, as LanceDB's ``md5`` computes it."""
    return hashlib.md5(text.encode("utf-8"), usedforsecurity=False).hexdigest()


def _wiki_id(key: str) -> str:
    """The id the migration gives the wiki page at *key*, as ``_WIKI_ID_SQL`` computes it."""
    return _md5(f"{key}\0{_WIKI_ID_SUFFIX}")


def _holds_document(row: Mapping[str, Any]) -> bool:
    """Whether a document source *row* holds an indexed document, as ``_LISTED`` reads it."""
    kind = row[_HELD_OUT]
    return kind is None or (kind in INGEST_FAILURES and row["file_hash"] is not None)


def _held_row(row: dict[str, Any], record: HeldRecord, *, holds_document: bool) -> dict[str, Any]:
    """*row* with *record*; a failure keeps the document the row holds, a removal holds none."""
    retry = record.kind is HeldOut.RETRY
    held = {
        **row,
        _HELD_OUT: (HeldOut.FAILED if retry else record.kind).value,
        _HELD_HASH: record.file_hash,
        _HELD_REASON: record.reason,
        _HELD_INPUTS: _RETRY_INPUTS if retry else record.inputs or None,
        _HELD_CLIENT_REASON: record.client_reason or None,
    }
    if record.kind in INGEST_FAILURES and holds_document:
        return held
    return {**held, "file_hash": None, "chunk_count": 0}


def _held_record(row: Mapping[str, Any]) -> HeldRecord:
    """The record of a held *row*.

    0.6.90 leaves the inputs and the client reason of an earlier failure behind when it
    records a removal. A removal has no inputs, and its two reasons are one text.
    """
    kind, reason = HeldOut(row[_HELD_OUT]), row[_HELD_REASON]
    inputs, client_reason = row[_HELD_INPUTS] or "", row[_HELD_CLIENT_REASON] or ""
    if kind is HeldOut.REMOVED:
        inputs, client_reason = "", client_reason if client_reason == reason else ""
    if inputs == _RETRY_INPUTS:
        kind, inputs = HeldOut.RETRY, ""
    return HeldRecord(kind, row[_HELD_HASH], reason, inputs, client_reason)


def _keyed_by_path(db: LanceDBConnection) -> bool:
    """Whether a table of *db* still names a source by path, or ``_sources`` lacks a column."""
    sources = open_committed(db, SOURCES_TABLE)
    if sources is not None:
        added = (_SOURCE_ID, _PATH, *_SOURCE_STAT_COLUMNS, *_SOURCE_META_COLUMNS, _HELD_OUT)
        if not set(sources.schema.names).issuperset(added):
            return True
    for name, column in _PATH_KEY_COLUMNS:
        table = open_committed(db, name)
        if table is not None and column in table.schema.names:
            return True
    return False


def _upgrade_pending(db: LanceDBConnection) -> bool:
    """Whether *db* is keyed by path, or ``_meta`` still waits for the upgrade's stamp."""
    if _keyed_by_path(db):
        return True
    meta = open_committed(db, META_TABLE)
    return meta is not None and meta.count_rows(_UNSTAMPED) > 0


def _upgrade_steps(db: LanceDBConnection, names: list[str]) -> list[tuple[str, LanceTable]]:
    """The tables of *db* an upgrade visits: ``_sources``, then each still keyed by path."""
    opened = ((name, open_committed(db, name)) for name in _UPGRADE_ORDER if name in names)
    return [
        (name, table)
        for name, table in opened
        if table is not None
        and (name == SOURCES_TABLE or _PATH_KEY_BY_TABLE[name] in table.schema.names)
    ]


def _held_unmigrated(db: LanceDBConnection, data_root: Path) -> bool:
    """Whether ``_sources`` lacks a held-out record column, or a record file is at *data_root*."""
    if legacy_files(data_root):
        return True
    sources = open_committed(db, SOURCES_TABLE)
    return sources is not None and not set(_HELD_RECORD_COLUMNS) <= set(sources.schema.names)


def _add_held_columns(db: LanceDBConnection) -> None:
    """Give an existing ``_sources`` the held-out record columns it lacks. Lock held."""
    sources = open_committed(db, SOURCES_TABLE)
    if sources is None:
        return
    missing = [name for name in _HELD_RECORD_COLUMNS if name not in sources.schema.names]
    if missing:
        sources.add_columns(dict.fromkeys(missing, _NULL_TEXT_SQL))


def _lacks_failed_pages(db: LanceDBConnection) -> bool:
    """Whether ``_sources`` lacks the failed pages column or the partly read column."""
    sources = open_committed(db, SOURCES_TABLE)
    if sources is None:
        return False
    return not {_FAILED_PAGES, _PARTLY_READ} <= set(sources.schema.names)


def _add_failed_pages_column(db: LanceDBConnection) -> None:
    """Give an existing ``_sources`` the failed pages and partly read columns. Lock held.

    The failed pages are NULL on every row the upgrade adds them to. The
    partly read column is filled from them and gets its BITMAP index here,
    once, so the status query reads the partly read rows through the index.
    """
    sources = open_committed(db, SOURCES_TABLE)
    if sources is None:
        return
    if _FAILED_PAGES not in sources.schema.names:
        sources.add_columns(_sources_failed_pages_field())
    if _PARTLY_READ not in sources.schema.names:
        sources.add_columns({_PARTLY_READ: f"{_FAILED_PAGES} IS NOT NULL"})
        if sources.count_rows() > 0:
            sources.create_scalar_index(_PARTLY_READ, index_type="BITMAP")


def _lacks_owner_exact(db: LanceDBConnection) -> bool:
    """Whether the memory table lacks the exact owner column."""
    memories = open_committed(db, MEMORIES_TABLE)
    return memories is not None and not has_owner_exact(memories)


def _add_owner_exact_column(db: LanceDBConnection) -> None:
    """Give an existing memory table the exact owner column, NULL on each row. Lock held."""
    if _lacks_owner_exact(db):
        memories = db.open_table(MEMORIES_TABLE)
        memories.add_columns({OWNER_EXACT_COLUMN: "CAST(NULL AS BOOLEAN)"})


def _required_columns(sources: LanceTable) -> list[str]:
    """The columns of *sources* that refuse a NULL; a new ``_sources`` has none."""
    return [field.name for field in sources.schema if not field.nullable]


@contextmanager
def _left_to_a_later_read(record: str) -> Iterator[None]:
    """Let a read go on when the library cannot take *record*, which the next read writes."""
    try:
        yield
    except _CANNOT_WRITE as exc:
        log.debug("Did not store %s: %s", record, exc)


def _stores_retry_kind(sources: LanceTable) -> bool:
    """Whether a row of *sources* has the held kind that 0.6.90 cannot read."""
    return _HELD_OUT in sources.schema.names and sources.count_rows(_RETRY_KIND) > 0


def _refuses_older_version(db: LanceDBConnection) -> bool:
    """Whether 0.6.90 cannot write to ``_sources``, or cannot read a record in it.

    It leaves a column it does not know NULL, and it knows no retry record.
    """
    sources = open_committed(db, SOURCES_TABLE)
    if sources is None:
        return False
    return bool(_required_columns(sources)) or _stores_retry_kind(sources)


def _admit_older_version(db: LanceDBConnection) -> None:
    """Let 0.6.90 write to an existing ``_sources`` and read each record in it. Lock held.

    Only the schema changes for a column, so its values and its index stay.
    """
    sources = open_committed(db, SOURCES_TABLE)
    if sources is None:
        return
    required = _required_columns(sources)
    if required:
        relaxed = [{"path": name, "nullable": True} for name in required]
        sources.alter_columns(*relaxed)  # type: ignore[arg-type]
    if _stores_retry_kind(sources):
        stored = {_HELD_OUT: HeldOut.FAILED.value, _HELD_INPUTS: _RETRY_INPUTS}
        sources.update(where=_RETRY_KIND, values=stored)


def _needs_repair(db: LanceDBConnection) -> bool:
    """Whether *db* needs a repair that a read can go without."""
    return _refuses_older_version(db) or _lacks_owner_exact(db)


def _repair_tables(db: LanceDBConnection) -> None:
    """Run each repair that *db* still needs. Lock held."""
    _admit_older_version(db)
    _add_owner_exact_column(db)


def _index_names(table: LanceTable) -> dict[str, list[str]]:
    """The columns of each index of *table*, by index name; none when the listing fails."""
    return {index.name: index.columns for index in _listed_indices(table) or []}


def _key_column(table: LanceTable, column: str, where: str | None) -> pa.ChunkedArray:
    """*column* of each row of *table* that *where* selects, or of every row, read as Arrow."""
    query = table.search() if where is None else table.search().where(where)
    return query.select([column]).limit(None).to_arrow().column(column)


def _keys_missing_from(
    sources: LanceTable, table: LanceTable, column: str
) -> list[tuple[str, SourceType]]:
    """Each distinct key in *column* of *table* that no ``_sources`` row of its class holds.

    A wiki chunk names a wiki page; every other key names a document. Each class
    reads only its own keys and its own source paths, and Arrow compares them,
    so no row becomes a Python object and one key column is held at a time.
    """
    typed = table.name == CHUNKS_TABLE
    classes = [(SourceType.DOCUMENT, _NOT_WIKI_CHUNK if typed else None, _NOT_WIKI_SOURCE)]
    if typed:
        classes.insert(0, (SourceType.WIKI, _WIKI_CHUNK, _WIKI))
    missing: list[tuple[str, SourceType]] = []
    for source_type, mine, theirs in classes:
        keys = _key_column(table, column, mine)
        held = _key_column(sources, _PATH, theirs).cast(keys.type)
        absent = pc.filter(keys, pc.invert(pc.is_in(keys, value_set=held)))
        missing += [(key, source_type) for key in sorted(pc.unique(absent).to_pylist())]
    return missing


def _add_source_id(db: LanceDBConnection, name: str, column: str) -> None:
    """Give table *name* its ``source_id`` from the path in *column*, indexed as the path is."""
    from lancedb.index import BTree

    table = db.open_table(name)
    if _SOURCE_ID not in table.schema.names:
        table.add_columns({_SOURCE_ID: f"md5({column})"})
    if name == CHUNKS_TABLE:
        table.update(where=_WIKI_CHUNK, values_sql={_SOURCE_ID: _WIKI_ID_SQL.format(key=column)})
    indexes = _index_names(table)
    if [column] in indexes.values() and [_SOURCE_ID] not in indexes.values():
        table.create_index(_SOURCE_ID, config=BTree())


def _migrate_sources_table(table: LanceTable) -> None:
    """Give ``_sources`` an id per row, its path column, and every column it lacks. Lock held."""
    from lancedb.index import BTree

    if _SOURCE_ID not in table.schema.names:
        table.add_columns({_SOURCE_ID: f"md5({_OLD_PATH})"})
    if _OLD_PATH in table.schema.names:
        # lancedb's stub types each alteration as an iterable; it takes one dict.
        table.alter_columns({"path": _OLD_PATH, "rename": _PATH})  # type: ignore[dict-item]
    if f"{_OLD_PATH}_idx" in _index_names(table):
        # A key index keeps its name through the rename; the flush refreshes it by the new one.
        table.create_index(_PATH, config=BTree(), replace=True)
        table.create_index(_SOURCE_ID, config=BTree(), replace=True)
        table.drop_index(f"{_OLD_PATH}_idx")
    defaults = {name: f"CAST({SOURCE_STAT_UNKNOWN} AS BIGINT)" for name in _SOURCE_STAT_COLUMNS}
    defaults |= {name: _NULL_TEXT_SQL for name in (*_SOURCE_META_COLUMNS, _HELD_OUT)}
    missing = {name: sql for name, sql in defaults.items() if name not in table.schema.names}
    if missing:
        table.add_columns(missing)


def _label_keyed(locations: SourceLocations) -> str:
    """The document rows still named by a registered label in place of their location."""
    labels = " OR ".join(under_sql(_PATH, label) for label in locations.roots)
    return f"{_DOCUMENT} AND ({labels})"


def _holds_label_keys(db: LanceDBConnection, locations: SourceLocations) -> bool:
    """Whether a source row of *db* is still named by a registered label."""
    sources = open_committed(db, SOURCES_TABLE)
    if sources is None or not locations.roots or _PATH not in sources.schema.names:
        return False
    return bool(sources.count_rows(_label_keyed(locations)))


def _pinned(db: LanceDBConnection, table: LanceTable) -> LanceTable:
    """*table* held at its version now, read while later commits go to *table*."""
    pinned: LanceTable = db.open_table(table.name)
    pinned.checkout(table.version)
    return pinned


def _rekey_prefix(
    db: LanceDBConnection, sources: LanceTable, where: str, old: str, new: str
) -> None:
    """Put each source row *where* selects at the place below *new* it has below *old*. Lock held.

    A row whose new place a row it does not move holds folds into that row. A
    selection of no row writes nothing. Rows stream in batches of
    ``_FILL_BATCH_ROWS``, so memory does not follow the row count.
    """
    if not sources.count_rows(where):
        return
    _fold_landings(db, sources, where, old, new)
    _rewrite_prefix(db, sources, where, old, new)


def _rewrite_prefix(
    db: LanceDBConnection, sources: LanceTable, where: str, old: str, new: str
) -> None:
    """Give each row *where* selects *new* in place of its head *old*: one update a batch.

    Each update names its rows by their address in the version read, which a row
    keeps until it is rewritten, so no update reads past its own rows.
    """
    query = _pinned(db, sources).search().where(where).select([_SOURCE_ID]).with_row_id(True)
    values = {_PATH: _swap_head_sql(_PATH, old, new)}
    for batch in query.limit(None).to_batches(_FILL_BATCH_ROWS):
        rows = ", ".join(map(str, batch.column(_ROW_ID).to_pylist()))
        sources.update(where=f"{_ROW_ID} IN ({rows})", values_sql=values)


def _fold_landings(
    db: LanceDBConnection, sources: LanceTable, where: str, old: str, new: str
) -> None:
    """Fold each row *where* selects into the non-wiki row not moving at its place below *new*.

    The citations of the folded row cite the row it lands on; its own rows go.
    """
    landed = f"NOT ({_WIKI}) AND {under_sql(_PATH, new)} AND NOT ({where})"
    if not sources.count_rows(landed):
        return
    pairs = _fill_pairs(db, sources, where, landed, (old, new))
    found = pairs.search().where(f"{_MOVED_ID} IS NOT NULL").select([_MOVED_ID, _LANDING_ID])
    for batch in found.limit(None).to_batches(_FILL_BATCH_ROWS):
        moved, landing = batch.column(_MOVED_ID), batch.column(_LANDING_ID)
        _fold_batch(db, sources, moved.to_pylist(), landing.to_pylist())
    db.drop_table(_FILL_PAIRS_TABLE)


def _fill_pairs(
    db: LanceDBConnection, sources: LanceTable, where: str, landed: str, heads: tuple[str, str]
) -> LanceTable:
    """A scratch table of each *landed* row under its *old* path, with the row moving onto it.

    It replaces any table of its name, so one a killed fold left is made again.
    """
    from lancedb.index import BTree

    old, new = heads
    pairs: LanceTable = db.create_table(
        _FILL_PAIRS_TABLE, schema=_FILL_PAIRS_SCHEMA, mode="overwrite"
    )
    labelled: dict[str, str | Expr] = {
        _PATH: _swap_head_sql(_PATH, new, old),
        _LANDING_ID: _SOURCE_ID,
    }
    for batch in (
        sources.search().where(landed).select(labelled).limit(None).to_batches(_FILL_BATCH_ROWS)
    ):
        empty = pa.nulls(batch.num_rows, pa.utf8())
        pairs.add(
            pa.table(
                [batch.column(_PATH), batch.column(_LANDING_ID), empty], schema=_FILL_PAIRS_SCHEMA
            )
        )
    pairs.create_index(_PATH, config=BTree())
    moving = (
        _pinned(db, sources).search().where(where).select({_PATH: _PATH, _MOVED_ID: _SOURCE_ID})
    )
    for batch in moving.limit(None).to_batches(_FILL_BATCH_ROWS):
        pairs.merge_insert(_PATH).when_matched_update_all().execute(pa.Table.from_batches([batch]))
    return pairs


def _fold_batch(
    db: LanceDBConnection, sources: LanceTable, moved: list[str], landing: list[str]
) -> None:
    """Fold each of the ids *moved* into the id *landing* holds beside it. Lock held."""
    folded = f"{_SOURCE_ID} IN ({_in_list(moved)})"
    citations = open_committed(db, CITATIONS_TABLE)
    if citations is not None:
        _repoint_citations(citations, moved, landing)
    for name in _PER_SOURCE_TABLES:
        table = open_committed(db, name)
        if table is not None:
            table.delete(folded)
    _safe_delete_unlocked(sources, folded)


def _repoint_citations(citations: LanceTable, moved: list[str], landing: list[str]) -> None:
    """Make each citation of an id of *moved* cite the id of *landing* beside it. Lock held."""
    for start in range(0, len(moved), _CITATION_LOOKUP_IDS):
        keys = moved[start : start + _CITATION_LOOKUP_IDS]
        values = landing[start : start + _CITATION_LOOKUP_IDS]
        where = f"{_SOURCE_ID} IN ({_in_list(keys)})"
        citations.update(where=where, values_sql={_SOURCE_ID: _looked_up_sql(keys, values)})


def _looked_up_sql(keys: list[str], values: list[str]) -> str:
    """The SQL value of the item of *values* at the place of ``source_id`` in *keys*."""
    at = f"CAST(array_position(make_array({_in_list(keys)}), {_SOURCE_ID}) AS BIGINT)"
    return f"array_element(make_array({_in_list(values)}), {at})"


def _fill_locations(db: LanceDBConnection, locations: SourceLocations) -> None:
    """Give each source row a registered label names its location in place of that key. Lock held.

    A deeper root goes first, so a row an outer root keeps for a file of a root
    inside it folds into the inner root's row. Each batch is one commit, and a
    filled row matches no label, so a killed run is finished by the next.
    """
    sources = open_committed(db, SOURCES_TABLE)
    if sources is None or not _holds_label_keys(db, locations):
        return
    for root, label in locations.deepest_first:
        _rekey_prefix(db, sources, f"{_DOCUMENT} AND {under_sql(_PATH, label)}", label, root)
    log.info("Stored where each source of the library at %s is", db.uri)


def _refresh_key_index_unlocked(table: LanceTable, column: str, flush_rows: int) -> None:
    """Rebuild the BTREE index on *column* once enough appended rows sit past it.

    Caller holds ``write_lock()``. A delete filtered on *column* probes the index
    and scans only the rows past it, so its cost follows the flush size and not
    the table size.
    """
    from lancedb.index import BTree

    stats = table.index_stats(f"{column}_idx")
    unindexed = table.count_rows() if stats is None else stats.num_unindexed_rows
    if unindexed >= _KEY_INDEX_STALE_FLUSHES * flush_rows:
        table.create_index(column, config=BTree(), replace=True)


def _unindexed_rows(table: LanceTable, index_name: str) -> int:
    """The rows of *table* the index *index_name* does not cover yet."""
    stats = table.index_stats(index_name)
    return 0 if stats is None else stats.num_unindexed_rows


def _holds_rows(table: LanceTable) -> bool:
    """Whether *table* holds a row; a table that cannot be counted is taken to hold one."""
    try:
        return bool(table.count_rows())
    except Exception:
        return True


def _get_distance(chunk: SearchChunk) -> float:
    """Extract distance as a sortable float (inf for None)."""
    return chunk.distance if chunk.distance is not None else float("inf")


def _count_within_threshold(sorted_results: list[SearchChunk], threshold: float) -> int:
    """Count results whose distance is within the given threshold."""
    for i, r in enumerate(sorted_results):
        if _get_distance(r) > threshold:
            return i
    return len(sorted_results)


class Store:
    """LanceDB vector store: wraps all DB operations with config-driven defaults."""

    def __init__(
        self,
        config: Config,
        on_upgrade: DetailedProgressCallback = noop_callback,
        canary_probe: CanaryProbe | None = None,
    ) -> None:
        self._config = config
        self._on_upgrade = on_upgrade
        self._canary_probe = canary_probe
        # The last canary verdict of this process, keyed by what it depends on: the embedder
        # trigger and the stamp of the meta row that holds the baseline.
        self._canary_verdict: tuple[tuple[str, str], EmbeddingEngineChangedError | None] | None = (
            None
        )
        # The latest event of an upgrade that runs, and when it began; None when none runs.
        self._upgrade: LibraryUpgradeEvent | None = None
        self._upgrade_started = 0.0
        # One open at a time: a caller that finds an open running waits for it.
        self._open_lock = threading.Lock()
        self._fts_ready: bool = False
        self._title_fts_ready: bool = False
        # True when the chunks table has its structure-mark index, so queries demote marked chunks.
        self._mark_fts_ready: bool = False
        self._doc_prefix_warned: bool = False
        # Degradations the health endpoint reports; set where they are detected.
        self._fts_degraded: bool = False
        self._doc_prefix_mismatch: bool = False
        # Scalar indexes (source/chunk_type) are built at ingest; a serve-only
        # store builds them lazily from the search path.
        self._scalar_ready: bool = False
        # Tables whose failed key index refresh was already warned about.
        self._key_index_warned: set[str] = set()
        self._db: LanceDBConnection | None = None
        # True while the open library waits for a repair: the next write runs it first.
        self._repair_owed: bool = False
        # Cache of {filename: ingested_at} rebuilt only when sources
        # mutate; callers (temporal filter) hit it per-query.
        self._source_ingested_cache: dict[str, str] | None = None
        # The source registry names are shown by.
        self._registry = SourceLocations({})
        self.crawl_pages = CrawlPages(self.get_db, config.lancedb_dir)

    def _fts_config(self) -> FTS:
        """Shared FTS index config: positionless (with_position=True overflows
        LanceDB's list encoding on optimize()) and stemmed for the configured
        corpus language."""
        from lancedb.index import FTS

        return FTS(with_position=False, language=self._config.fts_language)

    def _index_build_lock(self, blocking: bool) -> AbstractContextManager[None]:
        """Write lock for index builds: full budget from ingest, short from the read path."""
        return self._write_lock() if blocking else self._write_lock(_READ_LOCK_TIMEOUT)

    @contextmanager
    def _write_lock(self, timeout: float = LOCK_TIMEOUT) -> Iterator[None]:
        """Hold the write lock keyed on *this* store's data directory.

        A per-instance ``Lilbee`` writes to its own ``lancedb_dir``; locking the
        global ``cfg`` dir instead would leave those writes uncoordinated across
        processes. A repair that the open could not write runs before the block; when it
        fails again, ``LibraryUnlockableError`` refuses the write.
        """
        db = self.get_db()  # opens the library, and so migrates it, outside the lock
        with write_lock(self._config.lancedb_dir, timeout):
            if self._repair_owed:
                self._repair_unlocked(db)
            yield

    @contextmanager
    def _write_lock_then_baseline(
        self, *, verified: bool, timeout: float = LOCK_TIMEOUT
    ) -> Iterator[None]:
        """Hold the write lock, then give a meta row the block made its canary baseline.

        The embedder runs only while the lock is free: a holder that waits for it would keep
        every other writer and the exit of the process waiting.
        """
        with self._write_lock(timeout):
            first = self.get_meta() is None
            yield
            made = self.get_meta() if first else None
        if made is not None:
            self._add_baseline(made, verified=verified)

    def _add_baseline(self, made: StoreMeta, *, verified: bool) -> None:
        """Store the canary baseline of the meta row *made*. Call it with no write lock held.

        The rows are already stored, so a failure is only logged: the next check stores a
        baseline.
        """
        try:
            if self._config.embedding_model != made["embedding_model"]:
                return
            baseline = self._new_baseline(verified=verified)
            if baseline is None:
                return
            with self._write_lock():
                if self._takes_baseline(made, baseline):
                    self._write_meta_unlocked(
                        embedding_model=made["embedding_model"],
                        embedding_dim=made["embedding_dim"],
                        canary=baseline,
                    )
        except Exception:
            log.warning("No canary baseline was stored; the next check stores one", exc_info=True)

    def _takes_baseline(self, made: StoreMeta, baseline: CanaryState) -> bool:
        """Whether the row and the setting still name the model of *made*, and no baseline is lost.

        An unverified baseline of the same embedder, which a check stored meanwhile, gives
        way. Caller holds the write lock.
        """
        row = self.get_meta()
        model = made["embedding_model"]
        if row is None or self._config.embedding_model != model:
            return False
        if _meta_drift(row, model, made["embedding_dim"]) is not None:
            return False
        state = self.canary_state()
        return state is None or (state.trigger == baseline.trigger and not state.verified)

    def _locations(self) -> SourceLocations:
        """The rule sources are named by: the registry, read again when config.toml changes."""
        if settings.refresh_registry(self._config):
            self._take_registry()
        return self._registry

    def _take_registry(self) -> None:
        """Name sources by the registry the config holds."""
        if self._config.linked_roots != self._registry.roots:
            self._registry = SourceLocations(self._config.linked_roots)
            self._invalidate_source_cache()

    @contextmanager
    def registry_pinned(self) -> Iterator[None]:
        """Name sources by the registry the config holds now, whatever changes it in the block."""
        self._take_registry()
        with settings.pin_registry(self._config):
            yield

    def _invalidate_source_cache(self) -> None:
        """Drop the cached {filename: ingested_at} map."""
        self._source_ingested_cache = None

    def source_ingested_at_map(self) -> dict[str, str]:
        """Return {filename: ingested_at} for every source, cached until mutation.

        Best-effort: a reader racing a concurrent invalidation can store a
        pre-mutation snapshot. The consumer (wiki prune) reads it off the
        query path; a query reads ``dates_of`` instead.
        """
        if self._source_ingested_cache is not None:
            return self._source_ingested_cache
        mapping = {s["filename"]: s.get("ingested_at", "") for s in self.get_sources()}
        self._source_ingested_cache = mapping
        return mapping

    def dates_of(self, names: Iterable[str]) -> dict[str, tuple[str, str]]:
        """``{name: (created_at, ingested_at)}`` for the listed sources among *names*, read by key.

        Reads three columns of the rows *names* key to, never the whole table.
        """
        table = self.open_table(SOURCES_TABLE)
        if table is None:
            return {}
        key = self._locations().key
        wanted = {key(name, kind): name for name in set(names) for kind in _READ_ORDER}
        found: dict[str, tuple[str, str]] = {}
        paths = sorted(wanted)
        for start in range(0, len(paths), _SOURCE_STAT_BATCH_ROWS):
            batch = _in_list(paths[start : start + _SOURCE_STAT_BATCH_ROWS])
            query = table.search().where(f"{_LISTED} AND {_PATH} IN ({batch})")
            for row in query.select([_PATH, "created_at", "ingested_at"]).limit(None).to_list():
                found[wanted[row[_PATH]]] = (row["created_at"] or "", row["ingested_at"] or "")
        return found

    def _chunks_schema(self) -> pa.Schema:
        return pa.schema(
            [
                pa.field(_SOURCE_ID, pa.utf8()),
                pa.field("content_type", pa.utf8()),
                pa.field(_CHUNK_TYPE, pa.utf8()),
                pa.field("page_start", pa.int32()),
                pa.field("page_end", pa.int32()),
                pa.field("line_start", pa.int32()),
                pa.field("line_end", pa.int32()),
                pa.field("chunk", pa.utf8()),
                pa.field(_CHUNK_INDEX, pa.int32()),
                pa.field(_TITLE_COLUMN, pa.utf8()),
                pa.field(_STRUCTURE_COLUMN, pa.utf8()),
                pa.field("vector", pa.list_(pa.float32(), self._config.embedding_dim)),
            ]
        )

    def _chunks_table(self) -> LanceTable:
        """Open/create the chunks table, adding the title and structure columns to older tables."""
        table = ensure_table(self.get_db(), CHUNKS_TABLE, self._chunks_schema())
        if _TITLE_COLUMN not in table.schema.names:
            table.add_columns({_TITLE_COLUMN: _NULL_TEXT_SQL})
            self._backfill_stem_titles_unlocked(table)
        if _STRUCTURE_COLUMN not in table.schema.names:
            table.add_columns({_STRUCTURE_COLUMN: _NULL_TEXT_SQL})
            self._mark_structural_rows_unlocked(table)
        return table

    def _mark_structural_rows_unlocked(self, table: LanceTable) -> None:
        """Mark the structural rows of a pre-mark table. Caller holds ``write_lock()``.

        Failure leaves the rows unmarked, so they rank as before until ``lilbee rebuild``.
        """
        try:
            arrow = (
                table.search()
                .select([_SOURCE_ID, _CHUNK_INDEX, _CHUNK_COLUMN, _TITLE_COLUMN])
                .limit(None)
                .to_arrow()
            )
            marked: dict[str, list[int]] = {}
            for batch in arrow.to_batches(max_chunksize=_MARK_BACKFILL_BATCH_ROWS):
                for row in batch.to_pylist():
                    if is_structural_chunk(row[_CHUNK_COLUMN] or "", row[_TITLE_COLUMN]):
                        marked.setdefault(row[_SOURCE_ID], []).append(row[_CHUNK_INDEX])
            if marked:
                # One write for the table: one new dataset version, however many sources.
                where = " OR ".join(
                    f"({_SOURCE_ID} = '{escape_sql_string(source_id)}'"
                    f" AND {_CHUNK_INDEX} IN ({', '.join(map(str, indexes))}))"
                    for source_id, indexes in marked.items()
                )
                table.update(where=where, values={_STRUCTURE_COLUMN: _STRUCTURAL_MARK})
        except Exception:
            log.warning(
                "Structure marking failed; pre-upgrade rows stay unmarked until `lilbee rebuild`",
                exc_info=True,
            )

    def _backfill_stem_titles_unlocked(self, table: LanceTable) -> None:
        """Backfill filename-stem titles for pre-upgrade rows. Caller holds ``write_lock()``.

        Without this the title arm only matches documents ingested after the
        upgrade. Extracted (H1/EXIF) titles still need ``lilbee rebuild``;
        failure leaves NULLs, the pre-backfill behavior.
        """
        from lilbee.data.title import derive_title  # circular at module scope

        try:
            rows = table.search().select([_SOURCE_ID]).limit(None).to_list()
            sources = self.source_paths({r[_SOURCE_ID] for r in rows})
            filled = 0
            for source_id, source in sorted(sources.items(), key=lambda item: item[1]):
                title = derive_title(source)
                if not title:
                    continue
                table.update(where=f"{_SOURCE_ID} = '{source_id}'", values={_TITLE_COLUMN: title})
                filled += 1
            log.info(
                "Backfilled filename titles for %d of %d existing sources; run "
                "`lilbee rebuild` to derive titles from document content",
                filled,
                len(sources),
            )
        except Exception:
            log.warning(
                "Title backfill failed; pre-upgrade rows keep NULL titles until `lilbee rebuild`",
                exc_info=True,
            )

    def _meta_row(self) -> dict[str, Any] | None:
        """The newest ``_meta`` row as stored, or ``None`` when there is none."""
        table = self.open_table(META_TABLE)
        return None if table is None else newest_meta_row(table)

    def get_meta(self) -> StoreMeta | None:
        """Return the persisted store metadata row, or ``None`` if unset or holding no width."""
        return _meta_of(self._meta_row())

    def chunk_stamp(self) -> dict[str, Any] | None:
        """The chunk settings the library's chunks were cut with, or ``None`` when unrecorded."""
        return _stamp_of(self._meta_row())

    def chunk_drift(self, values: Mapping[str, Any]) -> list[str]:
        """The keys of *values* that differ from the chunk settings the library recorded.

        An empty library has no record and no drift. A library whose chunks carry no
        record (one built before the record existed) records *values* now, so it
        reports no drift until a setting changes after this call.
        """
        if self._library_absent():
            return []
        stamp = self.chunk_stamp()
        if stamp is None:
            with _left_to_a_later_read("the chunk settings"):
                self._pin_chunk_settings(values)
            return []
        return sorted(key for key, value in values.items() if key in stamp and stamp[key] != value)

    def _pin_chunk_settings(self, values: Mapping[str, Any]) -> None:
        """Record *values* for a library that holds chunks and no record of their settings."""
        if not self._has_chunks():
            return
        with self._write_lock():
            row = self._meta_row()
            meta = _meta_of(row)
            # A store with no meta row gets one from its first search or sync, not here.
            if meta is None or _stamp_of(row) is not None:
                return
            _warn_unrecorded_chunks()
            self._write_meta_unlocked(
                embedding_model=meta["embedding_model"],
                embedding_dim=meta["embedding_dim"],
                chunk_settings=values,
            )

    def _add_and_stamp_unlocked(
        self,
        add: Callable[[], object],
        embedding_model: str,
        embedding_dim: int,
        chunk_settings: Mapping[str, Any] | None,
    ) -> None:
        """Run *add*, then write the meta row on the first chunk write and record
        *chunk_settings* when the library holds none.

        The settings are assumed for chunks already in the library, so the warning
        fires only when chunks were there before *add*; a meta row a memory write made
        holds none. An incremental write into a recorded library leaves the record as
        it is. Caller holds ``write_lock()``.
        """
        row = self._meta_row()
        meta = _meta_of(row)
        unrecorded = meta is not None and chunk_settings is not None and _stamp_of(row) is None
        assumed = unrecorded and self._has_chunks()
        add()
        if meta is None:
            self._write_meta_unlocked(
                embedding_model=embedding_model,
                embedding_dim=embedding_dim,
                chunk_settings=chunk_settings,
            )
        elif unrecorded:
            if assumed:
                _warn_unrecorded_chunks()
            self._write_meta_unlocked(
                embedding_model=meta["embedding_model"],
                embedding_dim=meta["embedding_dim"],
                chunk_settings=chunk_settings,
            )

    def canary_state(self) -> CanaryState | None:
        """The canary baseline in the ``_meta`` row, or ``None`` when the row holds none."""
        row = self._meta_row()
        if row is None:
            return None
        vectors = row.get(CANARY_VECTORS_COLUMN)
        if not vectors or len(vectors) != len(CANARY_TEXTS):
            return None
        return CanaryState(
            vectors=[[float(x) for x in v] for v in vectors],
            trigger=row["canary_trigger"],
            verified=bool(row["canary_verified"]),
        )

    def _write_meta_unlocked(
        self,
        *,
        embedding_model: str,
        embedding_dim: int,
        canary: CanaryState | None | Literal["keep"] = "keep",
        chunk_settings: Mapping[str, Any] | None | Literal["keep"] = "keep",
    ) -> None:
        """Overwrite the single ``_meta`` row with the supplied identity.

        Caller must hold ``write_lock()``. Args are passed explicitly rather than
        re-read from ``self._config`` so the caller can snapshot cfg at a coherent
        instant and not race with a concurrent ``set_embedding_model``. The canary
        baseline and the chunk settings stay as the row holds them unless *canary*
        or *chunk_settings* replaces them.
        """
        state = self.canary_state() if isinstance(canary, str) else canary
        stamp = self.chunk_stamp() if isinstance(chunk_settings, str) else chunk_settings
        row = {
            "embedding_model": embedding_model,
            "embedding_dim": embedding_dim,
            "schema_version": META_SCHEMA_VERSION,
            "updated_at": datetime.now(UTC).isoformat(),
            CANARY_VECTORS_COLUMN: state.vectors if state else None,
            "canary_trigger": state.trigger if state else None,
            "canary_verified": state.verified if state else None,
            CHUNK_SETTINGS_COLUMN: None
            if stamp is None
            else json.dumps(dict(stamp), sort_keys=True),
        }
        self.get_db().create_table(META_TABLE, [row], schema=_meta_schema(), mode="overwrite")
        # A rebuild is the remedy the prefix warning names, so the next query
        # re-decides instead of logging a mismatch this write just resolved.
        self._doc_prefix_warned = False

    def restamp_meta(self, chunk_settings: Mapping[str, Any] | None = None) -> None:
        """Record the current embedding identity and schema version after a full rebuild.

        *chunk_settings*, when given, replaces the recorded chunk settings: the
        rebuild cut every chunk with them.
        """
        with self._write_lock():
            self._write_meta_unlocked(
                embedding_model=self._config.embedding_model,
                embedding_dim=self._config.embedding_dim,
                chunk_settings="keep" if chunk_settings is None else chunk_settings,
            )

    def _library_absent(self) -> bool:
        """True when the library is not open, has no folder and no older record file waits.

        An older record file is imported by the open, so a data dir that holds one is not absent.
        """
        return (
            self._db is None
            and not self._config.lancedb_dir.exists()
            and not legacy_files(self._config.data_root)
        )

    def _has_chunks(self) -> bool:
        """Return True when the chunks table exists and has at least one row.

        A data dir without a library folder holds none, and the answer leaves it uncreated.
        """
        if self._library_absent():
            return False
        chunks = self.open_table(CHUNKS_TABLE)
        return chunks is not None and chunks.count_rows() > 0

    def has_chunks(self) -> bool:
        """Public predicate: True iff the store currently holds at least one chunk."""
        return self._has_chunks()

    def _chunks_width(self) -> int:
        """The width of the vectors the chunks table holds. Call it when chunks exist."""
        chunks = self.open_table(CHUNKS_TABLE)
        assert chunks is not None  # callers checked for chunks  # noqa: S101
        return cast("int", chunks.schema.field("vector").type.list_size)

    def initialize_meta_if_legacy(self) -> bool:
        """Pin a legacy store's identity to the cfg model and the stored chunks width.

        Returns ``True`` when a meta row was just written. No-op when meta already
        exists or no chunks are present. This is the path that converts a
        pre-upgrade store (chunks present, no ``_meta``) into a gated store. It
        reads the cfg model and the chunks width under the write lock, so a rebuild
        cannot change either between the read and the stamp.
        """
        if self.get_meta() is not None:
            return False
        if not self._has_chunks():
            return False
        with self._write_lock_then_baseline(verified=False):
            # Re-check under the lock so two callers do not both warn-and-write.
            if self.get_meta() is not None:
                return False
            # A rebuild that ran before the lock may have dropped the chunks.
            if not self._has_chunks():
                return False
            embedding_model = self._config.embedding_model
            embedding_dim = self._chunks_width()
            log.warning(
                "Legacy store has chunks but no _meta row. Initializing _meta from the "
                "current embedding_model and the width of the stored chunks "
                "(embedding_model=%s, embedding_dim=%d). "
                "If you changed embedding_model before upgrading, run `lilbee rebuild` "
                "to ensure the store is consistent.",
                embedding_model,
                embedding_dim,
            )
            self._write_meta_unlocked(embedding_model=embedding_model, embedding_dim=embedding_dim)
            return True

    def index_mismatch(
        self, model: str | None = None, dim: int | None = None
    ) -> EmbeddingModelMismatchError | None:
        """The drift between the persisted embedding identity and cfg, or None.

        *model* and *dim* judge a candidate embedder (a picked ref) in place of
        cfg's; each defaults to cfg's value.

        Pure check, no side effects, and the one verdict search, ingest, the
        embedding setter, sync and health all read. Migration of legacy stores
        (chunks present, no ``_meta``) is the caller's responsibility via
        ``initialize_meta_if_legacy``; rewriting a legacy bare-repo ``_meta`` row
        to the canonical full ref is the caller's responsibility via
        ``canonicalize_meta_if_legacy``. Safe to call from inside an existing
        ``write_lock()`` (no recursive lock attempt). cfg fields are snapshotted
        at entry so the comparison is coherent even if another thread mutates
        them mid-call.
        """
        current_model = self._config.embedding_model if model is None else model
        current_dim = self._config.embedding_dim if dim is None else dim
        return _meta_drift(self.get_meta(), current_model, current_dim)

    def _embed_canaries(self, probe: CanaryProbe) -> list[Vector] | None:
        """Embed the canary texts, or ``None`` when the embedder is down."""
        try:
            vectors = probe.embed(list(CANARY_TEXTS))
        except (ProviderError, OSError, RuntimeError, ValueError):
            log.warning(
                "Canary check skipped: the embedder did not return usable vectors", exc_info=True
            )
            return None
        if len(vectors) == 0:
            log.warning("Canary check skipped: the embedder returned no vectors")
            return None
        return vectors

    def _new_baseline(self, *, verified: bool) -> CanaryState | None:
        """Canary vectors of the embedder now configured, to store as the baseline of an index."""
        probe = self._canary_probe
        trigger = probe.trigger() if probe is not None else None
        if probe is None or trigger is None:
            return None
        vectors = self._embed_canaries(probe)
        if vectors is None:
            return None
        return CanaryState([[float(x) for x in v] for v in vectors], trigger, verified)

    def canary_mismatch(self) -> EmbeddingEngineChangedError | None:
        """Compare canary vectors from the embedder now configured with the stored baseline.

        The check runs once per embedder trigger and meta row in a process, and a pass is
        stored so the next process skips it. A check that could not decide (the embedder is
        down, or another writer changed the row) is not remembered and runs again. Call it
        with no write lock held.
        """
        probe = self._canary_probe
        trigger = probe.trigger() if probe is not None else None
        meta = self.get_meta() if trigger is not None else None
        if probe is None or trigger is None or meta is None:
            return None
        key = (trigger, meta["updated_at"])
        if self._canary_verdict is not None and self._canary_verdict[0] == key:
            return self._canary_verdict[1]
        decided = self._check_canary(probe, trigger, meta)
        if decided is None:
            return None
        row, mismatch = decided
        self._canary_verdict = ((trigger, row["updated_at"]), mismatch)
        return mismatch

    def _check_canary(
        self, probe: CanaryProbe, trigger: str, meta: StoreMeta
    ) -> tuple[StoreMeta, EmbeddingEngineChangedError | None] | None:
        """The meta row a verdict holds for and the verdict, or ``None`` when it cannot decide."""
        state = self.canary_state()
        if state is None:
            baseline = self._new_baseline(verified=False)
            stored = self._store_canary(meta, baseline) if baseline is not None else None
            if stored is None:
                return None
            if stored is not meta:
                log.warning(
                    "The embedding canary check starts now for this index. It has no verified "
                    "baseline: the engine that made the index is not known."
                )
            return stored, None
        if state.trigger == trigger:
            return meta, None
        vectors = self._embed_canaries(probe)
        if vectors is None:
            return None
        distance = canary_distance(state.vectors, vectors)
        if distance <= CANARY_MAX_DISTANCE:
            stored = self._store_canary(meta, CanaryState(state.vectors, trigger, state.verified))
            return (stored, None) if stored is not None else None
        return meta, EmbeddingEngineChangedError(
            model=meta["embedding_model"],
            dim=meta["embedding_dim"],
            distance=distance,
            verified=state.verified,
        )

    def last_canary_mismatch(self) -> EmbeddingEngineChangedError | None:
        """The stop this process last found for the current embedder and index, or ``None``.

        It embeds nothing and starts no engine, so a report can call it freely.
        """
        probe = self._canary_probe
        trigger = probe.trigger() if probe is not None else None
        meta = self.get_meta() if trigger is not None else None
        if meta is None or self._canary_verdict is None:
            return None
        key, mismatch = self._canary_verdict
        return mismatch if key == (trigger, meta["updated_at"]) else None

    def _store_canary(self, seen: StoreMeta, canary: CanaryState) -> StoreMeta | None:
        """Write *canary* into the meta row, which keeps the identity it already holds.

        Returns the row written, *seen* when the library cannot be written now, or ``None``
        when another writer changed the row since *seen*.
        """
        with _left_to_a_later_read("the canary check"), self._write_lock():
            meta = self.get_meta()
            if meta is None or meta["updated_at"] != seen["updated_at"]:
                return None
            self._write_meta_unlocked(
                embedding_model=meta["embedding_model"],
                embedding_dim=meta["embedding_dim"],
                canary=canary,
            )
            return self.get_meta()
        return seen

    def embedding_mismatch(self) -> EmbeddingModelMismatchError | None:
        """The verdict a report shows: the embedder name first, then the canary check."""
        return self.index_mismatch() or self.canary_mismatch()

    def ensure_servable(self) -> None:
        """Raise ``EmbeddingModelMismatchError`` when the index cannot answer cfg's embedder.

        Callers run it before they embed a query, so a switched model fails with the
        rebuild advice instead of a width error from its own vector. A store with no
        meta row has no verdict. Call it with no write lock held.
        """
        self.initialize_meta_if_legacy()
        self.canonicalize_meta_if_legacy()
        self._ensure_embedding_servable()

    def _ensure_embedding_servable(self) -> None:
        """Raise when the index and the embedder disagree. Call it with no write lock held."""
        mismatch = self.embedding_mismatch()
        if mismatch is not None:
            raise mismatch

    def _unstamped_width_mismatch(self) -> EmbeddingModelMismatchError | None:
        """The width drift of stored chunks that no meta row describes, or None."""
        if not self._has_chunks():
            return None
        width = self._chunks_width()
        if width == self._config.embedding_dim:
            return None
        return EmbeddingModelMismatchError(
            persisted_model=self._config.embedding_model,
            persisted_dim=width,
            current_model=self._config.embedding_model,
            current_dim=self._config.embedding_dim,
        )

    def _ensure_embedding_compat(self) -> None:
        """Raise when the persisted embedding identity drifts from cfg."""
        meta = self.get_meta()
        if meta is None:
            mismatch = self._unstamped_width_mismatch()
        else:
            mismatch = _meta_drift(meta, self._config.embedding_model, self._config.embedding_dim)
        if mismatch is not None:
            raise mismatch

    def _doc_prefix_is_stale(self) -> bool:
        """Whether the stored documents predate the embedding family's document prefix."""
        meta = self.get_meta()
        if meta is None:
            return False
        profile = resolve_embedding_profile(self._config.embedding_model)
        return bool(profile.doc_prefix) and meta["schema_version"] < profile.doc_prefix_since

    def _warn_stale_doc_prefix(self) -> None:
        """Warn once when the embedding family's document prefix postdates this store.

        Queries would carry the family prefix while stored documents do not;
        the mismatch degrades quality silently until a rebuild re-embeds. The
        check reads the metadata row, which the query path cannot pay per search.
        """
        if self._doc_prefix_warned:
            return
        self._doc_prefix_warned = True
        if not self._doc_prefix_is_stale():
            return
        self._doc_prefix_mismatch = True
        log.warning(
            "This index predates '%s' document prefixes: queries are prefixed "
            "but stored documents are not. Run `lilbee rebuild` to re-embed.",
            self._config.embedding_model,
        )

    def upgrade_progress(self) -> LibraryUpgradeEvent | None:
        """The upgrade that runs, timed to now, or None when none does."""
        upgrade = self._upgrade
        if upgrade is None:
            return None
        return upgrade.model_copy(update={"elapsed_s": time.monotonic() - self._upgrade_started})

    def _upgrade_warnings(self) -> list[HealthWarning]:
        """The warning of an upgrade that runs, or none."""
        upgrade = self.upgrade_progress()
        if upgrade is None:
            return []
        message = f"{UPGRADE_HEADLINE} {upgrade.text}"
        remedy = "Server requests answer 503 after 10 s. Try again when it ends."
        return [HealthWarning(code=WarningCode.LIBRARY_UPGRADING, message=message, remedy=remedy)]

    def _index_mismatch_warning(self) -> HealthWarning | None:
        """The stale-index degradation: the name check, then the last canary stop found.

        It embeds no canary, so a health probe never starts the embedding engine.
        """
        mismatch = self.index_mismatch() or self.last_canary_mismatch()
        if mismatch is None:
            return None
        if isinstance(mismatch, EmbeddingEngineChangedError):
            return HealthWarning(
                code=WarningCode.INDEX_EMBEDDING_MISMATCH,
                message=str(mismatch),
                remedy="Run "
                + remedy(Step.REBUILD, "`lilbee rebuild`")
                + ", or switch back to the earlier engine.",
            )
        return HealthWarning(
            code=WarningCode.INDEX_EMBEDDING_MISMATCH,
            message=(
                f"The index was built with embedding model '{mismatch.persisted_model}' "
                f"({mismatch.persisted_dim} dims), but '{mismatch.current_model}' "
                f"({mismatch.current_dim} dims) is configured, so search refuses it."
            ),
            remedy=(
                f"Rebuild the index under '{mismatch.current_model}', or switch the "
                f"embedding model back to '{mismatch.persisted_model}'."
            ),
        )

    def health_warnings(self) -> list[HealthWarning]:
        """Retrieval degradations a client should know about before it searches.

        A library that is not open reports only an upgrade that runs: opening it here
        would wait for that upgrade.
        """
        if self._db is None:
            return self._upgrade_warnings()
        warnings: list[HealthWarning] = []
        if (stale := self._index_mismatch_warning()) is not None:
            warnings.append(stale)
        if self._fts_degraded:
            warnings.append(
                HealthWarning(
                    code=WarningCode.FTS_UNAVAILABLE,
                    message=(
                        "Keyword search is unavailable, so answers are drawn from "
                        "vector similarity alone and exact terms may be missed."
                    ),
                    remedy="Run "
                    + remedy(Step.REBUILD, "`lilbee rebuild`")
                    + " to rebuild the search index.",
                )
            )
        table = self.open_table(CHUNKS_TABLE)
        indices = _index_registry(table, self._config.lancedb_dir) if table is not None else None
        if table is not None and indices is not None:
            dangling_scalar = _scalar_index_dangling(table, indices, self._config.lancedb_dir)
            if dangling_scalar:
                warnings.append(
                    HealthWarning(
                        code=WarningCode.SCALAR_INDEX_UNAVAILABLE,
                        message=(
                            "The scalar index on "
                            + ", ".join(dangling_scalar)
                            + " is missing its files, so filtered search is degraded."
                        ),
                        remedy="Run "
                        + remedy(Step.REBUILD, "`lilbee rebuild`")
                        + " to rebuild the search index.",
                    )
                )
        if self._doc_prefix_mismatch and not self._doc_prefix_is_stale():
            # The remedy is `lilbee rebuild`, which usually runs in another
            # process, so the query path's cached verdict outlives the fix.
            self._doc_prefix_mismatch = False
        if self._doc_prefix_mismatch:
            warnings.append(
                HealthWarning(
                    code=WarningCode.EMBEDDING_PREFIX_MISMATCH,
                    message=(
                        f"This index predates '{self._config.embedding_model}' document "
                        "prefixes: queries are prefixed but stored documents are not, "
                        "so retrieval is less accurate."
                    ),
                    remedy="Run "
                    + remedy(Step.REBUILD, "`lilbee rebuild`")
                    + " to re-embed the documents.",
                )
            )
        return warnings

    def assert_embedding_compatible(self) -> None:
        """Run the full embedding-identity gate (legacy init, canonicalize, check).

        Mirrors the gate ``search`` applies. Callers that write under a fresh
        embedder (import) use this to fail before any destructive work when the
        store was built by a different model.
        """
        self.initialize_meta_if_legacy()
        self.canonicalize_meta_if_legacy()
        self._ensure_embedding_servable()

    def _needs_canonical_meta_rewrite(
        self, meta: StoreMeta | None, current_model: str, current_dim: int
    ) -> bool:
        """True iff *meta* is the legacy form and refs-compatible with current cfg."""
        if meta is None or meta["embedding_model"] == current_model:
            return False
        return refs_compatible(
            meta["embedding_model"], current_model, meta["embedding_dim"], current_dim
        )

    def canonicalize_meta_if_legacy(self) -> bool:
        """Rewrite a legacy bare-repo ``_meta`` row to the canonical full ref.

        Pre-canonical lilbee persisted only ``<org>/<repo>`` in
        ``_meta.embedding_model``. The current code persists the full
        ``<org>/<repo>/<filename>.gguf``. When the two refer to the same
        model under :func:`refs_compatible` but differ as raw strings, the
        meta row is rewritten so the legacy name never surfaces. Returns
        ``True`` on write; ``False`` when missing, already canonical, or
        incompatible (the gate handles incompatibility).
        """
        current_model = self._config.embedding_model
        current_dim = self._config.embedding_dim
        if not self._needs_canonical_meta_rewrite(self.get_meta(), current_model, current_dim):
            return False
        with self._write_lock():
            meta = self.get_meta()  # re-read under the lock for racing callers
            if not self._needs_canonical_meta_rewrite(meta, current_model, current_dim):
                return False
            assert meta is not None  # filtered above  # noqa: S101
            log.info(
                "Migrating legacy embedding ref in store meta: %r -> %r",
                meta["embedding_model"],
                current_model,
            )
            self._write_meta_unlocked(embedding_model=current_model, embedding_dim=current_dim)
            return True

    def get_db(self) -> LanceDBConnection:
        """The open library; the first call opens it, and upgrades it when it is older."""
        db = self._db
        if db is None:
            with self._open_lock:
                db = self._open_held()
        return db

    @property
    def is_open(self) -> bool:
        """Whether the library is open, so a call needs no open or upgrade first."""
        return self._db is not None

    def open_in_background(self) -> None:
        """Open the library on a daemon thread; ``wait_for_open`` waits from this call on.

        An open that already runs is left to finish: its waiters wait for it.
        """
        if not self._open_lock.acquire(blocking=False):
            return
        threading.Thread(target=self._open_then_release, name="library-open", daemon=True).start()

    def wait_for_open(self, timeout: float) -> bool:
        """Wait up to *timeout* seconds for another thread to open the library.

        Return False when the open is still running at the deadline.
        """
        if not self._open_lock.acquire(timeout=timeout):
            return False
        self._open_lock.release()
        return True

    def _open_then_release(self) -> None:
        """Open the library, then free the open lock ``open_in_background`` took."""
        try:
            self._open_held()
        finally:
            self._open_lock.release()

    def _open_held(self) -> LanceDBConnection:
        """The library, opened unless it is open. Caller holds the open lock."""
        if self._db is not None:
            return self._db
        from lancedb.db import LanceDBConnection

        self._config.lancedb_dir.mkdir(parents=True, exist_ok=True)
        db = LanceDBConnection(
            str(self._config.lancedb_dir), read_consistency_interval=READ_CONSISTENCY_INTERVAL
        )
        if self._upgrade_needed(db):
            self._upgrade_library(db)
        self._repair_owed = _needs_repair(db) and not self._repaired_at_open(db)
        self._db = db
        return db

    def _repaired_at_open(self, db: LanceDBConnection) -> bool:
        """Repair the tables of *db*; False when the library cannot be written now."""
        try:
            with write_lock(self._config.lancedb_dir, _READ_LOCK_TIMEOUT):
                _repair_tables(db)
        except _CANNOT_WRITE as exc:
            log.warning(
                "The library is open for reading, and the next write updates it first. %s", exc
            )
            return False
        return True

    def _repair_unlocked(self, db: LanceDBConnection) -> None:
        """Run the repair the open could not write. Caller holds the write lock."""
        try:
            _repair_tables(db)
        except _CANNOT_WRITE as exc:
            raise library_not_writable(self._config.lancedb_dir, exc) from exc
        self._repair_owed = False

    def _upgrade_needed(self, db: LanceDBConnection) -> bool:
        """Whether *db* is keyed by path, keeps the older record files, or keys a row by label."""
        return self._other_upgrade_needed(db) or _holds_label_keys(db, self._locations())

    def _other_upgrade_needed(self, db: LanceDBConnection) -> bool:
        """Whether *db* needs an upgrade step other than storing the locations."""
        return (
            _upgrade_pending(db)
            or _held_unmigrated(db, self._config.data_root)
            or _lacks_failed_pages(db)
            or bool(legacy_crawl_files(self._config.data_dir))
            or self._drafts_unkeyed()
        )

    def _upgrade_library(self, db: LanceDBConnection) -> None:
        """Upgrade *db* under the write lock, waiting for it without a deadline, and report it."""
        self._upgrade_started = time.monotonic()
        try:
            self._record_upgrade_running()
            with ExitStack() as held:
                waited = False
                try:
                    held.enter_context(write_lock(self._config.lancedb_dir, timeout=0.0))
                except LockTimeoutError:
                    waited = True
                    self._report_upgrade(UpgradePhase.WAITING)
                    held.enter_context(write_lock(self._config.lancedb_dir, timeout=None))
                    self._report_upgrade(UpgradePhase.TABLE)
                # Another process can have upgraded it during the wait.
                other = self._other_upgrade_needed(db)
                if other or _holds_label_keys(db, self._locations()):
                    # A run that only stores locations has no table step to announce it.
                    if not waited and not other:
                        self._report_upgrade(UpgradePhase.TABLE)
                    self._upgrade_unlocked(db)
        except BaseException:
            self._report_upgrade(UpgradePhase.FAILED)
            raise
        self._report_upgrade(UpgradePhase.DONE)

    def _upgrade_unlocked(self, db: LanceDBConnection) -> None:
        """Run each step of the upgrade that *db* still needs. Caller holds the write lock."""
        held = _held_unmigrated(db, self._config.data_root)
        if held:
            _add_held_columns(db)
        _add_failed_pages_column(db)
        if _upgrade_pending(db):
            self._migrate_unlocked(db)
            self._record_upgrade_running()
        _repair_tables(db)
        if held:
            self._import_held_unlocked(db)
        if legacy_crawl_files(self._config.data_dir):
            import_legacy_crawl_files(db, self._config.data_dir)
        _fill_locations(db, self._locations())
        if self._drafts_unkeyed():
            self._key_wiki_drafts_unlocked(db)

    def _wiki_drafts_dir(self) -> Path:
        return self._config.data_root / self._config.wiki_dir / _WIKI_DRAFTS_SUBDIR

    def _drafts_unkeyed(self) -> bool:
        """Whether a wiki draft waits for the upgrade to record its source ids."""
        done = (self._config.lancedb_dir / _WIKI_DRAFTS_KEYED_NAME).exists()
        return not done and next(self._wiki_drafts_dir().rglob("*.md"), None) is not None

    def _key_wiki_drafts_unlocked(self, db: LanceDBConnection) -> None:
        """Record the source ids in each wiki draft that names none, then mark it done.

        Reads ``_sources`` through *db*: the open holds the lock the public lookups take.
        The mark goes last, so a run that was killed is finished by the next open.
        """
        key_drafts(self._wiki_drafts_dir(), lambda names: _keyed_ids(db, names))
        marker = self._config.lancedb_dir / _WIKI_DRAFTS_KEYED_NAME
        try:
            write_private_text(marker, uuid.uuid4().hex)
        except OSError as exc:
            log.warning("Cannot write %s (%s): the next open keys the drafts again", marker, exc)

    def _record_upgrade_running(self) -> None:
        """Record the upgrade as running with no table in hand, without reporting an event."""
        self._upgrade = LibraryUpgradeEvent(phase=UpgradePhase.TABLE)

    def _report_upgrade(self, phase: UpgradePhase, step: _TableStep | None = None) -> None:
        """Pass *phase* to the reporter, timed from the upgrade's start; record it while it runs."""
        event = LibraryUpgradeEvent(
            phase=phase,
            elapsed_s=time.monotonic() - self._upgrade_started,
            **({} if step is None else step._asdict()),
        )
        self._upgrade = event if event.running else None
        self._on_upgrade(EventType.LIBRARY_UPGRADE, event)

    def _migrate_unlocked(self, db: LanceDBConnection) -> None:
        """Key every table by ``source_id``. Caller holds the write lock.

        Each step reads the table's columns, and the stamp reads ``_meta``, so a
        run that was killed is finished by the next one. An existing source takes
        the md5 of its path as its id. A store stamped 2 is stamped 3 at the end; a
        store stamped 1 predates the document prefix, and keeps 1 so that the
        stale-prefix warning still names it.
        """
        names = table_names(db)
        steps = _upgrade_steps(db, names)
        keyed = [(name, _PATH_KEY_BY_TABLE[name]) for name, _ in steps if name != SOURCES_TABLE]
        rows: dict[str, int] = {}
        done = 0
        # LanceDB adds a column one fragment at a time: each table's runs on its own thread
        # from the start, and its path column goes once its every path has a source row.
        # Only this thread reports, in table order, so the count of tables done only rises.
        with ThreadPoolExecutor(len(_PATH_KEY_COLUMNS), _UPGRADE_THREAD_PREFIX) as pool:
            added = [pool.submit(_add_source_id, db, name, column) for name, column in keyed]
            for name, table in steps:
                rows[name] = table.count_rows()
                work = TableWork.UPDATING if name == SOURCES_TABLE else TableWork.CHECKING
                step = _TableStep(work, _UPGRADE_TABLES[name], rows[name], done, len(steps))
                self._report_upgrade(UpgradePhase.TABLE, step)
                if name == SOURCES_TABLE:
                    _migrate_sources_table(table)
                    done += 1
                else:
                    self._hold_missing_paths(db, table, _PATH_KEY_BY_TABLE[name])
            for (name, column), column_added in zip(keyed, added, strict=True):
                step = _TableStep(
                    TableWork.ADDING_IDS, _UPGRADE_TABLES[name], rows[name], done, len(steps)
                )
                self._report_upgrade(UpgradePhase.TABLE, step)
                column_added.result()
                opened = dict(steps)[name]
                opened.checkout_latest()
                opened.drop_columns([column])
                done += 1
        meta = open_committed(db, META_TABLE)
        if meta is not None:
            meta.update(
                where="schema_version >= 2", values={"schema_version": KEYED_SCHEMA_VERSION}
            )
        log.info("Keyed the library at %s by source id", self._config.lancedb_dir)

    def _import_held_unlocked(self, db: LanceDBConnection) -> None:
        """Move the held-out records of the older files into ``_sources``, then delete them.

        Gives each recorded name its record in one commit; a row that holds an
        indexed document takes no removal. Lock held. The files go last; an open
        killed before then imports the same records again onto the same rows.
        """
        sources = ensure_table(db, SOURCES_TABLE, _sources_schema())
        root = self._config.data_root
        writes = [
            _SourceWrite(name, SourceType.DOCUMENT, record=record)
            for name, record in read_legacy_records(root).items()
        ]
        self._put_sources_unlocked(sources, writes, keep_documents=True)
        remove_legacy_files(root)
        log.info("Moved the held-out file records of %s into the index", root)

    def _hold_missing_paths(self, db: LanceDBConnection, table: LanceTable, column: str) -> None:
        """Give each key in *column* of *table* no source row of its class holds a row. Lock held.

        A wiki page, or a removed source a citation names, gets one under the id the
        column's key and type give, so no key is lost when the column goes.
        """
        sources = ensure_table(db, SOURCES_TABLE, _sources_schema())
        writes = [
            _SourceWrite(key, kind, new_id=_wiki_id(key) if _is_wiki(kind) else _md5(key))
            for key, kind in _keys_missing_from(sources, table, column)
        ]
        self._put_sources_unlocked(sources, writes)

    def open_table(self, name: str) -> LanceTable | None:
        """Open a table if it exists, otherwise return None."""
        return open_committed(self.get_db(), name)

    def ensure_fts_index(self, *, blocking: bool = True, force: bool = False) -> None:
        """Create the chunks FTS index, or run ``optimize()`` once it exists.

        ``optimize()`` folds newly added rows into the FTS index and also
        runs LanceDB's default compaction + version pruning (default prune
        window: 7 days). Work scales with recent deltas rather than total
        chunk count, so large corpora no longer pay the full
        ``create_index(config=FTS(), replace=True)`` rebuild cost on every sync.
        The optimize runs once the table gathered 10 small fragments or 1000 unindexed rows,
        or at once with ``force=True`` (publish flow).

        ``blocking=False`` (the search path) marks an existing index ready
        without the lock and skips maintenance when another process holds it
        or the filesystem cannot lock, so a long concurrent ingest cannot stall
        or fail a query. An unusable
        index registry never counts as an existing index.
        """
        probe = self.open_table(CHUNKS_TABLE)
        if probe is None:
            return
        indices = _index_registry(probe, self._config.lancedb_dir)
        if indices is not None and _has_fts_index(indices):
            self._fts_ready = True
            self._mark_fts_ready = _has_fts_index(indices, _STRUCTURE_COLUMN)
        try:
            with self._index_build_lock(blocking):
                self._ensure_fts_index_unlocked(force=force)
        except _UPKEEP_SKIPPED as exc:
            if blocking:
                raise
            log.debug("Skipped FTS index maintenance: %s", exc)

    def _ensure_fts_index_unlocked(self, *, force: bool = False) -> None:
        """Body of ``ensure_fts_index``. Caller holds ``write_lock()``."""
        table = self.open_table(CHUNKS_TABLE)
        if table is None:
            return
        try:
            table = self._with_structure_column(table)
            indices = _index_registry(table, self._config.lancedb_dir)
            if indices is None:
                self._repair_fts_registry(table)
                return
            if _has_fts_index(indices):
                self._fts_ready = True
                try:
                    # One optimize folds new rows into every index on the table.
                    if _optimize_when_due(table, force=force):
                        log.debug("FTS index optimized on '%s'", CHUNKS_TABLE)
                        if _index_registry(table, self._config.lancedb_dir) is None:
                            # Suspected producer of an index without files; unconfirmed.
                            self._repair_fts_registry(table)
                            return
                except Exception as exc:
                    if _is_fts_position_overflow(exc):
                        # Positional indexes overflow on optimize(); rebuild
                        # positionless once.
                        self._rebuild_fts(table, "a positional index overflowed on optimize()")
                    else:
                        log.warning(
                            "FTS optimize() failed; the existing index still serves hybrid search",
                            exc_info=True,
                        )
            else:
                # Positionless: with_position=True overflows LanceDB's list
                # encoding on optimize(), and nothing issues phrase queries.
                table.create_index(_CHUNK_COLUMN, config=self._fts_config(), replace=False)
                self._fts_ready = True
                log.debug("FTS index created on '%s'", CHUNKS_TABLE)
            # Only the opt-in title arm needs the title index.
            if self._config.title_search:
                self._ensure_title_fts_unlocked(table)
            self._ensure_mark_fts_unlocked(table)
        except Exception:
            log.debug("FTS index ensure failed (empty table?)", exc_info=True)

    def _with_structure_column(self, table: LanceTable) -> LanceTable:
        """*table*, reopened through the chunk-table setup when it has no structure column."""
        return table if _STRUCTURE_COLUMN in table.schema.names else self._chunks_table()

    def _ensure_mark_fts_unlocked(self, table: LanceTable) -> None:
        """Create the structure-mark FTS index when the column has none. Caller holds the lock.

        Failure leaves the table without the index, so a query ranks marked chunks as any other.
        """
        indices = _listed_indices(table)
        if indices is None:
            return
        if _has_fts_index(indices, _STRUCTURE_COLUMN):
            self._mark_fts_ready = True
            return
        try:
            table.create_index(_STRUCTURE_COLUMN, config=_mark_fts_config(), replace=False)
            self._mark_fts_ready = True
            log.debug("Structure FTS index created on '%s'", CHUNKS_TABLE)
        except Exception:
            log.warning(
                "Structure FTS index creation failed; marked chunks keep their full-text rank",
                exc_info=True,
            )

    def _ensure_title_fts_unlocked(self, table: LanceTable) -> None:
        """Create the title FTS index when the column exists. Caller holds ``write_lock()``.

        Failure never blocks the chunk index: the title arm feature-detects the
        index per query, so a store without it simply searches without titles.
        """
        indices = _index_registry(table, self._config.lancedb_dir)
        if indices is None:
            self._repair_fts_registry(table)
            return
        if _TITLE_COLUMN not in table.schema.names or _has_fts_index(indices, _TITLE_COLUMN):
            self._title_fts_ready = _has_fts_index(indices, _TITLE_COLUMN)
            return
        try:
            # Positionless for the same reason as the chunk index.
            table.create_index(_TITLE_COLUMN, config=self._fts_config(), replace=False)
            self._title_fts_ready = True
            log.debug("Title FTS index created on '%s'", CHUNKS_TABLE)
        except Exception:
            # Only reached with title_search enabled, so a silent failure means
            # the user's opted-in title arm quietly does nothing. Warn, don't hide.
            log.warning(
                "Title FTS index creation failed; the title-search arm will "
                "contribute nothing until it can be built",
                exc_info=True,
            )

    def ensure_title_fts_index(self, *, blocking: bool = True) -> None:
        """Build the title FTS index for a title_search toggle after startup.

        Without this, a process that latched ``_fts_ready`` before the toggle
        never builds the index and the title arm stays silently dead until the
        next ingest or restart.
        """
        table = self.open_table(CHUNKS_TABLE)
        if table is None:
            return
        indices = _index_registry(table, self._config.lancedb_dir)
        if indices is not None and _has_fts_index(indices, _TITLE_COLUMN):
            self._title_fts_ready = True
            return
        try:
            with self._index_build_lock(blocking):
                self._ensure_title_fts_unlocked(table)
        except _UPKEEP_SKIPPED as exc:
            if blocking:
                raise
            log.debug("Skipped title FTS build: %s", exc)

    def _rebuild_fts(self, table: LanceTable, reason: str) -> None:
        """Replace the FTS indexes with fresh positionless ones. Caller holds the lock.

        The one-shot remediation for an index built ``with_position=True`` that
        overflows on every ``optimize()``. The title index is rebuilt too when
        the title arm is enabled.
        """
        try:
            table.create_index(_CHUNK_COLUMN, config=self._fts_config(), replace=True)
            if self._config.title_search and _TITLE_COLUMN in table.schema.names:
                table.create_index(_TITLE_COLUMN, config=self._fts_config(), replace=True)
            table.create_index(_STRUCTURE_COLUMN, config=_mark_fts_config(), replace=True)
            self._mark_fts_ready = True
            log.warning("Rebuilt the FTS index because %s", reason)
        except Exception:
            log.warning(
                "Positionless FTS rebuild failed; the existing index still serves",
                exc_info=True,
            )

    def _repair_fts_registry(self, table: LanceTable) -> list[IndexConfig] | None:
        """Rebuild the chunks FTS indexes when the registry is ``None``. Caller holds the lock.

        ``None`` means the listing raised or an FTS index lost its files.
        Each FTS index (chunk text, plus title when the title arm is on) is
        rebuilt with ``replace=True`` in its own try. The registry is then
        read once more; the directory check on a readable listing decides
        whether a scalar or vector index needs its own rebuild.

        Returns the registry after the rebuild, ``None`` (logged once) when
        it is still unusable.
        """
        columns = [_CHUNK_COLUMN]
        if self._config.title_search and _TITLE_COLUMN in table.schema.names:
            columns.append(_TITLE_COLUMN)
        if _STRUCTURE_COLUMN in table.schema.names:
            columns.append(_STRUCTURE_COLUMN)
        for column in columns:
            try:
                config = _mark_fts_config() if column == _STRUCTURE_COLUMN else self._fts_config()
                table.create_index(column, config=config, replace=True)
            except Exception:
                if column == _STRUCTURE_COLUMN:
                    self._mark_fts_ready = False
                log.warning(
                    "Could not rebuild the FTS index on '%s.%s'", table.name, column, exc_info=True
                )
                continue
            log.warning(
                "Rebuilt the FTS index on '%s.%s' because an FTS index is unusable",
                table.name,
                column,
            )
            if column == _CHUNK_COLUMN:
                self._fts_ready = True
            elif column == _TITLE_COLUMN:
                self._title_fts_ready = True
            else:
                self._mark_fts_ready = True
        indices = _index_registry(table, self._config.lancedb_dir)
        if indices is None:
            log.warning(
                "The index registry on '%s' is still unusable after the FTS rebuild; "
                "run `lilbee rebuild` to rebuild the search index",
                table.name,
            )
        return indices

    # Tables and (column, index_type) pairs the query path filters by.
    # chunk_concepts serves the concept boost (ConceptGraph._chunk_concepts_from);
    # without its index every boosted query full-scans the table. The partly
    # read index serves the status query (partly_read_sources).
    _SCALAR_TARGETS: tuple[tuple[str, tuple[tuple[str, ScalarIndexType], ...]], ...] = (
        (CHUNKS_TABLE, ((_SOURCE_ID, "BTREE"), (_CHUNK_TYPE, "BITMAP"))),
        (CHUNK_CONCEPTS_TABLE, ((_SOURCE_ID, "BTREE"),)),
        (SOURCES_TABLE, ((_PARTLY_READ, "BITMAP"),)),
    )

    def ensure_scalar_indexes(self, *, blocking: bool = True) -> None:
        """Build scalar indexes on the columns lilbee filters by.

        ``source`` and ``chunk_type`` predicates run as prefilters (LanceDB's
        default), but without an index each is a full-table scan. Readiness
        latches only when every target table exists and is covered, so a table
        created later (chunk_concepts under serve ordering) still gets its
        index on a following call. A table whose scalar index lost its files
        counts as pending, so the build step replaces it. A table whose index
        registry is unusable keeps readiness unlatched until the FTS path
        repairs it. The lock is taken only
        when there is something to build; ``blocking=False`` (the search path)
        skips the build when another process holds it or the filesystem cannot
        lock, instead of stalling or failing the query.
        """
        pending = []
        complete = True
        for name, columns in self._SCALAR_TARGETS:
            table = self.open_table(name)
            if table is None:
                complete = False
                continue
            indices = _index_registry(table, self._config.lancedb_dir)
            if indices is None:
                # The FTS path repairs an unusable registry; check again then.
                complete = False
                continue
            names = table.schema.names
            dangling = _scalar_index_dangling(table, indices, self._config.lancedb_dir)
            needs_build = any(
                c in names and (not _has_scalar_index(indices, c) or c in dangling)
                for c, _ in columns
            )
            if needs_build:
                pending.append((name, columns))
        if not pending:
            self._scalar_ready = complete
            return
        try:
            with self._index_build_lock(blocking):
                for name, columns in pending:
                    self._ensure_scalar_index_on(name, columns)
            self._scalar_ready = complete
        except _UPKEEP_SKIPPED as exc:
            if blocking:
                raise
            log.debug("Skipped scalar index build: %s", exc)

    def _ensure_scalar_index_on(
        self, table_name: str, columns: tuple[tuple[str, ScalarIndexType], ...]
    ) -> None:
        """Build the given (column, index_type) scalar indexes on *table_name*.

        Caller holds ``write_lock()``. A registered index whose files are gone
        is replaced; nothing is built while the index registry is unusable.
        Each column gets its own try so one failure does not skip the rest; a
        failure on a populated table warns (the prefilter speedup is silently
        lost) while an empty table's is debug.
        """
        table = self.open_table(table_name)
        if table is None:
            return
        indices = _index_registry(table, self._config.lancedb_dir)
        if indices is None:
            return
        names = table.schema.names
        fail_level = logging.WARNING if table.count_rows() > 0 else logging.DEBUG
        dangling = _scalar_index_dangling(table, indices, self._config.lancedb_dir)
        for column, index_type in columns:
            if column not in names or (
                _has_scalar_index(indices, column) and column not in dangling
            ):
                continue
            try:
                table.create_scalar_index(column, index_type=index_type, replace=column in dangling)
                log.debug("Scalar (%s) index created on '%s.%s'", index_type, table_name, column)
            except Exception:
                log.log(
                    fail_level,
                    "Scalar index create failed on '%s.%s'",
                    table_name,
                    column,
                    exc_info=True,
                )

    def _create_vector_index(self, table: LanceTable) -> None:
        """Build the IVF_PQ index on the vector column, replacing any existing one."""
        from lancedb.index import IvfPq

        table.create_index("vector", config=IvfPq(distance_type=_VECTOR_METRIC), replace=True)

    def ensure_vector_index(self, *, force: bool = False) -> bool:
        """Build or refresh the ANN vector index when the corpus is large enough.

        Below ``cfg.ann_index_threshold`` (or when it is 0) the store keeps exact
        flat search, which is faster and exact for small vaults and is all a
        laptop needs. Once an index exists, ``optimize()`` folds new rows in once the
        table gathered 10 small fragments or 1000 unindexed rows, or at once with ``force=True``.
        Pass ``force=True`` to build regardless of the threshold (publish flow).
        An unusable index registry gets its FTS repair first, and a registered
        index whose files are gone is rebuilt instead of optimized. Returns
        True when an index was created, refreshed, or rebuilt, False when none was.
        """
        with self._write_lock():
            table = self.open_table(CHUNKS_TABLE)
            if table is None:
                return False
            indices = _index_registry(table, self._config.lancedb_dir)
            if indices is None:
                indices = self._repair_fts_registry(table)
                if indices is None:
                    return False
            if _vector_index_dangling(table, indices, self._config.lancedb_dir):
                return self._rebuild_dangling_vector_index(table)
            if _has_vector_index(indices):
                return self._refresh_vector_index(table, force=force)
            if not force and not self._vector_index_due(table.count_rows()):
                return False
            return self._build_vector_index(table)

    def _refresh_vector_index(self, table: LanceTable, *, force: bool) -> bool:
        """Optimize the chunks table when due; say if it ran. Caller holds the lock."""
        if not _optimize_when_due(table, force=force):
            return False
        log.debug("Vector index optimized on '%s'", CHUNKS_TABLE)
        if _index_registry(table, self._config.lancedb_dir) is None:
            # Repair in the same step when the prune dropped FTS files.
            self._repair_fts_registry(table)
        return True

    def _rebuild_dangling_vector_index(self, table: LanceTable) -> bool:
        """Replace a registered vector index whose files are gone. Caller holds the lock."""
        try:
            self._create_vector_index(table)
        except Exception:
            log.warning(
                "Could not rebuild the vector index on '%s' whose files are missing",
                CHUNKS_TABLE,
                exc_info=True,
            )
            return False
        log.warning("Rebuilt the vector index on '%s' because its files are missing", CHUNKS_TABLE)
        return True

    def _build_vector_index(self, table: LanceTable) -> bool:
        """Build the first vector index, warning on failure. Caller holds the lock."""
        try:
            self._create_vector_index(table)
            log.info("Vector ANN index created on '%s'", CHUNKS_TABLE)
            return True
        except Exception:
            log.warning(
                "Vector ANN index build failed on '%s' at %d rows; search falls back "
                "to exact flat scan, which is slow at this scale. Free up memory/disk "
                "and re-run to rebuild the index.",
                CHUNKS_TABLE,
                table.count_rows(),
                exc_info=True,
            )
            return False

    def _add_chunks_unlocked(
        self,
        records: list[dict],
        chunk_settings: Mapping[str, Any] | None = None,
    ) -> int:
        """Add chunk records and return the count. Caller must hold ``write_lock()``."""
        embedding_model = self._config.embedding_model
        embedding_dim = self._config.embedding_dim
        self._ensure_embedding_compat()
        self._fts_ready = False
        self._mark_fts_ready = False
        self._scalar_ready = False
        if not records:
            return 0
        _check_vector_dims(records, embedding_dim)
        ids = self._ensure_ids_unlocked(
            (record["source"], source_type_of(record[_CHUNK_TYPE])) for record in records
        )
        table = self._chunks_table()
        keyed = _keyed(records, "source", ids)
        self._add_and_stamp_unlocked(
            lambda: table.add(_chunk_rows(table, keyed)),
            embedding_model,
            embedding_dim,
            chunk_settings,
        )
        return len(records)

    def add_chunks(
        self, records: list[dict], chunk_settings: Mapping[str, Any] | None = None
    ) -> int:
        """Add chunk records to the store. Returns count added.

        Raises ``EmbeddingModelMismatchError`` if the persisted ``_meta`` row was
        written under a different embedding model than the current ``cfg``. On the
        first write to a fresh store, ``_meta`` is initialized from the current cfg.
        *chunk_settings* are the settings the records were cut with; the library
        records them when it holds no record yet.

        The gate runs inside the write lock and uses a single cfg snapshot so a
        concurrent ``set_embedding_model`` cannot slip a write in past a stale
        compatibility check.
        """
        self._ensure_embedding_servable()
        with self._write_lock_then_baseline(verified=True):
            return self._add_chunks_unlocked(records, chunk_settings)

    def replace_chunks(self, source: str, chunk_type: ChunkType, records: list[dict]) -> int:
        """Replace *source*'s chunk rows of *chunk_type* with *records* under one write lock.

        Same compatibility and dimension gates as :meth:`add_chunks`, both run
        before the delete so a rejected write leaves the existing rows in place.
        The lock serializes writers; delete and add are separate commits, so a
        concurrent reader can briefly see the rows absent, and callers retry on
        a crash between the two. A delete failure propagates, following the same
        rule as :meth:`_delete_rows_of_unlocked`: swallowed, the caller would
        read a success-shaped result over rows still describing the old body.
        Returns the count added.
        """
        self._ensure_embedding_servable()
        with self._write_lock_then_baseline(verified=True):
            self._ensure_embedding_compat()
            _check_vector_dims(records, self._config.embedding_dim)
            source_id = self._ensure_ids_unlocked([(source, source_type_of(chunk_type))])[source]
            table = self._chunks_table()
            table.delete(f"{_SOURCE_ID} = '{source_id}' AND {_chunk_type_predicate(chunk_type)}")
            return self._add_chunks_unlocked(records)

    def bm25_probe(
        self, query_text: str, top_k: int = 5, chunk_type: ChunkType | None = None
    ) -> list[SearchChunk]:
        """Quick BM25-only search for confidence checking. Returns up to top_k results.

        When *chunk_type* is set, only chunks of that type ("raw" or "wiki") are returned.
        """
        table = self.open_table(CHUNKS_TABLE)
        if table is None:
            return []
        if not self._fts_ready:
            self.ensure_fts_index(blocking=False)
        if not self._fts_ready:
            return []
        try:
            rows = _exact_rows(table, query_text, top_k, chunk_type, demote=self._mark_fts_ready)
            results = self._with_paths(_id_chunks(rows))
            norms = normalized_bm25([r.bm25_score or 0.0 for r in results])
            return [
                r.model_copy(update={"score": norm}) for r, norm in zip(results, norms, strict=True)
            ]
        except Exception:
            log.debug("BM25 probe failed", exc_info=True)
            return []

    def search(
        self,
        query_vector: Vector,
        top_k: int | None = None,
        max_distance: float | None = None,
        query_text: str | None = None,
        chunk_type: ChunkType | None = None,
    ) -> list[SearchChunk]:
        """Search for similar chunks. Hybrid when FTS available, else vector-only.

        Results with distance > max_distance are filtered out (vector-only path).
        Pass max_distance=0 to disable filtering.
        When *chunk_type* is set, only chunks of that type ("raw" or "wiki") are returned.

        Raises ``EmbeddingModelMismatchError`` if the persisted ``_meta`` row was
        written under a different embedding model than the current ``cfg``.
        """
        if top_k is None:
            top_k = self._config.top_k
        if max_distance is None:
            max_distance = self._config.max_distance
        table = self.open_table(CHUNKS_TABLE)
        if table is None:
            return []
        self.ensure_servable()
        self._warn_stale_doc_prefix()

        if not self._scalar_ready:
            # A serve-only store never ran ingest, where scalar indexes are
            # built; without them the source/chunk_type prefilters full-scan.
            self.ensure_scalar_indexes(blocking=False)
            # A repair replaces indexes; the handle must see the new versions.
            table.checkout_latest()

        if query_text:
            hits = self._keyword_arm(
                table, query_text, query_vector, top_k, max_distance, chunk_type
            )
            if hits is not None:
                return self._with_paths(hits)

        indices = _index_registry(table, self._config.lancedb_dir)
        try:
            rows = self._vector_arm(
                table,
                query_vector,
                top_k * self._config.candidate_multiplier,
                chunk_type,
                indices,
            )
        except Exception:
            # A dead scalar index fails the prefilter; the next query re-verifies.
            self._scalar_ready = False
            raise
        log.debug(
            "Vector search: query=%r, candidates=%d, max_distance=%.2f",
            query_text or "vector-only",
            len(rows),
            max_distance,
        )
        if rows:
            log.debug("Top 5 distances: %s", [r.distance for r in rows[:5]])
        results = self._filter_and_rerank(rows, query_vector, top_k, max_distance)
        return [
            r.model_copy(
                update={"score": vector_similarity(r.distance) if r.distance is not None else 0.0}
            )
            for r in self._with_paths(results)
        ]

    def _keyword_arm(
        self,
        table: LanceTable,
        query_text: str,
        query_vector: Vector,
        top_k: int,
        max_distance: float,
        chunk_type: ChunkType | None,
    ) -> list[SearchChunk] | None:
        """Hybrid results, or None when keyword search cannot serve this query and
        the caller must fall back to vector-only.

        Owns the keyword-search health the endpoint reports. An index that will
        not build and an index that fails mid-query drop every query to vector
        recall alike, so both stamp the flag, and a working index clears it.
        """
        if not self._fts_ready:
            self.ensure_fts_index(blocking=False)
            table.checkout_latest()
        if self._config.title_search and not self._title_fts_ready:
            self.ensure_title_fts_index(blocking=False)
        if not self._fts_ready:
            # An empty corpus has nothing to index and nothing to degrade.
            self._fts_degraded = self._has_chunks()
            return None
        try:
            hits = self._hybrid_search(
                table, query_text, query_vector, top_k, max_distance, chunk_type
            )
        except Exception:
            # Falling back changes recall characteristics for the query;
            # a corpus-wide FTS breakage must not present as silence.
            self._fts_degraded = True
            # A dead scalar index fails the same way; the next query re-verifies.
            self._scalar_ready = False
            log.warning("Hybrid search failed, falling back to vector-only", exc_info=True)
            return None
        self._fts_degraded = False
        return hits

    def _vector_arm(
        self,
        table: LanceTable,
        query_vector: Vector,
        limit: int,
        chunk_type: ChunkType | None,
        indices: list[IndexConfig] | None,
    ) -> list[SearchChunk]:
        """Vector-arm candidates with the ANN recall recovery applied.

        When ``chunk_type`` is set, the predicate is pushed into the query so
        the limit applies *after* the type filter; post-filtering would
        silently starve wiki-only queries whose matches live past the window.
        """
        query = table.search(query_vector).distance_type(_VECTOR_METRIC)
        if indices is None or _has_vector_index(indices):
            # IVF_PQ is lossy; probe more partitions and refine against full
            # vectors so recall stays close to the exact flat scan. An unusable
            # registry may hide the index, and the tuning is harmless on a flat scan.
            query = query.nprobes(_ann_nprobes(table.count_rows()))
            query = query.refine_factor(_ANN_REFINE_FACTOR)
        if chunk_type:
            query = query.where(_chunk_type_predicate(chunk_type))
        return _id_chunks(_stable_top(table, query, limit, _DISTANCE_COLUMN, ascending=True))

    def _with_paths(self, results: list[SearchChunk]) -> list[SearchChunk]:
        """*results* with the path of each source in place of its id, in one lookup."""
        paths = self.source_paths({r.source for r in results})
        return [
            r.model_copy(update={"source": paths[r.source]}) for r in results if r.source in paths
        ]

    def _fts_arm(
        self,
        table: LanceTable,
        query_text: str,
        limit: int,
        chunk_type: ChunkType | None,
    ) -> list[SearchChunk]:
        """BM25-arm candidates over the chunk text."""
        rows = _lexical_rows(table, query_text, limit, chunk_type, demote=self._mark_fts_ready)
        return _id_chunks(rows)

    def _title_arm(
        self,
        table: LanceTable,
        query_text: str,
        limit: int,
        chunk_type: ChunkType | None,
        indices: list[IndexConfig] | None,
    ) -> list[SearchChunk]:
        """One BM25 row per document whose title matches, in title-relevance order.

        Every chunk of a document carries the same title, so all of its chunks
        tie on BM25 and a plain ``limit`` would return an arbitrary tie-ordered
        subset of a single document. Instead this over-fetches, collapses each
        source to one deterministic representative (its first chunk), and returns
        the top *limit* documents ordered by title score -- so "a query naming a
        document by title surfaces its chunks" holds as one stable row per doc.
        With ``filter_structural_chunks`` on, the representative is the first
        chunk that is not a table of contents or cover page; a document with no
        such chunk keeps its first chunk.

        Empty when the store predates the title column or its FTS index (old
        indexes keep working), when the index registry is unusable, and on
        any query-time failure: the optional
        title arm must never take down the healthy chunk arm, so its failure
        degrades to no-titles, mirroring ``bm25_probe``.
        """
        if indices is None or not _has_fts_index(indices, _TITLE_COLUMN):
            return []
        # Every chunk of one document ties on title BM25, so a fixed window can
        # fill up with a single long document's chunks and starve every other
        # title-matching document. Widen the fetch until enough distinct
        # documents surface, the matches run out, or the ceiling is hit.
        fetch = max(limit * _TITLE_FETCH_FACTOR, _TITLE_MIN_FETCH)
        while True:
            try:
                hits = _lexical_rows(
                    table,
                    query_text,
                    fetch,
                    chunk_type,
                    column=_TITLE_COLUMN,
                    demote=self._mark_fts_ready,
                )
            except Exception:
                log.debug("Title arm search failed; contributing no title rows", exc_info=True)
                return []
            best = _title_representatives(
                _id_chunks(hits), skip_structural=self._config.filter_structural_chunks
            )
            if len(best) >= limit or len(hits) < fetch or fetch >= _TITLE_FETCH_CEILING:
                break
            fetch = min(fetch * 4, _TITLE_FETCH_CEILING)
        ordered = sorted(best.values(), key=lambda r: (-(r.bm25_score or 0.0), r.source))
        return ordered[:limit]

    def _hybrid_search(
        self,
        table: LanceTable,
        query_text: str,
        query_vector: Vector,
        top_k: int,
        max_distance: float,
        chunk_type: ChunkType | None = None,
    ) -> list[SearchChunk]:
        """Multi-arm retrieval fused by weighted reciprocal rank; the fused ordering is final.

        A vector arm and a chunk-BM25 arm always run; a title-BM25 arm joins
        when ``cfg.title_search`` is on. Each row's fused score is the
        weight-normalized sum of its arm contributions: the vector arm has
        weight 1.0, the lexical arm ``cfg.lexical_fusion_weight`` (scaled per
        query when ``cfg.adaptive_fusion`` is on), the title arm
        ``cfg.title_search_weight``. So a row a single peaked arm is certain
        about scores that arm's share of the total weight, not a fixed 0.5.

        Each arm fetches exactly ``top_k`` rows. Deeper pools measurably hurt
        rank fusion by flooding the fused top-k with both-arm mediocrity and
        burying single-arm certainty (lexical identifier hits above all). No
        MMR runs here: lexical passages are often mutually similar, which MMR
        penalizes, trading relevant hits for off-topic neighbors.

        Title rows carry ``bm25_score``, so a title match counts as lexical
        support for the distance exemption like any other lexical hit.
        """
        indices = _index_registry(table, self._config.lancedb_dir)
        title_rows: list[SearchChunk] = []
        if self._config.title_search:
            title_rows = self._title_arm(table, query_text, top_k, chunk_type, indices)
        vector_rows = self._vector_arm(table, query_vector, top_k, chunk_type, indices)
        base_lexical_weight = self._config.lexical_fusion_weight
        base_title_weight = self._config.title_search_weight
        lexical_weight = base_lexical_weight
        title_weight = base_title_weight
        if self._config.adaptive_fusion:
            # Quiet the lexical arms per query by vector confidence. The title
            # arm is lexical too, so the same factor scales it.
            scale = adaptive_weight_scale(vector_rows, self._config.adaptive_fusion_margin)
            lexical_weight = base_lexical_weight * scale
            title_weight = base_title_weight * scale
        fused = fuse_arms(
            vector_rows,
            self._fts_arm(table, query_text, top_k, chunk_type),
            title_rows,
            lexical_weight=lexical_weight,
            title_weight=title_weight,
        )
        fused = _drop_unsupported_far_rows(fused, max_distance)
        return fused[:top_k]

    def _filter_and_rerank(
        self,
        results: list[SearchChunk],
        query_vector: Vector,
        top_k: int,
        max_distance: float,
    ) -> list[SearchChunk]:
        """Apply the configured distance filter, then MMR-rerank down to top_k."""
        if max_distance > 0:
            before = len(results)
            if self._config.adaptive_threshold:
                results = self._adaptive_filter(results, top_k, max_distance)
                filter_name = "adaptive"
            else:
                results = self._fixed_filter(results, max_distance)
                filter_name = "fixed"
            log.debug(
                "After %s filter: %d/%d results, threshold=%.2f",
                filter_name,
                len(results),
                before,
                max_distance,
            )
        if len(results) > top_k:
            results = mmr_rerank(query_vector, results, top_k, self._config.mmr_lambda)
        return results

    def _adaptive_filter(
        self, results: list[SearchChunk], top_k: int, initial_threshold: float
    ) -> list[SearchChunk]:
        """Widen cosine distance threshold when too few results.
        Inspired by grantflow's (grantflow-ai/grantflow) adaptive retrieval
        pattern which widens thresholds on recursive retry. Step size and
        cap are configurable via ``self._config.adaptive_threshold_step``.

        Pre-sorts results by distance for a single-pass cutoff search.
        Step size is ``self._config.adaptive_threshold_step`` (default 0.2).
        """
        cap = max(initial_threshold, _MAX_THRESHOLD)
        step = self._config.adaptive_threshold_step

        sorted_results = sorted(results, key=_get_distance)

        threshold = initial_threshold
        for _ in range(_MAX_FILTER_ITERATIONS):
            if threshold > cap:
                break
            cutoff = _count_within_threshold(sorted_results, threshold)
            if cutoff >= top_k:
                return sorted_results[:cutoff]
            threshold += step
        # Final pass at cap
        cutoff = _count_within_threshold(sorted_results, cap)
        return sorted_results[:cutoff]

    def _fixed_filter(self, results: list[SearchChunk], threshold: float) -> list[SearchChunk]:
        """Simple fixed threshold filter - keep only results within distance threshold."""
        return [r for r in results if _get_distance(r) <= threshold]

    def add_entities(self, records: list[dict]) -> int:
        """Append typed entity rows; creates the table on first write.

        Additive to the store: existing tables and schemas are untouched, and
        stores without this table behave as if nothing was ever extracted.
        """
        if not records:
            return 0
        from lilbee.retrieval.entities.schema import _entities_schema

        with self._write_lock():
            ids = self._ensure_ids_unlocked(_documents(record["source"] for record in records))
            table = ensure_table(self.get_db(), ENTITIES_TABLE, _entities_schema())
            table.add(_keyed(records, "source", ids))
            return len(records)

    def entity_schema_state(self) -> EntitySchemaState | None:
        """The persisted entity schema row, or ``None`` when never induced.

        The schema is machine state induced from the corpus and lives inside
        the index, so it travels with the data. A row written before the
        document count was recorded reads as 0 (corpus size unknown).
        """
        table = self.open_table(ENTITY_SCHEMA_TABLE)
        if table is None:
            return None
        rows = table.search().limit(None).to_list()
        if not rows:
            return None
        # One row by contract; take the newest if a rewrite ever left a stale one.
        row = max(rows, key=lambda r: r["updated_at"])
        return EntitySchemaState(
            schema_json=str(row["schema_json"]),
            applied=bool(row["applied"]),
            source_count=int(row.get("source_count") or 0),
            updated_at=str(row["updated_at"]),
        )

    def save_entity_schema(self, schema_json: str, *, applied: bool, source_count: int) -> None:
        """Overwrite the single persisted entity schema row."""
        with self._write_lock():
            row = {
                "schema_json": schema_json,
                "applied": applied,
                "source_count": source_count,
                "updated_at": datetime.now(UTC).isoformat(),
            }
            self.get_db().create_table(
                ENTITY_SCHEMA_TABLE, [row], schema=_entity_schema_state_schema(), mode="overwrite"
            )

    def mark_entity_schema_applied(self) -> None:
        """Record that a full extraction pass completed under the stored schema."""
        state = self.entity_schema_state()
        if state is None:
            return
        self.save_entity_schema(
            state["schema_json"], applied=True, source_count=state["source_count"]
        )

    def entity_value_counts(self, entity_type: str) -> tuple[int, int]:
        """(mentions, distinct normalized values) for one entity type.

        Full scan by design: a count is a corpus property. Streaming batches
        keep memory flat at any corpus size.
        """
        table = self.open_table(ENTITIES_TABLE)
        if table is None:
            return 0, 0
        mentions = 0
        values: set[str] = set()
        arrow = table.to_arrow().select(["type", "normalized_value"])
        for batch in arrow.to_batches(max_chunksize=_TERM_SCAN_BATCH_ROWS):
            types = batch.column("type").to_pylist()
            vals = batch.column("normalized_value").to_pylist()
            for t_, v in zip(types, vals, strict=True):
                if t_ == entity_type:
                    mentions += 1
                    values.add(v)
        return mentions, len(values)

    def entity_association_counts(self, counted: str, grouped_by: str) -> dict[str, int]:
        """Distinct *counted*-type values co-occurring with each *grouped_by* value.

        Co-occurrence is per chunk: two entities extracted from the same
        ``(source, chunk_index)`` are associated. This is the GROUP BY that
        answers "how many X is each Y associated with".
        """
        table = self.open_table(ENTITIES_TABLE)
        if table is None:
            return {}
        per_chunk: dict[tuple[str, int], tuple[set[str], set[str]]] = {}
        arrow = table.to_arrow().select(["type", "normalized_value", _SOURCE_ID, _CHUNK_INDEX])
        for batch in arrow.to_batches(max_chunksize=_TERM_SCAN_BATCH_ROWS):
            rows = zip(
                batch.column("type").to_pylist(),
                batch.column("normalized_value").to_pylist(),
                batch.column(_SOURCE_ID).to_pylist(),
                batch.column(_CHUNK_INDEX).to_pylist(),
                strict=True,
            )
            for t_, v, src, idx in rows:
                if t_ not in (counted, grouped_by):
                    continue
                counted_vals, group_vals = per_chunk.setdefault((src, idx), (set(), set()))
                (counted_vals if t_ == counted else group_vals).add(v)
        associations: dict[str, set[str]] = {}
        for counted_vals, group_vals in per_chunk.values():
            for group_value in group_vals:
                associations.setdefault(group_value, set()).update(counted_vals)
        return {k: len(v) for k, v in sorted(associations.items())}

    def count_term_mentions(self, term: str) -> tuple[int, int]:
        """(matching chunks, distinct matching sources) for a case-insensitive
        substring scan of the WHOLE chunks table.

        This is deliberately a full scan, not a top-k search: a count is a
        corpus property, and any retrieval shortcut undercounts it. Streaming
        Arrow batches keeps the working set to one batch of text at a time,
        so cost is linear in corpus size and memory stays flat.
        """
        table = self.open_table(CHUNKS_TABLE)
        if table is None:
            return 0, 0
        needle = term.lower()
        chunk_hits = 0
        sources: set[str] = set()
        arrow = table.to_arrow().select([_SOURCE_ID, "chunk"])
        for batch in arrow.to_batches(max_chunksize=_TERM_SCAN_BATCH_ROWS):
            texts = batch.column("chunk").to_pylist()
            names = batch.column(_SOURCE_ID).to_pylist()
            for name, text in zip(names, texts, strict=True):
                if text and needle in text.lower():
                    chunk_hits += 1
                    sources.add(name)
        return chunk_hits, len(sources)

    def chunk_batches(
        self,
        columns: list[str],
        batch_rows: int,
        *,
        source_ids: Collection[str] | None = None,
    ) -> Iterator[list[Mapping[str, Any]]]:
        """Every chunk row in batches of *batch_rows*, for *columns*; ``source`` is the path.

        With *source_ids*, only the chunks of those sources.
        """
        table = self.open_table(CHUNKS_TABLE)
        if table is None or (source_ids is not None and not source_ids):
            return
        paths = self._all_source_paths()
        read = [_SOURCE_ID if column == "source" else column for column in columns]
        query = table.search()
        if source_ids is not None:
            query = query.where(f"{_SOURCE_ID} IN ({_in_list(sorted(source_ids))})")
        arrow = query.select(read).limit(None).to_arrow()
        for batch in arrow.to_batches(max_chunksize=batch_rows):
            rows: list[Mapping[str, Any]] = list(_pathed(batch.to_pylist(), "source", paths))
            yield rows

    def _all_source_paths(self) -> dict[str, str]:
        """The path of every source row, by id."""
        table = self.open_table(SOURCES_TABLE)
        if table is None:
            return {}
        rows = table.search().select([_SOURCE_ID, _PATH]).limit(None).to_list()
        name = self._locations().name
        return {row[_SOURCE_ID]: name(row[_PATH]) for row in rows}

    def count_chunks(self) -> int:
        """Total chunks in the store."""
        table = self.open_table(CHUNKS_TABLE)
        return table.count_rows() if table is not None else 0

    def get_chunks_by_source(self, source: str, source_type: SourceType) -> list[SearchChunk]:
        """Return every chunk of the source named *source* that has *source_type*.

        The database does the filtering, so only the matching rows are read.
        A query failure raises rather than falling back to a whole-table scan:
        a document's chunks are a bounded read, and the scan that would rescue
        it costs the entire index, vectors included, in memory.
        """
        return self._chunks_of(source, source_type, "1 = 1")

    def _chunks_of(self, source: str, source_type: SourceType, predicate: str) -> list[SearchChunk]:
        """The chunk rows of *source* with *source_type* that *predicate* also matches."""
        table = self.open_table(CHUNKS_TABLE)
        source_id = self.source_ids([source], source_type).get(source)
        if table is None or source_id is None:
            return []
        query = table.search().where(f"{_SOURCE_ID} = '{source_id}' AND {predicate}")
        rows = _pathed(query.limit(None).to_list(), "source", {source_id: source})
        return [SearchChunk(**row) for row in rows]

    def get_chunks_by_indices(
        self, source: str, source_type: SourceType, indices: Sequence[int]
    ) -> list[SearchChunk]:
        """Return the chunks of *source* of *source_type* at the positions *indices*.

        Rows come back in ``chunk_index`` order; indices past either end of
        the document are simply absent from the result. Filtering happens in
        the database for the same reason as :meth:`get_chunks_by_source`:
        neighbor expansion runs once per hit source per query, so a
        whole-table rescue would spike memory on the hottest path there is.
        """
        if not indices:
            return []
        wanted = ", ".join(str(int(i)) for i in indices)
        rows = self._chunks_of(source, source_type, f"chunk_index IN ({wanted})")
        return sorted(rows, key=lambda c: c.chunk_index)

    def _delete_rows_of_unlocked(self, source_ids: Iterable[str]) -> None:
        """Delete the rows the sources *source_ids* hold in every per-source table.

        Caller must hold ``write_lock()``. One ``IN`` delete per table covers
        every source, so a batched flush pays a constant number of predicate
        deletes instead of one set per document. A delete failure propagates:
        swallowed, it would leave every flushed file silently stale; raised,
        the flush fails and the files replan on the next sync.
        """
        quoted = _in_list(source_ids)
        if not quoted:
            return
        for name in _PER_SOURCE_TABLES:
            table = self.open_table(name)
            if table is not None:
                table.delete(f"{_SOURCE_ID} IN ({quoted})")

    def delete_by_source(self, source: str, source_type: SourceType) -> None:
        """Delete the chunks and page texts of *source* of *source_type*."""
        with self._write_lock():
            self._delete_rows_of_unlocked(self.source_ids([source], source_type).values())
        self._invalidate_source_cache()

    def add_page_texts(self, records: list[dict]) -> int:
        """Add per-page text rows (no vectors). Returns count added."""
        if not records:
            return 0
        with self._write_lock():
            ids = self._ensure_ids_unlocked(_documents(record["source"] for record in records))
            table = ensure_table(self.get_db(), PAGE_TEXTS_TABLE, _page_texts_schema())
            table.add(_keyed(records, "source", ids))
        return len(records)

    def get_page_texts(self, source: str | None = None) -> list[PageTextRecord]:
        """Return per-page text rows, all or for a single *source*."""
        arrow = self.page_texts_arrow(source)
        return cast("list[PageTextRecord]", arrow.to_pylist())

    def page_texts_arrow(self, source: str | None = None) -> pa.Table:
        """Return per-page text rows as an Arrow table in a single scan.

        The columnar sibling of :meth:`get_page_texts`: the whole set stays in
        Arrow, with no per-row Python objects. The export reads it a batch at a
        time through :meth:`page_texts_batches` instead. Empty with the canonical
        schema when the table or *source* is empty.
        """
        table = self.open_table(PAGE_TEXTS_TABLE)
        if table is None:
            return self._shown_page_texts(_page_texts_schema().empty_table())
        return self._shown_page_texts(self._page_texts_query(table, source).limit(None).to_arrow())

    def page_texts_schema(self) -> pa.Schema:
        """The schema of the tables :meth:`page_texts_arrow` returns."""
        return self._shown_page_texts(_page_texts_schema().empty_table()).schema

    def page_texts_batches(
        self, source: str | None = None, batch_size: int = 10_000
    ) -> Iterator[pa.Table]:
        """Yield per-page text rows as Arrow tables of at most *batch_size* rows.

        The streaming sibling of :meth:`page_texts_arrow`, in storage order. The
        scan reads one batch at a time, so a caller that writes each batch before
        it asks for the next never holds the whole table. Yields nothing when the
        table or *source* is empty.
        """
        table = self.open_table(PAGE_TEXTS_TABLE)
        if table is None:
            return
        reader = self._page_texts_query(table, source).limit(None).to_batches(batch_size)
        for batch in reader:
            yield self._shown_page_texts(pa.Table.from_batches([batch]))

    def _page_texts_query(self, table: LanceTable, source: str | None) -> LanceQueryBuilder:
        """The page-text scan of *table*, narrowed to *source* when one is named."""
        query = table.search().select(_page_texts_schema().names)
        if source is not None:
            source_id = self.source_ids([source], SourceType.DOCUMENT).get(source, "")
            query = query.where(f"{_SOURCE_ID} = '{escape_sql_string(source_id)}'")
        return query

    def _shown_page_texts(self, arrow: pa.Table) -> pa.Table:
        """*arrow* with each source id replaced by its shown name; rows with no source drop."""
        ids = arrow.column(_SOURCE_ID).to_pylist()
        paths = self.source_paths(ids)
        shown = pa.array([paths.get(key) for key in ids], pa.utf8())
        return arrow.set_column(0, "source", shown).filter(pc.is_valid(shown))

    def sources_arrow(self) -> pa.Table:
        """Return each tracked source's extraction metadata as an Arrow table.

        The columnar sibling of :meth:`get_sources`, keyed by ``source`` so it
        joins straight onto the page-text table. ``get_sources`` builds a dict per
        source, which on a corpus of millions of single-page documents costs more
        than the text being exported.
        """
        import pyarrow as pa

        table = self.open_table(SOURCES_TABLE)
        columns = ["source", *SourceMeta._fields]
        if table is None:
            return pa.schema([pa.field(name, pa.utf8()) for name in columns]).empty_table()
        query = table.search().where(_LISTED).select([_PATH, *SourceMeta._fields])
        arrow = query.limit(None).to_arrow().rename_columns(columns)
        name = self._locations().name
        shown = pa.array([name(path) for path in arrow.column("source").to_pylist()], pa.utf8())
        arrow = arrow.set_column(0, "source", shown)
        if pc.count_distinct(arrow.column("source")).as_py() == arrow.num_rows:
            return arrow
        # One row per source, so a caller joining on it cannot fan out. A doubled
        # row would otherwise multiply every page it owns. Last wins; single-threaded
        # because that is the only execution mode with an ordered aggregate.
        grouped = arrow.group_by("source", use_threads=False).aggregate(
            [(name, "last") for name in SourceMeta._fields]
        )
        renamed = grouped.rename_columns(
            [name.removesuffix("_last") for name in grouped.schema.names]
        )
        return renamed.select(columns)

    def wiki_chunk_sources(self) -> set[str]:
        """Return the distinct sources of the chunk rows written by the wiki layer."""
        table = self.open_table(CHUNKS_TABLE)
        if table is None:
            return set()
        rows = table.search().where(_WIKI_CHUNK).select([_SOURCE_ID]).limit(None).to_list()
        return set(self.source_paths(row[_SOURCE_ID] for row in rows).values())

    def wiki_pages_citing(self, paths: Iterable[str]) -> set[str]:
        """The wiki pages whose citations cite a source at or below one of *paths*."""
        table = self.open_table(CITATIONS_TABLE)
        roots = set(paths)
        if table is None or not roots:
            return set()
        rows = table.search().select([_SOURCE_ID, "wiki_source"]).limit(None).to_list()
        cited = self.source_paths(row[_SOURCE_ID] for row in rows)
        return {
            row["wiki_source"]
            for row in rows
            if row[_SOURCE_ID] in cited and _at_or_below(cited[row[_SOURCE_ID]], roots)
        }

    def wiki_citations_by_page(self) -> dict[str, list[CitationRecord]]:
        """Every citation, naming its source by path, under the wiki page that holds it."""
        table = self.open_table(CITATIONS_TABLE)
        if table is None:
            return {}
        by_page: dict[str, list[CitationRecord]] = {}
        for record in self._shown_citations(table.search().limit(None).to_list()):
            by_page.setdefault(record["wiki_source"], []).append(record)
        return by_page

    def wiki_citation_sources(self) -> set[str]:
        """Return the distinct wiki_source values present in the citations table."""
        table = self.open_table(CITATIONS_TABLE)
        if table is None:
            return set()
        rows = table.search().select(["wiki_source"]).limit(None).to_list()
        return {row["wiki_source"] for row in rows}

    def get_sources(
        self,
        *,
        search: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        newest_first: bool = False,
    ) -> list[SourceRecord]:
        """Return source records, filtered by *search* and sliced by offset/limit.

        With *newest_first* the store sorts by ingest time, latest first, and by path
        among equal times, so each offset names the same row on every read. Without it
        the rows come in storage order, and a caller that pages should not rely on it.
        """
        table = self.open_table(SOURCES_TABLE)
        if table is None:
            return []
        locations = self._locations()
        query = table.search().where(_listed_matching(search, locations))
        if newest_first:
            from lancedb.query import ColumnOrdering

            query = query.order_by(
                [
                    ColumnOrdering(column_name="ingested_at", ascending=False),
                    ColumnOrdering(column_name=_PATH),
                ]
            )
        if offset:
            query = query.offset(offset)
        return [_source_record(row, locations) for row in query.limit(limit).to_list()]

    def source_hashes(self) -> set[str]:
        """The file hash of every listed source; a closed library is read and stays closed."""
        db = self._db
        if db is None:
            if not self._config.lancedb_dir.is_dir():
                return set()
            from lancedb.db import LanceDBConnection

            db = LanceDBConnection(str(self._config.lancedb_dir))
        table = open_committed(db, SOURCES_TABLE)
        if table is None:
            return set()
        rows = table.search().where(_LISTED).select(["file_hash"]).limit(None).to_list()
        return {row["file_hash"] for row in rows}

    def source_names(self, term: str = "", *, limit: int) -> list[str]:
        """Up to *limit* listed source names holding *term* (a name only, never a title).

        Names that begin with *term* come first, then the others that hold it, so a
        short prefix still finds its match in a large library. Reads the name
        column alone, and at most twice *limit* rows.
        """
        table = self.open_table(SOURCES_TABLE)
        if table is None:
            return []
        locations = self._locations()

        def read(where: str, count: int) -> list[str]:
            query = table.search().where(where).select([_PATH]).limit(count)
            return [locations.name(row[_PATH]) for row in query.to_list()]

        if not term:
            return read(_LISTED, limit)
        first = read(f"{_LISTED} AND {locations.search_filter(term, _PATH, starts=True)}", limit)
        if len(first) >= limit:
            return first
        seen = set(first)
        rest = read(f"{_LISTED} AND {locations.search_filter(term, _PATH)}", limit)
        return [*first, *(name for name in rest if name not in seen)][:limit]

    def source_summary(self, newest: int) -> SourceSummary:
        """Totals over every listed source and the *newest* most recently ingested, in one pass.

        Reads six columns in batches and keeps only running totals and the
        current newest rows, so memory stays flat however many sources exist.
        The count of partly read sources comes from the same pass, so status
        lists them only when there is one.
        """
        total_chunks = 0
        documents = 0
        partly_read = 0
        kinds: Counter[str] = Counter()
        latest: list[SourceHead] = []
        sort_keys = [("ingested_at", "descending"), ("filename", "ascending")]
        for table in self._iter_source_batches(_SUMMARY_COLUMNS):
            documents += table.num_rows
            total_chunks += pc.sum(table.column("chunk_count")).as_py() or 0
            partly_read += pc.sum(table.column(_PARTLY_READ)).as_py() or 0
            for entry in pc.value_counts(table.column("source_type")).to_pylist():
                kinds[entry["values"]] += entry["counts"]
            top = table.take(pc.select_k_unstable(table, newest, sort_keys))
            latest.extend(_source_heads(top))
            latest.sort(key=lambda head: head["filename"])
            latest.sort(key=lambda head: head["ingested_at"], reverse=True)
            del latest[newest:]
        return SourceSummary(documents, total_chunks, dict(kinds), latest, partly_read)

    def partly_read_sources(self, limit: int) -> tuple[dict[str, list[FailedPage]], int]:
        """The first *limit* listed sources by name with pages whose OCR failed, and their count.

        The BITMAP index on the partly read column finds the rows, so the cost
        follows the number of partly read files, not the size of the library.
        The first query reads the path of each partly read row; the second goes
        through the same index and reads the failed pages of the *limit* rows listed.
        Rows written after the last index build or optimize are outside the
        index and are scanned.
        """
        table = self.open_table(SOURCES_TABLE)
        if table is None:
            return {}, 0
        where = f"{_PARTLY_READ} = true AND ({_LISTED})"
        found = table.search().where(where).select([_PATH]).limit(None).to_arrow()
        paths: list[str] = found.column(_PATH).to_pylist()
        if not paths:
            return {}, 0
        name = self._locations().name
        named = ((name(path), path) for path in paths)
        first = heapq.nsmallest(limit, named, key=itemgetter(0))
        shown = {path: shown_name for shown_name, path in first}
        listed = f"{_PARTLY_READ} = true AND {_PATH} IN ({_in_list(shown)})"
        query = table.search().where(listed).select([_PATH, _FAILED_PAGES]).limit(None)
        pages = {
            shown[row[_PATH]]: [failed_page_from_row(page) for page in row[_FAILED_PAGES]]
            for row in query.to_list()
        }
        return dict(sorted(pages.items())), len(paths)

    def iter_source_heads(self) -> Iterator[SourceHead]:
        """Every listed source, streamed in batches so no more than one batch is held."""
        for table in self._iter_source_batches(_HEAD_COLUMNS):
            yield from _source_heads(table)

    def _iter_source_batches(self, columns: list[str]) -> Iterator[pa.Table]:
        """The listed source rows in batches, each row's shown name as ``filename``."""
        table = self.open_table(SOURCES_TABLE)
        if table is None:
            return
        name = self._locations().name
        read = [_PATH if column == _OLD_PATH else column for column in columns]
        query = table.search().where(_LISTED).select(read).limit(None)
        for batch in query.to_batches(_SOURCE_SCAN_BATCH_ROWS):
            rows = pa.Table.from_batches([batch])
            at = rows.schema.get_field_index(_PATH)
            shown = pa.array([name(path) for path in rows.column(at).to_pylist()], pa.utf8())
            yield rows.set_column(at, _OLD_PATH, shown)

    def iter_source_records(
        self, keep: Callable[[str], bool] | None = None
    ) -> Iterator[list[SourceRecord]]:
        """The listed source records, in batches, of the rows whose filename *keep* accepts.

        A row *keep* refuses never becomes a Python object, so a caller holds one
        batch, or one slice of a large table. No *keep* accepts every row.
        """
        table = self.open_table(SOURCES_TABLE)
        if table is None:
            return
        locations = self._locations()
        query = table.search().where(_LISTED).limit(None)
        for batch in query.to_batches(_SOURCE_SCAN_BATCH_ROWS):
            rows = batch
            if keep is not None:
                names = [locations.name(path) for path in batch.column(_PATH).to_pylist()]
                rows = batch.filter(pa.array([keep(name) for name in names]))
            yield [_source_record(row, locations) for row in rows.to_pylist()]

    def get_sources_where(self, keep: Callable[[str], bool]) -> list[SourceRecord]:
        """Source records whose filename *keep* accepts, read in batches."""
        return [record for batch in self.iter_source_records(keep) for record in batch]

    def _named_and_members(self, names: Iterable[str]) -> tuple[set[str], dict[str, list[str]]]:
        """The listed sources among *names* and the sources under each as ``name/``, in one pass.

        Reads the name column in batches and keeps only the matches, so a
        remove holds no record of the library it does not remove.
        """
        wanted = set(names)
        known: set[str] = set()
        members: dict[str, list[str]] = {}
        table = self.open_table(SOURCES_TABLE)
        if table is None or not wanted:
            return known, members
        name = self._locations().name
        scan = table.search().where(_LISTED).select([_PATH]).limit(None)
        for batch in scan.to_batches(_SOURCE_SCAN_BATCH_ROWS):
            shown = [name(path) for path in batch.column(_PATH).to_pylist()]
            known.update(source for source in shown if source in wanted)
            for archive, found in _members_by_archive(wanted, shown).items():
                members.setdefault(archive, []).extend(found)
        known.update(member for found in members.values() for member in found)
        return known, members

    def missing_sources(self, names: Iterable[str]) -> set[str]:
        """The *names* that hold no source row, from one pass over the name column."""
        missing = set(names)
        table = self.open_table(SOURCES_TABLE)
        if table is None or not missing:
            return missing
        name = self._locations().name
        scan = table.search().where(_LISTED).select([_PATH]).limit(None)
        for batch in scan.to_batches(_SOURCE_SCAN_BATCH_ROWS):
            missing.difference_update(name(path) for path in batch.column(_PATH).to_pylist())
        return missing

    def sources_version(self) -> int | None:
        """The version of the source table now, or None when there is no table."""
        table = self.open_table(SOURCES_TABLE)
        return None if table is None else int(table.version)

    def sources_by_hash(self, hashes: Sequence[str], *, version: int) -> dict[str, list[str]]:
        """Document sources at *version* of the source table, by content hash, for *hashes*.

        A failed file counts at the hash it failed at.
        """
        found: dict[str, list[str]] = {}
        table = self.open_table(SOURCES_TABLE)
        if table is None:
            return found
        table.checkout(version)
        name = self._locations().name
        documents = f"{_SOURCE_TYPE} != '{SourceType.IMPORTED}' AND {_LISTED}"
        for start in range(0, len(hashes), _SOURCE_STAT_BATCH_ROWS):
            quoted = _in_list(hashes[start : start + _SOURCE_STAT_BATCH_ROWS])
            for column, where in (("file_hash", documents), (_HELD_HASH, _FAILED_ROW)):
                query = table.search().where(f"{column} IN ({quoted}) AND {where}")
                for row in query.select([_PATH, column]).limit(None).to_list():
                    found.setdefault(row[column], []).append(name(row[_PATH]))
        return found

    def sources_checkpoint(self) -> SourcesCheckpoint:
        """The time and the version of the source table, read under the write lock.

        A source row is stamped under that lock, so no row stamped before the
        time is committed later.
        """
        with self._write_lock():
            return SourcesCheckpoint(datetime.now(UTC).isoformat(), self.sources_version())

    def wiki_refreshed(self) -> SourcesCheckpoint | None:
        """The checkpoint up to which the wiki's page index covers the source rows.

        None with no record or an unreadable one: every source row is owed.
        An unreadable record is reported and deleted, so the next read is silent.
        """
        return self._read_checkpoint(_WIKI_REFRESHED_NAME, _WIKI_REFRESHED_UNREADABLE)

    def record_wiki_refreshed(self, checkpoint: SourcesCheckpoint) -> None:
        """Record that the wiki's page index covers the source rows up to *checkpoint*.

        A write that fails leaves the record as it was.
        """
        self._write_checkpoint(_WIKI_REFRESHED_NAME, checkpoint)

    def forget_wiki_refreshed(self) -> None:
        """Delete the record: the wiki's page index covers no source row."""
        (self._config.lancedb_dir / _WIKI_REFRESHED_NAME).unlink(missing_ok=True)

    def concepts_covered(self) -> SourcesCheckpoint | None:
        """The checkpoint up to which the concept graph covers the source rows.

        None with no record or an unreadable one: every source row is owed.
        An unreadable record is reported and deleted, so the next read is silent.
        """
        return self._read_checkpoint(_CONCEPTS_COVERED_NAME, _CONCEPTS_COVERED_UNREADABLE)

    def record_concepts_covered(self, checkpoint: SourcesCheckpoint) -> None:
        """Record that the concept graph covers the source rows up to *checkpoint*.

        A write that fails leaves the record as it was.
        """
        self._write_checkpoint(_CONCEPTS_COVERED_NAME, checkpoint)

    def forget_concepts_covered(self) -> None:
        """Delete the record: the concept graph covers no source row."""
        (self._config.lancedb_dir / _CONCEPTS_COVERED_NAME).unlink(missing_ok=True)

    def indexes_current(self) -> bool:
        """Whether the chunk table has its text index, its vector index when due, all up to date."""
        table = self.open_table(CHUNKS_TABLE)
        rows = 0 if table is None else table.count_rows()
        if table is None or not rows:
            return True
        indices = _index_registry(table, self._config.lancedb_dir)
        if indices is None or not _has_fts_index(indices):
            return False
        if not _has_vector_index(indices) and self._vector_index_due(rows):
            return False
        return not any(_unindexed_rows(table, idx.name) for idx in indices)

    def _vector_index_due(self, rows: int) -> bool:
        """Whether a chunk table of *rows* rows gets a vector index without a forced build."""
        threshold = self._config.ann_index_threshold
        return threshold > 0 and rows >= threshold

    def _read_checkpoint(self, name: str, unreadable: str) -> SourcesCheckpoint | None:
        """The checkpoint the record *name* beside the tables holds, or None.

        An unreadable record is reported with the message *unreadable* and deleted.
        """
        record = self._config.lancedb_dir / name
        try:
            fields = json.loads(record.read_text(encoding="utf-8"))
            version = fields["version"]
            return SourcesCheckpoint(str(fields["time"]), None if version is None else int(version))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning(unreadable, record, exc)
            # A record that cannot be deleted stays, and the next read reports it again.
            with suppress(OSError):
                record.unlink(missing_ok=True)
            return None

    def _write_checkpoint(self, name: str, checkpoint: SourcesCheckpoint) -> None:
        """Write *checkpoint* to the record *name* beside the tables."""
        write_private_text(self._config.lancedb_dir / name, json.dumps(checkpoint._asdict()))

    def sources_ingested_since(self, since: str) -> list[str]:
        """The filename of each source row written at or after *since*, an ISO time in UTC."""
        table = self.open_table(SOURCES_TABLE)
        if table is None:
            return []
        written = f"ingested_at >= '{escape_sql_string(since)}' AND {_LISTED}"
        query = table.search().where(written).select([_PATH])
        name = self._locations().name
        return [name(row[_PATH]) for row in query.limit(None).to_list()]

    def count_sources(self, *, search: str | None = None) -> int:
        """Count tracked sources matching *search* without materializing rows."""
        table = self.open_table(SOURCES_TABLE)
        if table is None:
            return 0
        count: int = table.count_rows(filter=_listed_matching(search, self._locations()))
        return count

    def _source_row(
        self,
        file_hash: str,
        chunk_count: int,
        source_type: SourceType,
        stat: SourceStat | None = None,
        meta: SourceMeta | None = None,
        ocr_page_failures: list[FailedPage] | None = None,
    ) -> dict:
        """The fields of one ``_sources`` row but its id and path; no stat reads as unknown.

        Absent extraction metadata and an empty list of failed pages persist as
        NULL, matching rows written before those columns existed.
        """
        meta = meta or SourceMeta()
        return {
            "file_hash": file_hash,
            # Stamped under the write lock that commits the row: sources_checkpoint relies on it.
            "ingested_at": datetime.now(UTC).isoformat(),
            "chunk_count": chunk_count,
            _SOURCE_TYPE: source_type,
            "size_bytes": stat.size_bytes if stat else SOURCE_STAT_UNKNOWN,
            "mtime_ns": stat.mtime_ns if stat else SOURCE_STAT_UNKNOWN,
            "stat_captured_ns": stat.captured_ns if stat else SOURCE_STAT_UNKNOWN,
            "title": meta.title or None,
            "authors": meta.authors or None,
            "created_at": meta.created_at or None,
            _FAILED_PAGES: [asdict(page) for page in ocr_page_failures or []] or None,
            _PARTLY_READ: bool(ocr_page_failures),
            **dict.fromkeys(_HELD_COLUMNS),
        }

    def _placeholder_row(self, source_type: SourceType) -> dict:
        """The fields of a row that only names a source: a wiki page, or a source held out."""
        row = self._source_row("", 0, source_type)
        return row if _is_wiki(source_type) else {**row, _HELD_OUT: HeldOut.REMOVED}

    def _put_sources_unlocked(
        self, sources: LanceTable, writes: Iterable[_SourceWrite], *, keep_documents: bool = False
    ) -> dict[str, str]:
        """Put each of *writes* in *sources* in one merge on id; returns each name's id. Lock held.

        A write keeps the id of the row of its type class it finds at its key or the
        other form of its name, else takes its new id or a random one, and its row is
        stored at its key. With *keep_documents* a removal leaves a row that holds a
        document as it is.
        """
        writes = list(
            {(write.name, _is_wiki(write.source_type)): write for write in writes}.values()
        )
        locations = self._locations()
        found = _found_rows(sources, writes, locations) if writes else {}
        ids: dict[str, str] = {}
        rows: dict[str, dict[str, Any]] = {}
        for write in writes:
            held = found.get(write.name)
            ids[write.name] = held[_SOURCE_ID] if held else write.new_id or _new_source_id()
            row = self._written_row(write, held, keep_documents=keep_documents)
            if row is not None:
                path = locations.key(write.name, write.source_type)
                rows[ids[write.name]] = {**row, _SOURCE_ID: ids[write.name], _PATH: path}
        if rows:
            merge = sources.merge_insert(_SOURCE_ID).when_matched_update_all()
            merge = merge.when_not_matched_insert_all()
            merge.execute(pa.Table.from_pylist(list(rows.values()), schema=sources.schema))
        return ids

    def _written_row(
        self, write: _SourceWrite, found: dict[str, Any] | None, *, keep_documents: bool
    ) -> dict[str, Any] | None:
        """The fields *write* puts over the row it *found*; None when it changes nothing."""
        if write.record is None and write.fields is None and found is not None:
            return None
        base = write.fields if write.fields is not None else found
        row = dict(base) if base is not None else self._placeholder_row(write.source_type)
        if write.record is None:
            return row
        holds = found is not None and _holds_document(found)
        if keep_documents and holds and write.record.kind is HeldOut.REMOVED:
            return None
        return _held_row(row, write.record, holds_document=holds)

    def _sources_table(self) -> LanceTable:
        """Open or create ``_sources``.

        A table that names sources by id without a ``_sources`` beside it is what a
        rebuild that stopped after its first drop leaves: no path names its rows,
        so it goes before the new ``_sources`` comes.
        """
        db = self.get_db()
        names = table_names(db)
        if SOURCES_TABLE not in names:
            for name in (*_PER_SOURCE_TABLES, CITATIONS_TABLE):
                if name in names:
                    db.drop_table(name)
        return ensure_table(db, SOURCES_TABLE, _sources_schema())

    def _lookup(self, column: str, values: Iterable[str], other: str) -> dict[str, str]:
        """``{value: other}`` for the source rows whose *column* holds one of *values*."""
        return {row[column]: row[other] for row in self._rows_where(column, values, [other])}

    def _rows_where(
        self, column: str, values: Iterable[str], others: list[str]
    ) -> Iterator[dict[str, Any]]:
        """*column* and *others* of each source row whose *column* holds one of *values*."""
        table = self.open_table(SOURCES_TABLE)
        wanted = sorted(set(values))
        if table is None:
            return
        for start in range(0, len(wanted), _SOURCE_STAT_BATCH_ROWS):
            batch = _in_list(wanted[start : start + _SOURCE_STAT_BATCH_ROWS])
            query = table.search().where(f"{column} IN ({batch})").select([column, *others])
            yield from query.limit(None).to_list()

    def source_ids(self, paths: Iterable[str], source_type: SourceType) -> dict[str, str]:
        """The id of each of the names *paths* that a source row of *source_type* holds.

        A name finds its source at the key of each type of the class of *source_type*
        (a wiki page, or not), the class a write keeps one row per name in.
        """
        names = list(paths)
        types = [kind for kind in _READ_ORDER if _is_wiki(kind) == _is_wiki(source_type)]
        key = self._locations().key
        wanted = [((key(name, kind), kind), name) for kind in types for name in names]
        rows = self._rows_where(_PATH, {at[0] for at, _ in wanted}, [_SOURCE_TYPE, _SOURCE_ID])
        held = {(row[_PATH], row[_SOURCE_TYPE]): row[_SOURCE_ID] for row in rows}
        found: dict[str, str] = {}
        for at, name in wanted:
            if at in held:
                found.setdefault(name, held[at])
        return found

    def source_paths(self, source_ids: Iterable[str]) -> dict[str, str]:
        """The shown name of each of *source_ids* that a source row holds."""
        name = self._locations().name
        found = self._lookup(_SOURCE_ID, source_ids, _PATH)
        return {source_id: name(path) for source_id, path in found.items()}

    def web_titles(self, names: Iterable[str]) -> dict[str, str]:
        """The stored title of each crawled page among *names* that has one."""
        key = self._locations().key
        wanted = {key(name, SourceType.DOCUMENT): name for name in names if is_web_source(name)}
        if not wanted:
            return {}
        rows = self._rows_where(_PATH, wanted, [_SOURCE_TYPE, _TITLE_COLUMN])
        return {
            wanted[row[_PATH]]: row[_TITLE_COLUMN]
            for row in rows
            if row[_SOURCE_TYPE] == SourceType.DOCUMENT and row[_TITLE_COLUMN]
        }

    def keyed_source_ids(self, paths: Iterable[str]) -> dict[str, str]:
        """The id the keying of an older library gave each of *paths*, when a row holds it."""
        keyed = {path: _md5(path) for path in paths}
        held = self.source_paths(keyed.values())
        return {path: source_id for path, source_id in keyed.items() if source_id in held}

    def _ensure_ids_unlocked(self, sources: Iterable[tuple[str, SourceType]]) -> dict[str, str]:
        """The id of each named source of its type, adding a placeholder row where none is.

        Caller holds the lock.
        """
        writes = [_SourceWrite(name, source_type) for name, source_type in sources]
        return self._put_sources_unlocked(self._sources_table(), writes) if writes else {}

    def upsert_source(
        self,
        filename: str,
        file_hash: str,
        chunk_count: int,
        source_type: SourceType = SourceType.DOCUMENT,
        stat: SourceStat | None = None,
        meta: SourceMeta | None = None,
    ) -> None:
        """Add or update a source tracking record."""
        with self._write_lock():
            fields = self._source_row(file_hash, chunk_count, source_type, stat, meta)
            write = _SourceWrite(filename, source_type, fields)
            self._put_sources_unlocked(self._sources_table(), [write])
        self._invalidate_source_cache()

    def update_source_stats(self, backfills: list[SourceStatBackfill]) -> None:
        """Record size/mtime for already-tracked sources in batched locked writes."""
        if not backfills:
            return
        for start in range(0, len(backfills), _SOURCE_STAT_BATCH_ROWS):
            batch = backfills[start : start + _SOURCE_STAT_BATCH_ROWS]
            with self._write_lock():
                writes = [_stat_write(backfill) for backfill in batch]
                self._put_sources_unlocked(self._sources_table(), writes)
        self._invalidate_source_cache()

    def optimize_sources(self) -> None:
        """Compact the sources table once its per-flush upserts piled up enough small fragments."""
        with self._write_lock():
            table = self.open_table(SOURCES_TABLE)
            if table is None:
                return
            try:
                _optimize_when_due(table)
            except Exception:
                log.debug("Sources table optimize failed", exc_info=True)

    def write_chunks_batch(
        self,
        items: list[ChunkWrite],
        present: Callable[[str], bool] | None = None,
        chunk_settings: Mapping[str, Any] | None = None,
    ) -> int:
        """Write several documents' chunks in one locked transaction. Returns chunks added.

        One ``write_lock`` acquisition covers the batch's cleanup deletes, page
        texts, chunk add, and source upserts, so a reader never observes a
        half-applied batch. Page texts land after the cleanup and before the
        source rows, so a page-text failure leaves the rows stale and the files
        replan next sync; a document with no chunks still persists its page
        texts and source row. The embedding-identity gate and per-vector
        dimension check mirror ``add_chunks``; a dimension mismatch raises and
        the whole batch is rejected. Under the lock, an item whose source
        *present* says is gone is left out: a crawl that retired the file after
        the sync read it removes its source under this lock, so the source never
        comes back. *chunk_settings* are as :meth:`add_chunks` takes them.
        """
        if not items:
            return 0
        self._ensure_embedding_servable()
        with self._write_lock_then_baseline(verified=True, timeout=BATCH_LOCK_TIMEOUT):
            if present is not None:
                items = [it for it in items if present(it.source)]
                if not items:
                    return 0
            embedding_model = self._config.embedding_model
            embedding_dim = self._config.embedding_dim
            self._ensure_embedding_compat()
            self._fts_ready = False
            self._mark_fts_ready = False
            self._scalar_ready = False
            all_records = [rec for it in items for rec in it.records]
            _check_vector_dims(all_records, embedding_dim)
            db = self.get_db()
            self._refresh_key_indexes_unlocked(items, len(all_records))
            # A new source's row exists before its chunks, so a flush that stops
            # between them leaves rows the next flush of the file finds and deletes.
            ids = self._ensure_ids_unlocked((it.source, it.source_type) for it in items)
            self._delete_rows_of_unlocked([ids[it.source] for it in items if it.needs_cleanup])
            page_rows = [row for it in items for row in (it.page_texts or [])]
            if page_rows:
                table = ensure_table(db, PAGE_TEXTS_TABLE, _page_texts_schema())
                table.add(_keyed(page_rows, "source", ids))
            keyed = _keyed(all_records, "source", ids)
            self._add_chunk_records_unlocked(keyed, embedding_model, embedding_dim, chunk_settings)
            self._put_sources_unlocked(self._sources_table(), self._batch_source_writes(items))
        self._invalidate_source_cache()
        return len(all_records)

    def _refresh_key_indexes_unlocked(self, items: list[ChunkWrite], chunk_rows: int) -> None:
        """Keep the key index of each table this flush appends to current. Caller holds the lock."""
        flush_rows = {
            CHUNKS_TABLE: chunk_rows,
            PAGE_TEXTS_TABLE: sum(len(it.page_texts or []) for it in items),
            SOURCES_TABLE: len(items),
        }
        for name, column in _FLUSH_KEY_COLUMNS:
            table = self.open_table(name)
            if table is None or not flush_rows[name]:
                continue
            try:
                _refresh_key_index_unlocked(table, column, flush_rows[name])
            except Exception:
                self._report_key_index_failure(table, name, column)

    def _report_key_index_failure(self, table: LanceTable, name: str, column: str) -> None:
        """Warn once for a populated table whose key index cannot be refreshed, then at debug.

        The delete stays correct and scans the table, so every flush costs more
        as the table grows.
        """
        first = name not in self._key_index_warned and _holds_rows(table)
        if first:
            self._key_index_warned.add(name)
        log.log(
            logging.WARNING if first else logging.DEBUG,
            "Key index refresh failed on '%s.%s'; each write scans the table until it succeeds",
            name,
            column,
            exc_info=True,
        )

    def _add_chunk_records_unlocked(
        self,
        all_records: list[dict],
        embedding_model: str,
        embedding_dim: int,
        chunk_settings: Mapping[str, Any] | None,
    ) -> None:
        """Add the batch's chunk rows, writing meta on first use. Caller holds ``write_lock()``."""
        if not all_records:
            return
        table = self._chunks_table()
        self._add_and_stamp_unlocked(
            lambda: table.add(_chunk_rows(table, all_records)),
            embedding_model,
            embedding_dim,
            chunk_settings,
        )

    def _batch_source_writes(self, items: list[ChunkWrite]) -> list[_SourceWrite]:
        """One ``_sources`` row per batched document, of the type its item states."""
        return [
            _SourceWrite(
                it.source,
                it.source_type,
                self._source_row(
                    it.file_hash,
                    len(it.records),
                    it.source_type,
                    it.stat,
                    it.meta,
                    it.ocr_page_failures,
                ),
            )
            for it in items
        ]

    def _drop_source_rows_unlocked(self, source_ids: list[str]) -> None:
        """Delete the source rows of *source_ids*, holding out each that a citation names.

        A held-out row keeps the path of a removed source for the citations of it,
        and holds nothing out of a sync.
        """
        if not source_ids:
            return
        table = self._sources_table()
        cited = self._cited_ids(source_ids)
        if cited:
            where = f"{_SOURCE_ID} IN ({_in_list(cited)})"
            table.update(where=where, values_sql=_CITED_ONLY_SQL)
        self._drop_uncited_unlocked(table, source_ids, cited)

    def _cited_ids(self, source_ids: list[str]) -> set[str]:
        """The *source_ids* a citation row names."""
        table = self.open_table(CITATIONS_TABLE)
        if table is None:
            return set()
        query = table.search().where(f"{_SOURCE_ID} IN ({_in_list(source_ids)})")
        return {row[_SOURCE_ID] for row in query.select([_SOURCE_ID]).limit(None).to_list()}

    def delete_source(self, filename: str) -> None:
        """Remove a source file tracking record."""
        with self._write_lock():
            ids = self.source_ids([filename], SourceType.DOCUMENT)
            self._drop_source_rows_unlocked(list(ids.values()))
        self._invalidate_source_cache()

    def _remove_many_unlocked(
        self, names: list[str], held: Mapping[str, HeldRecord] | None = None
    ) -> None:
        """Delete the documents' rows and source records together; hold out each path in *held*.

        All deletes run under the caller's single ``write_lock()``; one
        ``IN`` delete per table covers the whole set. Each source row leaves every
        listing before any of its rows go, so a stop part way leaves a removal that
        the next sync finishes.
        """
        held = held or {}
        ids = self.source_ids(names, SourceType.DOCUMENT)
        kept = [ids[name] for name in ids if name not in held]
        # Held paths unlist in one write and the others in a second, both before any
        # row goes: a stop leaves no listed source with rows gone.
        self._hold_out_unlocked(held)
        self._unlist_unlocked(kept)
        self._delete_rows_of_unlocked(list(ids.values()))
        self._drop_source_rows_unlocked(kept)

    def _unlist_unlocked(self, source_ids: list[str]) -> None:
        """Take the source rows *source_ids* out of every listing, keeping the rows."""
        if source_ids:
            where = f"{_SOURCE_ID} IN ({_in_list(source_ids)})"
            self._sources_table().update(where=where, values_sql=_CITED_ONLY_SQL)

    def finish_removals(self) -> None:
        """Delete the rows a removed source still holds and drop each bare row no citation names.

        Each call reads every removed document row, counts per per-source table for
        each batch of them, and runs one citation query over the rows with no hold.
        """
        with self._write_lock():
            table = self.open_table(SOURCES_TABLE)
            if table is None:
                return
            removed = f"{_HELD_OUT} = '{HeldOut.REMOVED}' AND {_DOCUMENT}"
            rows = table.search().where(removed).select([_SOURCE_ID, _HELD_HASH]).limit(None)
            rows_list = rows.to_list()
            emptied = self._empty_removed_unlocked([row[_SOURCE_ID] for row in rows_list])
            bare = [row[_SOURCE_ID] for row in rows_list if row[_HELD_HASH] is None]
            cited = self._cited_ids(bare) if bare else set()
            dropped = self._drop_uncited_unlocked(table, bare, cited)
        if emptied or dropped:
            self._invalidate_source_cache()

    def _empty_removed_unlocked(self, source_ids: list[str]) -> bool:
        """Delete the per-source rows of *source_ids* that remain; whether any did."""
        emptied = False
        for start in range(0, len(source_ids), _SOURCE_STAT_BATCH_ROWS):
            batch = source_ids[start : start + _SOURCE_STAT_BATCH_ROWS]
            if self._rows_remain(batch):
                self._delete_rows_of_unlocked(batch)
                emptied = True
        return emptied

    def _drop_uncited_unlocked(
        self, sources: LanceTable, source_ids: list[str], cited: set[str]
    ) -> bool:
        """Delete the source rows of *source_ids* not in *cited*; whether any went."""
        dropped = [source_id for source_id in source_ids if source_id not in cited]
        if dropped:
            _safe_delete_unlocked(sources, f"{_SOURCE_ID} IN ({_in_list(dropped)})")
        return bool(dropped)

    def _rows_remain(self, source_ids: list[str]) -> bool:
        """Whether any per-source table holds a row of *source_ids*."""
        quoted = _in_list(source_ids)
        for name in _PER_SOURCE_TABLES:
            table = self.open_table(name)
            if table is not None and table.count_rows(f"{_SOURCE_ID} IN ({quoted})"):
                return True
        return False

    def held_records(self) -> dict[str, HeldRecord]:
        """The record of every path a sync holds out, by path."""
        if self._library_absent():
            return {}
        table = self.open_table(SOURCES_TABLE)
        if table is None:
            return {}
        query = table.search().where(f"{_HELD_HASH} IS NOT NULL")
        rows = query.select([_PATH, *_HELD_COLUMNS]).limit(None).to_list()
        name = self._locations().name
        return {name(row[_PATH]): _held_record(row) for row in rows}

    def hold_failed(self, failed: Mapping[str, HeldRecord]) -> None:
        """Hold each path of *failed* out of later syncs at its hash; a row keeps its document."""
        if not failed:
            return
        with self._write_lock():
            self._hold_out_unlocked(failed)
        self._invalidate_source_cache()

    def _hold_out_unlocked(self, held: Mapping[str, HeldRecord]) -> None:
        """Give each name of *held* its record in one commit. Caller holds ``write_lock()``."""
        if not held:
            return
        writes = [
            _SourceWrite(name, SourceType.DOCUMENT, record=record) for name, record in held.items()
        ]
        self._put_sources_unlocked(self._sources_table(), writes)

    def release_held(self, paths: Iterable[str]) -> None:
        """Hold none of *paths* out of a sync any more."""
        key = self._locations().key
        wanted = sorted({key(path, SourceType.DOCUMENT) for path in paths})
        if not wanted:
            return
        with self._write_lock():
            for start in range(0, len(wanted), _SOURCE_STAT_BATCH_ROWS):
                batch = _in_list(wanted[start : start + _SOURCE_STAT_BATCH_ROWS])
                self._release_unlocked(f"{_PATH} IN ({batch})")
        self._invalidate_source_cache()

    def release_retries(
        self, keep: Collection[str], owns: Callable[[str], bool] | None = None
    ) -> list[str]:
        """Release each retry record but those of *keep*, of the paths *owns* takes; sorted paths.

        A sync's retry records are then the files it could not finish: a moved or
        deleted file loses its record. With no *owns*, every path is taken.
        """
        released: list[str] = []
        with self._write_lock():
            table = self.open_table(SOURCES_TABLE)
            if table is None:
                return []
            name = self._locations().name
            query = table.search().where(_RETRY_ROW)
            rows = query.select([_SOURCE_ID, _PATH]).limit(None).to_list()
            stale = sorted(
                row[_SOURCE_ID]
                for row in rows
                if (path := name(row[_PATH])) not in keep and (owns is None or owns(path))
            )
            for start in range(0, len(stale), _SOURCE_STAT_BATCH_ROWS):
                batch = _in_list(stale[start : start + _SOURCE_STAT_BATCH_ROWS])
                released += self._release_unlocked(f"{_SOURCE_ID} IN ({batch})")
        self._invalidate_source_cache()
        return sorted(released)

    def release_failed(self) -> list[str]:
        """Hold no failed file out of a sync any more; returns their paths, sorted."""
        with self._write_lock():
            released = self._release_unlocked(_FAILED_ROW)
        self._invalidate_source_cache()
        return released

    def _release_unlocked(self, where: str) -> list[str]:
        """Release the held rows *where* selects; a row that holds no document goes.

        Caller holds ``write_lock()``. Returns the released paths, sorted.
        """
        table = self.open_table(SOURCES_TABLE)
        if table is None:
            return []
        query = table.search().where(f"({where}) AND {_HELD_HASH} IS NOT NULL")
        rows = query.select([_SOURCE_ID, _PATH, _HELD_OUT, "file_hash"]).limit(None).to_list()
        kept = [row[_SOURCE_ID] for row in rows if _holds_document(row)]
        if kept:
            table.update(
                where=f"{_SOURCE_ID} IN ({_in_list(kept)})",
                values_sql=dict.fromkeys(_HELD_COLUMNS, _NULL_TEXT_SQL),
            )
        self._drop_source_rows_unlocked(
            [row[_SOURCE_ID] for row in rows if not _holds_document(row)]
        )
        name = self._locations().name
        return sorted(name(row[_PATH]) for row in rows)

    def relocate_sources(self, moves: Sequence[SourceMove]) -> SourceRelocation:
        """Move the first of *moves* to their new names in one hold of the write lock.

        Returns the old name each new name took and how many of *moves* the hold
        settled; the caller passes the rest again. A move takes the first of its
        candidates that holds a source row and that no earlier move took; a move
        with none left is settled and absent from the names taken. The choice and
        the move share the lock, so no two writers take one old name.

        A moved source keeps its id, so its rows in every other table follow it:
        only its path, a title that came from the old name, and its disk stat
        change, in one commit of the source table. The sources inside a moved
        archive move with it. A hold settles at most ``_RELOCATE_HOLD_MOVES`` moves.
        """
        if not moves:
            return SourceRelocation({}, 0)
        with self._write_lock():
            step = self._relocate_hold_unlocked(moves[:_RELOCATE_HOLD_MOVES])
        self._invalidate_source_cache()
        return step

    def _relocate_hold_unlocked(self, moves: Sequence[SourceMove]) -> SourceRelocation:
        """Claim and move *moves*. Caller holds ``write_lock()``."""
        from lilbee.data.title import derive_title  # circular at module scope

        sources = self.open_table(SOURCES_TABLE)
        if sources is None:
            return SourceRelocation({}, len(moves))
        moves, names = _located_moves(moves, self._locations())
        pools = {id(move.candidates): move.candidates for move in moves}.values()
        unclaimed = _held_sources(sources, {name for pool in pools for name in pool})
        claimed = _claimed_names(moves, unclaimed)
        rows = _source_rows(sources, [old for old in claimed if old is not None])
        taken = {move.new: old for move, old in zip(moves, claimed, strict=True) if old}
        titles = {
            old: _title_after_move(rows[old], old, move.new, derive_title)
            for move, old in zip(moves, claimed, strict=True)
            if old
        }
        moved = [
            _moved_source_row(rows[old], move, titles[old])
            for move, old in zip(moves, claimed, strict=True)
            if old
        ]
        if moved:
            movable = sources.search().where(_MOVABLE).limit(None).to_list()
            moved += _member_rows(movable, {old: new for new, old in taken.items()})
            self._delete_rows_of_unlocked(self._displaced_ids(moved))
            merge = sources.merge_insert(_SOURCE_ID).when_matched_update_all()
            displaced = f"{_PATH} IN ({_in_list(row[_PATH] for row in moved)})"
            merge = merge.when_not_matched_by_source_delete(displaced)
            merge.execute(pa.Table.from_pylist(moved, schema=sources.schema))
            self._retitle_chunks_unlocked(
                {rows[old][_SOURCE_ID]: title for old, title in titles.items()}
            )
        return SourceRelocation({names[new]: names[old] for new, old in taken.items()}, len(moves))

    def _displaced_ids(self, moved: list[dict[str, Any]]) -> list[str]:
        """The ids of the rows at the new paths of *moved* that are not moving themselves."""
        moving = {row[_SOURCE_ID] for row in moved}
        held = self._lookup(_PATH, (row[_PATH] for row in moved), _SOURCE_ID).values()
        return [source_id for source_id in held if source_id not in moving]

    def _retitle_chunks_unlocked(self, titles: Mapping[str, str | None]) -> None:
        """Give the chunks of each source id its new title, one update a title. Lock held.

        A title of ``_KEEP_TITLE`` leaves the chunks as they are.
        """
        chunks = self.open_table(CHUNKS_TABLE)
        if chunks is None or _TITLE_COLUMN not in chunks.schema.names:
            return
        by_title: dict[str | None, list[str]] = {}
        for source_id, title in titles.items():
            if title is not _KEEP_TITLE:
                by_title.setdefault(title, []).append(source_id)
        for title, source_ids in by_title.items():
            where = f"{_SOURCE_ID} IN ({_in_list(source_ids)})"
            chunks.update(where=where, values={_TITLE_COLUMN: title})

    def relocate_root(self, old: str, new: str) -> None:
        """Give each source at or below the root folder *old* the same place below *new*."""
        old_at, new_at = root_location(old), root_location(new)
        with self._write_lock():
            sources = self.open_table(SOURCES_TABLE)
            if sources is not None and old_at != new_at:
                _rekey_prefix(self.get_db(), sources, under_sql(_PATH, old_at), old_at, new_at)
        self._invalidate_source_cache()

    def fill_locations(self) -> None:
        """Give each source row a registered label still names its location."""
        with self._write_lock():
            _fill_locations(self.get_db(), self._locations())
        self._invalidate_source_cache()

    def name_by_label(self, labels: Iterable[str]) -> None:
        """Store each document of the registered roots *labels* by its shown name.

        A root about to leave the registry calls it, so a row it keeps for a
        citation shows its name and not a path on disk, as a label with no root
        does. A document of a root below one of *labels* that stays keeps its place.
        """
        going = set(labels)
        locations = self._locations()
        with self._write_lock():
            sources = self.open_table(SOURCES_TABLE)
            for root, label in locations.deepest_first:
                if sources is not None and label in going:
                    where = f"{_DOCUMENT} AND {locations.named_by_sql(_PATH, root)}"
                    _rekey_prefix(self.get_db(), sources, where, root, label)
        self._invalidate_source_cache()

    def member_sources(self, name: str) -> list[str]:
        """Sources ingested out of the archive *name*: every path under ``name/``."""
        table = self.open_table(SOURCES_TABLE)
        if table is None:
            return []
        locations = self._locations()
        at = escape_sql_string(locations.location(name))
        under = f"starts_with({_PATH}, '{at}/') AND {_LISTED}"
        rows = table.search().where(under).select([_PATH]).limit(None).to_list()
        return [locations.name(row[_PATH]) for row in rows]

    def remove_documents(
        self, names: list[str], held: Mapping[str, HeldRecord] | None = None
    ) -> RemoveResult:
        """Remove documents from the knowledge base by source name.

        Looks up known sources and deletes their chunks and source records. Never
        touches files on disk: source bytes are the user's, and a linked-in corpus
        must never be deleted. Each path of *held* takes its record in the same
        write, so a later sync holds it out. Durable, file-aware removal lives in
        :func:`lilbee.app.ingest.remove_documents_durably`.

        Returns a RemoveResult with removed and not_found lists.
        """
        known, members = self._named_and_members(names)
        targets = [*names, *(m for name in names for m in members.get(name, []))]
        removed = [name for name in targets if name in known]
        not_found = [name for name in names if name not in known]

        if removed or held:
            # One lock acquisition and one IN-delete per table for the whole
            # set, mirroring the batched flush path, instead of a LanceDB
            # version commit per document.
            with self._write_lock():
                self._remove_many_unlocked(removed, held)
            self._invalidate_source_cache()

        return RemoveResult(removed=removed, not_found=not_found)

    def clear_table(self, name: str, predicate: str) -> bool:
        """Delete rows matching *predicate* from *name*. Acquires write lock.

        Returns whether the delete succeeded, so a caller recording the
        outcome (prune, the legacy migration) does not report success over a
        swallowed failure.
        """
        with self._write_lock():
            return self._clear_unlocked(name, predicate)

    def _clear_unlocked(self, name: str, predicate: str) -> bool:
        """Delete rows matching *predicate* from *name*; a missing table succeeds.

        The caller holds the write lock.
        """
        table = self.open_table(name)
        return table is None or _safe_delete_unlocked(table, predicate)

    def clear_and_add(self, name: str, schema: pa.Schema, rows: list[dict], predicate: str) -> None:
        """Replace the rows matching *predicate* with *rows* in one locked write.

        Delete and add run under a single write lock, so a reader never observes
        the table emptied mid-rebuild. A delete failure propagates, following the
        same rule as :meth:`_delete_rows_of_unlocked`: adding over rows whose
        predecessors are still there duplicates them, and reporting success would
        leave the caller acting on state it thinks it replaced.
        """
        with self._write_lock():
            db = self.get_db()
            table = ensure_table(db, name, schema)
            table.delete(predicate)
            if rows:
                table.add(rows)

    def add_citations(self, records: list[CitationRecord]) -> int:
        """Add citation records to the store. Returns count added."""
        if not records:
            return 0
        with self._write_lock():
            table = ensure_table(self.get_db(), CITATIONS_TABLE, _citations_schema())
            table.add(self._keyed_citations_unlocked(records))
        return len(records)

    def _keyed_citations_unlocked(self, records: Iterable[CitationRecord]) -> list[dict]:
        """Citation rows that name each cited source by id. Caller holds the lock."""
        records = list(records)
        ids = {
            cites_page: self._ensure_ids_unlocked(
                (record["source_filename"], _cited_type(record))
                for record in records
                if _is_wiki(_cited_type(record)) == cites_page
            )
            for cites_page in (False, True)
        }
        return [
            {
                **{
                    name: value
                    for name, value in record.items()
                    if name not in (_SOURCE_TYPE, "source_filename")
                },
                _SOURCE_ID: ids[_is_wiki(_cited_type(record))][record["source_filename"]],
            }
            for record in records
        ]

    def _shown_citations(self, rows: list[dict[str, Any]]) -> list[CitationRecord]:
        """Citation *rows* as records, each naming its source by path; a page's holds its type."""
        wanted = {row[_SOURCE_ID] for row in rows}
        found = {
            source[_SOURCE_ID]: source
            for source in self._rows_where(_SOURCE_ID, wanted, [_PATH, _SOURCE_TYPE])
        }
        name = self._locations().name
        shown: list[dict[str, Any]] = []
        for row in rows:
            source = found.get(row[_SOURCE_ID])
            if source is None:
                continue
            record = {key: value for key, value in row.items() if key != _SOURCE_ID}
            record["source_filename"] = name(source[_PATH])
            if _is_wiki(source[_SOURCE_TYPE]):
                record[_SOURCE_TYPE] = SourceType.WIKI
            shown.append(record)
        return cast("list[CitationRecord]", shown)

    def get_citations_for_wiki(self, wiki_source: str) -> list[CitationRecord]:
        """Get all citations for a wiki page."""
        table = self.open_table(CITATIONS_TABLE)
        if table is None:
            return []
        escaped = escape_sql_string(wiki_source)
        return self._shown_citations(table.search().where(f"wiki_source = '{escaped}'").to_list())

    def get_citations_for_source(self, source_filename: str) -> list[CitationRecord]:
        """Get all citations that reference a source document (reverse lookup)."""
        table = self.open_table(CITATIONS_TABLE)
        source_id = self.source_ids([source_filename], SourceType.DOCUMENT).get(source_filename)
        if table is None or source_id is None:
            return []
        rows = table.search().where(f"{_SOURCE_ID} = '{source_id}'").to_list()
        return cast(
            "list[CitationRecord]", _pathed(rows, "source_filename", {source_id: source_filename})
        )

    def delete_citations_for_wiki(self, wiki_source: str) -> bool:
        """Delete all citations for a wiki page. Returns whether the delete succeeded."""
        return self.clear_table(CITATIONS_TABLE, _citations_for_wiki_predicate(wiki_source))

    def require_writable(self) -> None:
        """Raise ``LibraryUnlockableError`` when a write to the library fails now."""
        folder = self._config.lancedb_dir
        with self._write_lock():
            try:
                with tempfile.TemporaryFile(dir=folder) as probe:
                    probe.write(bytes(_WRITE_PROBE_BYTES))
                    probe.flush()
                    os.fsync(probe.fileno())
            except OSError as exc:
                raise library_not_writable(folder, exc) from exc

    def delete_all_wiki_rows(self) -> bool:
        """Delete every wiki chunk row, every citation, and every mention.
        Returns whether all deletes succeeded, so a caller cannot report a wipe
        over a swallowed failure. Only the wiki layer writes citations and
        mentions, so wiping it empties those tables outright. All deletes run
        under one write lock, after the mention clear token is written: a token
        that cannot be written deletes nothing and returns False. All deletes
        run before the results combine.
        """
        with self._write_lock():
            if not self._record_wiki_mentions_cleared():
                return False
            chunks_cleared = self._clear_unlocked(CHUNKS_TABLE, _WIKI_CHUNK)
            citations_cleared = self._clear_unlocked(CITATIONS_TABLE, "1 = 1")
            mentions_cleared = self._clear_unlocked(WIKI_MENTIONS_TABLE, "1 = 1")
        return chunks_cleared and citations_cleared and mentions_cleared

    def replace_citations_for_wiki(self, wiki_source: str, records: list[CitationRecord]) -> None:
        """Swap a wiki page's citations for *records* under one write lock.

        The lock keeps another writer from landing between the delete and the
        add; the two remain separate commits, so a crash in between leaves the
        rows absent until the page is regenerated or accepted again.
        """
        with self._write_lock():
            table = ensure_table(self.get_db(), CITATIONS_TABLE, _citations_schema())
            rows = self._keyed_citations_unlocked(records)
            table.delete(_citations_for_wiki_predicate(wiki_source))
            if rows:
                table.add(rows)

    def replace_wiki_mentions_for_source(self, source: str, rows: list[dict]) -> None:
        """Swap one source's wiki mention rows for *rows* under one write lock.

        A source contributes its whole mention set at once, so an incremental
        wiki refresh replaces exactly that source's rows and leaves every other
        source's evidence in place for the corpus-wide aggregate.
        """
        self.replace_wiki_mentions_for_sources({source: rows})

    def replace_wiki_mentions_for_sources(
        self, rows_by_source: Mapping[str, list[dict]], since_cleared: str | None = None
    ) -> None:
        """Swap the wiki mention rows of each source in *rows_by_source* in one locked write.

        With *since_cleared*, the clear token a caller read before its pass, nothing
        is written once the table was cleared, and a source that is gone keeps no rows.
        """
        with self._write_lock():
            if since_cleared is not None:
                if self._wiki_mentions_cleared() != since_cleared:
                    log.info("Wiki mention write stopped: the table was cleared during the pass")
                    return
                gone = self.missing_sources(rows_by_source)
                rows_by_source = {s: r for s, r in rows_by_source.items() if s not in gone}
            if not rows_by_source:
                return
            rows = [row for source_rows in rows_by_source.values() for row in source_rows]
            ids = self._ensure_ids_unlocked(_documents(row["source"] for row in rows))
            table = ensure_table(self.get_db(), WIKI_MENTIONS_TABLE, _wiki_mentions_schema())
            old = self.source_ids(rows_by_source, SourceType.DOCUMENT).values()
            if old:
                table.delete(f"{_SOURCE_ID} IN ({_in_list(old)})")
            if rows:
                table.add(_keyed(rows, "source", ids))

    def wiki_mentions_cleared_token(self) -> str:
        """The token of the last clear of the mention table, for a later guarded write."""
        with self._write_lock():
            return self._wiki_mentions_cleared()

    def wiki_mention_snapshot(self) -> MentionSnapshot:
        """The mention rows of each source and the clear token now, for a rebuild's swap.

        The token is read first, under the write lock: a clear holds that lock from
        its token to its last delete, so the snapshot sees a whole clear or none,
        and a clear after the read shows at the swap.
        """
        cleared = self.wiki_mentions_cleared_token()
        return MentionSnapshot(_mentions_by_source(self.wiki_mention_rows()), cleared)

    def _wiki_mentions_cleared(self) -> str:
        """The token of the last clear of the mention table.

        Empty when it was never cleared. A record that cannot be read is reported
        and read as empty, as the checkpoint records are: a rebuild never fails on it.
        """
        record = self._wiki_mentions_cleared_path()
        try:
            return record.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""
        except (OSError, ValueError) as exc:
            log.warning(_WIKI_MENTIONS_CLEARED_UNREADABLE, record, exc)
            return ""

    def _wiki_mentions_cleared_path(self) -> Path:
        return self._config.lancedb_dir / _WIKI_MENTIONS_CLEARED_NAME

    def _write_wiki_mentions_cleared(self) -> None:
        """Write a new clear token; raises OSError when it cannot. Caller holds the lock."""
        write_private_text(self._wiki_mentions_cleared_path(), uuid.uuid4().hex)

    def _record_wiki_mentions_cleared(self) -> bool:
        """Write a new clear token; False when it cannot be written. Caller holds the lock."""
        try:
            self._write_wiki_mentions_cleared()
        except OSError as exc:
            log.warning("Cannot record the wiki mention clear (%s): nothing deleted", exc)
            return False
        return True

    def replace_all_wiki_mentions(self, rows: list[dict], since: MentionSnapshot) -> None:
        """Swap the whole wiki mention table for *rows* in one commit.

        A full rebuild takes *since* from ``wiki_mention_snapshot``, extracts
        every source, then lands the result here. If the table was cleared
        meanwhile, the rebuild stops and writes nothing: the clear wins.
        Another process may write a source between the snapshot and the swap:
        a source whose rows differ from *since* keeps the rows it has now, and
        *rows* for it are dropped. *rows* of a source that no longer exists are
        dropped too, so a source that another process deleted does not come back.
        The overwrite is a single new table version, so a reader sees the old
        rows or the new ones, never an empty or half-written table, and a
        failure leaves the old rows in place.
        """
        with self._write_lock():
            if self._wiki_mentions_cleared() != since.cleared:
                log.info("Wiki mention rebuild stopped: the table was cleared during it")
                return
            current = self.wiki_mention_rows()
            by_source = _mentions_by_source(current)
            written = {
                source
                for source in by_source.keys() | since.by_source.keys()
                if by_source.get(source) != since.by_source.get(source)
            }
            kept = [row for row in current if row["source"] in written]
            alive = self.source_ids({row["source"] for row in rows}, SourceType.DOCUMENT)
            fresh = [row for row in rows if row["source"] not in written and row["source"] in alive]
            merged = fresh + kept
            ids = self._ensure_ids_unlocked(_documents(row["source"] for row in merged))
            self.get_db().create_table(
                WIKI_MENTIONS_TABLE,
                data=_keyed(merged, "source", ids),
                schema=_wiki_mentions_schema(),
                mode="overwrite",
            )

    def wiki_mention_rows(self, slugs: Iterable[str] | None = None) -> list[dict]:
        """Every wiki mention row, or only those for *slugs*, with its source's id and path.

        The wiki aggregates these across sources to rebuild the stub index. A
        full refresh reads them all; an incremental one reads only the slugs it
        touched, to recompute their corpus-wide totals without a full scan.
        """
        table = self.open_table(WIKI_MENTIONS_TABLE)
        if table is None:
            return []
        query = table.search()
        if slugs is not None:
            wanted = list(slugs)
            if not wanted:
                return []
            joined = ", ".join(f"'{escape_sql_string(s)}'" for s in wanted)
            query = query.where(f"slug IN ({joined})")
        rows = query.limit(None).to_list()
        paths = self.source_paths(row[_SOURCE_ID] for row in rows)
        return [
            {**row, "source": paths[source_id]}
            for row in rows
            if (source_id := row[_SOURCE_ID]) in paths
        ]

    def clear_wiki_mentions(self) -> bool:
        """Drop every wiki mention row, and stop a rebuild in another process from writing back.

        The new clear token goes first, under the write lock the swap of a rebuild
        also takes. A token that cannot be written deletes nothing and returns False.
        """
        with self._write_lock():
            return self._record_wiki_mentions_cleared() and self._clear_unlocked(
                WIKI_MENTIONS_TABLE, "1 = 1"
            )

    def has_wiki_mentions(self) -> bool:
        """Whether any wiki mention row exists.

        A cold store or one migrated from the file-only index has none, which
        forces a refresh to rebuild in full and seed the table before an
        incremental pass can aggregate over it.
        """
        table = self.open_table(WIKI_MENTIONS_TABLE)
        return table is not None and table.count_rows() > 0

    def _memories_schema(self) -> pa.Schema:
        return pa.schema(
            [
                pa.field("id", pa.utf8()),
                pa.field("owner", pa.utf8()),
                pa.field("shared", pa.bool_()),
                pa.field("kind", pa.utf8()),
                pa.field("source", pa.utf8()),
                pa.field("text", pa.utf8()),
                pa.field("vector", pa.list_(pa.float32(), self._config.embedding_dim)),
                pa.field("created_at", pa.utf8()),
                pa.field("updated_at", pa.utf8()),
                pa.field(OWNER_EXACT_COLUMN, pa.bool_()),
            ]
        )

    def _duplicate_memory_id_unlocked(self, table: LanceTable, record: MemoryRow) -> str | None:
        """Return the id of a near-duplicate same-owner, same-kind memory, if any.

        For an agent, a row without an exact owner is none: another agent can read it.
        """
        if table.count_rows() == 0:
            return None
        predicate = (
            f"owner = '{escape_sql_string(record.owner)}' "
            f"AND kind = '{escape_sql_string(record.kind)}'"
        )
        if is_agent_owner(record.owner):
            predicate += f" AND {OWNER_EXACT_COLUMN} = true"
        rows = (
            table.search(record.vector)
            .distance_type(_VECTOR_METRIC)
            .where(predicate)
            .limit(1)
            .to_list()
        )
        if rows and rows[0].get(_DISTANCE_COLUMN, 1.0) <= self._config.memory_dedup_distance:
            return str(rows[0]["id"])
        return None

    def _evict_overflow_unlocked(self, table: LanceTable, added: MemoryRow) -> None:
        """Delete the oldest other memories of the owner of *added* above the cap.

        Call it after *added* is stored, so an insert that fails deletes nothing.
        """
        cap = self._config.memory_max_per_owner
        predicate = (
            f"owner = '{escape_sql_string(added.owner)}' AND id != '{escape_sql_string(added.id)}'"
        )
        rows = table.search().where(predicate).limit(None).to_list()
        if len(rows) < cap:
            return
        rows.sort(key=lambda r: r.get("created_at", ""))
        for row in rows[: len(rows) - (cap - 1)]:
            _safe_delete_unlocked(table, f"id = '{escape_sql_string(str(row['id']))}'")

    def add_memory(self, record: MemoryRow) -> str:
        """Insert *record*, or update the nearest same-owner duplicate in place.

        Returns the stored id. Raises ``EmbeddingModelMismatchError`` when the store
        was built under a different embedding model, and ``ValueError`` on a vector
        dimension mismatch.
        """
        if len(record.vector) != self._config.embedding_dim:
            raise for_client(
                ValueError(
                    f"Memory vector dimension mismatch: expected "
                    f"{self._config.embedding_dim}, got {len(record.vector)}"
                )
            )
        self._ensure_embedding_servable()
        record.owner_exact = True
        with self._write_lock_then_baseline(verified=True):
            embedding_model = self._config.embedding_model
            embedding_dim = self._config.embedding_dim
            self._ensure_embedding_compat()
            db = self.get_db()
            self._repair_unlocked(db)
            table = ensure_table(db, MEMORIES_TABLE, self._memories_schema())
            record.id = self._duplicate_memory_id_unlocked(table, record) or record.id
            row = pa.Table.from_pylist([record.model_dump(mode="json")], schema=table.schema)
            merge = table.merge_insert("id").when_matched_update_all()
            merge.when_not_matched_insert_all().execute(row)
            self._evict_overflow_unlocked(table, record)
            if self.get_meta() is None:
                self._write_meta_unlocked(
                    embedding_model=embedding_model, embedding_dim=embedding_dim
                )
            return record.id

    def get_memories(
        self,
        *,
        owner_predicate: str,
        kind: MemoryKind | None = None,
    ) -> list[MemoryRow]:
        """Return memories matching *owner_predicate* and optional *kind*, newest first."""
        table = self.open_table(MEMORIES_TABLE)
        if table is None:
            return []
        clauses = [f"({readable_predicate(table, owner_predicate)})"]
        if kind is not None:
            clauses.append(f"kind = '{escape_sql_string(kind)}'")
        rows = table.search().where(" AND ".join(clauses)).limit(None).to_list()
        memories = [MemoryRow(**r) for r in rows]
        memories.sort(key=lambda m: m.created_at, reverse=True)
        return memories

    def search_memories(
        self,
        query_vector: Vector,
        *,
        owner_predicate: str,
        top_k: int,
        max_distance: float,
    ) -> list[MemoryRow]:
        """Vector-recall FACT memories within *max_distance*, best first."""
        table = self.open_table(MEMORIES_TABLE)
        if table is None or top_k <= 0:
            return []
        self._ensure_embedding_servable()
        owned = readable_predicate(table, owner_predicate)
        predicate = f"({owned}) AND kind = '{MemoryKind.FACT}'"
        rows = (
            table.search(query_vector)
            .distance_type(_VECTOR_METRIC)
            .where(predicate)
            .limit(top_k)
            .to_list()
        )
        return [MemoryRow(**r) for r in rows if r.get(_DISTANCE_COLUMN, 1.0) <= max_distance]

    def update_memory(self, memory_id: str, *, shared: bool, owner: str) -> bool:
        """Set the *shared* flag on *owner*'s memory. Returns True when found and owned.

        The ``owner`` predicate scopes the mutation to the caller's namespace so an
        agent cannot flip another owner's (or the human's) memory.
        """
        with self._write_lock():
            self._repair_unlocked(self.get_db())
            table = self.open_table(MEMORIES_TABLE)
            if table is None:
                return False
            predicate = self._owned_memory_predicate(memory_id, owner)
            values = {"shared": shared, "updated_at": datetime.now(UTC).isoformat()}
            return table.update(where=predicate, values=values).rows_updated > 0

    def delete_memory(self, memory_id: str, *, owner: str) -> bool:
        """Delete *owner*'s memory by id. Returns True when a matching row was deleted.

        The ``owner`` predicate scopes the delete to the caller's namespace so an
        agent cannot destroy another owner's (or the human's) memory.
        """
        with self._write_lock():
            self._repair_unlocked(self.get_db())
            table = self.open_table(MEMORIES_TABLE)
            if table is None:
                return False
            predicate = self._owned_memory_predicate(memory_id, owner)
            if not table.search().where(predicate).limit(1).to_list():
                return False
            # Report the real outcome: a swallowed delete failure must not be
            # reported as a successful forget.
            return _safe_delete_unlocked(table, predicate)

    @staticmethod
    def _owned_memory_predicate(memory_id: str, owner: str) -> str:
        """SQL predicate matching a single memory id within *owner*'s namespace."""
        return f"id = '{escape_sql_string(memory_id)}' AND ({owned_predicate(owner)})"

    def rebuild_memory_embeddings(self, embed: Callable[[list[str]], list[Vector]]) -> int:
        """Re-embed every memory under the current model and swap in the new table.

        The vector column dimension is immutable, so a different-dim model needs a
        fresh table; replacing unconditionally also covers the same-dim case. The
        vectors are checked against the configured dimension first, and the table
        is replaced in one commit, so a failure or a crash at any step leaves every
        memory with its old vector. Returns the count.

        The rows are read again and replaced under one hold of the write lock, so a
        memory that another writer adds, changes or deletes while the embedder runs
        stays as that writer left it. The overwrite leaves the old table versions on
        disk, so they are pruned after it; the replaced version stays, for a reader
        that opened it.
        """
        with self._reembedded_memories(embed) as rebuilt:
            return self._swap_memories(rebuilt) if rebuilt is not None else 0

    @contextmanager
    def _reembedded_memories(
        self, embed: Callable[[list[str]], list[Vector]]
    ) -> Iterator[tuple[list[MemoryRow], int] | None]:
        """Hold the write lock, and yield the memories with new vectors and their table version.

        Yields None when there is no memory. Changes nothing on disk. *embed* runs only
        while the lock is free: a holder that waits for it would keep every other writer
        and the exit of the process waiting. A text that another writer brings in that time
        is embedded before the block runs, up to ``_REEMBED_PASSES`` calls of *embed*. After
        the last one, a memory of a library that names the model of the rebuild keeps its
        vector, and any other library raises ``LibraryUnlockableError``. So do a model that
        changes, a memory table that cannot be read, and vectors of the wrong count or width.
        """
        vectors: dict[str, Vector] = {}
        model = self._config.embedding_model
        for calls in range(_REEMBED_PASSES + 1):
            with self._write_lock():
                if self._config.embedding_model != model:
                    raise for_client(
                        LibraryUnlockableError(
                            "The embedding model changed during the rebuild, so nothing was "
                            "changed. Try again."
                        )
                    )
                stored = self._stored_memories()
                memories = stored[0] if stored is not None else []
                missing = [m.text for m in memories if m.text not in vectors]
                if not missing or (calls == _REEMBED_PASSES and self._names_the_setting()):
                    self._set_vectors([m for m in memories if m.text in vectors], vectors)
                    yield stored
                    return
            if calls < _REEMBED_PASSES:
                vectors.update(zip(missing, self._embedded(embed, missing), strict=True))
        raise for_client(
            LibraryUnlockableError(
                "Other programs kept adding memories during the rebuild, so nothing was "
                "changed. Stop them, then try again."
            )
        )

    @staticmethod
    def _embedded(embed: Callable[[list[str]], list[Vector]], texts: list[str]) -> list[Vector]:
        """Return one vector for each text, or raise when the count is wrong."""
        embedded = embed(texts)
        if len(embedded) != len(texts):
            raise for_client(
                LibraryUnlockableError(
                    f"The embedder returned {len(embedded)} vectors for {len(texts)} memories"
                )
            )
        return embedded

    def _names_the_setting(self) -> bool:
        """Whether there is a meta row and it names the configured model and width."""
        return self.get_meta() is not None and self.index_mismatch() is None

    def _stored_memories(self) -> tuple[list[MemoryRow], int] | None:
        """Every memory and the version of its table; None if none. Caller holds the write lock."""
        try:
            table = self.open_table(MEMORIES_TABLE)
            if table is None:
                return None
            rows = table.search().limit(None).to_list()
            version = table.version
        except OSError as exc:
            raise for_client(
                LibraryUnlockableError(f"Cannot read the memory table: {exc}")
            ) from exc
        return ([MemoryRow(**r) for r in rows], version) if rows else None

    def _set_vectors(self, memories: list[MemoryRow], vectors: Mapping[str, Vector]) -> None:
        """Give each memory the vector of its text; refuse one of another width than the setting."""
        dim = self._config.embedding_dim
        for memory in memories:
            vector = vectors[memory.text]
            if len(vector) != dim:
                raise for_client(
                    LibraryUnlockableError(
                        f"The embedder returned a vector of dimension {len(vector)}, "
                        f"but the embedding_dim setting is {dim}"
                    )
                )
            # MemoryRow serializes to JSON on write, which has no ndarray encoding.
            memory.vector = vector.tolist()

    def _swap_memories(self, rebuilt: tuple[list[MemoryRow], int]) -> int:
        """Replace the memory table with the re-embedded rows in one commit; return the count."""
        memories, replaced_version = rebuilt
        table = self.get_db().create_table(
            MEMORIES_TABLE,
            data=[m.model_dump(mode="json") for m in memories],
            schema=self._memories_schema(),
            mode="overwrite",
        )
        try:
            prune_old_versions(table, keep_version=replaced_version)
        except Exception as exc:
            # The rebuilt rows are committed; a failed prune leaves old versions for the next.
            log.warning("Pruning old versions of %s failed: %s", MEMORIES_TABLE, exc)
        return len(memories)

    def close(self) -> None:
        """Release the database connection and reset state."""
        self._db = None
        self._fts_ready = False
        self._title_fts_ready = False
        self._mark_fts_ready = False
        self._scalar_ready = False

    def drop_all(self, embed: Callable[[list[str]], list[Vector]] | None = None) -> None:
        """Drop every table except ``_memories`` and ``_crawl_pages`` -- used by rebuild.

        Memory is user-authored data with no on-disk source, not derived from
        documents, so a rebuild preserves it. The crawl page table says which files
        under ``_web`` a crawl owns, which no document holds. Only a factory reset
        (which deletes the data directory) clears them.

        With *embed*, the memories are re-embedded in the same call. The vectors
        are computed first, so an embedder that fails changes nothing. The meta row
        then names their model, so a writer with another setting is refused.

        The mention clear token goes next, under the write lock the swap of a wiki
        rebuild in another process also takes: the rebuild then writes nothing after
        the reset. A token that cannot be written raises ``LibraryUnlockableError``
        and nothing changes, the memories included.
        """
        held: AbstractContextManager[tuple[list[MemoryRow], int] | None] = (
            self._reembedded_memories(embed) if embed is not None else self._write_lock()
        )
        with held as reembedded:
            try:
                self._write_wiki_mentions_cleared()
            except OSError as exc:
                path = self._wiki_mentions_cleared_path()
                raise for_client(
                    LibraryUnlockableError(
                        f"Cannot record the table reset in {path}, so nothing was dropped: {exc}"
                    ),
                    "Cannot record the table reset, so nothing was dropped. Check the server "
                    "logs for details.",
                ) from exc
            if reembedded is not None:
                self._swap_memories(reembedded)
            self._fts_ready = False
            self._title_fts_ready = False
            self._mark_fts_ready = False
            self._scalar_ready = False
            db = self.get_db()
            # Before the tables: a record that outlives them would describe the next ones.
            self.forget_wiki_refreshed()
            self.forget_concepts_covered()
            kept = {MEMORIES_TABLE, CRAWL_PAGES_TABLE}
            dropped = [name for name in table_names(db) if name not in kept]
            # The source rows go first: a drop that stops part way leaves no file unchanged.
            for name in sorted(dropped, key=lambda name: name != SOURCES_TABLE):
                db.drop_table(name)
            if reembedded is not None:
                self._write_meta_unlocked(
                    embedding_model=self._config.embedding_model,
                    embedding_dim=self._config.embedding_dim,
                )
            made = self.get_meta()
        self._invalidate_source_cache()
        if made is not None:
            self._add_baseline(made, verified=True)
