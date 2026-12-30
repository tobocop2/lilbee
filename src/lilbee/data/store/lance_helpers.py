"""LanceDB plumbing helpers: table introspection, safe deletes, SQL escaping, error text."""

from __future__ import annotations

import logging
import threading
import time
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lilbee.catalog.refs import canonical_ref, hf_repo_from_ref, is_gguf_filename
from lilbee.core.config import META_TABLE
from lilbee.runtime.lock import write_lock

from .schema import _meta_schema
from .types import (
    AGENT_OWNER_PREFIX,
    ANONYMOUS_OWNER,
    LOCAL_OWNER,
    OWNER_DIGEST_MARK,
    ChunkType,
    is_agent_owner,
)

if TYPE_CHECKING:
    import pyarrow as pa
    from lancedb.db import LanceDBConnection
    from lancedb.index import IndexConfig
    from lancedb.table import LanceTable

log = logging.getLogger(__name__)

# The chunks table's body-text column: FTS-indexed and searched by the lexical
# arm, named here so the store's query and index code shares one spelling with
# its sibling _TITLE_COLUMN.
_CHUNK_COLUMN = "chunk"
# The memory column that is true on a row whose owner names one agent id.
OWNER_EXACT_COLUMN = "owner_exact"
_NO_EXACT_OWNER = f"{OWNER_EXACT_COLUMN} IS NULL"
# The owners that unnamed agents had, one for each connection.
_CONNECTION_OWNERS = f"{AGENT_OWNER_PREFIX}anon-{'_' * 12}"

# The age at which a table version is deleted, counted from the version's own creation.
# A reader keeps its version for one scan, and a full scan of a large table takes seconds
# to minutes; each kept version slows the check for the latest one (about 1 ms per 1,000).
_KEEP_VERSIONS = timedelta(minutes=5)
# The time allowed between reading the clock and the cutoff the cleanup takes from it.
_CLOCK_SLACK = timedelta(seconds=60)

# Index types as LanceDB's IndexConfig reports them.
_FTS_INDEX_TYPE = "FTS"
_SCALAR_INDEX_TYPES = frozenset({"bitmap", "btree"})


def install_lancedb_thread_error_suppressor() -> None:
    """Install a ``threading.excepthook`` that swallows lancedb shutdown noise.
    lancedb has no ``close()`` API and its internal event loop thread crashes
    during Python interpreter teardown. The exception is harmless (the process
    is exiting anyway) but pollutes CLI/TUI output. This is opt-in so importing
    ``lilbee.data.store`` has no hidden side effects; call it once from the CLI/TUI
    bootstrap.
    """
    original = threading.excepthook

    def _hook(args: threading.ExceptHookArgs) -> None:
        if args.thread and "LanceDB" in args.thread.name:
            return
        original(args)

    threading.excepthook = _hook


def table_names(db: LanceDBConnection) -> list[str]:
    """Every table name in *db*, following ``list_tables`` pages to the end."""
    names: list[str] = []
    page_token: str | None = None
    while True:
        page = db.list_tables(page_token=page_token)
        names.extend(page.tables)
        page_token = page.page_token
        if not page_token:
            return names


def open_committed(db: LanceDBConnection, name: str) -> LanceTable | None:
    """Open table *name*, or ``None`` when it is absent or no process has committed it yet.

    The listing names a table as soon as its folder exists, before its first
    version is written, so a table that another process is creating is listed
    but cannot be opened. It holds no rows yet.
    """
    if name not in table_names(db):
        return None
    try:
        table: LanceTable = db.open_table(name)
    except ValueError:
        return None
    return table


def prune_old_versions(table: LanceTable, keep_version: int | None = None) -> None:
    """Fold the fragments and delete the table versions older than the keep window.

    ``keep_version`` and every newer version stay readable: the window grows to the
    epoch age of the oldest of them. Every optimize names its window, as none means 7 days.
    """
    if keep_version is None:
        table.optimize(cleanup_older_than=_KEEP_VERSIONS)
        return
    # Listed stamps are naive local times; .timestamp() gives back the epoch, across DST.
    oldest = min(
        row["timestamp"].timestamp()
        for row in table.list_versions()
        if row["version"] >= keep_version
    )
    # The age compares this machine's clock with the writer's: one machine per data dir.
    age = timedelta(seconds=time.time() - oldest)
    table.optimize(cleanup_older_than=max(_KEEP_VERSIONS, age + _CLOCK_SLACK))


def ensure_table(db: LanceDBConnection, name: str, schema: pa.Schema) -> LanceTable:
    table = open_committed(db, name)
    if table is not None:
        return table
    # Declared: under Python 3.12 lancedb's @override is untyped, so both calls read as Any.
    created: LanceTable
    try:
        created = db.create_table(name, schema=schema)
    except ValueError:
        created = db.open_table(name)
    return created


def _safe_delete_unlocked(table: LanceTable, predicate: str) -> bool:
    """Delete rows matching predicate. Caller must hold write lock.

    Returns True when the delete succeeded, False when it raised (logged). The
    return lets delete-then-add callers avoid corrupting state on a swallowed
    failure (e.g. inserting a row whose stale predecessor was never removed).
    """
    try:
        table.delete(predicate)
        return True
    except Exception:
        log.warning("Failed to delete rows matching: %s", predicate, exc_info=True)
        return False


def safe_delete(table: LanceTable, predicate: str, lancedb_dir: Path | None = None) -> bool:
    """Delete rows matching predicate, logging on failure. Returns success.

    Pass the store's ``lancedb_dir`` so the write lock coordinates on that
    instance's data dir; ``None`` falls back to the global config dir.
    """
    with write_lock(lancedb_dir):
        return _safe_delete_unlocked(table, predicate)


def escape_sql_string(value: str) -> str:
    """Escape a value for a single-quoted SQL string literal in a LanceDB predicate.

    LanceDB's Datafusion engine follows standard SQL: the only escape inside a
    ``'...'`` literal is doubling the single quote. Backslash is an ordinary
    character, so escaping it (``\\`` -> ``\\\\``) corrupts the literal and makes a
    value containing a backslash (e.g. a Windows path) never match.
    """
    return value.replace("'", "''")


def local_owner_predicate() -> str:
    """SQL predicate selecting the local human's own memories."""
    return f"owner = '{LOCAL_OWNER}'"


def human_recall_predicate() -> str:
    """SQL predicate for the human: own memories plus any an agent has shared.

    The mirror of :func:`agent_recall_predicate`: ``shared=True`` on an agent
    memory means "expose to the human's TUI/CLI", so the human's view must
    include those rather than only ``owner = 'local'``.
    """
    return f"owner = '{LOCAL_OWNER}' OR (shared = true AND owner != '{LOCAL_OWNER}')"


def owned_predicate(owner: str) -> str:
    """SQL predicate for the memories *owner* can list and delete.

    An owner with a digest also has the rows without an exact owner that its slug names.
    """
    own = f"owner = '{escape_sql_string(owner)}'"
    if owner == ANONYMOUS_OWNER:
        shared = f"owner LIKE '{_CONNECTION_OWNERS}'"
    elif is_agent_owner(owner) and OWNER_DIGEST_MARK in owner:
        shared = f"owner = '{escape_sql_string(owner.partition(OWNER_DIGEST_MARK)[0])}'"
    else:
        return own
    return f"{own} OR ({shared} AND {_NO_EXACT_OWNER})"


def has_owner_exact(memories: LanceTable) -> bool:
    """Whether the memory table has the exact owner column."""
    return OWNER_EXACT_COLUMN in memories.schema.names


def readable_predicate(memories: LanceTable, predicate: str) -> str:
    """*predicate* as *memories* can run it: without the column, no row has an exact owner."""
    return predicate if has_owner_exact(memories) else predicate.replace(_NO_EXACT_OWNER, "true")


def agent_recall_predicate(owner: str) -> str:
    """SQL predicate for an agent: its own memories plus the human's shared ones."""
    return f"{owned_predicate(owner)} OR (shared = true AND owner = '{LOCAL_OWNER}')"


def _chunk_type_predicate(chunk_type: ChunkType | str) -> str:
    """SQL predicate that matches ``chunk_type`` while tolerating NULL rows.

    ``'raw'`` means document content, so it matches extracted table and figure
    rows as well as raw ones, and the NULL rows written before the column
    existed. Scoping a search to the user's documents must not silently drop
    their tables or figures. A ``'wiki'`` filter matches only generated pages.
    """
    escaped = escape_sql_string(chunk_type)
    if chunk_type == ChunkType.RAW:
        document_types = (ChunkType.RAW, ChunkType.TABLE, ChunkType.FIGURE)
        quoted = ", ".join(f"'{t}'" for t in document_types)
        return f"(chunk_type IN ({quoted}) OR chunk_type IS NULL)"
    return f"chunk_type = '{escaped}'"


def _listed_indices(table: LanceTable) -> list[IndexConfig] | None:
    """The indexes lancedb lists on *table*, or ``None`` when the listing raises."""
    try:
        return list(table.list_indices())
    except Exception:
        return None


def _index_registry(table: LanceTable, lancedb_dir: Path) -> list[IndexConfig] | None:
    """The indexes registered on *table*, or ``None`` when an FTS index is unusable.

    ``None`` means the listing raised, or an FTS index is registered but its
    directory under ``_indices`` is gone. lancedb lists such an index, and
    every keyword query through it fails on a missing file. An empty list
    means the table has no index. :func:`_dangling_indices` checks scalar
    and vector indexes.
    """
    indices = _listed_indices(table)
    if indices is None:
        return None
    indices_dir = _indices_dir(table, lancedb_dir)
    if any(
        idx.index_type == _FTS_INDEX_TYPE and _index_files_gone(indices_dir, idx) for idx in indices
    ):
        return None
    return indices


def _indices_dir(table: LanceTable, lancedb_dir: Path) -> Path:
    """The ``_indices`` directory of *table* under the store's *lancedb_dir*."""
    return lancedb_dir / f"{table.name}.lance" / "_indices"


def _index_files_gone(indices_dir: Path, idx: IndexConfig) -> bool:
    """True when *idx* is registered but its directory under *indices_dir* is gone.

    An index without a uuid has no directory to check.
    """
    return idx.index_uuid is not None and not (indices_dir / idx.index_uuid).is_dir()


def _has_fts_index(indices: list[IndexConfig], column: str = _CHUNK_COLUMN) -> bool:
    """True when *indices* hold an FTS index on *column*."""
    return any(idx.index_type == _FTS_INDEX_TYPE and column in idx.columns for idx in indices)


def _has_scalar_index(indices: list[IndexConfig], column: str) -> bool:
    """True when *indices* hold a scalar index on *column*.

    lilbee builds only scalar indexes on the columns it prefilters by, never an
    FTS or vector index, so any index touching *column* is the scalar one.
    """
    return any(column in idx.columns for idx in indices)


def _is_vector_index(idx: IndexConfig) -> bool:
    """True when *idx* is an ANN index on the vector column.

    LanceDB reports IVF index types as ``IvfPq`` / ``IvfFlat`` etc., so the
    family match is case-insensitive.
    """
    return "IVF" in idx.index_type.upper() and "vector" in idx.columns


def _has_vector_index(indices: list[IndexConfig]) -> bool:
    """True when *indices* hold an ANN index on the vector column."""
    return any(_is_vector_index(idx) for idx in indices)


def _dangling_indices(
    table: LanceTable, indices: list[IndexConfig], lancedb_dir: Path
) -> list[IndexConfig]:
    """The indexes in *indices* whose directory under ``_indices`` is gone.

    LanceDB keeps the registration after the index directory is removed, and
    every query through the index then fails on a missing file. The listing,
    ``optimize()`` and ``index_stats()`` do not notice for scalar and vector
    indexes; only the directory does.
    """
    indices_dir = _indices_dir(table, lancedb_dir)
    return [idx for idx in indices if _index_files_gone(indices_dir, idx)]


def _scalar_index_dangling(
    table: LanceTable, indices: list[IndexConfig], lancedb_dir: Path
) -> list[str]:
    """Column names whose scalar (BITMAP/BTree) index is registered but its files are gone."""
    columns = [
        column
        for idx in _dangling_indices(table, indices, lancedb_dir)
        if idx.index_type.lower() in _SCALAR_INDEX_TYPES
        for column in idx.columns
    ]
    return list(dict.fromkeys(columns))


def _vector_index_dangling(
    table: LanceTable, indices: list[IndexConfig], lancedb_dir: Path
) -> bool:
    """True when the ANN index on the vector column is registered but its files are gone."""
    return any(_is_vector_index(idx) for idx in _dangling_indices(table, indices, lancedb_dir))


def newest_meta_row(table: LanceTable) -> dict[str, Any] | None:
    """The newest row of the ``_meta`` table, or ``None`` when it holds none.

    The table is meant to hold one row; identity reads take the newest to stay deterministic
    when it holds more.
    """
    rows = table.search().limit(None).to_list()
    return max(rows, key=lambda r: r["updated_at"]) if rows else None


_WIDTH_COLUMNS = ("embedding_model", "embedding_dim", "updated_at")


def _width_readable(meta: LanceTable) -> bool:
    """Whether *meta* holds the width columns with the writer's types, each row dated."""
    written = _meta_schema()
    names = meta.schema.names
    if any(
        name not in names or meta.schema.field(name).type != written.field(name).type
        for name in _WIDTH_COLUMNS
    ):
        return False
    return meta.count_rows("updated_at IS NULL") == 0


def stored_width(value: int | str | None) -> int | None:
    """The width a ``_meta`` row holds, or ``None`` when it holds no integer above 0."""
    return value if isinstance(value, int) and value > 0 else None


def persisted_embedding_width(lancedb_dir: Path, model: str) -> int | None:
    """The width the index at *lancedb_dir* was written at, when it was built by *model*.

    Reads the ``_meta`` row without opening a store, so no upgrade runs. ``None`` when the
    library, a readable row, a match on *model*, or a width above 0 is absent.
    """
    if not lancedb_dir.is_dir():
        return None
    from lancedb.db import LanceDBConnection

    meta = open_committed(LanceDBConnection(str(lancedb_dir)), META_TABLE)
    row = newest_meta_row(meta) if meta is not None and _width_readable(meta) else None
    if row is None or row["embedding_model"] != model:
        return None
    return stored_width(row["embedding_dim"])


def refs_compatible(
    persisted_ref: str,
    current_ref: str,
    persisted_dim: int,
    current_dim: int,
) -> bool:
    """Return True when *persisted_ref* and *current_ref* describe the same embedder.

    Compatible iff dims match and either the raw refs are equal or the persisted
    ref is the legacy bare-repo form (``<org>/<repo>`` without a ``.gguf``
    filename) whose repo matches the current canonical full ref. The legacy
    asymmetry exists because pre-canonical lilbee versions persisted only the
    repo; the current code persists the full ``<org>/<repo>/<filename>.gguf``.
    Two different ``.gguf`` files in the same repo are not lumped together
    (different quantizations can produce subtly different vectors), so both-
    full-ref strict identity is preserved.
    """
    if persisted_dim != current_dim:
        return False
    persisted_ref = canonical_ref(persisted_ref)
    current_ref = canonical_ref(current_ref)
    if persisted_ref == current_ref:
        return True
    if is_gguf_filename(persisted_ref):
        return False
    if not is_gguf_filename(current_ref):
        return False
    return hf_repo_from_ref(current_ref) == persisted_ref
