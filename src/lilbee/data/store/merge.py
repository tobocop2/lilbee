"""Merge of the stores that several hosts built from slices of one corpus."""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.compute as pc

from lilbee.core.config import (
    CHUNKS_TABLE,
    META_TABLE,
    PAGE_TEXTS_TABLE,
    SOURCES_TABLE,
    active_config,
)
from lilbee.core.config.defaults import STORE_DIR_NAME
from lilbee.data.ingest.discovery import discover_dir, file_hash

from .core import Store
from .lance_helpers import newest_meta_row, open_committed
from .schema import CHUNK_SETTINGS_COLUMN
from .types import SourceType

if TYPE_CHECKING:
    from lancedb.db import DBConnection
    from lancedb.table import Table

SOURCE_ID = "source_id"
PATH = "path"
FILE_HASH = "file_hash"
HELD_OUT = "held_out"
CHUNK_COUNT = "chunk_count"
SOURCE_TYPE = "source_type"
UPDATED_AT = "updated_at"
UNWRITTEN_HASH = ""
IDENTITY_FIELDS = ("embedding_model", "embedding_dim", "schema_version", CHUNK_SETTINGS_COLUMN)
WORK_DIR_FORMAT = ".{name}.merge"
BATCH_ROWS = 10_000
MISSING_SHOWN = 5


class MergeError(Exception):
    """A merge that could not finish."""


class MergeRefused(MergeError):  # noqa: N818 - a refusal is an outcome callers name
    """A merge refused because its inputs conflict or are not finished."""


@dataclass(frozen=True)
class Partition:
    """One store a host built, and the folder that host read its documents from."""

    store: Path
    corpus_root: Path


@dataclass(frozen=True)
class MergeSummary:
    """What a merge wrote, and the sources whose file is not under the merging host's root."""

    partitions: int
    sources: int
    chunks: int
    pages: int
    absent: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Loaded:
    """A partition opened read-only, with its identity row and source rows."""

    partition: Partition
    db: DBConnection
    identity: dict[str, Any]
    identity_schema: pa.Schema
    sources: list[dict[str, Any]]
    sources_schema: pa.Schema


def _load(partition: Partition) -> _Loaded:
    """Open *partition* and read its identity and source rows."""
    import lancedb  # heavy third-party library

    if not partition.store.is_dir():
        raise MergeRefused(f"no store at {partition.store}")
    db = lancedb.connect(str(partition.store))
    meta = open_committed(db, META_TABLE)
    sources = open_committed(db, SOURCES_TABLE)
    row = None if meta is None else newest_meta_row(meta)
    if meta is None or sources is None or row is None:
        raise MergeRefused(f"{partition.store} is not a finished store: no identity or sources")
    rows = sources.search().limit(None).to_list()
    return _Loaded(partition, db, row, meta.schema, rows, sources.schema)


def _chunk_settings(identity: dict[str, Any]) -> dict[str, Any] | None:
    """The chunk settings an identity row records, or None when it records none."""
    stamp = identity[CHUNK_SETTINGS_COLUMN]
    return None if stamp is None else json.loads(stamp)


def _identity_values(identity: dict[str, Any]) -> dict[str, Any]:
    """The identity fields by name, the chunk settings one entry per setting."""
    values = {field: identity[field] for field in IDENTITY_FIELDS if field != CHUNK_SETTINGS_COLUMN}
    settings = _chunk_settings(identity) or {}
    return values | {f"{CHUNK_SETTINGS_COLUMN}.{name}": value for name, value in settings.items()}


def _check_identity(loaded: Sequence[_Loaded]) -> None:
    """Refuse partitions whose embedding model, width, schema or chunk settings differ."""
    first = loaded[0]
    want = _identity_values(first.identity)
    for other in loaded[1:]:
        have = _identity_values(other.identity)
        for name in sorted(want.keys() | have.keys()):
            if want.get(name) != have.get(name):
                raise MergeRefused(
                    f"{name} differs: {want.get(name)!r} in {first.partition.store}, "
                    f"{have.get(name)!r} in {other.partition.store}"
                )


def _chunk_counts(item: _Loaded) -> Counter[str]:
    """The number of chunk rows of each source id in *item*."""
    counts: Counter[str] = Counter()
    chunks = open_committed(item.db, CHUNKS_TABLE)
    if chunks is None:
        return counts
    for batch in chunks.search().select([SOURCE_ID]).limit(None).to_batches(BATCH_ROWS):
        counts.update(batch.column(SOURCE_ID).to_pylist())
    return counts


def _check_finished(item: _Loaded) -> None:
    """Refuse a partition that died before its sources were written whole."""
    store = item.partition.store
    counts = _chunk_counts(item)
    known = {row[SOURCE_ID] for row in item.sources}
    if orphans := set(counts) - known:
        raise MergeRefused(f"{store} holds chunks of {len(orphans)} source(s) it never recorded")
    for row in item.sources:
        if row[SOURCE_TYPE] == SourceType.WIKI:
            continue
        unfinished = row[FILE_HASH] == UNWRITTEN_HASH or (
            row[HELD_OUT] is None and counts[row[SOURCE_ID]] != row[CHUNK_COUNT]
        )
        if unfinished:
            raise MergeRefused(f"{store} did not finish {row[PATH]}: run its ingest again")


def _relative_key(path: str, roots: Sequence[Path]) -> str:
    """*path* relative to the first of *roots* that holds it, when it is absolute."""
    if not PurePath(path).is_absolute():
        return path
    for root in roots:
        if PurePath(path).is_relative_to(root):
            return PurePath(path).relative_to(root).as_posix()
    return path


def _hash_of(file: Path, key: str) -> str | None:
    """The hash of *file*, None when it is no file; a refusal naming *key* when unreadable."""
    try:
        return file_hash(file) if file.is_file() else None
    except OSError as exc:
        raise MergeRefused(f"{key} cannot be read to check it: {exc}") from exc


def _check_current(item: _Loaded, corpus_root: Path) -> list[str]:
    """Refuse a file changed since the partition read it; the keys of the sources with no file."""
    roots = (item.partition.corpus_root, corpus_root)
    absent: list[str] = []
    for row in item.sources:
        if row[SOURCE_TYPE] == SourceType.WIKI or row[FILE_HASH] is None:
            continue
        key = _relative_key(row[PATH], roots)
        current = _hash_of(item.partition.corpus_root / key, key)
        if current is None:
            absent.append(key)
        elif current != row[FILE_HASH]:
            raise MergeRefused(f"{key} changed on disk since {item.partition.store} read it")
    return absent


def _plan_sources(
    loaded: Sequence[_Loaded], corpus_root: Path
) -> tuple[list[dict[str, Any]], list[set[str]]]:
    """The source rows to keep, and for each partition the ids whose rows are left out.

    A path in two partitions with one hash is kept once; with two hashes the merge refuses.
    A wiki page row is derived from the sources, so it is left out.
    """
    kept: dict[str, dict[str, Any]] = {}
    left_out: list[set[str]] = [set() for _ in loaded]
    for index, item in enumerate(loaded):
        roots = (item.partition.corpus_root, corpus_root)
        for row in item.sources:
            key = _relative_key(row[PATH], roots)
            held = kept.get(key)
            if row[SOURCE_TYPE] == SourceType.WIKI:
                left_out[index].add(row[SOURCE_ID])
            elif held is None:
                kept[key] = {**row, PATH: key}
            elif held[FILE_HASH] != row[FILE_HASH]:
                raise MergeRefused(
                    f"{key} has different content in {item.partition.store} "
                    f"and in another partition"
                )
            else:
                left_out[index].add(row[SOURCE_ID])
    return list(kept.values()), left_out


def _check_corpus(corpus: Path, paths: set[str]) -> None:
    """Refuse when a file of *corpus* is in no partition."""
    missing = sorted(set(discover_dir(corpus).files) - paths)
    if missing:
        shown = ", ".join(missing[:MISSING_SHOWN])
        raise MergeRefused(
            f"{len(missing)} file(s) of {corpus} are in no partition, first: {shown}"
        )


def _check_target(target: Path) -> None:
    """Refuse a target that already holds anything."""
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise MergeRefused(f"{target} already exists and is not empty")


def _kept_batches(table: Table, left_out: set[str]) -> Iterator[pa.RecordBatch]:
    """The batches of *table* without the rows of the sources in *left_out*."""
    ids = pa.array(sorted(left_out), pa.utf8())
    for batch in table.search().limit(None).to_batches(BATCH_ROWS):
        yield batch.filter(pc.invert(pc.is_in(batch.column(SOURCE_ID), value_set=ids)))


def _copy_rows(
    out: DBConnection, name: str, loaded: Sequence[_Loaded], left_out: Sequence[set[str]]
) -> int:
    """Append the kept rows of table *name* of every partition to one new table; its row count."""
    target: Table | None = None
    for item, ids in zip(loaded, left_out, strict=True):
        table = open_committed(item.db, name)
        if table is None:
            continue
        if target is None:
            target = out.create_table(name, schema=table.schema)
        elif not table.schema.equals(target.schema):
            raise MergeRefused(f"the {name} table of {item.partition.store} has another schema")
        target.add(pa.RecordBatchReader.from_batches(table.schema, _kept_batches(table, ids)))
    return 0 if target is None else target.count_rows()


def _write_sources(
    out: DBConnection, loaded: Sequence[_Loaded], rows: list[dict[str, Any]]
) -> None:
    """Create the source table from the kept *rows*."""
    schema = loaded[0].sources_schema
    for item in loaded[1:]:
        if not item.sources_schema.equals(schema):
            raise MergeRefused(f"the {SOURCES_TABLE} table of {item.partition.store} differs")
    out.create_table(SOURCES_TABLE, data=pa.Table.from_pylist(rows, schema=schema))


def _write_meta(out: DBConnection, first: _Loaded) -> None:
    """Create the single identity row, the first partition's with a new time."""
    settings = _chunk_settings(first.identity)
    stamp = None if settings is None else json.dumps(settings, sort_keys=True)
    row = {
        **first.identity,
        CHUNK_SETTINGS_COLUMN: stamp,
        UPDATED_AT: datetime.now(UTC).isoformat(),
    }
    out.create_table(META_TABLE, data=[row], schema=first.identity_schema)


def _build_indexes(work: Path, identity: dict[str, Any]) -> None:
    """Build the text, scalar and vector indexes of the new store from its own rows."""
    config = active_config().model_copy(
        update={
            "data_root": work,
            "data_dir": work,
            "lancedb_dir": work / STORE_DIR_NAME,
            "linked_roots": {},
            "embedding_model": identity["embedding_model"],
            "embedding_dim": identity["embedding_dim"],
        }
    )
    store = Store(config)
    try:
        store.ensure_fts_index(force=True)
        store.ensure_scalar_indexes()
        store.ensure_vector_index()
        if not store.indexes_current():
            raise MergeError(f"the indexes of the merged store at {work} are not current")
    finally:
        store.close()


def _build(
    work: Path, loaded: Sequence[_Loaded], rows: list[dict[str, Any]], left_out: list[set[str]]
) -> MergeSummary:
    """Write every table and index of the merged store under *work*."""
    import lancedb  # heavy third-party library

    out = lancedb.connect(str(work / STORE_DIR_NAME))
    chunks = _copy_rows(out, CHUNKS_TABLE, loaded, left_out)
    pages = _copy_rows(out, PAGE_TEXTS_TABLE, loaded, left_out)
    _write_sources(out, loaded, rows)
    _write_meta(out, loaded[0])
    _build_indexes(work, loaded[0].identity)
    return MergeSummary(len(loaded), len(rows), chunks, pages)


def merge_stores(
    partitions: Sequence[Partition],
    target: Path,
    *,
    corpus_root: Path,
    corpus: Path | None = None,
) -> MergeSummary:
    """Merge the *partitions* into a new store at *target*, or raise ``MergeRefused``.

    Every conflict is a refusal: another model, width, schema or chunk settings, a
    path with two hashes, a partition that died midway, a target that is not empty,
    and with *corpus* a file of it that no partition holds. The search indexes are
    built over the merged rows; concept, wiki and citation tables are not carried over.
    A source with no hash (failed or removed) is carried as it is; a source whose file is
    not under the merging host's root is listed in the summary, not checked.
    An absolute path under a partition's root or *corpus_root* is stored relative to it.
    The target appears whole or not at all.
    """
    if not partitions:
        raise MergeRefused("no partition to merge")
    _check_target(target)
    loaded = [_load(partition) for partition in partitions]
    _check_identity(loaded)
    absent: set[str] = set()
    for item in loaded:
        _check_finished(item)
        absent.update(_check_current(item, corpus_root))
    rows, left_out = _plan_sources(loaded, corpus_root)
    if corpus is not None:
        _check_corpus(corpus, {row[PATH] for row in rows})
    work = target.parent / WORK_DIR_FORMAT.format(name=target.name)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        summary = replace(_build(work, loaded, rows, left_out), absent=tuple(sorted(absent)))
        if target.exists():
            target.rmdir()
        os.replace(work / STORE_DIR_NAME, target)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return summary
