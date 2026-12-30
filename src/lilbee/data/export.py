"""Per-page text dataset: build/write from a store, and import one back."""

from __future__ import annotations

import asyncio
import errno
import itertools
import json
import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import IO, TYPE_CHECKING, cast

from lilbee.core.client_text import for_client
from lilbee.core.config.context import one_config_scope
from lilbee.core.file_replace import replace_past_sharing_refusal
from lilbee.core.security import sibling_temp_path
from lilbee.data.extract.document import _title_scope, chunk_and_embed_pages
from lilbee.data.store import ChunkWrite, PageTextRecord, SourceMeta, SourceType
from lilbee.data.title import derive_title
from lilbee.runtime.cancellation import CancelSignal, TaskCancelledError
from lilbee.runtime.exit_removals import exit_removals
from lilbee.runtime.progress import DetailedProgressCallback, noop_callback

if TYPE_CHECKING:
    import pyarrow as pa

    from lilbee.data.store import Store


class DatasetFormat(StrEnum):
    """On-disk format for the per-page text dataset."""

    PARQUET = "parquet"
    JSONL = "jsonl"


@dataclass
class ImportResult:
    """Summary of an `import_dataset` run."""

    sources: list[str]
    pages: int
    chunks: int


def decode_format(value: str) -> DatasetFormat:
    """Decode an explicit format string, raising a user-facing ``ValueError``."""
    try:
        return DatasetFormat(value)
    except ValueError:
        raise for_client(
            ValueError(f"Unsupported format: {value!r} (expected parquet or jsonl)")
        ) from None


def resolve_format(value: str, path: Path) -> DatasetFormat:
    """Pick a format from explicit *value*, else the *path* suffix.

    Raises ``ValueError`` with a user-facing message when neither yields a
    known format.
    """
    if value:
        return decode_format(value)
    suffix = path.suffix.lower().lstrip(".")
    try:
        return DatasetFormat(suffix)
    except ValueError:
        raise for_client(
            ValueError(f"Could not infer format from '{path.name}'; use a .parquet or .jsonl path")
        ) from None


class PageStream:
    """One pass over the per-page rows, read once through ``reader()``.

    The reader yields record batches of at most ``_WRITE_BATCH_ROWS`` rows in
    storage order, and a writer that pulls one batch at a time holds one batch
    of rows. The tables rebuilt from chunks are not bounded to that size: a
    table has the pages of the sources that fill a batch, and a source with
    more pages than the batch size puts them all in one table. Sources
    captured at ingest are read from the page-text scan. Sources without
    captured text (older indexes, code) follow, rebuilt from their chunks; that
    rebuild concatenates chunk text per page, so chunk overlap may repeat a
    little text across page boundaries. Each source's title, authors and
    created_at are joined onto its page rows, so an export/import cycle keeps
    them instead of falling back to the filename stem. ``pages`` and ``sources``
    are totals once the stream has been read to its end.
    """

    def __init__(self, store: Store, source: str | None = None) -> None:
        self._store = store
        self._source = source
        self._tracked = _with_wide_offsets(store.sources_arrow())
        self._page_schema = _with_wide_offsets(store.page_texts_schema().empty_table())
        self._seen: list[pa.Array] = []
        self._pages = 0
        self.schema = self._attach(self._page_schema).schema
        self._batches = self._generate()
        self._first = next(self._batches, None)
        self._reader_taken = False

    @property
    def is_empty(self) -> bool:
        """True when the stream holds no rows."""
        return self._first is None

    @property
    def pages(self) -> int:
        """The rows yielded so far."""
        return self._pages

    @property
    def sources(self) -> int:
        """The distinct sources among the rows yielded so far."""
        import pyarrow as pa
        import pyarrow.compute as pc

        return int(pc.count_distinct(pa.chunked_array(self._seen, pa.large_string())).as_py())

    def reader(self) -> pa.RecordBatchReader:
        """The one-pass reader of the rows; reading it to the end fills in the totals.

        Raises ``RuntimeError`` on a second call, because the rows are gone once read.
        """
        import pyarrow as pa

        if self._reader_taken:
            raise for_client(
                RuntimeError("The page stream was already read; build a new one to read it again")
            )
        self._reader_taken = True
        return pa.RecordBatchReader.from_batches(self.schema, self._record_batches())

    def _record_batches(self) -> Iterator[pa.RecordBatch]:
        if self._first is None:
            return
        for table in itertools.chain([self._first], self._batches):
            yield from table.to_batches(max_chunksize=_WRITE_BATCH_ROWS)

    def _attach(self, pages: pa.Table) -> pa.Table:
        """*pages* with each source's metadata joined on, in the order of *pages*.

        An all-sources export drops a page whose source record is gone (an
        orphan), matching the universe of the tracked sources. A named source has
        its record already, so a missing one keeps its pages, with nulls.
        """
        join_type = "inner" if self._source is None else "left outer"
        return pages.join(self._tracked, keys="source", join_type=join_type, use_threads=False)

    def _emit(self, table: pa.Table) -> pa.Table:
        import pyarrow.compute as pc

        self._pages += table.num_rows
        self._seen.append(pc.unique(table.column("source")))
        return table

    def _generate(self) -> Iterator[pa.Table]:
        import pyarrow as pa
        import pyarrow.compute as pc

        scanned: list[pa.Array] = []
        for batch in self._store.page_texts_batches(self._source, _WRITE_BATCH_ROWS):
            joined = self._attach(_with_wide_offsets(batch))
            if joined.num_rows:
                scanned.append(pc.unique(joined.column("source")))
                yield self._emit(joined)
        wanted = (
            self._tracked.select(["source"])
            if self._source is None
            else pa.table({"source": pa.array([self._source], pa.large_string())})
        )
        seen = pa.table({"source": pa.chunked_array(scanned, pa.large_string())})
        # Sources the scan found no page text for, rebuilt from their chunks. An
        # anti-join keeps the comparison in Arrow rather than differencing two sets
        # of every filename.
        missing = wanted.join(seen, keys="source", join_type="left anti")
        yield from self._rebuilt(sorted(missing.column("source").to_pylist()))

    def _rebuilt(self, names: list[str]) -> Iterator[pa.Table]:
        """Chunk-rebuilt pages of *names*, in batches of at most ``_WRITE_BATCH_ROWS`` rows."""
        records: list[PageTextRecord] = []
        for name in names:
            records.extend(_reconstruct_from_chunks(self._store, name))
            if len(records) >= _WRITE_BATCH_ROWS:
                yield self._emit(self._attach(self._table_of(records)))
                records = []
        if records:
            yield self._emit(self._attach(self._table_of(records)))

    def _table_of(self, records: list[PageTextRecord]) -> pa.Table:
        import pyarrow as pa

        return pa.Table.from_pylist([dict(r) for r in records], schema=self._page_schema.schema)


def build_page_dataset(store: Store, source: str | None = None) -> PageStream:
    """Stream per-page text rows for every source (or *source*) from *store*."""
    return PageStream(store, source)


def _with_wide_offsets(table: pa.Table) -> pa.Table:
    """*table* with its string columns retyped to 64-bit offsets.

    pyarrow's ``string`` addresses a column's data with int32 offsets, capping it
    at 2GB, and every step below this one (the join and the metadata append)
    materializes one array per column. A corpus whose page text passes 2GB
    overflows there, so the export widens on the way out of the scan; the store's
    own schema is untouched. Both writers take the wider type, and parquet records
    it in its arrow metadata and reads it back as ``large_string``, so the rows an
    import decodes are ordinary strings either way.
    """
    import pyarrow as pa

    return table.cast(
        pa.schema(
            [
                field.with_type(pa.large_string()) if pa.types.is_string(field.type) else field
                for field in table.schema
            ]
        )
    )


def _reconstruct_from_chunks(store: Store, source: str) -> list[PageTextRecord]:
    """Rebuild per-page rows for *source* by joining its chunks per page."""
    by_page: dict[int, list[tuple[int, str]]] = {}
    content_type = ""
    for chunk in store.get_chunks_by_source(source, SourceType.DOCUMENT):
        content_type = chunk.content_type or content_type
        by_page.setdefault(chunk.page_start, []).append((chunk.chunk_index, chunk.chunk))
    rows: list[PageTextRecord] = []
    for page in sorted(by_page):
        ordered = [text for _, text in sorted(by_page[page])]
        rows.append(
            PageTextRecord(
                source=source, page=page, text="\n".join(ordered), content_type=content_type
            )
        )
    return rows


# Rows encoded per write. A page row is a few hundred bytes of text, so this
# keeps a batch in the low megabytes whatever the corpus size.
_WRITE_BATCH_ROWS = 10_000


def _write_parquet(
    reader: pa.RecordBatchReader, sink: IO[bytes], cancel: CancelSignal | None
) -> None:
    """Encode *reader* into *sink* as parquet, one row group per batch.

    Driving a ParquetWriter batch by batch gives the export a boundary to stop on
    and keeps one batch in memory. A stream with no rows writes no row groups and
    its footer differs; the export path cannot reach that because it refuses an
    empty dataset first, and the file still reads back as zero rows.
    """
    import pyarrow.parquet as pq

    with pq.ParquetWriter(sink, reader.schema) as writer:
        for batch in reader:
            if cancel is not None and cancel.is_set():
                raise TaskCancelledError
            writer.write_batch(batch)


def _write_jsonl(
    reader: pa.RecordBatchReader, sink: IO[bytes], cancel: CancelSignal | None
) -> None:
    """Encode *reader* into *sink* as jsonl, one write per batch.

    One JSON object per row, keyed by the table's columns, so jsonl stays in step
    with the schema (and with parquet) rather than a hardcoded field list. Only a
    batch is converted to Python objects at a time: converting the whole table
    cost about 19x the size of the file it produced (77GB peak for a 4.15GB
    export of an 8.8M-row corpus), because the row dicts, the joined string and
    its encoded bytes were all live at once.
    """
    for batch in reader:
        if cancel is not None and cancel.is_set():
            raise TaskCancelledError
        sink.write("".join(json.dumps(row) + "\n" for row in batch.to_pylist()).encode("utf-8"))


_WRITERS = {DatasetFormat.PARQUET: _write_parquet, DatasetFormat.JSONL: _write_jsonl}

# A scanner can hold a large fresh export for a while, so its rename waits longer than most.
_RENAME_RETRY_WAIT_S = 0.2


def serialize_dataset(reader: pa.RecordBatchReader, fmt: DatasetFormat) -> bytes:
    """Encode the dataset *reader* to bytes in the given format.

    For callers that must hand back one buffer (the HTTP download). A file
    export uses :func:`write_dataset`, which never holds the encoded dataset.
    """
    import io

    buffer = io.BytesIO()
    _WRITERS[fmt](reader, buffer, None)
    return buffer.getvalue()


def write_dataset(
    reader: pa.RecordBatchReader, path: Path, fmt: DatasetFormat, cancel: CancelSignal | None = None
) -> None:
    """Write the dataset *reader* to *path* in the given format, a batch at a time.

    The batches go to a temporary file beside *path*, and ``os.replace`` moves it
    onto *path* only when the write completes. Half a dataset is not a smaller
    dataset, and a reader cannot tell one from a complete export, so no stop (a
    cancel, a second Ctrl-C, a full disk) may leave one under the final name.
    Any exception removes the temporary file, and so does a force quit or the
    exit of an MCP server whose parent died (the file is registered with the
    exit). A kill leaves it under its temporary name, and so does such an exit on
    Windows, which does not delete an open file.
    Each call gets its own temporary name, so two exports to one
    path (the MCP server runs tools in threads) cannot share one; the last to
    finish wins whole. On Windows, a rename that another handle on *path* blocks
    is tried again for a fixed bound. An error on the temporary file names *path*, the file the
    caller asked for. A new file gets the umask mode; a replaced file keeps its own.
    A symlink at *path* stays a link: the export replaces its target, also a
    missing one, as opening *path* for writing would.
    """
    # realpath, not Path.resolve: before Python 3.13 resolve raises RuntimeError on
    # a symlink loop. realpath stops at the loop and returns a link; opening *path*
    # failed there with ELOOP, so this does too.
    target = Path(os.path.realpath(path))
    if target.is_symlink():
        raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))
    partial = sibling_temp_path(target)
    try:
        sink = partial.open("xb")
    except OSError as exc:
        # Not created, so nothing to remove: the name may be another writer's.
        raise _naming_the_output(exc, path) from None
    try:
        with exit_removals.hold(partial):
            with sink:
                _WRITERS[fmt](reader, sink, cancel)
            if target.is_file():
                shutil.copymode(target, partial)
            replace_past_sharing_refusal(partial, target, _RENAME_RETRY_WAIT_S)
    except BaseException as exc:
        partial.unlink(missing_ok=True)
        # open() and os.replace() store the path they were given, a Path here.
        if isinstance(exc, OSError) and str(exc.filename) == str(partial):
            raise _naming_the_output(exc, path) from None
        raise


def _naming_the_output(exc: OSError, path: Path) -> OSError:
    """Return *exc* restated about *path*, the file the caller asked for.

    An open or a write failed on the temporary file beside *path*; a failed
    rename (it carries a second name) failed to put the finished export at *path*.
    """
    if exc.filename2 is None:
        return type(exc)(exc.errno, exc.strerror, str(path))
    reason = f"Could not put the finished export there: {exc.strerror}"
    return type(exc)(exc.errno, reason, str(path))


def _coerce_row(raw: dict) -> PageTextRecord:
    """Validate one raw dataset row into a `PageTextRecord`.

    The denormalized source metadata (title/authors/created_at) is carried
    through when present so a file export/import cycle preserves it.
    """
    try:
        row = PageTextRecord(
            source=str(raw["source"]),
            page=int(raw["page"]),
            text=str(raw["text"]),
            content_type=str(raw.get("content_type", "")),
        )
    except (KeyError, TypeError, ValueError):
        raise for_client(
            ValueError("Dataset row is missing required source/page/text fields")
        ) from None
    if raw.get("title") is not None:
        row["title"] = str(raw["title"])
    if raw.get("authors") is not None:
        row["authors"] = str(raw["authors"])
    if raw.get("created_at") is not None:
        row["created_at"] = str(raw["created_at"])
    return row


def _deserialize_parquet(data: bytes) -> list[PageTextRecord]:
    import io

    import pyarrow.parquet as pq

    return [_coerce_row(row) for row in pq.read_table(io.BytesIO(data)).to_pylist()]


def _deserialize_jsonl(data: bytes) -> list[PageTextRecord]:
    rows: list[PageTextRecord] = []
    for line in data.decode("utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(_coerce_row(json.loads(stripped)))
    return rows


_DESERIALIZERS = {
    DatasetFormat.PARQUET: _deserialize_parquet,
    DatasetFormat.JSONL: _deserialize_jsonl,
}


def deserialize_dataset(data: bytes, fmt: DatasetFormat) -> list[PageTextRecord]:
    """Decode dataset bytes in the given format back into rows."""
    return _DESERIALIZERS[fmt](data)


def load_page_dataset(path: Path, fmt: DatasetFormat) -> list[PageTextRecord]:
    """Read a per-page text dataset back from disk."""
    if not path.exists():
        raise for_client(ValueError(f"Dataset not found: {path}"))
    return deserialize_dataset(path.read_bytes(), fmt)


def _page_text_row(row: PageTextRecord) -> dict:
    """Project a dataset row down to the ``_page_texts`` columns.

    A dataset carries the source's metadata denormalized on every page row; the
    page-texts table has no such columns, so they are dropped before the write.
    """
    return {
        "source": row["source"],
        "page": row["page"],
        "text": row["text"],
        "content_type": row["content_type"],
    }


def _source_meta_from_rows(rows: list[PageTextRecord], name: str) -> SourceMeta:
    """Recover a source's extraction metadata from its dataset rows.

    The values are identical on every page row, so the first carries them. A
    dataset exported before the metadata columns existed has none, in which case
    the title falls back to the cleaned filename stem.
    """
    first: dict = dict(rows[0]) if rows else {}
    stored = first.get("title")
    title = stored.strip() if isinstance(stored, str) and stored.strip() else derive_title(name)
    return SourceMeta(
        title=title,
        authors=first.get("authors") or "",
        created_at=first.get("created_at") or "",
    )


async def import_dataset(
    store: Store,
    rows: list[PageTextRecord],
    *,
    on_progress: DetailedProgressCallback = noop_callback,
) -> ImportResult:
    """Re-chunk and re-embed *rows* under the current embedder.

    Each source's pages are embedded and stored as detached ``IMPORTED``
    chunks plus their page texts. Raises ``EmbeddingModelMismatchError`` (before
    any write) when the store was built by a different embedder. The import keeps
    the settings it starts with.
    """
    with one_config_scope():
        return await _import_rows(store, rows, on_progress)


async def _import_rows(
    store: Store, rows: list[PageTextRecord], on_progress: DetailedProgressCallback
) -> ImportResult:
    """Embed and store each source of *rows*, one locked write per source."""
    store.assert_embedding_compatible()
    by_source: dict[str, list[PageTextRecord]] = {}
    for row in rows:
        by_source.setdefault(row["source"], []).append(row)

    imported: list[str] = []
    total_pages = 0
    total_chunks = 0
    for name, source_rows in by_source.items():
        source_rows.sort(key=lambda r: r["page"])
        content_type = source_rows[0]["content_type"] or "text"
        page_texts = [(r["page"], r["text"]) for r in source_rows]
        # Datasets exported with the metadata columns round-trip the extracted
        # title/authors/created_at; older ones carry none, so fall back to the
        # stem-derived title that keeps imported chunks visible to the title arm.
        meta = _source_meta_from_rows(source_rows, name)
        title = meta.title
        with _title_scope(title):
            chunks = await chunk_and_embed_pages(page_texts, name, content_type, on_progress)
        for chunk in chunks:
            chunk["title"] = title or None
        # One locked transaction (cleanup + chunks + page texts + source row) so a
        # failure can't leave the source with its old rows deleted and no new ones;
        # the embedding-dim check inside runs before the cleanup delete.
        await asyncio.to_thread(
            store.write_chunks_batch,
            [
                ChunkWrite(
                    source=name,
                    file_hash="",
                    records=cast(list[dict], chunks),
                    needs_cleanup=True,
                    page_texts=[_page_text_row(r) for r in source_rows],
                    source_type=SourceType.IMPORTED,
                    meta=meta,
                )
            ],
        )
        imported.append(name)
        total_pages += len(source_rows)
        total_chunks += len(chunks)
    return ImportResult(sources=sorted(imported), pages=total_pages, chunks=total_chunks)
