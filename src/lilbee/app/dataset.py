"""Surface-neutral export/import use cases over the per-page text dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from lilbee.app.services import get_services
from lilbee.core.config import active_config
from lilbee.data.export import (
    DatasetFormat,
    PageStream,
    build_page_dataset,
    decode_format,
    deserialize_dataset,
    import_dataset,
    load_page_dataset,
    resolve_format,
    serialize_dataset,
    write_dataset,
)
from lilbee.data.offload import owns_ingest_pool
from lilbee.data.store import EmbeddingModelMismatchError, PageTextRecord
from lilbee.runtime.cancellation import CancelSignal
from lilbee.runtime.lock import sync_running
from lilbee.runtime.progress import DetailedProgressCallback, noop_callback


class DatasetError(Exception):
    """User-facing export/import failure surfaces render as-is."""


class ExportSummary(BaseModel):
    """Result of a path-based export."""

    command: str = "export"
    format: str
    output: str
    pages: int
    sources: int


class ImportSummary(BaseModel):
    """Result of an import."""

    command: str = "import"
    sources: list[str]
    pages: int
    chunks: int


@dataclass
class ExportPayload:
    """In-memory export for byte transport (HTTP download)."""

    data: bytes
    fmt: DatasetFormat
    pages: int
    sources: int


def require_format(value: str) -> DatasetFormat:
    """Decode an explicit *value* into a format; there is no path to infer from."""
    if not value:
        raise DatasetError("format is required (parquet or jsonl)")
    try:
        return decode_format(value)
    except ValueError as exc:
        raise DatasetError(str(exc)) from None


def _build_validated(source: str | None) -> PageStream:
    """Build the dataset stream for *source* (or all), validating the request."""
    store = get_services().store
    if source is not None and source not in {s["filename"] for s in store.get_sources()}:
        raise DatasetError(f"Source not found: {source}")
    stream = build_page_dataset(store, source)
    if stream.is_empty:
        raise DatasetError("Nothing to export: the store has no indexed pages.")
    return stream


def export_to_path(
    output: Path,
    fmt_value: str,
    source: str | None,
    *,
    cancel: CancelSignal | None = None,
) -> ExportSummary:
    """Write the per-page dataset to *output*; format from *fmt_value* or suffix.

    Setting *cancel* stops between batches and removes the partial file. The
    first scan batch is read before the write starts, so an empty store fails
    ahead of it.
    """
    try:
        fmt = resolve_format(fmt_value, output)
    except ValueError as exc:
        raise DatasetError(str(exc)) from None
    stream = _build_validated(source)
    write_dataset(stream.reader(), output, fmt, cancel)
    return ExportSummary(
        format=str(fmt), output=str(output), pages=stream.pages, sources=stream.sources
    )


def export_to_bytes(fmt_value: str, source: str | None) -> ExportPayload:
    """Encode the per-page dataset to bytes; empty *fmt_value* defaults to parquet."""
    fmt = require_format(fmt_value) if fmt_value else DatasetFormat.PARQUET
    stream = _build_validated(source)
    data = serialize_dataset(stream.reader(), fmt)
    return ExportPayload(data=data, fmt=fmt, pages=stream.pages, sources=stream.sources)


@owns_ingest_pool
async def _run_import(
    rows: list[PageTextRecord], on_progress: DetailedProgressCallback
) -> ImportSummary:
    """Re-embed *rows* into the store under the sync mark, so a reset refuses meanwhile.

    The import has its own ingest pool, shut down when it ends.
    """
    if not rows:
        raise DatasetError("Dataset has no pages to import.")
    store = get_services().store
    try:
        async with sync_running(active_config().data_root):
            result = await import_dataset(store, rows, on_progress=on_progress)
    except EmbeddingModelMismatchError as exc:
        raise DatasetError(str(exc)) from None
    return ImportSummary(sources=result.sources, pages=result.pages, chunks=result.chunks)


async def import_from_path(
    path: Path, fmt_value: str, on_progress: DetailedProgressCallback = noop_callback
) -> ImportSummary:
    """Load and import a dataset file; format from *fmt_value* or suffix."""
    try:
        fmt = resolve_format(fmt_value, path)
        rows = load_page_dataset(path, fmt)
    except ValueError as exc:
        raise DatasetError(str(exc)) from None
    return await _run_import(rows, on_progress)


async def import_from_bytes(
    data: bytes, fmt_value: str, on_progress: DetailedProgressCallback = noop_callback
) -> ImportSummary:
    """Decode and import dataset *data*; *fmt_value* is required (no filename)."""
    fmt = require_format(fmt_value)
    try:
        rows = deserialize_dataset(data, fmt)
    except ValueError as exc:
        raise DatasetError(str(exc)) from None
    return await _run_import(rows, on_progress)
