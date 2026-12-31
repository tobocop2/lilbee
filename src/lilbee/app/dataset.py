"""Surface-neutral export/import use cases over the per-page text dataset."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from lilbee.app.local_root import EXPORTS_DIRNAME, refresh_gitignore
from lilbee.app.services import get_services
from lilbee.core.client_text import ClientFacing, for_client
from lilbee.core.config import active_config
from lilbee.core.file_names import is_plain_file_name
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
from lilbee.runtime.exit_removals import exit_removals
from lilbee.runtime.lock import LibraryRefusedError, sync_running
from lilbee.runtime.progress import DetailedProgressCallback, noop_callback


class DatasetError(ClientFacing, Exception):
    """User-facing export/import failure surfaces render as-is."""


def exports_folder() -> Path:
    """The folder of the library that holds the exports a tool call writes."""
    return active_config().data_root / EXPORTS_DIRNAME


def refused_path_text(exc: OSError) -> str:
    """The words of an error that names its path, with the path as the user writes it.

    The text of an ``OSError`` holds the repr of its path, which doubles each backslash.
    """
    return f"{exc.strerror}: {exc.filename}"


def export_failure_text(exc: DatasetError | OSError | LibraryRefusedError) -> str:
    """The words of a failed export, for the terminal."""
    if isinstance(exc, OSError) and exc.filename is not None:
        return refused_path_text(exc)
    return str(exc)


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
    return _write_stream(_build_validated(source), output, fmt, cancel)


def _write_stream(
    stream: PageStream, output: Path, fmt: DatasetFormat, cancel: CancelSignal | None
) -> ExportSummary:
    write_dataset(stream.reader(), output, fmt, cancel)
    return ExportSummary(
        format=str(fmt), output=str(output), pages=stream.pages, sources=stream.sources
    )


def export_to_new_file(
    name: str, fmt_value: str, source: str | None, *, cancel: CancelSignal | None = None
) -> ExportSummary:
    """Write the per-page dataset to a new file *name* in the exports folder of the library.

    For a caller that is not trusted with a path. An export that fails frees the name.
    """
    folder = exports_folder()
    try:
        fmt = _format_of_plain_name(name, fmt_value)
    except ValueError as exc:
        raise DatasetError(f"{exc}. Exports go to {folder}.") from None
    if _leads_elsewhere(folder):
        raise DatasetError(f"The exports folder is a link: {folder}. Replace it with a folder.")
    stream = _build_validated(source)
    refresh_gitignore(active_config().data_root)
    with _new_file(folder / name) as target:
        return _write_stream(stream, target, fmt, cancel)


def _format_of_plain_name(name: str, fmt_value: str) -> DatasetFormat:
    """The format of an export called *name*; raises ``ValueError`` when the name does not fit."""
    if not is_plain_file_name(name):
        raise for_client(ValueError("Give a plain file name, not a path"))
    fmt = resolve_format(fmt_value, Path(name))
    if Path(name).suffix.lower() != f".{fmt}":
        raise for_client(ValueError(f"The name of a {fmt} export must end in .{fmt}"))
    return fmt


def _leads_elsewhere(folder: Path) -> bool:
    """True when *folder* is a link or, on Windows, a junction."""
    return Path(os.path.realpath(folder)) != Path(os.path.realpath(folder.parent)) / folder.name


@contextmanager
def _new_file(path: Path) -> Iterator[Path]:
    """Hold *path* as a file that did not exist; a block that fails removes it.

    The exclusive create follows no link and has one winner among exports to one name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.open("xb").close()
    except FileExistsError:
        raise DatasetError(f"{path} exists. Give another name.") from None
    try:
        with exit_removals.hold(path):
            yield path
    except BaseException:
        path.unlink(missing_ok=True)
        raise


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
