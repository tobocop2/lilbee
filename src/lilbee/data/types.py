"""Shared ingest types and constants."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple, NotRequired, TypedDict

from pydantic import BaseModel, Field, field_serializer
from rich.highlighter import ReprHighlighter
from rich.text import Text

from lilbee.core.client_text import split_text
from lilbee.core.text import strip_control_characters
from lilbee.core.vectors import Vector
from lilbee.data.store import (
    ChunkType,
    ConceptRecords,
    FailedPage,
    HeldRecord,
    IndexMismatch,
    PageTextRecord,
    SourceMeta,
    SourceStat,
    SourceStatBackfill,
)
from lilbee.runtime.progress import OcrBackendUsed

# PDF and image content types route to paginated extraction; every other format
# routes to markdown extraction. content_type is derived per-file in
# discovery.classify_file (PDFs and images grouped; others keyed by extension).
PDF_CONTENT_TYPE = "pdf"
IMAGE_CONTENT_TYPE = "image"
CODE_CONTENT_TYPE = "code"
MARKDOWN_OUTPUT = "markdown"
MARKDOWN_MIME = "text/markdown"
# Sync summary note for a skipped document whose extraction ran with OCR off.
SKIPPED_OCR_OFF_NOTE = ": ocr is off"
# Heading for the indexed files with pages whose OCR failed.
PARTLY_READ_TITLE = "Partly read"
PARTLY_READ_FILE_COLUMN = "File"
PARTLY_READ_PAGES_COLUMN = "Pages OCR failed on"
# Sync summary note for an indexed file with pages whose OCR failed.
PARTIAL_NOTE = ": partly read"
# Failed pages listed under one partly read file before the rest are counted.
FAILED_PAGES_SHOWN = 5
FAILED_PAGES_MORE = "and {count} more"
FAILED_PAGE_MESSAGE = "Could not read page {page}{of_file}: {kind}{kept}."
FAILED_PAGE_OF_FILE = " of {name}"
# Marks a failed page that still has native text or text from an embedded image.
FAILED_PAGE_RECOVERED = " (other text kept)"


def is_under(key: str, root: str) -> bool:
    """Whether source *key* is *root* or lies below it, on whole path segments."""
    return key == root or key.startswith(f"{root}/")


@dataclass(frozen=True)
class ShardId:
    """Which slice of the corpus one ingest worker owns.

    *corpus_root* is the data root holding the corpus's ``.lilbeeignore``,
    which every worker uses in place of its own private data root.
    """

    index: int
    count: int
    corpus_root: Path

    def owns(self, key: str) -> bool:
        """Whether source *key* belongs to this slice.

        Hashed with blake2b, not ``hash()``, which is salted per process: two
        runs would deal the same corpus differently and every resume would
        re-embed what a sibling already holds.
        """
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.count == self.index


class FileToProcess(NamedTuple):
    """A file queued for ingestion with its metadata."""

    name: str
    path: Path
    content_type: str
    file_hash: str
    needs_cleanup: bool
    stat: SourceStat | None = None


class MemberRecords(NamedTuple):
    """One archive member's records, written as its own source."""

    name: str
    content_type: str
    records: list[ChunkRecord]
    page_texts: list[PageTextRecord]
    meta: SourceMeta
    # The pages of the member whose OCR failed.
    failed_pages: tuple[FailedPage, ...] = ()


class DocumentRecords(NamedTuple):
    """One file's records, source metadata, the OCR its extraction ran with, and failed pages."""

    records: list[ChunkRecord]
    meta: SourceMeta
    ocr: OcrReport | None = None
    # The pages whose OCR failed.
    failed_pages: tuple[FailedPage, ...] = ()


@dataclass(frozen=True)
class PartialFile:
    """A file indexed with at least one page whose OCR failed."""

    name: str
    pages: list[FailedPage]


# What a client reads for a held file whose record has no words for a client.
HELD_REASON_FOR_CLIENT = "An earlier sync held this file out. Check the server logs."


def held_reason(record: HeldRecord) -> str:
    """The reason of *record*, carrying its words for a client."""
    return split_text(record.reason, record.client_reason or HELD_REASON_FOR_CLIENT)


class SkippedSource(BaseModel):
    """One file a held-out record holds out of the index, and why."""

    filename: str
    reason: str
    # The client's words for the reason; the dumped reply carries these.
    client_reason: str | None = Field(default=None, exclude=True)

    @classmethod
    def held(cls, filename: str, record: HeldRecord) -> SkippedSource:
        """The entry of *filename*; a record with no client words gives a general reason."""
        client = record.client_reason or HELD_REASON_FOR_CLIENT
        return cls(filename=filename, reason=record.reason, client_reason=client)

    @field_serializer("reason")
    def _reason_for_a_client(self, reason: str) -> str:
        return reason if self.client_reason is None else self.client_reason


class FileChangePlan(NamedTuple):
    """Outcome of diffing disk files against the tracked sources."""

    files_to_process: list[FileToProcess]
    added: dict[str, None]
    updated: dict[str, None]
    unchanged: int
    stat_backfills: list[SourceStatBackfill]
    # Files a held-out record holds out; not in the index, so never counted as unchanged.
    held_out: list[str]


class OcrBackendName(StrEnum):
    """OCR backends lilbee selects in OcrConfig: xberg's tesseract or lilbee's vision plugin."""

    TESSERACT = "tesseract"
    LILBEE_VISION = "lilbee-vision"


class OcrReport(BaseModel, frozen=True):
    """Which OCR backend one extraction ran and how many pages it OCR'd."""

    backend: OcrBackendUsed
    pages: int = 0


class EmbeddingBackendName(StrEnum):
    """Embedding backends registered with xberg. lilbee registers its own embedder
    as a plugin so the semantic chunker detects boundaries with the same model that
    vectorizes chunks."""

    LILBEE = "lilbee"


class TokenizerBackendName(StrEnum):
    """Tokenizer backends registered with xberg. lilbee registers its embedder's
    tokenizer so ChunkSizing counts chunk budgets in the same tokens the embedder
    consumes, instead of a chars-per-token heuristic. Separate registry from the
    embedding backend, so sharing the ``lilbee`` name is fine."""

    LILBEE = "lilbee"


class ExtractMode(StrEnum):
    """Extraction topology: paginated (PDFs/images) vs markdown output (text formats)."""

    MARKDOWN = "markdown"
    PAGINATED = "paginated"


class ChunkRecord(TypedDict):
    """A single store-ready chunk record matching store.CHUNKS_SCHEMA."""

    source: str
    content_type: str
    chunk_type: ChunkType
    page_start: int
    page_end: int
    line_start: int
    line_end: int
    chunk: str
    chunk_index: int
    vector: Vector
    # Stamped once per document by the pipeline (see produce_records); None
    # when the title is empty, so chunk rows persist NULL like the _sources table.
    title: NotRequired[str | None]


def rebuild_advice(drift: list[str]) -> str:
    """The advice for an index whose chunks were cut with other values of the *drift* settings."""
    return f"{', '.join(drift)} changed since the chunks were cut; run `lilbee rebuild`"


class SyncResult(BaseModel):
    """Summary of a sync operation."""

    added: list[str] = []
    updated: list[str] = []
    removed: list[str] = []
    unchanged: int = 0
    # Sources recognized as moved (same content hash, new location): re-keyed to
    # the new name in place, so their chunks and embeddings were reused, not rebuilt.
    relocated: list[str] = []
    failed: list[str] = []
    skipped: list[str] = []
    # Indexed files with pages whose OCR failed; each is also in added or updated.
    partial: list[PartialFile] = []
    # Why each failed or skipped file of this run was not indexed, by filename.
    reasons: dict[str, str] = {}
    # The client's words for the reasons that the dumped reply must not carry in full.
    client_reasons: dict[str, str] = Field(default={}, exclude=True)
    # The OCR each skipped document ran with; files that never reach OCR are absent.
    skipped_ocr: dict[str, OcrReport] = {}
    # Files an earlier sync held out, so this run did not attempt them.
    held_out: list[SkippedSource] = []
    # Chunks whose text exceeded the embedder's char budget and were truncated
    # before embedding. Non-zero means some tail content did not reach the index.
    truncated: int = 0
    # Folders the walk could not open, so the files in them were not looked at.
    unreadable_folders: list[str] = []
    # Set when the index was built with another embedder than the one configured:
    # the sync left it as it is, and search refuses it until a rebuild or a switch back.
    index_mismatch: IndexMismatch | None = None
    # The settings now in force that differ from the ones the chunks were cut with.
    # Advisory: search and ingest go on, and a rebuild brings the chunks in line.
    chunk_drift: list[str] = []

    @field_serializer("reasons")
    def _reasons_for_a_client(self, reasons: dict[str, str]) -> dict[str, str]:
        return {**reasons, **self.client_reasons}

    def has_failures(self) -> bool:
        """Whether a file failed this run, or failed files are held out and none is indexed."""
        kept = self.added or self.updated or self.unchanged or self.relocated
        return bool(self.failed or (self.held_out and not kept))

    def _lines(self) -> list[list[tuple[str, str]]]:
        """The summary as lines of ``(text, style)`` segments; ``""`` means unstyled."""
        lines: list[list[tuple[str, str]]] = [
            [(f"Added: {len(self.added)}", "")],
            [(f"Updated: {len(self.updated)}", "")],
            [(f"Removed: {len(self.removed)}", "")],
            [(f"Unchanged: {self.unchanged}", "")],
        ]
        if self.index_mismatch is not None:
            lines.append([("Index mismatch:", "red"), (f" {self.index_mismatch.message}", "")])
        if self.chunk_drift:
            advice = rebuild_advice(self.chunk_drift)
            lines.append([("Rebuild advised:", "yellow"), (f" {advice}", "")])
        if self.relocated:
            lines.append([(f"Relocated: {len(self.relocated)}", "")])
        lines += [
            [(f"Held out: {len(self.held_out)}", "")],
            self._partial_count_line(),
            [(f"Skipped: {len(self.skipped)}", "")],
            [(f"Failed: {len(self.failed)}", "")],
            [(f"Truncated: {self.truncated}", "")],
        ]
        lines += [
            [("  ", ""), (h.filename, "yellow"), (f": {h.reason}", "")] for h in self.held_out
        ]
        lines += self._partial_file_lines()
        lines += [[("  ", ""), (name, "yellow"), self._skip_note(name)] for name in self.skipped]
        lines += [[("  ", ""), (name, "red")] for name in self.failed]
        lines += [
            [("Could not open folder: ", "yellow"), (folder, "")]
            for folder in self.unreadable_folders
        ]
        return lines

    def _partial_count_line(self) -> list[tuple[str, str]]:
        """The count of partly read files, as one summary line."""
        return [(f"{PARTLY_READ_TITLE}: {len(self.partial)}", "")]

    def _partial_file_lines(self) -> list[list[tuple[str, str]]]:
        """Each partly read file's name and failed pages, as summary lines."""
        return [line for partial in self.partial for line in _partial_lines(partial)]

    def partial_summary(self) -> Text:
        """The partly read count and each file's failed pages, as literal text."""
        lines = [self._partial_count_line(), *self._partial_file_lines()]
        return Text("\n").join(Text.assemble(*line) for line in lines)

    def _skip_note(self, name: str) -> tuple[str, str]:
        """The OCR-off note for a skipped file, or an empty segment."""
        report = self.skipped_ocr.get(name)
        if report is not None and report.backend is OcrBackendUsed.NONE:
            return (SKIPPED_OCR_OFF_NOTE, "")
        return ("", "")

    def __str__(self) -> str:
        return "\n".join(
            "".join(f"[{style}]{text}[/{style}]" if style else text for text, style in line)
            for line in self._lines()
        )

    def __repr__(self) -> str:
        return (
            f"SyncResult(added={len(self.added)}, updated={len(self.updated)}, "
            f"removed={len(self.removed)}, unchanged={self.unchanged}, "
            f"held_out={len(self.held_out)}, partial={len(self.partial)}, "
            f"skipped={len(self.skipped)}, "
            f"failed={len(self.failed)}, truncated={self.truncated})"
        )

    def __rich__(self) -> Text:
        """Render the summary with every filename and reason as literal text."""
        rendered = Text("\n").join(Text.assemble(*line) for line in self._lines())
        return ReprHighlighter()(rendered)


def failed_page_message(page: FailedPage, *, name: str | None = None) -> str:
    """The message for one failed *page*: the page, the file *name* when given, the kind.

    Every surface that shows a failed page shows this message, never the parser's text.
    A table with its own file column leaves *name* out. The name is cleaned of control
    characters, as every file name a terminal shows.
    """
    kept = FAILED_PAGE_RECOVERED if page.recovered else ""
    of_file = (
        "" if name is None else FAILED_PAGE_OF_FILE.format(name=strip_control_characters(name))
    )
    return FAILED_PAGE_MESSAGE.format(page=page.page, of_file=of_file, kind=page.error, kept=kept)


def failed_page_messages(pages: Sequence[FailedPage], *, name: str | None = None) -> list[str]:
    """The message for each of the first FAILED_PAGES_SHOWN of *pages*, then a count of the rest."""
    shown = [failed_page_message(page, name=name) for page in pages[:FAILED_PAGES_SHOWN]]
    hidden = len(pages) - len(shown)
    return [*shown, FAILED_PAGES_MORE.format(count=hidden)] if hidden else shown


def _partial_lines(partial: PartialFile) -> list[list[tuple[str, str]]]:
    """A partly read file's summary lines: its name, then its failed pages."""
    lines = [[("  ", ""), (partial.name, "yellow"), (PARTIAL_NOTE, "")]]
    messages = failed_page_messages(partial.pages, name=partial.name)
    lines += [[("    ", ""), (line, "")] for line in messages]
    return lines


@dataclass
class _IngestResult:
    """Outcome of a single file ingestion attempt.

    ``records`` carries the produced (extracted + embedded) chunks until the
    batched flush writes them; ``None`` on a failed file. ``needs_cleanup``
    travels with the records so the flush can delete the source's old chunks in
    the same transaction. ``page_texts`` carries the per-page text dataset rows
    and ``concept_records`` the file's concept-table rows, and ``entity_rows``
    the file's typed-entity rows, all written by the same flush. ``meta``
    carries the document's extraction-time metadata for the source row.
    ``skip_reason`` is set when the file was refused rather than attempted, and
    it decides the outcome ahead of the chunk count. ``ocr`` is the OCR the
    document extraction ran with; ``None`` for files that never reach OCR.
    ``failed_pages`` holds the pages whose OCR failed.
    """

    name: str
    path: Path
    chunk_count: int
    error: Exception | None
    file_hash: str = ""
    skip_reason: str | None = None
    records: list[ChunkRecord] | None = None
    needs_cleanup: bool = True
    page_texts: list[PageTextRecord] | None = None
    stat: SourceStat | None = None
    concept_records: ConceptRecords | None = None
    entity_rows: list[dict] | None = None
    meta: SourceMeta | None = None
    members: list[MemberRecords] | None = None
    ocr: OcrReport | None = None
    failed_pages: list[FailedPage] = field(default_factory=list)
