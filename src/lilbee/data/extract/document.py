"""Document extraction: one xberg pass that natively extracts text and OCRs
scanned pages/images through the registered backend; chunk + embed the result."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import time
import unicodedata
from collections.abc import AsyncGenerator, Callable, Generator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from lilbee.app.services import get_services
from lilbee.core.config import active_config
from lilbee.core.config.enums import OcrMode, OcrPageStrategy, PdfBackend
from lilbee.core.text import strip_control_characters
from lilbee.core.tokens import BUDGET_CHARS_PER_TOKEN
from lilbee.core.web_names import is_web_source
from lilbee.data.offload import to_ingest_thread
from lilbee.data.store import ChunkType, PageTextRecord, SourceMeta
from lilbee.data.title import derive_title, source_meta_from_extraction
from lilbee.data.types import (
    IMAGE_CONTENT_TYPE,
    MARKDOWN_OUTPUT,
    PDF_CONTENT_TYPE,
    ChunkRecord,
    DocumentRecords,
    ExtractMode,
    MemberRecords,
    OcrBackendName,
    OcrReport,
)
from lilbee.providers.base import aux_options
from lilbee.providers.engine_params import INPUT_HEADROOM_TOKENS
from lilbee.providers.model_ref import parse_model_ref
from lilbee.retrieval.embedding_profiles import resolve_embedding_profile
from lilbee.runtime.cancellation import CancelSignal
from lilbee.runtime.progress import (
    DetailedProgressCallback,
    EventType,
    ExtractEvent,
    OcrBackendUsed,
    OcrStartEvent,
    noop_callback,
)
from lilbee.vision import resolve_ocr_prompt

from .backends.vision_ocr import backend_options_for, ocr_request, register_vision_backend
from .batch import active_extract_batcher
from .chunk import (
    ChunkLimitError,
    bound_embed_tokens,
    build_chunking_config,
    chunk_text,
    chunk_tokens,
    enforce_chunk_limit,
    fit_table_budget,
    fit_token_budget,
    token_budget,
)
from .figures import Figure, pick_figures, read_figures, texts_by_page
from .trace import ExtractionTrace, trace_extraction, trace_log
from .xberg import failed_ocr_pages

if TYPE_CHECKING:
    from xberg import (
        ExtractedDocument,
        ExtractionConfig,
        ImageExtractionConfig,
        LayoutDetectionConfig,
        OcrConfig,
        OcrStrategy,
        PdfConfig,
    )
    from xberg.progress import ProgressEvent as OcrPageEvent

    from .batch import ExtractBatcher

log = logging.getLogger(__name__)


class _ExtractedTable(Protocol):
    """The table fields lilbee indexes as dedicated chunks.

    Structural, so it is satisfied by both xberg's public ``Table`` and the native
    type that ``ExtractedDocument.tables`` actually yields.
    """

    @property
    def markdown(self) -> str: ...

    @property
    def page_number(self) -> int: ...


def content_type_to_mode(content_type: str) -> ExtractMode:
    """Map a content_type to the extraction mode (paginated for PDFs and images)."""
    if content_type in (PDF_CONTENT_TYPE, IMAGE_CONTENT_TYPE):
        return ExtractMode.PAGINATED
    return ExtractMode.MARKDOWN


def _page_text_record(source: str, page: int, text: str, content_type: str) -> PageTextRecord:
    """Build one per-page text row for the export dataset."""
    return PageTextRecord(source=source, page=page, text=text, content_type=content_type)


_ocr_mode_override: contextvars.ContextVar[OcrMode | None] = contextvars.ContextVar(
    "lilbee_ocr_mode_override", default=None
)
_ocr_timeout_override: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "lilbee_ocr_timeout_override", default=None
)


# Per-file title for embedding input; a ContextVar (like the OCR overrides) so the
# call chains need no signature threading and concurrent ingests don't leak titles.
_embed_title: contextvars.ContextVar[str] = contextvars.ContextVar("lilbee_embed_title", default="")


@contextmanager
def _title_scope(title: str) -> Generator[None, None, None]:
    token = _embed_title.set(title or "")
    try:
        yield
    finally:
        _embed_title.reset(token)


def _embed_inputs(
    texts: list[str], title: str | None = None, sentences: list[str] | None = None
) -> list[str]:
    """Embedding inputs: each chunk after its title (``cfg.embed_titles``) and its sentence.

    Only the vector sees the title and the situating sentence; the stored chunk text is
    unchanged. ``None`` falls back to the scoped per-file title (the OCR chains).
    The title and the sentence are cut to the room the embedder's window leaves after a full
    chunk, so the chunk is never cut.
    """
    effective = title if title is not None else _embed_title.get()
    if not active_config().embed_titles:
        effective = ""
    budget: _HeadBudget | None = None
    # A title without a sentence is the same head for every chunk: count it once.
    bounded: dict[str, str] = {}
    inputs: list[str] = []
    for text, sentence in zip(texts, sentences or [""] * len(texts), strict=True):
        head = "\n".join(part for part in (effective, sentence) if part)
        if not head:
            inputs.append(text)
            continue
        if budget is None:
            budget = _head_budget()
        if head not in bounded:
            bounded[head] = _bounded_head(head, budget)
        inputs.append(f"{bounded[head]}\n{text}")
    return inputs


@dataclass(frozen=True)
class _HeadBudget:
    """The room the title and sentence may take, in the unit *count* measures."""

    room: int
    count: Callable[[str], int]


def _head_budget() -> _HeadBudget:
    """The room one full chunk leaves for the title and sentence in one embed input.

    A remote embedder has no token window: its bound is the embedder's character guard, less
    the prefix, the newline and the longest chunk in characters. A local one has the window
    the provider reports, at most a chunk plus the headroom, less the chunk, prefix and newline.
    """
    from lilbee.retrieval.embedder import embed_char_budget

    config = active_config()
    prefix = resolve_embedding_profile(config.embedding_model).doc_prefix
    if config.embedding_model and parse_model_ref(config.embedding_model).is_remote:
        longest_chunk = config.chunk_size * BUDGET_CHARS_PER_TOKEN
        return _HeadBudget(embed_char_budget(config) - len(prefix) - 1 - longest_chunk, len)
    chunk_size = chunk_tokens()
    full = chunk_size + INPUT_HEADROOM_TOKENS
    window = get_services().provider.embed_token_cap()
    total = full if window is None else min(window, full)
    room = total - chunk_size - bound_embed_tokens(prefix) - bound_embed_tokens("\n")
    return _HeadBudget(room, bound_embed_tokens)


def _bounded_head(head: str, budget: _HeadBudget) -> str:
    """The longest start of *head* that *budget* counts at most its room."""
    if budget.count(head) <= budget.room:
        return head
    low, high = 0, len(head) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if budget.count(head[:middle]) <= budget.room:
            low = middle
        else:
            high = middle - 1
    return head[:low]


# Contextual enrichment: characters of document head shown to the model, and
# the reply budget for the one situating sentence.
_ENRICH_HEAD_CHARS = 2000
_ENRICH_CHUNK_CHARS = 2000
_ENRICH_MAX_TOKENS = 60
_ENRICH_PROMPT = (
    "Document beginning:\n{head}\n\nChunk from the same document:\n{chunk}\n\n"
    "Write one short sentence situating this chunk within the document, to "
    "improve search retrieval of the chunk. Answer with only the sentence."
)


def _enrich_texts(texts: list[str], doc_head: str, source_name: str) -> list[str]:
    """One LLM-written situating sentence per chunk, empty when there is none.

    Anthropic-style contextual retrieval, opt-in (``cfg.contextual_enrichment``):
    one generation per chunk, so ingest slows accordingly. Only the vector sees
    the sentence (see :func:`_embed_inputs`); stored chunk text and citations stay
    verbatim. Any failure leaves that chunk's sentence empty.
    """
    if not active_config().contextual_enrichment or not texts:
        return [""] * len(texts)

    provider = get_services().provider
    head = doc_head[:_ENRICH_HEAD_CHARS]
    enriched: list[str] = []
    failed = 0
    for text in texts:
        prompt = _ENRICH_PROMPT.format(head=head, chunk=text[:_ENRICH_CHUNK_CHARS])
        try:
            response = provider.chat(
                [{"role": "user", "content": prompt}],
                stream=False,
                options=aux_options(_ENRICH_MAX_TOKENS),
                internal=True,
            )
            lines = response.text.strip().splitlines()
            sentence = lines[0].strip() if lines else ""
        except Exception:
            failed += 1
            sentence = ""
        enriched.append(sentence)
    if failed:
        log.warning(
            "Contextual enrichment failed for %d of %d chunks in %s; those embed bare",
            failed,
            len(texts),
            source_name,
        )
    return enriched


def _effective_ocr_mode() -> OcrMode:
    """``cfg.ocr`` unless a per-request OCR override is active.

    The override is a ContextVar, not a global cfg mutation, so concurrent
    ingests on the shared HTTP daemon each see their own setting.
    """
    override = _ocr_mode_override.get()
    return active_config().ocr if override is None else override


def _extraction_timeout_secs() -> int | None:
    """``cfg.extraction_timeout`` as xberg's per-file cap; None when uncapped.

    xberg defaults this to 600s. Passing lilbee's own value on every call keeps
    the cap something a user can see and raise instead of an inherited default.
    """
    timeout = active_config().extraction_timeout
    return timeout if timeout > 0 else None


def _effective_ocr_timeout() -> float:
    """``cfg.ocr_timeout`` unless a per-request OCR timeout override is active."""
    override = _ocr_timeout_override.get()
    return active_config().ocr_timeout if override is None else override


@contextmanager
def ocr_override(
    ocr: OcrMode | None = None, ocr_timeout: float | None = None
) -> Generator[None, None, None]:
    """Scope per-request OCR settings without mutating the global cfg.

    A ``None`` argument leaves that setting at its cfg default. Each override is
    isolated to the entering context, so overlapping ingests never clobber one
    another's OCR config.
    """
    tokens: list[tuple[contextvars.ContextVar[Any], contextvars.Token[Any]]] = []
    try:
        if ocr is not None:
            tokens.append((_ocr_mode_override, _ocr_mode_override.set(ocr)))
        if ocr_timeout is not None:
            tokens.append((_ocr_timeout_override, _ocr_timeout_override.set(ocr_timeout)))
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def ocr_backend() -> OcrBackendUsed:
    """The OCR backend for this extraction: none when OCR is off, else vision or Tesseract."""
    return OcrBackendUsed.chosen(_effective_ocr_mode(), active_config().vision_model)


def _ocr_config(ocr_token: str | None) -> OcrConfig | None:
    """xberg's OcrConfig for the backend ``ocr_backend`` picks, or None when OCR is off.

    xberg OCRs each page without usable text; a page with usable text keeps it.
    """
    from xberg import OcrConfig

    config = active_config()
    backend = ocr_backend()
    if backend is OcrBackendUsed.NONE:
        return None
    if backend is OcrBackendUsed.VISION:
        register_vision_backend()
        options = backend_options_for(ocr_token) if ocr_token else None
        return OcrConfig(
            backend=OcrBackendName.LILBEE_VISION,
            backend_options=options,
        )
    # xberg requires a non-empty language list (4.x defaulted to English;
    # xberg 1.0 errors on an empty one). cfg.ocr_language is validated non-empty.
    return OcrConfig(
        backend=OcrBackendName.TESSERACT,
        language=list(config.ocr_language),
    )


def _ocr_strategy() -> OcrStrategy:
    """xberg's page-selection strategy for cfg.ocr_strategy; auto when OCR is off."""
    from xberg import OcrStrategy

    config = active_config()
    # xberg rejects scanned_pages when OCR is disabled.
    if ocr_backend() is OcrBackendUsed.NONE or config.ocr_strategy is OcrPageStrategy.AUTO:
        return OcrStrategy(OcrPageStrategy.AUTO.value)
    return OcrStrategy.scanned_pages(config.ocr_scan_confidence)


def _force_ocr_pages() -> list[int] | None:
    """cfg.force_ocr_pages for xberg; None when empty or OCR is off."""
    if ocr_backend() is OcrBackendUsed.NONE:
        return None
    return list(active_config().force_ocr_pages) or None


# Header/footer band stripped when layout detection is on: outermost 5%.
_TOP_MARGIN_FRACTION = 0.05
_BOTTOM_MARGIN_FRACTION = 0.05


def _pdf_config(**kwargs: Any) -> PdfConfig | None:
    """PdfConfig for *kwargs* and the chosen PDF reader, or None when both are the defaults."""
    config = active_config()
    if not kwargs and config.pdf_backend is PdfBackend.NATIVE:
        return None
    from xberg import PdfBackend as XbergPdfBackend
    from xberg import PdfConfig

    backend = (
        XbergPdfBackend.PDFIUM
        if config.pdf_backend is PdfBackend.PDFIUM
        else XbergPdfBackend.NATIVE
    )
    return PdfConfig(backend=backend, **kwargs)


def _pdf_options() -> PdfConfig | None:
    """PdfConfig for the enabled opt-in features (tables, layout) and the reader."""
    config = active_config()
    kwargs: dict[str, Any] = {}
    if config.table_extraction:
        kwargs["extract_tables"] = True
    if config.layout_detection:
        kwargs.update(
            reading_order=True,
            top_margin_fraction=_TOP_MARGIN_FRACTION,
            bottom_margin_fraction=_BOTTOM_MARGIN_FRACTION,
        )
    return _pdf_config(**kwargs)


def _captions_figures() -> bool:
    """Whether figures are captioned: ``figure_captions`` is on and a vision model is set."""
    config = active_config()
    return config.figure_captions and bool(config.vision_model)


def _image_options(is_pdf: bool) -> ImageExtractionConfig | None:
    """Image extraction when figures are captioned, else None."""
    if not _captions_figures():
        return None
    from xberg import ImageExtractionConfig

    # A PDF figure is captioned, so OCR of the same image would be a second vision request.
    # read_figures sends OCR for the pictures that get no caption.
    return ImageExtractionConfig(extract_images=True, run_ocr_on_images=not is_pdf)


def warn_if_table_model_ignored() -> None:
    """Warn when table extraction runs with layout_detection off: xberg only
    applies table_model inside layout detection, so the model is silently ignored.
    """
    config = active_config()
    if config.table_extraction and not config.layout_detection:
        log.warning(
            "table_model=%s is ignored while layout_detection is off: tables use "
            "the native extractor, not the structure model. Enable layout_detection "
            "to apply the table model.",
            config.table_model.value,
        )


def _layout_config() -> LayoutDetectionConfig | None:
    """AUTO-strategy layout config when enabled, else None."""
    config = active_config()
    if not config.layout_detection:
        return None
    from xberg import LayoutDetectionConfig, LayoutStrategy

    return LayoutDetectionConfig(strategy=LayoutStrategy.AUTO, table_model=config.table_model)


def extraction_config(
    mode: ExtractMode, is_pdf: bool = False, *, ocr_token: str | None = None
) -> ExtractionConfig:
    """Build ExtractionConfig for the given extraction mode."""
    from xberg import ExtractionConfig, PageConfig

    # Files are extracted one per call; xberg parallelizes OCR across a document's
    # pages internally, and cross-file concurrency is the pipeline's semaphore.
    chunking = build_chunking_config()
    ocr = _ocr_config(ocr_token)
    # OCR off sends no OCR block and sets disable_ocr; xberg auto-OCRs a textless PDF otherwise.
    disable_ocr = ocr is None
    # ocr = all defeats xberg's text-layer short-circuit for either engine; xberg
    # rejects force_ocr together with disable_ocr.
    force_ocr = ocr is not None and _effective_ocr_mode() is OcrMode.ALL
    if mode is ExtractMode.PAGINATED:
        paginated = ExtractionConfig(
            chunking=chunking,
            pages=PageConfig(extract_pages=True, insert_page_markers=False),
            ocr=ocr,
            disable_ocr=disable_ocr,
            force_ocr=force_ocr,
            pdf_options=_pdf_options(),
            images=_image_options(is_pdf),
            extraction_timeout_secs=_extraction_timeout_secs(),
            ocr_strategy=_ocr_strategy(),
            force_ocr_pages=_force_ocr_pages(),
        )
        # The layout fields keep xberg's defaults when layout detection is off.
        layout = _layout_config()
        if layout is None:
            return paginated
        return replace(paginated, layout=layout)
    return ExtractionConfig(
        chunking=chunking,
        output_format=MARKDOWN_OUTPUT,
        ocr=ocr,
        disable_ocr=disable_ocr,
        force_ocr=force_ocr,
        extraction_timeout_secs=_extraction_timeout_secs(),
        ocr_strategy=_ocr_strategy(),
        force_ocr_pages=_force_ocr_pages(),
    )


def analysis_config() -> ExtractionConfig:
    """Native extraction for corpus analysis: no OCR, no layout model, tables and languages on."""
    from xberg import ExtractionConfig, LanguageDetectionConfig, PageConfig

    # No OCR block at all: xberg 1.2.7 OCRs a PDF's page images whenever one is present,
    # even disabled (fixed in 1.2.9).
    return ExtractionConfig(
        disable_ocr=True,
        pages=PageConfig(extract_pages=True),
        pdf_options=_pdf_config(extract_tables=True),
        language_detection=LanguageDetectionConfig(enabled=True, detect_multiple=True),
        extraction_timeout_secs=_extraction_timeout_secs(),
    )


def make_extract_batcher() -> ExtractBatcher | None:
    """The extraction batcher for this ingest run, or None when batching is off."""
    config = active_config()
    if not config.batch_extraction:
        return None
    from .batch import ExtractBatcher
    from .xberg import aextract_batch

    return ExtractBatcher(
        size=config.batch_extraction_size,
        config_fn=extraction_config,
        ocr_fn=_ocr_config,
        batch_fn=aextract_batch,
    )


@asynccontextmanager
async def extract_batching() -> AsyncGenerator[None]:
    """Activate extraction batching for the enclosed ingest, when the toggle is on.

    The batcher is set before the block runs so the ingest tasks created inside it
    inherit it in their copied context; off (the default) is a no-op.
    """
    batcher = make_extract_batcher()
    if batcher is None:
        yield
        return
    from .batch import reset_active_batcher, set_active_batcher

    token = set_active_batcher(batcher)
    try:
        yield
    finally:
        await batcher.close()
        reset_active_batcher(token)


def _chunk_pieces(contents: Sequence[str]) -> list[tuple[int, str]]:
    """``(chunk position, text)`` for each piece; a semantic chunk over the token budget
    gives several pieces, so each piece can keep the pages of the chunk it was cut from.
    """
    if not active_config().semantic_chunking:
        return list(enumerate(contents))
    budget = token_budget()
    return [
        (i, piece)
        for i, content in enumerate(contents)
        for piece in fit_token_budget(content, budget)
    ]


def _table_pieces(markdowns: Sequence[str]) -> list[tuple[int, str]]:
    """``(table position, text)`` for each piece of each table, cut to the token budget."""
    if not markdowns:
        return []
    budget = token_budget()
    return [
        (i, piece)
        for i, markdown in enumerate(markdowns)
        for piece in fit_table_budget(markdown, budget)
    ]


def _chunk_pages(page_texts: Sequence[tuple[int, str]]) -> list[tuple[int, str]]:
    """Chunk each page's text. Semantic chunking is off: a single page rarely spans
    multiple topics, so the semantic round-trip is not worth it."""
    return [
        (page_num, chunk)
        for page_num, text in page_texts
        for chunk in chunk_text(text, use_semantic=False)
    ]


async def chunk_and_embed_pages(
    page_texts: Sequence[tuple[int, str]],
    source_name: str,
    content_type: str,
    on_progress: DetailedProgressCallback,
) -> list[ChunkRecord]:
    """Chunk per-page text and embed every chunk. Used by the dataset import path."""
    if not page_texts:
        return []

    # chunk_text runs xberg's synchronous extractor; offload it so a long
    # document does not stall sibling files sharing this event loop.
    all_chunks = await to_ingest_thread(_chunk_pages, page_texts)
    if not all_chunks:
        return []
    texts = [c for _, c in all_chunks]
    sentences = await to_ingest_thread(_enrich_texts, texts, page_texts[0][1], source_name)
    vectors = await to_ingest_thread(
        get_services().embedder.embed_batch,
        await to_ingest_thread(_embed_inputs, texts, None, sentences),
        source=source_name,
        on_progress=on_progress,
    )
    return [
        ChunkRecord(
            source=source_name,
            content_type=content_type,
            chunk_type=ChunkType.RAW,
            page_start=page_num,
            page_end=page_num,
            line_start=0,
            line_end=0,
            chunk=text,
            chunk_index=i,
            vector=vec,
        )
        for i, ((page_num, text), vec) in enumerate(zip(all_chunks, vectors, strict=True))
    ]


def _capture_result_page_texts(
    doc: ExtractedDocument,
    source_name: str,
    content_type: str,
    page_texts_out: list[PageTextRecord] | None,
    picture_texts: Mapping[int, Sequence[str]],
) -> None:
    """Append an extraction's page texts to the export accumulator.

    Paginated documents yield one row per ``doc.pages`` entry; others have no
    page split, so the full ``doc.content`` is recorded as page 0. The row of a
    page also holds the *picture_texts* of that page.
    """
    if page_texts_out is None:
        return
    pages = {page.page_number: page.content for page in doc.pages or []}
    if not pages and doc.content.strip():
        pages = {0: doc.content}
    for number, texts in picture_texts.items():
        parts = (pages.get(number, ""), *texts)
        pages[number] = "\n\n".join(part for part in parts if part.strip())
    page_texts_out.extend(
        _page_text_record(source_name, number, text, content_type) for number, text in pages.items()
    )


def _document_tables(doc: ExtractedDocument) -> list[_ExtractedTable]:
    """The result tables to index as dedicated chunks, when table extraction is on.

    Each table becomes its own chunk carrying xberg's markdown serialization and
    page metadata. The table's flattened text also stays inside the content
    chunks: stripping it there would tear holes in reading-order prose and the
    page-text export, so both are indexed deliberately. The dedicated table
    chunk adds the structured serialization for targeted retrieval.
    """
    if not active_config().table_extraction:
        return []
    return [t for t in (doc.tables or []) if t.markdown and t.markdown.strip()]


def _document_figures(
    doc: ExtractedDocument,
    content_type: str,
    cancel: CancelSignal | None,
    *,
    image_ocr_ran: bool,
) -> list[Figure]:
    """The figures of a PDF with their text, when figure captions are on; else none."""
    if content_type != PDF_CONTENT_TYPE or not _captions_figures():
        return []
    model = str(active_config().vision_model)
    images = doc.images or []
    sizes = _page_sizes(doc)
    reads = not image_ocr_ran and ocr_backend() is not OcrBackendUsed.NONE
    return read_figures(
        pick_figures(images, _scanned_pages(doc), sizes),
        images,
        get_services().provider,
        model,
        ocr_prompt=resolve_ocr_prompt(model) if reads else None,
        text_pages={page.page_number for page in doc.pages or [] if page.content.strip()},
        page_sizes=sizes,
        timeout=_effective_ocr_timeout(),
        cancel=cancel,
    )


def _figure_pieces(captions: Sequence[str]) -> list[tuple[int, str]]:
    """``(figure position, text)`` for each piece of each caption, cut to the token budget."""
    if not captions:
        return []
    budget = token_budget()
    return [
        (i, piece)
        for i, caption in enumerate(captions)
        for piece in fit_token_budget(caption, budget)
    ]


def _warn_empty_ocr(source_name: str, media: str, backend: OcrBackendUsed) -> None:
    """Warn that extraction yielded no text, with advice that matches the backend that ran."""
    if backend is OcrBackendUsed.NONE:
        log.warning(
            "Skipped %s: text extraction produced no usable text. "
            "OCR is off (ocr = off); set ocr to auto to read %s.",
            source_name,
            media,
        )
        return
    if backend is OcrBackendUsed.VISION:
        log.warning(
            "Skipped %s: the vision model returned no usable text for %s.",
            source_name,
            media,
        )
        return
    log.warning(
        "Skipped %s: text extraction produced no usable text. "
        "For better results on %s, configure a vision model via PUT /api/models/vision.",
        source_name,
        media,
    )


def _warn_skipped_scanned_pages(doc: ExtractedDocument, source_name: str) -> None:
    """Warn that OCR being off left the scanned pages of an indexed PDF unread."""
    skipped = _scanned_pages(doc)
    if skipped:
        log.warning(
            "Indexed %s without its scanned pages %s: OCR is off (ocr = off). "
            "Set ocr to auto to read them.",
            source_name,
            ", ".join(str(page) for page in skipped),
        )


def _comparable(text: str) -> str:
    """*text* without the differences the parser makes: Unicode form, CRLF and the ends."""
    return unicodedata.normalize("NFC", text).replace("\r\n", "\n").strip()


def _warn_cut_pages(doc: ExtractedDocument, source_name: str, cut_texts: list[str]) -> None:
    """Log one warning for each page text the repeated-line guard cut, naming its page."""
    if not cut_texts:
        return
    pages = [(str(page.page_number), _comparable(page.content)) for page in doc.pages or []]
    for text in dict.fromkeys(cut_texts):
        # The parser gives the OCR backend no page number, so the text finds the page.
        kept = _comparable(text)
        numbers = [number for number, content in pages if kept in content]
        log.warning(
            "Text is missing from %s of %s. The vision model repeated one line, "
            "so lilbee stopped reading there.",
            f"page {', '.join(numbers)}" if numbers else "a page",
            strip_control_characters(source_name),
        )


async def ingest_document(
    path: Path,
    source_name: str,
    content_type: str,
    *,
    quiet: bool = False,
    on_progress: DetailedProgressCallback = noop_callback,
    page_texts_out: list[PageTextRecord] | None = None,
    cancel: CancelSignal | None = None,
) -> DocumentRecords:
    """Extract, chunk, and embed a document in a single xberg pass, with its metadata.

    xberg extracts native text and, where a page has none, OCRs it through the
    registered backend (lilbee's vision model, or tesseract). xberg reports each
    OCR'd page of a PDF or image as it completes, and a scanned file under Tesseract
    also gets one OCR_START event before its extraction. ``quiet`` is accepted for
    pipeline call compatibility. The returned metadata carries the document's
    extraction title/authors/date and is derived even when extraction yields nothing;
    the OCR report says which backend the extraction ran and how many pages it OCR'd,
    and the failed pages are the ones whose OCR failed.
    """
    del quiet
    doc, ocr = await _extract_document(
        path, source_name, content_type, content_type_to_mode(content_type), on_progress, cancel
    )
    records, meta = await _records_from_document(
        doc,
        source_name,
        content_type,
        on_progress=on_progress,
        page_texts_out=page_texts_out,
        ocr_backend=ocr.backend,
        image_ocr_ran=False,
        cancel=cancel,
    )
    return DocumentRecords(records, meta, ocr, failed_ocr_pages(doc, source_name))


async def ingest_archive(
    path: Path,
    source_name: str,
    content_type: str,
    *,
    on_progress: DetailedProgressCallback = noop_callback,
    cancel: CancelSignal | None = None,
) -> list[MemberRecords]:
    """Extract an archive once and build records for every member, nested archives included.

    The archive itself contributes no chunks. Each member is its own source named
    ``<archive>/<member path>``. xberg unpacks to ``max_archive_depth`` under its
    zip-bomb limits, so depth and size are enforced before this runs.
    """
    doc, ocr = await _extract_document(
        path, source_name, content_type, ExtractMode.PAGINATED, on_progress, cancel
    )
    members: list[MemberRecords] = []
    await _collect_members(doc, source_name, members, on_progress, ocr.backend)
    return members


async def _collect_members(
    doc: ExtractedDocument,
    prefix: str,
    members: list[MemberRecords],
    on_progress: DetailedProgressCallback,
    ocr_backend: OcrBackendUsed,
) -> None:
    # circular: document -> ingest.discovery via the ingest package's pipeline import
    from lilbee.data.ingest.discovery import archive_content_types, classify_file

    unsupported: list[str] = []
    for entry in doc.children or []:
        name = f"{prefix}/{entry.path}"
        # The same gate discovery applies on disk: a member of an unsupported format
        # is never chunked, so an archive of machine output cannot flood the index.
        content_type = classify_file(Path(entry.path))
        if content_type is None:
            unsupported.append(entry.path)
            continue
        if content_type in archive_content_types():
            await _collect_members(entry.result, name, members, on_progress, ocr_backend)
            continue
        page_texts: list[PageTextRecord] = []
        try:
            records, meta = await _records_from_document(
                entry.result,
                name,
                content_type,
                on_progress=on_progress,
                page_texts_out=page_texts,
                ocr_backend=ocr_backend,
                # The archive is not a PDF, so its extraction OCRs the images of each member.
                image_ocr_ran=True,
            )
        except ChunkLimitError as exc:
            raise ChunkLimitError(exc.count, exc.limit, member=name) from None
        failed = failed_ocr_pages(entry.result, name)
        members.append(MemberRecords(name, content_type, records, page_texts, meta, failed))
    if unsupported:
        log.info(
            "Skipped %d member(s) of %s, unsupported format: %s",
            len(unsupported),
            prefix,
            ", ".join(sorted(unsupported)),
        )


def _page_count_config() -> ExtractionConfig:
    """A metadata-only ExtractionConfig: OCR and page bodies off, structure kept."""
    from xberg import ExtractionConfig, PageConfig

    # The pass is metadata-only: no OCR block, disable_ocr set, no page bodies.
    return ExtractionConfig(
        pages=PageConfig(extract_pages=False, insert_page_markers=False),
        disable_ocr=True,
        enable_quality_processing=False,
        pdf_options=_pdf_config(),
    )


@dataclass(frozen=True)
class _PageProbe:
    """What the metadata-only pass read: the page count and whether any page is a scan."""

    pages: int = 0
    has_scanned_pages: bool = False


def _scanned_pages(doc: ExtractedDocument) -> list[int]:
    """The PDF pages xberg found with no usable text layer."""
    fmt = doc.metadata.format
    pdf = fmt.pdf if fmt is not None else None
    return list(pdf.scanned_pages or []) if pdf is not None else []


def _page_sizes(doc: ExtractedDocument) -> dict[int, tuple[float, float]]:
    """The width and height in points of each PDF page whose size xberg reports."""
    structure = doc.metadata.pages
    return {
        page.number: (page.dimensions.width, page.dimensions.height)
        for page in (structure.pages or [] if structure is not None else [])
        if page.dimensions is not None
    }


async def _probe_pages(data: bytes, filename: str) -> _PageProbe:
    """Read *data*'s page count and scanned pages in a metadata-only xberg pass.

    Costs a second structural parse of *data* with OCR and page bodies both off.
    Any failure here returns an empty probe rather than raising, so the caller's
    real extraction still runs and reports its own error.
    """
    from .xberg import aextract_document

    try:
        doc = await aextract_document(
            data, filename=filename, config=_page_count_config(), log_warnings=False
        )
    except Exception:
        log.debug("Page-count probe failed for %s; its OCR start is not announced", filename)
        return _PageProbe()
    return _PageProbe(pages=doc.counts.pages, has_scanned_pages=bool(_scanned_pages(doc)))


async def _announce_tesseract_ocr(
    data: bytes,
    filename: str,
    source_name: str,
    content_type: str,
    on_progress: DetailedProgressCallback,
) -> None:
    """Emit OCR_START when Tesseract will OCR a scanned page of this PDF."""
    if ocr_backend() is not OcrBackendUsed.TESSERACT or not _has_own_pages(content_type):
        return
    probe = await _probe_pages(data, filename)
    if probe.has_scanned_pages:
        on_progress(EventType.OCR_START, OcrStartEvent(file=source_name, total_pages=probe.pages))


def _has_own_pages(content_type: str) -> bool:
    """Whether the file is itself paginated (a PDF or an image), which an archive is not."""
    # The content type, not the extraction mode: ingest_archive always requests PAGINATED.
    return content_type_to_mode(content_type) is ExtractMode.PAGINATED


def _ocr_page_reporter(
    source_name: str, backend: OcrBackendUsed, on_progress: DetailedProgressCallback
) -> Callable[[OcrPageEvent], None]:
    """An xberg progress callback that reports each OCR'd page as an EXTRACT event.

    ``completed`` counts distinct pages, so a page xberg sends to the backend
    more than once still counts once. xberg calls this from a worker thread.
    """

    def _report(event: OcrPageEvent) -> None:
        on_progress(
            EventType.EXTRACT,
            ExtractEvent(
                file=source_name,
                page=event.completed,
                total_pages=event.total,
                ocr_backend=backend,
            ),
        )

    return _report


async def _extract_document(
    path: Path,
    source_name: str,
    content_type: str,
    mode: ExtractMode,
    on_progress: DetailedProgressCallback,
    cancel: CancelSignal | None,
) -> tuple[ExtractedDocument, OcrReport]:
    """Run one xberg pass over *path*, with per-page OCR progress and the extraction trace.

    A set *cancel* stops vision OCR before its next page, and a pass that
    ends under a set *cancel* raises ``CancelledError`` instead of returning a
    partial document. A pass that fails because the backend refused a page for
    the cancel also raises ``CancelledError``, not the wrapped extraction error.
    """
    from .xberg import aextract_document

    data = path.read_bytes()
    await _announce_tesseract_ocr(data, path.name, source_name, content_type, on_progress)
    backend = ocr_backend()
    # An archive gets no reporter: xberg counts its pages across members, each total per member.
    on_page = (
        _ocr_page_reporter(source_name, backend, on_progress)
        if _has_own_pages(content_type)
        else None
    )

    trace_log.debug("extract-start source=%r type=%s", source_name, content_type)
    started = time.perf_counter()
    is_pdf = content_type == PDF_CONTENT_TYPE
    with ocr_request(timeout=_effective_ocr_timeout(), cancel=cancel) as request:
        try:
            batcher = active_extract_batcher()
            if batcher is not None:
                doc = await batcher.submit(
                    mode, data, path.name, request.token, on_page, is_pdf=is_pdf
                )
            else:
                config = extraction_config(mode, is_pdf, ocr_token=request.token)
                # xberg's extract is async; awaiting it keeps the OCR page loop off this thread.
                doc = await aextract_document(
                    data, filename=path.name, config=config, on_progress=on_page
                )
        except Exception as exc:
            if request.cancel_refused.is_set():
                raise asyncio.CancelledError from exc
            raise
    if cancel is not None and cancel.is_set():
        raise asyncio.CancelledError
    _warn_cut_pages(doc, source_name, request.cut_texts)
    elapsed = time.perf_counter() - started
    ocr = OcrReport(backend=backend, pages=_ocr_page_count(doc))

    # One trace line per extraction (filename, timing, counts, OCR pages), plus a
    # vision line for scanned files. Emitted for empty results too (a slow file
    # that yields nothing is worth surfacing).
    trace_extraction(
        ExtractionTrace(
            source=source_name,
            content_type=content_type,
            elapsed_s=elapsed,
            page_count=len(doc.pages or []) or len(doc.chunks or []),
            chunk_count=len(doc.chunks or []),
            ocr=ocr,
        )
    )

    return doc, ocr


def _ocr_page_count(doc: ExtractedDocument) -> int:
    """Pages xberg OCR'd, which are the pages it attaches an OCR confidence to."""
    return sum(1 for page in doc.pages or [] if page.ocr_confidence is not None)


async def _records_from_document(
    doc: ExtractedDocument,
    source_name: str,
    content_type: str,
    *,
    on_progress: DetailedProgressCallback,
    page_texts_out: list[PageTextRecord] | None,
    ocr_backend: OcrBackendUsed,
    image_ocr_ran: bool,
    cancel: CancelSignal | None = None,
) -> tuple[list[ChunkRecord], SourceMeta]:
    """Chunk-cap, page-capture, and embed one extracted document into its records."""
    # Derived before the empty-result return so a scan's title/authors survive zero chunks.
    meta = source_meta_from_extraction(doc.metadata, source_name)

    tables = _document_tables(doc)
    # Figure text is content, so a document of figures alone is not empty.
    figures = await to_ingest_thread(
        _document_figures, doc, content_type, cancel, image_ocr_ran=image_ocr_ran
    )
    if not doc.chunks and not tables and not figures:
        if content_type in (PDF_CONTENT_TYPE, IMAGE_CONTENT_TYPE):
            _warn_empty_ocr(source_name, "scanned documents", ocr_backend)
        return [], meta

    if ocr_backend is OcrBackendUsed.NONE:
        _warn_skipped_scanned_pages(doc, source_name)
    chunks = doc.chunks or []
    pieces = await to_ingest_thread(_chunk_pieces, [chunk.content for chunk in chunks])
    table_pieces = await to_ingest_thread(_table_pieces, [table.markdown for table in tables])
    figure_pieces = await to_ingest_thread(_figure_pieces, [f.text for f in figures])
    enforce_chunk_limit(len(pieces) + len(table_pieces) + len(figure_pieces))
    picture_texts = texts_by_page(doc.images or [], figures)
    _capture_result_page_texts(doc, source_name, content_type, page_texts_out, picture_texts)

    # One EXTRACT event per file so progress subscribers show "extracted N pages"
    # before embedding; result.pages, or the chunk count for non-paginated docs.
    page_count = len(doc.pages or []) or len(doc.chunks or [])
    ran = ocr_backend if _ocr_page_count(doc) else OcrBackendUsed.NONE
    on_progress(
        EventType.EXTRACT,
        ExtractEvent(file=source_name, page=page_count, total_pages=page_count, ocr_backend=ran),
    )

    # Content chunks, table serializations and figure captions share one embed
    # batch; the vector list is split back apart below by position.
    texts = [text for _, text in pieces]
    table_texts = [text for _, text in table_pieces]
    figure_texts = [text for _, text in figure_pieces]
    all_texts = texts + table_texts + figure_texts
    sentences = await to_ingest_thread(
        _enrich_texts, all_texts, texts[0] if texts else "", source_name
    )
    vectors = await to_ingest_thread(
        get_services().embedder.embed_batch,
        await to_ingest_thread(_embed_inputs, all_texts, meta.title, sentences),
        source=source_name,
        on_progress=on_progress,
    )
    records = [
        ChunkRecord(
            source=source_name,
            content_type=content_type,
            chunk_type=ChunkType.RAW,
            page_start=chunks[pos].metadata.first_page or 0,
            page_end=chunks[pos].metadata.last_page or 0,
            line_start=0,
            line_end=0,
            chunk=text,
            chunk_index=i,
            vector=vec,
        )
        for i, ((pos, text), vec) in enumerate(zip(pieces, vectors[: len(texts)], strict=True))
    ]
    # Table chunk indices continue after the content chunks so a source's
    # (source, chunk_index) pairs stay unique.
    records.extend(
        ChunkRecord(
            source=source_name,
            content_type=content_type,
            chunk_type=ChunkType.TABLE,
            page_start=tables[pos].page_number,
            page_end=tables[pos].page_number,
            line_start=0,
            line_end=0,
            chunk=text,
            chunk_index=len(texts) + i,
            vector=vec,
        )
        for i, ((pos, text), vec) in enumerate(
            zip(table_pieces, vectors[len(texts) : len(texts) + len(table_texts)], strict=True)
        )
    )
    first_figure_index = len(texts) + len(table_texts)
    records.extend(
        ChunkRecord(
            source=source_name,
            content_type=content_type,
            chunk_type=ChunkType.FIGURE,
            page_start=figures[pos].page,
            page_end=figures[pos].page,
            line_start=0,
            line_end=0,
            chunk=text,
            chunk_index=first_figure_index + i,
            vector=vec,
        )
        for i, ((pos, text), vec) in enumerate(
            zip(figure_pieces, vectors[first_figure_index:], strict=True)
        )
    )
    return records, meta


def _markdown_h1(text: str) -> str | None:
    """The document's leading ``# Heading``, the best title a note carries.

    Only a top-level ATX heading counts; ``##`` and deeper are sections, not the
    document title. None when the note opens without one.
    """
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# "):
            return stripped[2:].strip() or None
        return None
    return None


async def ingest_markdown(
    path: Path,
    source_name: str,
    on_progress: DetailedProgressCallback = noop_callback,
    page_texts_out: list[PageTextRecord] | None = None,
) -> tuple[list[ChunkRecord], SourceMeta]:
    """Chunk a markdown file with heading context prepended to each chunk.

    Each chunk gets the heading hierarchy path (e.g. "# Setup > ## Install")
    prepended for better retrieval context. When ``page_texts_out`` is given,
    the full text is appended as page 0 for export. The returned metadata's
    title is a crawled page's own title, else the note's leading ``# Heading``,
    else the stem.
    """
    raw_text = await to_ingest_thread(path.read_text, encoding="utf-8", errors="replace")
    page_title = (
        get_services().store.crawl_pages.titles().get(source_name)
        if is_web_source(source_name)
        else None
    )
    meta = SourceMeta(title=derive_title(source_name, page_title or _markdown_h1(raw_text)))
    if not raw_text.strip():
        return [], meta

    # chunk_text runs xberg's synchronous extractor; offload it so a large
    # markdown doc does not stall sibling files sharing this event loop.
    texts = await to_ingest_thread(
        chunk_text, raw_text, mime_type="text/markdown", heading_context=True
    )
    if not texts:
        return [], meta

    enforce_chunk_limit(len(texts))
    if page_texts_out is not None:
        page_texts_out.append(_page_text_record(source_name, 0, raw_text, "text"))

    sentences = await to_ingest_thread(_enrich_texts, texts, raw_text, source_name)
    vectors = await to_ingest_thread(
        get_services().embedder.embed_batch,
        await to_ingest_thread(_embed_inputs, texts, meta.title, sentences),
        source=source_name,
        on_progress=on_progress,
    )
    records = [
        ChunkRecord(
            source=source_name,
            content_type="text",
            chunk_type=ChunkType.RAW,
            page_start=0,
            page_end=0,
            line_start=0,
            line_end=0,
            chunk=t,
            chunk_index=idx,
            vector=vec,
        )
        for idx, (t, vec) in enumerate(zip(texts, vectors, strict=True))
    ]
    return records, meta
