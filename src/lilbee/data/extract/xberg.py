"""Bridge to xberg's async-only ``extract`` for lilbee's call sites.

xberg exposes one ``extract(input, config, on_progress)`` coroutine; lilbee extracts
a single in-memory document at a time, from both async and sync callers.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from lilbee.core.client_text import ClientFacing, for_client, text_for_client
from lilbee.core.config import active_config
from lilbee.data.store import FailedPage
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.runtime.asyncio_loop import run_main
from lilbee.runtime.cpu import cpu_quota

from .backends.embedding import provider_embedders
from .backends.tokenizer import TOKENIZER_SIZING_TYPE, TokenCountError, provider_tokenizers

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from xberg import (
        ConcurrencyConfig,
        ExtractedDocument,
        ExtractInput,
        ExtractionConfig,
        ExtractionResult,
        OcrConfig,
    )
    from xberg.progress import ProgressCallback, ProgressEvent

    from .backends.embedding import FailedEmbeds

log = logging.getLogger(__name__)

# The source of each warning xberg records for its chunking stage.
_CHUNKING_WARNING_SOURCE = "chunking"
_UNREAD_FOR_CLIENT = (
    "lilbee could not extract text from this file. Check the server logs for details."
)


class ChunkingError(ClientFacing, RuntimeError):
    """A document's text could not be split into chunks."""

    def __init__(self) -> None:
        super().__init__("The text could not be split into chunks, so the file was not indexed.")


class ChunkEmbeddingError(ProviderError):
    """A chunking that splits by meaning, with the embedding model, gave no chunks."""

    def __init__(self, cause: str | None = None) -> None:
        advice = cause or (
            "Check that the embedding model is installed and running, then sync again."
        )
        lead = "The text could not be split into chunks by meaning, so the file was not indexed. "
        super().__init__(
            f"{lead}{advice}",
            kind=ProviderErrorKind.CONNECTION,
            public_message=f"{lead}{text_for_client(advice)}",
        )


def _chunking_failure(
    doc: ExtractedDocument, config: ExtractionConfig, failed: FailedEmbeds | None = None
) -> Exception | None:
    """The error of a chunking that was asked for, gave no chunks, and said why; else None."""
    chunking = config.chunking
    if chunking is None or doc.chunks:
        return None
    reasons = [w.message for w in doc.processing_warnings if w.source == _CHUNKING_WARNING_SOURCE]
    if not reasons:
        return None
    log.warning("Chunking failed: %s", "; ".join(reasons))
    if chunking.embedding is None:
        return ChunkingError()
    return ChunkEmbeddingError(failed.words_about(doc.content) if failed else None)


@dataclass(frozen=True)
class BatchItem:
    """One input for :func:`aextract_batch`, with its per-file OCR override and progress."""

    data: bytes
    mime: str | None
    filename: str | None
    ocr: OcrConfig | None
    on_progress: ProgressCallback | None = None


def failed_ocr_pages(doc: ExtractedDocument, name: str) -> tuple[FailedPage, ...]:
    """The pages of *doc*, the file *name*, whose OCR failed; empty when none did.

    Each page's parser error goes to the debug log, in full; the CLI shows warnings on
    the terminal, so a lower level keeps the text off it. The pages carry only the kind
    of failure, so no surface shows the parser's text.
    """
    failures = doc.ocr_page_failures or []
    for failure in failures:
        log.debug("OCR failed on page %d of %s: %s", failure.page, name, failure.error)
    return tuple(FailedPage.ocr(failure.page, recovered=failure.recovered) for failure in failures)


def _input(data: bytes, mime_type: str | None, filename: str | None) -> ExtractInput:
    from xberg import ExtractInput, ExtractInputKind

    return ExtractInput(
        kind=ExtractInputKind.BYTES, bytes=data, mime_type=mime_type, filename=filename
    )


def _concurrency_config() -> ConcurrencyConfig:
    """xberg's thread budget from the active config."""
    from xberg import ConcurrencyConfig

    return ConcurrencyConfig(max_threads=active_config().extraction_threads or cpu_quota())


def _with_concurrency(config: ExtractionConfig) -> ExtractionConfig:
    """*config* carrying the active concurrency; xberg latches the first call's pools."""
    return replace(config, concurrency=_concurrency_config())


def _tokenizer_name(config: ExtractionConfig) -> str | None:
    """The registered tokenizer *config* sizes its chunks with, or None."""
    from xberg import ChunkSizing

    chunking = config.chunking
    # sizing is a ChunkSizing or the plain string "characters".
    if chunking is None or not isinstance(chunking.sizing, ChunkSizing):
        return None
    if chunking.sizing.type != TOKENIZER_SIZING_TYPE:
        return None
    # ChunkSizing exposes the tokenizer name only in its JSON form.
    name: str = json.loads(str(chunking.sizing))["model"]
    return name


def _count_failed_since(config: ExtractionConfig) -> Callable[[], bool]:
    """A check that *config*'s tokenizer failed a count, or lost its provider, after this call."""
    name = _tokenizer_name(config)
    if name is None:
        return lambda: False
    start = provider_tokenizers.failures(name)
    return lambda: start is None or provider_tokenizers.failures(name) != start


def _reads_with_pdfium(config: ExtractionConfig) -> bool:
    """True when *config* picks the pdfium reader for PDFs."""
    from xberg import PdfBackend

    return config.pdf_options is not None and config.pdf_options.backend == PdfBackend.PDFIUM


def _named_failure(message: str, config: ExtractionConfig) -> str:
    """*message*, with the setting to change added when a failure comes from the pdfium reader."""
    if _reads_with_pdfium(config) and "pdfium" in message.lower():
        return f"{message.rstrip('.')}. Set pdf_backend to native to read PDFs without pdfium."
    return message


def _log_pdfium_warnings(
    doc: ExtractedDocument, name: str | None, config: ExtractionConfig
) -> None:
    """Log each processing warning of a pdfium read, which lists the options it cannot apply."""
    if not _reads_with_pdfium(config):
        return
    for warning in doc.processing_warnings:
        log.warning("PDF reader pdfium on %s: %s", name or "document", warning.message)


def _first(result: ExtractionResult, config: ExtractionConfig) -> ExtractedDocument:
    """Return the single extracted document, or raise on an extraction error.

    The error item carries the reason in ``message``; it has no ``__str__``, so
    formatting the item itself would hand the caller an object repr instead of
    the timeout or unsupported-format it is reporting.
    """
    if result.results:
        return result.results[0]
    if result.errors:
        raise for_client(
            RuntimeError(_named_failure(result.errors[0].message, config)),
            _UNREAD_FOR_CLIENT,
        )
    raise for_client(RuntimeError("xberg extraction returned no document"))


async def aextract_document(
    data: bytes,
    mime_type: str | None = None,
    *,
    filename: str | None = None,
    config: ExtractionConfig,
    on_progress: ProgressCallback | None = None,
    log_warnings: bool = True,
) -> ExtractedDocument:
    """Extract one in-memory document. For callers already on the event loop.

    xberg calls *on_progress* once per OCR'd page, from a worker thread, and
    swallows whatever it raises. It also swallows a failed token count, so a count
    that fails during the extraction raises :class:`TokenCountError` here.
    """
    from xberg.exceptions import MissingDependencyError
    from xberg.progress import extract

    count_failed = _count_failed_since(config)
    with provider_embedders.failures() as failed_embeds:
        try:
            result = await extract(
                _input(data, mime_type, filename), _with_concurrency(config), on_progress
            )
        except MissingDependencyError as exc:
            raise for_client(
                RuntimeError(_named_failure(str(exc), config)),
                _UNREAD_FOR_CLIENT,
            ) from exc
    doc = _first(result, config)
    if log_warnings:
        _log_pdfium_warnings(doc, filename, config)
    if count_failed():
        raise TokenCountError
    if failure := _chunking_failure(doc, config, failed_embeds):
        raise failure
    return doc


def _route_by_input(items: list[BatchItem]) -> ProgressCallback | None:
    """One callback handing each batch progress event to its own input's callback."""
    callbacks: dict[int | None, ProgressCallback] = {
        index: item.on_progress for index, item in enumerate(items) if item.on_progress is not None
    }
    if not callbacks:
        return None

    def _route(event: ProgressEvent) -> None:
        callback = callbacks.get(event.input_index)
        if callback is not None:
            callback(event)

    return _route


async def aextract_batch(
    items: list[BatchItem], config: ExtractionConfig
) -> list[ExtractedDocument | Exception]:
    """Extract many inputs in one call, returning one document-or-error per input.

    Each item's OCR config overrides the batch default for that file, and each item's
    ``on_progress`` receives only that file's OCR page events. xberg compacts
    ``results`` to successes in input order and reports failures in ``errors`` by
    input index; this remaps them back to one slot per input. A token count that
    fails during the batch makes every extracted input a :class:`TokenCountError`.
    """
    from xberg import ExtractInput, ExtractInputKind, FileExtractionConfig
    from xberg.exceptions import MissingDependencyError
    from xberg.progress import extract_batch

    inputs = [
        ExtractInput(
            kind=ExtractInputKind.BYTES,
            bytes=item.data,
            mime_type=item.mime,
            filename=item.filename,
            config=FileExtractionConfig(ocr=item.ocr) if item.ocr is not None else None,
        )
        for item in items
    ]
    count_failed = _count_failed_since(config)
    with provider_embedders.failures() as failed_embeds:
        try:
            result = await extract_batch(inputs, _with_concurrency(config), _route_by_input(items))
        except MissingDependencyError as exc:
            raise for_client(
                RuntimeError(_named_failure(str(exc), config)),
                _UNREAD_FOR_CLIENT,
            ) from exc
    failed: dict[int, Exception] = {
        e.index: for_client(
            RuntimeError(_named_failure(e.message, config)),
            _UNREAD_FOR_CLIENT,
        )
        for e in result.errors
    }
    success_indices = [i for i in range(len(items)) if i not in failed]
    by_index: dict[int, ExtractedDocument | Exception] = dict(
        zip(success_indices, result.results, strict=True)
    )
    for index, doc in zip(success_indices, result.results, strict=True):
        _log_pdfium_warnings(doc, items[index].filename, config)
        if failure := _chunking_failure(doc, config, failed_embeds):
            by_index[index] = failure
    # A failed count is the cause of a failed chunking, so it replaces that error.
    if count_failed():
        by_index.update({i: TokenCountError() for i in success_indices})
    by_index.update(failed)
    return [by_index[i] for i in range(len(items))]


def extract_document(
    data: bytes,
    mime_type: str | None = None,
    *,
    filename: str | None = None,
    config: ExtractionConfig,
) -> ExtractedDocument:
    """Extract one in-memory document from synchronous code.

    Uses ``run_main``; if a loop is already running on this thread, drives the
    coroutine on a fresh worker thread so it never re-enters that loop.
    """
    return _run(aextract_document(data, mime_type, filename=filename, config=config))


def _run(coro: Coroutine[None, None, ExtractedDocument]) -> ExtractedDocument:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return run_main(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(contextvars.copy_context().run, run_main, coro).result()
