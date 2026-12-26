"""Coalesce concurrent single-document extractions into one xberg batch call.

Active only when ``cfg.batch_extraction`` is on. Intercepts the pipeline's per-file
extraction coroutines and groups in-flight ones into a single ``extract_batch``,
leaving the per-file contract (progress, admission, results) untouched. No
off-the-shelf async coalescer speaks xberg's per-input config, so the buffer-and-
flush below is hand-rolled. Inputs sharing a mode and PDF-ness share a batch config;
each keeps its own OCR token as a per-file override.
"""

from __future__ import annotations

import asyncio
import contextvars
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .xberg import BatchItem

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from xberg import ExtractedDocument, ExtractionConfig, OcrConfig
    from xberg.progress import ProgressCallback

    from lilbee.data.types import ExtractMode

# Delay before firing a partial batch, so concurrent extractions arriving in the
# same burst join it. Essential for the tail and when fewer than a full batch's
# worth of files are ever admitted at once.
_FLUSH_WINDOW_S = 0.05


@dataclass
class _Pending:
    data: bytes
    filename: str
    ocr_token: str
    on_progress: ProgressCallback | None
    future: asyncio.Future[ExtractedDocument]


class ExtractBatcher:
    """Buffers extraction requests per config and flushes them as one batch call."""

    def __init__(
        self,
        *,
        size: int,
        config_fn: Callable[[ExtractMode, bool], ExtractionConfig],
        ocr_fn: Callable[[str], OcrConfig | None],
        batch_fn: Callable[
            [list[BatchItem], ExtractionConfig], Awaitable[list[ExtractedDocument | Exception]]
        ],
        window: float = _FLUSH_WINDOW_S,
    ) -> None:
        self._size = size
        self._window = window
        self._config_fn = config_fn
        self._ocr_fn = ocr_fn
        self._batch_fn = batch_fn
        self._groups: dict[tuple[ExtractMode, bool], list[_Pending]] = {}
        self._timers: dict[tuple[ExtractMode, bool], asyncio.TimerHandle] = {}
        self._running: set[asyncio.Task[None]] = set()

    async def submit(
        self,
        mode: ExtractMode,
        data: bytes,
        filename: str,
        ocr_token: str,
        on_progress: ProgressCallback | None = None,
        *,
        is_pdf: bool = False,
    ) -> ExtractedDocument:
        """Enqueue one extraction; resolves when its batch completes.

        *on_progress* receives this file's OCR page events only.
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future[ExtractedDocument] = loop.create_future()
        key = (mode, is_pdf)
        group = self._groups.setdefault(key, [])
        group.append(_Pending(data, filename, ocr_token, on_progress, future))
        if len(group) >= self._size:
            self._flush(key)
        elif key not in self._timers:
            self._timers[key] = loop.call_later(self._window, self._flush, key)
        return await future

    def _flush(self, key: tuple[ExtractMode, bool]) -> None:
        timer = self._timers.pop(key, None)
        if timer is not None:
            timer.cancel()
        pending = self._groups.pop(key, [])
        if not pending:
            return
        config = self._config_fn(*key)
        # mime=None: xberg detects the format from the filename, matching the
        # single-file path. Passing lilbee's bare content_type here is rejected.
        items = [
            BatchItem(p.data, None, p.filename, self._ocr_fn(p.ocr_token), p.on_progress)
            for p in pending
        ]
        task = asyncio.ensure_future(self._run(items, config, pending))
        self._running.add(task)
        task.add_done_callback(self._running.discard)

    async def _run(
        self, items: list[BatchItem], config: ExtractionConfig, pending: list[_Pending]
    ) -> None:
        try:
            docs = await self._batch_fn(items, config)
        except Exception as exc:  # whole-batch failure fails every awaiter
            for p in pending:
                if not p.future.done():
                    p.future.set_exception(exc)
            return
        for p, doc in zip(pending, docs, strict=True):
            if p.future.done():
                continue
            if isinstance(doc, BaseException):
                p.future.set_exception(doc)
            else:
                p.future.set_result(doc)

    async def close(self) -> None:
        """Flush every buffered group and await the batches in flight."""
        for key in list(self._groups):
            self._flush(key)
        if self._running:
            await asyncio.gather(*self._running, return_exceptions=True)


_active: contextvars.ContextVar[ExtractBatcher | None] = contextvars.ContextVar(
    "lilbee_extract_batcher", default=None
)


def active_extract_batcher() -> ExtractBatcher | None:
    """The batcher for the current ingest run, or None when batching is off."""
    return _active.get()


def set_active_batcher(batcher: ExtractBatcher) -> contextvars.Token[ExtractBatcher | None]:
    return _active.set(batcher)


def reset_active_batcher(token: contextvars.Token[ExtractBatcher | None]) -> None:
    _active.reset(token)
