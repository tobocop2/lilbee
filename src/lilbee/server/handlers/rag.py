"""Search, ask, and chat handlers (one-shot and streaming)."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

from lilbee.app.memory import SavedMemory, auto_extract, auto_extract_enabled
from lilbee.app.search import clean_results, resolve_vault_path, source_labels
from lilbee.app.services import get_services
from lilbee.core.config import cfg
from lilbee.core.health_warnings import HealthWarning, WarningCode, warnings_payload
from lilbee.core.results import DocumentResult, group
from lilbee.core.security import FileLockUnavailableError
from lilbee.data.store import ChunkType, EmbeddingEngineChangedError, EmbeddingModelMismatchError
from lilbee.data.store.types import SourceType, source_type_of
from lilbee.providers.base import ProviderError, ProviderErrorKind, filter_options
from lilbee.providers.roles import WorkerRole
from lilbee.retrieval.query.compaction import (
    compaction_due,
    foldable,
    history_budget,
    prompt_history,
)
from lilbee.retrieval.query.formatting import (
    StreamingCitationFilter,
    cited_subset,
    strip_llm_citations,
)
from lilbee.retrieval.query.searcher import (
    GROUNDED_REFUSAL,
    SEARCH_NEEDS_EMBEDDER,
    AskResult,
    RagContext,
)
from lilbee.retrieval.reasoning import (
    CAP_NOTICE_TEMPLATE,
    REASONING_EXHAUSTED_NOTICE,
    CapNotice,
    StreamToken,
    effective_reasoning_cap,
    stream_chat_with_cap,
)
from lilbee.runtime.progress import SseErrorCode, SseEvent
from lilbee.server.chat_completions_api.errors import (
    _BACKEND_FAILURE_MESSAGE,
    _INFRASTRUCTURE_KINDS,
    CompletionsErrorCode,
)
from lilbee.server.chat_dispatch.canonical import (
    CanonicalChatRequest,
    CanonicalMessage,
    ContentBlockDelta,
    TextDelta,
    ThinkingDelta,
    text_of,
    thinking_parts_of,
)
from lilbee.server.chat_dispatch.dispatch import (
    ModelDoesNotSupportToolsError,
    ModelNotFoundError,
    dispatch_chat,
    dispatch_chat_stream,
)
from lilbee.server.chat_dispatch.reasoning_cap import nudged_request
from lilbee.server.handlers.sse import (
    SseErrorCodeValue,
    SseStream,
    _resolve_generation_options,
    classify_load_error,
    sse_done,
    sse_error,
    sse_event,
)
from lilbee.server.models import (
    AskResponse,
    CleanedChunk,
    CompactionInfo,
    MemoryExtractedEvent,
    MemoryExtractedItem,
)
from lilbee.sessions import SessionNotFoundError, sessions_enabled

if TYPE_CHECKING:
    from lilbee.core.results import SearchChunk
    from lilbee.retrieval.query import ChatMessage
    from lilbee.retrieval.query.searcher import Searcher

log = logging.getLogger(__name__)


# Unmapped kinds surface as their ProviderErrorKind string; shipped clients branch
# on it. The kinds that describe the backend keep their code and lose their text
# (see _classify_stream_error), so a client can still branch without being handed
# engine internals.
_STREAM_KIND_CODES: dict[ProviderErrorKind, CompletionsErrorCode] = {
    ProviderErrorKind.CONTEXT_OVERFLOW: CompletionsErrorCode.CONTEXT_LENGTH_EXCEEDED,
    ProviderErrorKind.NOT_FOUND: CompletionsErrorCode.MODEL_NOT_FOUND,
    ProviderErrorKind.ENGINE_MISSING: CompletionsErrorCode.ENGINE_MISSING,
}


def _classify_stream_error(exc: BaseException) -> tuple[SseErrorCodeValue | None, str]:
    """Return ``(code, user_message)`` for an SSE error event, typed-exception aware."""
    if isinstance(exc, ModelNotFoundError):
        return CompletionsErrorCode.MODEL_NOT_FOUND, str(exc)
    if isinstance(exc, ModelDoesNotSupportToolsError):
        return CompletionsErrorCode.MODEL_DOES_NOT_SUPPORT_TOOLS, str(exc)
    if isinstance(exc, ProviderError):
        mapped = _STREAM_KIND_CODES.get(exc.kind)
        if mapped is not None:
            return mapped, str(exc)
        code = None if exc.kind is ProviderErrorKind.UNKNOWN else exc.kind
        if exc.kind in _INFRASTRUCTURE_KINDS:
            # Kinds that describe the backend rather than the request. Their text
            # is built at the fleet boundary and carries the dead engine's stderr,
            # so it is logged rather than sent, exactly as the completions surface
            # already does. Both surfaces answer to the same set.
            log.warning("Backend failure on the stream surface: %s", exc)
            return code, _BACKEND_FAILURE_MESSAGE
        return code, str(exc)
    return classify_load_error(str(exc))


class SearchResponse(NamedTuple):
    """Grouped documents for one search and the steps that failed while finding them."""

    documents: list[DocumentResult]
    warnings: tuple[HealthWarning, ...]


def _degraded_frames(warnings: Iterable[HealthWarning]) -> list[str]:
    """One ``search_degraded`` SSE frame carrying *warnings*, or nothing when none failed."""
    payload = warnings_payload(warnings)
    return [sse_event(SseEvent.SEARCH_DEGRADED, {"warnings": payload})] if payload else []


async def search(
    q: str, top_k: int | None = None, chunk_type: ChunkType | None = None
) -> SearchResponse:
    """Search and return grouped DocumentResults with the failed search steps.

    An omitted ``top_k`` resolves to ``cfg.top_k``, read live at call time.
    """
    if not q or not q.strip():
        raise ValueError("query must not be empty")
    resolved_top_k = top_k if top_k is not None else cfg.top_k
    # search() blocks on retrieval; run it off the event loop so other admitted
    # requests stay responsive, matching the sibling ask() handler.
    report = await asyncio.to_thread(
        get_services().searcher.search_report, q, top_k=resolved_top_k, chunk_type=chunk_type
    )
    # A wiki hit reads the store for its page path, so grouping runs on a worker too.
    documents = await asyncio.to_thread(_labelled_documents, report.rows)
    return SearchResponse(documents, report.degraded)


def _labelled_documents(rows: list[SearchChunk]) -> list[DocumentResult]:
    """*rows* grouped by source, each group with its label and vault path."""
    labels = source_labels(rows)
    types: dict[str, SourceType] = {}
    for row in rows:
        types.setdefault(row.source, source_type_of(row.chunk_type))
    return [
        r.model_copy(update={"label": labels[r.source]})
        for r in group(rows, lambda source: resolve_vault_path(source, types[source]))
    ]


async def ask(
    question: str,
    top_k: int = 0,
    options: dict[str, Any] | None = None,
    chunk_type: ChunkType | None = None,
) -> AskResponse:
    """One-shot RAG answer. Returns answer and sources."""
    result = await ask_answer(question, top_k, options, chunk_type)
    # Cleaning reads the stored web titles, so it runs on a worker too.
    return await asyncio.to_thread(_ask_response, result)


async def ask_answer(
    question: str,
    top_k: int = 0,
    options: dict[str, Any] | None = None,
    chunk_type: ChunkType | None = None,
) -> AskResult:
    """One-shot RAG answer as the searcher returns it, after memory extraction."""
    if not question or not question.strip():
        raise ValueError("question must not be empty")
    opts = _resolve_generation_options(options)
    searcher = get_services().searcher
    # ask_raw blocks for retrieval plus the whole generation; run it off the
    # event loop so other admitted requests stay responsive.
    result = await asyncio.to_thread(
        searcher.ask_raw,
        question,
        top_k=top_k,
        options=opts,
        chunk_type=chunk_type,
    )
    # Mirror the streaming ask path: auto-extract memories from a real answer,
    # but never from the search-needs-embedder refusal ask_raw returns.
    if not await asyncio.to_thread(searcher.search_unavailable):
        await _store_extracted_memories(question, result.answer)
    return result


def _ask_response(result: AskResult) -> AskResponse:
    """The one-shot ask response for *result*; reads the store, so call it off the loop."""
    return AskResponse(
        answer=result.answer,
        sources=_cleaned_chunks(result.sources, result.sources),
        cited_sources=_cleaned_chunks(result.cited_sources, result.sources),
        retrieval_query=result.retrieval_query,
        dropped_sources=_cleaned_chunks(result.dropped_sources, result.sources),
        warnings=result.degraded,
    )


def _cleaned_chunks(
    chunks: list[SearchChunk], answered_from: list[SearchChunk] | None = None
) -> list[CleanedChunk]:
    """*chunks* as response models, numbered by the retrieved list *answered_from*."""
    return [CleanedChunk(**c) for c in clean_results(chunks, answered_from or [])]


def _chat_warming_events() -> list[str]:
    """One ``warming`` SSE event when the chat server is cold, else nothing.

    A cold chat server blocks the first token while it loads; the early event
    lets the client show a warming state instead of an apparently-dead stream.
    """
    if get_services().provider.role_ready(WorkerRole.CHAT):
        return []
    log.info("Chat engine cold; streaming a warming notice before the first token.")
    return [sse_event(SseEvent.WARMING, {"role": WorkerRole.CHAT.value})]


async def _warming_frames() -> list[str]:
    """The warming notice for a cold chat engine, probed on a worker.

    The chat stream yields it before retrieval, which can wait on the cold engine.
    """
    return await asyncio.to_thread(_chat_warming_events)


def _put_answer_token(
    content: str,
    put: Callable[[str | None], None],
    cite_filter: StreamingCitationFilter | None,
    answer_parts: list[str],
) -> None:
    """Filter one streamed answer chunk (dropping a model Sources block on
    grounded turns), record it, and push it to the SSE queue."""
    token = cite_filter.feed(content) if cite_filter else content
    if token:
        answer_parts.append(token)
        put(sse_event(SseEvent.TOKEN, {"token": token}))


def _put_answer_tail(
    put: Callable[[str | None], None],
    cite_filter: StreamingCitationFilter | None,
    answer_parts: list[str],
) -> None:
    """Release any answer text the filter held back once the stream ends."""
    if cite_filter is None:
        return
    tail = cite_filter.flush()
    if tail:
        answer_parts.append(tail)
        put(sse_event(SseEvent.TOKEN, {"token": tail}))


def _run_llm_stream(
    messages: list[ChatMessage],
    opts: dict[str, Any] | None,
    put: Callable[[str | None], None],
    cancel: threading.Event,
    error_holder: list[BaseException],
    answer_parts: list[str],
    cite_filter: StreamingCitationFilter | None,
) -> None:
    """Forward tokens from the cap-aware chat orchestrator into the SSE queue.

    Answer tokens (not reasoning) are also accumulated into *answer_parts* so the
    caller can feed the finished answer to auto-extraction. When *cite_filter* is
    set (grounded turns), answer tokens pass through it so a model-generated
    ``Sources:`` block never reaches the client alongside the authoritative
    SOURCES event; ungrounded turns pass ``None`` and stream verbatim.
    """
    try:
        events = stream_chat_with_cap(
            get_services().provider,
            cast("list[dict[str, Any]]", messages),
            options=opts,
            show_reasoning=cfg.show_reasoning,
            cap_chars=effective_reasoning_cap(),
        )
        for event in events:
            if cancel.is_set():
                events.close()
                break
            if isinstance(event, CapNotice):
                put(
                    sse_event(
                        SseEvent.REASONING,
                        {"token": CAP_NOTICE_TEMPLATE.format(chars=event.cap_chars)},
                    )
                )
            elif event.is_reasoning:
                put(sse_event(SseEvent.REASONING, {"token": event.content}))
            else:
                _put_answer_token(event.content, put, cite_filter, answer_parts)
    except Exception as exc:
        error_holder.append(exc)
    finally:
        _put_answer_tail(put, cite_filter, answer_parts)
        put(None)


async def _store_extracted_memories(question: str, answer: str) -> list[SavedMemory]:
    """Run the auto-extraction LLM pass off the event loop and return stored memories.

    The pass is best effort and never raises: an empty list comes back when the
    answer is empty, when auto-extraction is off, and when the pass itself fails.
    A failure is logged with its traceback.
    """
    if not answer or not auto_extract_enabled():
        return []
    try:
        return await asyncio.to_thread(auto_extract, question, answer)
    except Exception:
        log.exception("auto-extraction failed; the answer is unaffected")
        return []


@dataclass(frozen=True)
class _AnsweredTurn:
    """The turn a trailer stage reads: the question and the full answer the client has."""

    question: str
    answer: str


@dataclass
class _TurnRecord:
    """Filled by an answer stream just before it sends done; empty for a refusal.

    ``notes_unsaved`` is set when the turn's notes did not reach the session.
    """

    answered: _AnsweredTurn | None = None
    notes_unsaved: HealthWarning | None = None


async def _memory_trailer(turn: _AnsweredTurn) -> list[str]:
    """The ``memory_extracted`` frame when the turn auto-saved a memory, else nothing."""
    stored = await _store_extracted_memories(turn.question, turn.answer)
    if not stored:
        return []
    event = MemoryExtractedEvent(
        count=len(stored),
        items=[MemoryExtractedItem(id=m.id, kind=m.kind, text=m.text) for m in stored],
    )
    return [sse_event(SseEvent.MEMORY_EXTRACTED, event.model_dump(mode="json"))]


async def _then_trailer(
    answer_stream: Callable[[_TurnRecord], AsyncGenerator[str, None]],
) -> AsyncGenerator[str, None]:
    """Run an answer stream to its done frame, then the trailer stage after it.

    The answer stream ends at done, so done goes out before the trailer starts.
    The trailer runs only on an answered turn, on the same response. A trailer
    that raises is logged and dropped here, so it never becomes an error frame
    that would replace an answer the client already has. A notes save that
    failed before the answer is reported here, as the last frame of the
    stream: the released obsidian-lilbee stops at any frame after done except
    memory_extracted, so an earlier error would cost it the trailer.
    """
    record = _TurnRecord()
    async for frame in answer_stream(record):
        yield frame
    if record.answered is not None:
        try:
            frames = await _memory_trailer(record.answered)
        except Exception:
            log.exception("a stream trailer failed after done; the answer is unaffected")
            frames = []
        for frame in frames:
            yield frame
    if record.notes_unsaved is not None:
        yield sse_error(record.notes_unsaved.line, code=SseErrorCode.NOTES_NOT_SAVED)


def _mismatch_detail(exc: EmbeddingModelMismatchError) -> str | None:
    """The index's persisted embedder when dims match, so a client can offer to
    adopt it; None when they don't match and adoption wouldn't help."""
    return exc.persisted_model if exc.dims_match else None


async def _emit_sources_and_done(
    question: str,
    answer_parts: list[str],
    sources: list[SearchChunk],
    record: _TurnRecord,
) -> AsyncGenerator[str, None]:
    """Emit the trailing SOURCES event and ``done``, and record the answered turn.

    SOURCES carries the cited subset (what the answer referenced), falling back to
    the full retrieved set when the answer cited nothing, mirroring
    ``Searcher.ask_stream``. Recalled memories always ride along: they were in the
    prompt whether the answer cited a document or not. ``done`` is the last
    frame; the trailer stage reads *record* after it.
    """
    answer = "".join(answer_parts)
    cited = cited_subset(answer, sources)
    if cited:
        cited_sources = {c.source for c in cited}
        memories = [s for s in sources if s.memory_id is not None and s.source not in cited_sources]
        source_list = [*cited, *memories]
    else:
        source_list = sources
    # clean_results reads the stored web titles, so it runs on a worker.
    yield sse_event(SseEvent.SOURCES, await asyncio.to_thread(clean_results, source_list, sources))
    record.answered = _AnsweredTurn(question, answer)
    yield sse_done({})


async def _stream_rag_response(
    record: _TurnRecord,
    question: str,
    history: list[ChatMessage] | None = None,
    top_k: int = 0,
    options: dict[str, Any] | None = None,
    chunk_type: ChunkType | None = None,
) -> AsyncGenerator[str, None]:
    """SSE streaming for the ask (search) endpoint.

    Mirrors ``Searcher.ask_stream`` so streaming, one-shot, and CLI ask agree:
    search mode with no embedder refuses cleanly, chat mode answers ungrounded,
    otherwise the answer is grounded in retrieved sources.
    """
    yield ""  # force generator

    for warming in await _warming_frames():
        yield warming

    searcher = get_services().searcher
    if await asyncio.to_thread(searcher.search_unavailable):
        # Search needs an embedder to ground. Mirror Searcher.ask_stream by
        # returning the refusal as a normal answer token (not an SSE error) so the
        # streaming, one-shot, and CLI ask paths all surface it the same way.
        yield sse_event(SseEvent.TOKEN, {"token": SEARCH_NEEDS_EMBEDDER})
        yield sse_event(SseEvent.SOURCES, [])
        yield sse_done({})
        return
    # Retrieval embeds, searches, reranks, and can spend an LLM call expanding
    # the query. On the loop it stalls every other admitted request for the whole
    # turn; the non-streaming siblings already thread the same work.
    retrieval_off = await asyncio.to_thread(searcher.skip_retrieval)
    results, messages, preempt = await asyncio.to_thread(
        _resolve_stream_context,
        searcher,
        question,
        history,
        top_k,
        chunk_type,
        retrieval_off=retrieval_off,
    )
    for frame in preempt:
        yield frame
    if messages is None:
        return

    opts = _resolve_generation_options(options) or cfg.generation_options()

    sse = SseStream()
    error_holder: list[BaseException] = []
    answer_parts: list[str] = []
    # Only grounded turns append an authoritative SOURCES event, so only they
    # need a model-generated Sources block suppressed.
    cite_filter = StreamingCitationFilter() if results else None

    # The copied context keeps the request's config pin on the stream's thread.
    executor_fut = sse.loop.run_in_executor(
        None,
        contextvars.copy_context().run,
        _run_llm_stream,
        messages,
        opts,
        sse.put_threadsafe,
        sse.cancel,
        error_holder,
        answer_parts,
        cite_filter,
    )
    task = asyncio.ensure_future(executor_fut)
    async for event in sse.drain(task, "RAG stream"):
        yield event

    if error_holder:
        exc = error_holder[0]
        raw = str(exc)
        code, user_message = _classify_stream_error(exc)
        log.warning("Stream error: %s", raw)
        yield sse_error(user_message, code=code, detail=raw if code else None)
        sse.cancel.set()
        return

    # Ensure executor thread has finished before yielding final events
    await executor_fut

    async for event in _emit_sources_and_done(question, answer_parts, results, record):
        yield event


def ask_stream(
    question: str,
    top_k: int = 0,
    options: dict[str, Any] | None = None,
    chunk_type: ChunkType | None = None,
) -> AsyncGenerator[str, None]:
    """Yield SSE events: token, sources, done, then any trailer such as memory_extracted."""
    return _then_trailer(
        lambda record: _stream_rag_response(
            record, question, top_k=top_k, options=options, chunk_type=chunk_type
        )
    )


def _compaction_pending(history: list[ChatMessage], summary: str) -> bool:
    """Whether this turn will fold turns into notes before answering."""
    budget = history_budget(cfg.chat_n_ctx_target)
    return bool(
        cfg.chat_compaction
        and compaction_due(history, summary, max_tokens=budget)
        and foldable(history)
    )


def _manage_history(
    history: list[ChatMessage],
    summary: str,
    on_batch: Callable[[int, int], None] | None = None,
) -> tuple[list[ChatMessage], CompactionInfo | None]:
    """Apply the TUI's pre-turn context discipline to an HTTP conversation."""
    info: CompactionInfo | None = None
    if _compaction_pending(history, summary):
        dropped = foldable(history)
        result = get_services().searcher.summarize_history(dropped, summary, on_batch=on_batch)
        history = history[len(dropped) :]
        summary = result.summary
        info = CompactionInfo(
            summary=result.summary, condensed=result.condensed, stranded=result.stranded
        )
    return _history_share(history, summary), info


def _history_share(history: list[ChatMessage], summary: str) -> list[ChatMessage]:
    """The history this turn carries, fitted by the chat engine's count where it has one."""
    return prompt_history(
        history,
        summary,
        max_tokens=history_budget(cfg.chat_n_ctx_target),
        count=get_services().provider.count_chat_text_tokens,
    )


async def _context_management_frames(
    history: list[ChatMessage], summary: str, session_id: str | None, record: _TurnRecord
) -> AsyncGenerator[str | tuple[list[ChatMessage], CompactionInfo | None], None]:
    """Manage this turn's history off-loop, yielding its SSE frames, then the result.

    Yields the ``compacting`` announcement, per-batch progress frames, and the
    closing ``compaction`` frame (str items), persisting a fresh summary along
    the way; the ``(history, info)`` tuple arrives exactly once, last. A failed
    save goes on *record*, so the error follows the answer instead of ending it.
    """
    if not _compaction_pending(history, summary):
        # Windowing only: no summary call to announce; the share may ask the engine's count.
        yield await asyncio.to_thread(_manage_history, history, summary)
        return

    # Condensing blocks this turn on model calls; announce it like warming, then
    # relay per-batch progress. SseStream carries the heartbeats and the
    # client-disconnect cancellation every other streaming endpoint here gets.
    yield sse_event(SseEvent.COMPACTING, {})
    stream = SseStream()

    def _on_batch(batch: int, total: int) -> None:
        stream.put_threadsafe(sse_event(SseEvent.COMPACTING, {"batch": batch, "batches": total}))

    async def _condense() -> tuple[list[ChatMessage], CompactionInfo | None]:
        try:
            return await asyncio.to_thread(_manage_history, history, summary, _on_batch)
        finally:
            stream.put_threadsafe(None)

    task = asyncio.ensure_future(_condense())
    async for frame in stream.drain(task, "Compaction stream"):
        yield frame
    try:
        managed_history, compaction = await task
    except Exception:
        # Condensing is best-effort: a failed fold degrades to plain windowing,
        # which is what this turn would have done with compaction off. Losing the
        # summary costs context; failing the turn costs the user their answer.
        log.warning("Compaction failed; falling back to windowing", exc_info=True)
        yield (await asyncio.to_thread(_history_share, history, summary), None)
        return
    if compaction is not None:
        record.notes_unsaved = await asyncio.to_thread(_persist_summary, session_id, compaction)
        yield sse_event(SseEvent.COMPACTION, compaction.model_dump())
    yield (managed_history, compaction)


_NOTES_NOT_SAVED = HealthWarning(
    code=WarningCode.NOTES_NOT_SAVED,
    message="The notes for this chat were not saved to its session.",
    remedy="Check that the disk has free space and the data folder is writable.",
)
_NOTES_LOCKED = HealthWarning(
    code=WarningCode.NOTES_NOT_SAVED,
    message="The notes for this chat were not saved to its session.",
    remedy="Another process holds the notes. Try again in a moment.",
)


def _persist_summary(session_id: str | None, info: CompactionInfo | None) -> HealthWarning | None:
    """Store fresh notes on the session; return a warning when the write fails.

    A session deleted mid-chat is tolerated. A disk error is logged and
    reported, so the answer the turn already has still reaches the client.
    """
    if info is None or not session_id or not info.summary or not sessions_enabled():
        return None
    try:
        get_services().session_store.set_summary(session_id, info.summary)
    except SessionNotFoundError:
        return None
    except FileLockUnavailableError:
        log.warning("The chat notes of session %s are locked", session_id, exc_info=True)
        return _NOTES_LOCKED
    except OSError:
        log.warning("Could not save the chat notes for session %s", session_id, exc_info=True)
        return _NOTES_NOT_SAVED
    return None


class _ChatGrounding(NamedTuple):
    """Retrieval outcome for a one-shot chat turn.

    A set ``early`` is the finished response (a refusal or a canned answer);
    otherwise ``messages`` lead the model call and ``sources`` ground it.
    ``warnings`` holds the failed search steps and a failed notes save.
    """

    early: AskResponse | None
    sources: list[SearchChunk]
    messages: list[ChatMessage]
    retrieval_query: str | None
    dropped: list[SearchChunk]
    warnings: list[HealthWarning]
    compaction: CompactionInfo | None


def _prepare_chat_turn(
    searcher: Searcher,
    question: str,
    history: list[ChatMessage],
    summary: str,
    session_id: str | None,
    top_k: int | None,
    chunk_type: ChunkType | None,
) -> _ChatGrounding:
    """Run every blocking step before the model call; run it on a worker."""
    if top_k != 0 and searcher.search_unavailable():
        # No embedder, so search can't ground; an explicit top_k 0 needs none.
        early = AskResponse(answer=SEARCH_NEEDS_EMBEDDER, sources=[], cited_sources=[])
        return _ChatGrounding(early, [], [], None, [], [], None)
    history, compaction = _manage_history(history, summary)
    unsaved = _persist_summary(session_id, compaction)
    notes = [unsaved] if unsaved is not None else []
    if _retrieval_off(searcher, top_k):
        # Chat-only mode or an explicit top_k:0 pure-LLM call.
        messages = searcher.direct_messages(question, history)
        return _ChatGrounding(None, [], messages, None, [], notes, compaction)
    # The searcher's own pre-retrieval ladder, so surfaces cannot drift.
    intent = searcher.begin_intent(question)
    pre_answer = searcher.pre_retrieval_answer(question, intent)
    if pre_answer is not None:
        early = AskResponse(
            answer=pre_answer, sources=[], cited_sources=[], compaction=compaction, warnings=notes
        )
        return _ChatGrounding(early, [], [], None, [], notes, compaction)
    rag = searcher.build_rag_context(
        question, top_k=top_k or 0, history=history, chunk_type=chunk_type, intent=intent
    )
    warnings = [*rag.degraded, *notes]
    if rag.refused:
        early = AskResponse(
            answer=GROUNDED_REFUSAL,
            sources=[],
            cited_sources=[],
            compaction=compaction,
            warnings=warnings,
        )
        return _ChatGrounding(early, [], [], None, [], warnings, compaction)
    return _ChatGrounding(
        None,
        rag.results,
        rag.messages,
        rag.retrieval_query,
        rag.dropped or [],
        warnings,
        compaction,
    )


def _chat_response(answer: str, turn: _ChatGrounding) -> AskResponse:
    """Build the chat response; labelling sources reads the store, so run it on a worker."""
    sources = turn.sources
    return AskResponse(
        answer=answer,
        sources=_cleaned_chunks(sources, sources),
        cited_sources=_cleaned_chunks(cited_subset(strip_llm_citations(answer), sources), sources),
        compaction=turn.compaction,
        retrieval_query=turn.retrieval_query,
        dropped_sources=_cleaned_chunks(turn.dropped, sources),
        warnings=turn.warnings,
    )


async def chat(
    question: str,
    history: list[ChatMessage],
    top_k: int | None = None,
    options: dict[str, Any] | None = None,
    chunk_type: ChunkType | None = None,
    summary: str = "",
    session_id: str | None = None,
) -> AskResponse:
    """Chat with history. Returns answer and sources via canonical dispatch."""
    # Embedder, store and provider reads block, so they run on one worker.
    turn = await asyncio.to_thread(
        _prepare_chat_turn,
        get_services().searcher,
        question,
        history,
        summary,
        session_id,
        top_k,
        chunk_type,
    )
    if turn.early is not None:
        return turn.early
    req = _build_canonical_request(turn.messages, options)
    response = await asyncio.to_thread(dispatch_chat, req)
    answer = text_of(response.content)
    reasoning = thinking_parts_of(response.content)
    if cfg.show_reasoning:
        answer = "\n\n".join([*reasoning, answer] if answer else reasoning)
    if not cfg.show_reasoning and not answer.strip() and any(part.strip() for part in reasoning):
        # The model emitted only reasoning (none of it shown) and no final
        # answer. Surface that distinctly instead of a silent empty string the
        # caller can't tell apart from a legitimate empty response (bb-cpu). The
        # synthetic notice is not an answer, so -- like the search-needs-embedder
        # refusal -- it doesn't seed memory.
        answer = REASONING_EXHAUSTED_NOTICE
    else:
        await _store_extracted_memories(question, answer)
    return await asyncio.to_thread(_chat_response, answer, turn)


def chat_stream(
    question: str,
    history: list[ChatMessage],
    top_k: int | None = None,
    options: dict[str, Any] | None = None,
    chunk_type: ChunkType | None = None,
    summary: str = "",
    session_id: str | None = None,
) -> AsyncGenerator[str, None]:
    """Stream RAG chat tokens through canonical dispatch as token/sources/done events.

    Any trailer, such as memory_extracted, follows done.
    """
    return _then_trailer(
        lambda record: _stream_chat_response(
            record,
            question,
            history=history,
            top_k=top_k,
            options=options,
            chunk_type=chunk_type,
            summary=summary,
            session_id=session_id,
        )
    )


class _StreamResolution(NamedTuple):
    """Retrieval outcome for a streaming turn.

    ``preempt_frames`` are emitted verbatim before anything else; ``messages``
    of ``None`` means the stream ends after them (a direct exact-scan answer
    or a clean refusal/error), otherwise they lead the answer.
    """

    sources: list[SearchChunk]
    messages: list[ChatMessage] | None
    preempt_frames: list[str]


class _ChatStreamPlan(NamedTuple):
    """Leading SSE frames plus the grounded context for a chat stream.

    A ``None`` context means the turn can't proceed: emit the frames (a clean
    refusal or error) and stop.
    """

    frames: list[str]
    context: RagContext | None


def _resolve_chat_stream_context(
    searcher: Searcher,
    question: str,
    history: list[ChatMessage],
    top_k: int | None,
    chunk_type: ChunkType | None,
) -> _ChatStreamPlan:
    frames: list[str] = []
    if top_k != 0 and searcher.search_unavailable():
        # Search mode with no embedder can't ground; refuse cleanly with the same
        # token the ask stream emits instead of silently answering off-corpus.
        # An explicit top_k 0 runs no search, so it needs no embedder.
        frames += [
            sse_event(SseEvent.TOKEN, {"token": SEARCH_NEEDS_EMBEDDER}),
            sse_event(SseEvent.SOURCES, []),
            sse_done({}),
        ]
        return _ChatStreamPlan(frames, None)
    # Retrieval itself is resolved by the shared helper, so the chat stream
    # routes empty libraries and count questions exactly like the ask stream.
    sources, messages, preempt = _resolve_stream_context(
        searcher,
        question,
        history,
        top_k,
        chunk_type,
        retrieval_off=_retrieval_off(searcher, top_k),
    )
    frames += preempt
    if messages is None:
        return _ChatStreamPlan(frames, None)
    return _ChatStreamPlan(frames, RagContext(sources, messages))


async def _stream_chat_response(
    record: _TurnRecord,
    question: str,
    history: list[ChatMessage],
    top_k: int | None,
    options: dict[str, Any] | None,
    chunk_type: ChunkType | None,
    summary: str = "",
    session_id: str | None = None,
) -> AsyncGenerator[str, None]:
    """Drive ``dispatch_chat_stream`` and emit reasoning/token/sources/done SSE events."""
    async for item in _context_management_frames(history, summary, session_id, record):
        if isinstance(item, str):
            yield item
            continue
        history, _compaction = item
    for warming in await _warming_frames():
        yield warming
    frames, ctx = await asyncio.to_thread(
        _resolve_chat_stream_context, get_services().searcher, question, history, top_k, chunk_type
    )
    for frame in frames:
        yield frame
    if ctx is None:
        return
    async for frame in _chat_answer_frames(
        record, question, _build_canonical_request(ctx.messages, options), ctx.results
    ):
        yield frame


async def _chat_answer_frames(
    record: _TurnRecord, question: str, req: CanonicalChatRequest, sources: list[SearchChunk]
) -> AsyncGenerator[str, None]:
    """Stream the model's answer as SSE frames, then the sources and done."""
    answer_parts: list[str] = []
    # Only grounded turns append an authoritative SOURCES event, so only they
    # need a model-generated Sources block suppressed.
    cite_filter = StreamingCitationFilter() if sources else None
    try:
        async for event in _cap_aware_chat_events(req):
            frame = _chat_answer_frame(event, cite_filter, answer_parts)
            if frame:
                yield frame
    except Exception as exc:
        raw = str(exc)
        code, user_message = _classify_stream_error(exc)
        log.warning("Stream error: %s", raw)
        yield sse_error(user_message, code=code, detail=raw if code else None)
        return

    tail_frame = _chat_answer_tail_frame(cite_filter, answer_parts)
    if tail_frame:
        yield tail_frame

    async for frame in _emit_sources_and_done(question, answer_parts, sources, record):
        yield frame


async def _cap_aware_chat_events(
    req: CanonicalChatRequest,
) -> AsyncIterator[StreamToken | CapNotice]:
    """Run ``dispatch_chat_stream``, split reasoning, and re-issue on cap-fire.

    Mirrors :func:`stream_chat_with_cap` but consumes the canonical async
    stream. ``CapNotice`` is yielded once between the truncated reasoning
    and the continuation answer; ``StreamToken`` carries the
    reasoning-vs-response split for downstream SSE shaping. When reasoning
    runs but no final answer follows, a closing ``StreamToken`` carrying
    ``REASONING_EXHAUSTED_NOTICE`` is yielded so the run isn't silent (bb-cpu).
    """
    cap_chars = effective_reasoning_cap()
    show = cfg.show_reasoning
    answered = False

    first = _ReasoningTally()
    async for tok in _drive_stream(dispatch_chat_stream(req), first, show, cap_chars):
        answered = answered or (not tok.is_reasoning and bool(tok.content))
        yield tok

    if cap_chars > 0 and first.chars > cap_chars:
        yield CapNotice(cap_chars=cap_chars)
        nudged = nudged_request(req)
        async for tok in _drive_stream(
            dispatch_chat_stream(nudged), _ReasoningTally(), show, cap_chars=0
        ):
            answered = answered or bool(tok.content)
            # Continuation tokens are always treated as final-answer text.
            yield StreamToken(content=tok.content, is_reasoning=False)

    if first.chars > 0 and not answered:
        # The model spent its budget reasoning and produced no final answer;
        # a distinct notice tells a reasoning-only run apart from a completed one.
        yield StreamToken(content=REASONING_EXHAUSTED_NOTICE, is_reasoning=False)


@dataclass
class _ReasoningTally:
    """Characters of reasoning one stream has carried, hidden or shown."""

    chars: int = 0


async def _drive_stream(
    stream: AsyncIterator[Any],
    tally: _ReasoningTally,
    show: bool,
    cap_chars: int,
) -> AsyncIterator[StreamToken]:
    """Classify the text and thinking deltas of *stream*; stop on cap-fire.

    Reasoning counts toward *tally* whether or not *show* lets it through.
    """
    cap_fired = False
    try:
        async for event in stream:
            if not isinstance(event, ContentBlockDelta):
                continue
            if isinstance(event.delta, ThinkingDelta):
                tally.chars += len(event.delta.text)
                if show and event.delta.text:
                    yield StreamToken(content=event.delta.text, is_reasoning=True)
                if cap_chars > 0 and tally.chars > cap_chars:
                    cap_fired = True
                    break
            elif isinstance(event.delta, TextDelta) and event.delta.text:
                yield StreamToken(content=event.delta.text, is_reasoning=False)
    finally:
        if cap_fired:
            await _aclose(stream)


async def _aclose(stream: AsyncIterator[Any]) -> None:
    """Best-effort close for async-generator-shaped streams."""
    if not isinstance(stream, AsyncGenerator):
        return
    with contextlib.suppress(Exception):
        await stream.aclose()


def _sse_for_chat_event(event: StreamToken | CapNotice) -> str:
    """Render one orchestrator event as an SSE frame with the right channel."""
    if isinstance(event, CapNotice):
        return sse_event(
            SseEvent.REASONING,
            {"token": CAP_NOTICE_TEMPLATE.format(chars=event.cap_chars)},
        )
    kind = SseEvent.REASONING if event.is_reasoning else SseEvent.TOKEN
    return sse_event(kind, {"token": event.content})


def _chat_answer_frame(
    event: StreamToken | CapNotice,
    cite_filter: StreamingCitationFilter | None,
    answer_parts: list[str],
) -> str:
    """Render the SSE frame for one chat event and record answer text, dropping a
    model Sources block on grounded turns. Returns '' when nothing should emit.

    The reasoning-exhausted notice streams to the client but is not a real
    answer, so it is left out of *answer_parts*: it seeds no memory and is not
    treated as a citation source.
    """
    is_answer = (
        isinstance(event, StreamToken)
        and not event.is_reasoning
        and event.content != REASONING_EXHAUSTED_NOTICE
    )
    if not is_answer:
        return _sse_for_chat_event(event)
    content = cast("StreamToken", event).content
    if cite_filter is None:
        answer_parts.append(content)
        return _sse_for_chat_event(event)
    shown = cite_filter.feed(content)
    if not shown:
        return ""
    answer_parts.append(shown)
    return sse_event(SseEvent.TOKEN, {"token": shown})


def _chat_answer_tail_frame(
    cite_filter: StreamingCitationFilter | None,
    answer_parts: list[str],
) -> str:
    """SSE frame releasing any answer text the filter held back, or '' if none."""
    if cite_filter is None:
        return ""
    tail = cite_filter.flush()
    if not tail:
        return ""
    answer_parts.append(tail)
    return sse_event(SseEvent.TOKEN, {"token": tail})


def _retrieval_off(searcher: Searcher, top_k: int | None) -> bool:
    """Whether this /api/chat turn bypasses RAG.

    An explicit ``top_k == 0`` is a pure-LLM call: answer without retrieval. An
    unspecified ``top_k`` (``None``) uses the configured default and grounds
    normally. Chat-only mode or a missing embedder also bypass.
    """
    return top_k == 0 or searcher.skip_retrieval()


def _resolve_stream_context(
    searcher: Searcher,
    question: str,
    history: list[ChatMessage] | None,
    top_k: int | None,
    chunk_type: ChunkType | None,
    *,
    retrieval_off: bool,
) -> _StreamResolution:
    """Resolve retrieval for a streaming handler.

    Shared by the ask and chat streams so the two paths cannot drift: both
    route count questions to the exact scan, surface an embedder mismatch as
    a coded SSE error, and report empty retrieval the same way.
    """
    if retrieval_off:
        return _StreamResolution([], searcher.direct_messages(question, history), [])
    # The searcher's own pre-retrieval ladder (empty library, count routing,
    # memory-awareness), so the stream surfaces cannot drift from ask_raw.
    intent = searcher.begin_intent(question)
    pre_answer = searcher.pre_retrieval_answer(question, intent)
    if pre_answer is not None:
        frames = [
            sse_event(SseEvent.TOKEN, {"token": pre_answer}),
            sse_event(SseEvent.SOURCES, []),
            sse_done({}),
        ]
        return _StreamResolution([], None, frames)
    try:
        rag = searcher.build_rag_context(
            question, top_k=top_k or 0, history=history, chunk_type=chunk_type, intent=intent
        )
    except EmbeddingModelMismatchError as mismatch:
        # detail carries the index's embedder so the client can offer to adopt it.
        engine_changed = isinstance(mismatch, EmbeddingEngineChangedError)
        frame = sse_error(
            str(mismatch),
            code=(
                SseErrorCode.EMBEDDING_MISMATCH
                if engine_changed
                else SseErrorCode.INDEX_EMBEDDER_MISMATCH
            ),
            detail=_mismatch_detail(mismatch),
        )
        return _StreamResolution([], None, [frame])
    announce = _degraded_frames(rag.degraded)
    if rag.refused:
        return _StreamResolution([], None, [*announce, sse_error("No relevant documents found.")])
    if rag.retrieval_query:
        announce.append(sse_event(SseEvent.RETRIEVAL_QUERY, {"query": rag.retrieval_query}))
    return _StreamResolution(rag.results, rag.messages, announce)


_CANONICAL_ROLE_BY_WIRE: dict[str, Literal["user", "assistant", "tool"]] = {
    "user": "user",
    "assistant": "assistant",
    "tool": "tool",
}


def _build_canonical_request(
    messages: list[ChatMessage], options: dict[str, Any] | None
) -> CanonicalChatRequest:
    """Convert a wire-shaped message list to a no-tools request that names no model."""
    opts = filter_options(options or {})
    system, chat_msgs = _split_system(messages)
    return CanonicalChatRequest(
        model=cfg.chat_model,
        names_model=False,
        messages=[
            CanonicalMessage.from_string(role=_canonical_role(m["role"]), text=m["content"])
            for m in chat_msgs
        ],
        system=system,
        temperature=opts.get("temperature"),
        top_p=opts.get("top_p"),
        top_k=opts.get("top_k"),
        min_p=opts.get("min_p"),
        repeat_penalty=opts.get("repeat_penalty"),
        max_tokens=opts.get("num_predict"),
        seed=opts.get("seed"),
        frequency_penalty=opts.get("frequency_penalty"),
        presence_penalty=opts.get("presence_penalty"),
        stop=opts.get("stop"),
    )


def _canonical_role(wire_role: str) -> Literal["user", "assistant", "tool"]:
    """Narrow a raw wire role string to the canonical literal set or raise."""
    try:
        return _CANONICAL_ROLE_BY_WIRE[wire_role]
    except KeyError:
        raise ValueError(f"Unsupported message role {wire_role!r}") from None


def _split_system(
    messages: list[ChatMessage],
) -> tuple[str | None, list[ChatMessage]]:
    """Pull the leading system message out, returning (system, rest)."""
    if messages and messages[0]["role"] == "system":
        return messages[0]["content"], messages[1:]
    return None, list(messages)
