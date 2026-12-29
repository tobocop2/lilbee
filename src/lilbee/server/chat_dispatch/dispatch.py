"""Canonical chat dispatch: canonical request to provider call to canonical response."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import json
import logging
import threading
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from enum import StrEnum
from typing import Any, Literal, TypeVar

from lilbee.app.services import get_services
from lilbee.catalog.refs import canonical_ref
from lilbee.catalog.types import ModelTask
from lilbee.core.client_text import ClientFacing, client_words, for_client
from lilbee.core.config import cfg
from lilbee.providers.added_servers import (
    added_server_ref,
    server_refusal,
    unadded_server_hint,
)
from lilbee.providers.base import (
    IMAGE_TOKEN_ESTIMATE,
    VISION_CAPABILITY,
    ChatResult,
    ChatStreamItem,
    CountUnavailableError,
    FinishReason,
    ProviderError,
    ProviderErrorKind,
    ReasoningDelta,
    StreamFinish,
    TokenUsage,
    ToolCallDelta,
)
from lilbee.providers.model_ref import parse_model_ref
from lilbee.providers.roles import (
    WorkerRole,
    configured_model_message,
    not_a_chat_model_message,
)
from lilbee.runtime.cancellation import CancelSignal
from lilbee.server.chat_dispatch.canonical import (
    IMAGES_DROPPED_REASON,
    CanonicalChatRequest,
    CanonicalMessage,
    CanonicalResponse,
    CanonicalStreamEvent,
    CanonicalTool,
    CanonicalToolChoice,
    CanonicalUsage,
    ContentBlock,
    ContentBlockDelta,
    ContentBlockStart,
    ContentBlockStop,
    ImageBlock,
    MessageDelta,
    MessageStart,
    MessageStop,
    PromptTokenCount,
    StopReason,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    TokenCountAccuracy,
    ToolResultBlock,
    ToolUseBlock,
    ToolUseDelta,
    has_images,
    iter_images,
    require_content_beside_images,
    strip_images,
)
from lilbee.server.chat_dispatch.capability import model_supports_tools
from lilbee.server.chat_dispatch.tool_args import parse_tool_arguments
from lilbee.vision import image_part

log = logging.getLogger(__name__)


class ModelNotFoundError(ClientFacing, Exception):
    """Raised when the requested model is not installed or reachable."""

    def __init__(self, model: str, reason: str | None = None) -> None:
        self.model = model
        if reason is not None:
            super().__init__(f"Model '{model}' cannot answer: {reason}.")
            return
        hint = unadded_server_hint(model)
        missing = "is not installed" if hint is None else f"is not installed and {hint}"
        super().__init__(
            f"Model '{model}' {missing}. Run 'lilbee model list' to see "
            f"installed models, or 'lilbee model pull {model}' to download it."
        )


class ModelDoesNotSupportToolsError(ClientFacing, Exception):
    """Raised when the request carries tools but the model template cannot use them."""

    def __init__(self, model: str) -> None:
        self.model = model
        super().__init__(
            f"Model '{model}' does not support tool calls. Pick a chat model "
            f"with a tool-aware chat template, or remove tools from the request."
        )


_FINISH_REASON_TO_STOP: dict[FinishReason, StopReason] = {
    FinishReason.STOP: StopReason.END_TURN,
    FinishReason.LENGTH: StopReason.MAX_TOKENS,
    FinishReason.TOOL_CALLS: StopReason.TOOL_USE,
    FinishReason.CONTENT_FILTER: StopReason.END_TURN,
}

_CanonicalChoiceMode = Literal["auto", "any", "none"]
_ProviderChoiceMode = Literal["auto", "required", "none"]

_TOOL_CHOICE_MODES: dict[_CanonicalChoiceMode, _ProviderChoiceMode] = {
    "auto": "auto",
    "any": "required",
    "none": "none",
}

# Token allowances for template text the request does not carry. Survey of
# 47 chat templates across 51 repositories, taken 2026-09-18. Widest value
# measured beside each constant: preamble 1216, per message 17, tool block
# 608, per tool 45. See docs/internals/interfaces.md (Schema-size discipline)
# for what this means for accuracy.
# The preamble a template renders around any request, including a system block
# it substitutes when the request carries none.
_TEMPLATE_PREAMBLE_TOKENS = 300
# The role markers and turn delimiters around one wire message.
_TEMPLATE_MESSAGE_TOKENS = 8
# The tool-calling instructions a template emits once when tools are present.
_TEMPLATE_TOOL_BLOCK_TOKENS = 110
# The wrapper a template renders around one tool schema.
_TEMPLATE_PER_TOOL_TOKENS = 32
# Joins the request's text pieces for the estimate's one count (see _content_text).
_PIECE_SEPARATOR = "\n"
# Names the tool call that an image part answers; {tool_use_id} is the call's id.
_TOOL_IMAGE_LABEL = "Image returned by tool call {tool_use_id}:"
_STREAM_READER_PREFIX = "chat-stream-reader"
_T = TypeVar("_T")


class _OpenBlockKind(StrEnum):
    NONE = "none"
    TEXT = "text"
    THINKING = "thinking"
    TOOL = "tool"


def _provider_chat_kwargs(req: CanonicalChatRequest, canonical_model: str) -> dict[str, Any]:
    """Shared provider.chat keyword arguments for both stream and non-stream paths."""
    return {
        "messages": _provider_messages(req),
        "options": _provider_options(req),
        "model": canonical_model if req.names_model else None,
        "tools": _provider_tools(req.tools),
        "tool_choice": _provider_tool_choice(req.tool_choice),
    }


def _stop_reason_for(result: ChatResult) -> StopReason:
    """Closing stop reason for a non-streaming result.

    Tool calls win over the reported finish reason. FinishReason.coerce reads
    a missing or unknown value as an ordinary end, so a provider that returns
    tool calls without saying so produced tool_use content under end_turn, and
    a client reading stop_reason decides whether to run the tools. The
    streaming path already refuses the same downgrade.
    """
    if result.tool_calls:
        return StopReason.TOOL_USE
    return _FINISH_REASON_TO_STOP.get(result.finish_reason, StopReason.END_TURN)


def _content_blocks_from_result(result: ChatResult) -> list[ContentBlock]:
    """Build canonical content blocks from a non-streaming provider result."""
    content: list[ContentBlock] = [
        ThinkingBlock(thinking=part) for part in result.reasoning if part
    ]
    if result.text:
        content.append(TextBlock(text=result.text))
    for call in result.tool_calls:
        content.append(
            ToolUseBlock(
                id=call.id or _new_call_id(),
                name=call.name,
                input=parse_tool_arguments(call.arguments),
            )
        )
    return content


def _canonical_usage(usage: TokenUsage) -> CanonicalUsage:
    """Convert a provider token count, clamping the cached part to the prompt size.

    The canonical layer promises ``cached_input_tokens <= input_tokens``, and the
    Anthropic wire subtracts one from the other. The clamp lives here, at the one
    boundary where provider numbers enter, so no translator can emit a negative.
    """
    return CanonicalUsage(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        cached_input_tokens=min(usage.cached_prompt_tokens, usage.prompt_tokens),
        reasoning_tokens=usage.reasoning_tokens,
    )


def dispatch_chat(
    req: CanonicalChatRequest,
    *,
    canonical_model: str | None = None,
    cancel: CancelSignal | None = None,
) -> CanonicalResponse:
    """Run a non-streaming chat request through the provider and return canonical output.

    Pass *canonical_model* when the caller has already run
    :func:`preflight_chat_request` and :func:`admit_images` (the route does, so they run
    once per request); leave it ``None`` to run both here.
    """
    if canonical_model is None:
        canonical_model = preflight_chat_request(req)
        req = admit_images(req, canonical_model)
    result = get_services().provider.chat(
        cancel=cancel, **_provider_chat_kwargs(req, canonical_model)
    )
    return CanonicalResponse(
        id=_new_message_id(),
        model=canonical_model,
        content=_content_blocks_from_result(result),
        stop_reason=_stop_reason_for(result),
        usage=_canonical_usage(result.usage),
    )


async def dispatch_chat_stream(
    req: CanonicalChatRequest, *, canonical_model: str | None = None
) -> AsyncIterator[CanonicalStreamEvent]:
    """Stream a canonical event sequence by translating provider frames on the fly.

    Pass *canonical_model* when the caller has already run
    :func:`preflight_chat_request` and :func:`admit_images` (the route does, so they run
    once per request); leave it ``None`` to run both here.
    """
    # The preflight can do blocking HTTP model discovery when its TTL lapses, and
    # opening the stream can issue a one-time template probe; run both in a thread
    # so the event loop stays responsive.
    if canonical_model is None:
        canonical_model = await asyncio.to_thread(preflight_chat_request, req)
        req = await asyncio.to_thread(admit_images, req, canonical_model)
    ended = threading.Event()
    try:
        stream = await asyncio.to_thread(
            lambda: get_services().provider.chat(
                stream=True, cancel=ended, **_provider_chat_kwargs(req, canonical_model)
            )
        )
    except asyncio.CancelledError:
        ended.set()
        raise
    reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix=_STREAM_READER_PREFIX)
    try:
        yield MessageStart(id=_new_message_id(), model=canonical_model)
        state = _StreamState()
        async for frame in _async_iter_provider_stream(stream, reader):
            for event in state.feed(frame):
                yield event
        for event in state.finish():
            yield event
        yield MessageStop()
    finally:
        ended.set()
        # The set event ends any read in flight; the reader then runs close.
        # The shield keeps a cancel of this wait from dropping the queued close.
        closing = reader.submit(contextvars.copy_context().run, stream.close)
        reader.shutdown(wait=False)
        try:
            await asyncio.shield(asyncio.wrap_future(closing))
        except asyncio.CancelledError:
            closing.add_done_callback(_warn_if_close_failed)
            raise


def _warn_if_close_failed(closing: Future[None]) -> None:
    """Log a close that raised after its waiter was cancelled; nobody else sees the error."""
    error = closing.exception()
    if error is not None:
        log.warning("chat stream close failed after a cancel", exc_info=error)


async def _on_reader(reader: ThreadPoolExecutor, call: Callable[[], _T]) -> _T:
    """Run *call* on *reader* in a copy of the caller's context, as ``asyncio.to_thread`` does."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(reader, contextvars.copy_context().run, call)


async def _async_iter_provider_stream(
    stream: Iterator[ChatStreamItem], reader: ThreadPoolExecutor
) -> AsyncIterator[ChatStreamItem]:
    """Iterate a provider chat stream on *reader* without blocking the event loop.

    ``LLMProvider.chat`` types a streaming result as a ClosableIterator, and
    every provider in the tree returns a plain sync generator; iterating one
    inline on the event loop would block, so each ``next()`` runs on the
    stream's single reader thread, which also runs its ``close()``.
    """
    while True:
        frame = await _on_reader(reader, functools.partial(_next_or_done, stream))
        if frame is _STREAM_DONE:
            return
        yield frame


_STREAM_DONE: Any = object()
"""Sentinel returned by :func:`_next_or_done` to mean ``StopIteration``."""


def _next_or_done(
    stream: Iterator[ChatStreamItem],
) -> ChatStreamItem | Any:
    """Pull the next frame from *stream*; return ``_STREAM_DONE`` at exhaustion.

    Raising ``StopIteration`` inside a coroutine becomes ``RuntimeError`` per
    PEP 479; this helper converts that signal into a sentinel value the async
    caller can branch on.
    """
    try:
        return next(stream)
    except StopIteration:
        return _STREAM_DONE


class _StreamState:
    """Tracks open content blocks so deltas land in the right index."""

    def __init__(self) -> None:
        self._open: _OpenBlockKind = _OpenBlockKind.NONE
        self._index: int = -1
        self._tool_index: int | None = None
        # Provider tool index -> the (id, name) its first delta carried.
        # Continuation deltas typically carry neither.
        self._tool_identity: dict[int, tuple[str, str]] = {}
        self._stop_reason: StopReason = StopReason.END_TURN
        self._usage: TokenUsage | None = None

    def feed(self, frame: ChatStreamItem) -> Iterator[CanonicalStreamEvent]:
        if isinstance(frame, str):
            yield from self._feed_text(frame)
        elif isinstance(frame, ReasoningDelta):
            yield from self._feed_reasoning(frame)
        elif isinstance(frame, TokenUsage):
            # Terminator-only frame: carries token totals, no content. Stash it
            # so finish() can attach the counts to the closing MessageDelta.
            self._usage = frame
        elif isinstance(frame, StreamFinish):
            self._feed_finish(frame)
        else:
            yield from self._feed_tool(frame)

    def finish(self) -> Iterator[CanonicalStreamEvent]:
        if self._open != _OpenBlockKind.NONE:
            yield ContentBlockStop(index=self._index)
            self._open = _OpenBlockKind.NONE
        usage = _canonical_usage(self._usage) if self._usage is not None else None
        yield MessageDelta(stop_reason=self._stop_reason, usage=usage)

    def _feed_finish(self, frame: StreamFinish) -> None:
        # The finish frame sets the closing stop reason (e.g. MAX_TOKENS on a
        # length truncation). A tool-call stream already settled on TOOL_USE via
        # the deltas, so never let a trailing finish frame downgrade that.
        if self._stop_reason is StopReason.TOOL_USE:
            return
        self._stop_reason = _FINISH_REASON_TO_STOP.get(frame.reason, StopReason.END_TURN)

    def _feed_text(self, text: str) -> Iterator[CanonicalStreamEvent]:
        if self._open != _OpenBlockKind.TEXT:
            yield from self._close_current()
            self._index += 1
            self._open = _OpenBlockKind.TEXT
            yield ContentBlockStart(index=self._index, block=TextBlock(text=""))
        yield ContentBlockDelta(index=self._index, delta=TextDelta(text=text))

    def _feed_reasoning(self, frame: ReasoningDelta) -> Iterator[CanonicalStreamEvent]:
        if self._open != _OpenBlockKind.THINKING:
            yield from self._close_current()
            self._index += 1
            self._open = _OpenBlockKind.THINKING
            yield ContentBlockStart(index=self._index, block=ThinkingBlock(thinking=""))
        yield ContentBlockDelta(index=self._index, delta=ThinkingDelta(text=frame.text))

    def _feed_tool(self, frame: ToolCallDelta) -> Iterator[CanonicalStreamEvent]:
        self._stop_reason = StopReason.TOOL_USE
        is_new_call = self._open != _OpenBlockKind.TOOL or frame.index != self._tool_index
        if is_new_call:
            yield from self._close_current()
            self._index += 1
            self._open = _OpenBlockKind.TOOL
            self._tool_index = frame.index
            yield ContentBlockStart(
                index=self._index,
                block=ToolUseBlock(**self._tool_block_fields(frame)),
            )
        if frame.arguments_delta is not None:
            yield ContentBlockDelta(
                index=self._index,
                delta=ToolUseDelta(partial_json=frame.arguments_delta),
            )

    def _tool_block_fields(self, frame: ToolCallDelta) -> dict[str, Any]:
        """Identity for the block opening on *frame*, remembered per tool index.

        A text frame between two argument deltas of one call (streamed
        reasoning surfaced as text, say) closes the open tool block, so the
        next delta for the same call has to open a second block. Continuation
        deltas carry no id and no name, so that block used to get a fresh
        synthetic id and an empty name, splitting one logical call across two
        blocks the second of which matched no tool. Reusing the identity the
        call already announced at least leaves both blocks stitchable by id.
        """
        known = self._tool_identity.get(frame.index)
        identity = (
            frame.id or (known[0] if known else _new_call_id()),
            frame.name or (known[1] if known else ""),
        )
        self._tool_identity[frame.index] = identity
        return {"id": identity[0], "name": identity[1], "input": {}}

    def _close_current(self) -> Iterator[CanonicalStreamEvent]:
        if self._open != _OpenBlockKind.NONE:
            yield ContentBlockStop(index=self._index)
            self._open = _OpenBlockKind.NONE


def _resolve_canonical_model(model: str) -> str:
    """Return the canonical ref for *model*, or raise ``ModelNotFoundError``.

    A ref of an added server is asked of that server. Any other ref is
    looked up in the cached union of native + remote + frontier refs on
    Services, so an Ollama-managed model resolves the same way a locally
    installed GGUF does. A bare ``name:tag`` matches the corresponding
    ``ollama/<name:tag>`` entry when one exists in the discovered set.
    """
    server_ref = added_server_ref(canonical_ref(model))
    if server_ref is not None:
        reason = server_refusal(server_ref, WorkerRole.CHAT)
        if reason is not None:
            raise ModelNotFoundError(model, reason)
        return server_ref.raw
    canonical = get_services().known_models.resolve(model)
    if canonical is None:
        raise ModelNotFoundError(model)
    return canonical


def _ensure_tool_capability(req: CanonicalChatRequest, model: str) -> None:
    if req.tools and not model_supports_tools(model):
        raise ModelDoesNotSupportToolsError(model)


def _ensure_local_chat_model(canonical: str) -> None:
    """Reject an installed local model whose task is not chat.

    Any installed chat model is served: the fleet switches its chat role to it.
    A streaming client gets this 400 before headers instead of an SSE error frame.
    """
    if not parse_model_ref(canonical).is_local or canonical == cfg.chat_model:
        return
    manifest = get_services().registry.get_manifest(canonical)
    if manifest is not None and manifest.task != ModelTask.CHAT:
        raise for_client(
            ProviderError(not_a_chat_model_message(canonical), kind=ProviderErrorKind.BAD_REQUEST)
        )


def resolve_served_model(req: CanonicalChatRequest) -> str:
    """Resolve *req*'s model ref and confirm this server serves it.

    Raises ``ModelNotFoundError`` or a ``BAD_REQUEST`` ``ProviderError`` so the
    route layer can return a real 4xx status. Returns the canonical model ref.
    """
    canonical = _resolve_canonical_model(req.model)
    _ensure_local_chat_model(canonical)
    return canonical


def resolve_counted_model(req: CanonicalChatRequest) -> str:
    """Resolve *req*'s model ref for a token count, which never switches the chat model.

    A local model other than the served chat model is a ``BAD_REQUEST``
    ``ProviderError``. Returns the canonical model ref.
    """
    canonical = resolve_served_model(req)
    if parse_model_ref(canonical).is_local and canonical != cfg.chat_model:
        raise for_client(
            ProviderError(
                configured_model_message(WorkerRole.CHAT, cfg.chat_model, canonical),
                kind=ProviderErrorKind.BAD_REQUEST,
            )
        )
    return canonical


def admit_images(req: CanonicalChatRequest, model: str) -> CanonicalChatRequest:
    """Return *req* as *model* will read it, with the images the model cannot read dropped.

    A model that reports the ``vision`` capability keeps every image. Any other model
    loses them, and they are counted and logged. Raises a ``BAD_REQUEST``
    ``ProviderError`` when nothing is left to read.
    """
    if has_images(req) and VISION_CAPABILITY not in get_services().provider.get_capabilities(model):
        req = strip_images(req)
    _log_dropped_images(req, model)
    try:
        return require_content_beside_images(req)
    except ValueError as exc:
        raise for_client(
            ProviderError(client_words(exc), kind=ProviderErrorKind.BAD_REQUEST)
        ) from exc


def _log_dropped_images(req: CanonicalChatRequest, model: str) -> None:
    """Log once when image parts were dropped from *req*."""
    if req.dropped_images:
        log.warning(
            "Dropped %d image part(s) from a chat request to %s: %s",
            req.dropped_images,
            model,
            IMAGES_DROPPED_REASON,
        )


def preflight_chat_request(req: CanonicalChatRequest) -> str:
    """Synchronously validate *req* before any streaming response starts.

    Adds the tool-capability check to :func:`resolve_served_model`, so a model
    whose template cannot render tool calls fails with a 4xx instead of burying
    the failure in an SSE error frame after headers flush.
    """
    canonical = resolve_served_model(req)
    _ensure_tool_capability(req, canonical)
    return canonical


def count_request_tokens(req: CanonicalChatRequest, *, canonical_model: str) -> PromptTokenCount:
    """Tokens the served model prefills for *req*'s prompt, and how they were counted.

    Hands the provider the arguments a chat call would send, so the count covers
    the chat template's role markers and tool preamble as well as the content.
    A backend that cannot render or tokenize, or that gave no count, falls back to the
    estimate, and the result carries which of the two answered. A request with images
    adds a fixed cost for each image to the rendered count and is labelled an estimate.
    """
    kwargs = _provider_chat_kwargs(req, canonical_model)
    try:
        tokens = get_services().provider.count_chat_prompt_tokens(**kwargs)
    except (NotImplementedError, CountUnavailableError):
        return PromptTokenCount(
            tokens=_estimate_prompt_tokens(
                req, wire_messages=kwargs["messages"], canonical_model=canonical_model
            ),
            accuracy=TokenCountAccuracy.ESTIMATED,
        )
    images = _image_allowance(req)
    if images:
        # The rendered prompt holds the engine's image marker, not the image tokens,
        # so the engine count is short by the cost of the images.
        return PromptTokenCount(tokens=tokens + images, accuracy=TokenCountAccuracy.ESTIMATED)
    return PromptTokenCount(tokens=tokens, accuracy=TokenCountAccuracy.EXACT)


def _provider_messages(req: CanonicalChatRequest) -> list[dict[str, Any]]:
    """Flatten canonical messages to the OpenAI-shaped wire format the provider speaks."""
    out: list[dict[str, Any]] = []
    if req.system is not None:
        out.append({"role": "system", "content": req.system})
    tool_images: list[dict[str, Any]] = []
    for msg in req.messages:
        if tool_images and msg.role != "tool":
            out.append({"role": "user", "content": tool_images})
            tool_images = []
        out.extend(_translate_message(msg))
        if msg.role == "tool":
            tool_images.extend(_tool_image_parts(msg))
    if tool_images:
        out.append({"role": "user", "content": tool_images})
    return out


def _tool_image_parts(msg: CanonicalMessage) -> list[dict[str, Any]]:
    """The wire parts of the images in *msg*'s tool results, each result's run behind a label.

    A ``tool`` wire message carries text only, so the images of a run of tool
    results go in one user message after the run.
    """
    parts: list[dict[str, Any]] = []
    results = (b for b in msg.content if isinstance(b, ToolResultBlock))
    for block in results:
        images = list(iter_images(block.content))
        if images:
            label = _TOOL_IMAGE_LABEL.format(tool_use_id=block.tool_use_id)
            parts.append({"type": "text", "text": label})
            parts.extend(image_part(image.media_type, image.data) for image in images)
    return parts


def _wire_content(msg: CanonicalMessage) -> str | list[dict[str, Any]]:
    """A string for a text-only turn, else the ``text`` and ``image_url`` parts in order."""
    if not any(isinstance(b, ImageBlock) for b in msg.content):
        return "".join(b.text for b in msg.content if isinstance(b, TextBlock))
    return [
        {"type": "text", "text": b.text}
        if isinstance(b, TextBlock)
        else image_part(b.media_type, b.data)
        for b in msg.content
        if isinstance(b, (TextBlock, ImageBlock))
    ]


def _translate_message(msg: CanonicalMessage) -> list[dict[str, Any]]:
    tool_uses = [b for b in msg.content if isinstance(b, ToolUseBlock)]
    tool_results = [b for b in msg.content if isinstance(b, ToolResultBlock)]
    content = _wire_content(msg)

    # One ``tool`` wire-message per result block; tool_call_id pairs it back to
    # the originating ToolUseBlock. Text blocks in the same canonical message
    # follow as their own content message rather than being dropped.
    out: list[dict[str, Any]] = [
        {
            "role": "tool",
            "tool_call_id": block.tool_use_id,
            "content": _flatten_text(block.content),
        }
        for block in tool_results
    ]
    if tool_uses:
        out.append(
            {
                "role": msg.role,
                "content": content,
                "tool_calls": [
                    {
                        "id": tu.id,
                        "type": "function",
                        "function": {
                            "name": tu.name,
                            "arguments": json.dumps(tu.input),
                        },
                    }
                    for tu in tool_uses
                ],
            }
        )
    elif content or not tool_results:
        out.append({"role": msg.role, "content": content})
    return out


def _flatten_text(blocks: list[ContentBlock]) -> str:
    return "".join(b.text for b in blocks if isinstance(b, TextBlock))


def _provider_tools(
    tools: list[CanonicalTool] | None,
) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            },
        }
        for tool in tools
    ]


def _image_allowance(req: CanonicalChatRequest) -> int:
    """Tokens charged for the images of *req*: a fixed estimate each, never their bytes."""
    return IMAGE_TOKEN_ESTIMATE * sum(1 for m in req.messages for _ in iter_images(m.content))


def _estimate_prompt_tokens(
    req: CanonicalChatRequest, *, wire_messages: list[dict[str, Any]], canonical_model: str
) -> int:
    """Estimate of *req*'s prompt tokens, for a backend that cannot render the prompt.

    The provider counts the request's own text for *canonical_model*: with the
    model's own tokenizer where it has one, else in UTF-8 bytes, which no token
    encodes fewer than one of. The template text the request does not carry gets
    the fixed allowances above, which are measured rather than proved: four of the
    47 surveyed templates substitute more than they cover. A chars-per-token
    ratio fails differently, reading dense input short.

    The per-message allowance is charged against *wire_messages*, the messages
    the provider is sent: one canonical message carrying several tool results
    becomes one wire message each, and the template renders role markers around
    every one.
    """
    tools = req.tools or []
    allowance = _TEMPLATE_PREAMBLE_TOKENS + _TEMPLATE_MESSAGE_TOKENS * len(wire_messages)
    allowance += _image_allowance(req)
    if tools:
        allowance += _TEMPLATE_TOOL_BLOCK_TOKENS + _TEMPLATE_PER_TOOL_TOKENS * len(tools)
    content = get_services().provider.estimate_chat_tokens(
        _content_text(req), model=canonical_model
    )
    return content + allowance


def _content_text(req: CanonicalChatRequest) -> str:
    """The text *req* itself puts into the rendered prompt, joined for one count.

    A newline separates the pieces, so a tokenizer cannot merge the end of one
    piece with the start of the next into fewer tokens than the render holds.
    """
    parts = [req.system or ""]
    parts.extend(_block_text(block) for msg in req.messages for block in msg.content)
    for tool in req.tools or []:
        parts.extend((tool.name, tool.description, json.dumps(tool.input_schema)))
    return _PIECE_SEPARATOR.join(parts)


def _block_text(block: ContentBlock) -> str:
    """The text *block* contributes to the rendered prompt."""
    if block.type == "text":
        return block.text
    if block.type == "image":
        return ""
    if block.type == "thinking":
        return ""
    if block.type == "tool_use":
        return block.name + _PIECE_SEPARATOR + json.dumps(block.input)
    return _PIECE_SEPARATOR.join(_block_text(inner) for inner in block.content)


def _provider_tool_choice(
    choice: CanonicalToolChoice | None,
) -> str | dict[str, Any] | None:
    if choice is None:
        return None
    if choice.mode == "tool":
        return {"type": "function", "function": {"name": choice.tool_name}}
    return _TOOL_CHOICE_MODES[choice.mode]


def _sampler_options(req: CanonicalChatRequest) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if req.temperature is not None:
        out["temperature"] = req.temperature
    if req.top_p is not None:
        out["top_p"] = req.top_p
    if req.top_k is not None:
        out["top_k"] = req.top_k
    if req.min_p is not None:
        out["min_p"] = req.min_p
    if req.repeat_penalty is not None:
        out["repeat_penalty"] = req.repeat_penalty
    if req.max_tokens is not None:
        out["num_predict"] = req.max_tokens
    if req.seed is not None:
        out["seed"] = req.seed
    if req.frequency_penalty is not None:
        out["frequency_penalty"] = req.frequency_penalty
    if req.presence_penalty is not None:
        out["presence_penalty"] = req.presence_penalty
    return out


def _provider_options(req: CanonicalChatRequest) -> dict[str, Any] | None:
    out = cfg.generation_options(**_sampler_options(req))
    if req.stop is not None:
        out["stop"] = req.stop
    if req.think is not None:
        out["think"] = req.think
    if req.reasoning_budget_tokens is not None:
        out["reasoning_budget_tokens"] = req.reasoning_budget_tokens
    if req.response_format is not None:
        out["response_format"] = req.response_format
    return out or None


def _new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"


def _new_message_id() -> str:
    return f"msg_{uuid.uuid4().hex[:24]}"
