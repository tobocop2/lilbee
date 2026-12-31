"""Map liter-llm replies and stream chunks to lilbee value types."""

from __future__ import annotations

from typing import Any

from lilbee.providers.backends.liter_llm.client import _require_sdk
from lilbee.providers.base import TokenUsage
from lilbee.providers.sdk_backend import SdkToolCall, SdkToolCallDelta
from lilbee.runtime.asyncio_loop import close_logged


def _tool_call(call: Any) -> SdkToolCall:
    """Build one ``SdkToolCall`` from a liter-llm tool call."""
    return SdkToolCall(
        id=str(call.id or ""),
        name=str(call.function.name or ""),
        arguments=str(call.function.arguments or ""),
    )


def _tool_call_delta(call: Any) -> SdkToolCallDelta:
    """Build one ``SdkToolCallDelta`` from a streaming tool-call slot.

    Empty-string ``name`` / ``arguments`` are normalised to ``None`` so the
    SDK stream shape matches the native worker's deltas (the dispatch's
    ``_StreamState`` gates on ``is not None``; emitting ``""`` produces a
    spurious empty ContentBlockDelta on every opener).
    """
    function = call.function
    return SdkToolCallDelta(
        index=call.index,
        id=str(call.id) if call.id else None,
        name=str(function.name) if function is not None and function.name else None,
        arguments_delta=(
            str(function.arguments) if function is not None and function.arguments else None
        ),
    )


def _text(content: Any) -> str:
    """Return a reply's text: ``text`` for a text reply, the text parts joined for a parts reply."""
    if content is None:
        return ""
    text: str | None = content.text
    if text is not None:
        return text
    if content.parts is not None:
        return "".join(part["text"] for part in content.parts if part["type"] == "text")
    return ""


def _reasoning(part: Any) -> str:
    """Return the server-extracted reasoning a reply message or stream delta carries."""
    return str(part.reasoning_content or "")


def _finish_reason(reason: Any) -> str | None:
    """Return a ``FinishReason`` as its wire string, ``"other"`` if unlisted, or ``None``."""
    if reason is None:
        return None
    finish = _require_sdk().FinishReason
    wire = {
        finish.STOP: "stop",
        finish.LENGTH: "length",
        finish.TOOL_CALLS: "tool_calls",
        finish.CONTENT_FILTER: "content_filter",
        finish.OTHER: "other",
    }
    return wire.get(reason, "other")


def _usage(usage: Any) -> TokenUsage:
    """Return a ``Usage`` as lilbee's token counts; zero when the reply carries none."""
    if usage is None:
        return TokenUsage()
    details = usage.completion_tokens_details
    return TokenUsage(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        reasoning_tokens=(details.reasoning_tokens or 0) if details is not None else 0,
    )


async def _next_chunk(stream: Any) -> Any:
    """Return the next chunk of an async chunk stream, or close it at its end for ``None``."""
    try:
        return await stream.__anext__()
    except StopAsyncIteration:
        await close_logged(stream.aclose)
        return None
