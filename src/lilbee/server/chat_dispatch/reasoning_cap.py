"""Applies the reasoning token budget to the canonical chat surfaces.

Counting and the stop-thinking nudge live in :mod:`lilbee.retrieval.reasoning`.
The cap notice is written into the still-open thinking block rather than
handled per surface, so every downstream translator presents a capped turn.
Under ``inline`` that block is the answer text, so the notice reads there.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
from collections.abc import AsyncGenerator, AsyncIterator

from lilbee.providers.tokens import fallback_cut, fallback_tokens
from lilbee.retrieval.reasoning import (
    CAP_CONTINUATION_PROMPT,
    CAP_NOTICE_TEMPLATE,
    ReasoningBudget,
)
from lilbee.server.chat_dispatch.canonical import (
    CanonicalChatRequest,
    CanonicalMessage,
    CanonicalResponse,
    CanonicalStreamEvent,
    CanonicalUsage,
    ContentBlock,
    ContentBlockDelta,
    ContentBlockStart,
    ContentBlockStop,
    MessageDelta,
    MessageStart,
    ThinkingBlock,
    ThinkingDelta,
    ToolUseBlock,
    text_of,
    thinking_parts_of,
)
from lilbee.server.chat_dispatch.dispatch import dispatch_chat, dispatch_chat_stream


def nudged_request(req: CanonicalChatRequest) -> CanonicalChatRequest:
    """Append the cap-continuation user prompt; every other request field is kept."""
    return dataclasses.replace(
        req,
        messages=[
            *req.messages,
            CanonicalMessage.from_string(role="user", text=CAP_CONTINUATION_PROMPT),
        ],
    )


def _cap_notice(tokens: int) -> str:
    """The notice written into the thinking block when the cap fires."""
    return CAP_NOTICE_TEMPLATE.format(tokens=tokens)


async def _aclose(stream: AsyncIterator[CanonicalStreamEvent]) -> None:
    """Best-effort close; only an async generator has ``aclose``."""
    if isinstance(stream, AsyncGenerator):
        with contextlib.suppress(Exception):
            await stream.aclose()


def _reindexed(event: CanonicalStreamEvent, offset: int) -> CanonicalStreamEvent:
    """Shift a continuation event's block index past the first stream's blocks.

    Without it the continuation reopens index 0 and translators merge it into
    the block the cap just closed.
    """
    if isinstance(event, ContentBlockStart | ContentBlockDelta | ContentBlockStop):
        return dataclasses.replace(event, index=event.index + offset)
    return event


@dataclasses.dataclass
class _StreamTally:
    """What a stream has shown so far: block indexes, open thinking block, usage."""

    max_index: int = -1
    thinking_index: int | None = None
    spent: CanonicalUsage | None = None

    def see(self, event: CanonicalStreamEvent) -> None:
        if isinstance(event, MessageDelta) and event.usage is not None:
            self.spent = event.usage
        if isinstance(event, ContentBlockStart | ContentBlockDelta | ContentBlockStop):
            self.max_index = max(self.max_index, event.index)
        if isinstance(event, ContentBlockStart) and isinstance(event.block, ThinkingBlock):
            self.thinking_index = event.index
        elif isinstance(event, ContentBlockStop) and event.index == self.thinking_index:
            self.thinking_index = None


async def cap_aware_chat_stream(
    stream: AsyncIterator[CanonicalStreamEvent],
    req: CanonicalChatRequest,
    *,
    canonical_model: str,
) -> AsyncIterator[CanonicalStreamEvent]:
    """Forward *stream*, stopping the reasoning at the request's token budget and forcing an answer.

    On cap-fire: close upstream, write the notice into the open thinking block and
    close it, splice in the continuation. The continuation is not capped again.
    An unlimited budget forwards the stream verbatim.
    """
    seen = _StreamTally()
    budget = ReasoningBudget.per_request(req.reasoning_budget_tokens)
    capped_index: int | None = None
    try:
        async for event in stream:
            seen.see(event)
            if isinstance(event, ContentBlockDelta) and isinstance(event.delta, ThinkingDelta):
                budget.spend(event.delta.text)
            yield event
            # Only cap while a thinking block is open; a closed block already answered.
            due = seen.thinking_index is not None and budget.due
            if due and await asyncio.to_thread(budget.settle):
                capped_index = seen.thinking_index
                break
    finally:
        if capped_index is not None:
            await _aclose(stream)

    if capped_index is None:
        return

    yield ContentBlockDelta(
        index=capped_index,
        delta=ThinkingDelta(text=_cap_notice(budget.tokens)),
    )
    yield ContentBlockStop(index=capped_index)
    offset = seen.max_index + 1
    async for event in dispatch_chat_stream(nudged_request(req), canonical_model=canonical_model):
        # The message already started; a second prelude would restart it.
        if isinstance(event, MessageStart):
            continue
        yield _reindexed(_with_spent(event, seen.spent), offset)


def _summed(first: CanonicalUsage, second: CanonicalUsage) -> CanonicalUsage:
    """Field-wise total of two turns' token counts."""
    return CanonicalUsage(
        input_tokens=first.input_tokens + second.input_tokens,
        output_tokens=first.output_tokens + second.output_tokens,
        cached_input_tokens=first.cached_input_tokens + second.cached_input_tokens,
        reasoning_tokens=first.reasoning_tokens + second.reasoning_tokens,
    )


def _with_spent(event: CanonicalStreamEvent, spent: CanonicalUsage | None) -> CanonicalStreamEvent:
    """Add the capped call's tokens to the continuation's usage.

    The caller paid for both generations, so reporting only the continuation's
    hides the reasoning the cap just stopped. A provider that reports usage
    once at the end has none to add: the cap closes the first stream before
    that event, and those tokens go unreported.
    """
    if spent is None or not isinstance(event, MessageDelta) or event.usage is None:
        return event
    return dataclasses.replace(event, usage=_summed(event.usage, spent))


def cap_aware_chat(req: CanonicalChatRequest, *, canonical_model: str) -> CanonicalResponse:
    """Run a non-streaming chat call, re-issuing a turn that only reasoned.

    One finished result arrives, so the first call's reasoning cannot be stopped
    mid-flight. A turn over the cap with no answer and no tool call is re-issued
    with the nudge; a turn that answered is kept.
    """
    resp = dispatch_chat(req, canonical_model=canonical_model)
    budget = ReasoningBudget.per_request(req.reasoning_budget_tokens)
    reasoning = thinking_parts_of(resp.content)
    answered = bool(text_of(resp.content).strip())
    tool_uses = [b for b in resp.content if isinstance(b, ToolUseBlock)]
    if answered or tool_uses:
        return resp
    for part in reasoning:
        budget.spend(part)
    if not (budget.due and budget.settle(resp.usage.reasoning_tokens)):
        return resp

    continuation = dispatch_chat(nudged_request(req), canonical_model=canonical_model)
    return _merged_response(resp, continuation, tokens=budget.tokens, reasoning=reasoning)


def _merged_response(
    capped: CanonicalResponse,
    continuation: CanonicalResponse,
    *,
    tokens: int,
    reasoning: list[str],
) -> CanonicalResponse:
    """Fold a capped turn and its continuation into one response.

    Reasoning is truncated to the budget and carries the notice; both calls' token
    counts are summed.
    """
    kept = ThinkingBlock(thinking=f"{_truncated(reasoning, tokens)}{_cap_notice(tokens)}")
    content: list[ContentBlock] = [kept, *continuation.content]
    return dataclasses.replace(
        continuation,
        content=content,
        usage=_summed(capped.usage, continuation.usage),
    )


def _truncated(parts: list[str], tokens: int) -> str:
    """The first *tokens* tokens of the reasoning *parts*, kept in order."""
    kept: list[str] = []
    room = tokens
    for part in parts:
        kept.append(fallback_cut(part, room))
        room -= fallback_tokens(kept[-1])
        if room <= 0:
            break
    return "".join(kept)
