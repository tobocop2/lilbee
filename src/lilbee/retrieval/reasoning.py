"""Reasoning stream filter and cap-aware chat orchestrator.

Reasoning models (Qwen3, DeepSeek-R1) stream their thinking apart from the
answer, as :class:`ReasoningDelta` items. This module provides:

- ``filter_reasoning``: a streaming filter that classifies chat items as
  reasoning vs response and signals when reasoning exceeds a caller-supplied cap.
- ``stream_chat_with_cap``: the high-level orchestrator. Wraps a
  provider call with the filter; when the cap fires, re-issues the
  chat with a "stop thinking, answer directly" nudge. The ask/search
  streaming path and CLI/TUI consume it directly. Two other drivers
  mirror the same filter + cap-nudge behavior over async streams:
  the RAG handler's, which needs the reasoning/answer split for its
  SSE channels, and
  :mod:`lilbee.server.chat_dispatch.reasoning_cap`, which keeps the
  canonical event stream intact so the chat surfaces still carry tool
  calls.
- ``effective_reasoning_cap``: the cap from the global config.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from lilbee.core.config import cfg
from lilbee.core.health_warnings import HealthWarning
from lilbee.providers.base import ClosableIterator, ReasoningDelta

if TYPE_CHECKING:
    from lilbee.providers.base import ChatResult, LLMProvider

_PROGRESS_TICK_CHARS = 256
"""Coarseness of the progress callback: fire when reasoning grows by at least this many chars."""

CAP_CONTINUATION_PROMPT = (
    "Stop thinking now. Give your final answer directly, without any further <think> blocks."
)
"""The user-message nudge appended on the continuation call after the cap fires."""

CAP_NOTICE_TEMPLATE = "\n[reasoning capped at {chars} chars, asking for a direct answer]\n"
"""User-visible marker emitted between the truncated reasoning and the continuation answer."""

REASONING_EXHAUSTED_NOTICE = (
    "The model spent its whole response budget on reasoning and produced no final "
    "answer. Try a shorter question, raise the generation token limit, or lower the "
    "reasoning effort."
)
"""Returned in place of an empty answer when reasoning consumed the entire generation.

Lets a caller tell "the model thought itself to death" apart from a genuine empty
response, which an empty string alone cannot."""


@dataclass
class StreamToken:
    """A classified token from the stream."""

    content: str
    is_reasoning: bool


@dataclass
class CapNotice:
    """Emitted once when the reasoning cap fires, before the continuation stream."""

    cap_chars: int


@dataclass
class RetrievalNotice:
    """Emitted once before the first token: the retrieval rewrite and any failed search steps."""

    query: str | None = None
    degraded: tuple[HealthWarning, ...] = ()


def filter_reasoning(
    items: Iterator[Any],
    *,
    show: bool,
    cap_chars: int,
    on_cap: Callable[[], None] | None = None,
    on_progress: Callable[[int], None] | None = None,
) -> Iterator[StreamToken]:
    """Classify chat items as reasoning or response and stop when reasoning exceeds the cap.

    Answer text is a ``str`` item and reasoning is a :class:`ReasoningDelta`; any
    other item is ignored. A hidden reasoning delta (*show* false) counts toward the
    cap but is not yielded. *cap_chars* bounds reasoning content. When exceeded,
    ``on_cap`` is fired (no payload), the upstream iterator is closed, and iteration
    stops. The caller decides what to do next via the higher-level
    ``stream_chat_with_cap`` orchestrator. *on_progress* is fired with
    the running reasoning-chars count each time it grows by at least 256
    characters. A non-positive *cap_chars* disables the cap.
    """
    reasoning_chars = 0
    last_progress_tick = 0
    try:
        for item in items:
            if isinstance(item, str):
                if item:
                    yield StreamToken(content=item, is_reasoning=False)
                continue
            if not isinstance(item, ReasoningDelta):
                continue
            reasoning_chars += len(item.text)
            if show and item.text:
                yield StreamToken(content=item.text, is_reasoning=True)
            if (
                on_progress is not None
                and reasoning_chars >= last_progress_tick + _PROGRESS_TICK_CHARS
            ):
                last_progress_tick = reasoning_chars
                on_progress(reasoning_chars)
            if cap_chars > 0 and reasoning_chars > cap_chars:
                if on_cap is not None:
                    on_cap()
                return
        if on_progress is not None and reasoning_chars > last_progress_tick:
            on_progress(reasoning_chars)
    finally:
        _close_iterator(items)


def effective_reasoning_cap() -> int:
    """Return the active reasoning cap, ``cfg.max_reasoning_chars``; 0 means unlimited."""
    return cfg.max_reasoning_chars


def answer_text(result: ChatResult, *, show_reasoning: bool) -> str:
    """The answer of a finished chat call; with *show_reasoning*, its reasoning blocks come first.

    The blocks and the answer are plain text separated by a blank line, with no tag markers.
    """
    if not show_reasoning:
        return result.text
    return "\n\n".join([*result.reasoning, result.text] if result.text else result.reasoning)


def stream_chat_with_cap(
    provider: LLMProvider,
    messages: list[dict[str, Any]],
    *,
    options: dict[str, Any] | None,
    show_reasoning: bool,
    cap_chars: int,
) -> Generator[StreamToken | CapNotice, None, None]:
    """Stream chat tokens; on cap-fire, re-issue with a stop-thinking nudge.

    Both passes name no model, so the provider answers with the chat model it serves.

    Yields ``StreamToken`` events for both reasoning and response tokens
    in the first pass. If reasoning exceeds *cap_chars*, the upstream
    iterator is closed, a single ``CapNotice`` is yielded, and the
    continuation stream starts (same messages plus a user message asking
    the model to answer directly).

    The continuation is classified too: a chat template can force-open a
    thinking block whatever the nudge asks, and that reasoning must not
    reach the visible answer. Its cap is disabled (the cap already fired
    once, and re-capping would cut the answer off), and every continuation
    token is reported as final-answer text, matching the async HTTP path.

    A run that reasoned but never produced final-answer text closes with
    ``REASONING_EXHAUSTED_NOTICE``, so the CLI/TUI/library path ends with an
    explanation rather than silence -- the same close the HTTP path makes.
    """
    cap_fired = False
    reasoned = False
    answered = False

    def _on_cap() -> None:
        nonlocal cap_fired, reasoned
        cap_fired = True
        reasoned = True

    def _on_reasoning(_chars: int) -> None:
        nonlocal reasoned
        reasoned = True

    first_stream = provider.chat(messages, stream=True, options=options or None)
    for token in filter_reasoning(
        first_stream,
        show=show_reasoning,
        cap_chars=cap_chars,
        on_cap=_on_cap,
        on_progress=_on_reasoning,
    ):
        answered = answered or not token.is_reasoning
        yield token
    if cap_fired:
        yield CapNotice(cap_chars=cap_chars)
        nudged = [*messages, {"role": "user", "content": CAP_CONTINUATION_PROMPT}]
        second_stream = provider.chat(nudged, stream=True, options=options or None)
        try:
            for token in filter_reasoning(second_stream, show=show_reasoning, cap_chars=0):
                answered = True
                yield StreamToken(content=token.content, is_reasoning=False)
        finally:
            _close_iterator(second_stream)
    if reasoned and not answered:
        yield StreamToken(content=REASONING_EXHAUSTED_NOTICE, is_reasoning=False)


def cap_events_as_stream_tokens(
    events: Iterator[StreamToken | CapNotice],
) -> Iterator[StreamToken]:
    """Render ``CapNotice`` events as user-visible reasoning ``StreamToken``s.

    Library and CLI surfaces speak ``StreamToken`` only. This helper lets
    them consume the orchestrator's union output without a per-call
    isinstance dance for the cap notice.
    """
    for event in events:
        if isinstance(event, CapNotice):
            yield StreamToken(
                content=CAP_NOTICE_TEMPLATE.format(chars=event.cap_chars),
                is_reasoning=True,
            )
        elif event.content:
            yield event


def _close_iterator(tokens: Iterator[Any]) -> None:
    """Close *tokens* if it satisfies the ClosableIterator protocol."""
    if isinstance(tokens, ClosableIterator):
        with contextlib.suppress(Exception):
            tokens.close()
