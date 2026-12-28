"""Classification of a chat stream into reasoning and answer tokens.

Reasoning models stream their thinking apart from the answer, as
:class:`ReasoningDelta` items. The provider holds the limit on that reasoning.
"""

from __future__ import annotations

import contextlib
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from lilbee.core.health_warnings import HealthWarning
from lilbee.providers.base import ClosableIterator, ReasoningDelta

if TYPE_CHECKING:
    from lilbee.providers.base import ChatResult, LLMProvider
    from lilbee.runtime.cancellation import CancelSignal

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
class RetrievalNotice:
    """Emitted once before the first token: the retrieval rewrite and any failed search steps."""

    query: str | None = None
    degraded: tuple[HealthWarning, ...] = ()


def answer_text(result: ChatResult, *, show_reasoning: bool) -> str:
    """The answer of a finished chat call; with *show_reasoning*, its reasoning blocks come first.

    The blocks and the answer are plain text separated by a blank line, with no tag markers.
    """
    if not show_reasoning:
        return result.text
    return "\n\n".join([*result.reasoning, result.text] if result.text else result.reasoning)


def stream_chat_tokens(
    provider: LLMProvider,
    messages: list[dict[str, Any]],
    *,
    options: dict[str, Any] | None,
    show_reasoning: bool,
    cancel: CancelSignal | None = None,
) -> Generator[StreamToken, None, None]:
    """Stream the answer and reasoning tokens of one chat call.

    The call names no model, so the provider answers with the chat model it serves.
    A run that reasoned but never produced answer text closes with
    ``REASONING_EXHAUSTED_NOTICE``.
    """
    reasoned = False
    answered = False
    stream = provider.chat(messages, stream=True, options=options or None, cancel=cancel)
    try:
        for item in stream:
            if isinstance(item, str):
                if item:
                    answered = True
                    yield StreamToken(content=item, is_reasoning=False)
            elif isinstance(item, ReasoningDelta) and item.text:
                reasoned = True
                if show_reasoning:
                    yield StreamToken(content=item.text, is_reasoning=True)
    finally:
        _close_iterator(stream)
    if reasoned and not answered:
        yield StreamToken(content=REASONING_EXHAUSTED_NOTICE, is_reasoning=False)


def _close_iterator(tokens: Iterator[Any]) -> None:
    """Close *tokens* if it satisfies the ClosableIterator protocol."""
    if isinstance(tokens, ClosableIterator):
        with contextlib.suppress(Exception):
            tokens.close()
