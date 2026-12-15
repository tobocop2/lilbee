"""Token-budget history windowing for chat conversations."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from lilbee.core.tokens import PROSE_CHARS_PER_TOKEN, estimate_tokens
from lilbee.providers.base import ProviderError

if TYPE_CHECKING:
    from lilbee.retrieval.query.searcher import ChatMessage

log = logging.getLogger(__name__)

TextCount = Callable[[str], int | None]
"""The chat engine's token count of a text, None when its engine has no tokenize route."""


class HistoryFit(NamedTuple):
    """The turns a history share keeps and their tokens, counted when the engine counted."""

    messages: list[ChatMessage]
    tokens: int


def estimate_message_tokens(message: ChatMessage) -> int:
    """Token estimate for one message, Latin at 4 characters per token."""
    return estimate_tokens(message["content"], PROSE_CHARS_PER_TOKEN)


def _character_message_tokens(message: ChatMessage) -> int:
    """One token per 4 characters of one message, whatever its script."""
    return max(1, len(message["content"]) // PROSE_CHARS_PER_TOKEN)


def windowed_history(
    messages: list[ChatMessage],
    *,
    max_tokens: int,
    estimator: Callable[[ChatMessage], int] = estimate_message_tokens,
) -> list[ChatMessage]:
    """Return the suffix of *messages* whose token cost fits in *max_tokens*.

    Drops messages from the front in pairs so the window starts at a user
    message; never strands an orphan assistant reply with no preceding user
    turn for the model to anchor to. The newest pair is always kept even
    if it exceeds the budget on its own (caller decides what to do then).

    A non-positive *max_tokens* disables windowing and returns everything,
    rather than windowing hardest. No production caller can reach it today
    (the context target has a floor), but a caller deriving a budget that
    goes non-positive gets the full history, not an empty one.
    """
    if max_tokens <= 0 or not messages:
        return list(messages)
    sizes = [estimator(m) for m in messages]
    total = sum(sizes)
    if total <= max_tokens:
        return list(messages)
    start = 0
    # ``len(messages) - 2`` keeps the newest user/assistant pair even when it
    # exceeds the budget on its own. The caller decides what to do if the
    # final pair is over-sized (typically: send it anyway and let the chat
    # server error if it must, rather than send nothing at all).
    while start < len(messages) - 2 and total > max_tokens:
        # Drop the front pair (user + assistant). If the front isn't a user
        # message (malformed input), drop one to realign.
        drop = 2 if messages[start]["role"] == "user" else 1
        for i in range(start, min(start + drop, len(messages))):
            total -= sizes[i]
        start += drop
    return list(messages[start:])


def _bound_fit(messages: list[ChatMessage], max_tokens: int) -> HistoryFit:
    kept = windowed_history(messages, max_tokens=max_tokens)
    return HistoryFit(kept, sum(estimate_message_tokens(m) for m in kept))


def _count_of(kept: list[ChatMessage], count: TextCount) -> int | None:
    """The engine's count of the joined *kept* contents, None when it cannot count them."""
    try:
        return count("\n".join(m["content"] for m in kept))
    except ProviderError:
        log.debug("Chat engine tokenize failed; the history share keeps the bytes bound.")
        return None


def fit_history(
    messages: list[ChatMessage], *, max_tokens: int, count: TextCount | None
) -> HistoryFit:
    """The newest turns of *messages* for a share of *max_tokens*, dropped in pairs.

    With no count the bytes bound keeps the turns, and a history the bound fits is never
    counted. With one, the character fit is cut further only as far as the count requires:
    each round drops pairs whose bound covers the counted overshoot, then counts again.
    """
    bound = _bound_fit(messages, max_tokens)
    if count is None or len(bound.messages) == len(messages):
        return bound
    kept = windowed_history(messages, max_tokens=max_tokens, estimator=_character_message_tokens)
    while True:
        counted = _count_of(kept, count)
        if counted is None:
            return bound
        if counted <= max_tokens:
            return HistoryFit(kept, counted)
        room = sum(estimate_message_tokens(m) for m in kept) - (counted - max_tokens)
        shrunk = windowed_history(kept, max_tokens=max(1, room))
        if len(shrunk) == len(kept):
            return HistoryFit(kept, counted)
        kept = shrunk
