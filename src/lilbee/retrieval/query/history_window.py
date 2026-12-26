"""Token-budget history windowing for chat conversations."""

from __future__ import annotations

import logging
from bisect import bisect_left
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


def _joined(kept: list[ChatMessage]) -> str:
    return "\n".join(m["content"] for m in kept)


def _utf8_length(kept: list[ChatMessage]) -> int:
    """UTF-8 bytes of the joined *kept* contents, which no byte-level count exceeds."""
    return len(_joined(kept).encode("utf-8"))


def _count_of(kept: list[ChatMessage], count: TextCount) -> int | None:
    """The engine's count of the joined *kept* contents, None when it cannot count them."""
    try:
        return count(_joined(kept))
    except ProviderError:
        log.debug("Chat engine tokenize failed; the history is sized without it.")
        return None


class HistorySize(NamedTuple):
    """The tokens some messages carry, and whether the chat engine counted them."""

    tokens: int
    counted: bool


def history_size(
    messages: list[ChatMessage], *, above: float, count: TextCount | None
) -> HistorySize:
    """Tokens of *messages*: the engine's count when their UTF-8 bytes exceed *above*.

    Messages within *above* bytes cannot hold more than *above* tokens, so they are not
    counted. With no count, and for those, the size is the estimate.
    """
    if count is not None and _utf8_length(messages) > above:
        counted = _count_of(messages, count)
        if counted is not None:
            return HistorySize(counted, True)
    return HistorySize(sum(estimate_message_tokens(m) for m in messages), False)


def _pair_starts(messages: list[ChatMessage]) -> list[int]:
    """Each start :func:`windowed_history` can cut *messages* at, ending at the newest pair."""
    starts: list[int] = []
    start = 0
    while start < len(messages) - 2:
        starts.append(start)
        start += 2 if messages[start]["role"] == "user" else 1
    starts.append(start)
    return starts


def _count_fit(
    kept: list[ChatMessage], kept_tokens: int, max_tokens: int, count: TextCount
) -> HistoryFit | None:
    """The longest whole-pair suffix of *kept* the count fits, else the newest pair.

    The suffix is found by bisection, so a history of n pairs costs about log2(n) counts.
    None when the count cannot answer.
    """
    counted: dict[int, int | None] = {0: kept_tokens}

    def fits(start: int) -> bool:
        tokens = _count_of(kept[start:], count)
        counted[start] = tokens
        return tokens is None or tokens <= max_tokens

    starts = _pair_starts(kept)
    index = bisect_left(starts, True, lo=1, key=fits)
    chosen = starts[min(index, len(starts) - 1)]
    tokens = counted[chosen]
    if tokens is None or None in counted.values():
        return None
    return HistoryFit(kept[chosen:], tokens)


def fit_history(
    messages: list[ChatMessage], *, max_tokens: int, count: TextCount | None
) -> HistoryFit:
    """The newest turns of *messages* for a share of *max_tokens*, dropped in pairs.

    With no count the bytes bound keeps the turns, and a history whose UTF-8 bytes fit is
    never counted. With one, the character fit is cut further only as far as the count requires.
    """
    bound = _bound_fit(messages, max_tokens)
    if count is None or _utf8_length(messages) <= max_tokens:
        return bound
    kept = windowed_history(messages, max_tokens=max_tokens, estimator=_character_message_tokens)
    counted = _count_of(kept, count)
    if counted is None:
        return bound
    if counted <= max_tokens:
        return HistoryFit(kept, counted)
    fit = _count_fit(kept, counted, max_tokens, count)
    return bound if fit is None else fit
