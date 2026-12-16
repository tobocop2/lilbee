"""Fit a chat message list to a served context window by dropping oldest turns."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from lilbee.providers.base import CHAT_MESSAGE_OVERHEAD_TOKENS, IMAGE_TOKEN_ESTIMATE

_SYSTEM_ROLE = "system"
_TOOL_ROLE = "tool"
# Conservative chars-per-token: below the ~4 English average so the estimate
# over-counts tokens and the window errs toward dropping more, never overflowing.
_CHARS_PER_TOKEN = 3
# Per-message token overhead for the role markers and chat-template wrappers the
# server adds around each message. Owned by base; retrieval budgets the same number.


def estimate_tokens(text: str) -> int:
    """Conservative token estimate for a text fragment."""
    return math.ceil(len(text) / _CHARS_PER_TOKEN)


def _is_image_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") == "image_url"


def _list_content_tokens(content: list[Any]) -> int:
    """Tokens of a multipart content: an image costs a fixed amount, never its bytes.

    A list with no image is counted as one JSON text, as it was before images.
    """
    if not any(_is_image_part(part) for part in content):
        return estimate_tokens(json.dumps(content))
    return sum(
        IMAGE_TOKEN_ESTIMATE if _is_image_part(part) else estimate_tokens(json.dumps(part))
        for part in content
    )


def _message_tokens(message: dict[str, Any]) -> int:
    """Estimated tokens a wire message contributes (content + tool-call JSON + overhead)."""
    total = CHAT_MESSAGE_OVERHEAD_TOKENS
    content = message.get("content")
    if isinstance(content, str):
        total += estimate_tokens(content)
    elif content:
        total += _list_content_tokens(content)
    tool_calls = message.get("tool_calls")
    if tool_calls:
        total += estimate_tokens(json.dumps(tool_calls))
    return total


def _tools_tokens(tools: list[dict[str, Any]] | None) -> int:
    """Estimated tokens the tool schemas contribute to the rendered prompt."""
    if not tools:
        return 0
    return estimate_tokens(json.dumps(tools))


def _is_system(message: dict[str, Any]) -> bool:
    return message.get("role") == _SYSTEM_ROLE


def _first_whole_unit(convo: list[dict[str, Any]], start: int) -> int:
    """Index in *convo* at or after *start* where the kept suffix holds no orphan ``tool`` result.

    A suffix that opens with ``tool`` results drops them, since their call is gone. When
    nothing but results remain, the suffix reaches back to the call instead, so the
    call and its results stay together and the prompt size stays real.
    """
    first = start
    while first < len(convo) and convo[first].get("role") == _TOOL_ROLE:
        first += 1
    if first < len(convo):
        return first
    first = start
    while first > 0 and convo[first].get("role") == _TOOL_ROLE:
        first -= 1
    return first


def _assemble(messages: list[dict[str, Any]], first: int) -> list[dict[str, Any]]:
    """Every system message plus each message from index *first* on, in the order sent."""
    return [m for i, m in enumerate(messages) if i >= first or _is_system(m)]


def _shrink_to_measured(
    messages: list[dict[str, Any]],
    convo_at: list[int],
    start: int,
    measured: int,
    budget: int,
    measure: Callable[[list[dict[str, Any]]], int],
) -> tuple[int, int]:
    """Drop the oldest kept turns until the measured prompt fits; return the start and the count.

    *convo_at* holds the index in *messages* of each conversation message,
    *start* is the first kept one and *measured* is the count there. Each round
    drops enough turns, by estimate, to cover the measured overshoot (at least
    one), then measures again. The last turn is never dropped.
    """
    convo = [messages[i] for i in convo_at]
    while measured > budget and start < len(convo) - 1:
        overshoot = measured - budget
        dropped = 0
        cut = start
        while cut < len(convo) - 1 and dropped < overshoot:
            dropped += _message_tokens(convo[cut])
            cut += 1
        cut = _first_whole_unit(convo, cut)
        if cut <= start:
            break
        start = cut
        measured = measure(_assemble(messages, convo_at[start]))
    return start, measured


def _grow_to_measured(
    messages: list[dict[str, Any]],
    convo_at: list[int],
    start: int,
    measured: int,
    budget: int,
    measure: Callable[[list[dict[str, Any]]], int],
) -> tuple[int, int]:
    """Move the kept start back to the oldest turn whose measured prompt still fits.

    *measured* is the count at *start*, which fits. The count only grows as older
    turns join, so a binary search over the turns before *start* finds the oldest
    fitting one in about log2(start) measures.
    """
    convo = [messages[i] for i in convo_at]
    low, high = 0, start
    while low < high:
        mid = (low + high) // 2
        candidate = _first_whole_unit(convo, mid)
        if candidate >= high:
            low = mid + 1
            continue
        candidate_measured = measure(_assemble(messages, convo_at[candidate]))
        if candidate_measured <= budget:
            high, measured = candidate, candidate_measured
        else:
            low = mid + 1
    return high, measured


def _fit_to_measured(
    messages: list[dict[str, Any]],
    convo_at: list[int],
    start: int,
    budget: int,
    measure: Callable[[list[dict[str, Any]]], int],
) -> tuple[int, int]:
    """Settle the kept start on the engine's own count; return the start and the count.

    The estimate gives *start*. When the measured prompt there fits, turns the
    estimate dropped come back while they still fit. When it does not, kept
    turns drop until it does.
    """
    measured = measure(_assemble(messages, convo_at[start]))
    if measured <= budget:
        return _grow_to_measured(messages, convo_at, start, measured, budget, measure)
    return _shrink_to_measured(messages, convo_at, start, measured, budget, measure)


@dataclass(frozen=True)
class WindowResult:
    """Outcome of fitting messages to a budget."""

    messages: list[dict[str, Any]]  # system messages + kept turns, in sent order
    fits: bool
    prompt_tokens: int  # tokens of ``messages`` plus the tools passed in (measured when asked)
    dropped: int  # number of conversation messages dropped


def window_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    budget: int,
    measure: Callable[[list[dict[str, Any]]], int] | None = None,
) -> WindowResult:
    """Drop oldest conversation turns until the prompt fits ``budget``.

    System messages and the most recent turn are always kept, and every kept
    message stays where the client sent it. Tool-call/result pairs drop
    together (a kept suffix never starts with an orphan ``tool`` message whose
    originating call was dropped; when only results fit, the call comes back
    with them). ``fits`` is False when even the system messages, tools, and the
    final turn exceed the budget; the caller turns that into a context-overflow
    error that reports the size of what is kept.

    The estimate reads the wire JSON, so it misses the chat template's own
    tool preamble, and it over-counts token-dense text. When *measure* is given
    it returns the engine's own token count for a message list (the caller
    renders the tools). The kept suffix shrinks until that count fits
    ``budget`` and grows back over turns the estimate dropped while it still
    fits. The preamble is a fixed size, not a share of the estimate, so no
    estimate is trusted: *measure* runs at least once whenever a conversation
    remains.
    """
    system = [m for m in messages if _is_system(m)]
    convo_at = [i for i, m in enumerate(messages) if not _is_system(m)]
    convo = [messages[i] for i in convo_at]
    fixed = sum(_message_tokens(m) for m in system) + _tools_tokens(tools)

    if not convo:
        return WindowResult(list(system), fixed <= budget, fixed, 0)

    # Keep conversation messages newest-first while they fit; the most recent is
    # always kept (an empty guard) so the current turn survives.
    start = len(convo)
    used = fixed
    for index in range(len(convo) - 1, -1, -1):
        cost = _message_tokens(convo[index])
        if start < len(convo) and used + cost > budget:
            break
        start = index
        used += cost

    start = _first_whole_unit(convo, start)

    prompt_tokens = fixed + sum(_message_tokens(m) for m in convo[start:])
    if measure is not None:
        start, prompt_tokens = _fit_to_measured(messages, convo_at, start, budget, measure)
    return WindowResult(
        _assemble(messages, convo_at[start]),
        prompt_tokens <= budget,
        prompt_tokens,
        start,
    )
