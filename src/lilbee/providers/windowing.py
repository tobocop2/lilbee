"""Fit a chat message list to a served context window by dropping oldest turns."""

from __future__ import annotations

import json
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from lilbee.core.tokens import BUDGET_CHARS_PER_TOKEN, estimate_tokens
from lilbee.providers.base import CHAT_MESSAGE_OVERHEAD_TOKENS, IMAGE_TOKEN_ESTIMATE

_SYSTEM_ROLE = "system"
_TOOL_ROLE = "tool"
_USER_ROLE = "user"
# A refused prompt whose size the engine does not name is taken as this many budgets.
_UNCOUNTED_REFUSAL_FACTOR = 2

ChatCount = Callable[[list[dict[str, Any]]], int]
"""The chat engine's token count of a message list, template and tools applied."""


def _character_tokens(text: str) -> int:
    return -(-len(text) // BUDGET_CHARS_PER_TOKEN)


@dataclass(frozen=True)
class _Estimate:
    """A token estimate of a text and of a value sent as JSON."""

    text: Callable[[str], int]
    json: Callable[[Any], int]


_CHARACTERS = _Estimate(_character_tokens, lambda value: _character_tokens(json.dumps(value)))
"""One token per three characters, JSON escaped to ASCII: it can read below a CJK count."""
_BOUND = _Estimate(
    estimate_tokens, lambda value: estimate_tokens(json.dumps(value, ensure_ascii=False))
)
"""Every non-Latin character at its UTF-8 bytes, which no byte-level count exceeds."""


def _is_image_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") == "image_url"


def _list_content_tokens(content: list[Any], estimate: _Estimate) -> int:
    """Tokens of a multipart content: an image costs a fixed amount, never its bytes.

    A list with no image is counted as one JSON text.
    """
    if not any(_is_image_part(part) for part in content):
        return estimate.json(content)
    return sum(
        IMAGE_TOKEN_ESTIMATE if _is_image_part(part) else estimate.json(part) for part in content
    )


def _message_tokens(message: dict[str, Any], estimate: _Estimate = _BOUND) -> int:
    """Estimated tokens a wire message contributes (content + tool-call JSON + overhead)."""
    total = CHAT_MESSAGE_OVERHEAD_TOKENS
    content = message.get("content")
    if isinstance(content, str):
        total += estimate.text(content)
    elif content:
        total += _list_content_tokens(content, estimate)
    tool_calls = message.get("tool_calls")
    if tool_calls:
        total += estimate.json(tool_calls)
    return total


def _tools_tokens(tools: list[dict[str, Any]] | None, estimate: _Estimate = _BOUND) -> int:
    """Estimated tokens the tool schemas contribute to the rendered prompt."""
    if not tools:
        return 0
    return estimate.json(tools)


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


@dataclass(frozen=True)
class WindowResult:
    """Outcome of fitting messages to a budget."""

    messages: list[dict[str, Any]]  # system messages + kept turns, in sent order
    fits: bool
    prompt_tokens: int  # tokens of ``messages`` plus the tools passed in (counted when asked)
    dropped: int  # number of conversation messages dropped


class _Window:
    """A message list split into its system messages and its conversation, with its tools."""

    def __init__(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None):
        self._messages = messages
        self._tools = tools
        self._convo_at = [i for i, m in enumerate(messages) if not _is_system(m)]
        self.convo = [messages[i] for i in self._convo_at]
        self.last = _first_whole_unit(self.convo, len(self.convo) - 1) if self.convo else 0
        self._asked = max(
            (i for i, m in enumerate(self.convo) if m.get("role") == _USER_ROLE), default=None
        )

    def kept(self, start: int) -> list[dict[str, Any]]:
        """The system messages, the last question and the turns from *start* on, in sent order."""
        first = self._convo_at[start] if start < len(self.convo) else len(self._messages)
        asked = None if self._asked is None else self._convo_at[self._asked]
        return [
            m for i, m in enumerate(self._messages) if i >= first or i == asked or _is_system(m)
        ]

    def dropped(self, start: int) -> int:
        """How many conversation messages go when the turns are kept from *start*."""
        return start - (self._asked is not None and self._asked < start)

    def cost(self, start: int, estimate: _Estimate) -> int:
        """Estimated tokens of the messages kept from *start*, tools included."""
        return _tools_tokens(self._tools, estimate) + sum(
            _message_tokens(m, estimate) for m in self.kept(start)
        )

    def newest_fit(self, budget: int, estimate: _Estimate) -> int:
        """The first kept turn when turns are kept newest-first while *estimate* fits."""
        start = self.last
        used = self.cost(start, estimate)
        while start > 0:
            if start - 1 != self._asked:
                used += _message_tokens(self.convo[start - 1], estimate)
            if used > budget:
                break
            start -= 1
        return _first_whole_unit(self.convo, start)

    def whole_starts(self) -> list[int]:
        """Each start up to the last kept turn that keeps whole tool units, ascending.

        A whole start is any turn that is not a ``tool`` result, plus the last kept turn.
        """
        inner = (s for s in range(self.last) if self.convo[s].get("role") != _TOOL_ROLE)
        return [*inner, self.last]

    def result(self, start: int, tokens: int, budget: int) -> WindowResult:
        return WindowResult(self.kept(start), tokens <= budget, tokens, self.dropped(start))


def estimated_count(tools: list[dict[str, Any]] | None) -> ChatCount:
    """A count by the character estimate, for a turn that the engine did not count."""
    return lambda kept: _Window(kept, tools).cost(0, _CHARACTERS)


def shorter_window(
    sent: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    budget: int,
    refused_tokens: int | None,
) -> list[dict[str, Any]] | None:
    """The newest turns of the refused prompt *sent* that fit *budget*, or None with none to drop.

    *refused_tokens* is the engine's count of *sent*: it scales the character estimate to
    the text. With no count, *sent* is taken as twice the budget. At least one turn goes,
    and the last whole turn and the last question stay, whatever their size.
    """
    window = _Window(sent, tools)
    later = [start for start in window.whole_starts() if window.dropped(start)]
    if not later:
        return None
    real = refused_tokens or _UNCOUNTED_REFUSAL_FACTOR * budget
    share = budget / real if real else 0
    start = window.newest_fit(int(window.cost(0, _CHARACTERS) * share), _CHARACTERS)
    return window.kept(max(start, later[0]))


def _fit_by_count(
    window: _Window, start: int, budget: int, count: ChatCount, *, grow: bool
) -> WindowResult:
    """The most turns the engine's count fits, searched from *start*; the last turn stays.

    *start* is counted first. When it does not fit, the latest whole start after it that
    fits is found by bisection. When it fits and *grow* is set, the earliest whole start
    before it that fits is found the same way. Either search costs about log2(turns) counts.
    """
    counted: dict[int, int] = {}

    def tokens(first: int) -> int:
        if first not in counted:
            counted[first] = count(window.kept(first))
        return counted[first]

    def fits(first: int) -> bool:
        return tokens(first) <= budget

    starts = window.whole_starts()
    at = starts.index(start)
    if not fits(start):
        index = bisect_left(starts, True, lo=at + 1, key=fits)
    elif grow:
        index = bisect_left(starts, True, hi=at, key=fits)
    else:
        index = at
    chosen = starts[min(index, len(starts) - 1)]
    return window.result(chosen, tokens(chosen), budget)


def fit_chat_window(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    budget: int,
    count: ChatCount | None,
) -> WindowResult:
    """Drop oldest conversation turns until the prompt fits *budget*; ``fits`` False refuses.

    *count* is the chat engine's count, None for an engine with no tokenize route. A floor
    (system messages, tools, the last question, the newest turn) over the budget by the
    character estimate is
    refused before any request, except a tool prompt that the engine counts. With no count,
    turns are kept by the bytes bound. With one, a prompt the bound fits is sent uncounted,
    and any other keeps the character fit, cut to the most turns the count fits. A tool
    prompt keeps every turn the count fits, past the character fit too, since the estimate
    misses the template's tool preamble.
    System messages stay where the client sent them, and a kept suffix never opens with an
    orphan ``tool`` result.
    """
    window = _Window(messages, tools)
    counted_always = count is not None and bool(tools)
    floor = window.cost(window.last, _CHARACTERS)
    if not counted_always and floor > budget:
        return window.result(window.last, floor, budget)
    if count is None or not window.convo:
        start = window.newest_fit(budget, _BOUND)
        return window.result(start, window.cost(start, _BOUND), budget)
    if not counted_always and window.cost(0, _BOUND) <= budget:
        return window.result(0, window.cost(0, _BOUND), budget)
    start = window.newest_fit(budget, _CHARACTERS)
    return _fit_by_count(window, start, budget, count, grow=counted_always)
