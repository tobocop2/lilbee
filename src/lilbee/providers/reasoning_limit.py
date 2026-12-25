"""The limit on the reasoning of one chat turn, and how a turn is stopped at it."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import threading
import time
from collections.abc import Callable, Generator, Iterator
from enum import StrEnum

import httpx

from lilbee.core.config import active_config
from lilbee.core.tokens import BUDGET_CHARS_PER_TOKEN, TextWeight, cut_to_tokens, measure_text
from lilbee.providers.base import (
    ChatResult,
    ChatStreamItem,
    ChatToolResult,
    ClosableIterator,
    NoAnswerError,
    ReasoningDelta,
    TokenUsage,
    ToolCallDelta,
)

log = logging.getLogger(__name__)

REASONING_CEILING_TOKENS = 64_000
"""The most reasoning a turn may hold when neither the user nor the request sets a value."""

ANSWER_RESERVE_TOKENS = 1024
"""The room kept for the answer after the reasoning, or a quarter of the room when smaller."""

PROMPT_MARGIN_TOKENS = 128
"""The room kept free beside the prompt for what the count of the prompt leaves out."""

BUDGET_MESSAGE = " I reached the reasoning limit, so I give the final answer now."
"""Text a llama.cpp engine writes before the end of thinking it forces; no quotes or newlines."""

STOP_THINKING_PROMPT = (
    "Stop thinking now. Give your final answer directly, without any further <think> blocks."
)
"""The user message that opens the second call of a turn lilbee stopped."""

_NO_ANSWER_MESSAGE = "{model} gave no answer. Use another model."

_NO_ANSWER_AT_LIMIT_MESSAGE = (
    "{model} gave no answer after lilbee stopped its reasoning. "
    "Use another model, or set a higher max_reasoning_tokens."
)

_QUOTE_TEMPLATE = "{prompt}\n\nContinue from your reasoning so far:\n<quote>\n{reasoning}\n</quote>"

_TAIL_CHARS = 2 * len(BUDGET_MESSAGE)


class LimitPart(StrEnum):
    """The part of the limit that stops a turn."""

    ROOM = "room"
    CEILING = "ceiling"
    TIME = "time"
    SETTING = "setting"
    REQUEST = "request"


_PARTS_THE_SETTING_RAISES = frozenset({LimitPart.CEILING, LimitPart.SETTING})


@dataclasses.dataclass(frozen=True)
class ReasoningLimit:
    """The most reasoning one turn may hold.

    *tokens* is None when no bound is known. *seconds* counts from the first
    reasoning of the turn, and 0 means no time limit.
    """

    tokens: int | None
    part: LimitPart
    seconds: int = 0


def reasoning_limit(
    *, ctx: int | None, prompt_tokens: int, max_tokens: int | None, request: int | None
) -> ReasoningLimit:
    """The limit for a turn: the room left in *ctx*, bound by the values or the ceiling.

    A value the user (setting) or the *request* sets replaces the ceiling and the time
    limit. The room is never exceeded.
    """
    config = active_config()
    setting = config.max_reasoning_tokens
    bounds = [
        (value, part)
        for value, part in ((request, LimitPart.REQUEST), (setting, LimitPart.SETTING))
        if value is not None and value > 0
    ]
    derived = not bounds and setting is None
    if derived:
        bounds.append((REASONING_CEILING_TOKENS, LimitPart.CEILING))
    room = _room(ctx, prompt_tokens, max_tokens)
    if room is not None:
        bounds.append((room, LimitPart.ROOM))
    seconds = config.max_reasoning_seconds if derived else 0
    if not bounds:
        return ReasoningLimit(None, LimitPart.ROOM, seconds)
    tokens, part = min(bounds, key=lambda bound: bound[0])
    return ReasoningLimit(tokens, part, seconds)


def _room(ctx: int | None, prompt_tokens: int, max_tokens: int | None) -> int | None:
    """The tokens left for reasoning, or None when neither a window nor a cap is known."""
    bounds = []
    if ctx:
        bounds.append(ctx - prompt_tokens - PROMPT_MARGIN_TOKENS)
    if max_tokens is not None and max_tokens > 0:
        bounds.append(max_tokens)
    if not bounds:
        return None
    free = max(0, min(bounds))
    return free - min(ANSWER_RESERVE_TOKENS, free // 4)


def stop_message(model: str, limit: ReasoningLimit, part: LimitPart) -> str:
    """The warning for a turn that *part* of *limit* stopped."""
    if part is LimitPart.TIME:
        return f"Reasoning of {model} stopped by the time limit of {limit.seconds} seconds."
    return f"Reasoning of {model} stopped at the {part} limit of {limit.tokens} tokens."


class EngineLimitWatch:
    """Watches a turn whose engine holds the token limit, and ends it at the time limit."""

    def __init__(self, limit: ReasoningLimit, model: str, end_thinking: Callable[[str], None]):
        self._limit = limit
        self._model = model
        self._end_thinking = end_thinking
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._tail = ""
        self._done = False

    @property
    def needs_completion_id(self) -> bool:
        """True while the time limit waits for the id of the turn."""
        return bool(self._limit.seconds) and self._timer is None and not self._done

    def reasoning(self, text: str, completion_id: str | None) -> None:
        """See one reasoning delta, and start the clock at the first one with an id."""
        self._tail = (self._tail + text)[-_TAIL_CHARS:]
        if self.needs_completion_id and completion_id:
            self._timer = threading.Timer(self._limit.seconds, self._expire, [completion_id])
            self._timer.daemon = True
            self._timer.start()

    def answered(self) -> None:
        """The thinking is over: stop the clock and report a cut by the engine."""
        with self._lock:
            if self._done:
                return
            self._done = True
        self.close()
        if engine_cut(self._tail):
            log.warning("%s", stop_message(self._model, self._limit, self._limit.part))

    def close(self) -> None:
        """Cancel the clock."""
        if self._timer is not None:
            self._timer.cancel()

    def _expire(self, completion_id: str) -> None:
        with self._lock:
            if self._done:
                return
            self._done = True
        log.warning("%s", stop_message(self._model, self._limit, LimitPart.TIME))
        try:
            self._end_thinking(completion_id)
        except httpx.HTTPError as exc:
            log.warning("Could not end the reasoning of %s: %s", self._model, exc)


def engine_cut(reasoning: str) -> bool:
    """True when *reasoning* ends with the message an engine writes when it forces the end."""
    return reasoning.rstrip().endswith(BUDGET_MESSAGE.strip())


@dataclasses.dataclass
class _Spent:
    """The reasoning one turn has spent against its limit."""

    limit: ReasoningLimit
    started: float
    parts: list[str] = dataclasses.field(default_factory=list)
    weight: TextWeight = dataclasses.field(default_factory=TextWeight)

    def add(self, text: str) -> None:
        self.parts.append(text)
        self.weight += measure_text(text)

    def passed(self) -> LimitPart | None:
        """The part of the limit this reasoning is past, if any."""
        tokens = self.limit.tokens
        if tokens is not None and self.weight.tokens(BUDGET_CHARS_PER_TOKEN) > tokens:
            return self.limit.part
        if self.limit.seconds and time.monotonic() - self.started > self.limit.seconds:
            return LimitPart.TIME
        return None


def _kept(reasoning: str, limit: ReasoningLimit) -> str:
    """The part of *reasoning* within the token limit."""
    if limit.tokens is None:
        return reasoning
    return cut_to_tokens(reasoning, limit.tokens, BUDGET_CHARS_PER_TOKEN)


def _notice(limit: ReasoningLimit, part: LimitPart) -> str:
    """The text written into the reasoning of a stopped turn."""
    stopped = (
        f"after {limit.seconds} seconds" if part is LimitPart.TIME else f"at {limit.tokens} tokens"
    )
    return f"\n[reasoning stopped {stopped}, asking for a direct answer]\n"


def stop_thinking_prompt(reasoning: str) -> str:
    """The user message of the second call, which quotes the reasoning of the first.

    Chat templates drop the thinking of earlier turns, so only a quote inside the
    user message keeps it.
    """
    return _QUOTE_TEMPLATE.format(prompt=STOP_THINKING_PROMPT, reasoning=reasoning)


def cut_reasoning(
    items: Iterator[ChatStreamItem],
    *,
    limit: Callable[[], ReasoningLimit],
    resend: Callable[[str], Iterator[ChatStreamItem]],
    resend_limit: Callable[[str], ReasoningLimit],
    model: str,
) -> Generator[ChatStreamItem]:
    """Forward *items*, and stop reasoning that passes the limit with a second call.

    For engines that take no thinking budget. *limit* is read at the first
    reasoning. *resend* takes the user message that asks for the answer, and
    *resend_limit* gives the limit of that second call.
    """
    stopped = yield from _limited(items, limit, _starts_answer)
    if stopped is None:
        return
    spent, part = stopped
    log.warning("%s", stop_message(model, spent.limit, part))
    yield ReasoningDelta(_notice(spent.limit, part))
    prompt = stop_thinking_prompt(_kept("".join(spent.parts), spent.limit))
    second_limit = functools.partial(resend_limit, prompt)
    yield from _last_call(resend(prompt), second_limit, model, part)


def _limited(
    items: Iterator[ChatStreamItem],
    limit: Callable[[], ReasoningLimit],
    answers: Callable[[ChatStreamItem], bool],
) -> Generator[ChatStreamItem, None, tuple[_Spent, LimitPart] | None]:
    """Forward *items* until their reasoning passes *limit*, then close them.

    Reasoning after an item that *answers* is not counted. Returns what was spent
    and the part passed, or None when the turn ran to its end.
    """
    spent: _Spent | None = None
    answered = False
    try:
        for item in items:
            yield item
            if isinstance(item, ReasoningDelta) and not answered:
                spent = spent or _Spent(limit(), time.monotonic())
                spent.add(item.text)
                part = spent.passed()
                if part is not None:
                    return spent, part
            elif answers(item):
                answered = True
    finally:
        _close(items)
    return None


def _starts_answer(item: ChatStreamItem) -> bool:
    """True for any answer text or tool call."""
    return isinstance(item, str | ToolCallDelta) and bool(item)


def _is_answer(item: ChatStreamItem) -> bool:
    """True for answer text that is not blank, or a tool call."""
    return isinstance(item, ToolCallDelta) or (isinstance(item, str) and bool(item.strip()))


def _last_call(
    items: Iterator[ChatStreamItem],
    limit: Callable[[], ReasoningLimit],
    model: str,
    cut_at: LimitPart | None,
) -> Generator[ChatStreamItem]:
    """Forward the second call of a turn, and raise when it passes *limit* with no answer.

    *cut_at* is the part of the limit that stopped the first call, if one did.
    """
    stopped = yield from _limited(items, limit, _is_answer)
    if stopped is None:
        return
    spent, part = stopped
    log.warning("%s", stop_message(model, spent.limit, part))
    raise _no_answer(model, cut_at)


def _no_answer(
    model: str, cut_at: LimitPart | None, result: ChatResult | None = None
) -> NoAnswerError:
    """The error of a turn whose second call gave no answer."""
    at_limit = cut_at in _PARTS_THE_SETTING_RAISES
    message = _NO_ANSWER_AT_LIMIT_MESSAGE if at_limit else _NO_ANSWER_MESSAGE
    return NoAnswerError(message.format(model=model), result=result)


def strip_reasoning(items: Iterator[ChatStreamItem]) -> Generator[ChatStreamItem]:
    """Forward *items* without their reasoning."""
    try:
        for item in items:
            if not isinstance(item, ReasoningDelta):
                yield item
    finally:
        _close(items)


def refuse_reasoning(
    items: Iterator[ChatStreamItem],
    *,
    resend: Callable[[str], Iterator[ChatStreamItem]],
    resend_limit: Callable[[str], ReasoningLimit],
    model: str,
) -> Generator[ChatStreamItem]:
    """Forward a turn with thinking off, which passes no reasoning on.

    Reasoning before the answer closes *items*, and *resend* asks once more, under
    the limit that *resend_limit* gives.
    """
    answered = False
    reasoned = False
    try:
        for item in items:
            if isinstance(item, ReasoningDelta):
                reasoned = not answered
                if reasoned:
                    break
                continue
            answered = answered or _is_answer(item)
            yield item
    finally:
        _close(items)
    if reasoned:
        log.warning("%s", refused_message(model))
        second = resend(STOP_THINKING_PROMPT)
        limit = functools.partial(resend_limit, STOP_THINKING_PROMPT)
        yield from strip_reasoning(_last_call(second, limit, model, None))


def refused_result(
    result: ChatResult, *, resend: Callable[[str], ChatResult], model: str
) -> ChatResult:
    """A finished turn with thinking off: no reasoning, asked again when it only reasoned."""
    if not result.reasoning:
        return result
    if _has_answer(result):
        return dataclasses.replace(result, reasoning=())
    log.warning("%s", refused_message(model))
    second = resend(STOP_THINKING_PROMPT)
    usage = _summed(result.usage, second.usage)
    return _answered(dataclasses.replace(second, reasoning=(), usage=usage), model, None)


def require_tool_answer(result: ChatToolResult, model: str) -> None:
    """Raise when *result*, the last call of a tool turn, has neither text nor a tool call."""
    if not (result.content.strip() or result.tool_calls):
        raise _no_answer(model, None)


def refused_message(model: str) -> str:
    """The warning for a turn that reasoned with thinking off."""
    return f"{model} reasoned with thinking off; asking again for a direct answer."


def recut_result(
    result: ChatResult,
    *,
    limit: Callable[[], ReasoningLimit],
    resend: Callable[[str], ChatResult],
    model: str,
) -> ChatResult:
    """A finished turn, asked again when it only reasoned and passed the token limit."""
    if not result.reasoning or _has_answer(result):
        return result
    bound = limit()
    reasoning = "".join(result.reasoning)
    weight = measure_text(reasoning)
    if bound.tokens is None or weight.tokens(BUDGET_CHARS_PER_TOKEN) <= bound.tokens:
        return result
    log.warning("%s", stop_message(model, bound, bound.part))
    kept = _kept(reasoning, bound)
    second = resend(stop_thinking_prompt(kept))
    reply = dataclasses.replace(
        second,
        reasoning=(kept + _notice(bound, bound.part), *second.reasoning),
        usage=_summed(result.usage, second.usage),
    )
    return _answered(reply, model, bound.part)


def _has_answer(result: ChatResult) -> bool:
    """True when *result* holds answer text or a tool call."""
    return bool(result.text.strip() or result.tool_calls)


def _answered(reply: ChatResult, model: str, cut_at: LimitPart | None) -> ChatResult:
    """*reply*, built from the last call of a turn, or an error when it has no answer."""
    if not _has_answer(reply):
        raise _no_answer(model, cut_at, reply)
    return reply


def _summed(first: TokenUsage, second: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        completion_tokens=first.completion_tokens + second.completion_tokens,
        cached_prompt_tokens=first.cached_prompt_tokens + second.cached_prompt_tokens,
    )


def _close(items: Iterator[ChatStreamItem]) -> None:
    if isinstance(items, ClosableIterator):
        with contextlib.suppress(Exception):
            items.close()
