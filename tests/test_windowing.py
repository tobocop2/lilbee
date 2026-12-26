"""Tests for chat-context windowing."""

from __future__ import annotations

import json
import math
import random

import pytest

from lilbee.core.tokens import estimate_tokens
from lilbee.providers.base import CHAT_MESSAGE_OVERHEAD_TOKENS, IMAGE_TOKEN_ESTIMATE
from lilbee.providers.windowing import (
    _BOUND,
    _CHARACTERS,
    ChatCount,
    WindowResult,
    _first_whole_unit,
    _fit_by_count,
    _message_tokens,
    _tools_tokens,
    _Window,
    estimated_count,
    fit_chat_window,
    shorter_window,
)

_SYS = {"role": "system", "content": "you are a helpful assistant"}
_USER = {"role": "user", "content": "final question"}


def _counted(messages: list[dict], budget: int, count: ChatCount) -> WindowResult:
    """The count path entered from the character fit, as a prompt the bound does not fit."""
    window = _Window(messages, None)
    start = window.newest_fit(budget, _CHARACTERS)
    return _fit_by_count(window, start, budget, count, grow=False)


def _pair(i: int, arg_len: int = 200, result_len: int = 400) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"c{i}",
                    "type": "function",
                    "function": {"name": "search", "arguments": json.dumps({"q": "x" * arg_len})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": f"c{i}", "content": "y" * result_len},
    ]


def test_message_tokens_counts_content_and_tool_calls() -> None:
    plain = _message_tokens({"role": "user", "content": "abcdef"})
    with_calls = _message_tokens(_pair(0)[0])
    assert plain > 0
    assert with_calls > plain  # tool-call JSON adds tokens


def test_a_message_with_no_content_costs_its_overhead_and_tool_calls() -> None:
    calls = [{"id": "c0", "type": "function", "function": {"name": "search", "arguments": "{}"}}]
    message = {"role": "assistant", "content": None, "tool_calls": calls}
    expected = CHAT_MESSAGE_OVERHEAD_TOKENS + estimate_tokens(json.dumps(calls, ensure_ascii=False))
    assert _message_tokens(message) == expected
    assert _message_tokens({"role": "assistant", "content": None}) == CHAT_MESSAGE_OVERHEAD_TOKENS


def test_message_tokens_handles_non_string_content() -> None:
    # vision multipart content (a list) is counted via its JSON, not skipped
    tokens = _message_tokens({"role": "user", "content": [{"type": "text", "text": "hello"}]})
    assert tokens > 0


_JAPANESE = "東京" * 30
_JAPANESE_BYTES = 180
_TEXT_PART = {"type": "text", "text": _JAPANESE}
_IMAGE_PART = {"type": "image_url", "image_url": {"url": "data:"}}
_JAPANESE_CALL = {"type": "function", "function": {"name": "f", "arguments": _JAPANESE}}


@pytest.mark.parametrize(
    ("message", "fixed"),
    [
        ({"role": "user", "content": [_TEXT_PART]}, 0),
        ({"role": "user", "content": [_TEXT_PART, _IMAGE_PART]}, IMAGE_TOKEN_ESTIMATE),
        ({"role": "assistant", "content": "", "tool_calls": [_JAPANESE_CALL]}, 0),
    ],
    ids=["text parts", "text beside an image", "tool call"],
)
def test_japanese_json_costs_at_least_its_utf8_bytes(message, fixed) -> None:
    text_tokens = _message_tokens(message) - CHAT_MESSAGE_OVERHEAD_TOKENS - fixed
    assert text_tokens >= _JAPANESE_BYTES


def test_a_japanese_tool_schema_costs_at_least_its_utf8_bytes() -> None:
    tools = [{"type": "function", "function": {"name": "f", "description": _JAPANESE}}]
    assert _tools_tokens(tools) >= _JAPANESE_BYTES


def test_tools_tokens_zero_when_absent() -> None:
    assert _tools_tokens(None) == 0
    assert _tools_tokens([]) == 0


def test_tools_tokens_counts_schema() -> None:
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    assert _tools_tokens(tools) > 0


def test_window_keeps_everything_when_it_fits() -> None:
    msgs = [_SYS, _USER]
    result = fit_chat_window(msgs, None, 10_000, None)
    assert result.fits is True
    assert result.dropped == 0
    assert result.messages == msgs


def test_window_drops_oldest_turns_keeps_system_and_final() -> None:
    msgs = [_SYS]
    for i in range(20):
        msgs.extend(_pair(i))
    msgs.append(_USER)

    result = fit_chat_window(msgs, None, 300, None)
    assert result.fits is True
    assert result.dropped > 0
    assert result.messages[0] == _SYS  # system always survives
    assert result.messages[-1] == _USER  # current turn always survives
    assert result.prompt_tokens <= 300


def test_window_never_starts_with_orphan_tool_result() -> None:
    # A budget that lands mid-pair must not keep a tool result whose call was dropped.
    msgs = [_SYS]
    for i in range(10):
        msgs.extend(_pair(i))
    msgs.append(_USER)

    result = fit_chat_window(msgs, None, 400, None)
    non_system = [m for m in result.messages if m["role"] != "system"]
    assert non_system[0]["role"] != "tool"


def test_window_trims_orphan_tool_when_only_result_fits() -> None:
    # Budget fits the small tool result but not its huge originating call, so the
    # kept suffix would start with an orphan ``tool`` message and must be trimmed.
    msgs = [
        _SYS,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c0", "type": "function", "function": {"name": "s", "arguments": "z" * 3000}}
            ],
        },
        {"role": "tool", "tool_call_id": "c0", "content": "ok"},
        _USER,
    ]
    result = fit_chat_window(msgs, None, 40, None)
    roles = [m["role"] for m in result.messages]
    assert "tool" not in roles
    assert roles[-1] == "user"


def test_window_overflow_when_system_and_final_exceed_budget() -> None:
    msgs = [_SYS, {"role": "user", "content": "x" * 9000}]
    result = fit_chat_window(msgs, None, 50, None)
    assert result.fits is False
    # best-effort: still returns system + the final message for the error path
    assert result.messages[0] == _SYS
    assert result.messages[-1]["content"].startswith("x")


def test_window_system_only_respects_budget() -> None:
    assert fit_chat_window([_SYS], None, 10_000, None).fits is True
    assert fit_chat_window([_SYS], None, 1, None).fits is False


def test_window_budget_accounts_for_tools() -> None:
    tools = [
        {
            "type": "function",
            "function": {"name": "search", "parameters": {"x": "y" * 3000}},
        }
    ]
    # tools alone blow the budget => even the lone user turn cannot fit
    result = fit_chat_window([_USER], tools, 50, None)
    assert result.fits is False


def _chars_over_two(messages: list[dict]) -> int:
    """A stand-in engine count: a fixed 500-token tool preamble plus half a token per char."""
    return 500 + sum(len(m.get("content") or "") for m in messages) // 2


def _long_convo(turns: int) -> list[dict]:
    msgs: list[dict] = [_SYS]
    for _ in range(turns):
        msgs.append({"role": "user", "content": "x" * 280})
        msgs.append({"role": "assistant", "content": "y" * 280})
    msgs.append({"role": "user", "content": "q"})
    return msgs


# The estimate of _long_convo(4) is 842 tokens, just under a budget of 850.
_NEAR_BUDGET = 850


def test_window_measure_drops_turns_the_estimate_keeps() -> None:
    msgs = _long_convo(4)
    assert fit_chat_window(msgs, None, _NEAR_BUDGET, None).dropped == 0
    measured = _counted(msgs, _NEAR_BUDGET, _chars_over_two)
    assert measured.dropped > 0
    assert measured.fits is True
    assert measured.prompt_tokens == _chars_over_two(measured.messages)
    assert measured.prompt_tokens <= _NEAR_BUDGET
    assert measured.messages[0] == _SYS
    assert measured.messages[-1]["content"] == "q"


def test_window_measure_bisects_to_the_most_turns_the_count_fits() -> None:
    calls: list[int] = []

    def measure(messages: list[dict]) -> int:
        calls.append(len(messages))
        return 830 + 5 * len(messages)

    result = _counted(_long_convo(4), _NEAR_BUDGET, measure)
    assert result.fits is True
    assert len(result.messages) == 4
    assert calls == [10, 5, 3, 4]


def test_window_measure_is_called_once_far_under_the_budget() -> None:
    calls: list[int] = []

    def measure(messages: list[dict]) -> int:
        calls.append(len(messages))
        return 1

    result = _counted(_long_convo(4), 5_000, measure)
    assert calls == [10]
    assert result.dropped == 0
    assert result.prompt_tokens == 1


def test_window_measure_catches_a_fixed_preamble_the_estimate_leaves_just_under() -> None:
    def with_preamble(messages: list[dict]) -> int:
        return 300 + sum(_message_tokens(m) for m in messages)

    # The estimate (842) is 158 tokens under the budget (1000), 16 percent: under any
    # ratio gate. The preamble is 300, so the real prompt is over.
    budget = 1_000
    assert fit_chat_window(_long_convo(4), None, budget, None).dropped == 0
    result = _counted(_long_convo(4), budget, with_preamble)
    assert result.dropped > 0
    assert result.fits is True
    assert result.prompt_tokens == with_preamble(result.messages)
    assert result.prompt_tokens <= budget


def test_window_measure_is_called_once_near_the_budget() -> None:
    calls: list[int] = []

    def measure(messages: list[dict]) -> int:
        calls.append(len(messages))
        return 800

    result = _counted(_long_convo(4), _NEAR_BUDGET, measure)
    assert calls == [10]
    assert result.prompt_tokens == 800
    assert result.dropped == 0


def test_window_measure_fits_a_prompt_that_measures_exactly_the_budget() -> None:
    calls: list[int] = []

    def measure(messages: list[dict]) -> int:
        calls.append(len(messages))
        return _NEAR_BUDGET

    result = _counted(_long_convo(4), _NEAR_BUDGET, measure)
    assert calls == [10]
    assert result.dropped == 0
    assert result.fits is True


def _shrinking_measure(over: int, first_len: int = 10):
    """A measure that is *over* tokens past the budget for the full list and fits for less."""

    def measure(messages: list[dict]) -> int:
        return _NEAR_BUDGET + over if len(messages) == first_len else 800

    return measure


def test_window_measure_drops_a_turn_for_an_overshoot_of_one_token() -> None:
    result = _counted(_long_convo(4), _NEAR_BUDGET, _shrinking_measure(1))
    assert result.dropped == 1


@pytest.mark.parametrize("extra", [0, 1, 1_000])
def test_window_measure_drops_one_turn_when_the_count_fits_after_one_drop(extra: int) -> None:
    """The count decides how many turns drop, not the estimate of the overshoot."""
    first_turn_estimate = _message_tokens(_long_convo(4)[1])
    result = _counted(_long_convo(4), _NEAR_BUDGET, _shrinking_measure(first_turn_estimate + extra))
    assert result.dropped == 1


def test_window_system_only_fits_a_budget_equal_to_its_estimate() -> None:
    assert fit_chat_window([_SYS], None, _message_tokens(_SYS), None).fits is True


def test_window_keeps_a_turn_that_fills_the_budget_exactly() -> None:
    older = {"role": "user", "content": "x" * 30}
    budget = _message_tokens(_SYS) + _message_tokens(older) + _message_tokens(_USER)
    result = fit_chat_window([_SYS, older, _USER], None, budget, None)
    assert result.dropped == 0
    assert result.fits is True


def test_window_measure_keeps_the_last_call_with_its_result_and_reports_the_measured_size() -> None:
    msgs = [_SYS, *_pair(0), *_pair(1)]
    result = _counted(msgs, 270, lambda m: 2_000)
    assert result.fits is False
    assert result.messages == [_SYS, *_pair(1)]
    assert result.prompt_tokens == 2_000


def test_window_measure_unfixable_keeps_the_last_turn_and_reports_the_count() -> None:
    result = _counted(_long_convo(2), 20, _chars_over_two)
    assert result.fits is False
    assert result.messages[-1]["content"] == "q"
    assert result.prompt_tokens == _chars_over_two(result.messages)


def test_window_measure_not_called_without_a_conversation() -> None:
    def measure(messages: list[dict]) -> int:
        raise AssertionError("no conversation to measure")

    assert fit_chat_window([_SYS], None, 10_000, measure).fits is True


_NOTE = {"role": "system", "content": "n"}


def test_window_keeps_a_mid_conversation_system_message_in_place() -> None:
    msgs = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
        _NOTE,
        {"role": "user", "content": "q"},
    ]
    result = fit_chat_window(msgs, None, 10_000, None)
    assert result.messages == msgs
    assert result.dropped == 0


def test_window_drops_only_conversation_turns_around_a_mid_conversation_system_message() -> None:
    first, answer, last = (
        {"role": "user", "content": "x" * 300},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "q"},
    )
    result = fit_chat_window([_SYS, first, answer, _NOTE, last], None, 50, None)
    assert result.messages == [_SYS, answer, _NOTE, last]
    assert result.dropped == 1


def test_window_measures_the_messages_in_the_order_they_are_sent() -> None:
    msgs = [_SYS, {"role": "user", "content": "q"}, _NOTE, {"role": "user", "content": "q"}]
    seen: list[list[dict]] = []

    def measure(messages: list[dict]) -> int:
        seen.append(messages)
        return 0

    _counted(msgs, 10_000, measure)
    assert seen == [msgs]


def test_window_keeps_the_call_when_only_its_result_fits_and_reports_the_real_size() -> None:
    call, result_msg = _pair(0, arg_len=3000, result_len=2)
    question = {"role": "user", "content": "q"}
    msgs = [_SYS, {"role": "user", "content": "old"}, question, call, result_msg]
    result = fit_chat_window(msgs, None, 40, None)
    assert result.messages == [_SYS, question, call, result_msg]
    assert result.fits is False
    assert result.prompt_tokens == sum(_message_tokens(m, _CHARACTERS) for m in result.messages)
    assert result.prompt_tokens > 40
    assert result.dropped == 1


def test_window_counts_the_kept_question_once() -> None:
    reply = {"role": "assistant", "content": "r" * 90}
    question = {"role": "user", "content": "q" * 300}
    fits = [_SYS, reply, question, *_pair(0, arg_len=30, result_len=30)]
    old = {"role": "user", "content": "o" * 4000}
    budget = sum(_message_tokens(m, _BOUND) for m in fits)

    result = fit_chat_window([_SYS, old, *fits[1:]], None, budget, None)

    assert result.messages == fits
    assert result.dropped == 1


def test_window_keeps_a_lone_orphan_tool_result_when_no_call_exists() -> None:
    orphan = {"role": "tool", "tool_call_id": "c0", "content": "y" * 600}
    result = fit_chat_window([_SYS, orphan], None, 40, None)
    assert result.messages == [_SYS, orphan]
    assert result.fits is False
    assert result.prompt_tokens == _message_tokens(_SYS) + _message_tokens(orphan)


def test_window_keeps_a_lone_orphan_tool_result_the_client_sent_when_it_fits() -> None:
    # The client sent a result with no call; windowing dropped nothing, so it is sent as-is.
    orphan = {"role": "tool", "tool_call_id": "c0", "content": "ok"}
    result = fit_chat_window([_SYS, orphan], None, 10_000, None)
    assert result.messages == [_SYS, orphan]
    assert result.fits is True
    assert result.dropped == 0


def test_window_keeps_two_leading_orphan_tool_results_the_client_sent() -> None:
    # Only the newer result fits by estimate; with no call, the window reaches back to both.
    first, second = (
        {"role": "tool", "tool_call_id": "c0", "content": "y" * 600},
        {"role": "tool", "tool_call_id": "c1", "content": "z" * 600},
    )
    result = fit_chat_window([_SYS, first, second], None, 300, None)
    assert result.messages == [_SYS, first, second]
    assert result.dropped == 0
    assert result.fits is False
    assert result.prompt_tokens == sum(_message_tokens(m) for m in [_SYS, first, second])


def test_window_measure_drops_the_older_of_two_kept_turns_when_both_still_overshoot() -> None:
    msgs = _long_convo(1)  # system, user, assistant, the last user turn "q"
    calls: list[int] = []

    def measure(messages: list[dict]) -> int:
        calls.append(len(messages))
        return _NEAR_BUDGET + 1 if len(messages) >= 3 else 800

    result = _counted(msgs, _NEAR_BUDGET, measure)
    assert calls == [4, 2, 3]
    assert result.messages == [_SYS, msgs[-1]]
    assert result.fits is True
    assert result.prompt_tokens == 800
    assert result.dropped == 2


def test_window_system_only_reports_its_messages_size_and_no_drops() -> None:
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    result = fit_chat_window([_SYS, _NOTE], tools, 10_000, None)
    assert result == WindowResult(
        [_SYS, _NOTE],
        True,
        _message_tokens(_SYS) + _message_tokens(_NOTE) + _tools_tokens(tools),
        0,
    )


def _image_message(b64_chars: int) -> dict:
    url = "data:image/png;base64," + "A" * b64_chars
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": "abc"},
            {"type": "image_url", "image_url": {"url": url}},
        ],
    }


def test_an_image_part_costs_the_fixed_estimate_whatever_its_bytes() -> None:
    small = _message_tokens(_image_message(10))
    big = _message_tokens(_image_message(3_000_000))
    assert small == big
    assert (
        big
        == CHAT_MESSAGE_OVERHEAD_TOKENS
        + estimate_tokens(json.dumps({"type": "text", "text": "abc"}))
        + IMAGE_TOKEN_ESTIMATE
    )


def test_a_turn_holding_a_large_image_fits_a_small_budget() -> None:
    result = fit_chat_window([_SYS, _image_message(3_000_000)], None, 8000, None)
    assert result.fits is True


def test_a_list_content_without_an_image_counts_as_one_json_text() -> None:
    content = [{"type": "text", "text": "abc"}, {"type": "text", "text": "def"}]
    assert _message_tokens({"role": "user", "content": content}) == (
        CHAT_MESSAGE_OVERHEAD_TOKENS + estimate_tokens(json.dumps(content))
    )


def test_a_message_costs_its_overhead_beside_its_content_and_tool_calls() -> None:
    calls = [{"id": "c", "function": {"name": "f", "arguments": "{}"}}]
    message = {"role": "assistant", "content": "hello there", "tool_calls": calls}
    expected = (
        CHAT_MESSAGE_OVERHEAD_TOKENS
        + estimate_tokens("hello there")
        + estimate_tokens(json.dumps(calls))
    )
    assert _message_tokens(message) == expected


def test_an_image_costs_tokens_and_overflows_a_budget_below_the_estimate() -> None:
    assert IMAGE_TOKEN_ESTIMATE > 0
    result = fit_chat_window([_SYS, _image_message(10)], None, IMAGE_TOKEN_ESTIMATE - 1, None)
    assert result.fits is False


def test_a_japanese_history_is_windowed_by_its_utf8_bytes() -> None:
    turn = "東京の人口は約千四百万人で、日本の首都として政治と経済の中心になっています。" * 3
    messages = [_SYS] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": turn} for i in range(16)
    ]
    budget = 1500
    result = fit_chat_window(messages, None, budget, None)
    spent = sum(
        len(m["content"].encode("utf-8")) + CHAT_MESSAGE_OVERHEAD_TOKENS for m in result.messages
    )
    assert 1 < len(result.messages) < len(messages)
    assert spent <= budget


def _refusing_count(messages: list[dict]) -> int:
    raise AssertionError("the engine must not be asked")


_CJK_TURN = "東京の人口は約千四百万人で、日本の首都です。" * 4
_TOOL = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
_LONG_ASK = [_SYS, {"role": "user", "content": "x" * 3000}]


def _cjk_convo(turns: int) -> list[dict]:
    msgs: list[dict] = [_SYS]
    for i in range(turns):
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": _CJK_TURN})
    msgs.append({"role": "user", "content": "q"})
    return msgs


def _chars(messages: list[dict]) -> int:
    return sum(_message_tokens(m, _CHARACTERS) for m in messages)


def _character_fit(messages: list[dict], budget: int) -> list[dict]:
    window = _Window(messages, None)
    return window.kept(window.newest_fit(budget, _CHARACTERS))


def test_a_floor_over_by_characters_is_refused_before_the_engine_is_asked() -> None:
    result = fit_chat_window(_LONG_ASK, None, 500, _refusing_count)
    assert (result.fits, result.prompt_tokens) == (False, _chars(_LONG_ASK))


def test_a_floor_over_by_characters_is_refused_with_no_engine_count() -> None:
    result = fit_chat_window(_LONG_ASK, None, 500, None)
    assert (result.fits, result.prompt_tokens) == (False, _chars(_LONG_ASK))


def test_a_tool_chat_on_a_count_engine_is_counted_before_any_refusal() -> None:
    seen: list[int] = []

    def count(messages: list[dict]) -> int:
        seen.append(len(messages))
        return 4000

    result = fit_chat_window(_LONG_ASK, _TOOL, 500, count)
    assert seen == [2]
    assert (result.fits, result.prompt_tokens) == (False, 4000)


def test_a_tool_chat_the_count_fits_is_sent_whole_though_its_characters_do_not() -> None:
    result = fit_chat_window(_LONG_ASK, _TOOL, 500, lambda m: 400)
    assert (result.fits, result.messages, result.prompt_tokens) == (True, _LONG_ASK, 400)


def test_a_count_engine_sends_a_prompt_the_bound_fits_uncounted() -> None:
    msgs = _cjk_convo(4)
    result = fit_chat_window(msgs, None, 10_000, _refusing_count)
    assert (result.fits, result.dropped, result.messages) == (True, 0, msgs)


def test_a_count_engine_keeps_the_cjk_turns_its_count_fits_past_the_bound() -> None:
    msgs = _cjk_convo(8)
    budget = _chars(msgs) + 1
    by_bound = fit_chat_window(msgs, None, budget, None)
    result = fit_chat_window(msgs, None, budget, lambda m: 10)
    assert by_bound.dropped > 0
    assert (result.fits, result.dropped, result.prompt_tokens) == (True, 0, 10)


def test_a_count_engine_never_keeps_more_than_the_character_fit() -> None:
    msgs = _cjk_convo(8)
    budget = _chars(msgs) - 1
    seen: list[int] = []

    def count(messages: list[dict]) -> int:
        seen.append(len(messages))
        return 10

    result = fit_chat_window(msgs, None, budget, count)
    assert result.messages == _character_fit(msgs, budget)
    assert result.dropped > 0
    assert seen == [len(result.messages)]


def test_a_count_engine_refuses_a_floor_its_count_puts_over() -> None:
    msgs = _cjk_convo(2)
    floor = [_SYS, msgs[-1]]
    result = fit_chat_window(msgs, None, _chars(floor) + 1, lambda m: 9_999)
    assert (result.fits, result.prompt_tokens, result.messages) == (False, 9_999, floor)


def test_a_no_count_engine_holds_the_window_by_the_bound() -> None:
    msgs = _cjk_convo(8)
    budget = _chars(msgs) + 1
    result = fit_chat_window(msgs, None, budget, None)
    assert (result.fits, result.dropped > 0) == (True, True)
    assert result.prompt_tokens == sum(_message_tokens(m) for m in result.messages)
    assert result.prompt_tokens <= budget


def test_a_no_count_engine_refuses_a_floor_only_the_bound_puts_over() -> None:
    msgs = [_SYS, {"role": "user", "content": _CJK_TURN}]
    result = fit_chat_window(msgs, None, _chars(msgs), None)
    assert result.fits is False
    assert result.prompt_tokens == sum(_message_tokens(m) for m in msgs)


def test_a_count_engine_with_only_system_messages_is_not_counted() -> None:
    result = fit_chat_window([_SYS, _NOTE], None, 10_000, _refusing_count)
    assert (result.fits, result.messages) == (True, [_SYS, _NOTE])


def test_accented_latin_history_on_a_count_engine_equals_the_character_fit() -> None:
    msgs: list[dict] = [_SYS]
    for i in range(12):
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": "Gemüse " * 40})
    msgs.append({"role": "user", "content": "q"})
    budget = _chars(msgs) // 2
    counted = fit_chat_window(msgs, None, budget, lambda m: 1)
    assert counted.messages == _character_fit(msgs, budget)
    assert counted.messages == fit_chat_window(msgs, None, budget, None).messages


_DENSE_BUDGET = 2944
_DENSE_TURNS = 61
_DENSE_SYSTEM = {"role": "system", "content": "Answer the question from the conversation."}
_HEX_DIGITS = "0123456789abcdef"
_CODE_PIECES = ["if(x[i]!=y){", "}else{", "a+=b*c;", "fn(&mut v);", "x->y.z()", "0x1f,0x2e,"]
# Tokens per character under the stub count; the character estimate reads one per three.
_DENSE_RATES = {"hex": 0.75, "code": 0.5}
# One count of the character fit, then a bisection over at most 61 starts.
_DENSE_MOST_COUNTS = 1 + math.ceil(math.log2(_DENSE_TURNS)) + 1


def _dense_text(kind: str, rng: random.Random) -> str:
    if kind == "hex":
        return "".join(rng.choice(_HEX_DIGITS) for _ in range(rng.randint(40, 400)))
    return " ".join(rng.choice(_CODE_PIECES) for _ in range(rng.randint(8, 60)))


def _dense_turns(kind: str, seed: int) -> list[dict[str, str]]:
    rng = random.Random(f"{kind}:{seed}")
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": _dense_text(kind, rng)}
        for i in range(_DENSE_TURNS)
    ]


def _dense_count(kept: list[dict[str, str]], rate: float) -> int:
    return sum(math.ceil(len(m["content"]) * rate) + 8 for m in kept)


def _most_dense_turns(turns: list[dict[str, str]], rate: float) -> int:
    """The most newest turns whose count, with the system message, fits the budget."""
    return max(
        n
        for n in range(1, len(turns) + 1)
        if _dense_count([_DENSE_SYSTEM, *turns[-n:]], rate) <= _DENSE_BUDGET
    )


@pytest.mark.parametrize("kind", ["hex", "code"])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_a_dense_latin_history_keeps_every_turn_the_count_fits(kind: str, seed: int) -> None:
    rate = _DENSE_RATES[kind]
    turns = _dense_turns(kind, seed)
    result = fit_chat_window(
        [_DENSE_SYSTEM, *turns], None, _DENSE_BUDGET, lambda kept: _dense_count(kept, rate)
    )
    most = _most_dense_turns(turns, rate)
    assert result.fits
    assert result.messages == [_DENSE_SYSTEM, *turns[-most:]]
    assert result.prompt_tokens == _dense_count(result.messages, rate)


@pytest.mark.parametrize("kind", ["hex", "code"])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_the_count_search_of_a_dense_history_asks_about_log2_counts(kind: str, seed: int) -> None:
    rate = _DENSE_RATES[kind]
    asked: list[int] = []

    def count(kept: list[dict[str, str]]) -> int:
        asked.append(len(kept))
        return _dense_count(kept, rate)

    fit_chat_window([_DENSE_SYSTEM, *_dense_turns(kind, seed)], None, _DENSE_BUDGET, count)
    assert 1 <= len(asked) <= _DENSE_MOST_COUNTS


@pytest.mark.parametrize("seed", range(40))
def test_whole_starts_are_the_starts_that_keep_whole_tool_units(seed: int) -> None:
    rng = random.Random(seed)
    roles = [rng.choice(["user", "assistant", "tool", "tool"]) for _ in range(rng.randint(1, 14))]
    window = _Window([{"role": role, "content": "x"} for role in roles], None)
    expected = {_first_whole_unit(window.convo, s) for s in range(window.last + 1)}
    assert expected
    assert window.whole_starts() == sorted(expected)


def test_the_count_search_never_keeps_a_suffix_that_opens_with_a_tool_result() -> None:
    call, first_result = _pair(1, arg_len=1, result_len=1)
    second_result = {**first_result, "content": "z"}
    reply = {"role": "assistant", "content": "a"}
    msgs = [_SYS, {"role": "user", "content": "u"}, call, first_result, second_result, reply, _USER]
    # 100 tokens a message: the latest start under 450 is the second result, an orphan.
    result = fit_chat_window(msgs, _TOOL, 450, lambda kept: 100 * len(kept))
    assert (result.fits, result.messages, result.dropped) == (True, [_SYS, reply, _USER], 4)


def _packed_count(chars_per_token: int, preamble: int) -> ChatCount:
    """A stand-in engine count: a fixed tool preamble plus one token per *chars_per_token* chars."""

    def count(messages: list[dict]) -> int:
        total = preamble
        for message in messages:
            text = (message.get("content") or "") + json.dumps(message.get("tool_calls") or [])
            total += 4 + -(-len(text) // chars_per_token)
        return total

    return count


def _history(lengths: list[int]) -> list[dict]:
    """A system message, one user or assistant turn per length, and a final user turn."""
    roles = ("user", "assistant")
    turns = [{"role": roles[i % 2], "content": "ab12" * (n // 4)} for i, n in enumerate(lengths)]
    return [_SYS, *turns, {"role": "user", "content": "q"}]


def _turns_that_fit(msgs: list[dict], budget: int, count: ChatCount) -> int:
    """Conversation messages in the longest whole suffix whose counted prompt fits the budget."""
    convo = [m for m in msgs if m["role"] != "system"]
    return max(
        len(convo) - start
        for start in range(len(convo))
        if convo[start]["role"] != "tool" and count([_SYS, *convo[start:]]) <= budget
    )


def _kept_turns(msgs: list[dict], result: WindowResult) -> int:
    return len(msgs) - 1 - result.dropped


_PACKED_HISTORIES = {
    "hex": ([240] * 30, 6, 300, 1500),
    "code": ([60, 180, 420] * 10, 5, 300, 1500),
}


@pytest.mark.parametrize("name", sorted(_PACKED_HISTORIES))
def test_a_tool_chat_keeps_every_turn_the_count_fits_past_the_character_fit(name: str) -> None:
    lengths, chars_per_token, preamble, budget = _PACKED_HISTORIES[name]
    msgs = _history(lengths)
    count = _packed_count(chars_per_token, preamble)
    fit = _turns_that_fit(msgs, budget, count)
    assert _kept_turns(msgs, fit_chat_window(msgs, _TOOL, budget, None)) < fit

    result = fit_chat_window(msgs, _TOOL, budget, count)

    assert _kept_turns(msgs, result) == fit
    assert result.fits is True
    assert result.prompt_tokens == count(result.messages)
    assert result.prompt_tokens <= budget
    assert result.messages[0] == _SYS
    assert result.messages[-1]["content"] == "q"


def test_a_plain_chat_with_the_same_history_keeps_the_character_fit() -> None:
    lengths, chars_per_token, preamble, budget = _PACKED_HISTORIES["hex"]
    msgs = _history(lengths)
    count = _packed_count(chars_per_token, preamble)
    assert _kept_turns(msgs, _counted(msgs, budget, count)) < _turns_that_fit(msgs, budget, count)

    result = fit_chat_window(msgs, None, budget, count)

    assert result.messages == _character_fit(msgs, budget)


def test_a_tool_chat_grows_the_kept_turns_in_a_logarithmic_number_of_counts() -> None:
    lengths, chars_per_token, preamble, budget = _PACKED_HISTORIES["hex"]
    msgs = _history(lengths)
    packed = _packed_count(chars_per_token, preamble)
    calls: list[int] = []

    def count(messages: list[dict]) -> int:
        calls.append(len(messages))
        return packed(messages)

    fit_chat_window(msgs, _TOOL, budget, count)

    assert 1 < len(calls) <= 1 + math.ceil(math.log2(len(msgs)))


def test_a_tool_chat_grows_over_tool_pairs_without_orphaning_a_result() -> None:
    msgs = [_SYS, *[m for i in range(14) for m in _pair(i, 120, 300)], _USER]
    count = _packed_count(6, 300)
    budget = 1500
    fit = _turns_that_fit(msgs, budget, count)
    assert _kept_turns(msgs, fit_chat_window(msgs, _TOOL, budget, None)) < fit

    result = fit_chat_window(msgs, _TOOL, budget, count)

    assert _kept_turns(msgs, result) == fit
    assert result.messages[1]["role"] != "tool"
    assert result.prompt_tokens == count(result.messages)
    assert result.prompt_tokens <= budget


def test_a_tool_chat_does_not_grow_past_a_turn_that_overflows() -> None:
    msgs = _history([240] * 30)
    count = _packed_count(6, 300)
    fit = _turns_that_fit(msgs, 1500, count)
    exact = count([_SYS, *msgs[-fit:]])

    at_the_edge = fit_chat_window(msgs, _TOOL, exact, count)
    one_short = fit_chat_window(msgs, _TOOL, exact - 1, count)

    assert _kept_turns(msgs, at_the_edge) == fit
    assert _kept_turns(msgs, one_short) == fit - 1


def test_a_tool_chat_keeps_turn_zero_when_the_whole_history_fits() -> None:
    msgs = _history([240] * 12)
    count = _packed_count(6, 300)
    budget = count(msgs)
    assert _kept_turns(msgs, fit_chat_window(msgs, _TOOL, budget, None)) < len(msgs) - 1

    result = fit_chat_window(msgs, _TOOL, budget, count)

    assert result.dropped == 0
    assert result.messages == msgs


def _result_run(i: int, results: int, result_len: int) -> list[dict]:
    """One assistant call followed by *results* tool results."""
    call = _pair(i, 20, result_len)[0]
    tool = {"role": "tool", "tool_call_id": f"c{i}", "content": "r9f" * result_len}
    return [call, *[tool] * results]


@pytest.mark.parametrize("results", [2, 5])
def test_a_tool_chat_finds_the_longest_fit_across_runs_of_tool_results(results: int) -> None:
    convo = [m for i in range(8) for m in _result_run(i, results, 40 + 12 * i)]
    msgs = [_SYS, *convo, _USER]
    count = _packed_count(6, 300)
    budgets = range(count([_SYS, _USER]), count(msgs) + 1)
    assert len(budgets) > 0

    for budget in budgets:
        result = fit_chat_window(msgs, _TOOL, budget, count)

        assert _kept_turns(msgs, result) == _turns_that_fit(msgs, budget, count), budget
        assert result.messages[1]["role"] != "tool"


def _equal_turns(count: int) -> list[dict]:
    """A system message, *count* turns of one size and the final question."""
    roles = ("user", "assistant")
    past = [{"role": roles[i % 2], "content": f"{i:03d}" + "x" * 300} for i in range(count)]
    return [_SYS, *past, _USER]


def test_the_estimated_count_is_the_character_estimate_with_the_tools() -> None:
    msgs = _equal_turns(4)
    plain = estimated_count(None)(msgs)
    assert plain == sum(_message_tokens(m) for m in msgs)
    assert estimated_count(_TOOL)(msgs) == plain + _tools_tokens(_TOOL)


@pytest.mark.parametrize(
    ("tokens_per_estimate", "divisor"), [(3, 6), (None, 2)], ids=["counted", "no-count"]
)
def test_a_refused_prompt_is_cut_in_proportion(
    tokens_per_estimate: int | None, divisor: int
) -> None:
    msgs = _equal_turns(20)
    size = estimated_count(None)(msgs)
    refused = size * tokens_per_estimate if tokens_per_estimate else None
    target = size // divisor

    kept = shorter_window(msgs, None, size // 2, refused)

    assert kept is not None
    assert (kept[0], kept[-1]) == (_SYS, _USER)
    turn = _message_tokens(msgs[1])
    assert target - turn < estimated_count(None)(kept) <= target


@pytest.mark.parametrize("refused", [1_000_001, 1_000_000, 500_000])
def test_a_cut_drops_at_least_one_turn(refused: int) -> None:
    msgs = _equal_turns(6)
    assert shorter_window(msgs, None, 1_000_000, refused) == [_SYS, *msgs[2:]]


@pytest.mark.parametrize("refused", [None, 5000])
def test_no_budget_leaves_the_system_message_and_the_newest_turn(refused: int | None) -> None:
    assert shorter_window(_equal_turns(6), None, 0, refused) == [_SYS, _USER]


def test_a_cut_never_starts_with_a_tool_result() -> None:
    msgs = [_SYS, *[m for i in range(6) for m in _pair(i)], _USER]
    size = estimated_count(_TOOL)(msgs)
    kept = shorter_window(msgs, _TOOL, size // 2, size)
    assert kept is not None
    assert 2 < len(kept) < len(msgs)
    assert kept[1]["role"] == "assistant"


def test_the_smallest_prompt_has_nothing_to_drop() -> None:
    assert shorter_window([_SYS, _USER], None, 0, 5000) is None
