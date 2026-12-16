"""Tests for fleet chat-context windowing."""

from __future__ import annotations

import json
import math
from collections.abc import Callable

import pytest

from lilbee.providers.base import CHAT_MESSAGE_OVERHEAD_TOKENS, IMAGE_TOKEN_ESTIMATE
from lilbee.providers.fleet.windowing import (
    WindowResult,
    _message_tokens,
    _tools_tokens,
    estimate_tokens,
    window_messages,
)

_SYS = {"role": "system", "content": "you are a helpful assistant"}
_USER = {"role": "user", "content": "final question"}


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


def test_estimate_tokens_rounds_up() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 2  # ceil(4/3)


def test_message_tokens_counts_content_and_tool_calls() -> None:
    plain = _message_tokens({"role": "user", "content": "abcdef"})
    with_calls = _message_tokens(_pair(0)[0])
    assert plain > 0
    assert with_calls > plain  # tool-call JSON adds tokens


def test_message_tokens_handles_non_string_content() -> None:
    # vision multipart content (a list) is counted via its JSON, not skipped
    tokens = _message_tokens({"role": "user", "content": [{"type": "text", "text": "hello"}]})
    assert tokens > 0


def test_tools_tokens_zero_when_absent() -> None:
    assert _tools_tokens(None) == 0
    assert _tools_tokens([]) == 0


def test_tools_tokens_counts_schema() -> None:
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    assert _tools_tokens(tools) > 0


def test_window_keeps_everything_when_it_fits() -> None:
    msgs = [_SYS, _USER]
    result = window_messages(msgs, None, budget=10_000)
    assert result.fits is True
    assert result.dropped == 0
    assert result.messages == msgs


def test_window_drops_oldest_turns_keeps_system_and_final() -> None:
    msgs = [_SYS]
    for i in range(20):
        msgs.extend(_pair(i))
    msgs.append(_USER)

    result = window_messages(msgs, None, budget=300)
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

    result = window_messages(msgs, None, budget=400)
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
    result = window_messages(msgs, None, budget=40)
    roles = [m["role"] for m in result.messages]
    assert "tool" not in roles
    assert roles[-1] == "user"


def test_window_overflow_when_system_and_final_exceed_budget() -> None:
    msgs = [_SYS, {"role": "user", "content": "x" * 9000}]
    result = window_messages(msgs, None, budget=50)
    assert result.fits is False
    # best-effort: still returns system + the final message for the error path
    assert result.messages[0] == _SYS
    assert result.messages[-1]["content"].startswith("x")


def test_window_system_only_respects_budget() -> None:
    assert window_messages([_SYS], None, budget=10_000).fits is True
    assert window_messages([_SYS], None, budget=1).fits is False


def test_window_budget_accounts_for_tools() -> None:
    tools = [
        {
            "type": "function",
            "function": {"name": "search", "parameters": {"x": "y" * 3000}},
        }
    ]
    # tools alone blow the budget => even the lone user turn cannot fit
    result = window_messages([_USER], tools, budget=50)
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
    assert window_messages(msgs, None, budget=_NEAR_BUDGET).dropped == 0
    measured = window_messages(msgs, None, budget=_NEAR_BUDGET, measure=_chars_over_two)
    assert measured.dropped > 0
    assert measured.fits is True
    assert measured.prompt_tokens == _chars_over_two(measured.messages)
    assert measured.prompt_tokens <= _NEAR_BUDGET
    assert measured.messages[0] == _SYS
    assert measured.messages[-1]["content"] == "q"


def test_window_measure_measures_again_after_each_drop() -> None:
    calls: list[int] = []

    def measure(messages: list[dict]) -> int:
        calls.append(len(messages))
        return 830 + 5 * len(messages)

    result = window_messages(_long_convo(4), None, budget=_NEAR_BUDGET, measure=measure)
    assert result.fits is True
    assert calls == [10, 9, 8, 7, 6, 5, 4]
    assert len(calls) <= len(_long_convo(4))


def test_window_measure_is_called_once_far_under_the_budget() -> None:
    calls: list[int] = []

    def measure(messages: list[dict]) -> int:
        calls.append(len(messages))
        return 1

    result = window_messages(_long_convo(4), None, budget=5_000, measure=measure)
    assert calls == [10]
    assert result.dropped == 0
    assert result.prompt_tokens == 1


def test_window_measure_catches_a_fixed_preamble_the_estimate_leaves_just_under() -> None:
    def with_preamble(messages: list[dict]) -> int:
        return 300 + sum(_message_tokens(m) for m in messages)

    # The estimate (842) is 158 tokens under the budget (1000), 16 percent: under any
    # ratio gate. The preamble is 300, so the real prompt is over.
    budget = 1_000
    assert window_messages(_long_convo(4), None, budget=budget).dropped == 0
    result = window_messages(_long_convo(4), None, budget=budget, measure=with_preamble)
    assert result.dropped > 0
    assert result.fits is True
    assert result.prompt_tokens == with_preamble(result.messages)
    assert result.prompt_tokens <= budget


def test_window_measure_is_called_once_near_the_budget() -> None:
    calls: list[int] = []

    def measure(messages: list[dict]) -> int:
        calls.append(len(messages))
        return 800

    result = window_messages(_long_convo(4), None, budget=_NEAR_BUDGET, measure=measure)
    assert calls == [10]
    assert result.prompt_tokens == 800
    assert result.dropped == 0


def test_window_measure_fits_a_prompt_that_measures_exactly_the_budget() -> None:
    calls: list[int] = []

    def measure(messages: list[dict]) -> int:
        calls.append(len(messages))
        return _NEAR_BUDGET

    result = window_messages(_long_convo(4), None, budget=_NEAR_BUDGET, measure=measure)
    assert calls == [10]
    assert result.dropped == 0
    assert result.fits is True


def _shrinking_measure(over: int, first_len: int = 10):
    """A measure that is *over* tokens past the budget for the full list and fits for less."""

    def measure(messages: list[dict]) -> int:
        return _NEAR_BUDGET + over if len(messages) == first_len else 800

    return measure


def test_window_measure_drops_a_turn_for_an_overshoot_of_one_token() -> None:
    result = window_messages(
        _long_convo(4), None, budget=_NEAR_BUDGET, measure=_shrinking_measure(1)
    )
    assert result.dropped == 1


def test_window_measure_stops_dropping_when_the_estimate_equals_the_overshoot() -> None:
    first_turn_estimate = _message_tokens(_long_convo(4)[1])
    result = window_messages(
        _long_convo(4),
        None,
        budget=_NEAR_BUDGET,
        measure=_shrinking_measure(first_turn_estimate),
    )
    assert result.dropped == 1


def test_window_measure_adds_up_the_estimates_of_the_dropped_turns() -> None:
    first_turn_estimate = _message_tokens(_long_convo(4)[1])
    result = window_messages(
        _long_convo(4),
        None,
        budget=_NEAR_BUDGET,
        measure=_shrinking_measure(first_turn_estimate + 1),
    )
    assert result.dropped == 2


def test_window_system_only_fits_a_budget_equal_to_its_estimate() -> None:
    assert window_messages([_SYS], None, budget=_message_tokens(_SYS)).fits is True


def test_window_keeps_a_turn_that_fills_the_budget_exactly() -> None:
    older = {"role": "user", "content": "x" * 30}
    budget = _message_tokens(_SYS) + _message_tokens(older) + _message_tokens(_USER)
    result = window_messages([_SYS, older, _USER], None, budget=budget)
    assert result.dropped == 0
    assert result.fits is True


def test_window_measure_keeps_the_last_call_with_its_result_and_reports_the_measured_size() -> None:
    msgs = [_SYS, *_pair(0), *_pair(1)]
    result = window_messages(msgs, None, budget=270, measure=lambda m: 2_000)
    assert result.fits is False
    assert result.messages == [_SYS, *_pair(1)]
    assert result.prompt_tokens == 2_000


def test_window_measure_unfixable_keeps_the_last_turn_and_reports_the_count() -> None:
    result = window_messages(_long_convo(2), None, budget=20, measure=_chars_over_two)
    assert result.fits is False
    assert result.messages[-1]["content"] == "q"
    assert result.prompt_tokens == _chars_over_two(result.messages)


def test_window_measure_not_called_without_a_conversation() -> None:
    def measure(messages: list[dict]) -> int:
        raise AssertionError("no conversation to measure")

    assert window_messages([_SYS], None, budget=10_000, measure=measure).fits is True


_NOTE = {"role": "system", "content": "n"}


def test_window_keeps_a_mid_conversation_system_message_in_place() -> None:
    msgs = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
        _NOTE,
        {"role": "user", "content": "q"},
    ]
    result = window_messages(msgs, None, budget=10_000)
    assert result.messages == msgs
    assert result.dropped == 0


def test_window_drops_only_conversation_turns_around_a_mid_conversation_system_message() -> None:
    first, answer, last = (
        {"role": "user", "content": "x" * 300},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "q"},
    )
    result = window_messages([_SYS, first, answer, _NOTE, last], None, budget=50)
    assert result.messages == [_SYS, answer, _NOTE, last]
    assert result.dropped == 1


def test_window_measures_the_messages_in_the_order_they_are_sent() -> None:
    msgs = [_SYS, {"role": "user", "content": "q"}, _NOTE, {"role": "user", "content": "q"}]
    seen: list[list[dict]] = []

    def measure(messages: list[dict]) -> int:
        seen.append(messages)
        return 0

    window_messages(msgs, None, budget=10_000, measure=measure)
    assert seen == [msgs]


def test_window_keeps_the_call_when_only_its_result_fits_and_reports_the_real_size() -> None:
    call, result_msg = _pair(0, arg_len=3000, result_len=2)
    msgs = [_SYS, {"role": "user", "content": "q"}, call, result_msg]
    result = window_messages(msgs, None, budget=40)
    assert result.messages == [_SYS, call, result_msg]
    assert result.fits is False
    assert result.prompt_tokens == sum(_message_tokens(m) for m in result.messages)
    assert result.prompt_tokens > 40
    assert result.dropped == 1


def test_window_keeps_a_lone_orphan_tool_result_when_no_call_exists() -> None:
    orphan = {"role": "tool", "tool_call_id": "c0", "content": "y" * 600}
    result = window_messages([_SYS, orphan], None, budget=40)
    assert result.messages == [_SYS, orphan]
    assert result.fits is False
    assert result.prompt_tokens == _message_tokens(_SYS) + _message_tokens(orphan)


def test_window_keeps_a_lone_orphan_tool_result_the_client_sent_when_it_fits() -> None:
    # The client sent a result with no call; windowing dropped nothing, so it is sent as-is.
    orphan = {"role": "tool", "tool_call_id": "c0", "content": "ok"}
    result = window_messages([_SYS, orphan], None, budget=10_000)
    assert result.messages == [_SYS, orphan]
    assert result.fits is True
    assert result.dropped == 0


def test_window_keeps_two_leading_orphan_tool_results_the_client_sent() -> None:
    # Only the newer result fits by estimate; with no call, the window reaches back to both.
    first, second = (
        {"role": "tool", "tool_call_id": "c0", "content": "y" * 600},
        {"role": "tool", "tool_call_id": "c1", "content": "z" * 600},
    )
    result = window_messages([_SYS, first, second], None, budget=300)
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

    result = window_messages(msgs, None, budget=_NEAR_BUDGET, measure=measure)
    assert calls == [4, 3, 2]
    assert result.messages == [_SYS, msgs[-1]]
    assert result.fits is True
    assert result.prompt_tokens == 800
    assert result.dropped == 2


def test_window_system_only_reports_its_messages_size_and_no_drops() -> None:
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    result = window_messages([_SYS, _NOTE], tools, budget=10_000)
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
    result = window_messages([_SYS, _image_message(3_000_000)], None, 8000)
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
    result = window_messages([_SYS, _image_message(10)], None, IMAGE_TOKEN_ESTIMATE - 1)
    assert result.fits is False


def _packed_count(chars_per_token: int, preamble: int) -> Callable[[list[dict]], int]:
    """A stand-in engine count: a fixed tool preamble plus one token per *chars_per_token* chars."""

    def measure(messages: list[dict]) -> int:
        total = preamble
        for message in messages:
            text = (message.get("content") or "") + json.dumps(message.get("tool_calls") or [])
            total += 4 + -(-len(text) // chars_per_token)
        return total

    return measure


def _history(lengths: list[int]) -> list[dict]:
    """A system message, one user or assistant turn per length, and a final user turn."""
    roles = ("user", "assistant")
    turns = [{"role": roles[i % 2], "content": "ab12" * (n // 4)} for i, n in enumerate(lengths)]
    return [_SYS, *turns, {"role": "user", "content": "q"}]


def _turns_that_fit(msgs: list[dict], budget: int, measure: Callable[[list[dict]], int]) -> int:
    """Conversation messages in the longest valid suffix whose measured prompt fits the budget."""
    convo = [m for m in msgs if m["role"] != "system"]
    return max(
        len(convo) - start
        for start in range(len(convo))
        if convo[start]["role"] != "tool" and measure([_SYS, *convo[start:]]) <= budget
    )


def _kept_turns(msgs: list[dict], result: WindowResult) -> int:
    return len(msgs) - 1 - result.dropped


_DENSE_HISTORIES = {
    "hex": ([240] * 30, 6, 300, 1500),
    "code": ([60, 180, 420] * 10, 5, 300, 1500),
}


@pytest.mark.parametrize("name", sorted(_DENSE_HISTORIES))
def test_window_measure_keeps_every_turn_that_fits_a_dense_history(name: str) -> None:
    lengths, chars_per_token, preamble, budget = _DENSE_HISTORIES[name]
    msgs = _history(lengths)
    measure = _packed_count(chars_per_token, preamble)
    fit = _turns_that_fit(msgs, budget, measure)
    assert _kept_turns(msgs, window_messages(msgs, None, budget)) < fit

    result = window_messages(msgs, None, budget, measure=measure)

    assert _kept_turns(msgs, result) == fit
    assert result.fits is True
    assert result.prompt_tokens == measure(result.messages)
    assert result.prompt_tokens <= budget
    assert result.messages[0] == _SYS
    assert result.messages[-1]["content"] == "q"


def test_window_measure_grows_the_kept_turns_in_a_logarithmic_number_of_measures() -> None:
    lengths, chars_per_token, preamble, budget = _DENSE_HISTORIES["hex"]
    msgs = _history(lengths)
    counted = _packed_count(chars_per_token, preamble)
    calls: list[int] = []

    def measure(messages: list[dict]) -> int:
        calls.append(len(messages))
        return counted(messages)

    window_messages(msgs, None, budget, measure=measure)

    assert 1 < len(calls) <= 1 + math.ceil(math.log2(len(msgs)))


def test_window_measure_grows_over_tool_pairs_without_orphaning_a_result() -> None:
    msgs = [_SYS, *[m for i in range(14) for m in _pair(i, 120, 300)], _USER]
    measure = _packed_count(6, 300)
    budget = 1500
    fit = _turns_that_fit(msgs, budget, measure)
    assert _kept_turns(msgs, window_messages(msgs, None, budget)) < fit

    result = window_messages(msgs, None, budget, measure=measure)

    assert _kept_turns(msgs, result) == fit
    assert result.messages[1]["role"] != "tool"
    assert result.prompt_tokens == measure(result.messages)
    assert result.prompt_tokens <= budget


def test_window_measure_does_not_grow_past_a_turn_that_overflows() -> None:
    msgs = _history([240] * 30)
    measure = _packed_count(6, 300)
    fit = _turns_that_fit(msgs, 1500, measure)
    exact = measure([_SYS, *msgs[-fit:]])

    at_the_edge = window_messages(msgs, None, exact, measure=measure)
    one_short = window_messages(msgs, None, exact - 1, measure=measure)

    assert _kept_turns(msgs, at_the_edge) == fit
    assert _kept_turns(msgs, one_short) == fit - 1


def _result_run(i: int, results: int, result_len: int) -> list[dict]:
    """One assistant call followed by *results* tool results."""
    call = _pair(i, 20, result_len)[0]
    tool = {"role": "tool", "tool_call_id": f"c{i}", "content": "r9f" * result_len}
    return [call, *[tool] * results]


def test_window_measure_keeps_turn_zero_when_the_whole_history_fits() -> None:
    msgs = _history([240] * 12)
    measure = _packed_count(6, 300)
    budget = measure(msgs)
    assert _kept_turns(msgs, window_messages(msgs, None, budget)) < len(msgs) - 1

    result = window_messages(msgs, None, budget, measure=measure)

    assert result.dropped == 0
    assert result.messages == msgs


@pytest.mark.parametrize("results", [2, 5])
def test_window_measure_finds_the_longest_fit_across_runs_of_tool_results(results: int) -> None:
    convo = [m for i in range(8) for m in _result_run(i, results, 40 + 12 * i)]
    msgs = [_SYS, *convo, _USER]
    measure = _packed_count(6, 300)
    budgets = range(measure([_SYS, _USER]), measure(msgs) + 1)
    assert len(budgets) > 0

    for budget in budgets:
        result = window_messages(msgs, None, budget, measure=measure)

        assert _kept_turns(msgs, result) == _turns_that_fit(msgs, budget, measure), budget
        assert result.messages[1]["role"] != "tool"
