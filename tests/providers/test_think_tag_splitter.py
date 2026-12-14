"""The one place ``<think>`` tags are parsed: the splitter at the engine boundary."""

from __future__ import annotations

import pytest

from lilbee.providers.base import ReasoningDelta
from lilbee.providers.reasoning import (
    PSEUDO_THINKING_TAGS,
    ThinkTagSplitter,
    message_parts,
    split_think_tags,
)


def _run(chunks: list[str], *, pseudo: bool = False) -> list[str | ReasoningDelta]:
    splitter = ThinkTagSplitter(pseudo=pseudo)
    out: list[str | ReasoningDelta] = []
    for chunk in chunks:
        out.extend(splitter.feed(chunk))
    out.extend(splitter.finish())
    return out


def _reasoning(items: list[str | ReasoningDelta]) -> str:
    return "".join(i.text for i in items if isinstance(i, ReasoningDelta))


def _answer(items: list[str | ReasoningDelta]) -> str:
    return "".join(i for i in items if isinstance(i, str))


class TestThinkTagSplitter:
    def test_a_block_becomes_a_reasoning_delta_and_the_rest_answer_text(self):
        items = _run(["<think>plan</think>answer"])
        assert items == [ReasoningDelta("plan"), "answer"]

    def test_text_before_and_after_a_block_keeps_its_order(self):
        items = _run(["before<think>middle</think>after"])
        assert items == ["before", ReasoningDelta("middle"), "after"]

    def test_tags_split_across_deltas_are_found(self):
        items = _run(["<thi", "nk>deep thought</thi", "nk>final"])
        assert _reasoning(items) == "deep thought"
        assert _answer(items) == "final"

    def test_an_open_tag_split_after_text_is_found(self):
        items = _run(["text<thi", "nk>reasoning</think>done"])
        assert _reasoning(items) == "reasoning"
        assert _answer(items) == "textdone"

    def test_a_lone_angle_bracket_is_answer_text(self):
        assert _answer(_run(["text<", "b>not a tag"])) == "text<b>not a tag"

    def test_text_ending_in_a_partial_tag_is_released_at_the_end(self):
        assert _run(["hello<t"]) == ["hello<t"]

    def test_an_unterminated_block_is_all_reasoning(self):
        items = _run(["<think>never reaches an answer"])
        assert items == [ReasoningDelta("never reaches an answer")]

    def test_an_unterminated_block_with_a_partial_close_keeps_the_tail(self):
        items = _run(["<think>deep thought</thi"])
        assert _reasoning(items) == "deep thought</thi"
        assert _answer(items) == ""

    def test_an_empty_block_emits_no_part(self):
        assert _run(["<think></think>answer"]) == ["answer"]

    def test_no_empty_item_is_emitted(self):
        assert _run(["", "a", ""]) == ["a"]

    def test_whitespace_after_the_close_tag_is_dropped(self):
        assert _run(["<think>x</think>\n\n", "  answer"]) == [ReasoningDelta("x"), "answer"]

    def test_whitespace_only_after_the_close_tag_leaves_no_answer(self):
        assert _run(["<think>x</think>\n"]) == [ReasoningDelta("x")]

    def test_finish_resets_the_state(self):
        splitter = ThinkTagSplitter()
        splitter.feed("<think>open")
        splitter.finish()
        assert splitter.feed("plain") == ["plain"]

    def test_feed_fields_puts_the_reasoning_field_first(self):
        splitter = ThinkTagSplitter()
        assert splitter.feed_fields("thought", "answer") == [ReasoningDelta("thought"), "answer"]

    def test_feed_fields_drops_the_blank_line_between_the_field_and_the_answer(self):
        splitter = ThinkTagSplitter()
        assert splitter.feed_fields("thought", "") == [ReasoningDelta("thought")]
        assert splitter.feed_fields("", "\n\n") == []
        assert splitter.feed_fields("", "answer") == ["answer"]

    def test_feed_fields_with_no_reasoning_field_only_splits_the_content(self):
        splitter = ThinkTagSplitter()
        assert splitter.feed_fields("", "plain") == ["plain"]


class TestPseudoThinking:
    @pytest.mark.parametrize("name", PSEUDO_THINKING_TAGS)
    def test_a_reply_initial_planning_tag_is_reasoning(self, name):
        items = _run([f"<{name}>plan</{name}>answer"], pseudo=True)
        assert items == [ReasoningDelta("plan"), "answer"]

    def test_the_opener_can_split_across_deltas(self):
        items = _run(["<anthropic_", "thinking>plan</anthropic_thinking>answer"], pseudo=True)
        assert _reasoning(items) == "plan"
        assert _answer(items) == "answer"

    def test_the_close_tag_can_split_across_deltas(self):
        items = _run(["<anti_codeblock>plan</anti_", "codeblock>answer"], pseudo=True)
        assert _reasoning(items) == "plan"
        assert _answer(items) == "answer"

    def test_leading_whitespace_before_the_tag_is_dropped(self):
        assert _reasoning(_run(["\n\n<anthropic_thinking>plan"], pseudo=True)) == "plan"

    def test_an_unclosed_opener_is_all_reasoning(self):
        assert _run(["<anthropic_thinking> plan the reply"], pseudo=True) == [
            ReasoningDelta(" plan the reply")
        ]

    def test_a_plain_reply_passes_through(self):
        assert _run(["just an answer"], pseudo=True) == ["just an answer"]

    def test_a_tag_mid_reply_is_untouched(self):
        text = "answer with <anti_codeblock>markup</anti_codeblock> inside"
        assert _answer(_run([text], pseudo=True)) == text

    def test_text_after_the_decision_passes_straight_through(self):
        items = _run(["answer ", "<anti_codeblock>later"], pseudo=True)
        assert _answer(items) == "answer <anti_codeblock>later"

    def test_an_undecided_partial_opener_is_released_at_the_end(self):
        assert _run(["<anthr"], pseudo=True) == ["<anthr"]

    def test_a_real_think_block_still_splits(self):
        items = _run(["<think>plan</think>answer"], pseudo=True)
        assert items == [ReasoningDelta("plan"), "answer"]

    def test_a_pseudo_tag_after_the_first_block_is_answer_text(self):
        items = _run(["<thinking>plan</thinking><thinking>x</thinking>"], pseudo=True)
        assert items == [ReasoningDelta("plan"), "<thinking>x</thinking>"]

    def test_without_the_option_a_planning_tag_is_answer_text(self):
        text = "<thinking>plan</thinking>answer"
        assert _answer(_run([text])) == text


class TestSplitThinkTags:
    def test_one_block(self):
        assert split_think_tags("<think>plan the answer</think>The answer.") == (
            ("plan the answer",),
            "The answer.",
        )

    def test_two_blocks_stay_two_parts(self):
        reasoning, answer = split_think_tags(
            "<think>first thought</think>mid text<think>second thought</think>The answer."
        )
        assert reasoning == ("first thought", "second thought")
        assert answer == "mid textThe answer."

    def test_an_unterminated_block_has_no_answer(self):
        assert split_think_tags("<think>never reaches an answer") == (
            ("never reaches an answer",),
            "",
        )

    def test_no_reasoning(self):
        assert split_think_tags("Plain answer.") == ((), "Plain answer.")

    def test_multiline_block_and_the_blank_line_after_it(self):
        assert split_think_tags("<think>\nline1\nline2\n</think>\nresult") == (
            ("line1\nline2",),
            "result",
        )

    def test_a_block_loses_its_outer_whitespace(self):
        assert split_think_tags("<think>\n plan \n</think>answer") == (("plan",), "answer")

    def test_a_whitespace_only_block_is_no_part(self):
        assert split_think_tags("<think> \n</think>answer") == ((), "answer")

    def test_empty_text(self):
        assert split_think_tags("") == ((), "")

    def test_pseudo_planning_tag_is_reasoning_when_asked(self):
        assert split_think_tags("<thinking>plan</thinking>answer", pseudo=True) == (
            ("plan",),
            "answer",
        )

    def test_pseudo_planning_tag_stays_answer_text_by_default(self):
        assert split_think_tags("<thinking>plan</thinking>answer") == (
            (),
            "<thinking>plan</thinking>answer",
        )


class TestMessageParts:
    def test_the_engine_field_comes_first_and_is_stripped(self):
        assert message_parts("\nown\n", "<think>x</think>a") == (("own", "x"), "a")

    def test_the_blank_line_after_the_engine_field_is_dropped(self):
        assert message_parts("own", "\n\nAnswer") == (("own",), "Answer")

    def test_without_an_engine_field_the_answer_keeps_its_whitespace(self):
        assert message_parts("", "\n\nAnswer") == ((), "\n\nAnswer")

    def test_a_whitespace_only_engine_field_is_no_part(self):
        assert message_parts(" ", "\nAnswer") == ((), "Answer")


class TestWholeReplyBlocks:
    def test_blocks_with_no_answer_between_them_are_one_part(self):
        assert split_think_tags("<think>a</think><think>b</think>") == (("ab",), "")

    def test_a_held_partial_close_tag_joins_the_part_it_continues(self):
        """The first block ends in ``feed``; the tail the splitter holds comes out of ``finish``."""
        assert split_think_tags("<think>a</think><think>b</thi") == (("ab</thi",), "")

    def test_an_answer_between_blocks_keeps_them_apart(self):
        assert split_think_tags("<think>a</think>x<think>b</thi") == (("a", "b</thi"), "x")
