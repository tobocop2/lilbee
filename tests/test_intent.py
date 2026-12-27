"""Tests for query intent detection and routing."""

import re
from datetime import UTC, datetime, timedelta

import pytest

from lilbee.retrieval.query.intent import (
    INTENT_CLASSIFY_DATE_MAX_TOKENS,
    INTENT_CLASSIFY_MAX_TOKENS,
    INTENT_CLASSIFY_PROMPT,
    NO_RECORD_TYPES,
    AggregateQuery,
    IntentKind,
    _tokens,
    contains_reference,
    document_references,
    intent_prompt,
    matches_reference,
    matches_stored_title,
    matches_title,
    parse_llm_intent,
)


class TestDocumentReferences:
    def test_filename_reference(self):
        assert document_references("summarize survey_report.pdf for me") == ["survey_report.pdf"]

    def test_a_number_after_a_document_noun_is_not_a_reference(self):
        assert document_references("summarize Document 214") == []

    def test_quoted_reference(self):
        assert document_references('what does "harbor survey 2010" say') == ["harbor survey 2010"]

    def test_blank_quoted_span_is_not_a_reference(self):
        assert document_references('what does "   " say about "harbor survey"') == ["harbor survey"]

    def test_repeated_reference_is_listed_once_ignoring_case(self):
        refs = document_references("compare report.pdf with REPORT.pdf and Report.pdf")
        assert refs == ["report.pdf"]

    def test_filename_beats_quoted_name(self):
        refs = document_references('compare "harbor log" with summary_final.md')
        assert refs == ["summary_final.md", "harbor log"]

    def test_topical_question_yields_nothing(self):
        assert document_references("which documents mention the harbor?") == []
        assert document_references("what do the files say about travel?") == []

    def test_apostrophes_are_not_quotes(self):
        # Contractions and possessives must not pair into a phantom quoted
        # name ("what's ... Alice's" would otherwise yield "s in Alice").
        assert document_references("what's in Alice's summary about the harbor?") == []

    def test_quoted_name_may_contain_an_apostrophe(self):
        refs = document_references('open "the keeper\'s log" for me')
        assert refs == ["the keeper's log"]

    def test_mismatched_quote_characters_do_not_pair(self):
        assert document_references("it was labeled \"harbor log' by someone") == []

    def test_filename_in_a_french_question_is_a_reference(self):
        assert document_references("Résume « rapport.pdf »") == ["rapport.pdf"]


def _aggregate(text):
    return parse_llm_intent(text, None).aggregate


class TestParseLlmAggregate:
    """The LLM classifier's reply parser: strict on shape, conservative on
    anything unexpected (None means no route, so retrieval proceeds)."""

    def test_term_mentions(self):
        parsed = _aggregate('{"kind": "term_mentions", "term": "blood"}')
        assert parsed == AggregateQuery(IntentKind.TERM_MENTIONS, term="blood")

    def test_total_sources(self):
        parsed = _aggregate('{"kind": "total_sources"}')
        assert parsed == AggregateQuery(IntentKind.TOTAL_SOURCES)

    @pytest.mark.parametrize(
        "reply",
        [
            '{"kind": "total_sources"} (note: the } is fine)',
            'Sure! {"kind": "total_sources"} hope that helps.',
        ],
        ids=["trailing-brace", "surrounding-prose"],
    )
    def test_route_survives_prose_around_the_object(self, reply):
        """A greedy brace span runs to the last brace in the reply, so any
        trailing text containing one silently dropped the route."""
        assert _aggregate(reply) == AggregateQuery(IntentKind.TOTAL_SOURCES)

    def test_distinct_type(self):
        parsed = _aggregate('{"kind": "distinct_type", "type": "people"}')
        assert parsed == AggregateQuery(IntentKind.DISTINCT_TYPE, noun="people")

    def test_type_association(self):
        parsed = _aggregate(
            '{"kind": "type_association", "type": "flights", "group_type": "person"}'
        )
        assert parsed == AggregateQuery(
            IntentKind.TYPE_ASSOCIATION, noun="flights", group_noun="person"
        )

    def test_topical_is_no_route(self):
        assert _aggregate('{"kind": "topical"}') is None

    def test_json_embedded_in_prose(self):
        parsed = _aggregate('Sure! {"kind": "term_mentions", "term": "war"} there.')
        assert parsed == AggregateQuery(IntentKind.TERM_MENTIONS, term="war")

    @pytest.mark.parametrize(
        "text",
        [
            "not json at all",
            '{"kind": }',
            '{"kind": "banana"}',
            '{"kind": "term_mentions"}',
            '{"kind": "term_mentions", "term": ""}',
            '{"kind": "distinct_type"}',
            '{"kind": "type_association", "type": "flights"}',
            '{"kind": 3}',
            '{"kind": ["term_mentions"], "term": "war"}',
            '{"kind": {"name": "term_mentions"}, "term": "war"}',
            "",
        ],
    )
    def test_anything_malformed_is_no_route(self, text):
        assert _aggregate(text) is None

    def test_record_count_names_its_type(self):
        parsed = _aggregate('{"kind": "record_count", "type": "invoice"}')
        assert parsed == AggregateQuery(IntentKind.RECORD_COUNT, noun="invoice")

    def test_record_count_without_a_type_is_no_route(self):
        assert _aggregate('{"kind": "record_count", "type": ""}') is None

    def test_a_known_item_is_no_aggregate(self):
        assert _aggregate('{"kind": "known_item", "title": "Moby Dick"}') is None

    def test_the_old_unsupported_kind_is_no_route(self):
        assert _aggregate('{"kind": "unsupported"}') is None

    def test_a_non_text_field_is_empty(self):
        assert _aggregate('{"kind": "term_mentions", "term": 7}') is None

    def test_date_fields_never_change_the_route(self):
        plain = _aggregate('{"kind": "term_mentions", "term": "vault"}')
        dated = _aggregate(
            '{"kind": "term_mentions", "term": "vault", "start": "2025-03-10", "end": null}'
        )
        assert plain is not None
        assert plain == dated


class TestIntentPrompt:
    NOW = datetime(2026, 3, 22, 15, 30, tzinfo=UTC)

    def test_without_a_date_the_prompt_is_the_plain_classifier(self):
        assert intent_prompt("how many files?", None, ["person"]) == INTENT_CLASSIFY_PROMPT.format(
            question="how many files?", types="person"
        )

    def test_the_prompt_lists_every_record_type_of_the_library(self):
        prompt = intent_prompt("q", None, ["invoice", "street_name"])
        assert "Record types of this collection: invoice, street_name." in prompt

    def test_a_library_without_types_says_so(self):
        prompt = intent_prompt("q", None, [])
        assert f"Record types of this collection: {NO_RECORD_TYPES}." in prompt

    def test_the_prompt_names_every_kind_the_reply_may_carry(self):
        prompt = intent_prompt("q", None, [])
        assert all(f'"{kind.value}"' in prompt for kind in IntentKind)
        assert len(IntentKind) > 0

    def test_with_a_date_the_prompt_states_today_and_asks_for_start_and_end(self):
        prompt = intent_prompt("what changed last week?", self.NOW, [])
        assert "Today is 2026-03-22 (Sunday)." in prompt
        assert '"start" and "end"' in prompt
        assert prompt.endswith("Question: what changed last week?\n")

    def test_the_question_is_not_read_as_a_template(self):
        assert "{today}" in intent_prompt("what is {today}?", self.NOW, [])

    def test_the_date_prompt_keeps_every_plain_instruction(self):
        plain = INTENT_CLASSIFY_PROMPT.format(question="q", types=NO_RECORD_TYPES)
        dated = intent_prompt("q", self.NOW, [])
        assert dated.startswith(plain.removesuffix("Question: q\n"))

    def test_every_weekday_has_its_english_name(self):
        prompts = [intent_prompt("q", self.NOW + timedelta(days=n), []) for n in range(7)]
        found = [re.search(r"Today is [\d-]+ \((\w+)\)", p) for p in prompts]
        names = [m.group(1) if m else None for m in found]
        assert names == [
            "Sunday",
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
        ]

    def test_the_date_reply_gets_a_larger_budget(self):
        assert INTENT_CLASSIFY_DATE_MAX_TOKENS > INTENT_CLASSIFY_MAX_TOKENS


class TestParseLlmIntent:
    NOW = datetime(2026, 3, 22, 15, 30, tzinfo=UTC)
    REPLY = '{"kind": "total_sources", "start": "2026-03-09", "end": "2026-03-15"}'

    def test_reads_the_route_and_the_range_from_one_reply(self):
        got = parse_llm_intent(self.REPLY, self.NOW)
        assert got.aggregate == AggregateQuery(IntentKind.TOTAL_SOURCES)
        assert got.date_range is not None
        assert got.date_range.start is not None

    def test_ignores_the_range_when_no_date_was_asked_for(self):
        got = parse_llm_intent(self.REPLY, None)
        assert got.aggregate == AggregateQuery(IntentKind.TOTAL_SOURCES)
        assert got.date_range is None

    def test_a_known_item_reply_carries_its_title(self):
        got = parse_llm_intent('{"kind": "known_item", "title": " Moby Dick "}', None)
        assert got.title == "Moby Dick"
        assert got.aggregate is None

    def test_a_title_outside_a_known_item_reply_is_dropped(self):
        got = parse_llm_intent('{"kind": "topical", "title": "Moby Dick"}', None)
        assert got.title == ""

    def test_a_reply_that_is_not_json_is_an_empty_intent(self):
        got = parse_llm_intent("no idea", self.NOW)
        assert (got.aggregate, got.date_range, got.title) == (None, None, "")

    def test_a_reply_with_no_route_can_still_carry_a_range(self):

        got = parse_llm_intent('{"kind": "topical", "start": "2026-03-09"}', self.NOW)
        assert got.aggregate is None
        assert got.date_range is not None


class TestMatchesReference:
    def test_numeric_ref_matches_zero_padded_token(self):
        assert matches_reference("482", "ARC-REC-00000482.pdf")

    def test_numeric_ref_rejects_different_number_with_shared_suffix(self):
        assert not matches_reference("482", "ARC-REC-00010482.pdf")

    def test_word_ref_matches_token_case_insensitively(self):
        assert matches_reference("12b", "exhibit-12B-scan.pdf")
        assert not matches_reference("12b", "exhibit-12-scan.pdf")

    def test_delimiter_edges_yield_no_empty_token_match(self):
        # A leading delimiter makes the split emit an empty first token,
        # which must be skipped, not compared.
        assert matches_reference("482", "_482_final.pdf")
        assert not matches_reference("", "_482_final.pdf")

    def test_filename_ref_matches_whole_name(self):
        assert matches_reference("survey_report.pdf", "survey_report.pdf")
        assert matches_reference("survey_report.pdf", "archive/survey_report.pdf")

    def test_unicode_digit_ref_does_not_crash(self):
        """str.isdigit() is True for Unicode No characters like the
        superscript two, but int() rejects them. The reference pattern
        matches \\w so such a ref is reachable; it must decline to match
        rather than raise and kill the turn."""
        assert not matches_reference("²", "report-2-final.pdf")
        assert not matches_reference("2", "report-²-final.pdf")

    def test_zero_padding_equivalence_survives_the_unicode_guard(self):
        """The guard must not cost the zero-padded numeric matching it wraps."""
        assert matches_reference("0482", "ARC-REC-482.pdf")
        assert matches_reference("482", "ARC-REC-00482.pdf")
        assert not matches_reference("482", "ARC-REC-483.pdf")


class TestNonAsciiReferences:
    @pytest.mark.parametrize(
        ("ref", "filename"),
        [
            pytest.param("café", "café.pdf", id="accented-latin"),
            pytest.param("война", "война-и-мир.txt", id="cyrillic-token"),
            pytest.param("東京の天気", "東京の天気.md", id="japanese-whole-stem"),
            pytest.param("DÉJÀ", "café-déjà-vu.pdf", id="accented-case-folded"),
        ],
    )
    def test_matches_reference_keeps_non_ascii_letters(self, ref, filename):
        assert matches_reference(ref, filename)

    def test_matches_reference_does_not_match_the_ascii_remnant(self):
        assert not matches_reference("caf", "café.pdf")
        assert not matches_reference("j", "café-déjà-vu.pdf")

    @pytest.mark.parametrize(
        ("ref", "filename", "expected"),
        [
            pytest.param("Война и мир", "война-и-мир.txt", True, id="cyrillic-run"),
            pytest.param("東京の天気", "東京の天気.md", True, id="japanese"),
            pytest.param("Café déjà vu", "café-déjà-vu.pdf", True, id="accented-run"),
            pytest.param("Café déjà vu", "caf-d-j-vu.pdf", False, id="ascii-remnant"),
        ],
    )
    def test_contains_reference_keeps_non_ascii_letters(self, ref, filename, expected):
        assert contains_reference(ref, filename) is expected

    @pytest.mark.parametrize(
        ("ref", "filename"),
        [
            pytest.param("a b c", "a_b-c.pdf", id="underscore-still-splits"),
            pytest.param("Война и мир", "война_и_мир.txt", id="cyrillic-underscore"),
        ],
    )
    def test_contains_reference_splits_on_non_word_characters(self, ref, filename):
        assert contains_reference(ref, filename)

    @pytest.mark.parametrize(
        ("ref", "filename"),
        [
            pytest.param("हिंदी", "हिंदी.txt", id="devanagari"),
            pytest.param("ภาษาไทย", "ภาษาไทย-notes.txt", id="thai"),
            pytest.param("café", "café.pdf", id="nfd-file-nfc-ref"),
            pytest.param("café", "café.pdf", id="nfc-file-nfd-ref"),
            pytest.param("café", "café.pdf", id="nfd-both"),
            pytest.param("café.pdf", "café.pdf", id="nfd-file-name-with-extension"),
        ],
    )
    def test_combining_marks_stay_inside_the_token(self, ref, filename):
        assert matches_reference(ref, filename)

    @pytest.mark.parametrize(
        ("ref", "filename", "expected"),
        [
            pytest.param("हिं", "हिंदी.txt", False, id="devanagari-fragment"),
            pytest.param("हिंदी भाषा", "हिंदी-भाषा.txt", True, id="devanagari-run"),
            pytest.param("cafe", "café.pdf", False, id="nfd-base-letter-alone"),
            pytest.param("Café déjà vu", "café-déjà-vu.pdf", True, id="nfd-run"),
        ],
    )
    def test_combining_marks_do_not_make_fragments(self, ref, filename, expected):
        assert contains_reference(ref, filename) is expected


class TestOneLeadingWordMayDiffer:
    @pytest.mark.parametrize(
        ("title", "filename", "expected"),
        [
            pytest.param("the prince", "Prince.txt", True, id="title-has-the-extra-word"),
            pytest.param("prince", "The Prince.txt", True, id="file-has-the-extra-word"),
            pytest.param("The Prince", "The Prince.txt", True, id="equal"),
            pytest.param("report", "Annual Report 2020.pdf", False, id="a-middle-word-is-not-it"),
            pytest.param("a big red barn", "Red Barn.txt", False, id="two-extra-words"),
            pytest.param("", "Prince.txt", False, id="empty-title"),
            pytest.param("prince", ".txt", False, id="empty-stem"),
        ],
    )
    def test_matches_title(self, title, filename, expected):
        assert matches_title(title, filename) is expected


class TestNonAsciiTitles:
    @pytest.mark.parametrize(
        ("title", "filename", "expected"),
        [
            pytest.param("Война и мир", "Война и мир.txt", True, id="cyrillic"),
            pytest.param("東京の天気", "東京の天気.md", True, id="japanese"),
            pytest.param("Café", "Café.txt", True, id="accented"),
            pytest.param("Café", "Cafè.txt", False, id="other-accent"),
            pytest.param("Café", "café.txt", True, id="nfd-file"),
            pytest.param("हिंदी", "हिंदी.txt", True, id="devanagari"),
            pytest.param("हिं", "हिंदी.txt", False, id="devanagari-fragment"),
        ],
    )
    def test_matches_title(self, title, filename, expected):
        assert matches_title(title, filename) is expected

    @pytest.mark.parametrize(
        ("title", "stored", "expected"),
        [
            pytest.param("Война и мир", "Война и мир", True, id="cyrillic"),
            pytest.param("Café", "Cafè", False, id="other-accent"),
            pytest.param("Café", "café", True, id="nfd-stored"),
            pytest.param("हिं", "हिंदी", False, id="devanagari-fragment"),
        ],
    )
    def test_matches_stored_title(self, title, stored, expected):
        assert matches_stored_title(title, stored) is expected


class TestContainsReference:
    @pytest.mark.parametrize(
        ("ref", "filename", "expected"),
        [
            pytest.param("harbor survey 2010", "harbor-survey-2010.pdf", True, id="whole-stem"),
            pytest.param("harbor survey", "2010-harbor-survey-final.pdf", True, id="inner-run"),
            pytest.param("we", "we.md", True, id="single-token"),
            pytest.param("we", "notes/DSO Web Hosting.md", False, id="inside-a-word"),
            pytest.param("port", "Airport Signage.md", False, id="suffix-of-a-word"),
            pytest.param("harbor 2010", "harbor-survey-2010.pdf", False, id="not-contiguous"),
            pytest.param("--", "a-b.md", False, id="no-alphanumerics"),
        ],
    )
    def test_matches_whole_token_runs(self, ref, filename, expected):
        assert contains_reference(ref, filename) is expected


ZWNJ = "‌"
ZWJ = "‍"
PERSIAN_WORD = f"می{ZWNJ}خواهم"
DEVANAGARI_CONJUNCT = f"क्{ZWJ}षत्रिय"


class TestJoinedWords:
    def test_tokens_keep_a_joiner_between_two_letters(self):
        assert _tokens(PERSIAN_WORD) == [PERSIAN_WORD]

    def test_tokens_keep_both_joiners_in_one_text(self):
        assert _tokens(f"a{ZWNJ}b{ZWJ}c") == [f"a{ZWNJ}b{ZWJ}c"]

    def test_tokens_keep_a_joiner_between_two_marks(self):
        assert _tokens(f"क्{ZWJ}ष") == [f"क्{ZWJ}ष"]
        assert _tokens(f"के{ZWJ}ं") == [f"के{ZWJ}ं"]

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param(f"{ZWNJ}abc", ["abc"], id="leading"),
            pytest.param(f"abc{ZWJ}", ["abc"], id="trailing"),
            pytest.param(f"abc {ZWNJ} def", ["abc", "def"], id="alone"),
            pytest.param(f"a{ZWNJ}{ZWNJ}b", ["a", "b"], id="doubled"),
            pytest.param(f"7{ZWNJ}b", ["7", "b"], id="beside-digit"),
            pytest.param(f"b{ZWNJ}7", ["b", "7"], id="before-digit"),
        ],
    )
    def test_tokens_drop_edge_and_lone_joiners(self, text, expected):
        assert _tokens(text) == expected

    @pytest.mark.parametrize("separator", ["​", "­", "﻿", "‎"])
    def test_tokens_split_at_other_format_characters(self, separator):
        assert _tokens(f"ab{separator}cd") == ["ab", "cd"]

    def test_matches_reference_takes_a_whole_joined_word(self):
        assert matches_reference(PERSIAN_WORD, f"{PERSIAN_WORD}.txt")
        assert matches_reference(DEVANAGARI_CONJUNCT, f"{DEVANAGARI_CONJUNCT}.txt")

    @pytest.mark.parametrize("half", ["می", "خواهم"])
    def test_matches_reference_refuses_half_a_joined_word(self, half):
        assert not matches_reference(half, f"{PERSIAN_WORD}.txt")

    @pytest.mark.parametrize("half", ["می", "خواهم"])
    def test_contains_reference_refuses_half_a_joined_word(self, half):
        assert not contains_reference(half, f"{PERSIAN_WORD}.txt")

    @pytest.mark.parametrize("half", ["می", "خواهم"])
    def test_title_matchers_refuse_half_a_joined_word(self, half):
        assert not matches_title(half, f"{PERSIAN_WORD}.txt")
        assert not matches_stored_title(half, PERSIAN_WORD)

    def test_document_references_keeps_a_joined_filename(self):
        assert document_references(f"درباره {PERSIAN_WORD}.pdf بگو") == [f"{PERSIAN_WORD}.pdf"]

    def test_document_references_keeps_a_devanagari_filename(self):
        assert document_references(f"summarize {DEVANAGARI_CONJUNCT}.pdf") == [
            f"{DEVANAGARI_CONJUNCT}.pdf"
        ]

    @pytest.mark.parametrize(
        ("question", "expected"),
        [
            pytest.param(f"summarize report.pdf{ZWNJ} please", ["report.pdf"], id="file-trailing"),
            pytest.param(f"درباره کتاب.pdf{ZWNJ} بگو", ["کتاب.pdf"], id="persian-file-trailing"),
        ],
    )
    def test_document_references_ignore_an_edge_joiner(self, question, expected):
        assert document_references(question) == expected

    @pytest.mark.parametrize(
        ("question", "expected"),
        [
            pytest.param("open .notes.md now", [".notes.md"], id="leading-dot"),
            pytest.param("open -draft.md now", ["-draft.md"], id="leading-hyphen"),
            pytest.param("see docs/guide/intro.md", ["docs/guide/intro.md"], id="slash"),
            pytest.param("open a.md now", ["a.md"], id="one-letter-stem"),
            pytest.param("open README.MD now", ["README.MD"], id="upper-case"),
            pytest.param("open _draft.md now", ["_draft.md"], id="leading-underscore"),
            pytest.param("open x.pdfs now", [], id="extension-prefix"),
            pytest.param("open x.pdf_y now", [], id="extension-then-underscore"),
        ],
    )
    def test_document_references_bare_filename_shapes(self, question, expected):
        assert document_references(question) == expected


class TestCountTermMentions:
    @pytest.fixture()
    def store(self, tmp_path):
        from lilbee.core.config import cfg
        from lilbee.data.store import Store

        config = cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb_test"})
        store = Store(config)
        dim = config.embedding_dim
        store.add_chunks(
            [
                {
                    "source": f"doc{i}.md",
                    "content_type": "text",
                    "chunk_type": "raw",
                    "page_start": 0,
                    "page_end": 0,
                    "line_start": 0,
                    "line_end": 0,
                    "chunk": text,
                    "chunk_index": 0,
                    "vector": [0.1] * dim,
                }
                for i, text in enumerate(
                    [
                        "the Lighthouse Trust funded the repair",
                        "no mention here",
                        "lighthouse trust grants were reviewed; the trust replied",
                        "unrelated text",
                    ]
                )
            ]
        )
        return store

    def test_counts_are_exact_and_case_insensitive(self, store):
        chunk_hits, source_hits = store.count_term_mentions("lighthouse")
        assert chunk_hits == 2
        assert source_hits == 2

    def test_zero_for_absent_term(self, store):
        assert store.count_term_mentions("zebra") == (0, 0)

    def test_empty_store_counts_zero(self, tmp_path):
        from lilbee.core.config import cfg
        from lilbee.data.store import Store

        config = cfg.model_copy(update={"lancedb_dir": tmp_path / "empty_lancedb"})
        empty = Store(config)
        assert empty.count_term_mentions("anything") == (0, 0)
        assert empty.count_chunks() == 0

    def test_count_chunks(self, store):
        assert store.count_chunks() == 4


def test_the_two_count_checks_end_with_the_question_and_share_the_examples() -> None:
    from lilbee.retrieval.query.intent import total_sources_checks

    turns, single = total_sources_checks("How long does the glaze dry?")
    assert turns[-1] == {"role": "user", "content": "Question: How long does the glaze dry?"}
    assert [m["role"] for m in turns[:2]] == ["user", "assistant"]
    assert len(single) == 1
    assert single[0]["content"].endswith("Question: How long does the glaze dry?\nAnswer:")
    for message in turns[1:-1:2]:
        assert message["content"] in {"yes", "no"}
