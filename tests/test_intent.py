"""Tests for query intent detection and routing."""

import re
from datetime import UTC, datetime, timedelta

import pytest

from lilbee.retrieval.query.intent import (
    INTENT_CLASSIFY_DATE_MAX_TOKENS,
    INTENT_CLASSIFY_MAX_TOKENS,
    INTENT_CLASSIFY_PROMPT,
    AggregateKind,
    AggregateQuery,
    contains_reference,
    document_references,
    intent_prompt,
    matches_reference,
    matches_stored_title,
    matches_title,
    parse_aggregate,
    parse_llm_aggregate,
    parse_llm_intent,
    refers_to_history,
)


class TestDocumentReferences:
    def test_filename_reference(self):
        assert document_references("summarize survey_report.pdf for me") == ["survey_report.pdf"]

    def test_document_number_reference(self):
        assert document_references("summarize Document 214") == ["214"]

    def test_quoted_reference(self):
        assert document_references('what does "harbor survey 2010" say') == ["harbor survey 2010"]

    def test_blank_quoted_span_is_not_a_reference(self):
        assert document_references('what does "   " say about "harbor survey"') == ["harbor survey"]

    def test_repeated_reference_is_listed_once_ignoring_case(self):
        refs = document_references("compare report.pdf with REPORT.pdf and Report.pdf")
        assert refs == ["report.pdf"]

    def test_filename_beats_doc_number(self):
        refs = document_references("compare report 12 with summary_final.md")
        assert refs[0] == "summary_final.md"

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

    def test_generic_noun_after_document_is_not_a_reference(self):
        assert document_references("is there a document that lists the deliveries?") == []


class TestTermMentionPhrasings:
    """Natural corpus-noun phrasings must route to the exact scan (bb repro:
    'how many of these books mention blood?' declined while the answer was a
    pure scan). Entity nouns (people, aircraft) must NOT route here: the scan
    counts documents, which would answer a different question than asked."""

    @pytest.mark.parametrize(
        ("question", "term"),
        [
            ("how many of these books mention blood?", "blood"),
            ("how many books mention blood?", "blood"),
            ("how many novels mention a wedding?", "wedding"),
            ("how many of those texts reference the sea?", "sea"),
            ("how many works discuss whaling", "whaling"),
            ("how many of the stories contain a storm?", "storm"),
            ("how many articles mention Paris?", "Paris"),
        ],
    )
    def test_corpus_noun_phrasings_route_to_exact_scan(self, question, term):
        parsed = parse_aggregate(question)
        assert parsed is not None
        assert parsed.kind is AggregateKind.TERM_MENTIONS
        assert parsed.term == term

    def test_empty_quoted_term_is_not_a_term_count(self):
        parsed = parse_aggregate('how many books mention ""?')
        assert parsed is not None
        assert parsed.kind is AggregateKind.UNSUPPORTED
        assert parsed.term == ""

    def test_known_item_with_only_quotes_yields_no_title(self):
        from lilbee.retrieval.query.intent import title_candidates

        assert title_candidates('summarize ""') == []
        assert title_candidates("summarize Frankenstein") == ["Frankenstein"]

    @pytest.mark.parametrize(
        "question",
        [
            "how many people mention blood?",
            "how many characters mention the king?",
        ],
    )
    def test_entity_nouns_do_not_route_to_document_counts(self, question):
        parsed = parse_aggregate(question)
        assert parsed is not None
        assert parsed.kind is AggregateKind.UNSUPPORTED


class TestParseLlmAggregate:
    """The LLM classifier's reply parser: strict on shape, conservative on
    anything unexpected (None means no route, so retrieval proceeds)."""

    def test_term_mentions(self):
        parsed = parse_llm_aggregate('{"kind": "term_mentions", "term": "blood"}')
        assert parsed == AggregateQuery(AggregateKind.TERM_MENTIONS, term="blood")

    def test_total_sources(self):
        parsed = parse_llm_aggregate('{"kind": "total_sources"}')
        assert parsed == AggregateQuery(AggregateKind.TOTAL_SOURCES)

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
        assert parse_llm_aggregate(reply) == AggregateQuery(AggregateKind.TOTAL_SOURCES)

    def test_distinct_type(self):
        parsed = parse_llm_aggregate('{"kind": "distinct_type", "noun": "people"}')
        assert parsed == AggregateQuery(AggregateKind.DISTINCT_TYPE, noun="people")

    def test_type_association(self):
        parsed = parse_llm_aggregate(
            '{"kind": "type_association", "noun": "flights", "group_noun": "person"}'
        )
        assert parsed == AggregateQuery(
            AggregateKind.TYPE_ASSOCIATION, noun="flights", group_noun="person"
        )

    def test_topical_is_no_route(self):
        assert parse_llm_aggregate('{"kind": "topical"}') is None

    def test_json_embedded_in_prose(self):
        parsed = parse_llm_aggregate('Sure! {"kind": "term_mentions", "term": "war"} there.')
        assert parsed == AggregateQuery(AggregateKind.TERM_MENTIONS, term="war")

    @pytest.mark.parametrize(
        "text",
        [
            "not json at all",
            '{"kind": }',
            '{"kind": "banana"}',
            '{"kind": "term_mentions"}',
            '{"kind": "term_mentions", "term": ""}',
            '{"kind": "distinct_type"}',
            '{"kind": "type_association", "noun": "flights"}',
            '{"kind": 3}',
            '{"kind": ["term_mentions"], "term": "war"}',
            '{"kind": {"name": "term_mentions"}, "term": "war"}',
            "",
        ],
    )
    def test_anything_malformed_is_no_route(self, text):
        assert parse_llm_aggregate(text) is None

    def test_llm_never_returns_unsupported(self):
        assert parse_llm_aggregate('{"kind": "unsupported"}') is None

    def test_date_fields_never_change_the_route(self):
        plain = parse_llm_aggregate('{"kind": "term_mentions", "term": "vault"}')
        dated = parse_llm_aggregate(
            '{"kind": "term_mentions", "term": "vault", "start": "2025-03-10", "end": null}'
        )
        assert plain is not None
        assert plain == dated


class TestIntentPrompt:
    NOW = datetime(2026, 3, 22, 15, 30, tzinfo=UTC)

    def test_without_a_date_the_prompt_is_the_plain_classifier(self):
        assert intent_prompt("how many files?", None) == INTENT_CLASSIFY_PROMPT.format(
            question="how many files?"
        )

    def test_with_a_date_the_prompt_states_today_and_asks_for_start_and_end(self):
        prompt = intent_prompt("what changed last week?", self.NOW)
        assert "Today is 2026-03-22 (Sunday)." in prompt
        assert '"start" and "end"' in prompt
        assert prompt.endswith("Question: what changed last week?\n")

    def test_the_question_is_not_read_as_a_template(self):
        assert "{today}" in intent_prompt("what is {today}?", self.NOW)

    def test_the_date_prompt_keeps_every_plain_instruction(self):
        plain = INTENT_CLASSIFY_PROMPT.format(question="q")
        dated = intent_prompt("q", self.NOW)
        assert dated.startswith(plain.removesuffix("Question: q\n"))

    def test_every_weekday_has_its_english_name(self):
        prompts = [intent_prompt("q", self.NOW + timedelta(days=n)) for n in range(7)]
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
        assert got.aggregate == AggregateQuery(AggregateKind.TOTAL_SOURCES)
        assert got.date_range is not None
        assert got.date_range.start is not None

    def test_ignores_the_range_when_no_date_was_asked_for(self):
        got = parse_llm_intent(self.REPLY, None)
        assert got.aggregate == AggregateQuery(AggregateKind.TOTAL_SOURCES)
        assert got.date_range is None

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


class TestParseAggregate:
    def test_non_count_question_is_none(self):
        assert parse_aggregate("what did the keeper record?") is None

    def test_term_mention_count(self):
        agg = parse_aggregate("how many documents mention the observatory?")
        assert agg is not None
        assert agg.kind is AggregateKind.TERM_MENTIONS
        assert agg.term == "observatory"

    def test_roughly_prefix(self):
        agg = parse_aggregate("Roughly how many passages reference kerosene?")
        assert agg is not None
        assert agg.kind is AggregateKind.TERM_MENTIONS
        assert agg.term == "kerosene"

    def test_total_sources(self):
        agg = parse_aggregate("how many documents are there?")
        assert agg is not None
        assert agg.kind is AggregateKind.TOTAL_SOURCES

    @pytest.mark.parametrize(
        "question",
        [
            "how many documents do you have?",
            "how many files do you have?",
            "how many documents do I have?",
            "how many papers do we have?",
            "how many documents have you got?",
            "how many sources have I got?",
        ],
    )
    def test_possessive_phrasings_route_to_total(self, question):
        agg = parse_aggregate(question)
        assert agg is not None
        assert agg.kind is AggregateKind.TOTAL_SOURCES

    @pytest.mark.parametrize(
        "question",
        [
            "how many people do you have?",
            "how many documents do researchers have?",
            "how many documents do you have about birds?",
        ],
    )
    def test_entity_and_filtered_counts_still_decline(self, question):
        agg = parse_aggregate(question)
        assert agg is not None
        assert agg.kind is AggregateKind.UNSUPPORTED

    def test_association_question_parses_both_nouns(self):
        agg = parse_aggregate("how many shipments is each part number associated with?")
        assert agg is not None
        assert agg.kind is AggregateKind.TYPE_ASSOCIATION
        assert (agg.noun, agg.group_noun) == ("shipments", "part number")

    def test_per_question_parses_both_nouns(self):
        agg = parse_aggregate("how many deliveries per depot?")
        assert agg is not None
        assert agg.kind is AggregateKind.TYPE_ASSOCIATION
        assert (agg.noun, agg.group_noun) == ("deliveries", "depot")

    def test_distinct_question_parses_noun(self):
        agg = parse_aggregate("how many distinct part numbers are recorded?")
        assert agg is not None
        assert agg.kind is AggregateKind.DISTINCT_TYPE
        assert agg.noun == "part numbers"

    @pytest.mark.parametrize(
        ("question", "leading"),
        [
            ("how many pupils go to the school?", "pupils go to the school"),
            ("Roughly how many screws fix the pump?", "screws fix the pump"),
            (
                "how many of the admission references are filed?",
                "of the admission references are filed",
            ),
            ("how many Müller-Braun's cats are there?", "Müller-Braun's cats are there"),
            ("how many clubs run, and is uniform required?", "clubs run and is uniform required"),
            (
                "how many, if any, admission references are filed?",
                "if any admission references are filed",
            ),
            ("how many pupils go there. Is it big?", "pupils go there"),
            ("how many clubs run; which year groups join?", "clubs run"),
            ("how many clubs run: Which year groups join?", "clubs run"),
            ("how many clubs run! Which year groups join?", "clubs run"),
            ("how many clubs run? Which year groups join?", "clubs run"),
            ("how many pupils go there.", "pupils go there"),
            ("how many pupils go there. 3 of them walk", "pupils go there 3 of them walk"),
            ("how many pupils go there. of them walk", "pupils go there of them walk"),
            (
                "how many of the rev 2.1 admission references?",
                "of the rev 2 1 admission references",
            ),
            ("how many of the approx. 40 references?", "of the approx 40 references"),
            ("how many of the 10:30 references?", "of the 10 30 references"),
            ("how many e.g. year groups are there?", "e g year groups are there"),
            ("how many?", ""),
        ],
    )
    def test_unsupported_count_carries_the_words_after_how_many(self, question, leading):
        agg = parse_aggregate(question)
        assert agg is not None
        assert agg.kind is AggregateKind.UNSUPPORTED
        assert agg.noun == leading

    def test_unmatched_typed_count_is_unsupported_not_topical(self):
        """Counts the parser cannot shape must be declined precisely, not fed
        to retrieval that cannot count."""
        agg = parse_aggregate("how many of the entries were amended twice?")
        assert agg is not None
        assert agg.kind is AggregateKind.UNSUPPORTED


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


class TestRefersToHistory:
    @pytest.mark.parametrize(
        "question",
        [
            "and when was it written?",
            "How much oil does it take?",
            "what about the brother?",
            "Why?",
            "Who wrote the same report for 2019?",
        ],
    )
    def test_follow_up_shapes_refer_to_history(self, question):
        assert refers_to_history(question)

    @pytest.mark.parametrize(
        "question",
        [
            "What engine does the Crown Victoria have?",
            "Which fuse protects the fuel pump?",
            "summarize survey_report.pdf",
            "Define entropy briefly",
            "Define 2020 budget",
        ],
    )
    def test_standalone_questions_do_not(self, question):
        assert not refers_to_history(question)

    @pytest.mark.parametrize(
        "question",
        [
            "Какая сегодня погода в Москве",
            "東京の天気はどうですか",
            "东京 的 天气 怎么样",
        ],
    )
    def test_non_latin_questions_keep_the_rewrite(self, question):
        assert refers_to_history(question)
