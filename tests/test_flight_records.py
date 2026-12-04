"""Flight records: extraction into the entities table and exact counts over them."""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar
from unittest import mock
from unittest.mock import MagicMock

import pytest
import regex

import lilbee.retrieval.entities.extractor as extractor_mod
from lilbee.core.config import cfg
from lilbee.data.store import Store
from lilbee.retrieval.entities import (
    EntitySchema,
    EntityType,
    ExtractorKind,
    extract_entities,
    induce_schema,
    save_schema,
)
from lilbee.retrieval.entities.records import (
    FLIGHT,
    FLIGHT_ROWS,
    DateParts,
    FlightKey,
    find_dates,
    is_builtin_record_noun,
    iso_date,
    parse_flight_value,
    record_types,
    record_value,
)
from lilbee.retrieval.query.record_count import (
    DISCLOSURE,
    MISSING_RECORDS,
    FlightFilters,
    Measure,
    RecordDecline,
    RecordQuestion,
    answer_record_question,
    decline_message,
    parse_record_question,
)
from lilbee.retrieval.query.searcher import Searcher

NO_TYPES = EntitySchema(types=[])
TAIL = EntityType(
    name="tail_number",
    kind=ExtractorKind.REGEX,
    pattern=r"\bN\d{1,5}[A-Z]{0,2}\b",
    synonyms=["tail number", "aircraft", "flight"],
)


def _chunk(text, source="log.txt", idx=0):
    return {"chunk": text, "source": source, "chunk_index": idx, "page_start": 0}


def _values(text):
    return [r["normalized_value"] for r in extract_entities([_chunk(text)], NO_TYPES)]


class TestDates:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("2026-03-14", DateParts(2026, 3, 14)),
            ("14 March 2026", DateParts(2026, 3, 14)),
            ("14th March, 2026", DateParts(2026, 3, 14)),
            ("March 14, 2026", DateParts(2026, 3, 14)),
            ("March 2026", DateParts(2026, 3, None)),
            ("1 March", DateParts(None, 3, 1)),
            ("March 14", DateParts(None, 3, 14)),
            ("in March", DateParts(None, 3, None)),
            ("during march", DateParts(None, 3, None)),
            ("in 2026", DateParts(2026, None, None)),
        ],
    )
    def test_each_shape(self, text, expected):
        found = find_dates(text)
        assert [parts for _, _, parts in found] == [expected]

    def test_a_shape_never_takes_text_a_specific_one_took(self):
        found = find_dates("March 14, 2026")
        assert len(found) == 1
        assert found[0][:2] == (0, len("March 14, 2026"))

    def test_dates_come_back_left_to_right(self):
        found = find_dates("2026 and March 3, 2025")
        assert [parts.year for _, _, parts in found] == [2026, 2025]
        assert [start for start, _, _ in found] == sorted(start for start, _, _ in found)

    def test_a_month_number_past_twelve_is_not_a_date(self):
        assert find_dates("2026-13-02") == [(0, 4, DateParts(2026, None, None))]

    def test_a_day_past_thirty_one_is_not_a_date(self):
        assert [parts.year for _, _, parts in find_dates("March 45 and 2026")] == [2026]

    def test_iso_date_of_a_full_date(self):
        assert iso_date("March 14, 2026") == "2026-03-14"

    def test_iso_date_is_empty_for_a_partial_or_missing_date(self):
        assert iso_date("March 2026") == ""
        assert iso_date("nothing here") == ""

    def test_iso_date_is_empty_for_a_day_the_calendar_lacks(self):
        assert iso_date("2026-02-30") == ""

    def test_iso_of_a_partial_date_is_none(self):
        assert DateParts(2026, 3, None).iso() is None


class TestFlightExtraction:
    def test_a_logbook_row_with_a_departure_time(self):
        text = "Date Aircraft From To Off On\n2026-03-14  N123AB  KSFO  KLAX  0837  1020  1.5\n"
        assert _values(text) == ["2026-03-14|N123AB|KSFO|KLAX|0837"]

    def test_a_row_without_a_time_column(self):
        assert _values("2026-03-14 N123AB KSFO KLAX\n") == ["2026-03-14|N123AB|KSFO|KLAX|"]

    @pytest.mark.parametrize(
        "row",
        [
            "| 2026-03-14 | N123AB | KSFO | KLAX | 0837 |",
            "2026-03-14,N123AB,KSFO,KLAX,0837",
            "2026-03-14;N-123AB;KSFO;KLAX;0837",
        ],
    )
    def test_a_table_row_with_separators(self, row):
        assert _values(row) == ["2026-03-14|N123AB|KSFO|KLAX|0837"]

    def test_a_summary_sentence(self):
        text = "On 14 March 2026 aircraft N123AB departed KSFO for KLAX. A bird hit it."
        assert _values(text) == ["2026-03-14|N123AB|KSFO|KLAX|"]

    @pytest.mark.parametrize(
        ("row", "stored"),
        [
            ("2026-03-14 N123AB KSFO KLAX\n", "2026-03-14|N123AB|KSFO|KLAX|"),
            ("2026-03-14 N123AB KSFO KLAX 0800\n", "2026-03-14|N123AB|KSFO|KLAX|0800"),
        ],
    )
    def test_a_summary_sentence_adds_no_record_to_a_row_of_its_flight(self, row, stored):
        sentence = "On 14 March 2026 aircraft N123AB departed KSFO for KLAX.\n"
        assert _values(row + sentence) == [stored]
        assert _values(sentence + row) == [stored]

    def test_a_summary_sentence_of_another_flight_is_its_own_record(self):
        sentence = "On 15 March 2026 aircraft N123AB departed KSFO for KLAX.\n"
        values = _values("2026-03-14 N123AB KSFO KLAX 0800\n" + sentence)
        assert sorted(values) == [
            "2026-03-14|N123AB|KSFO|KLAX|0800",
            "2026-03-15|N123AB|KSFO|KLAX|",
        ]

    def test_a_flight_told_without_its_route_is_stored_unrouted(self):
        text = "CHARTER NOTE 20 April 2026. N789EF flew a charter to Phoenix. Route not logged."
        assert _values(text) == ["2026-04-20|N789EF|||"]

    def test_text_that_only_mentions_an_aircraft_is_not_a_flight(self):
        text = "N123AB completed its inspection at KSFO on 30 March 2026. No flight was made."
        assert _values(text) == []

    def test_repeated_rows_in_one_chunk_stay_separate_rows(self):
        row = "2026-03-14 N123AB KSFO KLAX\n"
        assert len(_values(row + row)) == 2

    def test_a_row_with_an_impossible_date_is_dropped(self):
        assert _values("2026-02-30 N123AB KSFO KLAX\n") == []

    def test_rows_carry_their_chunk_and_the_flight_type(self):
        rows = extract_entities([_chunk("2026-03-14 N123AB KSFO KLAX", "a.txt", 3)], NO_TYPES)
        assert [(r["type"], r["source"], r["chunk_index"], r["confidence"]) for r in rows] == [
            (FLIGHT_ROWS, "a.txt", 3, 1.0)
        ]
        assert rows[0]["entity"] == "2026-03-14 N123AB KSFO KLAX"

    def test_a_match_with_fewer_than_two_fields_is_not_a_record(self):
        assert record_value(regex.compile("x").search("x")) is None

    def test_a_runaway_record_pattern_is_abandoned_once_and_named(self, caplog):
        runaway = EntityType(name="runaway", kind=ExtractorKind.RECORD, pattern=r"(a+)+b")
        stub = MagicMock()
        stub.finditer.side_effect = TimeoutError("regex timed out")
        real_compile = extractor_mod._compile_pattern
        stats = extractor_mod.ExtractionStats()
        with (
            mock.patch.object(
                extractor_mod,
                "_compile_pattern",
                lambda pattern: stub if pattern == r"(a+)+b" else real_compile(pattern),
            ),
            caplog.at_level("WARNING"),
        ):
            schema = EntitySchema(types=[runaway])
            extract_entities([_chunk("aaaa")], schema, stats=stats)
            extract_entities([_chunk("aaaa")], schema, stats=stats)
        assert stats.timed_out_types == {"runaway"}
        assert stub.finditer.call_count == 1
        assert any("runaway" in rec.message for rec in caplog.records)

    def test_induction_never_keeps_a_record_type(self):
        provider = MagicMock()
        provider.chat.return_value = SimpleNamespace(
            text='{"types": [{"name": "trip", "kind": "record", "pattern": "(?P<a>x)(?P<b>y)"}]}'
        )
        assert induce_schema(["text"], provider) is None


class TestSchemaResolution:
    def test_the_built_in_flight_type_is_added_to_every_schema(self):
        assert [t.name for t in record_types(NO_TYPES)] == [FLIGHT]

    def test_a_declared_record_type_replaces_the_built_in_of_its_name(self):
        declared = EntityType(name=FLIGHT, kind=ExtractorKind.RECORD, pattern="(?P<a>x)(?P<b>y)")
        assert record_types(EntitySchema(types=[declared])) == [declared]

    def test_a_declared_record_type_comes_before_the_built_in(self):
        declared = EntityType(name="trip", kind=ExtractorKind.RECORD, pattern="(?P<a>x)(?P<b>y)")
        assert [t.name for t in record_types(EntitySchema(types=[TAIL, declared]))] == [
            "trip",
            FLIGHT,
        ]

    def test_flight_never_resolves_to_the_tail_number_type(self):
        schema = EntitySchema(types=[TAIL])
        assert schema.type_for_noun("flights") is None
        assert schema.type_for_noun("flight") is None

    def test_other_nouns_still_resolve_through_synonyms(self):
        schema = EntitySchema(types=[TAIL])
        assert schema.type_for_noun("aircraft") is TAIL
        assert schema.type_for_noun("tail numbers") is TAIL

    def test_record_nouns(self):
        assert is_builtin_record_noun("Flights")
        assert not is_builtin_record_noun("airports")
        assert not is_builtin_record_noun("")

    def test_flight_value_round_trip(self):
        key = parse_flight_value("2026-03-14|N123AB|KSFO|KLAX|0837")
        assert key == FlightKey("2026-03-14", "N123AB", "KSFO", "KLAX", "0837")
        assert key.complete
        assert not parse_flight_value("2026-03-14|N123AB|||").complete
        assert not parse_flight_value("2026-03-14|N123AB|KSFO||").complete


def _row(date, tail, origin="KSFO", dest="KLAX", time="", source="log", chunk=0):
    return (f"{date}|{tail}|{origin}|{dest}|{time}", source, chunk)


def _ask(text, noun=""):
    parsed = parse_record_question(text, noun)
    assert isinstance(parsed, RecordQuestion), parsed
    return parsed


class TestParse:
    @pytest.mark.parametrize(
        "text",
        [
            "How many flights did N123AB make in March 2026?",
            "How many distinct flights are recorded?",
            "How many times did N123AB fly?",
        ],
    )
    def test_flight_questions_count_flights(self, text):
        assert _ask(text).measure is Measure.FLIGHTS

    @pytest.mark.parametrize(
        "text",
        ["How many aircraft flew in March 2026?", "How many different aircraft have flown?"],
    )
    def test_aircraft_that_flew_count_aircraft(self, text):
        assert _ask(text).measure is Measure.AIRCRAFT

    @pytest.mark.parametrize(
        "text",
        [
            "How many distinct tail numbers are recorded?",
            "How many distinct aircraft are recorded?",
            "How many times did the committee meet?",
            "How many documents mention flights?",
            "How many distinct airports are recorded?",
        ],
    )
    def test_other_counts_are_not_flight_questions(self, text):
        assert parse_record_question(text, "") is None

    @pytest.mark.parametrize(
        "text",
        [
            "How many flights of stairs does the hangar have?",
            "How many times did the pilot fly?",
            "How many times did the bird fly?",
        ],
    )
    def test_a_flight_word_with_another_subject_is_no_flight_question(self, text):
        assert parse_record_question(text, "") is None

    def test_a_classifier_noun_that_is_a_unit_of_measure_is_no_flight_question(self):
        assert parse_record_question("Count the flights of stairs", "flights of stairs") is None

    def test_the_classifier_noun_stands_in_when_the_question_has_no_how_many(self):
        parsed = _ask("Count the flights N123AB made in March 2026", noun="flights")
        assert parsed.filters.aircraft == {"N123AB"}
        assert parsed.filters.date == DateParts(2026, 3, None)

    def test_no_noun_and_no_how_many_is_no_flight_question(self):
        assert parse_record_question("Count the flights", "") is None

    def test_filters_of_a_full_question(self):
        parsed = _ask("How many flights did n-123ab make from KSFO to klax on March 14, 2026?")
        assert parsed.filters == FlightFilters(
            aircraft=frozenset({"N123AB"}),
            origin="KSFO",
            destination="KLAX",
            date=DateParts(2026, 3, 14),
        )

    @pytest.mark.parametrize(
        ("text", "origin", "destination"),
        [
            ("How many flights landed at KLAX?", "", "KLAX"),
            ("How many flights departed from KSEA?", "KSEA", ""),
            ("How many flights left KSEA?", "KSEA", ""),
            ("How many flights arrived at KLAX?", "", "KLAX"),
            ("How many flights flew into KLAX from KSFO?", "KSFO", "KLAX"),
            ("How many flights went from KSFO to KLAX?", "KSFO", "KLAX"),
        ],
    )
    def test_airports_are_bound_by_the_word_before_them(self, text, origin, destination):
        parsed = _ask(text)
        assert (parsed.filters.origin, parsed.filters.destination) == (origin, destination)

    def test_a_lowercase_word_that_looks_like_an_airport_is_no_airport(self):
        assert _ask("How many flights keep going?").filters == FlightFilters()

    def test_an_airport_with_no_role_declines(self):
        parsed = parse_record_question("How many flights at KSFO?", "")
        assert parsed == RecordDecline("KSFO")

    def test_two_origins_decline(self):
        parsed = parse_record_question("How many flights from KSFO or from KSEA?", "")
        assert parsed == RecordDecline("KSEA")

    def test_a_range_is_inclusive_and_borrows_the_year_and_month(self):
        parsed = _ask("How many flights happened between 1 March and 15 March 2026?")
        assert parsed.filters.span == ("2026-03-01", "2026-03-15")
        assert parsed.filters.date is None

    def test_a_range_given_backwards_declines(self):
        parsed = parse_record_question("How many flights between 15 March and 1 March 2026?", "")
        assert isinstance(parsed, RecordDecline)
        assert parsed.filter_text.startswith("between 15 March")

    def test_a_range_without_two_dates_declines_naming_it(self):
        parsed = parse_record_question("How many flights between last week and yesterday?", "")
        assert parsed == RecordDecline("between last week and yesterday")

    def test_airports_joined_by_between_decline_naming_them(self):
        parsed = parse_record_question("How many flights between KSFO and KLAX?", "")
        assert parsed == RecordDecline("KSFO and KLAX")

    def test_two_dates_outside_a_range_decline(self):
        parsed = parse_record_question("How many flights in March 2026 and April 2026?", "")
        assert isinstance(parsed, RecordDecline)
        assert parsed.filter_text.startswith("March 2026")

    def test_a_day_the_calendar_lacks_declines(self):
        parsed = parse_record_question("How many flights on 2026-02-30?", "")
        assert parsed == RecordDecline("2026-02-30")

    @pytest.mark.parametrize(
        ("text", "named"),
        [
            ("How many flights did N123AB make last month?", "last month"),
            ("How many flights were flown before March 2026 ended?", "ended"),
            ("How many flights since the audit?", "since"),
        ],
    )
    def test_a_time_filter_it_cannot_read_declines_naming_it(self, text, named):
        parsed = parse_record_question(text, "")
        assert isinstance(parsed, RecordDecline)
        assert named in parsed.filter_text or parsed.filter_text.startswith(named)

    def test_a_decline_names_only_its_first_words(self):
        parsed = parse_record_question("How many flights since " + "very " * 40 + "long?", "")
        assert isinstance(parsed, RecordDecline)
        assert len(parsed.filter_text) <= 40

    def test_grouping_by_aircraft(self):
        assert _ask("How many flights did each aircraft make?").by_aircraft
        assert _ask("How many flights per aircraft?").by_aircraft
        assert not _ask("How many flights did N123AB make?").by_aircraft

    def test_another_grouping_declines(self):
        assert parse_record_question("How many flights did each pilot make?", "") == RecordDecline(
            "each pilot"
        )

    def test_an_aircraft_count_declines_a_grouping(self):
        parsed = parse_record_question("How many aircraft flew each month?", "")
        assert parsed == RecordDecline("each month")

    def test_the_decline_message_names_the_filter(self):
        message = decline_message(RecordDecline("last month"))
        assert "'last month'" in message
        assert message.startswith("I did not count")


class TestCount:
    ROWS: ClassVar[list[tuple[str, str, int]]] = [
        _row("2026-03-14", "N123AB", "KSFO", "KLAX", "0837", "log", 0),
        _row("2026-03-14", "N123AB", "KSFO", "KLAX", "", "incident", 0),
        _row("2026-03-14", "N123AB", "KLAX", "KLAS", "1210", "log", 0),
        _row("2026-03-03", "N123AB", "KSFO", "KLAX", "", "log", 0),
        _row("2025-03-05", "N123AB", "KSFO", "KLAX", "", "old", 0),
        _row("2026-03-07", "N456CD", "KSEA", "KPDX", "", "log2", 0),
        ("2026-04-20|N456CD|||", "note", 0),
        ("2026-03-14|N456CD|||", "note2", 0),
    ]

    def _answer(self, text, rows=None, noun=""):
        return answer_record_question(self.ROWS if rows is None else rows, _ask(text, noun))

    def test_distinct_flights_dedupe_a_flight_told_twice(self):
        answer = self._answer("How many flights did N123AB make on March 14, 2026?")
        assert answer.splitlines()[0] == "2 flights for N123AB on 2026-03-14."

    def test_a_month_without_a_year_sums_and_splits_by_year(self):
        answer = self._answer("How many flights did N123AB make in March?")
        assert answer.splitlines()[:2] == [
            "4 flights for N123AB in March.",
            "By year: 1 in 2025, 3 in 2026.",
        ]

    def test_a_month_with_one_year_has_no_split(self):
        answer = self._answer("How many flights were flown in March 2026?")
        assert answer.splitlines()[0] == "4 flights in March 2026."
        assert "By year" not in answer

    def test_a_year_filter(self):
        answer = self._answer("How many flights were flown in 2025?")
        assert answer.splitlines()[0] == "1 flight in 2025."

    def test_a_day_without_a_year(self):
        answer = self._answer("How many flights were flown on March 14?")
        assert answer.splitlines()[0] == "2 flights on March 14."

    def test_a_range_is_inclusive(self):
        answer = self._answer("How many flights between 3 March and 7 March 2026?")
        assert answer.splitlines()[0] == "2 flights between 2026-03-03 and 2026-03-07."

    def test_route_filters(self):
        answer = self._answer("How many flights went from KSFO to KLAX?")
        assert answer.splitlines()[0] == "3 flights from KSFO to KLAX."

    def test_a_zero_names_the_aircraft(self):
        answer = self._answer("How many flights did N24GH make?")
        assert answer.splitlines()[0] == "0 flights for N24GH."

    def test_aircraft_that_flew_are_counted_distinct(self):
        answer = self._answer("How many aircraft flew in March 2026?")
        assert answer.splitlines()[0] == "2 aircraft flew in March 2026."

    def test_flights_per_aircraft(self):
        answer = self._answer("How many flights did each aircraft make?")
        assert answer.splitlines()[:3] == ["Flights per aircraft:", "  N123AB: 4", "  N456CD: 1"]

    def test_flights_per_aircraft_with_no_flights_says_zero(self):
        answer = self._answer("How many flights did each aircraft make in 1999?")
        assert answer.splitlines()[0] == "0 flights in 1999."

    def test_unrouted_mentions_are_counted_apart_and_named(self):
        answer = self._answer("How many flights did N456CD make in April 2026?")
        lines = answer.splitlines()
        assert lines[0] == "0 flights for N456CD in April 2026."
        assert lines[1] == "1 more mention has no route and is not counted."

    def test_an_unrouted_mention_of_a_counted_day_is_not_a_second_flight(self):
        rows = [
            _row("2026-03-14", "N456CD", "KSEA", "KDEN"),
            ("2026-03-14|N456CD|||", "note", 0),
        ]
        answer = self._answer("How many flights did N456CD make?", rows)
        assert answer.splitlines()[:2] == ["1 flight for N456CD.", DISCLOSURE]

    def test_several_unrouted_mentions_use_the_plural(self):
        rows = [("2026-04-20|N1|||", "a", 0), ("2026-04-21|N1|||", "b", 0)]
        answer = self._answer("How many flights did N1 make?", rows)
        assert "2 more mentions have no route and are not counted." in answer

    def test_unrouted_mentions_are_not_named_under_a_route_filter(self):
        answer = self._answer("How many flights went from KSFO to KLAX in April 2026?")
        assert "no route" not in answer

    def test_legs_without_a_time_count_by_row_and_say_so(self):
        rows = [_row("2026-03-14", "N1", chunk=0), _row("2026-03-14", "N1", chunk=0)]
        answer = self._answer("How many flights did N1 make?", rows)
        assert answer.splitlines()[0] == "2 flights for N1."
        assert "1 route has more than one leg on a day with no departure time" in answer

    def test_legs_with_different_times_are_separate_flights(self):
        rows = [_row("2026-03-14", "N1", time="0800"), _row("2026-03-14", "N1", time="1400")]
        answer = self._answer("How many flights did N1 make?", rows)
        assert answer.splitlines()[0] == "2 flights for N1."
        assert "no departure time" not in answer

    def test_two_routes_sharing_legs_use_the_plural(self):
        rows = [
            _row("2026-03-14", "N1", chunk=0),
            _row("2026-03-14", "N1", chunk=0),
            _row("2026-03-15", "N1", chunk=0),
            _row("2026-03-15", "N1", chunk=0),
        ]
        answer = self._answer("How many flights did N1 make?", rows)
        assert "2 routes have more than one leg on a day" in answer

    def test_a_flight_told_in_two_chunks_is_one_flight(self):
        rows = [_row("2026-03-14", "N1", source="a"), _row("2026-03-14", "N1", source="b")]
        assert self._answer("How many flights did N1 make?", rows).startswith("1 flight for N1.")

    def test_no_flight_rows_says_flights_are_not_extracted(self):
        answer = self._answer("How many flights did N1 make?", [])
        assert answer == MISSING_RECORDS
        assert "flight records" in answer

    def test_the_advice_for_an_index_without_flight_rows_is_a_rebuild(self):
        assert "`lilbee rebuild`" in MISSING_RECORDS
        assert "Run a sync" not in MISSING_RECORDS

    def test_an_untimed_mention_of_a_timed_flight_is_the_same_flight(self):
        rows = [_row("2026-03-03", "N1", time="0800", chunk=0), _row("2026-03-03", "N1", chunk=0)]
        answer = self._answer("How many flights did N1 make?", rows)
        assert answer.splitlines()[0] == "1 flight for N1."
        assert "no departure time" not in answer

    def test_every_answer_states_what_it_counts_from(self):
        assert self._answer("How many flights were flown?").splitlines()[-1] == DISCLOSURE


@pytest.fixture()
def searcher(tmp_path):
    config = cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb_flights"})
    store = Store(config)
    return Searcher(config, MagicMock(), store, MagicMock(), MagicMock(), MagicMock()), store


def _index(store, docs, schema):
    for source in docs:
        store.upsert_source(source, f"hash-{source}", 1)
    chunks = [_chunk(text, source) for source, text in docs.items()]
    store.add_entities(extract_entities(chunks, schema))
    save_schema(schema, store, applied=True, source_count=len(docs))


LOGBOOK = (
    "Date Aircraft From To Off\n"
    "2026-03-03  N123AB  KSFO  KLAX  0800\n"
    "2026-03-03  N123AB  KLAX  KSFO  1500\n"
    "2026-03-14  N123AB  KSFO  KLAX  0800\n"
)
INCIDENT = "On 14 March 2026 aircraft N123AB departed KSFO for KLAX. A bird hit it.\n"
ROSTER = "FLEET ROSTER N123AB, N456CD, N24GH.\n"


class TestRoutedFlightQuestions:
    def test_a_flight_count_is_records_not_tail_numbers(self, searcher):
        route, store = searcher
        schema = EntitySchema(types=[TAIL])
        _index(store, {"log.txt": LOGBOOK, "incident.txt": INCIDENT, "roster.txt": ROSTER}, schema)
        answer = route.route_direct_answer("How many distinct flights are recorded?")
        assert answer.splitlines()[0] == "3 flights."

    def test_a_filtered_count(self, searcher):
        route, store = searcher
        _index(store, {"log.txt": LOGBOOK, "incident.txt": INCIDENT}, NO_TYPES)
        answer = route.route_direct_answer("How many flights did N123AB make in March 2026?")
        assert answer.splitlines()[0] == "3 flights for N123AB in March 2026."

    def test_an_aircraft_with_no_flight_gets_zero(self, searcher):
        route, store = searcher
        _index(store, {"log.txt": LOGBOOK, "roster.txt": ROSTER}, NO_TYPES)
        answer = route.route_direct_answer("How many flights did N24GH make?")
        assert answer.splitlines()[0] == "0 flights for N24GH."

    def test_an_unreadable_filter_declines_by_name(self, searcher):
        route, store = searcher
        _index(store, {"log.txt": LOGBOOK}, NO_TYPES)
        answer = route.route_direct_answer("How many flights did N123AB make last month?")
        assert "'last month'" in answer

    def test_an_index_with_no_flight_rows_says_so(self, searcher):
        route, store = searcher
        _index(store, {"roster.txt": ROSTER}, NO_TYPES)
        assert route.route_direct_answer("How many flights did N123AB make?") == MISSING_RECORDS

    def test_a_classifier_that_calls_flights_a_distinct_type_gets_the_record_count(self, searcher):
        route, store = searcher
        route._config = route._config.model_copy(update={"intent_llm": True})
        route._provider.chat.return_value = SimpleNamespace(
            text='{"kind": "distinct_type", "noun": "flights"}'
        )
        _index(store, {"log.txt": LOGBOOK}, EntitySchema(types=[TAIL]))
        answer = route.route_direct_answer("Count the flights N123AB made in March 2026")
        assert answer.splitlines()[0] == "3 flights for N123AB in March 2026."

    def test_distinct_tail_numbers_are_still_counted_as_entities(self, searcher):
        route, store = searcher
        _index(store, {"log.txt": LOGBOOK, "roster.txt": ROSTER}, EntitySchema(types=[TAIL]))
        answer = route.route_direct_answer("How many distinct tail numbers are recorded?")
        assert answer.startswith("Exact scan of the extracted records: 3 distinct tail number")

    def test_routing_off_routes_nothing(self, searcher):
        route, store = searcher
        route._config = route._config.model_copy(update={"intent_routing": False})
        _index(store, {"log.txt": LOGBOOK}, NO_TYPES)
        assert route.route_direct_answer("How many flights did N123AB make?") is None

    def test_the_per_aircraft_phrasing_routes_to_records(self, searcher):
        route, store = searcher
        _index(store, {"log.txt": LOGBOOK}, NO_TYPES)
        answer = route.route_direct_answer("How many flights per aircraft?")
        assert answer.splitlines()[:2] == ["Flights per aircraft:", "  N123AB: 3"]


class TestEntityRecordsScan:
    def test_returns_rows_of_one_type_with_their_chunk(self, searcher):
        _, store = searcher
        _index(store, {"log.txt": LOGBOOK, "roster.txt": ROSTER}, EntitySchema(types=[TAIL]))
        rows = store.entity_records(FLIGHT_ROWS)
        assert sorted(value for value, _, _ in rows) == [
            "2026-03-03|N123AB|KLAX|KSFO|1500",
            "2026-03-03|N123AB|KSFO|KLAX|0800",
            "2026-03-14|N123AB|KSFO|KLAX|0800",
        ]
        assert {chunk for _, _, chunk in rows} == {0}
        assert len({source for _, source, _ in rows}) == 1

    def test_no_table_gives_no_rows(self, searcher):
        _, store = searcher
        assert store.entity_records(FLIGHT_ROWS) == []


FLIGHT_NUMBER = EntityType(
    name="flight",
    kind=ExtractorKind.REGEX,
    pattern=r"\b[A-Z]{2}\d{3}\b",
    synonyms=["flight number"],
)
FLIGHT_NUMBER_DOCS = {"ops.txt": "UA123 and UA456 were delayed.\n", "log.txt": LOGBOOK}


class TestSchemaTypeNamedFlight:
    """A schema type that is itself called flight keeps its own answers."""

    def test_a_distinct_count_counts_the_schema_type(self, searcher):
        route, store = searcher
        _index(store, FLIGHT_NUMBER_DOCS, EntitySchema(types=[FLIGHT_NUMBER]))
        answer = route.route_direct_answer("How many distinct flights are there?")
        assert answer == (
            "Exact scan of the extracted records: 2 distinct flight values, across 2 mentions."
        )

    @pytest.mark.parametrize("text", ["How many flights?", "How many flights did N123AB make?"])
    def test_a_count_the_schema_type_cannot_answer_is_declined_as_before(self, searcher, text):
        route, store = searcher
        _index(store, FLIGHT_NUMBER_DOCS, EntitySchema(types=[FLIGHT_NUMBER]))
        answer = route.route_direct_answer(text)
        assert "Countable entity types in this index: flight." in answer
        assert "flight records" not in answer

    def test_flight_rows_never_join_the_schema_type_of_the_same_name(self, searcher):
        _, store = searcher
        _index(store, FLIGHT_NUMBER_DOCS, EntitySchema(types=[FLIGHT_NUMBER]))
        assert store.entity_value_counts("flight") == (2, 2)
        assert len(store.entity_records(FLIGHT_ROWS)) == 3

    def test_a_type_named_flight_resolves_by_its_name(self):
        assert EntitySchema(types=[FLIGHT_NUMBER]).type_for_noun("flights") is FLIGHT_NUMBER


class TestOtherSubjectsGiveTheBaseAnswer:
    @pytest.mark.parametrize(
        "text",
        [
            "How many flights of stairs does the hangar have?",
            "How many times did the pilot fly?",
        ],
    )
    def test_the_question_is_declined_as_before(self, searcher, text):
        route, store = searcher
        _index(store, {"log.txt": LOGBOOK}, NO_TYPES)
        answer = route.route_direct_answer(text)
        assert answer.startswith("Answering that count needs structured records")


class TestRowAndSentenceOfOneFlight:
    def test_a_timed_row_and_its_summary_sentence_are_one_flight(self, searcher):
        route, store = searcher
        text = (
            "2026-03-03 N123AB KSFO KLAX 0800\n"
            "On 3 March 2026 aircraft N123AB departed KSFO for KLAX.\n"
        )
        _index(store, {"log.txt": text}, NO_TYPES)
        answer = route.route_direct_answer("How many flights did N123AB make?")
        assert answer.splitlines()[0] == "1 flight for N123AB."
        assert "no departure time" not in answer

    def test_an_untimed_row_and_its_summary_sentence_are_one_flight(self, searcher):
        route, store = searcher
        text = (
            "2026-03-03 N123AB KSFO KLAX\nOn 3 March 2026 aircraft N123AB departed KSFO for KLAX.\n"
        )
        _index(store, {"log.txt": text}, NO_TYPES)
        answer = route.route_direct_answer("How many flights did N123AB make?")
        assert answer.splitlines()[0] == "1 flight for N123AB."
        assert "no departure time" not in answer
