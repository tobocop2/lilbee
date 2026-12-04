"""Acceptance rows for a count of flights: a hand-written corpus of 19 flights, asked three ways.

The oracle is the hand list in ``FLIGHTS``. Each question carries its hand count as a literal,
and a test checks that literal against the count derived from the list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lilbee.core.config import cfg
from lilbee.data.store import Store
from lilbee.retrieval.entities import EntitySchema, EntityType, ExtractorKind, save_schema
from lilbee.retrieval.entities.extractor import extract_entities
from lilbee.retrieval.query.searcher import Searcher

Flight = tuple[str, str, str, str]

# (date, aircraft, origin, destination): 19 distinct flights.
FLIGHTS: list[Flight] = [
    ("2025-03-05", "N123AB", "KSFO", "KLAX"),
    ("2025-03-19", "N123AB", "KLAX", "KSFO"),
    ("2026-02-10", "N123AB", "KSFO", "KSEA"),
    ("2026-02-24", "N123AB", "KSEA", "KSFO"),
    ("2026-03-03", "N123AB", "KSFO", "KLAX"),
    ("2026-03-03", "N123AB", "KLAX", "KSFO"),
    ("2026-03-14", "N123AB", "KSFO", "KLAX"),
    ("2026-03-14", "N123AB", "KLAX", "KLAS"),
    ("2026-03-21", "N123AB", "KLAS", "KSFO"),
    ("2026-03-28", "N123AB", "KSFO", "KLAX"),
    ("2026-03-07", "N456CD", "KSEA", "KPDX"),
    ("2026-03-07", "N456CD", "KPDX", "KSEA"),
    ("2026-03-18", "N456CD", "KSEA", "KDEN"),
    ("2026-04-02", "N456CD", "KDEN", "KSEA"),
    ("2026-04-01", "N789EF", "KDEN", "KPHX"),
    ("2026-04-08", "N789EF", "KPHX", "KDEN"),
    ("2026-04-15", "N789EF", "KDEN", "KPHX"),
    ("2026-04-22", "N789EF", "KPHX", "KSAN"),
    ("2026-03-11", "N90JK", "KSAN", "KLAX"),
]
ROSTER = ["N123AB", "N456CD", "N789EF", "N24GH", "N90JK"]
MONTHS = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]  # fmt: skip


def _prose_date(iso: str) -> str:
    year, month, day = iso.split("-")
    return f"{int(day)} {MONTHS[int(month) - 1]} {year}"


def _logbook(tail: str, title: str, rows: list[Flight]) -> str:
    lines = [f"FLIGHT LOGBOOK - {tail} - {title}", "Date        Aircraft  From  To    Off"]
    for index, (date, aircraft, origin, dest) in enumerate(rows):
        off = 800 + 37 * index
        lines.append(f"{date}  {aircraft:<8}  {origin}  {dest}  {off:04d}")
    return "\n".join(lines) + "\nPilot in command signature on file.\n"


def _flights_of(tail: str, prefix: str) -> list[Flight]:
    return [f for f in FLIGHTS if f[1] == tail and f[0].startswith(prefix)]


def _incident(ref: str, flight: Flight, detail: str) -> str:
    date, tail, origin, dest = flight
    return (
        f"INCIDENT SUMMARY {ref}. On {_prose_date(date)} aircraft {tail} departed {origin} for "
        f"{dest}. {detail} The aircraft landed at {dest} and was inspected.\n"
    )


LOGBOOKS = [
    ("N123AB", "2025-03"),
    ("N123AB", "2026-02"),
    ("N123AB", "2026-03"),
    ("N456CD", "2026-03"),
    ("N456CD", "2026-04"),
    ("N789EF", "2026-04"),
]


def _book(tail: str, prefix: str) -> str:
    year, month = prefix.split("-")
    return _logbook(tail, f"{MONTHS[int(month) - 1]} {year}", _flights_of(tail, prefix))


DOCUMENTS: dict[str, str] = {
    **{f"logbook-{tail}-{prefix}.txt": _book(tail, prefix) for tail, prefix in LOGBOOKS},
    "incident-IS-26-0314.txt": _incident(
        "IS-26-0314", ("2026-03-14", "N123AB", "KSFO", "KLAX"), "A bird strike hit the windshield."
    ),
    "incident-IS-26-0318.txt": _incident(
        "IS-26-0318", ("2026-03-18", "N456CD", "KSEA", "KDEN"), "The crew reported a rough engine."
    ),
    "incident-IS-26-0311.txt": _incident(
        "IS-26-0311", ("2026-03-11", "N90JK", "KSAN", "KLAX"), "A cabin door light came on."
    ),
    "maintenance-N24GH.txt": (
        "MAINTENANCE NOTE. N24GH remains in hangar 3 at KSFO for its annual inspection. "
        "Parts are on order. The aircraft has not flown this quarter.\n"
    ),
    "maintenance-N123AB-100h.txt": (
        "MAINTENANCE NOTE 30 March 2026. N123AB completed its 100-hour inspection at KSFO and "
        "returned to service the same day. No flight was made.\n"
    ),
    "fleet-roster.txt": (
        "FLEET ROSTER 2026. N123AB (Cessna 182), N456CD (Piper PA-28), N789EF (Cessna 172), "
        "N24GH (Beech A36), N90JK (Cirrus SR22).\n"
    ),
}
PARTIAL_DOCUMENT = {
    "charter-note-2026-04-20.txt": (
        "CHARTER NOTE 20 April 2026. N789EF flew a charter to Phoenix. Route not logged.\n"
    )
}

_DATE = (
    r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2} (?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December) \d{4}\b"
)


def _schema(*, tail_synonyms: list[str] | None) -> EntitySchema:
    types = []
    if tail_synonyms is not None:
        types.append(
            EntityType(
                name="tail_number",
                kind=ExtractorKind.REGEX,
                pattern=r"\bN\d{1,5}[A-Z]{0,2}\b",
                synonyms=tail_synonyms,
            )
        )
    day = EntityType(name="date", kind=ExtractorKind.REGEX, pattern=_DATE, synonyms=["dates"])
    types.append(day)
    airport = r"\bK[A-Z]{3}\b"
    types.append(
        EntityType(name="airport", kind=ExtractorKind.REGEX, pattern=airport, synonyms=["airports"])
    )
    return EntitySchema(types=types)


# A: "flight" is no synonym of the tail-number type. B: it is (the reported state). C: no tail type.
SCHEMAS = {
    "A": ["tail number", "aircraft", "registration"],
    "B": ["tail number", "aircraft", "registration", "flight"],
    "C": None,
}


def _build(tmp_path, name, schema_key, extra=None, **cfg_updates):
    config = cfg.model_copy(update={"lancedb_dir": tmp_path / f"lancedb_{name}", **cfg_updates})
    store = Store(config)
    docs = {**DOCUMENTS, **(extra or {})}
    records = [
        {
            "source": source, "content_type": "text", "chunk_type": "raw",
            "page_start": 0, "page_end": 0, "line_start": 0, "line_end": 0,
            "chunk": text, "chunk_index": 0, "vector": [0.1] * config.embedding_dim,
        }
        for source, text in sorted(docs.items())
    ]  # fmt: skip
    store.add_chunks(records)
    for source in docs:
        store.upsert_source(source, f"hash-{source}", 1)
    schema = _schema(tail_synonyms=SCHEMAS[schema_key])
    store.add_entities(extract_entities(records, schema))
    save_schema(schema, store, applied=True, source_count=len(records))
    return Searcher(config, MagicMock(), store, MagicMock(), MagicMock(), MagicMock())


@pytest.fixture(scope="module")
def searchers(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("flight_acceptance")
    return {key: _build(tmp_path, key, key) for key in SCHEMAS}


_NOISE = [
    re.compile(r"\bN\d{1,5}[A-Z]{0,2}\b", re.IGNORECASE),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(rf"\b\d{{1,2}}\s+(?:{'|'.join(MONTHS)})\s+\d{{4}}\b", re.IGNORECASE),
    re.compile(rf"\b(?:{'|'.join(MONTHS)})\s+\d{{1,2}},?\s+\d{{4}}\b", re.IGNORECASE),
    re.compile(rf"\b(?:{'|'.join(MONTHS)})\s+\d{{4}}\b", re.IGNORECASE),
    re.compile(r"\b(?:19|20)\d{2}\b"),
]


def claimed_count(answer: str) -> int | None:
    """The first standalone integer of the answer once dates and tail numbers are removed."""
    for pattern in _NOISE:
        answer = pattern.sub(" ", answer)
    match = re.search(r"(?<![\w.-])(\d+)(?![\w-])", answer)
    return int(match.group(1)) if match else None


def _per_aircraft(answer: str) -> dict[str, int]:
    return {
        m.group(1).upper(): int(m.group(2))
        for m in re.finditer(r"^\s*(\S+):\s+(\d+)\s*$", answer, re.MULTILINE)
    }


def _n(tail: str = "", date: str = "", origin: str = "", dest: str = "") -> int:
    """The distinct flights of the hand list that match every given field prefix."""
    return len(
        {
            f
            for f in FLIGHTS
            if f[1].startswith(tail)
            and f[0].startswith(date)
            and f[2].startswith(origin)
            and f[3].startswith(dest)
        }
    )


@dataclass(frozen=True)
class Row:
    qid: str
    text: str
    hand: int
    derived: int
    schemas: tuple[str, ...] = ("A", "B", "C")


_MARCH_N123AB = len({f for f in FLIGHTS if f[1] == "N123AB" and f[0][5:7] == "03"})
_MARCH_FIRST_HALF = len({f for f in FLIGHTS if "2026-03-01" <= f[0] <= "2026-03-15"})
_FLEW_IN_MARCH = len({f[1] for f in FLIGHTS if f[0].startswith("2026-03")})
_DOCS_WITH_N123AB = sum("N123AB" in text for text in DOCUMENTS.values())
_AIRPORTS = len({code for f in FLIGHTS for code in f[2:]})

ROWS = [
    Row("Q01", "How many flights did N123AB make in March 2026?", 6, _n("N123AB", "2026-03")),
    Row("Q02", "How many flights did N123AB make in February 2026?", 2, _n("N123AB", "2026-02")),
    Row("Q03", "How many flights did N123AB make in 2026?", 8, _n("N123AB", "2026")),
    Row("Q04", "How many flights did N456CD make in March 2026?", 3, _n("N456CD", "2026-03")),
    Row("Q05", "How many flights did N789EF make in April 2026?", 4, _n("N789EF", "2026-04")),
    Row("Q06", "How many flights did N90JK make?", 1, _n("N90JK")),
    Row("Q07", "How many flights did N24GH make?", 0, _n("N24GH")),
    Row("Q08", "How many flights did N456CD make in 2025?", 0, _n("N456CD", "2025")),
    Row("Q09", "How many times did N123AB fly?", 10, _n("N123AB")),
    Row("Q10", "How many flights were flown in March 2026?", 10, _n(date="2026-03")),
    Row("Q11", "How many flights were flown in April 2026?", 5, _n(date="2026-04")),
    Row("Q12", "How many distinct flights are recorded?", 19, _n()),
    Row("Q13", "How many unique flights are there?", 19, _n()),
    Row("Q14", "How many different flights were flown?", 19, _n()),
    Row("Q15", "How many flights went from KSFO to KLAX?", 4, _n(origin="KSFO", dest="KLAX")),
    Row("Q16", "How many flights landed at KLAX?", 5, _n(dest="KLAX")),
    Row("Q17", "How many flights departed from KSEA?", 3, _n(origin="KSEA")),
    Row(
        "Q18", "How many flights did N123AB make on March 14, 2026?", 2, _n("N123AB", "2026-03-14")
    ),
    Row("Q19", "How many flights did N123AB make on 2026-03-03?", 2, _n("N123AB", "2026-03-03")),
    Row("Q20", "How many aircraft flew in March 2026?", 3, _FLEW_IN_MARCH),
    Row("Q21", "How many different aircraft have flown?", 4, len({f[1] for f in FLIGHTS})),
    Row("Q23", "How many flights did N123AB make in March?", 8, _MARCH_N123AB),
    Row(
        "Q24", "How many flights happened between 1 March and 15 March 2026?", 7, _MARCH_FIRST_HALF
    ),
    # Controls: answers about entities and documents that the flight count must not change.
    Row("C01", "How many distinct tail numbers are recorded?", 5, len(ROSTER), ("A", "B")),
    Row("C02", "How many documents mention N123AB?", 6, _DOCS_WITH_N123AB),
    Row("C03", "How many documents are there?", 12, len(DOCUMENTS)),
    Row("C04", "How many distinct airports are recorded?", 8, _AIRPORTS),
]
PER_AIRCRAFT = {"N123AB": 10, "N456CD": 4, "N789EF": 4, "N90JK": 1}


def test_the_hand_counts_equal_the_counts_derived_from_the_list():
    assert ROWS
    assert [(row.qid, row.derived) for row in ROWS] == [(row.qid, row.hand) for row in ROWS]
    assert {tail: _n(tail) for tail in PER_AIRCRAFT} == PER_AIRCRAFT


@pytest.mark.parametrize(
    ("row", "key"),
    [(row, key) for row in ROWS for key in row.schemas],
    ids=lambda value: value.qid if isinstance(value, Row) else value,
)
def test_each_question_is_answered_with_its_hand_count(searchers, row, key):
    answer = searchers[key].route_direct_answer(row.text)
    assert answer is not None
    assert claimed_count(answer) == row.hand, answer
    assert "may not be the same quantity" not in answer


@pytest.mark.parametrize("key", list(SCHEMAS))
def test_flights_per_aircraft(searchers, key):
    answer = searchers[key].route_direct_answer("How many flights did each aircraft make?")
    assert _per_aircraft(answer) == PER_AIRCRAFT


def test_a_month_without_a_year_gives_the_split(searchers):
    answer = searchers["B"].route_direct_answer("How many flights did N123AB make in March?")
    assert "By year: 2 in 2025, 6 in 2026." in answer


def test_a_roster_holds_an_aircraft_that_never_flew(searchers):
    answer = searchers["B"].route_direct_answer("How many different aircraft have flown?")
    assert claimed_count(answer) == len(ROSTER) - 1


@pytest.mark.parametrize(
    ("text", "hand"),
    [
        ("How many flights did N789EF make in April 2026?", 4),
        ("How many flights were flown in April 2026?", 5),
    ],
)
def test_a_flight_without_a_route_is_named_and_not_counted(tmp_path, text, hand):
    searcher = _build(tmp_path, "P", "B", PARTIAL_DOCUMENT)
    answer = searcher.route_direct_answer(text)
    assert claimed_count(answer) == hand
    assert "1 more mention has no route and is not counted" in answer


def test_routing_off_routes_no_question(tmp_path):
    searcher = _build(tmp_path, "OFF", "B", intent_routing=False)
    assert [row.qid for row in ROWS if searcher.route_direct_answer(row.text) is not None] == []


def test_a_classifier_that_calls_flights_a_distinct_type_never_gets_the_tail_number_count(tmp_path):
    searcher = _build(tmp_path, "LLM", "B", intent_llm=True)
    searcher._provider.chat.return_value = SimpleNamespace(
        text='{"kind": "distinct_type", "noun": "flights"}'
    )
    answer = searcher.route_direct_answer("Count the flights N123AB made in March 2026")
    assert claimed_count(answer) == 6
