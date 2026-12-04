#!/usr/bin/env python3
"""Acceptance for #1938: a count of flights is a count of distinct flight records.

Run inside a lilbee tree with its venv, no pytest and no model:

    ACC_OUT=<result file> PYTHONPATH=<tree>/src <tree>/.venv/bin/python 1938.py

The product code under test is the real count route (``Searcher.route_direct_answer``) over a
real ``Store`` filled by the real entity extractor. Nothing is mocked except the provider, the
embedder and the reranker, which the count route never calls.

The oracle is this file's own list of flights (``FLIGHTS``), written by hand. Every expected
count is also written as a literal in ``QUESTIONS`` and a row checks that the literal and the
count derived from ``FLIGHTS`` agree, so the oracle is checked against a hand count.

A distinct flight is a record keyed on (date, aircraft, origin, destination). Documents may
repeat a flight (a logbook row and an incident summary); the repeat is one flight.

Row kinds printed (one line each, tab-separated key=value):
    ROW oracle      the hand count equals the count derived from FLIGHTS
    ROW corpus      what the ingest produces for a flight today (entity rows per document)
    ROW q           one question on one schema variant: outcome at the base and the rule's expectation
    ROW alt         the "dedupe tail-number mentions by document" alternative against the truth
    ROW mode        an option mode (routing off, classifier on)
    SUMMARY         counts of rows by outcome
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

OUT = Path(os.environ.get("ACC_OUT", "/dev/stdout"))

# --- the oracle: every flight that happened, written by hand ---------------------------

# (date, aircraft, origin, destination). 19 distinct flights.
FLIGHTS: list[tuple[str, str, str, str]] = [
    ("2025-03-05", "N123AB", "KSFO", "KLAX"),
    ("2025-03-19", "N123AB", "KLAX", "KSFO"),
    ("2026-02-10", "N123AB", "KSFO", "KSEA"),
    ("2026-02-24", "N123AB", "KSEA", "KSFO"),
    ("2026-03-03", "N123AB", "KSFO", "KLAX"),
    ("2026-03-03", "N123AB", "KLAX", "KSFO"),  # same-day round trip: two flights
    ("2026-03-14", "N123AB", "KSFO", "KLAX"),
    ("2026-03-14", "N123AB", "KLAX", "KLAS"),  # same day, second leg, other route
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
ROSTER = ["N123AB", "N456CD", "N789EF", "N24GH", "N90JK"]  # N24GH never flew
MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]  # fmt: skip


def prose_date(iso: str) -> str:
    year, month, day = iso.split("-")
    return f"{int(day)} {MONTH_NAMES[int(month) - 1]} {year}"


def logbook(tail: str, title: str, rows: list[tuple[str, str, str, str]]) -> str:
    lines = [f"FLIGHT LOGBOOK - {tail} - {title}", "Date        Aircraft  From  To    Off   On    Hours"]
    for index, (date, aircraft, origin, dest) in enumerate(rows):
        off = 800 + 37 * index
        lines.append(f"{date}  {aircraft:<8}  {origin}  {dest}  {off:04d}  {off + 143:04d}  1.{index % 9 + 1}")
    lines.append("Pilot in command signature on file.")
    return "\n".join(lines) + "\n"


def flights_of(tail: str, prefix: str) -> list[tuple[str, str, str, str]]:
    return [f for f in FLIGHTS if f[1] == tail and f[0].startswith(prefix)]


def incident(ref: str, flight: tuple[str, str, str, str], detail: str) -> str:
    date, tail, origin, dest = flight
    return (
        f"INCIDENT SUMMARY {ref}. On {prose_date(date)} aircraft {tail} departed {origin} for "
        f"{dest}. {detail} The aircraft landed at {dest} and was inspected.\n"
    )


DOCUMENTS: dict[str, str] = {
    "logbook-N123AB-2025-03.txt": logbook("N123AB", "March 2025", flights_of("N123AB", "2025-03")),
    "logbook-N123AB-2026-02.txt": logbook("N123AB", "February 2026", flights_of("N123AB", "2026-02")),
    "logbook-N123AB-2026-03.txt": logbook("N123AB", "March 2026", flights_of("N123AB", "2026-03")),
    "logbook-N456CD-2026-03.txt": logbook("N456CD", "March 2026", flights_of("N456CD", "2026-03")),
    "logbook-N456CD-2026-04.txt": logbook("N456CD", "April 2026", flights_of("N456CD", "2026-04")),
    "logbook-N789EF-2026-04.txt": logbook("N789EF", "April 2026", flights_of("N789EF", "2026-04")),
    # The same flight as a logbook row, told again in prose: still one flight.
    "incident-IS-26-0314.txt": incident(
        "IS-26-0314", ("2026-03-14", "N123AB", "KSFO", "KLAX"), "A bird strike hit the left windshield on climb."
    ),
    "incident-IS-26-0318.txt": incident(
        "IS-26-0318", ("2026-03-18", "N456CD", "KSEA", "KDEN"), "The crew reported a rough running engine."
    ),
    # A flight that no logbook holds.
    "incident-IS-26-0311.txt": incident(
        "IS-26-0311", ("2026-03-11", "N90JK", "KSAN", "KLAX"), "A cabin door light came on in cruise."
    ),
    # Tail numbers with no flight in them.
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
# A flight with no route: a date and an aircraft, nothing else.
PARTIAL_DOCUMENT = (
    "charter-note-2026-04-20.txt",
    "CHARTER NOTE 20 April 2026. N789EF flew a charter to Phoenix for a client. Route not logged.\n",
)
PARTIAL_FLIGHT_COUNT = 1


# --- the schema variants: what induction may hand the count route -------------------------

_DATE = (
    r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2} (?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December) \d{4}\b"
)


def _types(*, tail_synonyms: list[str] | None, with_tail: bool = True):
    from lilbee.retrieval.entities.schema import EntityType, ExtractorKind

    types = []
    if with_tail:
        types.append(
            EntityType(
                name="tail_number",
                kind=ExtractorKind.REGEX,
                pattern=r"\bN\d{1,5}[A-Z]{0,2}\b",
                synonyms=tail_synonyms or [],
            )
        )
    types.append(EntityType(name="date", kind=ExtractorKind.REGEX, pattern=_DATE, synonyms=["dates"]))
    types.append(
        EntityType(name="airport", kind=ExtractorKind.REGEX, pattern=r"\bK[A-Z]{3}\b", synonyms=["airports"])
    )
    return types


SCHEMAS = {
    # A: a tail-number type whose synonyms do not include "flight".
    "A": dict(tail_synonyms=["tail number", "aircraft", "registration"]),
    # B: the type the issue reports: "flights" resolves to the tail-number type.
    "B": dict(tail_synonyms=["tail number", "aircraft", "registration", "flight"]),
    # C: induction found no tail-number type at all.
    "C": dict(tail_synonyms=None, with_tail=False),
}
HEADLINE = "B"

# --- the questions: the hand count is written before any run ---------------------------


@dataclass
class Q:
    qid: str
    text: str
    expect: int | dict[str, int] | None  # a count, a per-aircraft table, or None for a text rule
    hand: int | None  # the literal hand count; checked against the oracle
    derive: object = None  # a function over FLIGHTS giving the same count
    cls: str = "decided"  # decided | open | control
    note: str = ""
    must_say: str = ""  # a regex the answer must match, for text rules and disclosures
    variants: tuple[str, ...] = ("A", "B", "C")


def count(pred) -> int:
    return len({f for f in FLIGHTS if pred(f)})


def make_questions() -> list[Q]:
    t = lambda f: f[1]  # noqa: E731
    return [
        Q("Q01", "How many flights did N123AB make in March 2026?", 6, 6, lambda: count(lambda f: t(f) == "N123AB" and f[0].startswith("2026-03"))),
        Q("Q02", "How many flights did N123AB make in February 2026?", 2, 2, lambda: count(lambda f: t(f) == "N123AB" and f[0].startswith("2026-02"))),
        Q("Q03", "How many flights did N123AB make in 2026?", 8, 8, lambda: count(lambda f: t(f) == "N123AB" and f[0].startswith("2026"))),
        Q("Q04", "How many flights did N456CD make in March 2026?", 3, 3, lambda: count(lambda f: t(f) == "N456CD" and f[0].startswith("2026-03"))),
        Q("Q05", "How many flights did N789EF make in April 2026?", 4, 4, lambda: count(lambda f: t(f) == "N789EF" and f[0].startswith("2026-04"))),
        Q("Q06", "How many flights did N90JK make?", 1, 1, lambda: count(lambda f: t(f) == "N90JK"), note="only an incident summary holds it"),
        Q("Q07", "How many flights did N24GH make?", 0, 0, lambda: count(lambda f: t(f) == "N24GH"), note="in the roster and a maintenance note, no flight"),
        Q("Q08", "How many flights did N456CD make in 2025?", 0, 0, lambda: count(lambda f: t(f) == "N456CD" and f[0].startswith("2025")), note="a known aircraft, a year with no flight"),
        Q("Q09", "How many times did N123AB fly?", 10, 10, lambda: count(lambda f: t(f) == "N123AB")),
        Q("Q10", "How many flights were flown in March 2026?", 10, 10, lambda: count(lambda f: f[0].startswith("2026-03"))),
        Q("Q11", "How many flights were flown in April 2026?", 5, 5, lambda: count(lambda f: f[0].startswith("2026-04"))),
        Q("Q12", "How many distinct flights are recorded?", 19, 19, lambda: count(lambda f: True), note="reaches the tail-number proxy on schema B"),
        Q("Q13", "How many unique flights are there?", 19, 19, lambda: count(lambda f: True), note="reaches the tail-number proxy on schema B"),
        Q("Q14", "How many different flights were flown?", 19, 19, lambda: count(lambda f: True), note="reaches the tail-number proxy on schema B"),
        Q("Q15", "How many flights went from KSFO to KLAX?", 4, 4, lambda: count(lambda f: f[2] == "KSFO" and f[3] == "KLAX")),
        Q("Q16", "How many flights landed at KLAX?", 5, 5, lambda: count(lambda f: f[3] == "KLAX")),
        Q("Q17", "How many flights departed from KSEA?", 3, 3, lambda: count(lambda f: f[2] == "KSEA")),
        Q("Q18", "How many flights did N123AB make on March 14, 2026?", 2, 2, lambda: count(lambda f: t(f) == "N123AB" and f[0] == "2026-03-14"), note="two legs, one day; the logbook row and an incident summary tell the first leg"),
        Q("Q19", "How many flights did N123AB make on 2026-03-03?", 2, 2, lambda: count(lambda f: t(f) == "N123AB" and f[0] == "2026-03-03"), note="round trip: same date, same aircraft, two routes"),
        Q("Q20", "How many aircraft flew in March 2026?", 3, 3, lambda: len({f[1] for f in FLIGHTS if f[0].startswith("2026-03")})),
        Q("Q21", "How many different aircraft have flown?", 4, 4, lambda: len({f[1] for f in FLIGHTS}), note="the roster holds 5; N24GH never flew"),
        Q("Q22", "How many flights did each aircraft make?", {"N123AB": 10, "N456CD": 4, "N789EF": 4, "N90JK": 1}, None, None),
        Q("Q23", "How many flights did N123AB make in March?", 8, 8, lambda: count(lambda f: t(f) == "N123AB" and f[0][5:7] == "03"), cls="open", note="no year: March 2025 has 2 and March 2026 has 6; the issue does not say if the answer sums or splits"),
        Q("Q24", "How many flights happened between 1 March and 15 March 2026?", 7, 7, lambda: count(lambda f: "2026-03-01" <= f[0] <= "2026-03-15"), cls="open", note="a date range; the issue names a month and a day, not a range"),
        # Controls: today's answers that must not change.
        Q("C01", "How many distinct tail numbers are recorded?", 5, 5, lambda: len(ROSTER), cls="control", variants=("A", "B")),
        Q("C02", "How many documents mention N123AB?", 6, 6, lambda: sum("N123AB" in text for text in DOCUMENTS.values()), cls="control", note="docs: 3 logbooks, incident, maintenance, roster"),
        Q("C03", "How many documents are there?", 12, 12, lambda: len(DOCUMENTS), cls="control"),
        Q("C04", "How many distinct airports are recorded?", 8, 8, lambda: len({a for f in FLIGHTS for a in f[2:]}), cls="control"),
    ]


def hand_check(questions: list[Q]) -> list[str]:
    rows = []
    for q in questions:
        if q.derive is None or q.hand is None:
            continue
        derived = q.derive()
        if derived is None:
            continue
        rows.append(f"ROW\toracle\tq={q.qid}\thand={q.hand}\tderived={derived}\t{'PASS' if derived == q.hand else 'FAIL'}")
    per = {tail: len({f for f in FLIGHTS if f[1] == tail}) for tail in ("N123AB", "N456CD", "N789EF", "N90JK")}
    expect = next(q.expect for q in questions if q.qid == "Q22")
    rows.append(f"ROW\toracle\tq=Q22\thand={expect}\tderived={per}\t{'PASS' if per == expect else 'FAIL'}")
    return rows


# --- grading: independent of the code under test ------------------------------------------

_MONTH_RE = "|".join(MONTH_NAMES)
_NOISE = [
    re.compile(r"\bN\d{1,5}[A-Z]{0,2}\b", re.IGNORECASE),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(rf"\b\d{{1,2}}\s+(?:{_MONTH_RE})\s+\d{{4}}\b", re.IGNORECASE),
    re.compile(rf"\b(?:{_MONTH_RE})\s+\d{{1,2}},?\s+\d{{4}}\b", re.IGNORECASE),
    re.compile(rf"\b(?:{_MONTH_RE})\s+\d{{4}}\b", re.IGNORECASE),
    re.compile(r"\b(?:19|20)\d{2}\b"),
]
_PROXY_NOTE = re.compile(r"may not be the same quantity|closest extracted type", re.IGNORECASE)


def claimed_count(answer: str) -> int | None:
    """The first standalone integer of the answer once dates and tail numbers are removed."""
    text = answer
    for pattern in _NOISE:
        text = pattern.sub(" ", text)
    match = re.search(r"(?<![\w.-])(\d+)(?![\w-])", text)
    return int(match.group(1)) if match else None


def per_lines(answer: str) -> dict[str, int]:
    return {m.group(1).upper(): int(m.group(2)) for m in re.finditer(r"^\s*(\S+):\s+(\d+)\s*$", answer, re.MULTILINE)}


def grade(q: Q, answer: str | None) -> str:
    if answer is None:
        return "NOROUTE"
    proxy = bool(_PROXY_NOTE.search(answer))
    if isinstance(q.expect, dict):
        table = per_lines(answer)
        if not table:
            return "DECLINED"
        return "RIGHT" if all(table.get(k) == v for k, v in q.expect.items()) else "WRONG"
    claimed = claimed_count(answer)
    if claimed is None:
        return "DECLINED"
    if claimed != q.expect:
        return "WRONG"
    if proxy:
        return "PROXY_RIGHT_NUMBER"
    if q.must_say and not re.search(q.must_say, answer, re.IGNORECASE):
        return "UNDISCLOSED"
    return "RIGHT"


# --- the product under test -----------------------------------------------------------------


def build_searcher(workdir: Path, name: str, schema_key: str, extra_docs: dict[str, str] | None = None, **cfg_updates):
    from lilbee.core.config import cfg
    from lilbee.data.store import Store
    from lilbee.retrieval.entities.extractor import extract_entities
    from lilbee.retrieval.entities.schema import EntitySchema, save_schema
    from lilbee.retrieval.query.searcher import Searcher

    config = cfg.model_copy(update={"lancedb_dir": workdir / f"lancedb_{name}", **cfg_updates})
    store = Store(config)
    docs = dict(DOCUMENTS)
    docs.update(extra_docs or {})
    dim = config.embedding_dim
    records = []
    for index, (source, text) in enumerate(sorted(docs.items())):
        # Every document is under one chunk; the chunker is not under test.
        records.append(
            {
                "source": source, "content_type": "text", "chunk_type": "raw",
                "page_start": 0, "page_end": 0, "line_start": 0, "line_end": 0,
                "chunk": text, "chunk_index": 0, "vector": [0.1] * dim,
            }
        )  # fmt: skip
    store.add_chunks(records)
    for source in docs:
        store.upsert_source(source, f"hash-{source}", 1)
    schema = EntitySchema(types=_types(**SCHEMAS[schema_key]))
    rows = extract_entities(records, schema)
    store.add_entities(rows)
    save_schema(schema, store, applied=True, source_count=len(records))
    provider = mock.MagicMock()
    searcher = Searcher(config, provider, store, mock.MagicMock(), mock.MagicMock(), mock.MagicMock())
    return searcher, store, rows, provider


def short(text: str | None, limit: int = 150) -> str:
    return "None" if text is None else " ".join(text.split())[:limit].replace("\t", " ")


def main() -> int:
    out: list[str] = []
    questions = make_questions()
    out.extend(hand_check(questions))
    workdir = Path(tempfile.mkdtemp(prefix="acc1938-", dir=os.environ.get("TMPDIR") or None))
    searchers = {key: build_searcher(workdir, key, key) for key in SCHEMAS}
    summary: dict[str, dict[str, int]] = {}

    # What the ingest produces for a flight today.
    _, _, rows_b, _ = searchers[HEADLINE]
    for source in ("logbook-N123AB-2026-03.txt", "incident-IS-26-0314.txt", "maintenance-N123AB-100h.txt"):
        mine = [r for r in rows_b if r["source"] == source]
        by_type: dict[str, list[str]] = {}
        for r in mine:
            by_type.setdefault(r["type"], []).append(r["normalized_value"])
        flights_in_doc = {
            "logbook-N123AB-2026-03.txt": 6,
            "incident-IS-26-0314.txt": 1,
            "maintenance-N123AB-100h.txt": 0,
        }[source]
        out.append(
            f"ROW\tcorpus\tsource={source}\tflights_in_doc={flights_in_doc}\tentity_rows={len(mine)}"
            f"\ttail_rows={len(by_type.get('tail_number', []))}\tdate_rows={len(by_type.get('date', []))}"
            f"\tairport_rows={len(by_type.get('airport', []))}\tpairing_columns=none"
        )

    # One row per question and schema variant.
    for q in questions:
        for key in q.variants:
            searcher, _, _, _ = searchers[key]
            answer = searcher.route_direct_answer(q.text)
            outcome = grade(q, answer)
            summary.setdefault(f"{key}/{q.cls}", {}).setdefault(outcome, 0)
            summary[f"{key}/{q.cls}"][outcome] += 1
            out.append(
                f"ROW\tq\tschema={key}\tq={q.qid}\tclass={q.cls}\texpect={q.expect}\tclaimed={claimed_count(answer) if answer else None}"
                f"\tbase={outcome}\ttext={short(answer)}\tquestion={q.text}"
            )

    # Records missing: a schema with no flight records must say flights are not extracted, and
    # must not hand over a proxy count. The text rule is the cell.
    searcher_c = searchers["C"][0]
    answer = searcher_c.route_direct_answer("How many flights did N123AB make in March 2026?")
    names_flights = bool(answer) and bool(re.search(r"flight", answer, re.IGNORECASE))
    out.append(
        f"ROW\ttext\tcell=missing-records-names-flights\texpect=names flight records as not extracted"
        f"\tbase={'PASS' if names_flights else 'RED'}\ttext={short(answer)}"
    )

    # Incomplete records: a flight mention with a date and an aircraft but no route.
    searcher_p, _, _, _ = build_searcher(workdir, "P", HEADLINE, {PARTIAL_DOCUMENT[0]: PARTIAL_DOCUMENT[1]})
    for qid, text, expect, say in (
        ("P01", "How many flights did N789EF make in April 2026?", 4, r"\b1\b.*\b(?:route|incomplete|missing|without|not counted)"),
        ("P02", "How many flights were flown in April 2026?", 5, r"\b1\b.*\b(?:route|incomplete|missing|without|not counted)"),
    ):
        q = Q(qid, text, expect, expect, cls="decided", must_say=say)
        answer = searcher_p.route_direct_answer(text)
        outcome = grade(q, answer)
        summary.setdefault("P/decided", {}).setdefault(outcome, 0)
        summary["P/decided"][outcome] += 1
        out.append(
            f"ROW\tq\tschema=P\tq={qid}\tclass=decided\texpect={expect}+1 incomplete\tclaimed={claimed_count(answer) if answer else None}"
            f"\tbase={outcome}\ttext={short(answer)}\tquestion={text}"
        )

    # The alternative "dedupe tail-number mentions by document": one count per document that
    # names the aircraft in the date range. It counts documents, so it cannot equal flights.
    def in_period(text: str, period: str) -> bool:
        if not period:
            return True
        if len(period) == 4:
            return period in text
        year, month = period.split("-")
        return period in text or f"{MONTH_NAMES[int(month) - 1]} {year}" in text

    periods = {"Q01": "2026-03", "Q02": "2026-02", "Q03": "2026", "Q04": "2026-03", "Q05": "2026-04", "Q06": "", "Q09": ""}
    for q in questions:
        if q.qid not in periods:
            continue
        tail = re.search(r"\b(N\d{1,5}[A-Z]{0,2})\b", q.text)
        assert tail is not None
        docs = [n for n, text in DOCUMENTS.items() if tail.group(1) in text and in_period(text, periods[q.qid])]
        out.append(
            f"ROW\talt\tdedupe-by-document\tq={q.qid}\ttruth={q.expect}\tby_document={len(docs)}"
            f"\t{'PASS' if len(docs) == q.expect else 'WRONG'}"
        )

    # Option modes. Routing off: every question goes to retrieval, head equals base.
    off, _, _, _ = build_searcher(workdir, "OFF", HEADLINE, intent_routing=False)
    routed = [q.qid for q in questions if off.route_direct_answer(q.text) is not None]
    out.append(f"ROW\tmode\tintent_routing=false\trouted_questions={len(routed)}\texpect=0\t{'PASS' if not routed else 'RED'}")
    # Classifier on, provider stubbed to classify any question as a distinct count of flights.
    llm, _, _, provider = build_searcher(workdir, "LLM", HEADLINE, intent_llm=True)
    provider.chat.return_value = mock.MagicMock(text='{"kind": "distinct_type", "noun": "flights"}')
    q_llm = Q("M02", "Count the flights N123AB made in March 2026", 6, 6)
    answer = llm.route_direct_answer(q_llm.text)
    outcome = grade(q_llm, answer)
    ok = outcome in {"RIGHT", "DECLINED"}
    out.append(
        f"ROW\tmode\tintent_llm=true classifier=distinct_type/flights\tq=M02\tbase={outcome}\t"
        f"expect=RIGHT or DECLINED, never the tail-number count\t{'PASS' if ok else 'RED'}\ttext={short(answer)}"
    )

    # Summary.
    red = sum(1 for line in out if line.startswith("ROW\tq\t") and "class=decided" in line and "\tbase=RIGHT\t" not in line)
    ctrl_bad = sum(1 for line in out if line.startswith("ROW\tq\t") and "class=control" in line and "\tbase=RIGHT\t" not in line)
    decided = sum(1 for line in out if line.startswith("ROW\tq\t") and "class=decided" in line)
    headline_rows = [line for line in out if line.startswith("ROW\tq\t") and f"schema={HEADLINE}\t" in line and "class=decided" in line]
    headline_right = sum(1 for line in headline_rows if "\tbase=RIGHT\t" in line)
    out.append(f"SUMMARY\tquestions_total={len(questions)}\tdecided_rows_all_schemas={decided}\tdecided_red={red}\tcontrol_not_right={ctrl_bad}")
    out.append(f"SUMMARY\theadline_schema={HEADLINE}\tdecided_questions={len(headline_rows)}\tbase_right={headline_right}")
    for key, counts in sorted(summary.items()):
        out.append(f"SUMMARY\tgroup={key}\t" + "\t".join(f"{k}={v}" for k, v in sorted(counts.items())))
    Path(OUT).write_text("\n".join(out) + "\n", encoding="utf-8") if str(OUT) != "/dev/stdout" else print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
