"""Exact counts over flight records: parse the question, count, word the answer."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum

from lilbee.retrieval.entities.records import (
    AIRCRAFT_NOUNS,
    AIRCRAFT_PATTERN,
    AIRPORT_PATTERN,
    DateParts,
    FlightKey,
    find_dates,
    is_builtin_record_noun,
    parse_flight_value,
)
from lilbee.retrieval.language import QueryLanguage, query_language

_AIRCRAFT_RE = re.compile(rf"\b{AIRCRAFT_PATTERN}\b", re.IGNORECASE)
_AIRPORT_RE = re.compile(rf"\b{AIRPORT_PATTERN}\b", re.IGNORECASE)
_TIMES_WORDS = frozenset({"time", "times"})
_NAMED_FILTER_LIMIT = 40
# A per-year split needs flights in at least this many years.
_SPLIT_YEARS = 2

DISCLOSURE = (
    "Counted from flight records found in logbook rows and flight summary sentences; "
    "a flight told only in other prose is not counted."
)
MISSING_RECORDS = (
    "No flight records are extracted from this index, so flights cannot be counted. "
    "Turn on entity extraction and run `lilbee rebuild`; flights are read from logbook rows "
    "and flight summary sentences. Counting aircraft is a different question: ask for "
    "distinct tail numbers."
)


class Measure(StrEnum):
    """What a flight question counts."""

    FLIGHTS = "flights"
    AIRCRAFT = "aircraft"


@dataclass(frozen=True)
class FlightFilters:
    """The filters a question names; an empty one matches every flight."""

    aircraft: frozenset[str] = frozenset()
    origin: str = ""
    destination: str = ""
    date: DateParts | None = None
    span: tuple[str, str] | None = None


@dataclass(frozen=True)
class RecordQuestion:
    """A parsed flight question."""

    measure: Measure
    by_aircraft: bool
    filters: FlightFilters


@dataclass(frozen=True)
class RecordDecline:
    """A filter of a flight question that cannot be applied, named as the user wrote it."""

    filter_text: str


def _decline(text: str) -> RecordDecline:
    return RecordDecline(" ".join(text.split())[:_NAMED_FILTER_LIMIT].rstrip("?.! "))


def _measure(question: str, noun: str, lang: QueryLanguage) -> Measure | None:
    counted = lang.records.counted_word_pattern.search(question)
    if counted:
        word, after = counted.group(1).lower(), question[counted.end() :]
    else:
        first, _, rest = noun.partition(" ")
        word, after = first.lower(), " " + rest
    if lang.records.unit_of_pattern.match(after):
        return None
    flying = lang.records.flight_verb_pattern.search(question) is not None
    # "times" counts flights only for an aircraft that flew: "the pilot" is another subject.
    times_of_aircraft = word in _TIMES_WORDS and flying and _AIRCRAFT_RE.search(question)
    if is_builtin_record_noun(word) or times_of_aircraft:
        return Measure.FLIGHTS
    if word in AIRCRAFT_NOUNS and flying:
        return Measure.AIRCRAFT
    return None


def _airports(
    question: str, lang: QueryLanguage
) -> tuple[str, str, list[tuple[int, int]]] | RecordDecline:
    """The origin and destination the question names, and the spans they sit in."""
    origin = destination = ""
    spans: list[tuple[int, int]] = []
    for match in _AIRPORT_RE.finditer(question):
        code = match.group(0)
        before = question[: match.start()]
        if lang.records.origin_cue_pattern.search(before):
            role = "origin"
        elif lang.records.destination_cue_pattern.search(before):
            role = "destination"
        elif code.isupper():
            return _decline(question[match.start() :])
        else:
            continue
        current = origin if role == "origin" else destination
        if current and current != code.upper():
            return _decline(question[match.start() :])
        if role == "origin":
            origin = code.upper()
        else:
            destination = code.upper()
        spans.append(match.span())
    return origin, destination, spans


def _with_year(first: DateParts, other: DateParts) -> DateParts:
    """*first*, taking the year from *other* when it names none ("1 March to 15 March 2026")."""
    return DateParts(first.year if first.year is not None else other.year, first.month, first.day)


def _span(range_match: re.Match[str], lang: QueryLanguage) -> tuple[str, str] | RecordDecline:
    """The inclusive ISO days of a "between D1 and D2" range, or a decline."""
    starts = find_dates(range_match.group("start"), lang)
    ends = find_dates(range_match.group("end"), lang)
    if len(starts) != 1 or len(ends) != 1:
        return _decline(range_match.group(0))
    start = _with_year(starts[0][2], ends[0][2]).iso()
    end = _with_year(ends[0][2], starts[0][2]).iso()
    if start is None or end is None or start > end:
        return _decline(range_match.group(0))
    return start, end


def _blank(text: str, spans: list[tuple[int, int]]) -> str:
    """*text* with each span replaced by spaces, so lengths and positions hold."""
    chars = list(text)
    for start, end in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


def _group_aircraft(question: str, measure: Measure, lang: QueryLanguage) -> bool | RecordDecline:
    """Whether the question groups flights per aircraft, or a decline for another grouping."""
    grouped = lang.records.group_pattern.search(question)
    if grouped is None:
        return False
    if measure is Measure.FLIGHTS and grouped.group(1).lower() in AIRCRAFT_NOUNS:
        return True
    return _decline(grouped.group(0))


def _when(
    question: str, lang: QueryLanguage, spans: list[tuple[int, int]]
) -> tuple[DateParts | None, tuple[str, str] | None] | RecordDecline:
    """The day filter or the inclusive range a question names; adds its text to *spans*."""
    range_match = lang.records.range_pattern.search(question)
    if range_match is not None:
        found_span = _span(range_match, lang)
        if isinstance(found_span, RecordDecline):
            return found_span
        spans.append(range_match.span())
        return None, found_span
    dates = find_dates(question, lang)
    if len(dates) > 1:
        return _decline(question[dates[0][0] :])
    if not dates:
        return None, None
    start, end, date = dates[0]
    if date.year is not None and date.day is not None and date.iso() is None:
        return _decline(question[start:end])
    spans.append((start, end))
    return date, None


def parse_record_question(
    question: str, noun: str, lang: QueryLanguage | None = None
) -> RecordQuestion | RecordDecline | None:
    """The flight question *question* asks, a decline naming a filter, or ``None``.

    ``None`` means the question does not count flights, so the caller routes
    it as before. *noun* is the counted noun a classifier named; the first
    word after "how many" wins when the question has one.
    """
    lang = lang or query_language()
    measure = _measure(question, noun, lang)
    if measure is None:
        return None
    by_aircraft = _group_aircraft(question, measure, lang)
    if isinstance(by_aircraft, RecordDecline):
        return by_aircraft
    airports = _airports(question, lang)
    if isinstance(airports, RecordDecline):
        return airports
    origin, destination, airport_spans = airports
    aircraft_matches = list(_AIRCRAFT_RE.finditer(question))
    spans = [*airport_spans, *(m.span() for m in aircraft_matches)]
    when = _when(question, lang, spans)
    if isinstance(when, RecordDecline):
        return when
    date, span = when
    rest = _blank(question, spans)
    leftover = lang.records.unparsed_filter_pattern.search(rest)
    if leftover is not None:
        return _decline(rest[leftover.start() :])
    filters = FlightFilters(
        aircraft=frozenset(m.group(0).upper().replace("-", "") for m in aircraft_matches),
        origin=origin,
        destination=destination,
        date=date,
        span=span,
    )
    return RecordQuestion(measure, by_aircraft, filters)


def decline_message(decline: RecordDecline) -> str:
    """The answer for a flight question with a filter that cannot be applied."""
    return (
        f"I did not count: I cannot apply the filter {decline.filter_text!r} to flights. "
        "Flights can be filtered by aircraft, by the airport they left or reached, and by "
        "a day, a month, a year, or an inclusive range of days."
    )


@dataclass
class _Counts:
    """What a scan of the flight rows found for one set of filters."""

    flights: Counter[tuple[str, str, str, str]] = field(default_factory=Counter)
    shared_legs: int = 0
    unrouted: int = 0


def _date_matches(key: FlightKey, filters: FlightFilters) -> bool:
    if filters.span is not None and not filters.span[0] <= key.date <= filters.span[1]:
        return False
    parts = filters.date
    if parts is None:
        return True
    year, month, day = (int(piece) for piece in key.date.split("-"))
    return all(
        wanted is None or wanted == actual
        for wanted, actual in ((parts.year, year), (parts.month, month), (parts.day, day))
    )


def _matches(key: FlightKey, filters: FlightFilters) -> bool:
    return (
        (not filters.aircraft or key.aircraft in filters.aircraft)
        and (not filters.origin or key.origin == filters.origin)
        and (not filters.destination or key.destination == filters.destination)
        and _date_matches(key, filters)
    )


def _leg_count(legs: list[tuple[str, tuple[str, int]]]) -> tuple[int, bool]:
    """(flights, legs without a time that were counted by row) for one route on one day.

    Legs with a departure time are told apart by it, and a leg without one
    on a timed route is the same flight told again. With no time at all,
    two rows of one chunk are two legs; the same flight in two documents is one.
    """
    timed = len({time for time, _ in legs if time})
    if timed:
        return timed, False
    rows_in_chunk = max(Counter(chunk for _, chunk in legs).values())
    return rows_in_chunk, rows_in_chunk > 1


def _scan(rows: list[tuple[str, str, int]], filters: FlightFilters) -> _Counts:
    keys = [(parse_flight_value(value), (source, chunk)) for value, source, chunk in rows]
    routed = [(key, chunk) for key, chunk in keys if key.complete]
    told_with_route = {(key.date, key.aircraft) for key, _ in routed}
    legs: dict[tuple[str, str, str, str], list[tuple[str, tuple[str, int]]]] = {}
    for key, chunk in routed:
        if _matches(key, filters):
            route = (key.date, key.aircraft, key.origin, key.destination)
            legs.setdefault(route, []).append((key.time, chunk))
    counts = _Counts()
    for route, route_legs in legs.items():
        count, shared = _leg_count(route_legs)
        counts.flights[route] = count
        counts.shared_legs += int(shared)
    if not filters.origin and not filters.destination:
        counts.unrouted = len(
            {
                (key.date, key.aircraft)
                for key, _ in keys
                if not key.complete
                and (key.date, key.aircraft) not in told_with_route
                and _matches(key, filters)
            }
        )
    return counts


def _label(filters: FlightFilters, lang: QueryLanguage) -> str:
    """The filters in words, for the line that states the count."""
    months = lang.records.month_names
    words: list[str] = []
    if filters.aircraft:
        words.append("for " + ", ".join(sorted(filters.aircraft)))
    if filters.origin:
        words.append(f"from {filters.origin}")
    if filters.destination:
        words.append(f"to {filters.destination}")
    if filters.span is not None:
        words.append(f"between {filters.span[0]} and {filters.span[1]}")
    if filters.date is not None:
        words.append(_date_label(filters.date, months))
    return (" " + " ".join(words)) if words else ""


def _date_label(parts: DateParts, months: tuple[str, ...]) -> str:
    iso = parts.iso()
    if iso is not None:
        return f"on {iso}"
    month = months[parts.month - 1].title() if parts.month is not None else ""
    if parts.day is not None:
        return f"on {month} {parts.day}"
    if parts.month is not None:
        return f"in {month} {parts.year}" if parts.year is not None else f"in {month}"
    return f"in {parts.year}"


def _plural(count: int, one: str, many: str) -> str:
    return one if count == 1 else many


def answer_record_question(
    rows: list[tuple[str, str, int]], question: RecordQuestion, lang: QueryLanguage | None = None
) -> str:
    """The exact answer to a parsed flight question over the stored flight rows."""
    if not rows:
        return MISSING_RECORDS
    lang = lang or query_language()
    counts = _scan(rows, question.filters)
    label = _label(question.filters, lang)
    lines: list[str] = []
    if question.measure is Measure.AIRCRAFT:
        aircraft = {route[1] for route in counts.flights}
        lines.append(f"{len(aircraft)} aircraft flew{label}.")
    elif question.by_aircraft and counts.flights:
        per_aircraft: Counter[str] = Counter()
        for route, count in counts.flights.items():
            per_aircraft[route[1]] += count
        lines.append(f"Flights per aircraft{label}:")
        lines.extend(f"  {tail}: {count}" for tail, count in sorted(per_aircraft.items()))
    else:
        total = sum(counts.flights.values())
        lines.append(f"{total} {_plural(total, 'flight', 'flights')}{label}.")
        lines.extend(_by_year(counts, question.filters))
    if counts.shared_legs:
        lines.append(
            f"{counts.shared_legs} "
            f"{_plural(counts.shared_legs, 'route has', 'routes have')} more than one leg on a "
            "day with no departure time; each logged row counts as a flight."
        )
    if counts.unrouted:
        lines.append(
            f"{counts.unrouted} more {_plural(counts.unrouted, 'mention has', 'mentions have')} "
            f"no route and {_plural(counts.unrouted, 'is', 'are')} not counted."
        )
    lines.append(DISCLOSURE)
    return "\n".join(lines)


def _by_year(counts: _Counts, filters: FlightFilters) -> list[str]:
    """A per-year split when a date filter names no year and the flights span several."""
    parts = filters.date
    if parts is None or parts.year is not None:
        return []
    per_year: Counter[str] = Counter()
    for route, count in counts.flights.items():
        per_year[route[0][:4]] += count
    if len(per_year) < _SPLIT_YEARS:
        return []
    split = ", ".join(f"{count} in {year}" for year, count in sorted(per_year.items()))
    return [f"By year: {split}."]
