"""Record types: a multi-field fact such as a flight, stored as one row per match.

An entity row holds one value; a flight is four values that belong together
(date, aircraft, origin, destination), and the entities table keeps no link
between a date and a tail number. A record type is an entity type whose
pattern names its fields. One match is one row, and the row's normalized
value is the fields joined in pattern order, so the fields survive in the
existing table without a second one.
"""

from __future__ import annotations

import datetime
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import regex

from lilbee.retrieval.entities.schema import EntitySchema, EntityType, ExtractorKind
from lilbee.retrieval.language import QueryLanguage, noun_variants, query_language

FLIGHT = "flight"
# Stored rows carry this prefix on the type name; a schema type name never holds a colon.
ROW_TYPE_PREFIX = "record:"
VALUE_SEPARATOR = "|"
# An empty group that only a summary-sentence alternative of a record pattern holds.
SENTENCE_MARK = "told"
_MONTHS_IN_YEAR = 12
_MAX_DAY = 31
# The leading fields that identify a record: for a flight, the date and the aircraft.
_IDENTIFYING_FIELDS = 2

AIRCRAFT_PATTERN = r"N-?\d{1,5}[A-Z]{0,2}"
AIRPORT_PATTERN = r"K[A-Z]{3}"
# Question nouns for the aircraft field of a flight record ("how many aircraft flew").
AIRCRAFT_NOUNS = frozenset({"aircraft", "airplane", "airplanes", "plane", "planes"})

# Between two fields of a table row: a pipe, comma or semicolon, or plain spaces.
_FIELD_GAP = r"(?:[ \t]*[|,;][ \t]*|[ \t]+)"


@dataclass(frozen=True)
class DateParts:
    """A date as far as a text gives it: a filter may name only a year or a month."""

    year: int | None = None
    month: int | None = None
    day: int | None = None

    def iso(self) -> str | None:
        """The ISO day, or ``None`` unless year, month and day are all present and real."""
        if self.year is None or self.month is None or self.day is None:
            return None
        try:
            return datetime.date(self.year, self.month, self.day).isoformat()
        except ValueError:
            return None


def _month_number(text: str, lang: QueryLanguage) -> int | None:
    """The month a name or a number stands for, or ``None`` for a number outside 1 to 12."""
    number = int(text) if text.isdigit() else lang.records.month_names.index(text.lower()) + 1
    return number if 1 <= number <= _MONTHS_IN_YEAR else None


def find_dates(text: str, lang: QueryLanguage | None = None) -> list[tuple[int, int, DateParts]]:
    """Every date in *text* as ``(start, end, parts)``, left to right, never overlapping.

    Shapes run from the most specific ("March 14, 2026") to the least ("2026"),
    and a shape never claims text a more specific one took.
    """
    lang = lang or query_language()
    taken: list[tuple[int, int, DateParts]] = []
    for shape in lang.records.date_patterns:
        for match in shape.finditer(text):
            if any(match.start() < end and start < match.end() for start, end, _ in taken):
                continue
            groups = match.groupdict()
            month = _month_number(groups["month"], lang) if "month" in groups else None
            if "month" in groups and month is None:
                continue
            parts = DateParts(
                year=int(groups["year"]) if "year" in groups else None,
                month=month,
                day=int(groups["day"]) if "day" in groups else None,
            )
            if parts.day is not None and not 1 <= parts.day <= _MAX_DAY:
                continue
            taken.append((match.start(), match.end(), parts))
    return sorted(taken, key=lambda found: found[0])


def iso_date(text: str, lang: QueryLanguage | None = None) -> str:
    """The ISO day a full date text names, or an empty string when it names none."""
    found = find_dates(text, lang)
    if len(found) != 1:
        return ""
    return found[0][2].iso() or ""


def _aircraft(text: str) -> str:
    return text.upper().replace("-", "")


_NORMALIZERS: dict[str, Callable[[str], str]] = {
    "date": iso_date,
    "aircraft": _aircraft,
    "origin": str.upper,
    "destination": str.upper,
    "time": str.strip,
}


def record_value(match: regex.Match[str]) -> str | None:
    """The normalized value of one record match, or ``None`` for an unusable one.

    The fields join in the order the pattern names them. A match whose
    identifying fields do not normalize is dropped.
    """
    groups = match.re.groupindex
    names = [name for name in sorted(groups, key=groups.__getitem__) if name in _NORMALIZERS]
    parts = [_NORMALIZERS[name](match.group(name) or "") for name in names]
    if len(parts) < _IDENTIFYING_FIELDS or not all(parts[:_IDENTIFYING_FIELDS]):
        return None
    return VALUE_SEPARATOR.join(parts)


class FlightKey(NamedTuple):
    """The fields of a flight record, as stored: empty strings for fields the text lacks."""

    date: str
    aircraft: str
    origin: str
    destination: str
    time: str

    @property
    def complete(self) -> bool:
        """Whether the record names its route."""
        return bool(self.origin and self.destination)


def is_sentence(match: regex.Match[str]) -> bool:
    """Whether a record match is a summary sentence rather than a logbook or table row."""
    return match.groupdict().get(SENTENCE_MARK) is not None


def row_type(type_name: str) -> str:
    """The type name a record type's rows are stored under, apart from any schema type."""
    return f"{ROW_TYPE_PREFIX}{type_name}"


FLIGHT_ROWS = row_type(FLIGHT)


def parse_flight_value(value: str) -> FlightKey:
    """The flight fields stored in a normalized value."""
    return FlightKey(*value.split(VALUE_SEPARATOR))


def _flight_pattern() -> str:
    date = rf"(?P<date>{query_language().records.date_fragment})"
    aircraft = rf"\b(?P<aircraft>{AIRCRAFT_PATTERN})\b"
    origin = rf"\b(?P<origin>{AIRPORT_PATTERN})\b"
    destination = rf"\b(?P<destination>{AIRPORT_PATTERN})\b"
    # A logbook or table row: date, aircraft, origin, destination, then an optional off-block time.
    row = (
        rf"{date}{_FIELD_GAP}{aircraft}{_FIELD_GAP}{origin}{_FIELD_GAP}{destination}"
        rf"(?:{_FIELD_GAP}(?P<time>\d{{4}})(?!\d))?"
    )
    # A summary sentence: "14 March 2026 aircraft N123AB departed KSFO for KLAX".
    sentence = (
        rf"(?P<{SENTENCE_MARK}>){date}[ \t,:]+(?i:aircraft[ \t]+)?{aircraft}"
        rf"[ \t]+(?i:departed|left)(?i:[ \t]+from)?"
        rf"[ \t]+{origin}[ \t]+(?i:for|to|bound[ \t]+for)[ \t]+{destination}"
    )
    # A flight told without its route: counted apart, never as a flight.
    unrouted = rf"{date}[^\n]{{0,80}}?{aircraft}[ \t]+(?i:flew|flown)\b"
    return f"{row}|{sentence}|{unrouted}"


FLIGHT_RECORD = EntityType(
    name=FLIGHT,
    kind=ExtractorKind.RECORD,
    pattern=_flight_pattern(),
    description="A flight: date, aircraft, origin and destination.",
    synonyms=[FLIGHT, "flights"],
)

BUILTIN_RECORDS = (FLIGHT_RECORD,)


def record_types(schema: EntitySchema) -> list[EntityType]:
    """The record types the schema declares plus the built-in ones it does not."""
    declared = [t for t in schema.types if t.kind is ExtractorKind.RECORD]
    names = {t.name for t in declared}
    return [*declared, *(t for t in BUILTIN_RECORDS if t.name not in names)]


def owns_record_noun(schema: EntitySchema) -> bool:
    """Whether a plain schema type is itself named by a record noun (a type called "flight")."""
    return any(
        is_builtin_record_noun(t.name) for t in schema.types if t.kind is not ExtractorKind.RECORD
    )


def is_builtin_record_noun(noun: str) -> bool:
    """Whether a question noun names a built-in record type ("flights")."""
    candidates = noun_variants(noun)
    return any(
        candidates & noun_variants(name)
        for entity_type in BUILTIN_RECORDS
        for name in (entity_type.name, *entity_type.synonyms)
    )
