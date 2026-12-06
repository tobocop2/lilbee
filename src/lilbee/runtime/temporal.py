"""Date ranges the chat model reports for a question, and document dates.

The range arrives as ISO dates in the model's reply and is read in the process
time zone. The filter compares it with a document's creation date, or its
ingestion time when no creation date is stored.
"""

from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta
from typing import NamedTuple

from lilbee.core.llm_json import first_json_object


class DateRange(NamedTuple):
    """A date range for temporal filtering; a ``None`` end is unbounded."""

    start: datetime | None
    end: datetime | None

    def contains(self, instant: datetime) -> bool:
        """Whether *instant* lies within the range, ends included."""
        return (self.start is None or self.start <= instant) and (
            self.end is None or instant <= self.end
        )


_ISO_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def local_now() -> datetime:
    """The current instant in the process zone."""
    return datetime.now().astimezone()


def _local_midnight(day: date) -> datetime:
    """Midnight of *day* in the process zone, at the offset in force on that date."""
    return datetime.combine(day, time.min).astimezone()


def _day_or_open(value: object) -> tuple[bool, date | None]:
    """Read one bound as ``(valid, day)``; ``None`` and ``""`` are an open end."""
    if value is None or value == "":
        return True, None
    if not isinstance(value, str) or not _ISO_DAY.fullmatch(value):
        return False, None
    try:
        return True, date.fromisoformat(value)
    except ValueError:
        return False, None


def _read_days(data: dict, today: date) -> tuple[date | None, date | None] | None:
    """The start and end days of a reply, or ``None`` when they do not make a usable range."""
    start_ok, start_day = _day_or_open(data.get("start"))
    end_ok, end_day = _day_or_open(data.get("end"))
    if not (start_ok and end_ok):
        return None
    if start_day is None and end_day is None:
        return None
    if start_day and end_day and start_day > end_day:
        return None
    if start_day and start_day > today:
        return None
    return start_day, end_day


def parse_llm_date_range(text: str, now: datetime) -> DateRange | None:
    """The date range in a model reply, or ``None`` when it names none or is malformed.

    Each bound is an ISO calendar day or an open end. The range is inclusive by
    calendar day in the process zone; an end after *now* is clamped to *now*.
    """
    data = first_json_object(text)
    if data is None:
        return None
    days = _read_days(data, now.date())
    if days is None:
        return None
    start_day, end_day = days
    today = now.date()
    try:
        start = _local_midnight(start_day) if start_day else None
        end = None
        if end_day:
            end = (
                now
                if end_day >= today
                else _local_midnight(end_day + timedelta(days=1)) - timedelta(microseconds=1)
            )
    except (ValueError, OverflowError, OSError):
        return None
    return DateRange(start=start, end=end)


def _instant(text: str) -> datetime | None:
    """Parse an ISO date or time into an aware instant; no zone means local time."""
    try:
        parsed = datetime.fromisoformat(text)
        return parsed if parsed.tzinfo is not None else parsed.astimezone()
    except (ValueError, OverflowError, OSError):
        return None


def document_instant(created_at: str, ingested_at: str) -> datetime | None:
    """The aware instant a document dates from: its creation date, else its ingestion time."""
    return _instant(created_at) or _instant(ingested_at)
