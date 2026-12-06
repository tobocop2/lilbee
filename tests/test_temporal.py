"""Tests for the model's date range and document dates."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from lilbee.runtime import temporal
from lilbee.runtime.temporal import (
    DateRange,
    document_instant,
    local_now,
    parse_llm_date_range,
)
from tests._clock import needs_tzset

PACIFIC = "PST8PDT,M3.2.0,M11.1.0"
INDIA = "IST-5:30"
NOW = datetime(2026, 3, 22, 15, 30, tzinfo=UTC)


def _reply(start, end) -> str:
    return json.dumps({"kind": "topical", "start": start, "end": end})


class TestParseLlmDateRange:
    @needs_tzset
    def test_a_range_is_inclusive_by_calendar_day(self, process_zone):
        process_zone("UTC0")
        got = parse_llm_date_range(_reply("2026-03-09", "2026-03-15"), NOW)
        assert got == DateRange(
            start=datetime(2026, 3, 9, tzinfo=UTC),
            end=datetime(2026, 3, 16, tzinfo=UTC) - timedelta(microseconds=1),
        )

    @needs_tzset
    def test_an_open_end_is_none(self, process_zone):
        process_zone("UTC0")
        assert parse_llm_date_range(_reply("2026-03-09", None), NOW) == DateRange(
            start=datetime(2026, 3, 9, tzinfo=UTC), end=None
        )
        assert parse_llm_date_range(_reply("", "2026-03-09"), NOW) == DateRange(
            start=None, end=datetime(2026, 3, 10, tzinfo=UTC) - timedelta(microseconds=1)
        )

    def test_an_absent_key_is_an_open_end(self):
        got = parse_llm_date_range('{"kind": "topical", "start": "2026-03-09"}', NOW)
        assert got is not None
        assert got.end is None

    def test_the_end_day_of_today_stops_at_now(self):
        got = parse_llm_date_range(_reply("2026-03-20", "2026-03-22"), NOW)
        assert got is not None
        assert got.end == NOW

    def test_an_end_after_today_stops_at_now(self):
        got = parse_llm_date_range(_reply("2026-03-20", "2999-01-01"), NOW)
        assert got is not None
        assert got.end == NOW

    def test_an_end_only_future_range_runs_from_the_start_of_time_to_now(self):
        got = parse_llm_date_range(_reply(None, "2999-01-01"), NOW)
        assert got == DateRange(start=None, end=NOW)

    def test_a_reply_with_two_objects_reads_only_the_first(self):
        first = _reply("2026-03-09", "2026-03-15")
        second = _reply("2020-01-01", "2020-01-02")
        got = parse_llm_date_range(f"{first} {second}", NOW)
        assert got is not None
        assert got.start is not None
        assert got.start.date().isoformat() == "2026-03-09"

    def test_reads_the_object_inside_prose(self):
        text = f"Here you go: {_reply('2026-03-09', '2026-03-15')} done"
        assert parse_llm_date_range(text, NOW) is not None

    @pytest.mark.parametrize(
        "text",
        [
            "no object here",
            "[1, 2]",
            '{"kind": "topical"}',
            _reply(None, None),
            _reply("", ""),
            _reply("yesterday", "today"),
            _reply(20260309, 20260315),
            _reply(["2026-03-09"], "2026-03-15"),
            _reply(True, "2026-03-15"),
            _reply("20260309", "20260315"),
            _reply("2026-W11", "2026-W12"),
            _reply("2026-03-09T00:00:00", "2026-03-15"),
            _reply("2026-03-09", "soon"),
            _reply("2026-02-30", "2026-03-15"),
            _reply("2026-03-15", "2026-03-09"),
            _reply("2999-01-01", "2999-02-01"),
            _reply("2999-01-01", None),
            _reply("٢٠٢٦-03-09", "2026-03-15"),
        ],
    )
    def test_a_reply_without_a_valid_range_gives_none(self, text):
        assert parse_llm_date_range(text, NOW) is None

    @needs_tzset
    def test_a_same_day_range_is_one_whole_day(self, process_zone):
        process_zone("UTC0")
        got = parse_llm_date_range(_reply("2026-03-10", "2026-03-10"), NOW)
        assert got is not None
        assert got.contains(datetime(2026, 3, 10, tzinfo=UTC))
        assert got.contains(datetime(2026, 3, 10, 23, 59, 59, tzinfo=UTC))
        assert not got.contains(datetime(2026, 3, 11, tzinfo=UTC))
        assert not got.contains(datetime(2026, 3, 9, 23, 59, 59, tzinfo=UTC))

    @needs_tzset
    def test_days_follow_the_process_zone(self, process_zone):
        process_zone(INDIA)
        got = parse_llm_date_range(_reply("2026-03-10", "2026-03-10"), NOW)
        assert got is not None
        assert got.start == datetime(2026, 3, 9, 18, 30, tzinfo=UTC)

    @needs_tzset
    def test_day_start_follows_the_dst_offset(self, process_zone):
        process_zone(PACIFIC)
        got = parse_llm_date_range(_reply("2026-03-08", "2026-03-09"), NOW)
        assert got is not None
        assert got.start == datetime(2026, 3, 8, 8, 0, tzinfo=UTC)
        assert got.end == datetime(2026, 3, 10, 7, 0, tzinfo=UTC) - timedelta(microseconds=1)

    @pytest.mark.parametrize("error", [OverflowError, OSError, ValueError])
    def test_a_day_the_platform_cannot_convert_gives_none(self, monkeypatch, error):
        def refuse(day):
            raise error("out of range")

        monkeypatch.setattr(temporal, "_local_midnight", refuse)
        assert parse_llm_date_range(_reply("2026-03-09", "2026-03-15"), NOW) is None
        assert parse_llm_date_range(_reply(None, "2026-03-15"), NOW) is None


class TestDateRangeContains:
    def test_both_ends_are_inclusive(self):
        rng = DateRange(start=NOW - timedelta(days=1), end=NOW)
        assert rng.contains(NOW - timedelta(days=1))
        assert rng.contains(NOW)
        assert not rng.contains(NOW + timedelta(seconds=1))
        assert not rng.contains(NOW - timedelta(days=1, seconds=1))

    def test_an_open_end_has_no_bound(self):
        assert DateRange(start=NOW, end=None).contains(NOW + timedelta(days=9999))
        assert not DateRange(start=NOW, end=None).contains(NOW - timedelta(seconds=1))
        assert DateRange(start=None, end=NOW).contains(NOW - timedelta(days=9999))
        assert not DateRange(start=None, end=NOW).contains(NOW + timedelta(seconds=1))


class TestLocalNow:
    def test_is_aware_and_follows_the_clock(self, frozen_clock):
        frozen_clock(NOW)
        got = local_now()
        assert got.tzinfo is not None
        assert got == NOW

    @needs_tzset
    def test_uses_the_process_zone(self, frozen_clock, process_zone):
        process_zone(INDIA)
        frozen_clock(NOW)
        assert local_now().utcoffset() == timedelta(hours=5, minutes=30)


class TestDocumentInstant:
    def test_document_instant_prefers_created_at(self):
        got = document_instant("2020-05-06T07:08:09+02:00", "2026-01-01T00:00:00+00:00")
        assert got == datetime(2020, 5, 6, 5, 8, 9, tzinfo=UTC)

    def test_zulu_and_date_only_forms_parse(self):
        assert document_instant("2020-05-06T07:08:09Z", "") == datetime(
            2020, 5, 6, 7, 8, 9, tzinfo=UTC
        )
        assert document_instant("2020-05-06", "") == datetime(2020, 5, 6).astimezone()

    def test_document_instant_naive_is_local(self):
        got = document_instant("2020-05-06T07:08:09", "2026-01-01T00:00:00+00:00")
        assert got == datetime(2020, 5, 6, 7, 8, 9).astimezone()
        assert got.tzinfo is not None

    @needs_tzset
    def test_naive_created_at_follows_the_process_zone(self, process_zone):
        process_zone(INDIA)
        got = document_instant("2020-05-06T07:08:09", "")
        assert got == datetime(2020, 5, 6, 1, 38, 9, tzinfo=UTC)

    def test_document_instant_unparsable_uses_ingest(self):
        got = document_instant("D:20200506", "2026-01-01T00:00:00+00:00")
        assert got == datetime(2026, 1, 1, tzinfo=UTC)
        assert document_instant("", "2026-01-01T00:00:00+00:00") == got

    @needs_tzset
    @pytest.mark.parametrize("zone", [PACIFIC, INDIA])
    @pytest.mark.parametrize(
        "created_at", ["0001-01-01", "0001-01-01T00:00:00", "9999-12-31T23:59:59"]
    )
    def test_unconvertible_naive_created_at_uses_ingest(self, process_zone, zone, created_at):
        process_zone(zone)
        got = document_instant(created_at, "2026-01-01T00:00:00+00:00")
        assert got == datetime(2026, 1, 1, tzinfo=UTC)

    @pytest.mark.parametrize("error", [OverflowError, OSError])
    def test_failed_local_conversion_uses_ingest(self, monkeypatch, error):
        class _Naive(datetime):
            def astimezone(self, tz=None):
                raise error("out of range")

        monkeypatch.setattr(temporal, "datetime", _Naive)
        got = document_instant("2020-05-06T07:08:09", "2026-01-01T00:00:00+00:00")
        assert got == datetime(2026, 1, 1, tzinfo=UTC)

    def test_no_usable_date_is_none(self):
        assert document_instant("", "") is None
        assert document_instant("nope", "also nope") is None
