"""The published list of engine packs: the offer rule, the fetch, the cache, the effective rows."""

from __future__ import annotations

import hashlib
import http.server
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from lilbee.providers.fleet import engine_index
from lilbee.providers.fleet.engine_index import (
    CACHE_NAME,
    CACHE_TTL_S,
    PUBLISHED,
    PublishedIndex,
    build_number,
    checked_rows,
    compiled_rows,
    fetch_index,
    offer,
)
from lilbee.providers.fleet.engine_record import (
    PackRecordError,
    build_manifests,
    wheel_cell,
)
from tests._engine_index_refresh import refresh_threads, wait_for_refresh

IN_RANGE = ">=0.6,<0.7"
OUT_OF_RANGE = ">=0.9"
LILBEE = "0.6.5"


def _base(engine: str = "tei", cell: str = "linux-x86_64-cpu") -> dict[str, Any]:
    return next(
        r
        for r in compiled_rows()
        if (c := wheel_cell(r["file"], r["file"])).engine == engine and c.key == cell
    )


def _row(
    base: dict[str, Any],
    *,
    version: str | None = None,
    build: int | None = None,
    lilbee: str | None = None,
) -> dict[str, Any]:
    parts = wheel_cell(base["file"], base["file"])
    file = base["file"]
    if version is not None:
        file = file.replace(f"-{parts.version}-", f"-{version}-", 1)
    if build is not None:
        file = re.sub(r"-\d+\.([a-z0-9_]+)-py3", rf"-{build}.\1-py3", file, count=1)
    row = {
        "file": file,
        "url": base["url"].rsplit("/", 1)[0] + "/" + file,
        "sha256": hashlib.sha256(file.encode()).hexdigest(),
        "size": base["size"],
    }
    if lilbee is not None:
        row["lilbee"] = lilbee
    return row


def test_offer_names_the_newest_row_that_beats_the_installed_build() -> None:
    base = _base()
    rows = [_row(base, version="1.9.5"), _row(base, version="1.9.7"), _row(base, version="1.9.6")]
    found = offer(rows, "tei", "linux-x86_64-cpu", ("1.9.4", 1), LILBEE)
    assert found is not None and "-1.9.7-" in found["file"]


def test_offer_orders_two_builds_of_one_version_by_build_number() -> None:
    base = _base()
    found = offer([_row(base, build=3)], "tei", "linux-x86_64-cpu", ("1.9.4", 2), LILBEE)
    assert found is not None and found["file"].endswith(".whl")
    assert offer([_row(base, build=2)], "tei", "linux-x86_64-cpu", ("1.9.4", 2), LILBEE) is None


def test_offer_orders_a_git_version_by_its_public_part_then_the_build() -> None:
    base = _base("ik_llama.cpp", "linux-x86_64-cpu")
    version = wheel_cell(base["file"], base["file"]).version
    assert version.startswith("0+git")
    newer = _row(base, build=9)
    assert offer([newer], "ik_llama.cpp", "linux-x86_64-cpu", (version, 1), LILBEE) is not None


@pytest.mark.parametrize(
    ("rows_version", "installed"),
    [("1.9.4", ("1.9.4", 1)), ("1.9.3", ("1.9.4", 1)), ("1.9.5", ("1.9.9", 1))],
    ids=["same", "older", "installed-newer"],
)
def test_offer_never_downgrades_or_repeats(rows_version: str, installed: tuple[str, int]) -> None:
    rows = [_row(_base(), version=rows_version, build=1)]
    assert offer(rows, "tei", "linux-x86_64-cpu", installed, LILBEE) is None


def test_offer_gives_nothing_without_an_installed_build() -> None:
    rows = [_row(_base(), version="1.9.5")]
    assert offer(rows, "tei", "linux-x86_64-cpu", None, LILBEE) is None


def test_offer_gives_nothing_for_an_installed_version_that_cannot_be_ordered() -> None:
    rows = [_row(_base(), version="1.9.5")]
    assert offer(rows, "tei", "linux-x86_64-cpu", ("git-0123456789ab", 1), LILBEE) is None


def test_offer_reads_only_the_rows_of_the_cell_and_the_engine() -> None:
    rows = [_row(_base("tei", "linux-x86_64-cpu"), version="1.9.5")]
    assert offer(rows, "tei", "macos-arm64-metal", ("1.9.4", 1), LILBEE) is None
    assert offer(rows, "mlx", "linux-x86_64-cpu", ("0.1.0", 1), LILBEE) is None


def test_offer_holds_a_row_to_its_lilbee_range() -> None:
    base = _base()
    inside = _row(base, version="1.9.5", lilbee=IN_RANGE)
    outside = _row(base, version="1.9.6", lilbee=OUT_OF_RANGE)
    found = offer([inside, outside], "tei", "linux-x86_64-cpu", ("1.9.4", 1), LILBEE)
    assert found is not None and "-1.9.5-" in found["file"]
    assert offer([outside], "tei", "linux-x86_64-cpu", ("1.9.4", 1), LILBEE) is None


def test_offer_skips_a_row_that_is_not_a_wheel_name() -> None:
    rows = [{"file": "not-a-wheel.whl", "url": "x", "sha256": "0" * 64, "size": 1}]
    assert offer(rows, "tei", "linux-x86_64-cpu", ("1.9.4", 1), LILBEE) is None


def test_offer_skips_a_row_whose_version_cannot_be_ordered() -> None:
    rows = [_row(_base(), version="1.9.5-bad")]
    assert offer(rows, "tei", "linux-x86_64-cpu", ("1.9.4", 1), LILBEE) is None


def test_checked_rows_accepts_a_valid_list_and_refuses_a_bad_one() -> None:
    good = [_row(_base(), version="1.9.5", lilbee=IN_RANGE)]
    assert checked_rows(good) == good
    assert checked_rows([dict(good[0], sha256="xyz")]) is None
    assert checked_rows([dict(good[0], lilbee="not a range")]) is None
    assert checked_rows([dict(good[0], lilbee=7)]) is None
    assert checked_rows([]) is None
    assert checked_rows({"a": 1}) is None


def _response(body: Any = None, status: int = 200, raises: Exception | None = None) -> MagicMock:
    response = MagicMock()
    if raises is not None:
        response.raise_for_status.side_effect = raises
    elif status >= 400:
        response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "bad", request=MagicMock(), response=MagicMock()
        )
    response.json.return_value = body
    return response


def test_fetch_index_returns_the_checked_rows_of_a_good_list() -> None:
    rows = [_row(_base(), version="1.9.5")]
    with patch.object(engine_index.httpx, "get", return_value=_response(rows)) as get:
        assert fetch_index("https://example.test/list.json") == rows
    assert get.call_args.kwargs["follow_redirects"] is True


@pytest.mark.parametrize("status", [403, 404, 429, 500])
def test_fetch_index_gives_none_for_an_error_status(status: int) -> None:
    with patch.object(engine_index.httpx, "get", return_value=_response(status=status)):
        assert fetch_index("https://example.test/list.json") is None


@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectError("down"),
        httpx.RemoteProtocolError("cut"),
        httpx.InvalidURL("bad address"),
        ValueError("bad json"),
    ],
    ids=["unreachable", "cut-stream", "invalid-address", "corrupt-json"],
)
def test_fetch_index_gives_none_when_the_list_cannot_be_read(error: Exception) -> None:
    with patch.object(engine_index.httpx, "get", side_effect=error):
        assert fetch_index("https://example.test/list.json") is None


def test_fetch_index_gives_none_for_a_list_with_one_bad_row() -> None:
    rows = [_row(_base(), version="1.9.5"), dict(_row(_base(), version="1.9.6"), size=0)]
    with patch.object(engine_index.httpx, "get", return_value=_response(rows)):
        assert fetch_index("https://example.test/list.json") is None


def test_build_number_reads_the_number_of_the_row_with_the_digest() -> None:
    rows = [_row(_base(), build=4)]
    assert build_number(rows, rows[0]["sha256"]) == 4
    assert build_number(rows, "f" * 64) == 0


def _index(rows: list[dict[str, Any]], folder: Path) -> Path:
    cache = folder / CACHE_NAME
    folder.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows), encoding="utf-8")
    return cache


def test_refresh_fetches_and_writes_the_cache(tmp_path: Path) -> None:
    rows = [_row(_base(), version="1.9.5")]
    index = PublishedIndex()
    with patch.object(engine_index, "fetch_index", return_value=rows) as fetch:
        index.refresh("https://example.test/list.json", tmp_path / "engines")
    fetch.assert_called_once()
    assert json.loads((tmp_path / "engines" / CACHE_NAME).read_text(encoding="utf-8")) == rows
    assert index.rows(tmp_path / "engines") == rows


def test_refresh_asks_once_for_each_list_and_folder(tmp_path: Path) -> None:
    index = PublishedIndex()
    with patch.object(engine_index, "fetch_index", return_value=None) as fetch:
        index.refresh("https://example.test/a.json", tmp_path / "one")
        index.refresh("https://example.test/a.json", tmp_path / "one")
        index.refresh("https://example.test/a.json", tmp_path / "two")
        index.refresh("https://example.test/b.json", tmp_path / "one")
    assert fetch.call_count == 3


def test_refresh_says_on_every_call_whether_the_list_was_read(tmp_path: Path) -> None:
    url = "https://example.test/list.json"
    index = PublishedIndex()
    with patch.object(engine_index, "fetch_index", return_value=None):
        index.refresh_in_background(url, tmp_path / "down")
        wait_for_refresh()
        assert [index.refresh(url, tmp_path / "down") for _ in range(2)] == [False, False]
        assert index.refresh("", tmp_path / "down") is True
    with patch.object(engine_index, "fetch_index", return_value=[]):
        assert [index.refresh(url, tmp_path / "up") for _ in range(2)] == [True, True]
    _index([_row(_base(), version="1.9.5")], tmp_path)
    assert index.refresh(url, tmp_path) is True


def test_a_fresh_cache_means_no_request(tmp_path: Path) -> None:
    rows = [_row(_base(), version="1.9.5")]
    cache = _index(rows, tmp_path)
    index = PublishedIndex()
    moment = cache.stat().st_mtime + CACHE_TTL_S - 1
    with patch.object(engine_index, "fetch_index") as fetch:
        index.refresh("https://example.test/list.json", tmp_path, now=moment)
    fetch.assert_not_called()
    assert index.rows(tmp_path) == rows


def test_a_stale_cache_is_read_again(tmp_path: Path) -> None:
    old = [_row(_base(), version="1.9.5")]
    new = [_row(_base(), version="1.9.6")]
    cache = _index(old, tmp_path)
    index = PublishedIndex()
    moment = cache.stat().st_mtime + CACHE_TTL_S + 1
    with patch.object(engine_index, "fetch_index", return_value=new) as fetch:
        index.refresh("https://example.test/list.json", tmp_path, now=moment)
    fetch.assert_called_once()
    assert index.rows(tmp_path) == new


def test_a_fresh_cache_that_is_not_a_list_is_fetched_again(tmp_path: Path) -> None:
    (tmp_path / CACHE_NAME).write_text("{not json", encoding="utf-8")
    index = PublishedIndex()
    with patch.object(engine_index, "fetch_index", return_value=None) as fetch:
        index.refresh("https://example.test/list.json", tmp_path)
    fetch.assert_called_once()
    assert index.rows(tmp_path) == []


def test_an_empty_url_turns_the_check_off(tmp_path: Path) -> None:
    index = PublishedIndex()
    with patch.object(engine_index, "fetch_index") as fetch:
        index.refresh("", tmp_path)
    fetch.assert_not_called()


def test_a_failed_fetch_leaves_the_compiled_list(tmp_path: Path) -> None:
    index = PublishedIndex()
    with patch.object(engine_index, "fetch_index", return_value=None):
        index.refresh("https://example.test/list.json", tmp_path)
    assert index.effective_rows(tmp_path) == compiled_rows()


def test_an_unwritable_cache_folder_does_not_stop_the_refresh(tmp_path: Path) -> None:
    blocker = tmp_path / "engines"
    blocker.write_text("a file where the folder should be", encoding="utf-8")
    rows = [_row(_base(), version="1.9.5")]
    index = PublishedIndex()
    with patch.object(engine_index, "fetch_index", return_value=rows):
        index.refresh("https://example.test/list.json", blocker)
    assert index.rows(blocker) == rows


def test_effective_rows_hold_a_published_row_the_record_lacks_once(tmp_path: Path) -> None:
    base = _base()
    newer = _row(base, version="1.9.5")
    same_slot = _row(base, build=9)
    _index([newer, same_slot], tmp_path)
    rows = PublishedIndex().effective_rows(tmp_path)
    assert newer in rows
    assert same_slot not in rows
    assert len(rows) == len(compiled_rows()) + 1


def test_manifests_hold_only_the_published_rows_and_rebuild_when_the_rows_change(
    tmp_path: Path,
) -> None:
    index = PublishedIndex()
    first = index.manifests(tmp_path)
    assert first == {}
    assert index.manifests(tmp_path) is first
    _index([_row(_base(), version="1.9.5")], tmp_path)
    index.reset()
    assert set(index.manifests(tmp_path)["tei"]) == {"1.9.5"}


def test_the_module_instance_starts_with_no_rows(tmp_path: Path) -> None:
    assert PUBLISHED.rows(tmp_path) == []


def test_the_fetch_limit_is_ten_seconds() -> None:
    assert engine_index.FETCH_TIMEOUT_S == 10.0


def test_fetch_index_asks_the_url_with_the_limit() -> None:
    rows = [_row(_base(), version="1.9.5")]
    with patch.object(engine_index.httpx, "get", return_value=_response(rows)) as get:
        fetch_index("https://example.test/list.json")
    assert get.call_args.args == ("https://example.test/list.json",)
    assert get.call_args.kwargs == {
        "timeout": engine_index.FETCH_TIMEOUT_S,
        "follow_redirects": True,
    }


def test_fetch_index_gives_up_on_a_server_that_answers_after_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = json.dumps([_row(_base(), version="1.9.5")]).encode()
    release = threading.Event()

    class Slow(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            release.wait(5)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(engine_index, "FETCH_TIMEOUT_S", 0.3)
    try:
        started = time.monotonic()
        assert fetch_index(f"http://127.0.0.1:{server.server_address[1]}/list.json") is None
        assert time.monotonic() - started < 4
    finally:
        release.set()
        server.shutdown()
        server.server_close()


def test_fetch_index_reads_a_list_from_a_server() -> None:
    rows = [_row(_base(), version="1.9.5")]
    body = json.dumps(rows).encode()

    class Fast(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fast)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert fetch_index(f"http://127.0.0.1:{server.server_address[1]}/list.json") == rows
    finally:
        server.shutdown()
        server.server_close()


def test_offer_goes_on_past_a_row_that_is_not_a_wheel_name() -> None:
    bad = {"file": "not-a-wheel.whl", "url": "x", "sha256": "0" * 64, "size": 1}
    good = _row(_base(), version="1.9.5")
    assert offer([bad, good], "tei", "linux-x86_64-cpu", ("1.9.4", 1), LILBEE) == good


def test_offer_goes_on_past_a_row_for_another_cell_or_out_of_range() -> None:
    other = _row(_base("tei", "macos-arm64-metal"), version="1.9.7")
    outside = _row(_base(), version="1.9.6", lilbee=OUT_OF_RANGE)
    good = _row(_base(), version="1.9.5")
    found = offer([other, outside, good], "tei", "linux-x86_64-cpu", ("1.9.4", 1), LILBEE)
    assert found == good


def test_offer_keeps_the_first_of_two_rows_that_tie() -> None:
    first = _row(_base(), version="1.9.5")
    twin = dict(first, sha256="e" * 64)
    assert offer([first, twin], "tei", "linux-x86_64-cpu", ("1.9.4", 1), LILBEE) is first


def test_offer_names_a_row_one_build_above_the_installed_one() -> None:
    row = _row(_base(), build=3)
    assert offer([row], "tei", "linux-x86_64-cpu", ("1.9.4", 2), LILBEE) == row
    assert offer([row], "tei", "linux-x86_64-cpu", ("1.9.4", 3), LILBEE) is None


def test_checked_rows_checks_every_row_range_after_a_row_with_none() -> None:
    plain = _row(_base(), version="1.9.5")
    bad = _row(_base(), version="1.9.6", lilbee="not a range")
    assert checked_rows([plain, bad]) is None
    assert checked_rows([plain, _row(_base(), version="1.9.6", lilbee=IN_RANGE)]) is not None


@pytest.mark.parametrize("value", [[">=0.1"], 7, None], ids=["list", "number", "null"])
def test_checked_rows_refuses_a_range_that_is_not_text_and_logs_why(
    value: object, caplog: pytest.LogCaptureFixture
) -> None:
    row = dict(_row(_base(), version="1.9.5"), lilbee=value)
    with caplog.at_level(logging.DEBUG, logger=engine_index.__name__):
        assert checked_rows([row]) is None
    assert f"{row['file']}: the range {value!r} is not text." in caplog.text


def test_a_cache_is_a_single_json_list_with_no_scratch_file_beside_it(tmp_path: Path) -> None:
    rows = [_row(_base(), version="1.9.5")]
    folder = tmp_path / "deep" / "engines"
    engine_index._write_cache(folder / CACHE_NAME, rows)
    assert [p.name for p in folder.iterdir()] == [CACHE_NAME]
    assert json.loads((folder / CACHE_NAME).read_text(encoding="utf-8")) == rows


def test_a_cache_that_cannot_be_written_leaves_the_old_one_alone(tmp_path: Path) -> None:
    old = [_row(_base(), version="1.9.5")]
    cache = _index(old, tmp_path)
    with patch.object(Path, "replace", side_effect=OSError("denied")):
        engine_index._write_cache(cache, [_row(_base(), version="1.9.6")])
    assert json.loads(cache.read_text(encoding="utf-8")) == old


def test_a_cache_as_old_as_the_limit_is_stale(tmp_path: Path) -> None:
    cache = _index([_row(_base(), version="1.9.5")], tmp_path)
    mtime = cache.stat().st_mtime
    assert engine_index._fresh(cache, mtime + CACHE_TTL_S - 1) is True
    assert engine_index._fresh(cache, mtime + CACHE_TTL_S) is False
    assert engine_index._fresh(tmp_path / "missing.json", mtime) is False


def test_the_cache_limit_is_one_day() -> None:
    assert CACHE_TTL_S == 24 * 3600


def test_a_missing_or_broken_cache_reads_as_none(tmp_path: Path) -> None:
    assert engine_index._read_cache(tmp_path / "missing.json") is None
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert engine_index._read_cache(tmp_path / "broken.json") is None


def test_the_public_version_is_the_part_before_the_local_label() -> None:
    assert engine_index.public_version("0+git1a2b3c4") == engine_index.public_version("0")
    assert str(engine_index.public_version("1.9.4")) == "1.9.4"


def test_the_slot_of_a_row_is_its_engine_version_and_cell() -> None:
    row = _row(_base(), version="1.9.5")
    assert engine_index._slot(row) == ("tei", "1.9.5", "linux-x86_64-cpu")


def test_the_compiled_rows_are_the_rows_of_the_shipped_record() -> None:
    rows = compiled_rows()
    assert rows
    assert all(set(row) >= {"file", "url", "sha256", "size"} for row in rows)


def test_a_new_index_holds_nothing_and_has_checked_nothing(tmp_path: Path) -> None:
    index = PublishedIndex()
    assert index.rows(tmp_path) == []
    assert index.manifests(tmp_path) == {}
    with patch.object(engine_index, "fetch_index", return_value=None) as fetch:
        index.refresh("https://example.test/list.json", tmp_path)
    fetch.assert_called_once_with("https://example.test/list.json")


def test_reset_forgets_the_rows_and_the_once_only_check(tmp_path: Path) -> None:
    rows = [_row(_base(), version="1.9.5")]
    index = PublishedIndex()
    with patch.object(engine_index, "fetch_index", return_value=rows) as fetch:
        index.refresh("https://example.test/list.json", tmp_path)
        index.reset()
        (tmp_path / CACHE_NAME).unlink()
        index.refresh("https://example.test/list.json", tmp_path)
    assert fetch.call_count == 2


def test_a_background_refresh_reads_the_list_once_for_each_list_and_folder(tmp_path: Path) -> None:
    index = PublishedIndex()
    with patch.object(engine_index, "fetch_index", return_value=None) as fetch:
        for _ in range(3):
            index.refresh_in_background("https://example.test/list.json", tmp_path / "one")
            wait_for_refresh()
        assert fetch.call_count == 1
        index.refresh_in_background("https://example.test/list.json", tmp_path / "two")
        index.refresh_in_background("https://example.test/other.json", tmp_path / "one")
        wait_for_refresh()
    assert fetch.call_count == 3


def test_a_background_refresh_starts_one_thread_for_one_list_and_folder(tmp_path: Path) -> None:
    index = PublishedIndex()
    with patch.object(index, "refresh") as refresh:
        for _ in range(3):
            index.refresh_in_background("https://example.test/list.json", tmp_path)
        wait_for_refresh()
    refresh.assert_called_once_with("https://example.test/list.json", tmp_path)


def test_a_background_refresh_starts_no_thread_for_an_empty_url(tmp_path: Path) -> None:
    index = PublishedIndex()
    with patch.object(index, "refresh") as refresh:
        index.refresh_in_background("", tmp_path)
        wait_for_refresh()
    refresh.assert_not_called()


def test_reset_lets_the_background_refresh_run_again(tmp_path: Path) -> None:
    index = PublishedIndex()
    with patch.object(engine_index, "fetch_index", return_value=None) as fetch:
        index.refresh_in_background("https://example.test/list.json", tmp_path)
        wait_for_refresh()
        index.reset()
        index.refresh_in_background("https://example.test/list.json", tmp_path)
        wait_for_refresh()
    assert fetch.call_count == 2


class _HeldFetch:
    """A stand-in for ``fetch_index`` that answers when the test lets it."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.asked = threading.Event()
        self.answer = threading.Event()
        self.calls = 0

    def __call__(self, url: str) -> list[dict[str, Any]]:
        self.calls += 1
        self.asked.set()
        assert self.answer.wait(30)
        return self.rows


def test_the_rows_are_read_while_a_background_request_is_open(tmp_path: Path) -> None:
    old, new = _row(_base(), version="1.9.5"), _row(_base(), version="1.9.6")
    cache = _index([old], tmp_path)
    os.utime(cache, (0, 0))
    held = _HeldFetch([new])
    index = PublishedIndex()
    with patch.object(engine_index, "fetch_index", held):
        index.refresh_in_background("https://example.test/list.json", tmp_path)
        try:
            assert held.asked.wait(30)
            assert [thread.daemon for thread in refresh_threads()] == [True]
            assert index.rows(tmp_path) == [old]
            assert set(index.manifests(tmp_path)["tei"]) == {"1.9.5"}
        finally:
            held.answer.set()
        wait_for_refresh()
    assert index.rows(tmp_path) == [new]
    assert set(index.manifests(tmp_path)["tei"]) == {"1.9.6"}


def test_a_reader_of_the_old_cache_does_not_undo_a_refresh(tmp_path: Path) -> None:
    old, new = _row(_base(), version="1.9.5"), _row(_base(), version="1.9.6")
    os.utime(_index([old], tmp_path), (0, 0))
    index = PublishedIndex()
    refreshes: list[threading.Thread] = []

    def read_during_a_refresh(cache: Path) -> list[dict[str, Any]]:
        index_refresh = threading.Thread(
            target=index.refresh, args=("https://example.test/list.json", tmp_path)
        )
        refreshes.append(index_refresh)
        index_refresh.start()
        index_refresh.join(0.3)
        return [old]

    with (
        patch.object(engine_index, "fetch_index", return_value=[new]),
        patch.object(engine_index, "_read_cache", read_during_a_refresh),
    ):
        assert index.rows(tmp_path) == [old]
        assert len(refreshes) == 1
        refreshes[0].join(30)
        assert index.rows(tmp_path) == [new]


def test_a_foreground_refresh_waits_for_the_open_background_request(tmp_path: Path) -> None:
    rows = [_row(_base(), version="1.9.5")]
    held = _HeldFetch(rows)
    index = PublishedIndex()
    release = threading.Timer(0.3, held.answer.set)
    with patch.object(engine_index, "fetch_index", held):
        index.refresh_in_background("https://example.test/list.json", tmp_path)
        assert held.asked.wait(30)
        release.start()
        index.refresh("https://example.test/list.json", tmp_path)
        assert index.rows(tmp_path) == rows
        wait_for_refresh()
    assert held.calls == 1


@pytest.mark.parametrize("host", ["127.0.0.1:8000", "localhost", "index.test"])
def test_a_row_with_an_http_address_is_refused_on_every_host(host: str) -> None:
    row = _row(_base(), version="1.9.5")
    assert checked_rows([row]) == [row]
    plain = {**row, "url": f"http://{host}/packs/{row['file']}"}
    assert checked_rows([plain]) is None
    with pytest.raises(PackRecordError, match="is not an https url"):
        build_manifests([plain])
