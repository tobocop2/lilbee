"""The shared fetch and cache of a published JSON document."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from lilbee.core import cached_fetch
from lilbee.core.cached_fetch import fetch_json, is_fresh, read_cache, write_cache

URL = "https://example.test/doc.json"


def _text_only(data: object) -> str | None:
    return data if isinstance(data, str) else None


def test_fetch_gives_the_validated_body() -> None:
    response = MagicMock()
    response.json.return_value = "body"
    with patch.object(cached_fetch.httpx, "get", return_value=response) as get:
        assert fetch_json(URL, _text_only, label="list", timeout=2.5) == "body"
    get.assert_called_once_with(URL, timeout=2.5, follow_redirects=True)


def test_fetch_gives_none_for_a_body_the_validator_refuses() -> None:
    response = MagicMock()
    response.json.return_value = 7
    with patch.object(cached_fetch.httpx, "get", return_value=response):
        assert fetch_json(URL, _text_only, label="list", timeout=1.0) is None


def test_fetch_logs_a_failure_and_gives_none(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=cached_fetch.__name__)
    with patch.object(cached_fetch.httpx, "get", side_effect=httpx.ConnectError("down")):
        assert fetch_json(URL, _text_only, label="list", timeout=1.0) is None
    assert [r.getMessage() for r in caplog.records] == [f"The list at {URL} cannot be read: down"]


def test_a_socks_proxy_without_its_package_gives_none(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:9")
    # A module entry of None makes its import raise, as for a package that is not installed.
    monkeypatch.setitem(sys.modules, "socksio", None)
    assert fetch_json(URL, _text_only, label="list", timeout=1.0) is None


def test_a_written_cache_reads_back(tmp_path: Path) -> None:
    cache = tmp_path / "deep" / "doc.json"
    assert write_cache(cache, "body", label="list") is True
    assert read_cache(cache, _text_only) == "body"
    assert [p.name for p in cache.parent.iterdir()] == ["doc.json"]


def test_a_cache_that_cannot_be_written_says_so_and_keeps_the_old_one(tmp_path: Path) -> None:
    cache = tmp_path / "doc.json"
    assert write_cache(cache, "old", label="list") is True
    with patch.object(Path, "replace", side_effect=OSError("denied")):
        assert write_cache(cache, "new", label="list") is False
    assert read_cache(cache, _text_only) == "old"


def test_a_missing_or_broken_cache_reads_as_none(tmp_path: Path) -> None:
    assert read_cache(tmp_path / "missing.json", _text_only) is None
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert read_cache(tmp_path / "broken.json", _text_only) is None


def test_a_cache_as_old_as_the_limit_is_stale(tmp_path: Path) -> None:
    cache = tmp_path / "doc.json"
    assert write_cache(cache, "body", label="list") is True
    written = cache.stat().st_mtime
    assert is_fresh(cache, written + 59, 60) is True
    assert is_fresh(cache, written + 60, 60) is False
    assert is_fresh(tmp_path / "missing.json", written, 60) is False
