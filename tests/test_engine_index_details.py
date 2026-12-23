"""The published engine list: what it logs, how it reads and writes its cache, and its state."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from lilbee._generated.engine_pins import TEI_VERSION
from lilbee.core import cached_fetch
from lilbee.core.cached_fetch import read_cache, write_cache
from lilbee.providers.fleet import engine_index, engine_manifest
from lilbee.providers.fleet.engine_index import (
    CACHE_NAME,
    PublishedIndex,
    _check_ranges,
    checked_rows,
    compiled_rows,
    fetch_index,
)
from lilbee.providers.fleet.engine_record import PACKAGES_URL, PackRecordError
from lilbee.providers.fleet.engine_store import InstalledEngine
from lilbee.providers.fleet.engine_update import candidate_lock, newer_pack
from lilbee.providers.fleet.engines.choice import built_tool
from tests.test_engine_index import _base, _index, _response, _row
from tests.test_engine_update import HOST

LOGGER = "lilbee.providers.fleet.engine_index"
FETCH_LOGGER = "lilbee.core.cached_fetch"
UTF8 = "utf-8"


def _messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name in (LOGGER, FETCH_LOGGER)]


def test_an_unusable_list_is_logged_with_the_reason(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    assert checked_rows([{"file": "nothing"}]) is None
    [message] = _messages(caplog)
    assert message.startswith("The published engine list is not usable: ")
    assert "nothing" in message


def test_a_list_that_cannot_be_read_is_logged_with_its_address(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger=FETCH_LOGGER)
    url = "https://example.test/list.json"
    failing = _response(raises=OSError("no route"))
    with patch.object(cached_fetch.httpx, "get", return_value=failing):
        assert fetch_index(url) is None
    assert _messages(caplog) == [f"The published engine list at {url} cannot be read: no route"]


def test_a_cache_that_cannot_be_written_is_logged_with_its_path(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger=FETCH_LOGGER)
    cache = tmp_path / CACHE_NAME
    with patch.object(Path, "replace", side_effect=OSError("read only")):
        assert write_cache(cache, [], label="engine list") is False
    assert _messages(caplog) == [f"The engine list cache {cache} cannot be written: read only"]


def test_a_range_that_is_no_specifier_names_its_file_and_the_range() -> None:
    row = {**_row(_base(), version="1.9.5"), "lilbee": "not a range"}
    with pytest.raises(PackRecordError) as raised:
        _check_ranges([row])
    assert str(raised.value) == (
        f"{row['file']}: the range 'not a range' is not a version specifier."
    )


class _Reads:
    """Records the encoding of each text read and write of a path."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.read: list[str | None] = []
        self.write: list[str | None] = []
        real_read, real_write = Path.read_text, Path.write_text

        def read(path: Path, encoding: str | None = None, errors: str | None = None) -> str:
            self.read.append(encoding)
            return real_read(path, encoding=encoding, errors=errors)

        def write(path: Path, data: str, encoding: str | None = None, **kwargs: Any) -> int:
            self.write.append(encoding)
            return real_write(path, data, encoding=encoding, **kwargs)

        monkeypatch.setattr(Path, "read_text", read)
        monkeypatch.setattr(Path, "write_text", write)


def test_the_cache_is_written_and_read_as_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [_row(_base(), version="1.9.5")]
    seen = _Reads(monkeypatch)
    write_cache(tmp_path / CACHE_NAME, rows, label="engine list")
    assert read_cache(tmp_path / CACHE_NAME, checked_rows) == rows
    assert seen.write == [UTF8]
    assert seen.read == [UTF8]


def test_the_compiled_record_is_read_as_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    encodings: list[str | None] = []
    record = MagicMock()
    record.read_text.side_effect = lambda encoding=None: encodings.append(encoding) or "[]"
    files = MagicMock()
    files.joinpath.return_value = record
    monkeypatch.setattr(engine_index.resources, "files", lambda package: files)
    assert compiled_rows() == []
    assert encodings == [UTF8]


def test_the_rows_follow_the_folder_that_is_asked_for(tmp_path: Path) -> None:
    first, second = tmp_path / "one", tmp_path / "two"
    for folder in (first, second):
        folder.mkdir()
    one, two = _row(_base(), version="1.9.5"), _row(_base(), version="1.9.6")
    _index([one], first)
    _index([two], second)
    index = PublishedIndex()
    assert index.rows(first) == [one]
    assert index.rows(second) == [two]
    assert index.rows(first) == [one]


def test_the_digest_table_follows_the_rows_that_a_fetch_replaces(tmp_path: Path) -> None:
    index = PublishedIndex()
    assert index.manifests(tmp_path) == {}
    fetched = [_row(_base(), version="1.9.5")]
    with patch.object(engine_index, "fetch_index", return_value=fetched):
        index.refresh("https://example.test/list.json", tmp_path, now=1.0)
    assert set(index.manifests(tmp_path)["tei"]) == {"1.9.5"}


def test_a_published_engine_that_the_record_lacks_joins_the_compiled_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _row(_base(), version="1.9.5")
    published = {"tei": {"1.9.5": {"linux-x86_64-cpu": {"sha256": row["sha256"]}}}}
    monkeypatch.setattr(engine_manifest, "MANIFESTS", {})
    monkeypatch.setattr(
        type(engine_manifest.PUBLISHED), "refresh_in_background", staticmethod(lambda *_a: None)
    )
    monkeypatch.setattr(
        type(engine_manifest.PUBLISHED), "manifests", staticmethod(lambda folder: published)
    )
    assert engine_manifest.effective_manifests() == published


def test_a_new_cell_of_a_shipped_version_keeps_the_other_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lilbee.core.config import cfg
    from lilbee.providers.fleet.engine_store import engines_root

    shipped = set(engine_manifest.MANIFESTS["tei"][TEI_VERSION])
    name = f"lilbee_engine_tei-{TEI_VERSION}-1.cpu-py3-none-win_amd64.whl"
    added = {**_base(), "file": name, "url": f"{PACKAGES_URL}engine-packs-next/{name}"}
    monkeypatch.setattr(cfg, "models_dir", tmp_path / "models")
    monkeypatch.setattr(cfg, "engine_index_url", "")
    engines_root(cfg.models_dir).mkdir(parents=True)
    write_cache(engines_root(cfg.models_dir) / CACHE_NAME, [added], label="engine list")

    cells = engine_manifest.effective_manifests()["tei"][TEI_VERSION]

    assert "windows-x86_64-cpu" not in shipped
    assert set(cells) == shipped | {"windows-x86_64-cpu"}
    assert set(engine_manifest.MANIFESTS["tei"][TEI_VERSION]) == shipped


def test_the_newest_pack_is_held_to_the_range_of_this_lilbee() -> None:
    build = InstalledEngine(
        "tei", "1.9.4", "cpu", _base()["sha256"], ("MIT",), "2026-01-01", Path("/x"), None
    )
    ranged = _row(_base(), version="1.9.5", lilbee=">=0.9")
    assert newer_pack(build, HOST, "0.6.5", [ranged], [_base()]) is None
    assert newer_pack(build, HOST, "0.9.1", [ranged], [_base()]) == ranged


def test_the_candidate_lock_takes_the_backend_that_is_asked_for() -> None:
    pin = {"backend": "other", "tool": "t", "launch": ["t"], "licenses": ["MIT"]}
    row = _row(_base(), version="1.9.5")
    with patch("lilbee.providers.fleet.engine_update.pin_lock") as make:
        candidate_lock(pin, row, "cpu")
    assert make.call_args.args[0]["backend"] == "cpu"
    assert make.call_args.args[0]["version"] == "1.9.5"
    assert make.call_args.args[0]["sha256"] == row["sha256"]


def test_the_newest_installed_build_wins_by_version_not_by_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lilbee.core.config import cfg
    from lilbee.providers.fleet.engine_store import engines_root

    cfg.models_dir = tmp_path / "models"
    for version in ("1.9.9", "1.9.10", "1.9.4"):
        (engines_root(cfg.models_dir) / "tei" / f"{version}-cpu").mkdir(parents=True)
    key = "linux-x86_64-cpu"
    cells = {"tei": {v: {key: {}} for v in ("1.9.9", "1.9.10", "1.9.4")}}
    monkeypatch.setattr(engine_manifest, "effective_manifests", lambda: cells)
    assert engine_manifest.pinned_version("tei", "1.0.0", HOST, "cpu") == "1.9.10"


def test_an_engine_that_the_table_does_not_know_keeps_the_version_it_was_asked_for(
    tmp_path: Path,
) -> None:
    from lilbee.core.config import cfg
    from lilbee.providers.fleet.engine_store import engines_root

    cfg.models_dir = tmp_path / "models"
    (engines_root(cfg.models_dir) / "unlisted" / "2.0-cpu").mkdir(parents=True)
    assert engine_manifest.pinned_version("unlisted", "1.0", HOST, "cpu") == "1.0"


def test_the_platforms_of_a_version_hold_the_cell_of_the_host_or_nothing() -> None:
    from lilbee.providers.fleet.engine_manifest import MANIFESTS

    key = "linux-x86_64-cpu"
    assert engine_manifest.pack_platforms("tei", TEI_VERSION, HOST, "cpu") == {
        key: MANIFESTS["tei"][TEI_VERSION][key]
    }
    assert engine_manifest.pack_platforms("tei", "0.0.0", HOST, "cpu") == {}
    assert engine_manifest.pack_platforms("tei", TEI_VERSION, HOST, None) == {}


def test_the_tool_is_found_in_the_bin_folder_of_a_build(tmp_path: Path) -> None:
    for name in ("other", "tool.exe", "tool"):
        target = tmp_path / "pkg" / "bin" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding=UTF8)
    assert built_tool(tmp_path, "tool") == tmp_path / "pkg" / "bin" / "tool"
    assert built_tool(tmp_path, "none") is None
    assert built_tool(tmp_path / "empty", "tool") is None


def test_a_cache_file_that_is_not_json_reads_as_no_rows(tmp_path: Path) -> None:
    (tmp_path / CACHE_NAME).write_text("{", encoding=UTF8)
    assert PublishedIndex().rows(tmp_path) == []
