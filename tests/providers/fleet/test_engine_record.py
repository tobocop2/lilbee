"""The pack record is read at run time and each row is checked when it loads."""

from __future__ import annotations

import json
from importlib import resources
from typing import Any

import pytest

from lilbee.core.client_text import client_words
from lilbee.providers.fleet import engine_manifest, engine_record
from lilbee.providers.fleet.engine_record import (
    PackRecordError,
    build_licences,
    build_manifests,
    read_record,
)

PREFIX = "https://index.test/packs/"
SHA = "a" * 64


def row(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "engine": "tei",
        "version": "1.9.4",
        "build": 1,
        "platform": "linux-x86_64",
        "min_os": "2.34",
        "backend": "cpu",
        "url": PREFIX + "tei-1.9.4-1-linux-x86_64-cpu.tar.gz",
        "sha256": SHA,
        "size": 1,
        "license": "Apache-2.0",
    }
    return {**base, **changes}


def _shipped_rows() -> list[dict[str, Any]]:
    text = (
        resources.files("lilbee.providers.fleet")
        .joinpath("engine_packs.json")
        .read_text(encoding="utf-8")
    )
    rows: list[dict[str, Any]] = json.loads(text)
    return rows


def test_the_tables_are_built_from_the_shipped_record() -> None:
    rows = _shipped_rows()
    assert rows
    assert build_manifests(read_record()) == engine_manifest.MANIFESTS
    assert build_licences(read_record()) == engine_manifest.LICENCES
    by_url = {
        cell["url"]: cell
        for versions in engine_manifest.MANIFESTS.values()
        for cells in versions.values()
        for cell in cells.values()
    }
    assert set(by_url) == {entry["url"] for entry in rows}
    for entry in rows:
        got = by_url[entry["url"]]
        assert (got["sha256"], got["size"]) == (entry["sha256"], entry["size"])
    assert {entry["engine"] for entry in rows} == {
        "llama.cpp",
        "ik_llama.cpp",
        "lemonade",
        "mistral.rs",
        "mlx",
        "ovms",
        "tei",
    }


def test_a_row_becomes_a_cell_of_its_engine_and_version() -> None:
    entry = row(size=99)
    cell = {"sha256": SHA, "url": entry["url"], "size": 99, "min_os": "2.34"}
    assert build_manifests([entry]) == {"tei": {"1.9.4": {"linux-x86_64-cpu": cell}}}
    assert build_licences([entry]) == {"tei": {"1.9.4": {"linux-x86_64-cpu": "Apache-2.0"}}}


def test_a_windows_row_has_no_floor() -> None:
    entry = row(platform="windows-x86_64", min_os=None)
    assert build_manifests([entry])["tei"]["1.9.4"]["windows-x86_64-cpu"]["min_os"] is None


def test_each_version_of_a_cell_keeps_its_own_digest_whatever_the_row_order() -> None:
    newer = row(version="1.10.0", sha256="b" * 64)
    versions = build_manifests([newer, row()])["tei"]
    assert versions["1.9.4"]["linux-x86_64-cpu"]["sha256"] == SHA
    assert versions["1.10.0"]["linux-x86_64-cpu"]["sha256"] == "b" * 64


def test_two_rows_for_one_version_and_cell_are_refused() -> None:
    with pytest.raises(PackRecordError, match=r"^row 2: tei 1\.9\.4 already has a pack"):
        build_manifests([row(), row(build=2, sha256="b" * 64)])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("engine", "nope"),
        ("version", "1\n9"),
        ("version", "1%2f9"),
        ("build", 0),
        ("build", "1"),
        ("platform", "linux-aarch64"),
        ("min_os", "2"),
        ("backend", "CPU"),
        ("sha256", "abc"),
        ("sha256", f"sha256:{SHA}"),
        ("sha256", SHA.upper()),
        ("sha256", None),
        ("size", 0),
        ("size", -5),
        ("size", 1.5),
        ("size", True),
        ("size", "5"),
        ("size", None),
        ("license", ""),
        ("url", "http://index.test/packs/x.tar.gz"),
        ("url", "https://index.test/x.tar.gz"),
        ("url", PREFIX + "..%2f..%2fevil/x.tar.gz"),
        ("url", PREFIX + "..%5cevil/x.tar.gz"),
        ("url", PREFIX + "..\\evil/x.tar.gz"),
        ("url", PREFIX + "/x.tar.gz"),
        ("url", PREFIX + "x//x.tar.gz"),
        ("url", PREFIX + "%252e%252e/x.tar.gz"),
        ("url", PREFIX + "t%3F/x.tar.gz"),
        ("url", PREFIX + "t%00/x.tar.gz"),
        ("url", PREFIX + "a b/x.tar.gz"),
        ("url", PREFIX + "..;/..;/x.tar.gz"),
        ("url", PREFIX + "t\n/x.tar.gz"),
        ("url", PREFIX + "../x.tar.gz"),
    ],
)
def test_a_bad_value_is_refused_with_the_row_and_the_field(field: str, value: object) -> None:
    with pytest.raises(PackRecordError, match=rf"^row 1: {field}: "):
        build_manifests([row(**{field: value})])


@pytest.mark.parametrize("field", list(row()))
def test_a_missing_field_is_refused_by_name(field: str) -> None:
    entry = {key: value for key, value in row().items() if key != field}
    with pytest.raises(PackRecordError, match=rf"^row 1: {field}: "):
        build_manifests([entry])


def test_an_unknown_field_is_refused() -> None:
    with pytest.raises(PackRecordError, match=r"^row 1: file: "):
        build_manifests([row(file="x")])


@pytest.mark.parametrize(
    ("platform", "floor"), [("linux-x86_64", None), ("windows-x86_64", "2.34")]
)
def test_only_a_windows_row_has_no_floor(platform: str, floor: str | None) -> None:
    refusal = r"^row 1: the row: .*must be empty on Windows and set on every other"
    with pytest.raises(PackRecordError, match=refusal):
        build_manifests([row(platform=platform, min_os=floor)])


def test_a_record_with_no_rows_is_refused() -> None:
    with pytest.raises(PackRecordError, match=r"^the pack record has no rows") as raised:
        build_manifests([])
    assert client_words(raised.value) == str(raised.value)


def test_a_row_that_is_not_an_object_is_refused() -> None:
    with pytest.raises(PackRecordError, match=r"^row 2: the row: "):
        build_manifests([row(), "x"])


def test_a_record_that_is_not_a_list_is_refused() -> None:
    with pytest.raises(PackRecordError, match=r"^the pack record is not a list of rows\.$"):
        build_manifests({"engine": "tei"})


def test_a_record_that_is_not_json_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Text:
        def joinpath(self, _name: str) -> _Text:
            return self

        def read_text(self, encoding: str) -> str:
            return "[{"

    monkeypatch.setattr(engine_record.resources, "files", lambda _package: _Text())
    with pytest.raises(PackRecordError, match="not JSON"):
        read_record()


def test_the_public_version_drops_the_local_label() -> None:
    assert str(engine_record.public_version("0+gitabc")) == "0"


def test_the_pack_base_is_the_release_downloads_of_the_packs_repository() -> None:
    assert (
        engine_record.PACKAGES_URL
        == "https://github.com/tobocop2/lilbee-engine-packs/releases/download/"
    )
