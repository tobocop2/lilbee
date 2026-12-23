"""The pack list that the release manifests give."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from lilbee.providers.fleet.engine_record import PACKAGES_URL, build_manifests
from tests._pack_tools import (
    FIXTURES,
    PINS,
    UNSHIPPED,
    PacksRepository,
    apply_tool,
    manifest_of,
    pack,
    read_json,
    releases_by_tag,
)

ROCM = "llama.cpp-1.12032.1-4-linux-x86_64-rocm.tar.gz"


@dataclass
class Run:
    code: int
    lines: list[str]
    rows: str

    def failed(self) -> list[str]:
        return [line for line in self.lines if line.startswith("failed ")]


class Lane:
    """One run of the tool on a copy of the committed records."""

    def __init__(self, folder: Path, repository: PacksRepository, capsys: Any) -> None:
        self.folder = folder
        self.repository = repository
        self._capsys = capsys
        shutil.copy(FIXTURES / "engine_packs.json", folder / "engine_packs.json")

    def publish(self, tag: str, change: Any = None, manifest: bool = True) -> dict[str, Any]:
        """Publish the fixture release *tag*; *change* edits its manifest first."""
        release = copy.deepcopy(releases_by_tag()[tag])
        document = manifest_of(release, read_json("licences.json"))
        if change is not None:
            change(release, document)
        self.repository.publish(release, document if manifest else None)
        return release

    def text(self, name: str) -> str:
        return (self.folder / name).read_text(encoding="utf-8")

    def run(self, pins: dict[str, Any] = PINS) -> Run:
        code = apply_tool.apply(self.folder, pins)
        lines = self._capsys.readouterr().out.splitlines()
        return Run(code, lines, self.text("engine_packs.json"))


@pytest.fixture
def lane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> Lane:
    repository = PacksRepository()
    monkeypatch.setattr(pack.subprocess, "run", repository.run)
    return Lane(tmp_path, repository, capsys)


def committed() -> str:
    return (FIXTURES / "engine_packs.json").read_text(encoding="utf-8")


def file_of(row: dict[str, Any]) -> str:
    return str(row["url"]).rsplit("/", 1)[-1]


def rows_by_file(text: str) -> dict[str, dict[str, Any]]:
    return {file_of(row): row for row in json.loads(text)}


def test_replaying_the_batches_rewrites_the_pack_list_byte_for_byte(lane: Lane) -> None:
    # The tool refuses a list with no rows, so the replay starts from one committed row.
    seed = json.loads(committed())[:1]
    (lane.folder / "engine_packs.json").write_text(json.dumps(seed), encoding="utf-8")
    for tag in releases_by_tag():
        if tag != UNSHIPPED:
            lane.publish(tag)
    done = lane.run()
    assert (done.code, done.failed()) == (0, [])
    assert done.rows == committed()


def test_a_higher_build_moves_only_its_own_cell_and_licence(lane: Lane) -> None:
    def relicense(_: Any, document: dict[str, Any]) -> None:
        document["files"][0]["license"] = "MIT AND Zlib"

    lane.publish(UNSHIPPED, relicense)
    done = lane.run()
    before, after = rows_by_file(committed()), rows_by_file(done.rows)
    assert done.code == 0
    assert set(after) - set(before) == {ROCM}
    assert [n for n in set(before) - set(after)] == [ROCM.replace("-4-linux", "-3-linux")]
    assert all(after[name] == before[name] for name in set(before) & set(after))
    assert after[ROCM]["license"] == "MIT AND Zlib"
    assert f"changed llama.cpp linux-x86_64-rocm: {ROCM}" in done.lines


@pytest.mark.parametrize(("field", "value"), [("sha256", "0" * 64), ("size", 7)])
def test_a_wrong_sha256_or_size_fails_the_batch_and_names_its_engine(
    lane: Lane, field: str, value: object
) -> None:
    lane.publish(UNSHIPPED, lambda _, document: document["files"][0].update({field: value}))
    done = lane.run()
    assert done.code == 1
    assert [line.split(": ")[:2] for line in done.failed()] == [["failed llama.cpp", UNSHIPPED]]
    assert done.rows == committed()


def _list_an_absent_pack(_: Any, document: dict[str, Any]) -> None:
    entry = document["files"][0]
    url = entry["url"].replace("-rocm.", "-vulkan.")
    document["files"].append({**entry, "backend": "vulkan", "url": url})


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(_list_an_absent_pack, id="missing-asset"),
        pytest.param(lambda _, document: document["files"].clear(), id="unlisted-pack"),
    ],
)
def test_a_missing_asset_or_unlisted_pack_fails_the_batch(lane: Lane, change: Any) -> None:
    lane.publish(UNSHIPPED, change)
    done = lane.run()
    assert done.code == 1
    assert [line.split(": ")[:2] for line in done.failed()] == [["failed llama.cpp", UNSHIPPED]]
    assert done.rows == committed()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("engine", "nothing"),
        ("build", 0),
        ("platform", "win_amd64"),
        ("min_os", None),
        ("backend", "CPU"),
        ("url", "https://example.invalid/x.tar.gz"),
        ("url", f"{PACKAGES_URL}another-tag/{ROCM}"),
        ("license", ""),
    ],
)
def test_a_field_the_tool_cannot_accept_fails_the_batch(
    lane: Lane, field: str, value: object
) -> None:
    lane.publish(UNSHIPPED, lambda _, document: document["files"][0].update({field: value}))
    done = lane.run()
    assert (done.code, len(done.failed())) == (1, 1)
    assert done.rows == committed()


def test_a_new_build_without_a_manifest_fails_the_batch(lane: Lane) -> None:
    lane.publish(UNSHIPPED, manifest=False)
    done = lane.run()
    assert done.code == 1
    assert done.failed() == [
        f"failed llama.cpp: {UNSHIPPED}: the release has no engine-manifest.json."
    ]
    assert done.rows == committed()


def test_an_old_wheel_release_without_a_manifest_is_not_a_failure(lane: Lane) -> None:
    def as_wheels(release: dict[str, Any], _: dict[str, Any]) -> None:
        for asset in release["assets"]:
            asset["name"] = asset["name"].removesuffix(".tar.gz").removesuffix(".zip") + ".whl"

    lane.publish("engine-packs-20261118", as_wheels, manifest=False)
    done = lane.run()
    assert (done.code, done.failed()) == (0, [])
    assert done.rows == committed()


def test_a_bad_batch_does_not_hold_back_a_good_one(lane: Lane) -> None:
    lane.publish("engine-packs-20261208-tei", lambda _, d: d["files"][0].update(size=1))
    lane.publish(UNSHIPPED)
    done = lane.run()
    assert done.code == 1
    assert ROCM in rows_by_file(done.rows)


def test_drafts_older_builds_and_unpinned_versions_change_nothing(lane: Lane) -> None:
    lane.publish(UNSHIPPED, lambda release, _: release.update(draft=True))
    lane.publish("engine-packs-20261118")

    def unpinned(release: dict[str, Any], document: dict[str, Any]) -> None:
        release["tag_name"] = "engine-packs-next"
        entry = document["files"][0]
        name = file_of(entry).replace("1.12032.1-", "1.13000.1-")
        release["assets"][0]["name"] = name
        entry.update(version="1.13000.1")
        entry["url"] = entry["url"].replace(UNSHIPPED, "engine-packs-next")
        entry["url"] = entry["url"].rsplit("/", 1)[0] + f"/{name}"

    lane.publish(UNSHIPPED, unpinned)
    done = lane.run()
    assert (done.code, done.failed()) == (0, [])
    assert done.rows == committed()


@pytest.mark.parametrize("renamed", [False, True], ids=["one-name", "one-build"])
def test_one_file_name_or_build_with_two_contents_is_refused(lane: Lane, renamed: bool) -> None:
    lane.publish(UNSHIPPED)

    def other(release: dict[str, Any], document: dict[str, Any]) -> None:
        release["tag_name"] = "engine-packs-again"
        release["published_at"] = "2026-12-16T00:00:00Z"
        entry = document["files"][0]
        name = file_of(entry).replace(".tar.gz", ".zip") if renamed else file_of(entry)
        release["assets"][0].update(name=name, digest="sha256:" + "1" * 64)
        entry.update(sha256="1" * 64)
        entry["url"] = entry["url"].rsplit("/", 2)[0] + f"/engine-packs-again/{name}"

    lane.publish(UNSHIPPED, other)
    done = lane.run()
    assert done.code == 1
    assert [line.split(": ")[1] for line in done.failed()] == ["engine-packs-again"]
    assert ROCM in rows_by_file(done.rows)


def test_an_archive_takes_the_cell_of_a_wheel_row_with_the_same_build(lane: Lane) -> None:
    seed = [row for row in json.loads(committed()) if file_of(row) == ROCM]
    assert seed == []
    lane.publish(UNSHIPPED)
    first = lane.run()
    rows = json.loads(first.rows)
    for row in rows:
        if file_of(row) == ROCM:
            row["url"] = row["url"].removesuffix(".tar.gz") + ".whl"
            row["sha256"] = "2" * 64
    (lane.folder / "engine_packs.json").write_text(json.dumps(rows), encoding="utf-8")
    done = lane.run()
    assert (done.code, done.failed()) == (0, [])
    assert done.rows == first.rows


def test_unreadable_releases_write_nothing(
    lane: Lane, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    lane.repository.broken = True
    monkeypatch.setattr(apply_tool, "FLEET", lane.folder)
    assert apply_tool.main() == 1
    assert "HTTP 503" in capsys.readouterr().err
    assert lane.text("engine_packs.json") == committed()


TEI_RELEASE = "engine-packs-20261208-tei"


def moved(shipped: str, version: str, day: int, suffix: str) -> Any:
    """A change that makes a fixture release of *shipped* publish *version* on a later day."""

    def move(release: dict[str, Any], document: dict[str, Any]) -> None:
        tag = f"engine-packs-202701{day:02}-{suffix}"
        release.update(tag_name=tag, published_at=f"2027-01-{day:02}T00:00:00Z")
        for asset in release["assets"]:
            old = asset["name"]
            new = old.replace(f"-{shipped}-", f"-{version}-")
            asset.update(name=new, digest="sha256:" + hashlib.sha256(new.encode()).hexdigest())
            entry = next(e for e in document["files"] if file_of(e) == old)
            entry.update(version=version, sha256=pack.digest(asset))
            entry["url"] = f"{PACKAGES_URL}{tag}/{new}"

    return move


def tei_move(version: str, day: int) -> tuple[Any, dict[str, Any]]:
    """The TEI fixture release publishing *version*, and the pins that name it."""
    return moved("1.9.4", version, day, "tei"), {**PINS, "TEI_TAG": f"v{version}"}


IK_RELEASE = "engine-packs-20261208-ik5"


def ik_move(commit: str, day: int) -> tuple[Any, dict[str, Any]]:
    """The ik_llama.cpp fixture release publishing *commit*, and the pins that name it."""
    shipped = f"0+git{PINS['IK_LLAMA_COMMIT'][:12]}"
    move = moved(shipped, f"0+git{commit}", day, "ik")
    return move, {**PINS, "IK_LLAMA_COMMIT": commit}


def moved_names(version: str) -> dict[str, str]:
    """The names at *version* of the packs of the TEI release, by their shipped names."""
    return {
        name: name.replace("-1.9.4-", f"-{version}-")
        for name, row in rows_by_file(committed()).items()
        if f"/{TEI_RELEASE}/" in row["url"]
    }


CUDA_CELL = "cuda-sm90"
"""A cell that the moved TEI release holds; it publishes no CPU pack."""


def tei_versions(rows: str) -> set[str]:
    """The versions the list holds for the TEI cell of ``CUDA_CELL``."""
    table = build_manifests(json.loads(rows))["tei"]
    return {version for version, cells in table.items() if f"linux-x86_64-{CUDA_CELL}" in cells}


def test_a_new_pinned_version_without_a_manifest_fails_the_batch(lane: Lane) -> None:
    move, pins = tei_move("1.9.5", 4)
    lane.publish(TEI_RELEASE, move, manifest=False)
    done = lane.run(pins)
    assert done.code == 1
    assert done.failed() == [
        "failed TEI: engine-packs-20270104-tei: the release has no engine-manifest.json."
    ]
    assert done.rows == committed()


def test_a_version_move_keeps_the_row_an_older_install_counts(
    lane: Lane, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    move, pins = tei_move("1.9.5", 4)
    lane.publish(TEI_RELEASE, move)
    done = lane.run(pins)
    assert done.code == 0
    assert tei_versions(done.rows) == {"1.9.4", "1.9.5"}
    before, after = rows_by_file(committed()), rows_by_file(done.rows)
    assert set(after) == set(before) | set(moved_names("1.9.5").values())
    assert {name: after[name] for name in before} == before


def test_a_third_version_drops_the_oldest(lane: Lane) -> None:
    move, pins = tei_move("1.9.5", 4)
    lane.publish(TEI_RELEASE, move)
    assert tei_versions(lane.run(pins).rows) == {"1.9.4", "1.9.5"}
    move, pins = tei_move("1.9.6", 5)
    lane.publish(TEI_RELEASE, move)
    done = lane.run(pins)
    assert done.code == 0
    assert tei_versions(done.rows) == {"1.9.5", "1.9.6"}
    second, third = moved_names("1.9.5"), moved_names("1.9.6")
    kept = set(rows_by_file(committed())) - set(second)
    assert set(rows_by_file(done.rows)) == kept | set(second.values()) | set(third.values())


def test_of_two_git_versions_the_one_released_later_is_kept(lane: Lane) -> None:
    """Both commits sort below the shipped one by name, so only the release date orders them."""
    for commit, day in (("000000000001", 4), ("555555555555", 5)):
        move, pins = ik_move(commit, day)
        lane.publish(IK_RELEASE, move)
        done = lane.run(pins)
        assert done.code == 0
    versions = build_manifests(json.loads(done.rows))["ik_llama.cpp"]
    assert set(versions) == {"0+git000000000001", "0+git555555555555"}
