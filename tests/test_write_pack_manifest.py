"""The manifest of one engine pack release."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from tests._pack_tools import (
    UNSHIPPED,
    PacksRepository,
    manifest_of,
    pack,
    read_json,
    releases_by_tag,
    wheel_file,
    writer,
)

TAG = "engine-packs-20261127"


@pytest.fixture
def draft(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder with the wheels of a draft release that ``gh`` lists."""
    release = releases_by_tag()[TAG]
    release["draft"] = True
    repository = PacksRepository()
    repository.publish(releases_by_tag()[UNSHIPPED], None)
    repository.publish(release, None)
    monkeypatch.setattr(pack.subprocess, "run", repository.run)
    licences = read_json("licences.json")
    for name in pack.wheel_assets(release):
        wheel_file(tmp_path, name, licences[name])
    return tmp_path


def test_the_manifest_of_a_draft_release_takes_digests_and_wheel_licences(
    draft: Path, capsys: pytest.CaptureFixture
) -> None:
    assert writer.main([TAG, str(draft)]) == 0
    expected = manifest_of(releases_by_tag()[TAG], read_json("licences.json"))
    assert capsys.readouterr().out == json.dumps(expected, indent=2) + "\n"


def test_a_release_wheel_with_no_local_file_fails(
    draft: Path, capsys: pytest.CaptureFixture
) -> None:
    missing = sorted(draft.iterdir())[0]
    missing.rename(draft.parent / "elsewhere.whl")
    assert writer.main([TAG, str(draft)]) == 1
    captured = capsys.readouterr()
    assert missing.name in captured.err
    assert captured.out == ""


def test_an_unknown_release_fails(draft: Path, capsys: pytest.CaptureFixture) -> None:
    assert writer.main(["engine-packs-none", str(draft)]) == 1
    assert "engine-packs-none" in capsys.readouterr().err


@pytest.mark.parametrize("metadata", ["no-licence", "no-metadata"])
def test_a_wheel_without_a_licence_fails(
    draft: Path, capsys: pytest.CaptureFixture, metadata: str
) -> None:
    wheel = sorted(draft.iterdir())[0]
    if metadata == "no-licence":
        wheel_file(draft, wheel.name, "")
    else:
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("lilbee_engine/binary", "x")
    assert writer.main([TAG, str(draft)]) == 1
    assert wheel.name in capsys.readouterr().err


def test_a_release_asset_without_a_digest_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    release = releases_by_tag()[TAG]
    for asset in release["assets"]:
        asset["digest"] = None
    repository = PacksRepository()
    repository.publish(release, None)
    monkeypatch.setattr(pack.subprocess, "run", repository.run)
    licences = read_json("licences.json")
    for name in pack.wheel_assets(release):
        wheel_file(tmp_path, name, licences[name])
    assert writer.main([TAG, str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert "sha256" in captured.err
    assert captured.out == ""
