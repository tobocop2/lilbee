"""`lilbee licenses` prints the third-party notices that the executable bundles."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from lilbee.cli import app
from lilbee.cli.commands import meta
from lilbee.core.config import cfg

runner = CliRunner()


@pytest.fixture(autouse=True)
def _restore_json_mode() -> Iterator[None]:
    yield
    cfg.json_mode = False


@pytest.fixture
def notices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A notice folder with an index and two distributions, one with a nested text."""
    folder = tmp_path / "third_party"
    (folder / "zeta-2.0" / "licenses").mkdir(parents=True)
    (folder / "alpha-1.0").mkdir()
    (folder / "NOTICES.txt").write_text("Bundled:\nalpha-1.0\nzeta-2.0\n", encoding="utf-8")
    (folder / "alpha-1.0" / "LICENSE").write_text("alpha [bold]text[/bold]\n", encoding="utf-8")
    (folder / "zeta-2.0" / "licenses" / "COPYING").write_text("zeta text\n", encoding="utf-8")
    monkeypatch.setattr(meta, "_THIRD_PARTY", folder)
    return folder


def test_prints_the_index_first_then_each_text_by_path(notices: Path) -> None:
    result = runner.invoke(app, ["licenses"])
    assert result.exit_code == 0, result.output
    out = result.output
    headings = [line for line in out.splitlines() if line.startswith("==== ")]
    assert headings == [
        "==== NOTICES.txt ====",
        "==== alpha-1.0/LICENSE ====",
        "==== zeta-2.0/licenses/COPYING ====",
    ]
    assert out.index("Bundled:") < out.index("zeta text")


def test_prints_a_licence_text_as_written(notices: Path) -> None:
    result = runner.invoke(app, ["licenses"])
    assert "alpha [bold]text[/bold]" in result.output


def test_json_lists_each_text_with_its_path(notices: Path) -> None:
    result = runner.invoke(app, ["--json", "licenses"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["command"] == "licenses"
    assert payload["bundled"] is True
    assert list(payload["notices"]) == [
        "NOTICES.txt",
        "alpha-1.0/LICENSE",
        "zeta-2.0/licenses/COPYING",
    ]
    assert payload["notices"]["zeta-2.0/licenses/COPYING"] == "zeta text\n"


def test_says_where_the_notices_are_when_the_install_bundles_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(meta, "_THIRD_PARTY", tmp_path / "absent")
    result = runner.invoke(app, ["licenses"])
    assert result.exit_code == 0, result.output
    assert "dist-info" in result.output


def test_json_reports_that_the_install_bundles_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(meta, "_THIRD_PARTY", tmp_path / "absent")
    result = runner.invoke(app, ["--json", "licenses"])
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload == {"command": "licenses", "bundled": False, "notices": {}}


def test_the_default_folder_sits_in_the_package_beside_the_commands() -> None:
    assert meta._THIRD_PARTY.name == "third_party"
    assert meta._THIRD_PARTY.parent == Path(meta.__file__).resolve().parents[2]
    assert meta._THIRD_PARTY.parent.name == "lilbee"
