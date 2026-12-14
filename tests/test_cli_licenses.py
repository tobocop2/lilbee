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
from lilbee.runtime.console import PlainConsole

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


@pytest.fixture
def narrow_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A console 40 columns wide, so that Rich would fold any longer line."""
    monkeypatch.setattr(meta, "console", PlainConsole(width=40))


def test_the_index_comes_first_when_plain_path_order_would_put_it_later(notices: Path) -> None:
    (notices / "Aaa-0.1").mkdir()
    (notices / "Aaa-0.1" / "LICENSE").write_text("first by path\n", encoding="utf-8")
    result = runner.invoke(app, ["--json", "licenses"])
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert list(payload["notices"])[:2] == ["NOTICES.txt", "Aaa-0.1/LICENSE"]


def test_a_non_ascii_text_is_read_as_utf_8(notices: Path) -> None:
    (notices / "alpha-1.0" / "LICENSE").write_bytes("Copyright © Müller\n".encode())
    texts = meta._read_notices(notices)
    assert texts is not None
    assert texts["alpha-1.0/LICENSE"] == "Copyright © Müller\n"


def test_a_text_that_is_not_utf_8_is_read_with_replacement_characters(notices: Path) -> None:
    (notices / "alpha-1.0" / "LICENSE").write_bytes(b"caf\xe9 text\n")
    texts = meta._read_notices(notices)
    assert texts is not None
    assert texts["alpha-1.0/LICENSE"] == "caf� text\n"


def test_every_notice_is_read_with_the_utf_8_encoding_named(
    notices: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The locale encoding of Windows is not UTF-8, so the read must name its encoding."""
    seen: list[tuple[object, object]] = []
    original = Path.read_text

    def spy(self: Path, encoding: str | None = None, errors: str | None = None) -> str:
        seen.append((encoding, errors))
        return original(self, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", spy)
    texts = meta._read_notices(notices)
    assert texts is not None
    assert len(seen) == len(texts) == 3
    assert set(seen) == {("utf-8", "replace")}


def test_a_notice_line_longer_than_the_terminal_is_not_folded(
    notices: Path, narrow_terminal: None
) -> None:
    line = " ".join(["permission", "is", "hereby", "granted"] * 8)
    (notices / "alpha-1.0" / "LICENSE").write_text(line + "\n", encoding="utf-8")
    result = runner.invoke(app, ["licenses"])
    assert line in result.output.splitlines()
    assert len(line) > 40


def test_the_no_notices_message_is_not_folded_on_a_narrow_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, narrow_terminal: None
) -> None:
    monkeypatch.setattr(meta, "_THIRD_PARTY", tmp_path / "absent")
    result = runner.invoke(app, ["licenses"])
    assert meta._NO_NOTICES in result.output.splitlines()
    assert len(meta._NO_NOTICES) > 40
