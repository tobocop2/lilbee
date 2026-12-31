"""What git sees of a project's ``.lilbee`` folder, whichever surface made it or writes into it."""

from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest
from typer.testing import CliRunner

import lilbee.app.services as svc_mod
import lilbee.mcp_server as mcp_server
from lilbee.app import local_root
from lilbee.cli import app
from lilbee.core.config import cfg
from tests.conftest import make_mock_services

OLDER = b"data/\n"


@pytest.fixture(autouse=True)
def session(monkeypatch):
    """A session with its config restored after."""
    snapshot = cfg.model_copy()
    svc_mod.set_services(make_mock_services())
    monkeypatch.setattr(mcp_server.app_services, "reset_services", lambda: None)
    yield
    svc_mod.set_services(None)
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture
def project(tmp_path) -> Path:
    """An empty git repository."""
    folder = tmp_path / "project"
    subprocess.run(["git", "init", "-q", str(folder)], check=True)
    return folder


def full_disk():
    """Refuse to put the bytes of a file on the disk."""
    return mock.patch(
        "lilbee.core.security.os.fsync", side_effect=OSError(errno.ENOSPC, "No space left")
    )


def _init_with_the_command(project: Path) -> None:
    with mock.patch("pathlib.Path.cwd", return_value=project):
        result = CliRunner().invoke(app, ["--json", "init"])
    assert json.loads(result.output)["command"] == "init"


def _init_as_an_agent(project: Path) -> None:
    assert mcp_server.init(str(project))["command"] == "init"


both_ways = pytest.mark.parametrize(
    "init", [_init_with_the_command, _init_as_an_agent], ids=["command", "agent"]
)


def _seen_by_git(project: Path) -> list[str]:
    """The files git would add, after the index and an export got one file each."""
    for name in ("data/index.lance", "exports/pages.jsonl", "documents/notes.md"):
        path = project / ".lilbee" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("text of a document", encoding="utf-8")
    command = ["git", "-C", str(project), "status", "--porcelain", "-uall"]
    listed = subprocess.run(command, check=True, capture_output=True, encoding="utf-8")
    return [line.split(maxsplit=1)[1] for line in listed.stdout.splitlines()]


def _older_library(project: Path, gitignore: bytes) -> Path:
    path = project / ".lilbee" / ".gitignore"
    path.parent.mkdir()
    path.write_bytes(gitignore)
    return path


@both_ways
def test_git_sees_no_index_and_no_export_of_a_new_library(project, init):
    init(project)

    seen = _seen_by_git(project)

    assert ".lilbee/documents/notes.md" in seen
    assert not [name for name in seen if "/data/" in name or "/exports/" in name]


@both_ways
@pytest.mark.parametrize("older", [OLDER, b"data/\r\n"], ids=["lf", "crlf"])
def test_an_init_updates_the_gitignore_of_an_older_library(project, init, older):
    _older_library(project, older)

    init(project)

    assert not [name for name in _seen_by_git(project) if "/exports/" in name]


@both_ways
@pytest.mark.parametrize("own", [b"data/\n# mine\n", b"", b"*\n"], ids=["added", "empty", "all"])
def test_a_gitignore_that_a_person_changed_stays(project, init, own):
    path = _older_library(project, own)

    init(project)

    assert path.read_bytes() == own


@both_ways
def test_a_gitignore_that_a_person_removed_stays_away(project, init):
    path = _older_library(project, OLDER)
    path.unlink()

    init(project)

    assert not path.exists()


def test_an_export_updates_the_gitignore_of_an_older_library(project, monkeypatch):
    path = _older_library(project, OLDER)
    monkeypatch.setattr(cfg, "data_root", path.parent)
    seen_at_write = []

    def write(*_args) -> mock.Mock:
        seen_at_write.append(path.read_text(encoding="utf-8"))
        return mock.Mock()

    with (
        mock.patch("lilbee.app.dataset._build_validated"),
        mock.patch("lilbee.app.dataset._write_stream", side_effect=write),
    ):
        mcp_server.export_dataset("pages.jsonl")

    assert [text.splitlines() for text in seen_at_write] == [["data/", "exports/"]]


def test_a_gitignore_that_cannot_be_written_only_warns(project, caplog):
    path = _older_library(project, OLDER)

    with full_disk():
        local_root.refresh_gitignore(path.parent)

    assert path.read_bytes() == OLDER
    assert [entry.name for entry in path.parent.iterdir()] == [".gitignore"]
    assert str(path) in caplog.text


@both_ways
def test_an_init_changes_no_file_outside_the_library(project, init, tmp_path):
    outside = tmp_path / "outside"
    outside.write_bytes(OLDER)
    path = _older_library(project, b"")
    path.unlink()
    path.symlink_to(outside)

    init(project)

    assert outside.read_bytes() == OLDER
    assert not [name for name in _seen_by_git(project) if "/exports/" in name]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX mode bits")
@both_ways
@pytest.mark.parametrize("mode", [0o600, 0o664, 0o755], ids=oct)
def test_an_updated_gitignore_keeps_its_rights(project, init, mode):
    path = _older_library(project, OLDER)
    path.chmod(mode)

    init(project)

    assert path.read_bytes().splitlines() == [b"data/", b"exports/"]
    assert stat.S_IMODE(path.stat().st_mode) == mode


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes to a read-only file"
)
@both_ways
def test_a_read_only_gitignore_stays_with_a_warning(project, init, caplog):
    path = _older_library(project, OLDER)
    path.chmod(0o444)
    try:
        init(project)

        assert path.read_bytes() == OLDER
        assert str(path) in caplog.text
    finally:
        path.chmod(0o644)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX mode bits")
def test_a_link_to_a_read_only_file_becomes_a_file_with_the_rights_of_a_new_one(project, tmp_path):
    outside = tmp_path / "outside"
    outside.write_bytes(OLDER)
    outside.chmod(0o444)
    new_file = tmp_path / "new"
    new_file.touch()
    path = _older_library(project, b"")
    path.unlink()
    path.symlink_to(outside)

    local_root.refresh_gitignore(path.parent)

    assert not path.is_symlink()
    assert path.stat().st_mode == new_file.stat().st_mode
    assert outside.read_bytes() == OLDER


@pytest.mark.parametrize("name", [".gitignore", ".lilbeeignore"])
def test_a_new_library_never_gets_a_part_of_a_file(project, name):
    library = project / ".lilbee"
    real = os.replace

    def replace(source, target) -> None:
        if Path(target).name == name:
            raise OSError(errno.ENOSPC, "No space left on device")
        real(source, target)

    with (
        mock.patch("pathlib.Path.cwd", return_value=project),
        mock.patch("lilbee.core.file_replace.os.replace", side_effect=replace),
    ):
        result = CliRunner().invoke(app, ["init"])

    assert result.exit_code == 1
    assert not (library / name).exists()
    assert not list(library.glob("*.tmp"))
