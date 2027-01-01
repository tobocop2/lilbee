"""A write that a full disk stops is refused in plain words."""

from __future__ import annotations

import errno
import os
import sys
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lilbee.core import settings
from lilbee.core.client_text import client_words
from lilbee.core.config import cfg
from lilbee.runtime import lock as lockmod
from lilbee.runtime.lock import LibraryRefusedError, LibraryUnlockableError, write_lock

_NO_SPACE = os.strerror(errno.ENOSPC)
_FULL = [
    OSError(errno.ENOSPC, _NO_SPACE, "/somewhere/config.toml"),
    OSError(errno.EDQUOT, os.strerror(errno.EDQUOT)),
    RuntimeError(f"storage error: {_NO_SPACE} (os error {errno.ENOSPC}), /src/writer.rs:1"),
]


def _refusal(folder: Path, error: Exception) -> LibraryUnlockableError:
    with (
        pytest.raises(LibraryUnlockableError) as caught,
        lockmod.refusing_a_full_disk(folder),
    ):
        raise error
    return caught.value


@pytest.mark.parametrize("error", _FULL, ids=["no-space", "quota", "storage-text"])
def test_a_full_disk_names_the_folder_and_what_to_do(tmp_path: Path, error: Exception) -> None:
    refusal = _refusal(tmp_path, error)

    assert str(tmp_path) in str(refusal)
    assert "free space" in str(refusal)
    code = errno.EDQUOT if os.strerror(errno.EDQUOT) in str(error) else errno.ENOSPC
    system_words = f"[Errno {code}] {os.strerror(code)}"
    assert system_words in str(refusal)
    assert system_words in client_words(refusal)
    assert "writer.rs" not in str(refusal)
    assert str(tmp_path) not in client_words(refusal)
    assert "somewhere" not in client_words(refusal)
    assert "free space" in client_words(refusal)


@pytest.mark.parametrize(
    "error",
    [OSError(errno.EIO, "Input/output error"), RuntimeError("storage error: bad version")],
    ids=["os", "runtime"],
)
def test_another_error_leaves_as_it_came(tmp_path: Path, error: Exception) -> None:
    with pytest.raises(type(error)) as caught, lockmod.refusing_a_full_disk(tmp_path):
        raise error
    assert caught.value is error


def test_a_refusal_is_not_wrapped_a_second_time(tmp_path: Path) -> None:
    refusal = lockmod.library_not_writable(tmp_path, OSError(errno.ENOSPC, _NO_SPACE))
    with pytest.raises(LibraryRefusedError) as caught, lockmod.refusing_a_full_disk(Path("/other")):
        raise refusal
    assert caught.value is refusal


@pytest.mark.parametrize(("platform", "refused"), [("win32", True), ("linux", False)])
def test_a_windows_disk_error_number_counts_on_windows_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, refused: bool
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    error = RuntimeError("storage error: There is not enough space. (os error 112)")
    expected = LibraryUnlockableError if refused else RuntimeError
    with pytest.raises(expected) as caught, lockmod.refusing_a_full_disk(tmp_path):
        raise error
    assert (caught.value is error) is not refused


def test_a_write_under_the_write_lock_is_refused(tmp_path: Path) -> None:
    with pytest.raises(LibraryUnlockableError, match="free space"), write_lock(tmp_path):
        raise RuntimeError(f"storage error: {_NO_SPACE}")


@pytest.fixture
def full_config(monkeypatch: pytest.MonkeyPatch) -> None:
    def full(*args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOSPC, _NO_SPACE, "config.toml")

    monkeypatch.setattr(settings, "mutate_value", full)


@pytest.mark.usefixtures("full_config")
def test_an_add_that_cannot_save_its_root_is_refused(tmp_path: Path) -> None:
    from lilbee.app.ingest import register_sources

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    with pytest.raises(LibraryUnlockableError, match="free space"):
        register_sources([corpus])


@pytest.mark.usefixtures("full_config")
def test_a_removal_that_cannot_save_its_roots_is_refused() -> None:
    from lilbee.app.ingest import unregister_roots

    with pytest.raises(LibraryUnlockableError, match="free space"):
        unregister_roots(["corpus"])


@pytest.mark.usefixtures("full_config")
def test_a_cancel_that_cannot_register_a_source_again_is_refused() -> None:
    from lilbee.app.ingest import RegisterResult, restore_absorbed

    registration = RegisterResult(
        absorbed_into={"parent": ["child"]}, absorbed_roots={"child": "/somewhere/child"}
    )
    with pytest.raises(LibraryUnlockableError, match="free space"):
        restore_absorbed(registration, ["parent"], [])


def test_windows_words_for_an_unknown_code_are_not_a_full_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = os.strerror
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        os, "strerror", lambda code: "Unknown error" if code == errno.EDQUOT else real(code)
    )
    error = RuntimeError("storage error: Unknown error")
    with pytest.raises(RuntimeError) as caught, lockmod.refusing_a_full_disk(tmp_path):
        raise error
    assert caught.value is error


def _write_a_page(root: Path, subdir: str) -> None:
    from lilbee.wiki.page import write_page

    write_page(root, subdir, "bee", "body", 0.5, ["a.md"], "entities", source_ids={}, live_ids=None)


def _divert_a_draft(root: Path) -> None:
    from lilbee.wiki.persistence import divert_to_drafts

    divert_to_drafts(
        "body", root, "bee", 0.9, "diff", "entities", ["a.md"], source_ids={}, live_ids=None
    )


def _mark_pending(root: Path) -> None:
    from lilbee.wiki.persistence import write_pending_marker

    write_pending_marker(root, "bee", "<!-- PENDING -->")


def _divert_a_collision(root: Path) -> None:
    from lilbee.wiki.persistence import divert_concept_collision

    divert_concept_collision(
        slug="bee",
        source="a.md",
        source_names=["a.md"],
        first_source="b.md",
        content="body",
        drafts_dir=root,
        origin_subdir="entities",
        source_ids={},
    )


def _update_the_index(root: Path) -> None:
    from lilbee.wiki.index import update_wiki_index

    update_wiki_index()


def _append_to_the_log(root: Path) -> None:
    from lilbee.wiki.index import append_wiki_log

    append_wiki_log("build", "one page")


def _save_the_stubs(root: Path) -> None:
    from lilbee.wiki.stubs import save_stub_index

    save_stub_index({})


@pytest.mark.parametrize(
    "write",
    [
        lambda root: _write_a_page(root, "entities"),
        lambda root: _write_a_page(root, "drafts"),
        _divert_a_draft,
        _mark_pending,
        _divert_a_collision,
        _update_the_index,
        _append_to_the_log,
        _save_the_stubs,
    ],
    ids=["page", "draft", "drift", "pending", "collision", "index", "log", "stubs"],
)
def test_a_wiki_file_on_a_full_disk_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write: Callable[[Path], None]
) -> None:
    def full(*args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOSPC, _NO_SPACE)

    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr("lilbee.wiki.shared.atomic_write_text", full)
    monkeypatch.setattr(Path, "write_text", full)

    with pytest.raises(LibraryUnlockableError, match="free space"):
        write(tmp_path / "wiki")


def test_the_migration_mark_on_a_full_disk_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lilbee.wiki.batch import archive_legacy_concept_pages

    def full(*args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOSPC, _NO_SPACE)

    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(cfg, "data_dir", tmp_path / "data")
    monkeypatch.setattr(Path, "write_text", full)

    with pytest.raises(LibraryUnlockableError, match="free space"):
        archive_legacy_concept_pages(tmp_path / "wiki", tmp_path / "data", MagicMock(), cfg)
