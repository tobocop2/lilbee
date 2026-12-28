"""The record of the files that lilbee downloaded, as a removal reads it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from lilbee.catalog.download_progress import TransferWatch
from lilbee.catalog.transfers import note_transfer, transferred_files
from lilbee.core.config import cfg
from lilbee.modelhub.registry import ModelRegistry
from tests.test_model_file_owner import (  # noqa: F401
    CONTENT,
    MAIN,
    MODEL,
    PROJECTOR,
    bytes_left,
    hub,
    linked_paths,
    pull,
    remove,
)
from tests.test_providers import write_test_gguf


def record() -> Path:
    return cfg.models_dir / "manifests" / "org--model-GGUF" / "transfers"


def test_the_record_goes_with_the_last_model():
    pull()
    assert record().is_file()
    remove()
    assert not record().parent.exists()


def test_a_downloaded_drafter_is_recorded_and_its_removal_frees_the_files(tmp_path, monkeypatch):
    drafter = write_test_gguf(tmp_path / MODEL, arch="dflash", fields={})
    monkeypatch.setitem(CONTENT, MODEL, drafter.read_bytes())
    pull()
    (manifest,) = ModelRegistry(cfg.models_dir).list_installed()
    assert manifest.task is None
    assert record().is_file()
    removed = remove()
    assert removed.kept_files == ()
    assert removed.freed_bytes == sum(map(len, CONTENT.values()))
    assert bytes_left() == set()


def test_a_record_that_cannot_be_read_or_written_keeps_every_file():
    record().mkdir(parents=True)
    retries: list[tuple] = []
    pull(on_retry=lambda *heard: retries.append(heard))
    assert retries == []
    assert remove().kept_files == tuple(sorted(linked_paths(PROJECTOR) + linked_paths(MODEL)))
    assert bytes_left() == set(CONTENT.values())


def test_a_file_outside_the_models_folder_is_not_recorded(tmp_path, caplog):
    outside = tmp_path / "elsewhere" / "model.gguf"
    outside.parent.mkdir()
    outside.write_bytes(b"GGUF")
    note_transfer(cfg.models_dir, outside)
    assert "Could not record the download" in caplog.text
    assert list(cfg.models_dir.iterdir()) == []


def _entry(name: str) -> Path:
    path = cfg.models_dir / "models--org--model-GGUF" / "snapshots" / MAIN / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF")
    note_transfer(cfg.models_dir, path)
    return path


def test_a_name_with_a_space_is_recorded():
    path = _entry("my model.gguf")
    assert transferred_files(cfg.models_dir / "models--org--model-GGUF") == {path}


_CONTROL_BREAK = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows allows no control character in a file name"
)


@pytest.mark.parametrize(
    "line_break",
    [
        pytest.param("\n", marks=_CONTROL_BREAK),
        pytest.param("\r", marks=_CONTROL_BREAK),
        "\u2028",
    ],
)
def test_a_name_with_a_line_break_is_not_recorded(line_break, caplog):
    _entry(f"a{line_break}1 blobs")
    assert "Could not record the download" in caplog.text
    assert not record().exists()


def test_the_watched_bar_passes_its_arguments_on():
    class Bar:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.given = (args, kwargs)

    watch = TransferWatch()
    bar_class = watch.bar_class(Bar)
    assert not watch.received
    assert bar_class([1], total=5).given == (([1],), {"total": 5})
    assert watch.received


def test_a_record_that_cannot_be_deleted_does_not_fail_the_removal(monkeypatch):
    pull()
    real = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self == record():
            raise PermissionError(13, "Permission denied", str(self))
        real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert remove().kept_files == ()
    assert record().is_file()
    assert bytes_left() == set()


@pytest.mark.parametrize("line", [b"", b"no-time", b"1 ../../out", b"1 /etc/hosts", b"\xff"])
def test_a_damaged_line_names_no_file_and_spares_the_others(line):
    pull()
    record().write_bytes(line + b"\n" + record().read_bytes())
    assert remove().kept_files == ()
    assert bytes_left() == set()


def test_a_link_whose_bytes_are_gone_goes_without_a_word():
    pull()
    entry = cfg.models_dir / "models--org--model-GGUF" / "snapshots" / MAIN / PROJECTOR
    entry.resolve().unlink()
    removed = remove()
    assert not entry.is_symlink()
    assert removed.kept_files == ()
