"""Every rename into place of a shared file retries a refused replace on Windows."""

from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lilbee.core import file_replace
from lilbee.core.config import cfg
from lilbee.core.security import write_private_text, write_text_atomically
from lilbee.data.store import Store

REFUSALS = 2


@pytest.fixture
def refused_twice(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Windows refuses the first two replaces with a sharing violation; the calls are counted."""
    calls: list[int] = []
    real_replace = os.replace

    def _flaky(src: str, dst: str) -> None:
        calls.append(1)
        if len(calls) <= REFUSALS:
            raise PermissionError(errno.EACCES, "sharing violation")
        real_replace(src, dst)

    monkeypatch.setattr(file_replace.os, "replace", _flaky)
    monkeypatch.setattr(file_replace.time, "sleep", lambda _s: None)
    monkeypatch.setattr(file_replace.sys, "platform", "win32")
    return calls


class TestHelper:
    def test_retries_a_refusal_on_windows(self, tmp_path: Path, refused_twice: list[int]) -> None:
        source = tmp_path / "a.tmp"
        source.write_text("new", encoding="utf-8")
        target = tmp_path / "a"
        file_replace.replace_past_sharing_refusal(source, target)
        assert target.read_text(encoding="utf-8") == "new"
        assert len(refused_twice) == REFUSALS + 1

    def test_a_refusal_is_not_retried_off_windows(
        self, tmp_path: Path, refused_twice: list[int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(file_replace.sys, "platform", "linux")
        source = tmp_path / "a.tmp"
        source.write_text("new", encoding="utf-8")
        with pytest.raises(PermissionError, match="sharing violation"):
            file_replace.replace_past_sharing_refusal(source, tmp_path / "a")
        assert len(refused_twice) == 1


class TestMove:
    def test_a_move_across_devices_copies(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _cross_device(_src: object, _dst: object) -> None:
            raise OSError(errno.EXDEV, "invalid cross-device link")

        source = tmp_path / "a.md"
        source.write_text("page", encoding="utf-8")
        target = tmp_path / "b.md"
        monkeypatch.setattr(file_replace.os, "replace", _cross_device)
        file_replace.move_past_sharing_refusal(source, target)
        assert target.read_text(encoding="utf-8") == "page"
        assert not source.exists()

    def test_another_error_is_raised(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def _disk_full(_src: object, _dst: object) -> None:
            raise OSError(errno.ENOSPC, "no space left on device")

        source = tmp_path / "a.md"
        source.write_text("page", encoding="utf-8")
        monkeypatch.setattr(file_replace.os, "replace", _disk_full)
        with pytest.raises(OSError, match="no space left on device"):
            file_replace.move_past_sharing_refusal(source, tmp_path / "b.md")
        assert source.exists()


class TestSites:
    def test_the_private_text_write(self, tmp_path: Path, refused_twice: list[int]) -> None:
        target = tmp_path / "secret.toml"
        write_private_text(target, "key = 1\n")
        assert target.read_text(encoding="utf-8") == "key = 1\n"
        assert len(refused_twice) == REFUSALS + 1

    def test_the_plain_atomic_write(self, tmp_path: Path, refused_twice: list[int]) -> None:
        target = tmp_path / "plain.txt"
        write_text_atomically(target, "hello")
        assert target.read_text(encoding="utf-8") == "hello"
        assert len(refused_twice) == REFUSALS + 1

    def test_the_wiki_page_write(self, tmp_path: Path, refused_twice: list[int]) -> None:
        from lilbee.core.atomic_write import atomic_write_text

        target = tmp_path / "wiki" / "page.md"
        atomic_write_text(target, "# Page\n")
        assert target.read_text(encoding="utf-8") == "# Page\n"
        assert len(refused_twice) == REFUSALS + 1

    def test_the_crawled_page_write(self, tmp_path: Path, refused_twice: list[int]) -> None:
        from lilbee.crawler.save import _replace_atomically

        target = tmp_path / "page.md"
        _replace_atomically(target, "# P\n")
        assert target.read_text(encoding="utf-8") == "# P\n"
        assert len(refused_twice) == REFUSALS + 1

    def test_the_lemonade_registration_write(
        self, tmp_path: Path, refused_twice: list[int]
    ) -> None:
        from lilbee.providers.fleet.engines.lemonade import _write_atomic

        target = tmp_path / "conf" / "user_models.json"
        _write_atomic(target, "{}")
        assert target.read_text(encoding="utf-8") == "{}"
        assert len(refused_twice) == REFUSALS + 1

    def test_the_gguf_metadata_cache_write(
        self, tmp_path: Path, refused_twice: list[int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.providers import gguf_meta

        target = tmp_path / "cache" / "entry.json"
        monkeypatch.setattr(gguf_meta, "_disk_cache_file", lambda _key: target)
        gguf_meta._disk_cache_store(("model.gguf", 1, 2), {"architecture": "bert"})
        assert "bert" in target.read_text(encoding="utf-8")
        assert len(refused_twice) == REFUSALS + 1

    def test_the_model_manifest_write(self, tmp_path: Path, refused_twice: list[int]) -> None:
        from lilbee.modelhub.registry import ModelManifest, ModelRegistry

        manifest = ModelManifest(
            hf_repo="org/repo",
            gguf_filename="m.gguf",
            size_bytes=1,
            task="chat",
            downloaded_at="2026-04-25T00:00:00+00:00",
            blob="",
        )
        registry = ModelRegistry(tmp_path)
        registry._write_manifest(manifest)
        written = registry._manifest_path(manifest.hf_repo, manifest.gguf_filename, manifest.format)
        assert "m.gguf" in written.read_text(encoding="utf-8")
        assert len(refused_twice) == REFUSALS + 1

    def test_the_blob_copy(self, tmp_path: Path, refused_twice: list[int]) -> None:
        from lilbee.modelhub.registry import _copy_atomic

        source = tmp_path / "source.gguf"
        source.write_bytes(b"GGUF\x00\x00")
        blobs = tmp_path / "blobs"
        blobs.mkdir()
        digest = _copy_atomic(source, blobs)
        assert (blobs / digest).read_bytes() == b"GGUF\x00\x00"
        assert len(refused_twice) == REFUSALS + 1

    def test_the_wiki_page_archive_on_prune(self, tmp_path: Path, refused_twice: list[int]) -> None:
        from lilbee.wiki.prune import _archive_page

        page = tmp_path / "wiki" / "summaries" / "doc.md"
        page.parent.mkdir(parents=True)
        page.write_text("# Doc\n", encoding="utf-8")
        _archive_page("wiki/summaries/doc.md", tmp_path / "wiki", MagicMock(spec=Store), cfg)
        archived = tmp_path / "wiki" / "archive" / "summaries" / "doc.md"
        assert archived.read_text(encoding="utf-8") == "# Doc\n"
        assert len(refused_twice) == REFUSALS + 1

    def test_the_legacy_concept_archive(self, tmp_path: Path, refused_twice: list[int]) -> None:
        from lilbee.wiki.batch import archive_legacy_concept_pages

        wiki_root = tmp_path / "wiki"
        (wiki_root / "concepts").mkdir(parents=True)
        (wiki_root / "concepts" / "foo.md").write_text("original", encoding="utf-8")
        archive_legacy_concept_pages(wiki_root, tmp_path / "data", MagicMock(spec=Store), cfg)
        archived = wiki_root / "archive" / "concepts" / "foo.md"
        assert archived.read_text(encoding="utf-8") == "original"
        assert len(refused_twice) == REFUSALS + 1

    def test_the_same_content_move_on_ingest(
        self, tmp_path: Path, refused_twice: list[int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.server.handlers import ingest

        content = b"same bytes"
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "old.txt").write_bytes(content)
        store = MagicMock()
        store.get_sources.return_value = [
            {"filename": "old.txt", "file_hash": hashlib.sha256(content).hexdigest()}
        ]
        monkeypatch.setattr(ingest, "get_services", lambda: MagicMock(store=store))
        monkeypatch.setattr(cfg, "documents_dir", docs)
        dest = docs / "new.txt"
        assert ingest._move_same_content("new.txt", content, dest) is True
        assert dest.read_bytes() == content
        assert len(refused_twice) == REFUSALS + 1

    def test_the_marker_write_of_a_first_run_setup(
        self, tmp_path: Path, refused_twice: list[int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.cli.launchers import setup_gate

        marker = tmp_path / "launchers" / "opencode-setup.json"
        monkeypatch.setattr(setup_gate, "_marker_path", lambda _name: marker)
        setup_gate._record_setup("opencode-setup.json")
        assert marker.is_file()
        assert len(refused_twice) == REFUSALS + 1

    def test_the_engine_build_folder_rename(self, tmp_path: Path, refused_twice: list[int]) -> None:
        from lilbee.providers.fleet.engine_store import RECORD_NAME, EngineStore, PinLock

        lock = PinLock("tei", "1", "cpu", {}, ("MIT",), "1" * 64, "server")
        store = EngineStore(tmp_path / "engines")
        stage = store.root / "tei" / ".stage"
        stage.mkdir(parents=True)
        store._swap_in(lock, stage, None)
        assert (store.build_dir(lock) / RECORD_NAME).is_file()
        assert not stage.exists()
        assert len(refused_twice) == REFUSALS + 1


class TestFailedFinalRename:
    def test_the_state_write_removes_its_temp_file_and_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.providers.fleet import swap_manager

        def _disk_full(_src: object, _dst: object) -> None:
            raise OSError(errno.ENOSPC, "no space left on device")

        monkeypatch.setattr(file_replace.os, "replace", _disk_full)
        with pytest.raises(OSError, match="no space left on device"):
            swap_manager._atomic_write(tmp_path / "state.json", "{}")
        assert list(tmp_path.iterdir()) == []

    def test_the_lemonade_write_removes_its_temp_file_and_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.providers.fleet.engines.lemonade import _write_atomic

        def _disk_full(_src: object, _dst: object) -> None:
            raise OSError(errno.ENOSPC, "no space left on device")

        monkeypatch.setattr(file_replace.os, "replace", _disk_full)
        with pytest.raises(OSError, match="no space left on device"):
            _write_atomic(tmp_path / "user_models.json", "{}")
        assert list(tmp_path.iterdir()) == []

    def test_the_gguf_cache_write_removes_its_temp_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lilbee.providers import gguf_meta

        def _disk_full(_src: object, _dst: object) -> None:
            raise OSError(errno.ENOSPC, "no space left on device")

        target = tmp_path / "cache" / "entry.json"
        monkeypatch.setattr(gguf_meta, "_disk_cache_file", lambda _key: target)
        monkeypatch.setattr(file_replace.os, "replace", _disk_full)
        gguf_meta._disk_cache_store(("model.gguf", 1, 2), None)
        assert list(target.parent.iterdir()) == []
