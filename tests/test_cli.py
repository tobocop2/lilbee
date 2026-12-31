"""Tests for the CLI interface using typer's test runner."""

import _thread
import concurrent.futures
import contextlib
import errno
import functools
import json
import logging
import os
import re
import shutil
import signal
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from unittest import mock
from unittest.mock import AsyncMock, MagicMock

import click
import numpy as np
import pydantic
import pytest
from filelock import ReadWriteLock
from filelock import Timeout as FileLockTimeout
from rich.progress import Progress
from rich.text import Text
from typer.testing import CliRunner

import lilbee.app.services as svc_mod
from lilbee.app.search import clean_result
from lilbee.app.version import get_version
from lilbee.cli import app
from lilbee.cli.commands._shared import MAX_FAILURES_SHOWN
from lilbee.cli.commands.ingest_sync import _CrawlOutcome, _FailedSource
from lilbee.cli.tui import messages as msg
from lilbee.core.config import cfg
from lilbee.core.config.enums import OcrMode, SettingCaller, SettingSource
from lilbee.core.config.resolve import read_layers, resolve
from lilbee.core.security import PathTraversalError
from lilbee.crawler.bootstrap import CrawlEngineRefusedError, CrawlerBrowserError
from lilbee.crawler.url_filter import UNPARSED_ADDRESS
from lilbee.data.ingest import SyncResult
from lilbee.data.store import IndexMismatch, SearchChunk, SourceSummary, SourceType
from lilbee.modelhub.models import ensure_chat_model as _real_ensure_chat_model
from lilbee.modelhub.models import list_installed_models
from lilbee.providers.fleet.device_use import DeviceReport
from lilbee.providers.fleet.readback import DeviceEvidence, DeviceUse
from lilbee.providers.roles import WorkerRole
from lilbee.retrieval.query.searcher import SearchReport
from lilbee.runtime.cancellation import SignalFlag
from lilbee.runtime.lock import LockingUnsupportedError, LockTimeoutError, _no_sync_running
from lilbee.runtime.progress import (
    ConceptEvent,
    CrawlDoneEvent,
    CrawlPageFailedEvent,
    EmbedEvent,
    EventType,
    FileStartEvent,
    PlanProgressEvent,
    WikiPageEvent,
    WikiPhase,
    WikiPhaseEvent,
    noop_callback,
)
from lilbee.wiki.lazy import NoValidCitationError
from lilbee.wiki.lint import IssueSeverity, IssueType, LintIssue, LintReport
from lilbee.wiki.stats import BuildStats
from tests._cli_text import plain_cli_text
from tests._crafted_titles import (
    CONTROL_TITLES,
    CRAFTED_SOURCE,
    CRAFTED_TITLES,
    PLAIN_NAMES,
    crafted_label,
    linked_label,
)
from tests._crawlberg_stub import StubCrawlberg, complete
from tests._crawlberg_stub import error as crawlberg_error
from tests._gguf_fixture import GGUF_MAGIC
from tests._held import held_kinds, hold_failed
from tests._mock_effects import repeat_last
from tests._signals import press_ctrl_c_in_a_run
from tests.conftest import (
    ctrl_c_reaches_python,
    make_mock_services,
    read_takes_hooked,
    reset_held_on_a_thread,
    summary_of,
)

runner = CliRunner()


def _assert_signal_token(token: object) -> None:
    """Assert *token* is the lock-free flag a Ctrl-C handler sets, and not a threading.Event."""
    assert not isinstance(token, threading.Event)
    assert isinstance(token, SignalFlag)
    token.set()
    assert token.is_set()


# How long a held reset lasts when a test hangs; no test waits for it.
_HANG_LIMIT_S = 30.0

_SYNC_NOOP = SyncResult()
_SYNC_OVER_OTHER_EMBEDDER = SyncResult(
    index_mismatch=IndexMismatch(
        persisted_model="orgA/repoA/built.gguf",
        persisted_dim=768,
        current_model="orgB/repoB/configured.gguf",
        current_dim=384,
        adoptable=False,
        message="This index needs a rebuild under 'orgB/repoB/configured.gguf'.",
    )
)
# A terminal reads these as commands: C0 and C1 controls other than tab and newline, and DEL.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_LINK_CODE_RE = re.compile("\x1b\\]8;[^\x1b]*\x1b\\\\")


def _real_wiki_build_error() -> Exception:
    """The error a run raises when every model call failed, built by the real check."""
    from lilbee.wiki.stats import BuildStats

    stats = BuildStats()
    stats.record_model_call("The chat model is not running.")
    try:
        stats.raise_if_nothing_written(0)
    except RuntimeError as exc:
        return exc
    raise AssertionError("the run did not raise")


def _stub_build_summary(paths: list[str], count: int) -> dict:
    """``run_full_build`` result shape for tests that stub the whole run."""
    return {"paths": paths, "entities": 0, "count": count, "stats": BuildStats().as_dict()}


def _partial_build_summary(
    path: str | None, lost: int = 2, concept_calls: tuple[bool, ...] = ()
) -> dict:
    """A run that wrote *path* (if any), lost *lost* pages and made *concept_calls*."""
    stats = BuildStats()
    paths = [] if path is None else [path]
    for written in paths:
        stats.record_published(written, 1)
    stats.record_model_call("The chat model is not running.")
    stats.record_failed_pages(lost)
    for failed in concept_calls:
        stats.record_concept_call(failed=failed)
    return {"paths": paths, "entities": 3, "count": len(paths), "stats": stats.as_dict()}


_PARTIAL_BUILD_ERROR = (
    "Error: 2 of 3 pages could not be written.\nLast error: The chat model is not running."
)


def _install_real_store() -> None:
    """Swap the mock store for a real one, so held-out records are real rows."""
    from lilbee.data.store import Store

    svc_mod.set_services(make_mock_services(store=Store(cfg)))


def _without_link_codes(output: str) -> str:
    """*output* without the OSC 8 hyperlink codes Rich writes for a link."""
    return _LINK_CODE_RE.sub("", output)


def _mock_stream(*texts: str):
    from lilbee.retrieval.reasoning import StreamToken

    return iter([StreamToken(content=t, is_reasoning=False) for t in texts])


@pytest.fixture(autouse=True)
def _skip_model_validation():
    """CLI tests never need real model validation or chat model checks."""
    with mock.patch("lilbee.modelhub.models.ensure_chat_model", return_value=None):
        yield


@pytest.fixture(autouse=True)
def mock_svc():
    """Provide a mock Services container for all CLI tests."""
    from tests.conftest import make_mock_services

    searcher = MagicMock()
    searcher.search_unavailable.return_value = False
    searcher.search_report.return_value = SearchReport([])
    searcher.ask_stream.return_value = _mock_stream("")
    store = MagicMock()
    store.search.return_value = []
    store.bm25_probe.return_value = []
    store.get_sources.return_value = []
    store.source_summary.return_value = SourceSummary(0, 0, {}, [])
    store.partly_read_sources.return_value = ({}, 0)
    store.add_chunks.return_value = 0
    # No entity schema induced unless a test persists one.
    store.entity_schema_state.return_value = None
    # No index identity persisted unless a test writes one.
    store.get_meta.return_value = None
    store.count_chunks.return_value = 0
    store.index_mismatch.return_value = None
    store.embedding_mismatch.return_value = None
    store.canary_mismatch.return_value = None
    embedder = MagicMock()
    embedder.embed.return_value = np.full(768, 0.1, dtype=np.float32)
    embedder.embed_batch.side_effect = lambda texts, **kw: [
        np.full(768, 0.1, dtype=np.float32) for _ in texts
    ]
    services = make_mock_services(searcher=searcher, store=store, embedder=embedder)
    svc_mod.set_services(services)
    yield services
    svc_mod.set_services(None)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Redirect config paths for all CLI tests."""
    monkeypatch.delenv("LILBEE_DATA", raising=False)
    monkeypatch.delenv("LILBEE_LOG_LEVEL", raising=False)
    snapshot = cfg.model_copy()
    root = logging.getLogger()
    old_level = root.level
    old_handlers = root.handlers[:]

    cfg.data_root = tmp_path
    cfg.documents_dir = tmp_path / "documents"
    cfg.documents_dir.mkdir(exist_ok=True)
    cfg.data_dir = tmp_path / "data"
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    cfg.json_mode = False
    cfg.concept_graph = False

    yield tmp_path

    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))
    root.setLevel(old_level)
    root.handlers[:] = old_handlers


def _unknown_device() -> DeviceReport:
    """A device report with no evidence, which never fails a self-check."""
    return DeviceReport(DeviceEvidence(DeviceUse.UNKNOWN), None)


class TestStatus:
    def test_empty_status(self):
        result = runner.invoke(app, ["status"])
        assert result.exit_code == 0
        assert "No documents indexed" in result.output

    def test_status_shows_paths(self):
        result = runner.invoke(app, ["status"])
        assert "Documents:" in result.output
        assert "Database:" in result.output

    def test_status_shows_models(self):
        result = runner.invoke(app, ["status"])
        assert "Chat model:" in result.output
        assert "Embeddings:" in result.output

    def test_status_shows_entities_when_enabled(self):
        cfg.entity_extraction = True
        result = runner.invoke(app, ["status"])
        assert "entities extracted" in result.output
        assert "schema pending" in result.output

    def test_status_hides_entities_when_off(self):
        cfg.entity_extraction = False
        result = runner.invoke(app, ["status"])
        assert "entities extracted" not in result.output

    @pytest.mark.parametrize(
        ("ocr", "vision_model", "line"),
        [
            (OcrMode.AUTO, "", "Scanned pages: read by Tesseract (eng)"),
            (OcrMode.OFF, "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf", "Scanned pages: skipped"),
        ],
    )
    def test_status_shows_one_scanned_pages_line(self, ocr, vision_model, line):
        cfg.ocr = ocr
        cfg.vision_model = vision_model
        cfg.ocr_language = ["eng"]
        result = runner.invoke(app, ["status"])
        output = plain_cli_text(result.output)
        assert line in output
        assert output.count("Scanned pages:") == 1
        assert "Tesseract OCR:" not in output
        assert "OCR engine" not in output

    def test_status_with_indexed_docs(self, isolated_env, mock_svc):
        mock_svc.store.source_summary.return_value = summary_of(
            [
                {
                    "filename": "test.pdf",
                    "file_hash": "abc123",
                    "chunk_count": 10,
                    "ingested_at": "2026-01-01T00:00:00",
                }
            ]
        )
        result = runner.invoke(app, ["status"])
        assert "test.pdf" in result.output
        assert "10" in result.output

    def test_status_prints_a_bracketed_filename_as_written(self, isolated_env, mock_svc):
        mock_svc.store.source_summary.return_value = summary_of(
            [{"filename": "a[red]b.pdf", "file_hash": "h", "chunk_count": 1, "ingested_at": "t"}]
        )
        result = runner.invoke(app, ["status"])
        assert "a[red]b.pdf" in result.output


class TestSync:
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_sync_empty(self, mock_sync):
        result = runner.invoke(app, ["sync"])
        assert result.exit_code == 0
        assert "Added: 0" in result.output

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(added=["test.txt"]),
    )
    def test_sync_with_file(self, mock_sync, isolated_env):
        (cfg.documents_dir / "test.txt").write_text("Hello world content.")
        result = runner.invoke(app, ["sync"])
        assert result.exit_code == 0
        assert "Added: 1" in result.output

    @pytest.mark.parametrize("command", ["sync", "add", "rebuild"])
    @pytest.mark.parametrize("flags", [[], ["--json"]])
    def test_an_embed_engine_that_cannot_warm_stops_with_the_plain_refusal(
        self, isolated_env, tmp_path, command, flags
    ):
        from lilbee.data.extract.chunk import EmbedWarmError

        refusal = EmbedWarmError("nomic-ai/nomic-embed-text-v1.5#safetensors", 8064, 120.0)
        src = tmp_path / "scan.txt"
        src.write_text("content", encoding="utf-8")
        args = [*flags, command, *([str(src)] if command == "add" else [])]
        with mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=refusal):
            result = runner.invoke(app, args)
        assert result.exit_code == 1, result.output
        if flags:
            assert json.loads(result.output) == {"error": str(refusal)}
        else:
            # An add registers the source first, then the sync refuses: the one refusal follows.
            registered = "Registered 1 source(s) " if command == "add" else ""
            assert " ".join(result.output.split()) == f"{registered}Error: {refusal}"

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(failed=["bad.txt"]),
    )
    def test_sync_shows_failed(self, mock_sync):
        result = runner.invoke(app, ["sync"])
        assert "Failed: 1" in result.output
        assert "bad.txt" in result.output

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(failed=["bad.txt"]),
    )
    def test_sync_with_a_failed_file_exits_1(self, mock_sync):
        result = runner.invoke(app, ["sync"])
        assert result.exit_code == 1
        assert "Failed: 1" in result.output

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(failed=["bad.txt"]),
    )
    def test_json_sync_with_a_failed_file_exits_1(self, mock_sync):
        result = runner.invoke(app, ["--json", "sync"])
        assert result.exit_code == 1
        assert json.loads(result.output)["failed"] == ["bad.txt"]

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=_SYNC_OVER_OTHER_EMBEDDER,
    )
    def test_sync_over_an_index_of_another_embedder_exits_1_and_names_the_fix(self, mock_sync):
        result = runner.invoke(app, ["sync"])
        assert result.exit_code == 1
        assert "Index mismatch" in result.output
        assert "needs a rebuild" in result.output

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=_SYNC_OVER_OTHER_EMBEDDER,
    )
    def test_json_sync_over_an_index_of_another_embedder_exits_1_with_json(self, mock_sync):
        result = runner.invoke(app, ["--json", "sync"])
        assert result.exit_code == 1
        payload = json.loads(result.output)
        assert payload["index_mismatch"]["persisted_model"] == "orgA/repoA/built.gguf"

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value="not a result")
    def test_sync_rejects_a_result_that_is_not_a_sync_result(self, mock_sync):
        result = runner.invoke(app, ["sync"])
        assert isinstance(result.exception, TypeError)
        assert "Expected SyncResult, got str" in str(result.exception)

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_sync_max_cpus_sets_ingest_workers(self, mock_sync, isolated_env):
        result = runner.invoke(app, ["sync", "--max-cpus", "3"])
        assert result.exit_code == 0
        assert cfg.ingest_workers == 3

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_sync_processes_sets_ingest_processes(self, mock_sync, isolated_env):
        result = runner.invoke(app, ["sync", "--processes", "4"])
        assert result.exit_code == 0
        assert cfg.ingest_processes == 4

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_sync_processes_zero_auto_sizes(self, mock_sync, isolated_env):
        """--processes 0 is the valid auto-size value, unlike --max-cpus (min=1)."""
        result = runner.invoke(app, ["sync", "--processes", "0"])
        assert result.exit_code == 0
        assert cfg.ingest_processes == 0

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_sync_retry_skipped_flag(self, mock_sync):
        """`lilbee sync --retry-skipped` forwards retry_skipped=True to the engine."""
        result = runner.invoke(app, ["sync", "--retry-skipped"])
        assert result.exit_code == 0
        assert mock_sync.call_args.kwargs.get("retry_skipped") is True

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_sync_without_flag_does_not_retry_skipped(self, mock_sync):
        runner.invoke(app, ["sync"])
        assert mock_sync.call_args.kwargs.get("retry_skipped") is False

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_sync_prune_ignored_flag(self, mock_sync):
        """`lilbee sync --prune-ignored` forwards prune_ignored=True to the engine."""
        result = runner.invoke(app, ["sync", "--prune-ignored"])
        assert result.exit_code == 0
        assert mock_sync.call_args.kwargs.get("prune_ignored") is True

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_sync_leaves_ignored_sources_alone_by_default(self, mock_sync):
        """Editing a .lilbeeignore must not drop indexed documents on the next sync."""
        runner.invoke(app, ["sync"])
        assert mock_sync.call_args.kwargs.get("prune_ignored") is False

    def test_sync_error_prints_a_bracketed_path_literally(self):
        """A sync error can carry a document path, which must not go through markup."""
        with mock.patch(
            "lilbee.cli.commands.ingest_sync.run_sync_with_signal_cancel",
            side_effect=RuntimeError("locked: notes[draft].txt"),
        ):
            result = runner.invoke(app, ["sync"])
        assert result.exit_code != 0
        assert "Error: locked: notes[draft].txt" in result.output

    def test_sync_on_a_data_directory_that_cannot_lock_says_so(self, isolated_env):
        def _busy(lock: ReadWriteLock, *_args, **_kwargs) -> None:
            raise FileLockTimeout(lock.lock_file)

        with mock.patch.object(ReadWriteLock, "acquire_write", _busy):
            result = runner.invoke(app, ["sync"])

        assert result.exit_code == 1
        assert "Error:" in result.output
        assert "does not support file locking" in result.output

    @pytest.mark.parametrize("command", ["sync", "rebuild"])
    def test_a_sync_that_cannot_open_its_sync_lock_exits_1_and_changes_nothing(
        self, isolated_env, command
    ):
        cfg.data_root.mkdir(parents=True, exist_ok=True)
        before = _tree(cfg.data_root)
        refused = OSError(errno.EMFILE, "Too many open files")
        with mock.patch("lilbee.runtime.lock.AsyncReadWriteLock", side_effect=refused):
            result = runner.invoke(app, [command])

        assert result.exit_code == 1
        output = " ".join(result.output.split())
        assert "Error: Cannot change the library:" in output
        assert "cannot be locked ([Errno 24] Too many open files)." in output
        assert "Close some programs or raise the limit of open files, then try again." in output
        assert "Traceback" not in result.output
        assert _tree(cfg.data_root) == before

    @pytest.mark.parametrize("command", ["sync", "rebuild"])
    def test_a_sync_that_cannot_open_its_sync_lock_reports_it_as_json(self, isolated_env, command):
        cfg.data_root.mkdir(parents=True, exist_ok=True)
        before = _tree(cfg.data_root)
        refused = OSError(errno.EMFILE, "Too many open files")
        with mock.patch("lilbee.runtime.lock.AsyncReadWriteLock", side_effect=refused):
            result = runner.invoke(app, ["--json", command])

        assert result.exit_code == 1
        assert json.loads(result.output) == {
            "error": (
                f"Cannot change the library: {cfg.data_root / 'sync.lock'} cannot be locked "
                "([Errno 24] Too many open files). "
                "Close some programs or raise the limit of open files, then try again."
            )
        }
        assert _tree(cfg.data_root) == before

    @pytest.mark.parametrize("flags", [[], ["--json"]], ids=["text", "json"])
    def test_an_add_on_a_data_directory_that_cannot_be_locked_adds_nothing(
        self, isolated_env, tmp_path, flags
    ):
        src = tmp_path / "outside" / "note.txt"
        src.parent.mkdir()
        src.write_text("hello world", encoding="utf-8")
        cfg.data_root.mkdir(parents=True, exist_ok=True)
        before = _tree(cfg.data_root)
        refused = OSError(errno.EACCES, "Permission denied")
        with mock.patch("lilbee.runtime.lock.ReadWriteLock", side_effect=refused):
            result = runner.invoke(app, [*flags, "add", str(src)])

        assert result.exit_code == 1
        output = " ".join(result.output.split())
        assert "Cannot change the library:" in output
        assert "cannot be locked ([Errno 13] Permission denied)." in output
        assert "writable, then try again." in output
        assert _tree(cfg.data_root) == before
        assert cfg.linked_roots == {}


def _tree(root: Path) -> list[str]:
    """Every path below *root*, to show that a refused command changed nothing."""
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))


class TestRebuild:
    def test_rebuild_empty(self):
        result = runner.invoke(app, ["rebuild"])
        assert result.exit_code == 0
        assert "Rebuilt:" in result.output

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(added=["ok.txt"], failed=["bad.txt"]),
    )
    def test_rebuild_with_a_failed_file_exits_1(self, mock_sync):
        result = runner.invoke(app, ["rebuild"])
        assert result.exit_code == 1
        assert "Rebuilt: 1 documents ingested" in result.output
        assert "1 document failed to ingest: bad.txt" in result.output
        assert "bad.txt" in result.output

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(added=["ok.txt"], failed=["bad.txt"]),
    )
    def test_json_rebuild_with_a_failed_file_exits_1(self, mock_sync):
        result = runner.invoke(app, ["--json", "rebuild"])
        assert result.exit_code == 1
        data = json.loads(result.output)
        assert data["command"] == "rebuild"
        assert data["ingested"] == 1
        assert data["failed"] == 1
        assert "bad.txt" in data["error"]

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value="not a result")
    def test_rebuild_rejects_a_result_that_is_not_a_sync_result(self, mock_sync):
        result = runner.invoke(app, ["rebuild"])
        assert isinstance(result.exception, TypeError)
        assert "Expected SyncResult, got str" in str(result.exception)

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_rebuild_max_cpus_sets_ingest_workers(self, mock_sync, isolated_env):
        result = runner.invoke(app, ["rebuild", "--max-cpus", "3"])
        assert result.exit_code == 0
        assert cfg.ingest_workers == 3

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(added=["ok.txt"], skipped=["slow.pdf"]),
    )
    def test_rebuild_with_a_skipped_file_exits_0(self, mock_sync):
        result = runner.invoke(app, ["rebuild"])
        assert result.exit_code == 0

    def test_rebuild_error_prints_a_bracketed_path_literally(self):
        with mock.patch(
            "lilbee.cli.commands.ingest_sync.run_sync_with_signal_cancel",
            side_effect=RuntimeError("locked: notes[draft].txt"),
        ):
            result = runner.invoke(app, ["rebuild"])
        assert result.exit_code != 0
        assert "Error: locked: notes[draft].txt" in result.output

    def test_rebuild_with_failed_files_says_so_and_exits_nonzero(self, isolated_env):
        failing = SyncResult(added=["a.txt"], failed=["b.txt", "c.txt"])
        with mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=failing):
            result = runner.invoke(app, ["rebuild"])
        assert result.exit_code == 1
        assert "Rebuilt: 1 documents ingested" in result.output
        assert "2 documents failed to ingest: b.txt, c.txt" in result.output
        assert "lilbee rebuild" in result.output

    def test_json_rebuild_with_failed_files_has_an_error_key_and_exits_1(self, isolated_env):
        failing = SyncResult(added=["a.txt"], failed=["b.txt"])
        with mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=failing):
            result = runner.invoke(app, ["--json", "rebuild"])
        assert result.exit_code == 1
        payload = json.loads(result.output)
        assert payload["failed"] == 1
        assert "1 document failed to ingest: b.txt" in payload["error"]

    def test_json_rebuild_without_failures_has_no_error_key(self, isolated_env):
        result = runner.invoke(app, ["--json", "rebuild"])
        assert result.exit_code == 0
        assert "error" not in json.loads(result.output)

    def test_rebuild_names_five_failed_files_and_counts_the_rest(self, isolated_env):
        failing = SyncResult(failed=[f"f{n}.txt" for n in range(7)])
        with mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=failing):
            result = runner.invoke(app, ["rebuild"])
        assert "7 documents failed to ingest: f0.txt, f1.txt, f2.txt, f3.txt, f4.txt" in (
            result.output.replace("\n", " ")
        )
        assert "and 2 more" in result.output.replace("\n", " ")

    def test_rebuild_provider_error_prints_the_message_not_a_traceback(self):
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        refused = ProviderError(
            "The embedding model is not available. Nothing was rebuilt.",
            kind=ProviderErrorKind.NOT_FOUND,
        )
        with mock.patch(
            "lilbee.cli.commands.ingest_sync.run_sync_with_signal_cancel", side_effect=refused
        ):
            result = runner.invoke(app, ["rebuild"])
        assert result.exit_code == 1
        assert "Error: The embedding model is not available" in result.output
        assert "Traceback" not in result.output
        assert isinstance(result.exception, SystemExit)

    def test_rebuild_provider_error_json_carries_the_message(self):
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        refused = ProviderError(
            "The embedding model is not available. Nothing was rebuilt.",
            kind=ProviderErrorKind.NOT_FOUND,
        )
        with mock.patch(
            "lilbee.cli.commands.ingest_sync.run_sync_with_signal_cancel", side_effect=refused
        ):
            result = runner.invoke(app, ["--json", "rebuild"])
        assert result.exit_code == 1
        assert json.loads(result.output) == {
            "error": "The embedding model is not available. Nothing was rebuilt."
        }

    @pytest.mark.parametrize(
        "message",
        [
            "The embedder returned 1 vectors for 2 memories",
            "The embedder returned a vector of dimension 3, but the embedding_dim setting is 8",
            "Cannot read the memory table: memory table unreadable",
        ],
        ids=["too-few-vectors", "wrong-width", "unreadable-memory-table"],
    )
    @pytest.mark.parametrize("json_mode", [False, True], ids=["text", "json"])
    def test_rebuild_store_refusal_prints_the_message_not_a_traceback(self, message, json_mode):
        from lilbee.runtime.lock import LibraryUnlockableError

        args = ["--json", "rebuild"] if json_mode else ["rebuild"]
        with mock.patch(
            "lilbee.cli.commands.ingest_sync.run_sync_with_signal_cancel",
            side_effect=LibraryUnlockableError(message),
        ):
            result = runner.invoke(app, args)
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert "Traceback" not in result.output
        if json_mode:
            assert json.loads(result.output) == {"error": message}
        else:
            assert f"Error: {message}" in result.output.replace("\n", " ")

    @pytest.mark.parametrize(
        "bug",
        [ValueError("not enough values to unpack"), OSError("disk gone")],
        ids=["value-error", "os-error"],
    )
    def test_rebuild_keeps_the_traceback_of_an_error_that_is_not_a_refusal(self, bug):
        with mock.patch(
            "lilbee.cli.commands.ingest_sync.run_sync_with_signal_cancel", side_effect=bug
        ):
            result = runner.invoke(app, ["rebuild"])
        assert result.exception is bug

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_rebuild_processes_sets_ingest_processes(self, mock_sync, isolated_env):
        result = runner.invoke(app, ["rebuild", "--processes", "2"])
        assert result.exit_code == 0
        assert cfg.ingest_processes == 2


class TestAdd:
    def test_add_starts_no_chat_warm_before_registration(self, isolated_env, tmp_path):
        """Registration reads the store first, so the first services init starts in add."""
        src_file = tmp_path / "manual.txt"
        src_file.write_text("Engine oil capacity is 5 quarts.", encoding="utf-8")
        cfg.worker_pool_eager_start = True
        seen: list[bool] = []

        def register(*_args: object, **_kwargs: object) -> None:
            seen.append(cfg.worker_pool_eager_start)

        with mock.patch("lilbee.cli.commands.ingest_sync.add_paths", register):
            result = runner.invoke(app, ["add", str(src_file)])
        assert result.exit_code == 0, result.output
        assert seen == [False]

    def test_add_single_file(self, isolated_env, tmp_path):
        """Adding a single file registers it as a root and ingests it in place."""
        src_file = tmp_path / "source" / "manual.txt"
        src_file.parent.mkdir()
        src_file.write_text("Engine oil capacity is 5 quarts.")

        result = runner.invoke(app, ["add", str(src_file)])
        assert result.exit_code == 0
        assert "Registered 1" in result.output
        # No copy into documents_dir: the file is tracked where it lives.
        assert cfg.linked_roots == {"manual.txt": str(src_file.resolve())}
        assert not (cfg.documents_dir / "manual.txt").exists()

    def test_add_directory(self, isolated_env, tmp_path):
        """Adding a directory registers it as a root; its files index under the label."""
        src_dir = tmp_path / "source" / "docs"
        src_dir.mkdir(parents=True)
        (src_dir / "file1.txt").write_text("Content 1")
        (src_dir / "file2.txt").write_text("Content 2")

        result = runner.invoke(app, ["add", str(src_dir)])
        assert result.exit_code == 0
        assert cfg.linked_roots == {"docs": str(src_dir.resolve())}
        from lilbee.data.ingest import discover_files

        found = discover_files()
        assert "docs/file1.txt" in found
        assert "docs/file2.txt" in found

    def test_add_multiple_paths(self, isolated_env, tmp_path):
        """Adding multiple paths works."""
        f1 = tmp_path / "source" / "a.txt"
        f2 = tmp_path / "source" / "b.txt"
        f1.parent.mkdir()
        f1.write_text("File A")
        f2.write_text("File B")

        result = runner.invoke(app, ["add", str(f1), str(f2)])
        assert result.exit_code == 0
        assert "Registered 2" in result.output

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(failed=["doc.txt"]),
    )
    def test_add_with_a_failed_file_exits_1(self, mock_sync, isolated_env, tmp_path):
        src = tmp_path / "source" / "doc.txt"
        src.parent.mkdir()
        src.write_text("content", encoding="utf-8")
        result = runner.invoke(app, ["add", str(src)])
        assert result.exit_code == 1
        assert "Failed: 1" in result.output

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(skipped=["doc.txt"]),
    )
    def test_add_with_a_skipped_file_exits_0(self, mock_sync, isolated_env, tmp_path):
        src = tmp_path / "source" / "doc.txt"
        src.parent.mkdir()
        src.write_text("content", encoding="utf-8")
        result = runner.invoke(app, ["add", str(src)])
        assert result.exit_code == 0

    def test_add_nonexistent_fails(self, tmp_path):
        """Adding a nonexistent path fails."""
        result = runner.invoke(app, ["add", str(tmp_path / "nonexistent_file_xyz.txt")])
        assert result.exit_code != 0

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_max_cpus_sets_ingest_workers(self, mock_sync, isolated_env, tmp_path):
        src = tmp_path / "source" / "doc.txt"
        src.parent.mkdir()
        src.write_text("content")
        result = runner.invoke(app, ["add", str(src), "--max-cpus", "2"])
        assert result.exit_code == 0
        assert cfg.ingest_workers == 2

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_processes_sets_ingest_processes(self, mock_sync, isolated_env, tmp_path):
        src = tmp_path / "source" / "doc.txt"
        src.parent.mkdir()
        src.write_text("content")
        result = runner.invoke(app, ["add", str(src), "--processes", "2"])
        assert result.exit_code == 0
        assert cfg.ingest_processes == 2

    def test_add_reports_a_source_it_already_tracks(self, isolated_env, tmp_path):
        """Re-adding the same path is not a collision: it says so and re-syncs it.

        The old copy warned "already exists (use --force to overwrite)", which
        pointed the user at a flag that would have changed nothing.
        """
        src_file = tmp_path / "source" / "manual.txt"
        src_file.parent.mkdir()
        src_file.write_text("Original content")

        runner.invoke(app, ["add", str(src_file)])

        src_file.write_text("New content")
        result = runner.invoke(app, ["add", str(src_file)])
        assert result.exit_code == 0
        assert "already tracked: manual.txt" in result.output
        assert "Warning" not in result.output

    def test_add_reports_a_bracketed_tracked_name_literally(self, isolated_env, tmp_path):
        """The already-tracked summary line carries the source's own basename verbatim."""
        src_file = tmp_path / "source" / "manual[draft].txt"
        src_file.parent.mkdir()
        src_file.write_text("Original content", encoding="utf-8")

        runner.invoke(app, ["add", str(src_file)])

        src_file.write_text("New content", encoding="utf-8")
        result = runner.invoke(app, ["add", str(src_file)])
        assert result.exit_code == 0
        assert "already tracked: manual[draft].txt" in result.output

    def test_add_warns_when_the_name_is_taken_by_another_source(self, isolated_env, tmp_path):
        """A different source holding the label is the case --force is for."""
        one = tmp_path / "a" / "corpus"
        one.mkdir(parents=True)
        (one / "doc.txt").write_text("content", encoding="utf-8")
        runner.invoke(app, ["add", str(one)])

        two = tmp_path / "b" / "corpus"
        two.mkdir(parents=True)
        (two / "other.txt").write_text("content", encoding="utf-8")
        result = runner.invoke(app, ["add", str(two)])

        assert result.exit_code == 0
        assert "Warning" in result.output
        said = " ".join(result.output.split())
        assert "The name corpus is taken by another source (use --force to overwrite)." in said

    @pytest.mark.parametrize("flags", [[], ["--force"]], ids=["plain", "force"])
    def test_add_of_a_parent_named_like_its_source_takes_the_source_in(
        self, isolated_env, tmp_path, flags
    ):
        inner = tmp_path / "src" / "work" / "work"
        inner.mkdir(parents=True)
        (inner / "doc.txt").write_text("content", encoding="utf-8")
        runner.invoke(app, ["add", str(inner)])

        result = runner.invoke(app, ["add", *flags, str(inner.parent)])

        said = " ".join(result.output.split())
        assert "Registered 1 source(s); work now includes work" in said
        assert "is taken" not in said
        assert cfg.linked_roots == {"work": str(inner.parent.resolve())}

    def test_add_nonexistent_bracketed_path_prints_it_literally(self, tmp_path):
        """A bracketed path in the not-found error must not go through markup."""
        missing = tmp_path / "note[draft].txt"
        result = runner.invoke(app, ["add", str(missing)])
        assert result.exit_code != 0
        assert f"Path not found: {missing}" in result.output

    def test_add_warns_with_a_bracketed_name_taken_literally(self, isolated_env, tmp_path):
        """A source label containing brackets must survive the warning verbatim."""
        one = tmp_path / "a" / "man[ual]"
        one.mkdir(parents=True)
        (one / "doc.txt").write_text("content", encoding="utf-8")
        runner.invoke(app, ["add", str(one)])

        two = tmp_path / "b" / "man[ual]"
        two.mkdir(parents=True)
        (two / "other.txt").write_text("content", encoding="utf-8")
        result = runner.invoke(app, ["add", str(two)])

        assert result.exit_code == 0
        assert "man[ual]" in result.output
        assert "is taken by another source" in result.output

    def test_add_sync_error_prints_a_bracketed_path_literally(self, isolated_env, tmp_path):
        src = tmp_path / "source" / "doc.txt"
        src.parent.mkdir()
        src.write_text("content", encoding="utf-8")
        with mock.patch(
            "lilbee.cli.commands.ingest_sync._run_sync",
            side_effect=RuntimeError("locked: notes[draft].txt"),
        ):
            result = runner.invoke(app, ["add", str(src)])
        assert result.exit_code != 0
        assert "Error: locked: notes[draft].txt" in result.output


class TestAddIgnoresDirs:
    def test_add_directory_skips_git_and_node_modules(self, isolated_env, tmp_path):
        """Adding a directory registers it; discovery filters .git/ and node_modules/."""
        src_dir = tmp_path / "source" / "project"
        src_dir.mkdir(parents=True)
        (src_dir / "readme.txt").write_text("Real content")
        (src_dir / ".git").mkdir()
        (src_dir / ".git" / "config").write_text("git stuff")
        (src_dir / "node_modules").mkdir()
        (src_dir / "node_modules" / "pkg.txt").write_text("npm junk")
        (src_dir / "__pycache__").mkdir()
        (src_dir / "__pycache__" / "mod.pyc").write_bytes(b"\x00")

        result = runner.invoke(app, ["add", str(src_dir)])
        assert result.exit_code == 0

        # The tree is registered as one root; discovery filters the ignored
        # directories, so they stay on disk but are never indexed.
        from lilbee.data.ingest import discover_files

        assert cfg.linked_roots == {"project": str(src_dir.resolve())}
        found = discover_files()
        assert "project/readme.txt" in found
        assert not any(name.startswith("project/.git/") for name in found)
        assert not any("node_modules" in name for name in found)
        assert not any("__pycache__" in name for name in found)


class TestAsk:
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_prints_response(self, mock_sync, mock_svc):
        mock_svc.searcher.ask_stream.return_value = _mock_stream("Hello", " world")
        result = runner.invoke(app, ["ask", "test question"])
        assert result.exit_code == 0

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_prints_the_rewrite_on_stderr_and_the_answer_on_stdout(self, mock_sync, mock_svc):
        from lilbee.retrieval.reasoning import RetrievalNotice, StreamToken

        mock_svc.searcher.ask_stream.return_value = iter(
            [
                RetrievalNotice(query="when was the journal written"),
                StreamToken(content="In 1910.", is_reasoning=False),
            ]
        )
        result = runner.invoke(app, ["ask", "and when was it written?"])
        assert result.exit_code == 0
        assert "Searching for: when was the journal written" in result.stderr
        assert "Searching for" not in result.stdout
        assert "In 1910." in result.stdout

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_prints_a_rewrite_with_markup_characters_verbatim(self, mock_sync, mock_svc):
        """The rewrite is model text; Rich must not read its brackets as markup."""
        from lilbee.retrieval.reasoning import RetrievalNotice, StreamToken

        mock_svc.searcher.ask_stream.return_value = iter(
            [
                RetrievalNotice(query="[bold]journal[/bold] entries"),
                StreamToken(content="In 1910.", is_reasoning=False),
            ]
        )
        result = runner.invoke(app, ["ask", "and the entries?"])
        assert result.exit_code == 0
        assert "Searching for: [bold]journal[/bold] entries" in result.stderr

    def test_the_rewrite_notice_is_not_a_first_token(self):
        """The ready line keys on the first model token; the notice arrives before
        the model has produced anything."""
        from lilbee.cli.commands.search_chat import _print_answer_stream
        from lilbee.retrieval.reasoning import RetrievalNotice, StreamToken

        firsts: list[int] = []
        stream = iter(
            [
                RetrievalNotice(query="rewrite"),
                StreamToken(content="answer", is_reasoning=False),
            ]
        )
        with mock.patch("lilbee.cli.commands.search_chat.announce_retrieval_query") as announce:
            _print_answer_stream(stream, on_first_token=lambda: firsts.append(1))
        announce.assert_called_once_with("rewrite")
        assert len(firsts) == 1

    @pytest.mark.usefixtures("source_files_exist")
    def test_the_sources_event_prints_its_list_after_the_answer(self):
        """The typed sources event renders as the Sources list under the answer,
        after the code block the answer left open, and is not a first token."""
        from lilbee.cli.commands import search_chat
        from lilbee.data.store import SearchChunk
        from lilbee.retrieval.query.formatting import AnswerSources
        from lilbee.retrieval.reasoning import StreamToken

        chunk = SearchChunk(
            source="a.md",
            content_type="text",
            chunk="x",
            page_start=0,
            page_end=0,
            line_start=0,
            line_end=0,
            chunk_index=0,
            vector=[0.1],
        )
        firsts: list[int] = []
        stream = iter(
            [
                StreamToken(content="Try [1]:\n\n```py\nx = 1", is_reasoning=False),
                AnswerSources([chunk], {}),
            ]
        )
        with (
            mock.patch.object(search_chat, "console") as console,
            mock.patch.object(search_chat, "_print_sources_block") as print_block,
        ):
            search_chat._print_answer_stream(stream, on_first_token=lambda: firsts.append(1))
        shown = "".join(str(c.args[0]) for c in console.print.call_args_list if c.args)
        assert shown.startswith("Try [1]:\n\n```py\nx = 1\n```")
        assert print_block.call_args.args[0].startswith("\n1. [a.md](file://")
        assert len(firsts) == 1

    def test_ask_rejects_empty_question(self, mock_svc):
        result = runner.invoke(app, ["ask", "   "])
        assert result.exit_code != 0
        assert "must not be empty" in result.output
        mock_svc.searcher.ask_stream.assert_not_called()

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_with_model_flag(self, mock_sync, mock_svc):
        mock_svc.searcher.ask_stream.return_value = _mock_stream("answer")
        result = runner.invoke(app, ["ask", "question", "--model", "ollama/llama3:8b"])
        assert result.exit_code == 0

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_scope_wiki_reaches_ask_stream(self, mock_sync, mock_svc):
        mock_svc.searcher.ask_stream.return_value = _mock_stream("a")
        result = runner.invoke(app, ["ask", "--scope", "wiki", "q"])
        assert result.exit_code == 0
        assert mock_svc.searcher.ask_stream.call_args.kwargs.get("chunk_type") == "wiki"

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_scope_raw_reaches_ask_stream(self, mock_sync, mock_svc):
        mock_svc.searcher.ask_stream.return_value = _mock_stream("a")
        result = runner.invoke(app, ["ask", "--scope", "raw", "q"])
        assert result.exit_code == 0
        assert mock_svc.searcher.ask_stream.call_args.kwargs.get("chunk_type") == "raw"

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_default_scope_is_mixed_pool(self, mock_sync, mock_svc):
        mock_svc.searcher.ask_stream.return_value = _mock_stream("a")
        result = runner.invoke(app, ["ask", "q"])
        assert result.exit_code == 0
        assert mock_svc.searcher.ask_stream.call_args.kwargs.get("chunk_type") is None

    @mock.patch("lilbee.cli.commands.search_chat.auto_sync")
    def test_ask_syncs_by_default(self, mock_auto, mock_svc):
        mock_svc.searcher.ask_stream.return_value = _mock_stream("a")
        result = runner.invoke(app, ["ask", "q"])
        assert result.exit_code == 0
        mock_auto.assert_called_once()

    @mock.patch("lilbee.cli.commands.search_chat.auto_sync")
    def test_ask_no_sync_flag_skips_auto_sync(self, mock_auto, mock_svc):
        mock_svc.searcher.ask_stream.return_value = _mock_stream("a")
        result = runner.invoke(app, ["ask", "--no-sync", "q"])
        assert result.exit_code == 0
        mock_auto.assert_not_called()

    @mock.patch("lilbee.cli.commands.search_chat.auto_sync")
    def test_ask_auto_sync_config_false_skips(self, mock_auto, mock_svc, monkeypatch):
        monkeypatch.setattr(cfg, "auto_sync", False)
        mock_svc.searcher.ask_stream.return_value = _mock_stream("a")
        result = runner.invoke(app, ["ask", "q"])
        assert result.exit_code == 0
        mock_auto.assert_not_called()

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_invalid_scope_exits_nonzero(self, mock_sync, mock_svc):
        result = runner.invoke(app, ["ask", "--scope", "bogus", "q"])
        assert result.exit_code != 0
        mock_svc.searcher.ask_stream.assert_not_called()

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_json_scope_reaches_ask_raw(self, mock_sync, mock_svc):
        from lilbee.retrieval.query import AskResult

        mock_svc.searcher.ask_raw.return_value = AskResult(answer="a", sources=[])
        result = runner.invoke(app, ["--json", "ask", "--scope", "wiki", "q"])
        assert result.exit_code == 0
        assert mock_svc.searcher.ask_raw.call_args.kwargs.get("chunk_type") == "wiki"


class TestDiagnosticsRouting:
    """ask/search stdout stays answer-only; diagnostics go to logs/cli.log.
    chat is exempt: it hands off to the TUI, which owns its own logging."""

    @pytest.fixture(autouse=True)
    def _reset_warning_capture(self):
        # Earlier CLI invocations latch logging's capture flag while pytest
        # restores showwarning per test; clear both sides so capture re-arms.
        logging.captureWarnings(False)
        yield
        logging.captureWarnings(False)

    def test_routing_skips_when_log_dir_cannot_be_created(self) -> None:
        """An unwritable data root leaves diagnostics on stderr instead of dying."""
        from lilbee.cli.log_routing import route_diagnostics_to_log_file, set_explicit_verbosity

        set_explicit_verbosity(False)
        with mock.patch("pathlib.Path.mkdir", side_effect=OSError("read-only fs")):
            assert route_diagnostics_to_log_file(mock.MagicMock()) is None

    def test_routing_removes_the_stderr_stream_handler(self, tmp_path: Path) -> None:
        """The console handler basicConfig installed is detached so diagnostics
        stop echoing to stderr once the file handler is on."""
        import sys

        from lilbee.cli.log_routing import route_diagnostics_to_log_file, set_explicit_verbosity

        set_explicit_verbosity(False)
        root = logging.getLogger()
        stderr_handler = logging.StreamHandler(sys.stderr)
        root.addHandler(stderr_handler)
        try:
            with mock.patch("lilbee.cli.log_routing.cfg") as m_cfg:
                m_cfg.data_root = tmp_path
                path = route_diagnostics_to_log_file(mock.MagicMock())
            assert path is not None
            assert stderr_handler not in root.handlers
        finally:
            root.removeHandler(stderr_handler)
            for h in list(root.handlers):
                if isinstance(h, logging.FileHandler) and str(tmp_path) in str(h.baseFilename):
                    root.removeHandler(h)

    @staticmethod
    def _noisy_stream(*texts):
        """Stream that emits a Python warning and a WARNING log record first."""
        import warnings

        from lilbee.retrieval.reasoning import StreamToken

        warnings.warn("lancedb fork support is experimental", RuntimeWarning, stacklevel=1)
        logging.getLogger("lilbee.data.ingest.pipeline").warning(
            "Sync reconciliation: 1 document file(s) on disk are absent from the index"
        )
        for t in texts:
            yield StreamToken(content=t, is_reasoning=False)

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_stdout_answer_only_diagnostics_in_log_file(
        self, mock_sync, mock_svc, isolated_env
    ):
        mock_svc.searcher.ask_stream.return_value = self._noisy_stream("The answer")
        result = runner.invoke(app, ["ask", "q"])
        assert result.exit_code == 0
        assert "The answer" in result.stdout
        assert "Sync reconciliation" not in result.stdout
        assert "fork support" not in result.stdout
        log_text = (isolated_env / "logs" / "cli.log").read_text()
        assert "Sync reconciliation" in log_text
        assert "fork support" in log_text

    def test_search_stdout_results_only_diagnostics_in_log_file(self, mock_svc, isolated_env):
        def _noisy_search(*args, **kwargs):
            logging.getLogger("lilbee.data.ingest.pipeline").warning(
                "Sync reconciliation: 1 document file(s) on disk are absent from the index"
            )
            return SearchReport([])

        mock_svc.searcher.search_report.side_effect = _noisy_search
        result = runner.invoke(app, ["search", "q"])
        assert result.exit_code == 0
        assert "No results found." in result.stdout
        assert "Sync reconciliation" not in result.stdout
        log_text = (isolated_env / "logs" / "cli.log").read_text()
        assert "Sync reconciliation" in log_text

    def test_search_leaves_no_log_handler_and_capture_off_when_it_ends(
        self, mock_svc, isolated_env
    ):
        import warnings

        mock_svc.searcher.search_report.return_value = SearchReport([])
        root = logging.getLogger()
        handlers_before = list(root.handlers)
        result = runner.invoke(app, ["search", "q"])
        assert result.exit_code == 0
        assert (isolated_env / "logs" / "cli.log").exists()
        assert root.handlers == handlers_before
        assert warnings.showwarning.__module__ != "logging"

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_explicit_log_level_keeps_stderr_routing(self, mock_sync, mock_svc, isolated_env):
        mock_svc.searcher.ask_stream.return_value = self._noisy_stream("The answer")
        result = runner.invoke(app, ["--log-level", "DEBUG", "ask", "q"])
        assert result.exit_code == 0
        assert not (isolated_env / "logs" / "cli.log").exists()

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_env_log_level_keeps_stderr_routing(self, mock_sync, mock_svc, isolated_env):
        mock_svc.searcher.ask_stream.return_value = self._noisy_stream("The answer")
        with mock.patch.dict(os.environ, {"LILBEE_LOG_LEVEL": "INFO"}):
            result = runner.invoke(app, ["ask", "q"])
        assert result.exit_code == 0
        assert not (isolated_env / "logs" / "cli.log").exists()


def _mismatch_error(*, dims_match=True):
    from lilbee.data.store import EmbeddingModelMismatchError

    return EmbeddingModelMismatchError(
        persisted_model="orgA/repoA/built.gguf",
        persisted_dim=768,
        current_model="orgB/repoB/configured.gguf",
        current_dim=768 if dims_match else 384,
    )


class TestEmbeddingMismatchCli:
    """Headless commands never switch embedder silently; they name the index's
    embedder and the one-command fix when the index is adoptable."""

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_mismatch_names_use_embedder_command(self, mock_sync, mock_svc):
        mock_svc.searcher.ask_stream.side_effect = _mismatch_error()
        result = runner.invoke(app, ["ask", "q"])
        assert result.exit_code == 1
        assert "use-embedder orgA/repoA/built.gguf" in result.output

    def test_search_mismatch_adoptable_hint(self, mock_svc):
        mock_svc.searcher.search_report.side_effect = _mismatch_error()
        result = runner.invoke(app, ["search", "q"])
        assert result.exit_code == 1
        assert "use-embedder orgA/repoA/built.gguf" in result.output

    def test_search_mismatch_dim_incompatible_points_to_rebuild(self, mock_svc):
        mock_svc.searcher.search_report.side_effect = _mismatch_error(dims_match=False)
        result = runner.invoke(app, ["search", "q"])
        assert result.exit_code == 1
        assert "rebuild" in result.output.lower()
        assert "use-embedder" not in result.output

    def test_search_mismatch_dim_incompatible_does_not_repeat_the_rebuild_command(self, mock_svc):
        # Guards against a second mention: the error text and the CLI hint must not both name it.
        mock_svc.searcher.search_report.side_effect = _mismatch_error(dims_match=False)
        result = runner.invoke(app, ["search", "q"])
        assert " ".join(result.output.split()).count("lilbee rebuild") == 1

    def test_search_mismatch_json_carries_persisted_model(self, mock_svc):
        mock_svc.searcher.search_report.side_effect = _mismatch_error()
        result = runner.invoke(app, ["--json", "search", "q"])
        assert result.exit_code == 1
        payload = json.loads(result.output)
        assert payload["persisted_model"] == "orgA/repoA/built.gguf"


def _engine_changed_error():
    from lilbee.data.store import EmbeddingEngineChangedError

    return EmbeddingEngineChangedError(
        model="orgA/repoA/built.gguf", dim=768, distance=0.2, verified=True
    )


class TestEngineChangedCli:
    """An engine change names the rebuild and the earlier engine, and no adopt command."""

    def test_search_prints_the_stop_message(self, mock_svc):
        mock_svc.searcher.search_report.side_effect = _engine_changed_error()
        result = runner.invoke(app, ["search", "q"])
        assert result.exit_code == 1
        assert "lilbee rebuild" in result.output
        assert "use-embedder" not in result.output

    def test_search_json_carries_the_message_only(self, mock_svc):
        mock_svc.searcher.search_report.side_effect = _engine_changed_error()
        result = runner.invoke(app, ["--json", "search", "q"])
        assert result.exit_code == 1
        payload = json.loads(result.output)
        assert "different vectors" in payload["error"]
        assert "persisted_model" not in payload

    def test_status_shows_the_mismatch_line(self):
        from lilbee.cli.helpers import render_status_result

        status = MagicMock()
        status.index.engine_mismatch = "the engine changed"
        status.index.embedding_model = "m"
        status.index.embedding_dim = 8
        status.config.vision_model = ""
        status.config.reranker_model = ""
        status.skipped = []
        status.skipped_total = 0
        status.partly_read = []
        rendered = " ".join(str(r) for r in render_status_result(status))
        assert "Index mismatch" in rendered
        assert "the engine changed" in rendered


class TestUseEmbedderCommand:
    @mock.patch("lilbee.app.models.adopt_embedder")
    def test_use_embedder_reports_active_model(self, mock_adopt, mock_svc):
        from lilbee.app.models import AdoptResult, AdoptStatus

        mock_adopt.return_value = AdoptResult(
            model="orgA/repoA/built.gguf", status=AdoptStatus.ADOPTED
        )
        result = runner.invoke(app, ["use-embedder", "orgA/repoA/built.gguf"])
        assert result.exit_code == 0
        assert "orgA/repoA/built.gguf" in result.output
        mock_adopt.assert_called_once_with("orgA/repoA/built.gguf")

    @mock.patch("lilbee.app.models.adopt_embedder")
    def test_use_embedder_json_output(self, mock_adopt, mock_svc):
        from lilbee.app.models import AdoptResult, AdoptStatus

        mock_adopt.return_value = AdoptResult(
            model="orgA/repoA/built.gguf", status=AdoptStatus.ALREADY_ACTIVE
        )
        result = runner.invoke(app, ["--json", "use-embedder", "orgA/repoA/built.gguf"])
        assert result.exit_code == 0
        payload = json.loads(result.output)
        assert payload["status"] == "already_active"

    @mock.patch("lilbee.app.models.adopt_embedder")
    def test_use_embedder_json_carries_reindex_required(self, mock_adopt, mock_svc):
        from lilbee.app.models import AdoptResult, AdoptStatus

        mock_adopt.return_value = AdoptResult(
            model="orgA/repoA/built.gguf", status=AdoptStatus.ADOPTED, reindex_required=True
        )
        result = runner.invoke(app, ["--json", "use-embedder", "orgA/repoA/built.gguf"])
        assert json.loads(result.output)["reindex_required"] is True

    @mock.patch("lilbee.app.models.adopt_embedder")
    def test_use_embedder_text_shows_rebuild_hint_when_required(self, mock_adopt, mock_svc):
        from lilbee.app.models import AdoptResult, AdoptStatus
        from lilbee.cli.commands._shared import REBUILD_HINT

        mock_adopt.return_value = AdoptResult(
            model="orgA/repoA/built.gguf", status=AdoptStatus.ADOPTED, reindex_required=True
        )
        result = runner.invoke(app, ["use-embedder", "orgA/repoA/built.gguf"])
        assert " ".join(result.output.split()).count(REBUILD_HINT) == 1

    @mock.patch("lilbee.app.models.adopt_embedder")
    def test_use_embedder_text_has_no_rebuild_hint_when_not_required(self, mock_adopt, mock_svc):
        from lilbee.app.models import AdoptResult, AdoptStatus

        mock_adopt.return_value = AdoptResult(
            model="orgA/repoA/built.gguf", status=AdoptStatus.ADOPTED
        )
        result = runner.invoke(app, ["use-embedder", "orgA/repoA/built.gguf"])
        assert "lilbee rebuild" not in result.output

    @mock.patch("lilbee.app.models.adopt_embedder")
    def test_use_embedder_failure_exits_nonzero(self, mock_adopt, mock_svc):
        mock_adopt.side_effect = RuntimeError("no such model")
        result = runner.invoke(app, ["use-embedder", "bogus/ref.gguf"])
        assert result.exit_code == 1
        assert "no such model" in result.output

    @mock.patch("lilbee.app.models.adopt_embedder")
    def test_use_embedder_failure_json(self, mock_adopt, mock_svc):
        mock_adopt.side_effect = RuntimeError("no such model")
        result = runner.invoke(app, ["--json", "use-embedder", "bogus/ref.gguf"])
        assert result.exit_code == 1
        assert json.loads(result.output)["error"] == "no such model"


class TestIndexCommand:
    def test_index_builds_search_indexes(self, mock_svc):
        mock_svc.store.ensure_vector_index.return_value = True
        result = runner.invoke(app, ["index"])
        assert result.exit_code == 0
        assert "built" in result.output.lower()
        mock_svc.store.ensure_fts_index.assert_called_once_with(force=True)
        mock_svc.store.ensure_vector_index.assert_called_once_with(force=True)

    def test_index_reports_when_vector_index_skipped(self, mock_svc):
        mock_svc.store.ensure_vector_index.return_value = False
        result = runner.invoke(app, ["index"])
        assert result.exit_code == 0
        assert "more chunks" in result.output.lower()

    def test_index_json_output(self, mock_svc):
        mock_svc.store.ensure_vector_index.return_value = True
        result = runner.invoke(app, ["--json", "index"])
        assert result.exit_code == 0
        assert json.loads(result.output) == {"command": "index", "vector_index": True}


class TestDataDirFlag:
    def test_status_with_data_dir_after_subcommand(self, tmp_path):
        custom = tmp_path / "custom"
        custom.mkdir()
        (custom / "documents").mkdir()
        result = runner.invoke(app, ["status", "--data-dir", str(custom)])
        assert result.exit_code == 0

    def test_sync_with_data_dir_after_subcommand(self, tmp_path):
        custom = tmp_path / "custom"
        custom.mkdir()
        (custom / "documents").mkdir()
        result = runner.invoke(app, ["sync", "--data-dir", str(custom)])
        assert result.exit_code == 0

    def test_data_dir_before_subcommand_redirects_paths(self, tmp_path):
        """`lilbee --data-dir X status` must point cfg at X.

        Typer binds options placed before the subcommand to the group
        callback, which used to only apply them for the no-subcommand TUI
        path; the subcommand then saw ``data_dir=None`` and silently kept
        the global paths.
        """
        custom = tmp_path / "custom"
        (custom / "documents").mkdir(parents=True)
        result = runner.invoke(app, ["--data-dir", str(custom), "status"])
        assert result.exit_code == 0
        assert cfg.data_root == custom
        assert cfg.documents_dir == custom / "documents"
        assert cfg.data_dir == custom / "data"

    def test_model_before_subcommand_applies(self, tmp_path):
        """`lilbee -m ref status` applies the chat-model override at the callback."""
        custom = tmp_path / "custom"
        (custom / "documents").mkdir(parents=True)
        ref = "org/Some-GGUF/some-Q4_K_M.gguf"
        result = runner.invoke(app, ["-m", ref, "--data-dir", str(custom), "status"])
        assert result.exit_code == 0
        assert cfg.chat_model == ref


class TestAutoSync:
    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(added=["new.pdf"]),
    )
    def test_auto_sync_summary_goes_to_stderr_and_the_answer_alone_to_stdout(
        self, mock_sync, mock_svc
    ):
        mock_svc.searcher.ask_stream.return_value = _mock_stream("answer")
        result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0
        assert "Synced: 1 added" in result.stderr
        assert "Synced" not in result.stdout
        assert "answer" in result.stdout

    def test_a_piped_ask_that_ingests_keeps_progress_off_stdout(self, mock_svc):
        async def _sync(*, on_progress, **_kwargs):
            on_progress(
                EventType.FILE_START, FileStartEvent(file="a.txt", total_files=1, current_file=1)
            )
            on_progress(EventType.EMBED, EmbedEvent(file="a.txt", chunk=1, total_chunks=1))
            return SyncResult(added=["a.txt"])

        mock_svc.searcher.ask_stream.return_value = _mock_stream("the answer")
        with mock.patch("lilbee.data.ingest.sync", _sync):
            result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0
        assert "the answer" in result.stdout
        assert "Embedding" not in result.stdout
        assert "Syncing [" not in result.stdout
        assert "Embedding a.txt: chunk 1/1" in result.stderr
        assert "Syncing [1/1]: a.txt" in result.stderr

    def test_auto_sync_background(self) -> None:
        from rich.console import Console

        from lilbee.cli.helpers import auto_sync

        con = Console()
        with mock.patch("lilbee.cli.sync.run_sync_background") as mock_bg:
            auto_sync(con, mock.Mock(), background=True)
            mock_bg.assert_called_once_with(con)

    def test_auto_sync_rejects_a_runner_result_that_is_not_a_sync_result(self) -> None:
        from rich.console import Console

        from lilbee.cli.helpers import auto_sync

        with pytest.raises(TypeError, match="Expected SyncResult, got str"):
            auto_sync(Console(quiet=True), lambda: "not-a-result")

    def test_auto_sync_error_prints_a_bracketed_path_literally(self) -> None:
        """A sync error can carry a document path, which must not go through markup."""
        from rich.console import Console

        from lilbee.cli.helpers import auto_sync

        con = Console(quiet=True)

        def _locked_sync() -> object:
            raise RuntimeError("locked: notes[draft].txt")

        with mock.patch.object(con, "print") as mock_print, pytest.raises(SystemExit):
            auto_sync(con, _locked_sync)
        printed = mock_print.call_args.args[0]
        assert "locked: notes[draft].txt" in printed.plain

    @pytest.mark.parametrize("flags", [[], ["--json"]], ids=["text", "json"])
    def test_ask_answers_when_its_sync_cannot_take_the_sync_lock(
        self, mock_svc, isolated_env, caplog, flags
    ):
        from lilbee.retrieval.query import AskResult

        mock_svc.searcher.ask_stream.side_effect = lambda *a, **kw: _mock_stream("5 quarts")
        mock_svc.searcher.ask_raw.return_value = AskResult(answer="5 quarts", sources=[])
        healthy = runner.invoke(app, [*flags, "ask", "oil capacity?"])
        lock = cfg.data_root / "sync.lock"
        lock.write_bytes(b"not a lock database")
        before = _tree(cfg.data_root)

        with caplog.at_level(logging.WARNING):
            result = runner.invoke(app, [*flags, "ask", "oil capacity?"])

        skipped = (
            "Skipped the sync before the answer. "
            f"Cannot change the library: {lock} cannot be locked (file is not a database). "
            f"Stop every lilbee process, delete {lock}, and try again."
        )
        assert result.exit_code == 0
        assert "5 quarts" in result.stdout
        assert result.stdout == healthy.stdout
        assert healthy.stderr == ""
        assert "Skipped the sync" not in result.stdout
        assert result.stderr.count("Skipped the sync") == 1
        assert "".join(result.stderr.split()) == "".join(f"Warning: {skipped}".split())
        if flags:
            assert json.loads(result.stdout)["answer"] == "5 quarts"
        assert "Traceback" not in caplog.text
        assert [(r.name, r.getMessage()) for r in caplog.records] == [
            ("lilbee.cli.helpers", skipped)
        ]
        assert _tree(cfg.data_root) == before

    @pytest.mark.parametrize(
        "failure",
        [RuntimeError("sync broke: notes.txt"), LockingUnsupportedError("no file locking here")],
        ids=["runtime-error", "locking-unsupported"],
    )
    def test_ask_json_reports_a_failed_sync_as_a_json_error(self, mock_svc, isolated_env, failure):
        with mock.patch(
            "lilbee.cli.commands.search_chat.run_sync_with_signal_cancel", side_effect=failure
        ):
            result = runner.invoke(app, ["--json", "ask", "oil capacity?"])

        assert result.exit_code == 1
        assert json.loads(result.stdout) == {"error": str(failure)}
        mock_svc.searcher.ask_raw.assert_not_called()

    @pytest.mark.parametrize(
        "failure",
        [
            OSError("disk full"),
            ValueError("bad sync state"),
            LockTimeoutError("sync lock busy"),
        ],
        ids=["os-error", "value-error", "lock-timeout"],
    )
    def test_ask_json_reports_a_sync_os_or_value_error_as_a_json_error(
        self, mock_svc, isolated_env, failure
    ):
        with mock.patch(
            "lilbee.cli.commands.search_chat.run_sync_with_signal_cancel", side_effect=failure
        ):
            result = runner.invoke(app, ["--json", "ask", "oil capacity?"])

        assert result.exit_code == 1
        assert json.loads(result.stdout) == {"error": str(failure)}
        mock_svc.searcher.ask_raw.assert_not_called()

    def test_ask_json_leaves_a_sync_key_error_to_escape(self, mock_svc, isolated_env):
        with mock.patch(
            "lilbee.cli.commands.search_chat.run_sync_with_signal_cancel",
            side_effect=KeyError("bug"),
        ):
            result = runner.invoke(app, ["--json", "ask", "oil capacity?"])

        assert isinstance(result.exception, KeyError)
        assert result.stdout == ""
        mock_svc.searcher.ask_raw.assert_not_called()

    def test_ask_text_leaves_a_sync_os_error_to_escape(self, mock_svc, isolated_env):
        with mock.patch(
            "lilbee.cli.commands.search_chat.run_sync_with_signal_cancel",
            side_effect=OSError("disk full"),
        ):
            result = runner.invoke(app, ["ask", "oil capacity?"])

        assert isinstance(result.exception, OSError)
        assert result.stdout == ""

    def test_ask_text_reports_a_failed_sync_on_stderr_only(self, mock_svc, isolated_env):
        with mock.patch(
            "lilbee.cli.commands.search_chat.run_sync_with_signal_cancel",
            side_effect=RuntimeError("sync broke: notes.txt"),
        ):
            result = runner.invoke(app, ["ask", "oil capacity?"])

        assert result.exit_code == 1
        assert result.stdout == ""
        assert "Error: sync broke: notes.txt" in result.stderr

    def test_auto_sync_still_exits_1_where_the_data_root_cannot_lock_files(self) -> None:
        from rich.console import Console

        from lilbee.cli.helpers import auto_sync
        from lilbee.runtime.lock import LockingUnsupportedError

        con = Console(quiet=True)

        def _no_locking() -> object:
            raise LockingUnsupportedError("no file locking here")

        with mock.patch.object(con, "print") as mock_print, pytest.raises(SystemExit):
            auto_sync(con, _no_locking)
        assert "no file locking here" in mock_print.call_args.args[0].plain


class TestAddPathsBackground:
    def test_add_paths_background_mode(self, isolated_env, tmp_path) -> None:
        from rich.console import Console

        from lilbee.app.ingest import RegisterResult
        from lilbee.cli.helpers import add_paths

        src = tmp_path / "source" / "test.txt"
        src.parent.mkdir()
        src.write_text("content")
        con = Console()
        with (
            mock.patch("lilbee.cli.sync.run_sync_background") as mock_bg,
            mock.patch(
                "lilbee.cli.helpers.register_paths",
                return_value=RegisterResult(registered=[src.name]),
            ),
        ):
            add_paths([src], con, background=True)
            mock_bg.assert_called_once()

    def test_add_paths_chat_mode_prints(self, isolated_env, tmp_path, capsys) -> None:
        from rich.console import Console

        from lilbee.app.ingest import RegisterResult
        from lilbee.cli.helpers import add_paths

        src = tmp_path / "source" / "test.txt"
        src.parent.mkdir()
        src.write_text("content")
        con = Console()
        with (
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
            mock.patch(
                "lilbee.cli.helpers.register_paths",
                return_value=RegisterResult(registered=[src.name]),
            ),
        ):
            add_paths([src], con, chat_mode=True)
            captured = capsys.readouterr()
            assert "Registered 1 source(s)" in captured.out


class TestChat:
    def test_chat_non_tty_exits_with_error(self) -> None:
        result = runner.invoke(app, ["chat"])
        assert result.exit_code == 1
        assert "terminal" in result.output.lower()

    def test_chat_json_returns_json_error(self) -> None:
        result = runner.invoke(app, ["--json", "chat"])
        assert result.exit_code == 1
        data = json.loads(result.output.strip())
        assert "error" in data
        assert "terminal" in data["error"].lower() or "json" in data["error"].lower()


class TestApplyOverrides:
    def test_data_dir_override(self, tmp_path):
        from lilbee.cli import apply_overrides

        apply_overrides(data_dir=tmp_path)
        assert tmp_path / "documents" == cfg.documents_dir

    def test_model_override(self):
        from lilbee.cli import apply_overrides

        ref = "ollama/phi3:latest"
        apply_overrides(model=ref)
        assert cfg.chat_model == ref

    def test_a_refused_model_is_a_bad_parameter(self):
        import typer

        from lilbee.cli import apply_overrides

        with pytest.raises(typer.BadParameter, match="--model"):
            apply_overrides(model="missing-model-x")

    def test_a_value_the_config_refuses_leaves_the_setting_alone(self):
        import typer

        from lilbee.cli import apply_overrides

        original_model = cfg.chat_model
        with pytest.raises(typer.BadParameter, match="--model"):
            apply_overrides(model="not a valid ref")
        assert cfg.chat_model == original_model

    def test_a_refused_value_names_the_flag(self):
        import typer

        from lilbee.cli import apply_overrides

        with pytest.raises(typer.BadParameter, match="--top-k-sampling"):
            apply_overrides(top_k_sampling=-5)

    def test_a_refused_model_on_the_command_line_exits_2_with_one_message(self):
        result = runner.invoke(app, ["--model", "missing-model-x", "settings", "list"])
        assert result.exit_code == 2
        assert "Traceback" not in result.output
        assert not isinstance(result.exception, pydantic.ValidationError)

    def test_none_values_are_noop(self):
        from lilbee.cli import apply_overrides

        original_model = cfg.chat_model
        apply_overrides(data_dir=None, model=None)
        assert original_model == cfg.chat_model

    def test_use_global_resets_to_platform_default(self):
        from lilbee.cli import apply_overrides
        from lilbee.core.system import default_data_dir

        apply_overrides(use_global=True)
        expected = default_data_dir()
        assert cfg.data_root == expected
        assert cfg.documents_dir == expected / "documents"
        assert cfg.data_dir == expected / "data"
        assert cfg.lancedb_dir == expected / "data" / "lancedb"

    def test_use_global_with_data_dir_raises(self, tmp_path):
        import typer

        from lilbee.cli import apply_overrides

        with pytest.raises(typer.BadParameter, match="Cannot use --global with --data-dir"):
            apply_overrides(data_dir=tmp_path, use_global=True)

    def test_lilbee_data_env_overrides_local_root(self, tmp_path, monkeypatch):
        """LILBEE_DATA env var takes precedence over .lilbee/ walk-up."""
        from lilbee.cli import apply_overrides

        env_dir = tmp_path / "env-data"
        env_dir.mkdir()
        monkeypatch.setenv("LILBEE_DATA", str(env_dir))
        apply_overrides()
        assert cfg.data_root == env_dir
        assert cfg.documents_dir == env_dir / "documents"

    def test_lilbee_data_env_ignored_when_data_dir_passed(self, tmp_path, monkeypatch):
        """Explicit --data-dir takes precedence over LILBEE_DATA."""
        from lilbee.cli import apply_overrides

        env_dir = tmp_path / "env-data"
        env_dir.mkdir()
        explicit_dir = tmp_path / "explicit"
        explicit_dir.mkdir()
        monkeypatch.setenv("LILBEE_DATA", str(env_dir))
        apply_overrides(data_dir=explicit_dir)
        assert cfg.data_root == explicit_dir

    def test_lilbee_data_env_ignored_when_global(self, monkeypatch, tmp_path):
        """--global takes precedence over LILBEE_DATA."""
        from lilbee.cli import apply_overrides
        from lilbee.core.system import default_data_dir

        monkeypatch.setenv("LILBEE_DATA", str(tmp_path / "should-be-ignored"))
        apply_overrides(use_global=True)
        assert cfg.data_root == default_data_dir()

    def test_lilbee_documents_dir_env_wins_over_derived_default(self, tmp_path, monkeypatch):
        """LILBEE_DOCUMENTS_DIR wins over the root-derived <root>/documents.

        Regression: ``_apply_data_root`` unconditionally derived documents_dir
        from the data root, so every CLI entry point (including ``serve``)
        discarded the env override that a bare ``import lilbee`` honors.
        """
        from lilbee.cli import apply_overrides

        env_dir = tmp_path / "env-data"
        env_dir.mkdir()
        docs_dir = tmp_path / "my-docs"
        docs_dir.mkdir()
        monkeypatch.setenv("LILBEE_DATA", str(env_dir))
        monkeypatch.setenv("LILBEE_DOCUMENTS_DIR", str(docs_dir))
        apply_overrides()
        assert cfg.data_root == env_dir
        assert cfg.documents_dir == docs_dir

    def test_lilbee_documents_dir_env_wins_over_config_toml(self, tmp_path, monkeypatch):
        """LILBEE_DOCUMENTS_DIR also wins over a persisted documents_dir."""
        from lilbee.cli import apply_overrides

        docs_dir = tmp_path / "my-docs"
        docs_dir.mkdir()
        root = tmp_path / "root"
        root.mkdir()
        (root / "config.toml").write_text(
            f'documents_dir = "{tmp_path / "persisted"}"\n', encoding="utf-8"
        )
        monkeypatch.setenv("LILBEE_DOCUMENTS_DIR", str(docs_dir))
        apply_overrides(data_dir=root)
        assert cfg.documents_dir == docs_dir

    @pytest.mark.parametrize("persisted", [True, False])
    def test_blank_lilbee_documents_dir_is_unset(self, tmp_path, monkeypatch, persisted):
        from lilbee.cli import apply_overrides

        root = tmp_path / "root"
        root.mkdir()
        persisted_dir = tmp_path / "persisted"
        if persisted:
            (root / "config.toml").write_text(
                f'documents_dir = "{persisted_dir.as_posix()}"\n', encoding="utf-8"
            )
        monkeypatch.setenv("LILBEE_DOCUMENTS_DIR", "  ")
        apply_overrides(data_dir=root)
        assert cfg.documents_dir == (persisted_dir if persisted else root / "documents")

    def test_generation_option_overrides(self):
        from lilbee.cli import apply_overrides

        apply_overrides(
            temperature=0.3,
            top_p=0.95,
            top_k_sampling=40,
            repeat_penalty=1.1,
            num_ctx=4096,
            seed=42,
        )
        assert cfg.temperature == 0.3
        assert cfg.top_p == 0.95
        assert cfg.top_k_sampling == 40
        assert cfg.repeat_penalty == 1.1
        assert cfg.num_ctx == 4096
        assert cfg.seed == 42

    def test_generation_option_none_is_noop(self):
        from lilbee.cli import apply_overrides

        cfg.temperature = 0.7
        apply_overrides(temperature=None)
        assert cfg.temperature == 0.7
        cfg.temperature = None

    def test_data_dir_overlays_per_root_config_toml(self, tmp_path):
        """A per-vault config.toml in the data-dir must be re-read when --data-dir lands.

        Regression: cfg's scalar fields (chat_model, embedding_model, ...) were
        loaded from the global config.toml at module import time, *before*
        ``--data-dir`` was processed. ``_apply_data_root`` only mutated path
        attrs, so per-vault settings were silently ignored at startup.
        """
        from lilbee.cli import apply_overrides

        # Stale "global" defaults already on cfg at import time.
        cfg.chat_model = "ollama/stale-global:latest"
        cfg.embedding_model = "ollama/stale-embed:latest"

        # Fresh per-vault config.toml.
        (tmp_path / "config.toml").write_text(
            'chat_model = "ollama/qwen3:4b"\nembedding_model = "ollama/nomic-embed-text:v1.5"\n'
        )

        apply_overrides(data_dir=tmp_path)

        assert cfg.chat_model == "ollama/qwen3:4b"
        assert cfg.embedding_model == "ollama/nomic-embed-text:v1.5"

    def test_data_dir_config_toml_clearing_the_vision_model_beats_the_ambient_one(self, tmp_path):
        """An empty vision_model in the data-dir clears it; an empty chunk_size is unset."""
        from lilbee.cli import apply_overrides

        cfg.vision_model = "org/Ambient-Vision-GGUF/ambient-Q4_K_M.gguf"
        (tmp_path / "config.toml").write_text(
            'vision_model = ""\nchunk_size = ""\ntop_k = 9\n[profile.values]\nchunk_size = 900\n',
            encoding="utf-8",
        )

        apply_overrides(data_dir=tmp_path)

        assert cfg.vision_model == ""
        assert cfg.chunk_size == 900
        assert cfg.top_k == 9
        assert resolve("vision_model", read_layers(cfg.data_root)).source is SettingSource.USER

    def test_callback_flags_survive_the_subcommand_overlay(self, tmp_path, monkeypatch):
        """--model before the subcommand outlives the subcommand's own data-root overlay."""
        from lilbee.cli import apply_overrides
        from lilbee.cli.app import chat_model_overridden

        (tmp_path / "config.toml").write_text(
            'chat_model = "ollama/persisted:latest"\ntop_k = 7\n', encoding="utf-8"
        )
        monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
        apply_overrides(model="ollama/flag:latest", temperature=0.5)
        apply_overrides()
        assert cfg.chat_model == "ollama/flag:latest"
        assert cfg.temperature == 0.5
        assert cfg.top_k == 7
        assert chat_model_overridden()

    def test_each_invocation_starts_with_no_overrides(self):
        """The callback forgets flags from an earlier invocation in the same process."""
        from lilbee.cli import apply_overrides
        from lilbee.cli.app import chat_model_overridden

        apply_overrides(model="ollama/flag:latest")
        assert chat_model_overridden()
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert not chat_model_overridden()

    @pytest.mark.parametrize(
        "text", [None, "", "chunk_overlap = 11\n"], ids=["no-file", "empty-file", "partial-file"]
    )
    def test_data_dir_keeps_the_models_a_root_does_not_name(self, tmp_path, text):
        """A root that names no model keeps the models; every other key takes its built-in."""
        from lilbee.cli import apply_overrides

        cfg.chat_model = "ollama/from-import-root:latest"
        cfg.embedding_model = "ollama/from-import-root-embed:latest"
        cfg.vision_model = "ollama/from-import-root-vision:latest"
        cfg.reranker_model = "org/Held-Rerank-GGUF/held-Q4.gguf"
        cfg.chunk_size = 900
        if text is not None:
            (tmp_path / "config.toml").write_text(text, encoding="utf-8")

        apply_overrides(data_dir=tmp_path)

        assert cfg.chat_model == "ollama/from-import-root:latest"
        assert cfg.embedding_model == "ollama/from-import-root-embed:latest"
        assert cfg.vision_model == "ollama/from-import-root-vision:latest"
        assert cfg.reranker_model == "org/Held-Rerank-GGUF/held-Q4.gguf"
        assert cfg.chunk_size == 512
        assert (tmp_path / "config.toml").exists() is (text is not None)

    def test_a_flag_survives_the_second_overlay_of_a_root_without_config_toml(self, tmp_path):
        """A subcommand's own apply_overrides call overlays again; the flag stays."""
        from lilbee.cli import apply_overrides

        apply_overrides(data_dir=tmp_path, temperature=0.5)
        apply_overrides(data_dir=tmp_path)

        assert cfg.temperature == 0.5
        assert cfg.top_k == 12

    def test_data_dir_overlay_covers_writable_scalar_fields(self, tmp_path):
        """Writable scalar fields (e.g. temperature, top_k) overlay too, not just models."""
        from lilbee.cli import apply_overrides

        cfg.temperature = 0.9
        cfg.top_k = 5

        (tmp_path / "config.toml").write_text('temperature = "0.2"\ntop_k = "20"\n')

        apply_overrides(data_dir=tmp_path)

        assert cfg.temperature == 0.2
        assert cfg.top_k == 20

    def test_use_global_overlays_global_config_toml(self, tmp_path, monkeypatch):
        """--global must also re-read the global root's config.toml."""
        from lilbee.cli import apply_overrides

        cfg.chat_model = "ollama/stale:latest"
        # Redirect default_data_dir to a tmp path with a known config.toml.
        fake_global = tmp_path / "global"
        fake_global.mkdir()
        (fake_global / "config.toml").write_text('chat_model = "ollama/from-global:latest"\n')
        monkeypatch.setattr("lilbee.core.system.default_data_dir", lambda: fake_global)

        apply_overrides(use_global=True)

        assert cfg.data_root == fake_global
        assert cfg.chat_model == "ollama/from-global:latest"

    def test_lilbee_data_env_overlays_config_toml(self, tmp_path, monkeypatch):
        """The LILBEE_DATA env-var path must also overlay its config.toml."""
        from lilbee.cli import apply_overrides

        cfg.chat_model = "ollama/stale:latest"
        env_dir = tmp_path / "env-data"
        env_dir.mkdir()
        (env_dir / "config.toml").write_text('chat_model = "ollama/from-env:latest"\n')
        monkeypatch.setenv("LILBEE_DATA", str(env_dir))

        apply_overrides()

        assert cfg.data_root == env_dir
        assert cfg.chat_model == "ollama/from-env:latest"

    def test_apply_data_root_exports_lilbee_data_env(self, tmp_path, monkeypatch):
        """``_apply_data_root`` exports ``LILBEE_DATA`` for lilbee subprocesses.

        Spawned lilbee processes (the launchers' ``lilbee serve``, the splash
        runner) re-import lilbee fresh with no inherited cfg state, so without
        this export a ``--data-dir`` override would silently fall back to the
        default data root in the child.
        """
        from lilbee.cli import apply_overrides

        monkeypatch.delenv("LILBEE_DATA", raising=False)
        apply_overrides(data_dir=tmp_path)
        assert os.environ.get("LILBEE_DATA") == str(tmp_path)

    def test_apply_data_root_exports_lilbee_data_env_global(self, tmp_path, monkeypatch):
        """``--global`` also exports ``LILBEE_DATA`` for worker visibility."""
        from lilbee.cli import apply_overrides

        fake_global = tmp_path / "global"
        fake_global.mkdir()
        monkeypatch.setattr("lilbee.core.system.default_data_dir", lambda: fake_global)
        monkeypatch.delenv("LILBEE_DATA", raising=False)

        apply_overrides(use_global=True)
        assert os.environ.get("LILBEE_DATA") == str(fake_global)

    def test_data_dir_overlay_skips_unknown_keys(self, tmp_path):
        """Stale or unrecognised keys in config.toml don't blow up startup."""
        from lilbee.cli import apply_overrides

        cfg.chat_model = "ollama/kept:latest"
        (tmp_path / "config.toml").write_text(
            'chat_model = "ollama/from-vault:latest"\ntotally_unknown_key = "garbage"\n'
        )

        apply_overrides(data_dir=tmp_path)

        assert cfg.chat_model == "ollama/from-vault:latest"
        assert not hasattr(cfg, "totally_unknown_key")

    def test_data_dir_overlay_logs_and_skips_invalid_value(self, tmp_path, caplog):
        """A malformed persisted value is logged and skipped, not raised."""
        from lilbee.cli import apply_overrides

        cfg.top_k = 7
        # top_k is int >= 1; "not-an-int" can't coerce.
        (tmp_path / "config.toml").write_text('top_k = "not-an-int"\n')

        with caplog.at_level(logging.WARNING):
            apply_overrides(data_dir=tmp_path)

        assert cfg.top_k == 7
        assert [rec.getMessage() for rec in caplog.records] == [
            f"{cfg.data_root / 'config.toml'}: top_k = 'not-an-int' is not a whole number; "
            "top_k keeps its value"
        ]

    def test_data_dir_overlay_handles_unreadable_config_toml(self, tmp_path, monkeypatch, caplog):
        """A config.toml that does not parse is logged and treated as 'no overlay'."""
        from lilbee.cli import apply_overrides

        cfg.chat_model = "ollama/kept:latest"
        (tmp_path / "config.toml").write_text(
            'chat_model = = "ollama/from-vault:latest"\n', encoding="utf-8"
        )

        with caplog.at_level(logging.WARNING):
            apply_overrides(data_dir=tmp_path)

        assert cfg.chat_model == "ollama/kept:latest"
        assert [rec.getMessage() for rec in caplog.records] == [
            f"Failed to read {cfg.data_root / 'config.toml'}, ignoring"
        ]


class TestGlobalFlag:
    """Tests for the --global / -g CLI flag."""

    def test_global_flag_on_status(self):
        from lilbee.core.system import default_data_dir

        result = runner.invoke(app, ["--json", "status", "--global"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        expected = str(default_data_dir() / "documents")
        assert data["config"]["documents_dir"] == expected

    def test_global_short_flag_on_status(self):
        from lilbee.core.system import default_data_dir

        result = runner.invoke(app, ["--json", "status", "-g"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        expected = str(default_data_dir() / "documents")
        assert data["config"]["documents_dir"] == expected

    def test_global_with_data_dir_errors(self, tmp_path):
        result = runner.invoke(app, ["status", "--global", "--data-dir", str(tmp_path)])
        assert result.exit_code != 0

    def test_help_shows_global_flag(self):
        result = runner.invoke(app, ["status", "--help"])
        # Rich wraps "--global" with ANSI codes in CI, so match without the dashes
        assert "global" in result.output


class TestMainModule:
    def test_python_m_lilbee_runs(self):
        """Ensure `python -m lilbee` invokes the CLI app."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "lilbee" in result.output


# ---------------------------------------------------------------------------
# Slash-command tests
# ---------------------------------------------------------------------------


class TestDefaultRequiresTerminal:
    """Invoking `lilbee` with no subcommand requires a TTY."""

    def test_non_tty_exits_with_error(self) -> None:
        result = runner.invoke(app, [])
        assert result.exit_code == 1

    def test_tty_launches_tui(self) -> None:
        """When stdin/stdout are TTYs, the default command launches TUI."""
        from lilbee.cli.tui import run_tui as original_run_tui

        called = []

        def fake_run_tui(**kwargs: object) -> None:
            called.append(kwargs)

        import lilbee.cli.tui

        lilbee.cli.tui.run_tui = fake_run_tui  # type: ignore[assignment]
        try:
            # The runner's isatty check happens on sys.stdin, so we need to
            # make isatty return True on whatever stream the code actually reads.
            import sys

            orig_sin = sys.stdin.isatty
            orig_sout = sys.stdout.isatty
            sys.stdin.isatty = lambda: True  # type: ignore[method-assign]
            sys.stdout.isatty = lambda: True  # type: ignore[method-assign]
            try:
                from lilbee.cli.app import _default

                ctx = mock.MagicMock()
                ctx.invoked_subcommand = None
                _default(
                    ctx,
                    data_dir=None,
                    model=None,
                    json_output=False,
                    use_global=False,
                    log_level=None,
                    show_version=False,
                )
            finally:
                sys.stdin.isatty = orig_sin  # type: ignore[method-assign]
                sys.stdout.isatty = orig_sout  # type: ignore[method-assign]
        finally:
            lilbee.cli.tui.run_tui = original_run_tui
        assert called == [{}]


class TestEveryCommandBuiltToRefuseKeepsItsHelp:
    """Every command is the refusing class, and its help prints under a refused variable."""

    @staticmethod
    def _command_paths() -> list[tuple[list[str], object]]:
        """Every command in click's own tree, as (argv path, click command)."""
        import typer.main
        from typer.core import TyperGroup

        paths: list[tuple[list[str], object]] = []
        pending: list[tuple[list[str], object]] = [([], typer.main.get_command(app))]
        while pending:
            path, command = pending.pop()
            if path:
                paths.append((path, command))
            if isinstance(command, TyperGroup):  # groups nest their subcommands
                pending.extend(([*path, name], sub) for name, sub in command.commands.items())
        return paths

    def test_the_command_tree_is_walked_whole(self):
        assert len(self._command_paths()) > 60

    # One test per command: each help render gets its own pytest timeout, so a loaded
    # host slows every test a little instead of pushing one loop past the limit.
    @pytest.mark.parametrize("path", [path for path, _command in _command_paths()], ids=" ".join)
    def test_help_works_for_every_command(self, path, tmp_path):
        env = {"LILBEE_TOP_K": "many", "LILBEE_DATA": str(tmp_path)}
        result = runner.invoke(app, [*path, "--help"], env=env)
        assert result.exit_code == 0, result.output[-200:]
        assert "Usage" in result.output

    def test_version_works_under_a_refused_variable(self, tmp_path):
        env = {"LILBEE_TOP_K": "many", "LILBEE_DATA": str(tmp_path)}
        assert runner.invoke(app, ["--version"], env=env).exit_code == 0

    def test_every_command_is_built_as_the_refusing_class(self):
        from typer.core import TyperGroup

        from lilbee.cli.app import RefusingCommand

        leaves = [(path, c) for path, c in self._command_paths() if not isinstance(c, TyperGroup)]
        assert len(leaves) > 50
        not_refusing = [" ".join(path) for path, c in leaves if not isinstance(c, RefusingCommand)]
        assert not_refusing == []

    def test_a_group_without_an_app_is_skipped_and_the_rest_still_refuse(self):
        from typer import Typer
        from typer.models import TyperInfo

        from lilbee.cli.app import RefusingCommand, refuse_environment_in

        outer = Typer()
        inner = Typer()
        outer.registered_groups.append(TyperInfo(None, name="empty"))
        outer.add_typer(inner, name="inner")
        inner.command("go")(lambda: None)
        outer.command("top")(lambda: None)

        refuse_environment_in(outer)

        assert outer.registered_commands[0].cls is RefusingCommand
        assert inner.registered_commands[0].cls is RefusingCommand


class TestARetiredOcrVariableIsNotRefused:
    """LILBEE_ENABLE_OCR and LILBEE_OCR_FORCE are plain unknown variables."""

    @pytest.mark.parametrize("variable", ["LILBEE_ENABLE_OCR", "LILBEE_OCR_FORCE"])
    @pytest.mark.parametrize("value", ["0", "1", "bogus"])
    def test_a_command_runs_and_ocr_stays_at_its_default(self, tmp_path, variable, value):
        result = runner.invoke(
            app, ["--json", "status", "-d", str(tmp_path)], env={variable: value}
        )
        assert result.exit_code == 0, result.output
        assert "error" not in json.loads(result.stdout)
        assert cfg.ocr is OcrMode.AUTO


@pytest.mark.parametrize(
    ("variable", "value", "stored", "line"),
    [
        (
            "LILBEE_LLM_PROVIDER",
            "local",
            'llm_provider = "remote"',
            "LILBEE_LLM_PROVIDER = 'local' is not one of auto, remote",
        ),
        (
            "LILBEE_SESSIONS_ENABLED",
            "flase",
            "sessions_enabled = true",
            "LILBEE_SESSIONS_ENABLED = 'flase' is not true or false",
        ),
        ("LILBEE_TOP_K", "many", "top_k = 7", "LILBEE_TOP_K = 'many' is not a whole number"),
        (
            "LILBEE_FORCE_OCR_PAGES",
            "abc",
            "force_ocr_pages = [2, 4]",
            "LILBEE_FORCE_OCR_PAGES = 'abc' is refused "
            "(force_ocr_pages: 'abc' is not a page number)",
        ),
    ],
)
class TestARefusedVariableStopsEveryEntry:
    """A LILBEE_* value its setting refuses stops every entry."""

    def test_a_command_stops_over_a_valid_stored_value(
        self, tmp_path, variable, value, stored, line
    ):
        (tmp_path / "config.toml").write_text(f"{stored}\n", encoding="utf-8")
        with mock.patch("lilbee.cli.commands.meta.render_status") as status:
            result = runner.invoke(app, ["status", "-d", str(tmp_path)], env={variable: value})
        assert result.exit_code == 1
        assert result.output.splitlines() == [f"Error: {line}"]
        status.assert_not_called()

    def test_a_nested_command_stops(self, tmp_path, variable, value, stored, line):
        with mock.patch("lilbee.cli.model.list_models_data") as listed:
            result = runner.invoke(
                app, ["model", "list", "-d", str(tmp_path)], env={variable: value}
            )
        assert result.exit_code == 1
        assert result.output.splitlines() == [f"Error: {line}"]
        listed.assert_not_called()

    def test_json_mode_stops_with_a_json_error(self, tmp_path, variable, value, stored, line):
        result = runner.invoke(
            app, ["--json", "status", "-d", str(tmp_path)], env={variable: value}
        )
        assert result.exit_code == 1
        assert json.loads(result.stdout) == {"error": line}

    def test_help_and_version_still_print(self, tmp_path, variable, value, stored, line):
        env = {variable: value, "LILBEE_DATA": str(tmp_path)}
        for argv in (["--help"], ["status", "--help"], ["model", "list", "--help"]):
            result = runner.invoke(app, argv, env=env)
            assert result.exit_code == 0, result.output
            assert "Usage" in result.output
            assert line not in result.output
        assert runner.invoke(app, ["--version"], env=env).exit_code == 0

    def test_serve_stops_before_the_server_starts(self, tmp_path, variable, value, stored, line):
        with (
            mock.patch("lilbee.cli.commands.servers.setup_server_logging") as server_logging,
            mock.patch(
                "lilbee.cli.commands.servers.acquire_server_lock", return_value=None
            ) as server_lock,
        ):
            result = runner.invoke(app, ["serve", "-d", str(tmp_path)], env={variable: value})
        assert result.output.splitlines() == [f"Error: {line}"]
        assert result.exit_code == 1
        server_logging.assert_not_called()
        server_lock.assert_not_called()

    def test_mcp_stops_before_the_server_starts(self, tmp_path, variable, value, stored, line):
        with mock.patch("lilbee.mcp_server.main") as mcp_main:
            result = runner.invoke(app, ["mcp", "-d", str(tmp_path)], env={variable: value})
        assert result.output.splitlines() == [f"Error: {line}"]
        assert result.exit_code == 1
        mcp_main.assert_not_called()

    def test_acp_stops_before_the_agent_starts(self, tmp_path, variable, value, stored, line):
        with mock.patch("lilbee.acp_server.main") as acp_main:
            result = runner.invoke(app, ["acp", "-d", str(tmp_path)], env={variable: value})
        assert result.output.splitlines() == [f"Error: {line}"]
        assert result.exit_code == 1
        acp_main.assert_not_called()

    def test_the_tui_stops_before_it_starts(
        self, monkeypatch, capsys, variable, value, stored, line
    ):
        from lilbee.cli.app import _default

        monkeypatch.setenv(variable, value)
        ctx = mock.MagicMock()
        ctx.invoked_subcommand = None
        with (
            mock.patch("lilbee.cli.tui.run_tui") as run_tui,
            mock.patch("sys.stdin") as stdin,
            mock.patch("sys.stdout") as stdout,
            pytest.raises(SystemExit) as exited,
        ):
            stdin.isatty.return_value = True
            stdout.isatty.return_value = True
            _default(
                ctx,
                data_dir=None,
                model=None,
                json_output=False,
                use_global=False,
                log_level=None,
                show_version=False,
            )
        assert exited.value.code == 1
        assert capsys.readouterr().err.splitlines() == [f"Error: {line}"]
        run_tui.assert_not_called()


class TestAValidVariableRunsTheCommand:
    """The twin of the stop: a value the setting takes, or a blank one, runs the command."""

    @pytest.mark.parametrize("value", ["7", "", "  "])
    def test_status_runs(self, tmp_path, value):
        with mock.patch("lilbee.cli.commands.meta.render_status") as status:
            result = runner.invoke(
                app, ["status", "-d", str(tmp_path)], env={"LILBEE_TOP_K": value}
            )
        assert result.exit_code == 0, result.output
        status.assert_called_once()

    @pytest.mark.parametrize(
        ("variable", "value"),
        [
            ("LILBEE_FLASH_ATTENTION", "enabled"),
            ("LILBEE_N_GPU_LAYERS", "all"),
            ("LILBEE_GPU_DEVICES", "cpu"),
            ("LILBEE_SEMANTIC_CHUNKING", "auto"),
        ],
    )
    def test_a_refused_value_of_a_named_exception_runs_the_command(self, tmp_path, variable, value):
        with mock.patch("lilbee.cli.commands.meta.render_status") as status:
            result = runner.invoke(app, ["status", "-d", str(tmp_path)], env={variable: value})
        assert result.exit_code == 0, result.output
        status.assert_called_once()


class TestChatLaunchesTui:
    """The chat subcommand launches TUI when on a TTY."""

    def test_chat_tty_launches_tui(self) -> None:
        from lilbee.cli.tui import run_tui as original_run_tui

        called = []

        def fake_run_tui(**kwargs: object) -> None:
            called.append(kwargs)

        import lilbee.cli.tui

        lilbee.cli.tui.run_tui = fake_run_tui  # type: ignore[assignment]
        try:
            with mock.patch("sys.stdin") as mock_in, mock.patch("sys.stdout") as mock_out:
                mock_in.isatty.return_value = True
                mock_out.isatty.return_value = True
                from lilbee.cli.commands.search_chat import chat

                # Call with minimal defaults
                chat(
                    data_dir=None,
                    model=None,
                    use_global=False,
                    temperature=None,
                    top_p=None,
                    top_k_sampling=None,
                    repeat_penalty=None,
                    num_ctx=None,
                    seed=None,
                )
        finally:
            lilbee.cli.tui.run_tui = original_run_tui
        assert called == [{}]


# ---------------------------------------------------------------------------
# Completer tests
# ---------------------------------------------------------------------------


class TestListInstalledModels:
    """Test list_installed_models helper."""

    _CHAT_REPO = "Qwen/Qwen3-8B-GGUF"
    _CHAT_FILE = "Qwen3-8B-Q4_K_M.gguf"
    _CHAT_REF = f"{_CHAT_REPO}/{_CHAT_FILE}"

    def _manifest(self, hf_repo: str, gguf_filename: str, task: str):
        from lilbee.modelhub.registry import ModelManifest

        return ModelManifest(
            hf_repo=hf_repo,
            gguf_filename=gguf_filename,
            size_bytes=0,
            task=task,
            downloaded_at="",
        )

    def _remote(self, name: str, task: str):
        from lilbee.modelhub.model_manager import RemoteModel

        return RemoteModel(name=name, task=task, family="", parameter_size="")

    def test_returns_only_chat_task_models(self):
        with (
            mock.patch("lilbee.modelhub.registry.ModelRegistry.list_installed") as mock_reg,
            mock.patch("lilbee.modelhub.model_manager.classify_all_remote_models") as mock_remote,
        ):
            mock_reg.return_value = [self._manifest(self._CHAT_REPO, self._CHAT_FILE, "chat")]
            mock_remote.return_value = []
            assert list_installed_models() == [self._CHAT_REF]

    def test_surfaces_a_registry_error(self):
        """A registry the walk cannot read is unknown, not an empty chat list."""
        with (
            mock.patch(
                "lilbee.modelhub.registry.ModelRegistry.list_installed",
                side_effect=ConnectionError("not running"),
            ),
            pytest.raises(ConnectionError),
        ):
            list_installed_models()

    def test_excludes_non_chat_registry_tasks(self):
        with (
            mock.patch("lilbee.modelhub.registry.ModelRegistry.list_installed") as mock_reg,
            mock.patch("lilbee.modelhub.model_manager.classify_all_remote_models") as mock_remote,
        ):
            mock_reg.return_value = [
                self._manifest(self._CHAT_REPO, self._CHAT_FILE, "chat"),
                self._manifest(
                    "nomic-ai/nomic-embed-text-v1.5-GGUF", "nomic-Q4_K_M.gguf", "embedding"
                ),
                self._manifest("noctrex/LightOnOCR-2-1B-GGUF", "ocr-Q4_K_M.gguf", "vision"),
                self._manifest("gpustack/bge-reranker-v2-m3-GGUF", "bge-Q4_K_M.gguf", "rerank"),
            ]
            mock_remote.return_value = []
            result = list_installed_models()
            assert result == [self._CHAT_REF]

    def test_excludes_non_chat_remote_tasks(self):
        from lilbee.catalog.types import ModelTask

        with (
            mock.patch("lilbee.modelhub.registry.ModelRegistry.list_installed") as mock_reg,
            mock.patch("lilbee.modelhub.model_manager.classify_all_remote_models") as mock_remote,
        ):
            mock_reg.return_value = []
            mock_remote.return_value = [
                self._remote("ollama/llama3:latest", ModelTask.CHAT),
                self._remote("ollama/nomic-embed-text:v1.5", ModelTask.EMBEDDING),
                self._remote("ollama/lightonocr:2-1b", ModelTask.VISION),
                self._remote("ollama/bge-reranker:v2-m3", ModelTask.RERANK),
            ]
            result = list_installed_models()
            assert result == ["ollama/llama3:latest"]

    def test_dedupes_native_and_remote_overlap(self):
        with (
            mock.patch("lilbee.modelhub.registry.ModelRegistry.list_installed") as mock_reg,
            mock.patch("lilbee.modelhub.model_manager.classify_all_remote_models") as mock_remote,
        ):
            mock_reg.return_value = [self._manifest(self._CHAT_REPO, self._CHAT_FILE, "chat")]
            # Remote backend reports the same canonical ref string.
            mock_remote.return_value = [self._remote(self._CHAT_REF, "chat")]
            assert list_installed_models() == [self._CHAT_REF]


def _search_chunk(**overrides: object) -> SearchChunk:
    defaults: dict[str, object] = {
        "source": "a.pdf",
        "content_type": "pdf",
        "page_start": 0,
        "page_end": 0,
        "line_start": 0,
        "line_end": 0,
        "chunk": "hi",
        "chunk_index": 0,
        "vector": [0.1, 0.2],
    }
    return SearchChunk(**(defaults | overrides))


class TestCleanResult:
    def test_strips_vector(self):
        result = clean_result(_search_chunk(distance=0.5))
        assert "vector" not in result
        assert result["source"] == "a.pdf"

    def test_has_distance(self):
        result = clean_result(_search_chunk(distance=0.42))
        assert result["distance"] == 0.42

    def test_excludes_none_scores(self):
        result = clean_result(_search_chunk(distance=0.5))
        assert "relevance_score" not in result

    def test_has_relevance_score(self):
        result = clean_result(_search_chunk(relevance_score=0.85))
        assert result["relevance_score"] == 0.85
        assert "vector" not in result
        assert "distance" not in result


class TestResolveVaultPath:
    """``resolve_vault_path`` returns a vault-relative string, or None.

    Covers the four short-circuit conditions the Obsidian plugin relies
    on for its deep-link vs preview-modal fallback.
    """

    def test_returns_none_when_vault_base_unset(self, tmp_path, monkeypatch):
        from lilbee.app.search import resolve_vault_path

        monkeypatch.setattr(cfg, "vault_base", None)
        monkeypatch.setattr(cfg, "documents_dir", tmp_path)
        assert resolve_vault_path("anything.md") is None

    def test_returns_none_when_documents_dir_outside_vault(self, tmp_path, monkeypatch):
        """documents_dir not nested under vault_base → None, no stamping."""
        from lilbee.app.search import resolve_vault_path

        vault = tmp_path / "vault"
        vault.mkdir()
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.setattr(cfg, "vault_base", vault)
        monkeypatch.setattr(cfg, "documents_dir", elsewhere)
        assert resolve_vault_path("doc.md") is None

    def test_returns_none_when_file_does_not_exist(self, tmp_path, monkeypatch):
        """Stale source name (file deleted after indexing) → None."""
        from lilbee.app.search import resolve_vault_path

        vault = tmp_path / "vault"
        docs = vault / "lilbee" / "documents"
        docs.mkdir(parents=True)
        monkeypatch.setattr(cfg, "vault_base", vault)
        monkeypatch.setattr(cfg, "documents_dir", docs)
        assert resolve_vault_path("missing.md") is None

    def test_returns_vault_relative_path_when_file_exists(self, tmp_path, monkeypatch):
        """documents_dir inside vault + file on disk → vault-relative posix path."""
        from lilbee.app.search import resolve_vault_path

        vault = tmp_path / "vault"
        docs = vault / "lilbee" / "documents"
        docs.mkdir(parents=True)
        (docs / "doc.md").write_text("hello")
        monkeypatch.setattr(cfg, "vault_base", vault)
        monkeypatch.setattr(cfg, "documents_dir", docs)
        result = resolve_vault_path("doc.md")
        assert result is not None
        # Path separator is platform-native but both components must be present.
        assert "doc.md" in result
        assert "documents" in result


class TestResolveVaultPathScopedConfig:
    """The vault link follows the active scoped config, as the source lookup does."""

    def test_scoped_config_resolves_while_global_config_differs(self, tmp_path, monkeypatch):
        from lilbee.app.search import resolve_vault_path
        from lilbee.core.config import config_scope

        vault = tmp_path / "vault"
        scoped_docs = vault / "scoped" / "documents"
        scoped_docs.mkdir(parents=True)
        (scoped_docs / "doc.md").write_text("hello", encoding="utf-8")
        global_docs = tmp_path / "global" / "documents"
        global_docs.mkdir(parents=True)
        monkeypatch.setattr(cfg, "vault_base", None)
        monkeypatch.setattr(cfg, "documents_dir", global_docs)
        scoped = cfg.model_copy(update={"vault_base": vault, "documents_dir": scoped_docs})
        with config_scope(scoped):
            assert resolve_vault_path("doc.md") == "scoped/documents/doc.md"
        assert resolve_vault_path("doc.md") is None

    def test_scoped_config_without_vault_base_ignores_global_vault_base(
        self, tmp_path, monkeypatch
    ):
        from lilbee.app.search import resolve_vault_path
        from lilbee.core.config import config_scope

        vault = tmp_path / "vault"
        docs = vault / "documents"
        docs.mkdir(parents=True)
        (docs / "doc.md").write_text("hello", encoding="utf-8")
        monkeypatch.setattr(cfg, "vault_base", vault)
        monkeypatch.setattr(cfg, "documents_dir", docs)
        scoped = cfg.model_copy(update={"vault_base": None})
        with config_scope(scoped):
            assert resolve_vault_path("doc.md") is None
        assert resolve_vault_path("doc.md") == "documents/doc.md"


class TestCleanResultVaultPath:
    """clean_result stamps ``vault_path`` when resolve_vault_path returns a value."""

    def test_stamps_vault_path_when_resolvable(self, tmp_path, monkeypatch):
        vault = tmp_path / "vault"
        docs = vault / "lilbee" / "documents"
        docs.mkdir(parents=True)
        (docs / "a.pdf").write_text("stub")
        monkeypatch.setattr(cfg, "vault_base", vault)
        monkeypatch.setattr(cfg, "documents_dir", docs)
        result = clean_result(_search_chunk(distance=0.5))
        assert "vault_path" in result
        assert "a.pdf" in result["vault_path"]


class TestJsonFlag:
    def test_json_no_subcommand_returns_error(self):
        result = runner.invoke(app, ["--json"])
        assert result.exit_code == 1
        data = json.loads(result.output.strip())
        assert "error" in data
        assert "terminal" in data["error"].lower()

    def test_short_j_flag_works(self):
        result = runner.invoke(app, ["-j"])
        assert result.exit_code == 1
        data = json.loads(result.output.strip())
        assert "error" in data


# ---------------------------------------------------------------------------
# Search command tests (Task 2)
# ---------------------------------------------------------------------------

_MOCK_SEARCH_RESULTS = [
    SearchChunk(
        source="manual.pdf",
        content_type="pdf",
        page_start=5,
        page_end=5,
        line_start=0,
        line_end=0,
        chunk="The engine oil capacity is 5 quarts.",
        chunk_index=0,
        distance=0.25,
        vector=[0.1] * 768,
    ),
]


class TestSearch:
    def test_search_json_with_results(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport(_MOCK_SEARCH_RESULTS)
        result = runner.invoke(app, ["--json", "search", "engine oil"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["command"] == "search"
        assert data["query"] == "engine oil"
        assert len(data["results"]) == 1
        assert "vector" not in data["results"][0]
        assert "distance" in data["results"][0]

    def test_search_json_empty_results(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport([])
        result = runner.invoke(app, ["--json", "search", "nothing"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["results"] == []

    def test_search_caps_top_k(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport([])
        result = runner.invoke(app, ["search", "q", "--top-k", "500"])
        assert result.exit_code == 0
        assert mock_svc.searcher.search_report.call_args.kwargs["top_k"] == 100

    def test_search_omitted_top_k_uses_configured_value(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport([])
        cfg.top_k = 7
        result = runner.invoke(app, ["search", "q"])
        assert result.exit_code == 0
        assert mock_svc.searcher.search_report.call_args.kwargs["top_k"] == 7

    def test_search_rejects_non_positive_top_k(self, mock_svc):
        for bad in ("0", "-3"):
            result = runner.invoke(app, ["search", "q", "--top-k", bad])
            assert result.exit_code != 0
        mock_svc.searcher.search_report.assert_not_called()

    def test_search_rejects_empty_query(self, mock_svc):
        result = runner.invoke(app, ["search", "   "])
        assert result.exit_code != 0
        assert "must not be empty" in result.output

    def test_search_returns_searcher_results_unfiltered(self, mock_svc):
        """The relevance cutoff lives in Searcher.search (with the
        lexical-support exemption); the CLI must not re-filter on bare
        distance, which dropped both-arm rows fusion deliberately keeps."""
        supported = _MOCK_SEARCH_RESULTS[0].model_copy(
            update={"source": "far-but-lexical.pdf", "distance": 1.4, "bm25_score": 12.0}
        )
        mock_svc.searcher.search_report.return_value = SearchReport([supported])
        result = runner.invoke(app, ["--json", "search", "q"])
        assert result.exit_code == 0
        sources = [r["source"] for r in json.loads(result.output.strip())["results"]]
        assert sources == ["far-but-lexical.pdf"]

    def test_search_human_output(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport(_MOCK_SEARCH_RESULTS)
        result = runner.invoke(app, ["search", "engine oil"])
        assert result.exit_code == 0
        assert "manual.pdf" in result.output

    def test_search_human_truncates_long_chunks(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport(
            [_MOCK_SEARCH_RESULTS[0].model_copy(update={"chunk": "x" * 100})]
        )
        result = runner.invoke(app, ["search", "test"])
        assert result.exit_code == 0
        assert result.output.count("x") < 100

    def test_search_human_no_results(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport([])
        result = runner.invoke(app, ["search", "nothing"])
        assert result.exit_code == 0
        assert "No results found" in result.output

    def test_search_human_hybrid_shows_score(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport(
            [_MOCK_SEARCH_RESULTS[0].model_copy(update={"relevance_score": 0.85, "distance": None})]
        )
        result = runner.invoke(app, ["search", "engine oil"])
        assert result.exit_code == 0
        assert "Score" in result.output
        assert "0.85" in result.output

    def test_search_json_hybrid_has_relevance_score(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport(
            [_MOCK_SEARCH_RESULTS[0].model_copy(update={"relevance_score": 0.85, "distance": None})]
        )
        result = runner.invoke(app, ["--json", "search", "engine oil"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert "relevance_score" in data["results"][0]
        assert "distance" not in data["results"][0]

    def test_search_json_empty_query_error(self, mock_svc):
        result = runner.invoke(app, ["--json", "search", ""])
        assert result.exit_code == 1
        data = json.loads(result.output.strip())
        assert "error" in data
        mock_svc.searcher.search_report.assert_not_called()

    def test_search_scope_wiki_passes_wiki_chunk_type(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport([])
        result = runner.invoke(app, ["search", "--scope", "wiki", "q"])
        assert result.exit_code == 0
        assert mock_svc.searcher.search_report.call_args.kwargs.get("chunk_type") == "wiki"

    def test_search_scope_raw_passes_raw_chunk_type(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport([])
        result = runner.invoke(app, ["search", "--scope", "raw", "q"])
        assert result.exit_code == 0
        assert mock_svc.searcher.search_report.call_args.kwargs.get("chunk_type") == "raw"

    def test_search_default_scope_is_mixed_pool(self, mock_svc):
        """Omitting --scope means chunk_type=None (both)."""
        mock_svc.searcher.search_report.return_value = SearchReport([])
        result = runner.invoke(app, ["search", "q"])
        assert result.exit_code == 0
        assert mock_svc.searcher.search_report.call_args.kwargs.get("chunk_type") is None

    def test_search_invalid_scope_exits_nonzero(self, mock_svc):
        result = runner.invoke(app, ["search", "--scope", "bogus", "q"])
        assert result.exit_code != 0
        mock_svc.searcher.search_report.assert_not_called()

    def test_search_json_provider_error(self, mock_svc):
        mock_svc.searcher.search_report.side_effect = RuntimeError("provider down")
        result = runner.invoke(app, ["--json", "search", "test"])
        assert result.exit_code == 1
        data = json.loads(result.output.strip())
        assert "provider down" in data["error"]

    def test_search_human_empty_query_error(self, mock_svc):
        result = runner.invoke(app, ["search", ""])
        assert result.exit_code == 1
        assert "empty" in result.output.lower()

    def test_search_human_provider_error(self, mock_svc):
        mock_svc.searcher.search_report.side_effect = RuntimeError("connection refused")
        result = runner.invoke(app, ["search", "test"])
        assert result.exit_code == 1
        assert "connection refused" in result.output


# ---------------------------------------------------------------------------
# JSON status tests (Task 3)
# ---------------------------------------------------------------------------


class TestVersionFlag:
    """Test --version / -V CLI flag."""

    def test_version_flag(self):
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert "lilbee" in result.output
        assert get_version() in result.output

    def test_short_version_flag(self):
        result = runner.invoke(app, ["-V"])
        assert result.exit_code == 0
        assert get_version() in result.output


class TestDefaultCallback:
    """What the root callback does before any command runs."""

    def _invoke_default(self, *, json_output: bool, monkeypatch) -> str:
        """Call the _default callback directly, returning what it wrote to stderr."""
        import io

        from typer import Context
        from typer.core import TyperCommand

        from lilbee.cli.app import _default

        captured = io.StringIO()
        monkeypatch.setattr("sys.stderr", captured)
        # Build a minimal Typer/click Context with a recognised subcommand so
        # the callback skips the interactive-chat branch.
        ctx = Context(TyperCommand(name="status", callback=lambda: None))
        ctx.invoked_subcommand = "status"
        _default(
            ctx,
            data_dir=None,
            model=None,
            json_output=json_output,
            use_global=False,
            log_level=None,
            show_version=False,
        )
        return captured.getvalue()

    def test_callback_sweeps_stale_onefile_caches(self, monkeypatch):
        """Every CLI, server and MCP launch passes the callback."""
        sweep = mock.Mock()
        monkeypatch.setattr(sys.modules["lilbee.cli.app"], "cleanup_stale_onefile_caches", sweep)
        self._invoke_default(json_output=False, monkeypatch=monkeypatch)
        sweep.assert_called_once_with()


class TestRemove:
    """Test remove command."""

    def test_remove_holds_a_failed_file_out_as_a_removal(self, isolated_env):
        from lilbee.data.store import HeldOut

        _install_real_store()
        (cfg.documents_dir / "scan.pdf").write_bytes(b"%PDF-1.4")
        hold_failed({"scan.pdf": "h1"})

        result = runner.invoke(app, ["remove", "scan.pdf"])

        assert result.exit_code == 0
        assert "Removed" in result.output
        assert held_kinds() == {"scan.pdf": HeldOut.REMOVED}

    def test_remove_folder_counts_failed_files_in_the_prompt(self, isolated_env):
        _install_real_store()
        hold_failed({"docs/a.pdf": "h1", "docs/b.pdf": "h2"})

        result = runner.invoke(app, ["remove", "docs"], input="n\n")

        assert "Remove 2 document(s)?" in result.output

    def test_remove_existing_source(self, isolated_env, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.remove_documents.return_value = RemoveResult(
            removed=["test.pdf"], not_found=[]
        )
        result = runner.invoke(app, ["remove", "test.pdf"])
        assert result.exit_code == 0
        assert "Removed" in result.output
        assert "test.pdf" in result.output

    @pytest.mark.parametrize("flags", [[], ["--json"]], ids=["text", "json"])
    def test_remove_where_the_library_cannot_lock_files_exits_1(self, mock_svc, flags):
        from lilbee.runtime.lock import LockingUnsupportedError

        refused = "/data is on a filesystem that does not support file locking."
        mock_svc.store.get_sources.return_value = [{"filename": "a.pdf"}]
        mock_svc.store.remove_documents.side_effect = LockingUnsupportedError(refused)

        result = runner.invoke(app, [*flags, "remove", "a.pdf"])

        assert result.exit_code == 1
        assert "does not support file locking" in result.output
        assert "Removed" not in result.output

    def test_remove_nonexistent_source(self, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.remove_documents.return_value = RemoveResult(
            removed=[], not_found=["nope.pdf"]
        )
        result = runner.invoke(app, ["remove", "nope.pdf"])
        assert result.exit_code == 1
        assert "Not found" in result.output

    def test_remove_multiple_sources(self, isolated_env, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.remove_documents.return_value = RemoveResult(
            removed=["a.pdf", "b.pdf"], not_found=[]
        )
        result = runner.invoke(app, ["remove", "a.pdf", "b.pdf"])
        assert result.exit_code == 0
        assert "a.pdf" in result.output
        assert "b.pdf" in result.output

    def test_remove_mixed_existing_and_not(self, isolated_env, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.remove_documents.return_value = RemoveResult(
            removed=["a.pdf"], not_found=["nope.pdf"]
        )
        result = runner.invoke(app, ["remove", "a.pdf", "nope.pdf"])
        assert result.exit_code == 0
        assert "Removed" in result.output
        assert "Not found" in result.output

    def test_remove_keeps_source_file(self, isolated_env, mock_svc):
        # Removal is index-only: the source file on disk is never deleted.
        from lilbee.data.store import RemoveResult

        doc = cfg.documents_dir / "test.txt"
        doc.write_text("content")
        mock_svc.store.get_sources.return_value = [{"filename": "test.txt"}]
        mock_svc.store.remove_documents.return_value = RemoveResult(
            removed=["test.txt"], not_found=[]
        )
        result = runner.invoke(app, ["remove", "test.txt"])
        assert result.exit_code == 0
        assert doc.exists()

    def test_remove_folder_expands_to_members(self, isolated_env, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.iter_source_heads.side_effect = lambda: iter(
            [
                {"filename": "docs/a.txt"},
                {"filename": "docs/b.txt"},
                {"filename": "other.txt"},
            ]
        )
        mock_svc.store.missing_sources.return_value = set()
        captured: dict = {}

        def _remove(names, held=None):
            captured["names"] = list(names)
            return RemoveResult(removed=list(names), not_found=[])

        mock_svc.store.remove_documents.side_effect = _remove
        result = runner.invoke(app, ["remove", "--yes", "docs"])
        assert result.exit_code == 0
        assert set(captured["names"]) == {"docs/a.txt", "docs/b.txt"}

    def test_remove_folder_confirms_before_removing(self, isolated_env, mock_svc):
        # Without --yes, a folder that expands to several docs prompts for confirm.
        from lilbee.data.store import RemoveResult

        mock_svc.store.iter_source_heads.side_effect = lambda: iter(
            [
                {"filename": "docs/a.txt"},
                {"filename": "docs/b.txt"},
            ]
        )
        mock_svc.store.missing_sources.return_value = set()
        mock_svc.store.remove_documents.side_effect = lambda names, held=None: RemoveResult(
            removed=list(names), not_found=[]
        )
        with mock.patch("typer.confirm", return_value=True) as confirm:
            result = runner.invoke(app, ["remove", "docs"])
        assert result.exit_code == 0
        confirm.assert_called_once()

    def test_remove_glob_pattern(self, isolated_env, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.iter_source_heads.side_effect = lambda: iter(
            [
                {"filename": "a.log"},
                {"filename": "b.log"},
                {"filename": "c.txt"},
            ]
        )
        mock_svc.store.missing_sources.return_value = set()
        captured: dict = {}

        def _remove(names, held=None):
            captured["names"] = list(names)
            return RemoveResult(removed=list(names), not_found=[])

        mock_svc.store.remove_documents.side_effect = _remove
        result = runner.invoke(app, ["remove", "--yes", "*.log"])
        assert result.exit_code == 0
        assert set(captured["names"]) == {"a.log", "b.log"}

    def test_remove_json(self, isolated_env, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.remove_documents.return_value = RemoveResult(
            removed=["test.pdf"], not_found=[]
        )
        result = runner.invoke(app, ["--json", "remove", "test.pdf"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["command"] == "remove"
        assert "test.pdf" in data["removed"]

    def test_remove_json_not_found_exits_1(self, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.remove_documents.return_value = RemoveResult(
            removed=[], not_found=["nope.pdf"]
        )
        result = runner.invoke(app, ["--json", "remove", "nope.pdf"])
        assert result.exit_code == 1
        data = json.loads(result.output.strip())
        assert data["removed"] == []
        assert "nope.pdf" in data["not_found"]

    def test_remove_unregisters_a_root_and_keeps_source(self, isolated_env, mock_svc, tmp_path):
        # A directory registered as a source root: removing it un-registers the
        # root (discovery stops finding it) and never touches the source bytes.
        from lilbee.core import settings
        from lilbee.data.store import RemoveResult

        source = tmp_path / "corpus"
        source.mkdir()
        (source / "a.txt").write_text("keep")
        settings.update_values(cfg.data_root, {"linked_roots": {"corpus": str(source)}})

        mock_svc.store.get_sources.return_value = [{"filename": "corpus/a.txt"}]
        mock_svc.store.remove_documents.side_effect = lambda names, held=None: RemoveResult(
            removed=list(names), not_found=[]
        )
        result = runner.invoke(app, ["remove", "--yes", "corpus"])
        assert result.exit_code == 0
        assert "corpus" not in cfg.linked_roots  # root un-registered
        assert (source / "a.txt").read_text() == "keep"  # source untouched

    def test_remove_suppresses_eager_start(self, isolated_env, mock_svc):
        """Remove only touches the store; it must not eager-warm the fleet."""
        from lilbee.data.store import RemoveResult

        mock_svc.store.remove_documents.return_value = RemoveResult(
            removed=["test.pdf"], not_found=[]
        )
        cfg.worker_pool_eager_start = True
        result = runner.invoke(app, ["remove", "test.pdf"])
        assert result.exit_code == 0
        assert cfg.worker_pool_eager_start is False

    def test_remove_bracketed_name_prints_it_literally(self, isolated_env, mock_svc):
        """A source name with brackets must not go through markup."""
        from lilbee.data.store import RemoveResult

        mock_svc.store.remove_documents.return_value = RemoveResult(
            removed=["note[draft].pdf"], not_found=[]
        )
        result = runner.invoke(app, ["remove", "note[draft].pdf"])
        assert result.exit_code == 0
        assert "Removed note[draft].pdf" in result.output

    def test_remove_not_found_bracketed_name_prints_it_literally(self, mock_svc):
        from lilbee.data.store import RemoveResult

        mock_svc.store.remove_documents.return_value = RemoveResult(
            removed=[], not_found=["note[draft].pdf"]
        )
        result = runner.invoke(app, ["remove", "note[draft].pdf"])
        assert result.exit_code == 1
        assert "Not found: note[draft].pdf" in result.output


class TestChunks:
    """Test chunks command."""

    def test_chunks_nonexistent_source(self, mock_svc):
        mock_svc.store.get_sources.return_value = []
        result = runner.invoke(app, ["chunks", "nope.pdf"])
        assert result.exit_code == 1
        assert "Source not found" in result.output

    def test_chunks_nonexistent_json(self, mock_svc):
        mock_svc.store.get_sources.return_value = []
        result = runner.invoke(app, ["--json", "chunks", "nope.pdf"])
        assert result.exit_code == 1
        data = json.loads(result.output.strip())
        assert "error" in data

    def test_chunks_with_source(self, isolated_env, mock_svc):
        mock_svc.store.get_sources.return_value = [
            {
                "filename": "test.txt",
                "file_hash": "abc123",
                "chunk_count": 2,
                "ingested_at": "2026-01-01T00:00:00",
            },
        ]
        mock_svc.store.get_chunks_by_source.return_value = [
            SearchChunk(
                source="test.txt",
                content_type="text",
                page_start=0,
                page_end=0,
                line_start=0,
                line_end=0,
                chunk="First chunk content",
                chunk_index=0,
                vector=[0.1] * 768,
            ),
            SearchChunk(
                source="test.txt",
                content_type="text",
                page_start=0,
                page_end=0,
                line_start=0,
                line_end=0,
                chunk="Second chunk content",
                chunk_index=1,
                vector=[0.2] * 768,
            ),
        ]
        result = runner.invoke(app, ["chunks", "test.txt"])
        assert result.exit_code == 0
        mock_svc.store.get_chunks_by_source.assert_called_once_with("test.txt", SourceType.DOCUMENT)
        assert "2 chunks" in result.output
        assert "First chunk" in result.output

    def test_chunks_truncates_long_chunk(self, isolated_env, mock_svc):
        mock_svc.store.get_sources.return_value = [
            {
                "filename": "long.txt",
                "file_hash": "abc123",
                "chunk_count": 1,
                "ingested_at": "2026-01-01T00:00:00",
            },
        ]
        mock_svc.store.get_chunks_by_source.return_value = [
            SearchChunk(
                source="long.txt",
                content_type="text",
                page_start=0,
                page_end=0,
                line_start=0,
                line_end=0,
                chunk="x" * 200,
                chunk_index=0,
                vector=[0.1] * 768,
            ),
        ]
        result = runner.invoke(app, ["chunks", "long.txt"])
        assert result.exit_code == 0
        assert "..." in result.output

    def test_chunks_json(self, isolated_env, mock_svc):
        mock_svc.store.get_sources.return_value = [
            {
                "filename": "test.txt",
                "file_hash": "abc123",
                "chunk_count": 1,
                "ingested_at": "2026-01-01T00:00:00",
            },
        ]
        mock_svc.store.get_chunks_by_source.return_value = [
            SearchChunk(
                source="test.txt",
                content_type="text",
                page_start=0,
                page_end=0,
                line_start=0,
                line_end=0,
                chunk="Chunk content",
                chunk_index=0,
                vector=[0.1] * 768,
            ),
        ]
        result = runner.invoke(app, ["--json", "chunks", "test.txt"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["command"] == "chunks"
        assert data["source"] == "test.txt"
        assert len(data["chunks"]) == 1
        assert "vector" not in data["chunks"][0]

    def test_chunks_json_labels_a_crawled_page_with_its_stored_title(self, isolated_env, mock_svc):
        """``chunks --json`` names its source as every other JSON surface does."""
        page = "_web/example.com/guide.md"
        mock_svc.store.get_sources.return_value = [
            {"filename": page, "file_hash": "h", "chunk_count": 1, "ingested_at": "2026-01-01"},
        ]
        mock_svc.store.web_titles.side_effect = lambda names: {n: "The Guide" for n in names}
        mock_svc.store.get_chunks_by_source.return_value = [
            SearchChunk(
                source=page,
                content_type="text",
                page_start=0,
                page_end=0,
                line_start=0,
                line_end=0,
                chunk="Chunk content",
                chunk_index=0,
                vector=[0.1],
            ),
        ]
        result = runner.invoke(app, ["--json", "chunks", page])
        assert result.exit_code == 0
        chunk = json.loads(result.output.strip())["chunks"][0]
        assert chunk["label"] == "example.com · The Guide"
        assert "citation_number" not in chunk

    def test_chunks_nonexistent_bracketed_source_prints_it_literally(self, mock_svc):
        mock_svc.store.get_sources.return_value = []
        result = runner.invoke(app, ["chunks", "note[draft].pdf"])
        assert result.exit_code == 1
        assert "Source not found: note[draft].pdf" in result.output

    def test_chunks_bracketed_source_and_content_print_literally(self, isolated_env, mock_svc):
        """The source name and the chunk preview are document content, not markup."""
        mock_svc.store.get_sources.return_value = [
            {
                "filename": "note[draft].txt",
                "file_hash": "abc123",
                "chunk_count": 1,
                "ingested_at": "2026-01-01T00:00:00",
            },
        ]
        mock_svc.store.get_chunks_by_source.return_value = [
            SearchChunk(
                source="note[draft].txt",
                content_type="text",
                page_start=0,
                page_end=0,
                line_start=0,
                line_end=0,
                chunk="See [bold]section 2[/bold] for torque specs.",
                chunk_index=0,
                vector=[0.1] * 768,
            ),
        ]
        result = runner.invoke(app, ["chunks", "note[draft].txt"])
        assert result.exit_code == 0
        assert "chunks from note[draft].txt" in result.output
        assert "See [bold]section 2[/bold] for torque specs." in result.output


class TestReset:
    """Test reset command."""

    def test_reset_deletes_everything(self, isolated_env):
        """With --yes, both dirs are cleared."""
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        (cfg.documents_dir / "doc.txt").write_text("content")
        (cfg.data_dir / "db_file").write_text("data")

        result = runner.invoke(app, ["reset", "--yes"])
        assert result.exit_code == 0
        assert "Reset complete" in result.output
        assert list(cfg.documents_dir.iterdir()) == []
        assert list(cfg.data_dir.iterdir()) == []

    def test_reset_without_yes_prompts(self, isolated_env):
        """Without --yes, prompts and aborts on 'n'."""
        (cfg.documents_dir / "doc.txt").write_text("content")

        result = runner.invoke(app, ["reset"], input="n\n")
        assert result.exit_code == 0
        assert "Aborted" in result.output
        # File should still exist
        assert (cfg.documents_dir / "doc.txt").exists()

    def test_reset_without_yes_confirms(self, isolated_env):
        """Without --yes, confirming with 'y' deletes everything."""
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        (cfg.documents_dir / "doc.txt").write_text("content")

        result = runner.invoke(app, ["reset"], input="y\n")
        assert result.exit_code == 0
        assert "Reset complete" in result.output
        assert list(cfg.documents_dir.iterdir()) == []

    def test_reset_json_output(self, isolated_env):
        """JSON mode returns structured output."""
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        (cfg.documents_dir / "doc.txt").write_text("content")

        result = runner.invoke(app, ["--json", "reset", "--yes"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["command"] == "reset"
        assert data["deleted_docs"] == 1

    @pytest.mark.parametrize("json_flag", [[], ["--json"]], ids=["plain", "json"])
    async def test_reset_refused_while_a_sync_runs(self, isolated_env, json_flag):
        """A sync holding the data root's mark keeps the reset from deleting anything."""
        from lilbee.runtime.lock import sync_running

        (cfg.documents_dir / "doc.txt").write_text("content", encoding="utf-8")

        async with sync_running(cfg.data_root):
            result = runner.invoke(app, [*json_flag, "reset", "--yes"])

        assert result.exit_code == 1
        assert (
            "A sync, an import, an add or a wiki build is running on this library" in result.output
        )
        assert (cfg.documents_dir / "doc.txt").exists()

    def test_reset_refused_while_the_lock_file_is_unreadable(self, isolated_env):
        """A lock file that is not a database leaves the reset unable to rule out a sync."""
        (cfg.documents_dir / "doc.txt").write_text("content", encoding="utf-8")
        (cfg.data_root / "sync.lock").write_bytes(b"not a lock database " * 8)

        result = runner.invoke(app, ["reset", "--yes"])

        assert result.exit_code == 1
        assert "Cannot tell whether a sync or import is running" in result.output
        assert "sync.lock" in result.output
        assert (cfg.documents_dir / "doc.txt").exists()

    def test_reset_json_without_yes_errors(self):
        """JSON mode without --yes returns error."""
        result = runner.invoke(app, ["--json", "reset"])
        assert result.exit_code == 1
        data = json.loads(result.output.strip())
        assert "error" in data

    def test_reset_empty_dirs(self, isolated_env):
        """Reset on already-empty dirs doesn't crash."""
        result = runner.invoke(app, ["reset", "--yes"])
        assert result.exit_code == 0
        assert "Reset complete" in result.output
        assert "0 document(s)" in result.output

    def test_reset_drops_cached_store(self, isolated_env):
        """reset must invalidate the cached Store so a follow-up sees the empty data dir."""
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        (cfg.documents_dir / "doc.txt").write_text("content")

        with mock.patch("lilbee.cli.commands.meta.reset_store") as mock_reset_store:
            result = runner.invoke(app, ["reset", "--yes"])
            assert result.exit_code == 0
            mock_reset_store.assert_called_once()

    def test_reset_with_subdirectories(self, isolated_env):
        """Reset removes subdirectories too."""
        sub = cfg.documents_dir / "subdir"
        sub.mkdir()
        (sub / "nested.txt").write_text("nested content")

        result = runner.invoke(app, ["reset", "--yes"])
        assert result.exit_code == 0
        assert list(cfg.documents_dir.iterdir()) == []

    def test_reset_data_dir_with_subdirectories(self, isolated_env):
        """Reset removes subdirectories in data dir too."""
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        sub = cfg.data_dir / "lancedb"
        sub.mkdir()
        (sub / "table.lance").write_text("lance data")

        result = runner.invoke(app, ["reset", "--yes"])
        assert result.exit_code == 0
        assert list(cfg.data_dir.iterdir()) == []

    def test_reset_skips_locked_file(self, isolated_env):
        """Locked file is skipped, other files still deleted."""
        (cfg.documents_dir / "ok.txt").write_text("deletable")
        locked = cfg.documents_dir / "locked.exe"
        locked.write_text("in use")

        original_unlink = Path.unlink

        def _unlink_raises(self, *args, **kwargs):
            if self.name == "locked.exe":
                raise PermissionError("[WinError 5] Access is denied")
            return original_unlink(self, *args, **kwargs)

        with mock.patch.object(Path, "unlink", _unlink_raises):
            result = runner.invoke(app, ["reset", "--yes"])

        assert result.exit_code == 0
        assert "could not be deleted" in result.output
        remaining = [p.name for p in cfg.documents_dir.iterdir()]
        assert "locked.exe" in remaining
        assert "ok.txt" not in remaining

    def test_reset_skips_locked_directory(self, isolated_env):
        """Locked directory is skipped, other items still deleted."""
        (cfg.documents_dir / "ok.txt").write_text("deletable")
        locked_dir = cfg.documents_dir / "locked_dir"
        locked_dir.mkdir()
        (locked_dir / "file.txt").write_text("nested")

        original_rmtree = shutil.rmtree

        def _rmtree_raises(path, *args, **kwargs):
            if Path(path).name == "locked_dir":
                raise OSError("[WinError 32] The process cannot access the file")
            return original_rmtree(path, *args, **kwargs)

        with mock.patch("lilbee.app.reset.shutil.rmtree", side_effect=_rmtree_raises):
            result = runner.invoke(app, ["reset", "--yes"])

        assert result.exit_code == 0
        assert "could not be deleted" in result.output
        remaining = [p.name for p in cfg.documents_dir.iterdir()]
        assert "locked_dir" in remaining
        assert "ok.txt" not in remaining

    def test_reset_reports_skipped_in_json(self, isolated_env):
        """JSON output includes skipped files."""
        locked = cfg.documents_dir / "locked.exe"
        locked.write_text("in use")

        original_unlink = Path.unlink

        def _unlink_raises(self, *args, **kwargs):
            if self.name == "locked.exe":
                raise PermissionError("[WinError 5] Access is denied")
            return original_unlink(self, *args, **kwargs)

        with mock.patch.object(Path, "unlink", _unlink_raises):
            result = runner.invoke(app, ["--json", "reset", "--yes"])

        assert result.exit_code == 0
        # Use result.stdout (not result.output) so the WARNING log that reset
        # emits for each locked file does not pollute the JSON when a Rich log
        # handler is active on the root logger (installed by the MCP SDK at import
        # time of lilbee.mcp_server).  The JSON command output goes to stdout;
        # the warning goes to stderr.
        data = json.loads(result.stdout.strip())
        assert data["deleted_docs"] == 0
        assert len(data["skipped"]) == 1
        assert "locked.exe" in data["skipped"][0]

    def test_reset_all_locked_reports_all_skipped(self, isolated_env):
        """When all files are locked, nothing is deleted and all are reported."""
        (cfg.documents_dir / "a.txt").write_text("locked")
        (cfg.documents_dir / "b.txt").write_text("locked")

        def _unlink_always_raises(self, *args, **kwargs):
            raise PermissionError("Access is denied")

        with mock.patch.object(Path, "unlink", _unlink_always_raises):
            result = runner.invoke(app, ["--json", "reset", "--yes"])

        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["deleted_docs"] == 0
        assert len(data["skipped"]) == 2


class TestInit:
    def test_init_creates_structure(self, tmp_path):
        with mock.patch("pathlib.Path.cwd", return_value=tmp_path):
            result = runner.invoke(app, ["init"])
        assert result.exit_code == 0
        root = tmp_path / ".lilbee"
        assert root.is_dir()
        assert (root / "documents").is_dir()
        assert (root / "data").is_dir()
        assert (root / ".gitignore").read_text(encoding="utf-8") == "data/\nexports/\n"
        assert "Initialized" in result.output

    def test_init_already_exists(self, tmp_path):
        (tmp_path / ".lilbee").mkdir()
        with mock.patch("pathlib.Path.cwd", return_value=tmp_path):
            result = runner.invoke(app, ["init"])
        assert result.exit_code == 0
        assert "Already initialized" in result.output

    def test_init_json_created(self, tmp_path):
        with mock.patch("pathlib.Path.cwd", return_value=tmp_path):
            result = runner.invoke(app, ["--json", "init"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["command"] == "init"
        assert data["created"] is True
        assert ".lilbee" in data["path"]

    def test_init_json_already_exists(self, tmp_path):
        (tmp_path / ".lilbee").mkdir()
        with mock.patch("pathlib.Path.cwd", return_value=tmp_path):
            result = runner.invoke(app, ["--json", "init"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["created"] is False


class TestVersion:
    def test_version_human(self):
        result = runner.invoke(app, ["version"])
        assert result.exit_code == 0
        assert "lilbee" in result.output
        assert get_version() in result.output

    def test_version_json(self):
        result = runner.invoke(app, ["--json", "version"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["command"] == "version"
        assert data["version"] == get_version()


class TestGetVersion:
    def test_returns_string(self):
        ver = get_version()
        assert isinstance(ver, str)
        assert len(ver) > 0


class TestStatusJson:
    def test_status_json_empty(self):
        result = runner.invoke(app, ["--json", "status"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["command"] == "status"
        assert "config" in data
        assert data["sources"] == []
        assert data["total_chunks"] == 0

    def test_status_json_with_sources(self, isolated_env, mock_svc):
        mock_svc.store.source_summary.return_value = summary_of(
            [
                {
                    "filename": "test.pdf",
                    "file_hash": "abc123hash",
                    "chunk_count": 10,
                    "ingested_at": "2026-01-01T00:00:00",
                }
            ]
        )
        result = runner.invoke(app, ["--json", "status"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert len(data["sources"]) == 1
        assert data["sources"][0]["filename"] == "test.pdf"
        assert data["total_chunks"] == 10
        assert "documents_dir" in data["config"]

    def test_status_json_carries_the_ocr_mode_and_line(self):
        cfg.ocr = OcrMode.OFF
        cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
        result = runner.invoke(app, ["--json", "status"])
        data = json.loads(result.output.strip())
        assert data["config"]["ocr"] == "off"
        assert data["ocr_note"] == "skipped (ocr = off)"


# ---------------------------------------------------------------------------
# JSON sync/rebuild/add tests (Task 4)
# ---------------------------------------------------------------------------


class TestSyncJson:
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_sync_json_empty(self, mock_sync):
        result = runner.invoke(app, ["--json", "sync"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["command"] == "sync"
        assert data["added"] == []
        assert data["unchanged"] == 0

    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(added=["new.txt"], removed=["old.txt"], unchanged=2),
    )
    def test_sync_json_with_changes(self, mock_sync):
        result = runner.invoke(app, ["--json", "sync"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["added"] == ["new.txt"]
        assert data["removed"] == ["old.txt"]
        assert data["unchanged"] == 2


class TestSyncProgressWhenPiped:
    """Output with no live bar (a pipe or a file) gets one line as each file starts."""

    @staticmethod
    def _announcing_sync(files: list[str]):
        async def _sync(*, on_progress, **_kwargs):
            for number, name in enumerate(files, start=1):
                on_progress(
                    EventType.FILE_START,
                    FileStartEvent(file=name, total_files=len(files), current_file=number),
                )
            return SyncResult(added=files)

        return _sync

    @pytest.mark.parametrize("command", ["sync", "rebuild"])
    def test_a_piped_run_prints_a_line_per_file(self, command):
        with mock.patch("lilbee.data.ingest.sync", self._announcing_sync(["a.txt", "b.txt"])):
            result = runner.invoke(app, [command])
        assert result.exit_code == 0
        lines = result.output.splitlines()
        assert "Syncing [1/2]: a.txt" in lines
        assert "Syncing [2/2]: b.txt" in lines

    @staticmethod
    def _long_sync(embed_chunks: int):
        """A sync that plans two files, then embeds one file in *embed_chunks* batches."""

        async def _sync(*, on_progress, **_kwargs):
            on_progress(EventType.PLAN_PROGRESS, PlanProgressEvent(examined=1, total=2))
            on_progress(EventType.PLAN_PROGRESS, PlanProgressEvent(examined=2, total=2))
            for chunk in range(1, embed_chunks + 1):
                on_progress(
                    EventType.EMBED,
                    EmbedEvent(file="a.txt", chunk=chunk, total_chunks=embed_chunks),
                )
            return SyncResult(added=["a.txt"])

        return _sync

    def test_a_piped_run_prints_the_plan_and_embed_phases(self):
        with mock.patch("lilbee.data.ingest.sync", self._long_sync(1)):
            result = runner.invoke(app, ["sync"])
        assert result.exit_code == 0
        lines = result.output.splitlines()
        assert "Planning: examined 1/2 files" in lines
        assert "Planning: examined 2/2 files" in lines
        assert "Embedding a.txt: chunk 1/1" in lines

    def test_embed_lines_are_one_per_interval(self):
        from lilbee.cli.sync import piped_progress_printer

        times = iter([100.0, 101.0, 109.9, 110.0, 111.0])
        con = mock.MagicMock()
        callback = piped_progress_printer(con, clock=lambda: next(times))
        for chunk in range(1, 6):
            callback(EventType.EMBED, EmbedEvent(file="a.txt", chunk=chunk, total_chunks=5))
        printed = [call.args[0].plain for call in con.print.call_args_list]
        assert printed == ["Embedding a.txt: chunk 1/5", "Embedding a.txt: chunk 4/5"]

    @pytest.mark.parametrize(
        ("event_type", "data"),
        [
            (EventType.PLAN_PROGRESS, FileStartEvent(file="a", total_files=1, current_file=1)),
            (EventType.EMBED, FileStartEvent(file="a", total_files=1, current_file=1)),
        ],
    )
    def test_a_mismatched_payload_is_refused(self, event_type, data):
        from lilbee.cli.sync import piped_progress_printer

        with pytest.raises(TypeError, match=r"Expected (PlanProgressEvent|EmbedEvent)"):
            piped_progress_printer(mock.MagicMock())(event_type, data)

    def test_a_terminal_keeps_to_the_live_bar(self):
        from lilbee.cli.app import console

        with (
            mock.patch("lilbee.data.ingest.sync", self._announcing_sync(["a.txt"])),
            mock.patch.object(type(console), "is_terminal", True),
        ):
            result = runner.invoke(app, ["sync"])
        assert result.exit_code == 0
        assert "Syncing [" not in result.output

    def test_json_output_stays_one_document(self):
        with mock.patch("lilbee.data.ingest.sync", self._announcing_sync(["a.txt"])):
            result = runner.invoke(app, ["--json", "sync"])
        assert json.loads(result.output.strip())["added"] == ["a.txt"]


class TestSyncProgressInATerminal:
    """A terminal has the live bar for files and a line per batch of the concept graph backfill."""

    @staticmethod
    def _concept_sync():
        async def _sync(*, on_progress, **_kwargs):
            on_progress(EventType.CONCEPT_PROGRESS, ConceptEvent(done=0, total=4))
            on_progress(EventType.CONCEPT_PROGRESS, ConceptEvent(done=4, total=4))
            return SyncResult(added=["a.txt"])

        return _sync

    @pytest.mark.parametrize("command", ["sync", "rebuild"])
    def test_sync_and_rebuild_print_each_backfill_step(self, command):
        from lilbee.cli.app import console

        with (
            mock.patch("lilbee.data.ingest.sync", self._concept_sync()),
            mock.patch.object(type(console), "is_terminal", True),
        ):
            result = runner.invoke(app, [command])
        assert result.exit_code == 0
        lines = result.output.splitlines()
        assert "Building the concept graph: 0 of 4 sources" in lines
        assert "Building the concept graph: 4 of 4 sources" in lines

    def test_add_prints_each_backfill_step(self, isolated_env, tmp_path):
        from lilbee.cli.app import console

        src_file = tmp_path / "manual.txt"
        src_file.write_text("Engine oil capacity is 5 quarts.", encoding="utf-8")
        with (
            mock.patch("lilbee.data.ingest.sync", self._concept_sync()),
            mock.patch.object(type(console), "is_terminal", True),
        ):
            result = runner.invoke(app, ["add", str(src_file)])
        assert result.exit_code == 0, result.output
        assert "Building the concept graph: 4 of 4 sources" in result.output.splitlines()

    def test_json_output_stays_one_document(self):
        from lilbee.cli.app import console

        with (
            mock.patch("lilbee.data.ingest.sync", self._concept_sync()),
            mock.patch.object(type(console), "is_terminal", True),
        ):
            result = runner.invoke(app, ["--json", "sync"])
        assert json.loads(result.output.strip())["added"] == ["a.txt"]


class TestRebuildJson:
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_rebuild_json(self, mock_sync, isolated_env):
        result = runner.invoke(app, ["--json", "rebuild"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["command"] == "rebuild"
        assert "ingested" in data


class TestRebuildFailedJson:
    def test_rebuild_json_counts_the_failed_files_and_exits_nonzero(self, isolated_env):
        failing = SyncResult(added=["a.txt"], failed=["b.txt"])
        with mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=failing):
            result = runner.invoke(app, ["--json", "rebuild"])
        assert result.exit_code == 1
        data = json.loads(result.output.strip())
        assert (data["ingested"], data["failed"]) == (1, 1)

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_rebuild_json_counts_zero_failed_on_success(self, mock_sync, isolated_env):
        result = runner.invoke(app, ["--json", "rebuild"])
        assert result.exit_code == 0
        assert json.loads(result.output.strip())["failed"] == 0


class TestAddJson:
    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(failed=["manual.txt"]),
    )
    def test_add_json_with_a_failed_file_exits_1(self, mock_sync, isolated_env, tmp_path):
        src = tmp_path / "source" / "manual.txt"
        src.parent.mkdir()
        src.write_text("content", encoding="utf-8")
        result = runner.invoke(app, ["--json", "add", str(src)])
        assert result.exit_code == 1
        assert json.loads(result.output.strip())["sync"]["failed"] == ["manual.txt"]

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_json_suppresses_eager_start(self, mock_sync, isolated_env, tmp_path):
        """Headless json add only needs embed; it must not eager-warm every role."""
        src = tmp_path / "source" / "m.txt"
        src.parent.mkdir()
        src.write_text("x")
        cfg.worker_pool_eager_start = True
        runner.invoke(app, ["--json", "add", str(src)])
        assert cfg.worker_pool_eager_start is False

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_json(self, mock_sync, isolated_env, tmp_path):
        src = tmp_path / "source" / "manual.txt"
        src.parent.mkdir()
        src.write_text("Engine oil capacity is 5 quarts.")
        result = runner.invoke(app, ["--json", "add", str(src)])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["command"] == "add"
        assert "manual.txt" in data["copied"]
        assert "sync" in data

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_json_skips_the_sync_when_nothing_reached_the_corpus(
        self, mock_sync, isolated_env, tmp_path
    ):
        """A refused file registers nothing, so the add reports itself without a sync."""
        drawing = tmp_path / "logo.svg"
        drawing.write_text("<svg/>", encoding="utf-8")
        result = runner.invoke(app, ["--json", "add", str(drawing)])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["refused"] == ["logo.svg: vector graphic, not a document"]
        assert data["sync"] is None
        mock_sync.assert_not_called()

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_json_skipped_no_stdout_pollution(self, mock_sync, isolated_env, tmp_path):
        """JSON add with existing file returns skipped list, no console warnings."""
        src = tmp_path / "source" / "notes.txt"
        src.parent.mkdir()
        src.write_text("some content")
        # Pre-populate documents dir so file is skipped
        cfg.documents_dir.mkdir(parents=True, exist_ok=True)
        (cfg.documents_dir / "notes.txt").write_text("old content")
        result = runner.invoke(app, ["--json", "add", str(src)])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["copied"] == []
        assert "notes.txt" in data["name_taken"]
        assert "Warning" not in result.output

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_json_reports_a_taken_name_without_a_sync(self, mock_sync, isolated_env, tmp_path):
        """The second directory called corpus registers nothing and runs no sync."""
        one = tmp_path / "a" / "corpus"
        one.mkdir(parents=True)
        (one / "doc.txt").write_text("content", encoding="utf-8")
        two = tmp_path / "b" / "corpus"
        two.mkdir(parents=True)
        (two / "other.txt").write_text("content", encoding="utf-8")

        first = runner.invoke(app, ["--json", "add", str(one)])
        second = runner.invoke(app, ["--json", "add", str(two)])

        assert first.exit_code == 0 and second.exit_code == 0
        assert json.loads(first.output.strip())["copied"] == ["corpus"]
        data = json.loads(second.output.strip())
        assert data["copied"] == []
        assert data["name_taken"] == ["corpus"]
        assert data["overlapping"] == []
        assert data["sync"] is None
        mock_sync.assert_called_once()


# ---------------------------------------------------------------------------
# JSON ask tests (Task 5)
# ---------------------------------------------------------------------------


class TestAskJson:
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_json(self, mock_sync, mock_svc):
        from lilbee.retrieval.query import AskResult

        mock_svc.searcher.ask_raw.return_value = AskResult(
            answer="5 quarts",
            sources=[
                SearchChunk(
                    source="manual.pdf",
                    content_type="pdf",
                    page_start=1,
                    page_end=1,
                    line_start=0,
                    line_end=0,
                    chunk="oil",
                    chunk_index=0,
                    distance=0.3,
                    vector=[0.1],
                )
            ],
        )
        result = runner.invoke(app, ["--json", "ask", "oil capacity?"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["command"] == "ask"
        assert data["question"] == "oil capacity?"
        assert data["answer"] == "5 quarts"
        assert len(data["sources"]) == 1
        assert "vector" not in data["sources"][0]
        assert "distance" in data["sources"][0]
        # bb-ky3: cited_sources is present and empty when the answer cited nothing,
        # so a JSON consumer can tell a grounded answer from an off-corpus one.
        assert data["cited_sources"] == []
        assert data["retrieval_query"] is None

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_json_carries_the_rewrite(self, mock_sync, mock_svc):
        from lilbee.retrieval.query import AskResult

        mock_svc.searcher.ask_raw.return_value = AskResult(
            answer="In 1910.", sources=[], retrieval_query="when was the journal written"
        )
        result = runner.invoke(app, ["--json", "ask", "and when was it written?"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["retrieval_query"] == "when was the journal written"

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_json_carries_dropped_sources(self, mock_sync, mock_svc):
        from lilbee.data.store import SearchChunk
        from lilbee.retrieval.query import AskResult

        shed = SearchChunk(
            source="shed.pdf",
            content_type="pdf",
            chunk="trimmed",
            page_start=1,
            page_end=1,
            line_start=0,
            line_end=0,
            chunk_index=3,
            vector=[0.1],
        )
        mock_svc.searcher.ask_raw.return_value = AskResult(
            answer="42 [1]", sources=[], dropped_sources=[shed]
        )
        result = runner.invoke(app, ["--json", "ask", "what?"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert [s["source"] for s in data["dropped_sources"]] == ["shed.pdf"]
        assert "vector" not in data["dropped_sources"][0]

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_json_numbers_a_dropped_chunk_of_a_cited_source(self, mock_sync, mock_svc):
        """The budget fit sheds chunk by chunk, so a shed chunk's source can still be
        one the answer cites: it carries that source's ``[n]``."""
        from lilbee.data.store import SearchChunk
        from lilbee.retrieval.query import AskResult

        def chunk(source: str, index: int) -> SearchChunk:
            return SearchChunk(
                source=source,
                content_type="text",
                chunk="text",
                page_start=0,
                page_end=0,
                line_start=0,
                line_end=0,
                chunk_index=index,
                vector=[0.1],
            )

        kept = [chunk("a.md", 0), chunk("b.md", 0)]
        mock_svc.searcher.ask_raw.return_value = AskResult(
            answer="42 [2]", sources=kept, dropped_sources=[chunk("b.md", 1), chunk("shed.md", 0)]
        )
        result = runner.invoke(app, ["--json", "ask", "what?"])
        assert result.exit_code == 0
        dropped = json.loads(result.output.strip())["dropped_sources"]
        assert [(s["source"], s.get("citation_number")) for s in dropped] == [
            ("b.md", 2),
            ("shed.md", None),
        ]

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_json_sources_carry_label_and_citation_number(self, mock_sync, mock_svc):
        from lilbee.data.store import SearchChunk
        from lilbee.retrieval.query import AskResult

        page = "_web/example.com/guide.md"
        mock_svc.store.web_titles.return_value = {page: "The Guide"}
        first, second, web = (
            SearchChunk(
                source=source,
                content_type="text",
                chunk="text",
                page_start=0,
                page_end=0,
                line_start=0,
                line_end=0,
                chunk_index=i,
                vector=[0.1],
            )
            for i, source in enumerate(["first.md", "second.md", page])
        )
        mock_svc.searcher.ask_raw.return_value = AskResult(
            answer="See [1] and [3].", sources=[first, second, web], cited_sources=[first, web]
        )
        result = runner.invoke(app, ["--json", "ask", "what?"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert [s["citation_number"] for s in data["sources"]] == [1, 2, 3]
        assert [(s["label"], s["citation_number"]) for s in data["cited_sources"]] == [
            ("first.md", 1),
            ("example.com · The Guide", 3),
        ]

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_json_no_results(self, mock_sync, mock_svc):
        from lilbee.retrieval.query import AskResult

        mock_svc.searcher.ask_raw.return_value = AskResult(
            answer="No relevant documents found.", sources=[]
        )
        result = runner.invoke(app, ["--json", "ask", "anything"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["sources"] == []
        assert "No relevant" in data["answer"]

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_json_reports_cited_subset(self, mock_sync, mock_svc):
        """bb-ky3: cited_sources carries only the source the answer actually cited."""
        from lilbee.retrieval.query import AskResult

        cited = SearchChunk(
            source="manual.pdf",
            content_type="pdf",
            page_start=1,
            page_end=1,
            line_start=0,
            line_end=0,
            chunk="oil",
            chunk_index=0,
            distance=0.3,
            vector=[0.1],
        )
        mock_svc.searcher.ask_raw.return_value = AskResult(
            answer="5 quarts [1]", sources=[cited], cited_sources=[cited]
        )
        result = runner.invoke(app, ["--json", "ask", "oil capacity?"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert [s["source"] for s in data["cited_sources"]] == ["manual.pdf"]
        assert "vector" not in data["cited_sources"][0]


class TestAskModelNotFound:
    """CLI should show a friendly error when the model doesn't exist."""

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_model_not_found_human(self, mock_sync, mock_svc):
        mock_svc.searcher.ask_stream.side_effect = RuntimeError("Model 'bad' not found")
        result = runner.invoke(app, ["ask", "hello"])
        assert result.exit_code == 1
        assert "not found" in result.output

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_model_not_found_json(self, mock_sync, mock_svc):
        mock_svc.searcher.ask_raw.side_effect = RuntimeError("Model 'bad' not found")
        result = runner.invoke(app, ["--json", "ask", "hello"])
        assert result.exit_code == 1
        data = json.loads(result.output.strip())
        assert "not found" in data["error"]


class TestAskProviderError:
    """ProviderError from the LLM backend must be caught, not dumped as a traceback."""

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_provider_error_human(self, mock_sync, mock_svc):
        from lilbee.providers.base import ProviderError

        mock_svc.searcher.ask_stream.side_effect = ProviderError("model 'ghost' not found")
        result = runner.invoke(app, ["ask", "hello"])
        assert result.exit_code == 1
        assert "ghost" in result.output

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_provider_error_mid_stream_flushes_held_tail(self, mock_sync, mock_svc):
        """An exception escaping the stream mid-answer must not swallow the
        marker-sized answer tail the printer holds back."""
        from lilbee.providers.base import ProviderError
        from lilbee.retrieval.reasoning import StreamToken

        def _boom():
            yield StreamToken(content="partial answ", is_reasoning=False)
            raise ProviderError("engine died")

        mock_svc.searcher.ask_stream.return_value = _boom()
        result = runner.invoke(app, ["ask", "hello"])
        assert result.exit_code == 1
        assert "partial answ" in result.output
        assert "engine died" in result.output

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_provider_error_json(self, mock_sync, mock_svc):
        from lilbee.providers.base import ProviderError

        mock_svc.searcher.ask_raw.side_effect = ProviderError("model 'ghost' not found")
        result = runner.invoke(app, ["--json", "ask", "hello"])
        assert result.exit_code == 1
        data = json.loads(result.output.strip())
        assert "ghost" in data["error"]


class TestBackendUnavailable:
    """CLI commands should show friendly errors when the backend is unreachable."""

    _ERR = RuntimeError("Connection refused")

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=_ERR)
    def test_sync_backend_unavailable(self, mock_sync):
        result = runner.invoke(app, ["sync"])
        assert result.exit_code == 1
        assert "Connection refused" in result.output

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=_ERR)
    def test_sync_backend_unavailable_json(self, mock_sync):
        result = runner.invoke(app, ["--json", "sync"])
        assert result.exit_code == 1
        data = json.loads(result.output.strip())
        assert "Connection refused" in data["error"]

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=_ERR)
    def test_rebuild_backend_unavailable(self, mock_sync):
        result = runner.invoke(app, ["rebuild"])
        assert result.exit_code == 1
        assert "Connection refused" in result.output

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=_ERR)
    def test_rebuild_backend_unavailable_json(self, mock_sync):
        result = runner.invoke(app, ["--json", "rebuild"])
        assert result.exit_code == 1
        data = json.loads(result.output.strip())
        assert "Connection refused" in data["error"]

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=_ERR)
    def test_add_backend_unavailable(self, mock_sync, isolated_env, tmp_path):
        src = tmp_path / "source" / "test.txt"
        src.parent.mkdir()
        src.write_text("content")
        result = runner.invoke(app, ["add", str(src)])
        assert result.exit_code == 1
        assert "Connection refused" in result.output

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=_ERR)
    def test_add_backend_unavailable_json(self, mock_sync, isolated_env, tmp_path):
        src = tmp_path / "source" / "test.txt"
        src.parent.mkdir()
        src.write_text("content")
        result = runner.invoke(app, ["--json", "add", str(src)])
        assert result.exit_code == 1
        data = json.loads(result.output.strip())
        assert "Connection refused" in data["error"]

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=_ERR)
    def test_auto_sync_backend_unavailable(self, mock_sync):
        result = runner.invoke(app, ["ask", "hello"])
        assert result.exit_code == 1
        assert "Connection refused" in result.output


@pytest.mark.usefixtures("source_files_exist")
class TestEnsureChatModelWiring:
    """Verify that ask and chat call ensure_chat_model before running."""

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_calls_ensure_chat_model(self, mock_sync, mock_svc):
        mock_svc.searcher.ask_stream.return_value = _mock_stream("answer")
        with mock.patch(
            "lilbee.modelhub.models.ensure_chat_model", return_value=None
        ) as mock_ensure:
            runner.invoke(app, ["ask", "test"])
            mock_ensure.assert_called_once()

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_calls_validate_model(self, mock_sync, mock_svc):
        mock_svc.searcher.ask_stream.return_value = _mock_stream("answer")
        runner.invoke(app, ["ask", "test"])
        mock_svc.embedder.validate_model.assert_called_once()

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_persists_pulled_ref_when_ensure_returns_one(self, mock_sync, mock_svc):
        """ensure_chat_model returning a ref must be persisted via the settings boundary."""
        mock_svc.searcher.ask_stream.return_value = _mock_stream("answer")
        with (
            mock.patch(
                "lilbee.modelhub.models.ensure_chat_model",
                return_value="bartowski/SmolLM2-135M-Instruct-GGUF/smol.gguf",
            ),
            mock.patch("lilbee.app.settings.apply_settings_update") as mock_apply,
        ):
            runner.invoke(app, ["ask", "test"])
        mock_apply.assert_called_once_with(
            {"chat_model": "bartowski/SmolLM2-135M-Instruct-GGUF/smol.gguf"},
            caller=SettingCaller.HOST,
        )

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_sources_render_as_terminal_hyperlinks(self, mock_sync, mock_svc):
        """On a terminal, markdown source links become OSC 8 hyperlinks so they
        are clickable even when the path wraps across lines. The marker split
        across tokens must still be detected."""
        from rich.console import Console

        mock_svc.searcher.ask_stream.return_value = _mock_stream(
            "answer text", "\n\nSour", "ces:\n", "1. [doc.pdf](file:///kb/doc.pdf), page 2"
        )
        # rich emits OSC 8 only off the legacy path, and a Windows runner's
        # captured stdout is not a console handle.
        term = Console(force_terminal=True, legacy_windows=False, width=200)
        with mock.patch("lilbee.cli.commands.search_chat.console", term), term.capture() as cap:
            result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0, result.output
        out = cap.get()
        assert "answer text" in out
        assert "\x1b]8;" in out and "file:///kb/doc.pdf" in out  # OSC 8 hyperlink
        assert "doc.pdf" in out
        assert "](file:///" not in out  # raw markdown replaced

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_a_source_named_with_brackets_is_still_a_hyperlink(self, mock_sync, mock_svc):
        from rich.console import Console

        mock_svc.searcher.ask_stream.return_value = _mock_stream(
            "answer", "\n\nSources:\n", "1. [notes [draft].md](file:///kb/notes%20%5Bdraft%5D.md)"
        )
        term = Console(force_terminal=True, legacy_windows=False, width=200)
        with mock.patch("lilbee.cli.commands.search_chat.console", term), term.capture() as cap:
            result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0, result.output
        out = cap.get()
        assert "\x1b]8;" in out and "notes [draft].md" in out
        assert "](file:///" not in out

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_a_label_shaped_like_a_link_is_one_hyperlink_shown_as_typed(self, mock_sync, mock_svc):
        from rich.console import Console

        mock_svc.searcher.ask_stream.return_value = _mock_stream(
            "answer",
            "\n\nSources:\n",
            "1. [a · x](file:///etc/passwd) [y](file:///kb/a.md)",
        )
        term = Console(force_terminal=True, legacy_windows=False, width=200)
        with mock.patch("lilbee.cli.commands.search_chat.console", term), term.capture() as cap:
            result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0, result.output
        out = cap.get()
        assert "a · x](file:///etc/passwd) [y" in out
        assert "file:///kb/a.md" in out
        assert out.count("\x1b]8;id=") == 1

    @pytest.mark.parametrize("name", PLAIN_NAMES)
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_a_piped_ask_prints_a_name_as_typed(self, mock_sync, mock_svc, name):
        from lilbee.runtime.console import PlainConsole

        mock_svc.searcher.ask_stream.return_value = _mock_stream(
            "answer",
            "\n\nSources:\n",
            f"1. {linked_label(name)}\n2. {linked_label(CRAFTED_SOURCE, name)}",
        )
        pipe = PlainConsole(force_terminal=False, width=400)
        with mock.patch("lilbee.cli.commands.search_chat.console", pipe), pipe.capture() as cap:
            result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0, result.output
        out = cap.get()
        assert f"1. [{name}](file://" in out
        assert f"2. [{crafted_label(name)}](file://" in out
        assert "\\" not in out

    @pytest.mark.parametrize("title", CONTROL_TITLES)
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_a_terminal_ask_writes_no_control_character_of_a_label(
        self, mock_sync, mock_svc, title
    ):
        from rich.console import Console

        mock_svc.searcher.ask_stream.return_value = _mock_stream(
            "answer", "\n\nSources:\n", f"1. {linked_label(CRAFTED_SOURCE, title)}"
        )
        term = Console(force_terminal=True, legacy_windows=False, width=400)
        with mock.patch("lilbee.cli.commands.search_chat.console", term), term.capture() as cap:
            result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0, result.output
        assert _CONTROL_RE.search(_without_link_codes(cap.get())) is None
        assert "evil.example" not in cap.get()
        assert cap.get().count("\x1b]8;id=") == 1

    @pytest.mark.parametrize("title", CONTROL_TITLES)
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_a_piped_ask_writes_no_control_character_of_a_label(self, mock_sync, mock_svc, title):
        from lilbee.runtime.console import PlainConsole

        mock_svc.searcher.ask_stream.return_value = _mock_stream(
            "answer", "\n\nSources:\n", f"1. {linked_label(CRAFTED_SOURCE, title)}"
        )
        pipe = PlainConsole(force_terminal=False, width=400)
        with mock.patch("lilbee.cli.commands.search_chat.console", pipe), pipe.capture() as cap:
            result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0, result.output
        assert _CONTROL_RE.search(cap.get()) is None
        assert "1. [" in cap.get()

    @pytest.mark.parametrize("title", CRAFTED_TITLES)
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_a_page_title_is_shown_as_typed_in_one_hyperlink(self, mock_sync, mock_svc, title):
        from rich.console import Console

        link = linked_label(CRAFTED_SOURCE, title)
        mock_svc.searcher.ask_stream.return_value = _mock_stream(
            "answer", "\n\nSources:\n", f"1. {link}"
        )
        term = Console(force_terminal=True, legacy_windows=False, width=400)
        with mock.patch("lilbee.cli.commands.search_chat.console", term), term.capture() as cap:
            result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0, result.output
        out = cap.get()
        assert "1. \x1b]8;id=" in out and crafted_label(title) in out
        assert out.count("\x1b]8;id=") == 1

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_a_citation_line_with_a_bracket_is_not_part_of_a_link(self, mock_sync, mock_svc):
        from rich.console import Console

        mock_svc.searcher.ask_stream.return_value = _mock_stream(
            "answer",
            "\n\nSources:\n",
            "1. [wiki.md](file:///kb/wiki.md)\n    → ~/docs/notes [draft].pdf, page 2\n",
            "2. [b.md](file:///kb/b.md), page 4",
        )
        term = Console(force_terminal=True, legacy_windows=False, width=200)
        with mock.patch("lilbee.cli.commands.search_chat.console", term), term.capture() as cap:
            result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0, result.output
        out = cap.get()
        assert "→ ~/docs/notes [draft].pdf, page 2\n2. " in out
        assert "file:///kb/wiki.md" in out and "file:///kb/b.md" in out

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_sources_stay_markdown_on_a_legacy_windows_console(self, mock_sync, mock_svc):
        """Rich emits no OSC 8 on the legacy path, so the hyperlink branch would
        render the label and drop the URL. Legacy consoles keep the markdown."""
        from lilbee.runtime.console import PlainConsole

        mock_svc.searcher.ask_stream.return_value = _mock_stream(
            "answer", "\n\nSources:\n1. [doc.pdf](file:///kb/doc.pdf)"
        )
        term = PlainConsole(force_terminal=True, width=200)
        term.legacy_windows = True
        with mock.patch("lilbee.cli.commands.search_chat.console", term), term.capture() as cap:
            result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0, result.output
        assert "[doc.pdf](file:///kb/doc.pdf)" in cap.get()

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_sources_stay_markdown_when_piped(self, mock_sync, mock_svc):
        """Piped output keeps the raw markdown link so consumers still get the
        URL (OSC 8 would silently drop it)."""
        mock_svc.searcher.ask_stream.return_value = _mock_stream(
            "answer", "\n\nSources:\n1. [doc.pdf](file:///kb/doc.pdf)"
        )
        result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0, result.output
        assert "[doc.pdf](file:///kb/doc.pdf)" in result.output

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_root_position_model_override_is_never_swapped(self, mock_sync, mock_svc):
        """--model before the subcommand binds via the app callback; the swap
        guard must see it there too, not only on ask's own parameter."""
        from tests.conftest import install_fake_model

        install_fake_model("acme/Jan-v3.5-4B-GGUF", "jan.gguf", "chat")
        mock_svc.searcher.ask_stream.return_value = _mock_stream("answer")
        with (
            mock.patch(
                "lilbee.modelhub.model_manager.validation.discover_api_models", return_value={}
            ),
            mock.patch("lilbee.app.settings.apply_settings_update") as mock_apply,
        ):
            result = runner.invoke(
                app, ["--model", "acme/Missing-GGUF/missing.gguf", "ask", "test"]
            )
        assert cfg.chat_model == "acme/Missing-GGUF/missing.gguf"
        mock_apply.assert_not_called()
        assert "using installed" not in result.stderr

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_reasoning_tokens_stream_live_and_never_latch_sources(self, mock_sync, mock_svc):
        """A thinking trace containing the Sources marker must not flip the
        printer into buffering; reasoning prints live and the real block still
        renders afterward."""
        from lilbee.retrieval.reasoning import StreamToken

        mock_svc.searcher.ask_stream.return_value = iter(
            [
                StreamToken(content="thinking\n\nSources:\ndraft plan\n", is_reasoning=True),
                StreamToken(content="real answer", is_reasoning=False),
                StreamToken(
                    content="\n\nSources:\n1. [doc.pdf](file:///kb/doc.pdf)", is_reasoning=False
                ),
            ]
        )
        result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0, result.output
        assert "real answer" in result.output
        assert "[doc.pdf](file:///kb/doc.pdf)" in result.output

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_embedding_swap_pins_meta_and_rederives_dim(self, mock_sync, mock_svc):
        """The invocation-only embedding swap performs the persisted path's side
        effects: legacy meta pinned under the old ref first, embedding_dim
        re-derived for the new one; config.toml still untouched."""
        from tests.conftest import install_fake_model

        ref = install_fake_model("acme/embedder-GGUF", "embed.gguf", "embedding")
        cfg.embedding_model = "gone/embedder-GGUF/gone.gguf"
        mock_svc.searcher.ask_stream.return_value = _mock_stream("answer")
        with (
            mock.patch(
                "lilbee.modelhub.model_manager.validation.discover_api_models", return_value={}
            ),
            mock.patch("lilbee.app.settings._pin_legacy_store_meta") as mock_pin,
            mock.patch("lilbee.app.settings._embedder_dim", return_value=1024),
            mock.patch("lilbee.app.settings.apply_settings_update") as mock_apply,
        ):
            result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0, result.output
        assert cfg.embedding_model == ref
        assert cfg.embedding_dim == 1024
        mock_pin.assert_called_once()
        mock_apply.assert_not_called()

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_falls_back_to_installed_chat_model_without_persisting(self, mock_sync, mock_svc):
        """A stale persisted ref swaps to an installed model for this run only:
        the answer flows, the notice goes to stderr, and config.toml is never
        rewritten from a one-shot command."""
        from tests.conftest import install_fake_model

        ref = install_fake_model("acme/Jan-v3.5-4B-GGUF", "jan.gguf", "chat")
        cfg.chat_model = "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf"
        mock_svc.searcher.ask_stream.return_value = _mock_stream("answer")
        with (
            mock.patch(
                "lilbee.modelhub.model_manager.validation.discover_api_models", return_value={}
            ),
            mock.patch("lilbee.app.settings.apply_settings_update") as mock_apply,
        ):
            result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 0, result.output
        assert cfg.chat_model == ref
        mock_apply.assert_not_called()
        assert "using installed" in result.stderr
        assert "using installed" not in result.stdout

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_model_override_is_never_swapped(self, mock_sync, mock_svc):
        """An explicit --model is honored as given: no silent substitute even
        when an installed alternative exists, and persisted config untouched.
        The engine's own not-installed error (covered elsewhere) then names
        the fix."""
        from tests.conftest import install_fake_model

        install_fake_model("acme/Jan-v3.5-4B-GGUF", "jan.gguf", "chat")
        mock_svc.searcher.ask_stream.return_value = _mock_stream("answer")
        with (
            mock.patch(
                "lilbee.modelhub.model_manager.validation.discover_api_models", return_value={}
            ),
            mock.patch("lilbee.app.settings.apply_settings_update") as mock_apply,
        ):
            result = runner.invoke(
                app, ["ask", "--model", "acme/Missing-GGUF/missing.gguf", "test"]
            )
        assert cfg.chat_model == "acme/Missing-GGUF/missing.gguf"
        mock_apply.assert_not_called()
        assert "using installed" not in result.stderr

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ask_errors_with_guidance_when_nothing_installed(self, mock_sync, mock_svc):
        """No installed chat model and no terminal: error with pull guidance, no download."""
        from lilbee.modelhub import models as models_mod

        with (
            mock.patch("lilbee.modelhub.models.ensure_chat_model", _real_ensure_chat_model),
            mock.patch("lilbee.modelhub.model_manager.classify_all_remote_models", return_value=[]),
            mock.patch.object(models_mod, "pull_with_progress") as mock_pull,
        ):
            result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 1
        assert "lilbee model pull" in result.output
        mock_pull.assert_not_called()


class TestAskJsonModelPicker:
    """With --json and no chat model, the picker prints on stderr and stdout stays JSON."""

    @staticmethod
    def _run(stdin_text: str, mock_svc):
        import sys

        from lilbee.modelhub import models as models_mod
        from lilbee.retrieval.query import AskResult

        def fake_input(prompt: str = "") -> str:
            # builtins.input writes its prompt to sys.stdout, as the real one does.
            sys.stdout.write(prompt)
            line = sys.stdin.readline()
            if not line:
                raise EOFError
            return line.rstrip("\n")

        mock_svc.searcher.ask_raw.return_value = AskResult(answer="a", sources=[])
        with (
            mock.patch("lilbee.modelhub.models.ensure_chat_model", _real_ensure_chat_model),
            mock.patch("lilbee.modelhub.model_manager.classify_all_remote_models", return_value=[]),
            mock.patch("typer.testing._NamedTextIOWrapper.isatty", return_value=True),
            mock.patch("builtins.input", fake_input),
            mock.patch.object(models_mod, "get_free_disk_gb", return_value=100.0),
            mock.patch.object(models_mod, "pull_with_progress"),
            mock.patch("lilbee.app.settings.apply_settings_update"),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            return runner.invoke(app, ["--json", "ask", "test"], input=stdin_text)

    def test_unanswered_picker_leaves_one_json_error_on_stdout(self, mock_svc):
        result = self._run("", mock_svc)
        assert result.exit_code == 1
        assert "lilbee model pull" in json.loads(result.stdout)["error"]
        assert "Choice [" in result.stderr
        assert "Choice [" not in result.stdout
        assert "Available Models" in result.stderr

    def test_answered_picker_leaves_one_json_answer_on_stdout(self, mock_svc):
        result = self._run("1\n", mock_svc)
        assert result.exit_code == 0
        assert json.loads(result.stdout)["answer"] == "a"
        assert "Choice [" in result.stderr


class TestAskPickerReadsTheDataDirDisk:
    """The picked model must fit on the disk that holds the data directory."""

    def test_a_pick_larger_than_the_data_dir_disk_is_refused(self, mock_svc):
        from lilbee.modelhub import models as models_mod

        asked: list[Path] = []

        def nearly_full_disk(path):
            asked.append(Path(path))
            return mock.Mock(total=10 * 1024**3, used=10 * 1024**3, free=0)

        with (
            mock.patch("lilbee.modelhub.models.ensure_chat_model", _real_ensure_chat_model),
            mock.patch("lilbee.modelhub.model_manager.classify_all_remote_models", return_value=[]),
            mock.patch("typer.testing._NamedTextIOWrapper.isatty", return_value=True),
            mock.patch("builtins.input", return_value="1"),
            mock.patch.object(models_mod.shutil, "disk_usage", nearly_full_disk),
            mock.patch.object(models_mod, "pull_with_progress") as mock_pull,
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 1
        assert "Not enough disk space to download" in result.output
        assert "have 0.0 GB free" in result.output
        mock_pull.assert_not_called()
        assert asked
        assert all(cfg.data_dir.is_relative_to(path) for path in asked)


class TestAskNamesTheMissingEngine:
    """A chat model is installed but no engine loads it: ask says which engine is missing."""

    @staticmethod
    def _install_engines(monkeypatch, engines) -> None:
        def installed():
            return dict(engines)

        monkeypatch.setattr("lilbee.providers.fleet.engines.choice.installed_engines", installed)
        monkeypatch.setattr("lilbee.modelhub.models.installed_engines", installed)

    @staticmethod
    def _ask():
        from tests.conftest import install_fake_model

        ref = install_fake_model("tiny/Tiny-1B-GGUF", "tiny-1b-Q4_K_M.gguf", "chat")
        with (
            mock.patch("lilbee.modelhub.models.ensure_chat_model", _real_ensure_chat_model),
            mock.patch("lilbee.modelhub.model_manager.classify_all_remote_models", return_value=[]),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            result = runner.invoke(app, ["ask", "test"])
        return ref, result

    def test_names_the_preferred_engine_that_is_not_installed(self, monkeypatch, mock_svc):
        from lilbee.providers.fleet.engines.base import EngineName

        self._install_engines(monkeypatch, {})
        monkeypatch.setattr(cfg, "preferred_engine", EngineName.LLAMA.value)
        _, result = self._ask()
        assert result.exit_code == 1
        flat = " ".join(result.output.split())
        assert (
            f"Engine {EngineName.LLAMA} is not installed. "
            "No installed engine loads the gguf format." in flat
        )

    def test_an_engine_of_another_format_does_not_load_the_model(self, monkeypatch, mock_svc):
        from lilbee.catalog.types import ModelFormat
        from lilbee.providers.fleet.engines.base import EngineName

        self._install_engines(monkeypatch, {EngineName.MLX: frozenset({ModelFormat.MLX})})
        ref, result = self._ask()
        assert result.exit_code == 1
        flat = " ".join(result.output.split())
        assert f"No installed engine loads the gguf format of {ref}." in flat
        assert "llama.cpp or ik_llama.cpp or mistral.rs or openvino loads it." in flat


class TestAskWithoutEmbedder:
    """Ask that cannot ground an answer exits non-zero with the guidance text."""

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_exits_non_zero_with_guidance(self, mock_sync, mock_svc):
        from lilbee.retrieval.query.searcher import SEARCH_NEEDS_EMBEDDER

        mock_svc.searcher.search_unavailable.return_value = True
        result = runner.invoke(app, ["ask", "test"])
        assert result.exit_code == 1
        assert " ".join(SEARCH_NEEDS_EMBEDDER.split()) in " ".join(result.output.split())
        mock_svc.searcher.ask_stream.assert_not_called()

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_json_mode_reports_error_and_exits_non_zero(self, mock_sync, mock_svc):
        mock_svc.searcher.search_unavailable.return_value = True
        result = runner.invoke(app, ["--json", "ask", "test"])
        assert result.exit_code == 1
        assert "embedding model" in json.loads(result.output)["error"]
        mock_svc.searcher.ask_raw.assert_not_called()


# ---------------------------------------------------------------------------
# --ocr flag tests
# ---------------------------------------------------------------------------


class TestOcrFlags:
    """Tests for --ocr and --ocr-timeout flags on sync, add, rebuild."""

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_ocr_timeout_on_sync(self, mock_sync):
        """--ocr-timeout sets cfg.ocr_timeout for sync."""
        result = runner.invoke(app, ["sync", "--ocr", "all", "--ocr-timeout=60"])
        assert result.exit_code == 0
        assert cfg.ocr is OcrMode.ALL
        assert cfg.ocr_timeout == 60.0

    def test_ocr_timeout_on_add(self, isolated_env, tmp_path, mock_svc):
        """--ocr-timeout sets cfg.ocr_timeout for add."""
        src = tmp_path / "source" / "test.txt"
        src.parent.mkdir()
        src.write_text("content", encoding="utf-8")
        result = runner.invoke(app, ["add", "--ocr", "off", "--ocr-timeout=90", str(src)])
        assert result.exit_code == 0
        assert cfg.ocr is OcrMode.OFF
        assert cfg.ocr_timeout == 90.0

    def test_ocr_timeout_on_rebuild(self, mock_svc):
        """--ocr-timeout sets cfg.ocr_timeout for rebuild."""
        result = runner.invoke(app, ["rebuild", "--ocr", "all", "--ocr-timeout=120"])
        assert result.exit_code == 0
        assert cfg.ocr is OcrMode.ALL
        assert cfg.ocr_timeout == 120.0

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_no_ocr_timeout_leaves_default(self, mock_sync):
        """Without --ocr-timeout, cfg.ocr_timeout stays at default."""
        cfg.ocr_timeout = 120.0
        result = runner.invoke(app, ["sync", "--ocr", "auto"])
        assert result.exit_code == 0
        assert cfg.ocr_timeout == 120.0

    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_leaving_out_the_flag_keeps_the_setting(self, mock_sync):
        cfg.ocr = OcrMode.OFF
        result = runner.invoke(app, ["sync"])
        assert result.exit_code == 0
        assert cfg.ocr is OcrMode.OFF

    def test_ocr_off_stops_a_set_vision_model(self):
        from lilbee.data.extract.document import ocr_backend
        from lilbee.runtime.progress import OcrBackendUsed

        cfg.ocr = OcrMode.AUTO
        cfg.vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
        observed: list[OcrBackendUsed] = []

        async def fake_sync(*_args, **_kwargs):
            observed.append(ocr_backend())
            return _SYNC_NOOP

        with mock.patch("lilbee.data.ingest.sync", side_effect=fake_sync):
            result = runner.invoke(app, ["sync", "--ocr", "off"])
        assert result.exit_code == 0, result.output
        assert observed == [OcrBackendUsed.NONE]

    def test_ocr_all_is_not_persisted(self, isolated_env, tmp_path, mock_svc):
        """--ocr is for this run: config.toml never gains an ocr key from it."""
        src = tmp_path / "source" / "test.txt"
        src.parent.mkdir()
        src.write_text("content", encoding="utf-8")
        result = runner.invoke(
            app, ["add", "--ocr", "all", "--data-dir", str(isolated_env), str(src)]
        )
        assert result.exit_code == 0, result.output
        import tomllib

        persisted = tomllib.loads((isolated_env / "config.toml").read_text(encoding="utf-8"))
        assert "linked_roots" in persisted
        assert "ocr" not in persisted

    @pytest.mark.parametrize(
        ("flag", "refusal"),
        [
            ("--ocr=some", "Invalid value for '--ocr': 'some' is not one of 'auto', 'all', 'off'."),
        ],
    )
    def test_a_bad_ocr_flag_value_is_refused(self, flag, refusal):
        result = runner.invoke(app, ["sync", flag])
        assert result.exit_code == 2
        assert refusal in plain_cli_text(result.output)

    def test_ocr_help_names_every_mode(self):
        result = runner.invoke(app, ["sync", "--help"])
        assert result.exit_code == 0
        normalized = plain_cli_text(result.output)
        assert (
            "auto reads each page without usable text and keeps the text of every other"
            " page; all reads every page of every file; off skips them"
        ) in normalized
        assert "Leave it out to use the ocr setting" in normalized


class TestLogLevel:
    """Tests for --log-level flag and LILBEE_LOG_LEVEL configuration."""

    def test_log_level_flag_debug(self):
        """--log-level=DEBUG sets root logger to DEBUG."""
        result = runner.invoke(app, ["--log-level=DEBUG", "status"])
        assert result.exit_code == 0
        assert logging.getLogger().level == logging.DEBUG

    def test_log_level_flag_info(self):
        """--log-level=INFO sets root logger to INFO."""
        result = runner.invoke(app, ["--log-level=INFO", "status"])
        assert result.exit_code == 0
        assert logging.getLogger().level == logging.INFO

    def test_log_level_env_var(self, monkeypatch):
        """LILBEE_LOG_LEVEL env var controls log level."""
        monkeypatch.setenv("LILBEE_LOG_LEVEL", "INFO")
        result = runner.invoke(app, ["status"])
        assert result.exit_code == 0
        assert logging.getLogger().level == logging.INFO

    def test_flag_overrides_env_var(self, monkeypatch):
        """--log-level overrides LILBEE_LOG_LEVEL."""
        monkeypatch.setenv("LILBEE_LOG_LEVEL", "WARNING")
        result = runner.invoke(app, ["--log-level=DEBUG", "status"])
        assert result.exit_code == 0
        assert logging.getLogger().level == logging.DEBUG

    def test_invalid_log_level_defaults_to_warning(self, monkeypatch):
        """Invalid LILBEE_LOG_LEVEL falls back to WARNING."""
        monkeypatch.setenv("LILBEE_LOG_LEVEL", "BOGUS")
        result = runner.invoke(app, ["status"])
        assert result.exit_code == 0
        assert logging.getLogger().level == logging.WARNING


class TestIngestShutdownError:
    def test_process_one_converts_shutdown_error(self):
        """RuntimeError from executor shutdown is converted to CancelledError."""
        import asyncio
        from pathlib import Path

        from lilbee.data.ingest import ingest_stream
        from lilbee.data.types import FileToProcess
        from tests.conftest import one_plan_batch

        shutdown_err = RuntimeError("cannot schedule new futures after shutdown")

        async def _run():
            added = {"test.txt": None}
            updated: dict[str, None] = {}
            failed: dict[str, None] = {}
            skipped: dict[str, None] = {}
            with (
                mock.patch("lilbee.data.ingest.pipeline.produce_records", side_effect=shutdown_err),
                pytest.raises(asyncio.CancelledError),
            ):
                await ingest_stream(
                    one_plan_batch(
                        [FileToProcess("test.txt", Path("test.txt"), "text", "abc123", False)]
                    ),
                    added,
                    updated,
                    failed,
                    skipped,
                    quiet=True,
                )

        asyncio.run(_run())


class TestBatchIngestNoEagerWarm:
    def test_sync_runner_disables_eager_warm(self, monkeypatch):
        """Batch ingest is headless: by the time the sync runs, the eager warm is
        off, so services init never spawns the chat role's server."""
        import lilbee.data.ingest as ingest_mod
        from lilbee.cli.commands.ingest_sync import run_sync_with_signal_cancel

        monkeypatch.setattr(cfg, "worker_pool_eager_start", True)
        seen: dict[str, object] = {}

        async def _fake_sync(**_kwargs):
            seen["eager"] = cfg.worker_pool_eager_start
            return object()

        monkeypatch.setattr(ingest_mod, "sync", _fake_sync)
        run_sync_with_signal_cancel()
        assert seen["eager"] is False

    def test_add_reads_the_store_only_after_the_eager_warm_is_off(
        self, isolated_env, tmp_path, mock_svc, monkeypatch
    ):
        monkeypatch.setattr(cfg, "worker_pool_eager_start", True)
        src = tmp_path / "source" / "doc.txt"
        src.parent.mkdir()
        src.write_text("content", encoding="utf-8")
        eager_at_read: list[bool] = []

        def _get_sources():
            eager_at_read.append(cfg.worker_pool_eager_start)
            return []

        mock_svc.store.get_sources.side_effect = _get_sources
        with mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP):
            result = runner.invoke(app, ["add", str(src)])
        assert result.exit_code == 0, result.output
        assert eager_at_read and not any(eager_at_read)


def _crawl_plan(plan: dict[str, tuple[list[Path], list[str]]]):
    """A stand-in crawl: each seed saves its pages and fails its named pages with "forbidden"."""

    async def crawl(url, *, on_progress, **_kwargs):
        saved, failed = plan[url]
        for name in failed:
            on_progress(
                EventType.CRAWL_PAGE_FAILED,
                CrawlPageFailedEvent(url=f"{url}{name}", reason="forbidden"),
            )
        done = CrawlDoneEvent(pages_crawled=len(saved) + len(failed), files_written=len(saved))
        on_progress(EventType.CRAWL_DONE, done)
        return saved

    return crawl


class TestAddWithUrls:
    """Tests for URL crawling through the add CLI command."""

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=_CrawlOutcome()
    )
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_url_triggers_crawl(self, mock_sync, mock_crawl, mock_avail):
        """Adding a URL calls the crawler instead of copying files."""
        result = runner.invoke(app, ["add", "https://example.com"])
        assert result.exit_code == 0
        mock_crawl.assert_called_once()
        args = mock_crawl.call_args
        assert args[0][0] == ["https://example.com"]

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=_CrawlOutcome()
    )
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_url_with_crawl_flag(self, mock_sync, mock_crawl, mock_avail):
        """--crawl flag is passed through to the crawler."""
        result = runner.invoke(app, ["add", "--crawl", "https://example.com"])
        assert result.exit_code == 0
        assert mock_crawl.call_args[1]["crawl"] is True

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=_CrawlOutcome()
    )
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_url_with_depth(self, mock_sync, mock_crawl, mock_avail):
        """--depth is passed through to the crawler."""
        result = runner.invoke(app, ["add", "--crawl", "--depth", "3", "https://example.com"])
        assert result.exit_code == 0
        assert mock_crawl.call_args[1]["depth"] == 3

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=_CrawlOutcome()
    )
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_url_with_max_pages(self, mock_sync, mock_crawl, mock_avail):
        """--max-pages is passed through to the crawler."""
        result = runner.invoke(app, ["add", "--crawl", "--max-pages", "10", "https://example.com"])
        assert result.exit_code == 0
        assert mock_crawl.call_args[1]["max_pages"] == 10

    @pytest.mark.parametrize(
        ("flag", "value"),
        [
            ("--depth", "-1"),
            ("--depth", "-5"),
            ("--max-pages", "-1"),
            ("--max-pages", "-5"),
            ("--depth", "101"),
            ("--depth", str(2**64)),
            ("--max-pages", "10000001"),
            ("--max-pages", str(2**64)),
        ],
    )
    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=_CrawlOutcome()
    )
    def test_add_url_refuses_a_depth_or_page_count_the_engine_cannot_hold(
        self, mock_crawl, mock_avail, flag, value
    ):
        result = runner.invoke(app, ["add", "--crawl", flag, value, "https://example.com"])
        assert result.exit_code != 0
        assert flag in click.unstyle(result.output)
        mock_crawl.assert_not_called()

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=_CrawlOutcome()
    )
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_url_accepts_the_lowest_depth_and_page_count(
        self, mock_sync, mock_crawl, mock_avail
    ):
        args = ["add", "--crawl", "--depth", "0", "--max-pages", "0", "https://example.com"]
        assert runner.invoke(app, args).exit_code == 0
        assert mock_crawl.call_args[1]["depth"] == 0
        assert mock_crawl.call_args[1]["max_pages"] == 0

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=_CrawlOutcome()
    )
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_url_accepts_the_largest_depth_and_page_count(
        self, mock_sync, mock_crawl, mock_avail
    ):
        args = [
            "add",
            "--crawl",
            "--depth",
            "100",
            "--max-pages",
            "10000000",
            "https://example.com",
        ]
        assert runner.invoke(app, args).exit_code == 0

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=_CrawlOutcome()
    )
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_url_defaults_include_subdomains_false(self, mock_sync, mock_crawl, mock_avail):
        """default scope is the starting host only, no subdomains."""
        result = runner.invoke(app, ["add", "--crawl", "https://example.com"])
        assert result.exit_code == 0
        assert mock_crawl.call_args[1]["include_subdomains"] is False

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=_CrawlOutcome()
    )
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_url_opt_in_include_subdomains(self, mock_sync, mock_crawl, mock_avail):
        """--include-subdomains broadens scope to sibling subdomains."""
        result = runner.invoke(
            app, ["add", "--crawl", "--include-subdomains", "https://example.com"]
        )
        assert result.exit_code == 0
        assert mock_crawl.call_args[1]["include_subdomains"] is True

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=_CrawlOutcome()
    )
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_url_sends_the_login_flags_over_the_stored_login(
        self, mock_sync, mock_crawl, mock_avail, monkeypatch
    ):
        from lilbee.crawler.models import CrawlLogin

        monkeypatch.setattr(cfg, "crawl_password", "pw-stored")
        monkeypatch.setattr(cfg, "crawl_login_host", "Example.COM")
        result = runner.invoke(
            app,
            ["add", "--crawl", "--username", "alice", "--cookie", "sid=1", "https://example.com"],
        )
        assert result.exit_code == 0
        assert mock_crawl.call_args[1]["login"] == CrawlLogin(
            username="alice", password="pw-stored", cookie="sid=1"
        )

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch("lilbee.cli.commands.ingest_sync._crawl_urls_blocking")
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    @pytest.mark.parametrize(
        "urls",
        [
            ["https://private.example/a", "https://other.example/b"],
            ["https://other.example\\@private.example/", "https://private.example/a"],
            ["https://private.example/a", "https://private.example:99999/"],
            ["https://one.example:99999/", "https://two.example:99999/"],
        ],
        ids=["two-hosts", "parser-trick", "unparsed", "two-unparsed"],
    )
    def test_add_url_refuses_a_typed_login_for_urls_on_several_hosts(
        self, mock_sync, mock_crawl, mock_avail, urls
    ):
        result = runner.invoke(app, ["add", *urls, "--cookie", "sid=Ck-9Lq"])
        assert result.exit_code != 0
        assert "login goes to one host" in result.output
        assert "Ck-9Lq" not in result.output
        mock_crawl.assert_not_called()

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=_CrawlOutcome()
    )
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_url_sends_a_typed_login_to_several_urls_on_one_host(
        self, mock_sync, mock_crawl, mock_avail
    ):
        from lilbee.crawler.models import CrawlLogin

        urls = ["https://private.example/a", "https://PRIVATE.example:8443/b"]
        result = runner.invoke(app, ["add", *urls, "--cookie", "sid=1"])
        assert result.exit_code == 0
        assert mock_crawl.call_args[1]["login"] == CrawlLogin(cookie="sid=1")

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=_CrawlOutcome()
    )
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    @pytest.mark.parametrize(
        ("login_host", "urls"),
        [
            (None, ["https://other.example/"]),
            ("private.example", ["https://other.example/"]),
            ("private.example", ["https://private.example/", "https://other.example/"]),
        ],
        ids=["no-login-host", "another-host", "several-hosts"],
    )
    def test_add_url_sends_no_stored_login_to_a_host_it_does_not_name(
        self, mock_sync, mock_crawl, mock_avail, login_host, urls, monkeypatch
    ):
        from lilbee.crawler.models import NO_LOGIN

        monkeypatch.setattr(cfg, "crawl_cookie", "sid=Ck-env-3Tz")
        monkeypatch.setattr(cfg, "crawl_authorization", "Bearer t")
        monkeypatch.setattr(cfg, "crawl_login_host", login_host or "")
        result = runner.invoke(app, ["add", *urls])
        assert result.exit_code == 0
        assert mock_crawl.call_args[1]["login"] == NO_LOGIN
        assert "LILBEE_CRAWL_LOGIN_HOST" in result.output
        assert "Ck-env-3Tz" not in result.output

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=_CrawlOutcome()
    )
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_url_sends_the_stored_login_to_the_host_it_names(
        self, mock_sync, mock_crawl, mock_avail, monkeypatch
    ):
        from lilbee.crawler.models import CrawlLogin

        monkeypatch.setattr(cfg, "crawl_cookie", "sid=env")
        monkeypatch.setattr(cfg, "crawl_authorization", "Bearer env")
        monkeypatch.setattr(cfg, "crawl_login_host", "BÜCHER.example")
        result = runner.invoke(
            app, ["add", "https://xn--bcher-kva.example/", "--cookie", "sid=typed"]
        )
        assert result.exit_code == 0
        assert mock_crawl.call_args[1]["login"] == CrawlLogin(
            authorization="Bearer env", cookie="sid=typed"
        )
        assert "LILBEE_CRAWL_LOGIN_HOST" not in result.output

    @mock.patch("lilbee.cli.commands.ingest_sync._crawl_urls_blocking")
    def test_add_url_refuses_a_password_without_a_username_before_crawling(self, mock_crawl):
        result = runner.invoke(app, ["add", "--password", "pw-9Tx", "https://example.com"])
        assert result.exit_code != 0
        assert "password needs a username" in result.output
        assert "pw-9Tx" not in result.output
        mock_crawl.assert_not_called()

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch("lilbee.cli.commands.ingest_sync._crawl_urls_blocking")
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_url_json_mode(self, mock_sync, mock_crawl, mock_avail, isolated_env):
        """URL add in JSON mode returns structured output."""
        from pathlib import Path

        mock_crawl.return_value = _CrawlOutcome(saved=[Path("a.md")])
        result = runner.invoke(app, ["--json", "add", "https://example.com"])
        assert result.exit_code == 0
        data = json.loads(result.output.strip())
        assert data["command"] == "add"
        assert data["crawled"] == 1

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch("lilbee.cli.commands.ingest_sync._crawl_urls_blocking")
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_add_url_json_output_is_clean(self, mock_sync, mock_crawl, mock_avail, isolated_env):
        """--json add with a URL produces clean JSON with no crawler prefix text."""
        from pathlib import Path

        mock_crawl.return_value = _CrawlOutcome(saved=[Path("a.md")])
        result = runner.invoke(app, ["--json", "add", "https://example.com"])
        assert result.exit_code == 0
        raw = result.output.strip()
        # Must start with '{': no [INIT]/[FETCH]/spinner text leaked to stdout
        assert raw.startswith("{"), f"stdout has non-JSON prefix: {raw[:80]}"
        data = json.loads(raw)
        assert data["command"] == "add"

    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=_CrawlOutcome()
    )
    def test_add_mixed_urls_and_files(
        self, mock_crawl, mock_avail, isolated_env, tmp_path, mock_svc
    ):
        """Mixing URLs and file paths in one add command."""
        src = tmp_path / "source" / "doc.txt"
        src.parent.mkdir()
        src.write_text("file content")
        result = runner.invoke(app, ["add", str(src), "https://example.com"])
        assert result.exit_code == 0
        mock_crawl.assert_called_once()

    @pytest.mark.parametrize("flags", [[], ["--json"]], ids=["plain", "json"])
    @pytest.mark.parametrize("pages", [0, 1])
    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch("lilbee.cli.commands.ingest_sync._crawl_urls_blocking")
    @mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP)
    def test_a_mixed_add_syncs_its_crawled_pages_when_no_file_reaches_the_corpus(
        self, mock_sync, mock_crawl, mock_avail, isolated_env, tmp_path, mock_svc, flags, pages
    ):
        from lilbee.app.ingest import register_sources

        holder = tmp_path / "a" / "corpus"
        holder.mkdir(parents=True)
        register_sources([holder])
        taken = tmp_path / "b" / "corpus"
        taken.mkdir(parents=True)
        mock_crawl.return_value = _CrawlOutcome(saved=[Path("page.md")] * pages)
        result = runner.invoke(app, [*flags, "add", str(taken), "https://example.com"])
        assert result.exit_code == 0, result.output
        assert mock_sync.await_count == pages  # no page and no file: nothing new to index
        assert cfg.linked_roots == {"corpus": str(holder.resolve())}

    def test_add_url_without_crawler_installed(self):
        """Adding a URL when the crawler extra is not installed shows install message."""
        with mock.patch("lilbee.crawler.crawler_available", return_value=False):
            result = runner.invoke(app, ["add", "https://example.com"])
            assert result.exit_code == 1
            assert "pip install 'lilbee[crawler]'" in result.output

    def test_add_url_with_a_crawler_that_cannot_load(self, broken_crawlberg):
        result = runner.invoke(app, ["add", "https://example.com"])
        assert result.exit_code == 1
        assert broken_crawlberg in result.output
        assert "pip install --force-reinstall" in result.output

    def test_json_add_url_without_crawler_installed_prints_a_json_error(self):
        with mock.patch("lilbee.crawler.crawler_available", return_value=False):
            result = runner.invoke(app, ["--json", "add", "https://example.com", "--crawl"])
        assert result.exit_code == 1
        assert json.loads(result.stdout)["error"] == (
            "Web crawling requires: pip install 'lilbee[crawler]'"
        )

    @pytest.mark.parametrize("json_mode", [True, False])
    def test_a_refused_crawl_address_prints_its_error_without_a_traceback(self, json_mode):
        refusal = ValueError("Crawling private/reserved IP 127.0.0.1 is not allowed")
        flags = ["--json"] if json_mode else []
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch(
                "lilbee.crawler.crawl_and_save", new_callable=AsyncMock, side_effect=refusal
            ),
        ):
            result = runner.invoke(app, [*flags, "add", "http://127.0.0.1:9/", "--crawl"])
        assert result.exit_code == 1
        assert not isinstance(result.exception, ValueError)
        named = f"http://127.0.0.1:9/: {refusal}"
        if json_mode:
            assert json.loads(result.stdout)["error"] == named
        else:
            assert named in result.output

    @pytest.mark.parametrize("json_mode", [True, False])
    def test_a_crawl_that_saves_no_page_prints_each_reason_and_exits_1(self, json_mode):
        seed = "https://example.com/"
        reason = "The site's robots.txt could not be read"

        async def refused(url, *, on_progress, **_kwargs):
            on_progress(EventType.CRAWL_PAGE_FAILED, CrawlPageFailedEvent(url=url, reason=reason))
            on_progress(EventType.CRAWL_DONE, CrawlDoneEvent(pages_crawled=1, files_written=0))
            return []

        flags = ["--json"] if json_mode else []
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=refused),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock) as sync,
        ):
            result = runner.invoke(app, [*flags, "add", seed, "--crawl"])
        assert result.exit_code == 1
        sync.assert_not_awaited()
        if json_mode:
            data = json.loads(result.stdout)
            assert data["error"] == f"{seed}: {reason}"
            assert data["failed"] == [{"url": seed, "reason": f"{seed}: {reason}"}]
            assert data["crawled"] == 0
        else:
            assert f"{seed}: {reason}" in result.output

    @pytest.mark.parametrize("json_mode", [True, False])
    def test_a_crawl_that_saves_one_page_and_fails_another_names_the_failed_page(
        self, json_mode, tmp_path
    ):
        seed = "https://example.com/"
        saved = tmp_path / "page.md"
        saved.write_text("saved", encoding="utf-8")

        async def partial(url, *, on_progress, **_kwargs):
            on_progress(
                EventType.CRAWL_PAGE_FAILED,
                CrawlPageFailedEvent(url=f"{url}gone", reason="not_found: HTTP 404"),
            )
            on_progress(EventType.CRAWL_DONE, CrawlDoneEvent(pages_crawled=2, files_written=1))
            return [saved]

        flags = ["--json"] if json_mode else []
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=partial),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            result = runner.invoke(app, [*flags, "add", seed, "--crawl"])
        assert result.exit_code == 0, result.output
        if json_mode:
            data = json.loads(result.stdout)
            assert data["crawled"] == 1
            assert data["failed_pages"] == [{"url": f"{seed}gone", "reason": "not_found: HTTP 404"}]
            assert "error" not in data
        else:
            assert "1 page(s) were not saved:" in result.output
            assert f"{seed}gone: not_found: HTTP 404" in result.output

    def test_a_crawl_with_many_failed_pages_lists_five_and_counts_the_rest(self, tmp_path):
        saved = tmp_path / "page.md"
        saved.write_text("saved", encoding="utf-8")
        failed_count = MAX_FAILURES_SHOWN + 3

        async def partial(url, *, on_progress, **_kwargs):
            for n in range(failed_count):
                on_progress(
                    EventType.CRAWL_PAGE_FAILED,
                    CrawlPageFailedEvent(url=f"{url}p{n}", reason="forbidden"),
                )
            on_progress(
                EventType.CRAWL_DONE,
                CrawlDoneEvent(pages_crawled=failed_count + 1, files_written=1),
            )
            return [saved]

        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=partial),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            result = runner.invoke(app, ["add", "https://example.com/", "--crawl"])
        assert result.exit_code == 0, result.output
        assert f"{failed_count} page(s) were not saved:" in result.output
        assert f"https://example.com/p{MAX_FAILURES_SHOWN - 1}: forbidden" in result.output
        assert f"https://example.com/p{MAX_FAILURES_SHOWN}: forbidden" not in result.output
        assert "and 3 more; --json lists them all" in result.output

    def _add(self, crawl, seeds, *, json_mode, sync=None):
        flags = ["--json"] if json_mode else []
        sync = sync or AsyncMock(return_value=_SYNC_NOOP)
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=crawl),
            mock.patch("lilbee.data.ingest.sync", sync),
        ):
            return runner.invoke(app, [*flags, "add", *seeds, "--crawl"])

    def test_exactly_five_failed_pages_print_no_more_line(self, tmp_path):
        seed = "https://example.com/"
        saved = tmp_path / "page.md"
        names = [f"p{n}" for n in range(MAX_FAILURES_SHOWN)]
        result = self._add(_crawl_plan({seed: ([saved], names)}), [seed], json_mode=False)
        assert result.exit_code == 0, result.output
        assert f"{MAX_FAILURES_SHOWN} page(s) were not saved:" in result.output
        assert f"{seed}p{MAX_FAILURES_SHOWN - 1}: forbidden" in result.output
        assert "more; --json lists them all" not in result.output

    def test_the_json_result_lists_every_failed_page(self, tmp_path):
        seed = "https://example.com/"
        saved = tmp_path / "page.md"
        names = ["a", "b", "c"]
        result = self._add(_crawl_plan({seed: ([saved], names)}), [seed], json_mode=True)
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["failed_pages"] == [
            {"url": f"{seed}{name}", "reason": "forbidden"} for name in names
        ]

    def test_two_partial_seeds_keep_the_failed_pages_of_both(self, tmp_path):
        first, second = "https://one.example/", "https://two.example/"
        saved = tmp_path / "page.md"
        plan = {first: ([saved], ["a"]), second: ([saved], ["b"])}
        result = self._add(_crawl_plan(plan), [first, second], json_mode=True)
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["failed_pages"] == [
            {"url": f"{first}a", "reason": "forbidden"},
            {"url": f"{second}b", "reason": "forbidden"},
        ]

    def test_a_partial_seed_beside_a_dead_seed_keeps_its_failed_pages(self, tmp_path):
        partial, dead = "https://one.example/", "https://two.example/"
        saved = tmp_path / "page.md"
        plan = {partial: ([saved], ["a"]), dead: ([], ["x"])}
        result = self._add(_crawl_plan(plan), [partial, dead], json_mode=True)
        assert result.exit_code == 1, result.output
        data = json.loads(result.stdout)
        assert data["failed_pages"] == [{"url": f"{partial}a", "reason": "forbidden"}]
        assert data["failed"] == [{"url": dead, "reason": f"{dead}x: forbidden"}]

    def test_a_sync_error_after_a_partial_crawl_keeps_the_failed_pages_in_the_json(self, tmp_path):
        seed = "https://example.com/"
        saved = tmp_path / "page.md"
        sync = AsyncMock(side_effect=RuntimeError("Ingest needs an embedding model"))
        result = self._add(_crawl_plan({seed: ([saved], ["a"])}), [seed], json_mode=True, sync=sync)
        assert result.exit_code == 1, result.output
        data = json.loads(result.stdout)
        assert data["error"] == "Ingest needs an embedding model"
        assert data["failed_pages"] == [{"url": f"{seed}a", "reason": "forbidden"}]

    def test_a_seed_whose_pages_all_failed_joins_each_reason_on_its_own_line(self):
        seed = "https://example.com/"
        result = self._add(_crawl_plan({seed: ([], ["a", "b"])}), [seed], json_mode=True)
        assert result.exit_code == 1, result.output
        assert json.loads(result.stdout)["failed"] == [
            {"url": seed, "reason": f"{seed}a: forbidden\n{seed}b: forbidden"}
        ]

    @pytest.mark.parametrize("json_mode", [True, False])
    def test_a_file_named_beside_a_dead_url_is_added_and_the_command_exits_1(
        self, json_mode, tmp_path
    ):
        note = tmp_path / "source" / "note.md"
        note.parent.mkdir()
        note.write_text("my note", encoding="utf-8")
        dead = "https://example.com/dead"

        async def gone(url, *, on_progress, **_kwargs):
            on_progress(EventType.CRAWL_PAGE_FAILED, CrawlPageFailedEvent(url=url, reason="gone"))
            on_progress(EventType.CRAWL_DONE, CrawlDoneEvent(pages_crawled=1, files_written=0))
            return []

        flags = ["--json"] if json_mode else []
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=gone),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            result = runner.invoke(app, [*flags, "add", str(note), dead])
        assert result.exit_code == 1, result.output
        assert cfg.linked_roots == {"note.md": str(note.resolve())}
        if json_mode:
            data = json.loads(result.stdout)
            assert data["copied"] == ["note.md"]
            assert data["error"] == f"{dead}: gone"
        else:
            assert f"{dead}: gone" in result.output

    def test_a_file_named_beside_a_refused_address_is_added_and_the_command_exits_1(self, tmp_path):
        note = tmp_path / "source" / "note.md"
        note.parent.mkdir()
        note.write_text("my note", encoding="utf-8")
        refusal = ValueError("Crawling private/reserved IP 127.0.0.1 is not allowed")
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch(
                "lilbee.crawler.crawl_and_save", new_callable=AsyncMock, side_effect=refusal
            ),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            result = runner.invoke(app, ["--json", "add", str(note), "http://127.0.0.1:9/"])
        assert result.exit_code == 1, result.output
        data = json.loads(result.stdout)
        assert data["copied"] == ["note.md"]
        reason = f"http://127.0.0.1:9/: {refusal}"
        assert data["failed"] == [{"url": "http://127.0.0.1:9/", "reason": reason}]

    @pytest.mark.parametrize("json_mode", [True, False])
    @pytest.mark.parametrize(
        "refusal",
        [
            CrawlEngineRefusedError("The crawl_browser_extra_args setting holds a refused flag"),
            CrawlerBrowserError("The browser cannot start"),
        ],
        ids=["engine-refused", "browser-cannot-start"],
    )
    def test_a_file_named_beside_a_crawl_that_cannot_start_is_added_and_the_command_exits_1(
        self, json_mode, refusal, tmp_path
    ):
        note = tmp_path / "source" / "note.md"
        note.parent.mkdir()
        note.write_text("my note", encoding="utf-8")
        flags = ["--json"] if json_mode else []
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch(
                "lilbee.crawler.crawl_and_save", new_callable=AsyncMock, side_effect=refusal
            ),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            result = runner.invoke(app, [*flags, "add", str(note), "https://example.com/"])
        assert result.exit_code == 1, result.output
        assert cfg.linked_roots == {"note.md": str(note.resolve())}
        reason = f"https://example.com/: {refusal}"
        if json_mode:
            data = json.loads(result.stdout)
            assert data["copied"] == ["note.md"]
            assert data["failed"] == [{"url": "https://example.com/", "reason": reason}]
        else:
            assert reason in result.output

    @pytest.mark.parametrize("json_mode", [True, False])
    def test_a_file_named_beside_a_missing_crawler_extra_is_added_and_the_command_exits_1(
        self, json_mode, tmp_path
    ):
        note = tmp_path / "source" / "note.md"
        note.parent.mkdir()
        note.write_text("my note", encoding="utf-8")
        flags = ["--json"] if json_mode else []
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=False),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            result = runner.invoke(app, [*flags, "add", str(note), "https://example.com/"])
        assert result.exit_code == 1, result.output
        assert cfg.linked_roots == {"note.md": str(note.resolve())}
        if json_mode:
            assert json.loads(result.stdout)["copied"] == ["note.md"]
        assert "pip install 'lilbee[crawler]'" in result.output

    def test_two_urls_without_the_crawler_extra_fail_with_the_install_message_once(self):
        message = "Web crawling requires: pip install 'lilbee[crawler]'"
        with mock.patch("lilbee.crawler.crawler_available", return_value=False):
            result = runner.invoke(
                app, ["--json", "add", "https://example.com/a", "https://example.com/b"]
            )
        assert result.exit_code == 1, result.output
        data = json.loads(result.stdout)
        assert data["error"] == message
        assert [entry["url"] for entry in data["failed"]] == [
            "https://example.com/a",
            "https://example.com/b",
        ]

    def test_a_refused_address_does_not_stop_the_next_url(self, tmp_path):
        saved = tmp_path / "page.md"

        async def refuse_the_first(url, **_kwargs):
            if url == "http://127.0.0.1:9/":
                raise ValueError("Crawling private/reserved IP 127.0.0.1 is not allowed")
            return [saved]

        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=refuse_the_first),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            result = runner.invoke(
                app, ["--json", "add", "http://127.0.0.1:9/", "https://example.com/"]
            )
        assert result.exit_code == 1, result.output
        data = json.loads(result.stdout)
        assert data["crawled"] == 1
        assert [entry["url"] for entry in data["failed"]] == ["http://127.0.0.1:9/"]

    @pytest.mark.parametrize("pages", [0, 1])
    def test_a_url_only_add_syncs_only_when_a_page_was_saved(self, tmp_path, pages):
        async def crawl(url, **_kwargs):
            return [tmp_path / "page.md"] * pages

        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=crawl),
            mock.patch(
                "lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP
            ) as sync,
        ):
            result = runner.invoke(app, ["add", "https://example.com/"])
        assert result.exit_code == 0, result.output
        assert sync.await_count == pages

    def test_a_crawl_that_saves_and_fails_nothing_exits_0(self):
        async def left_out(url, *, on_progress, **_kwargs):
            on_progress(EventType.CRAWL_DONE, CrawlDoneEvent(pages_crawled=0, files_written=0))
            return []

        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=left_out),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            result = runner.invoke(app, ["--json", "add", "https://example.com/", "--crawl"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        assert "error" not in data and "failed" not in data

    @pytest.mark.parametrize("dead_first", [True, False], ids=["dead-first", "dead-last"])
    @pytest.mark.parametrize("good_saves", [0, 1], ids=["good-unchanged", "good-saves"])
    def test_a_dead_url_beside_a_good_one_is_named_and_the_command_exits_1(
        self, tmp_path, dead_first, good_saves
    ):
        dead = "https://dead.example/"
        good = "https://good.example/"
        saved = tmp_path / "page.md"

        async def crawl(url, *, on_progress, **_kwargs):
            if url == dead:
                failed = CrawlPageFailedEvent(url=url, reason="not_found: HTTP 404")
                on_progress(EventType.CRAWL_PAGE_FAILED, failed)
                on_progress(EventType.CRAWL_DONE, CrawlDoneEvent(pages_crawled=1, files_written=0))
                return []
            done = CrawlDoneEvent(pages_crawled=2, files_written=good_saves)
            on_progress(EventType.CRAWL_DONE, done)
            return [saved] * good_saves

        urls = [dead, good] if dead_first else [good, dead]
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=crawl),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            result = runner.invoke(app, ["--json", "add", *urls, "--crawl"])
        assert result.exit_code == 1, result.output
        data = json.loads(result.stdout)
        assert data["crawled"] == good_saves
        assert data["failed"] == [{"url": dead, "reason": f"{dead}: not_found: HTTP 404"}]
        assert data["error"] == f"{dead}: not_found: HTTP 404"

    def test_a_refused_seed_prints_no_username_or_password(self):
        seed = "http://user:secret@example.com:80a/"
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.runner._require_crawler_extra"),
        ):
            result = runner.invoke(app, ["--json", "add", seed])
        assert result.exit_code == 1
        assert "secret" not in result.stdout
        data = json.loads(result.stdout)
        assert data["failed"] == [
            {
                "url": UNPARSED_ADDRESS,
                "reason": f"{UNPARSED_ADDRESS}: URL has an invalid port",
            }
        ]

    @pytest.mark.parametrize("json_mode", [True, False], ids=["json", "human"])
    def test_a_seed_whose_host_does_not_parse_is_refused_by_name(self, json_mode):
        flags = ["--json"] if json_mode else []
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.runner._require_crawler_extra"),
        ):
            result = runner.invoke(app, [*flags, "add", "http://alice:cret@[::1/a"])
        assert result.exit_code == 1
        assert f"{UNPARSED_ADDRESS}: Invalid IPv6 URL" in result.output
        assert "cret" not in result.output

    @pytest.mark.parametrize("json_mode", [True, False], ids=["json", "human"])
    def test_a_refused_seed_is_named_without_its_userinfo(self, json_mode):
        seed = "http://alice:se/cret@example.com/"
        flags = ["--json"] if json_mode else []
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.runner._require_crawler_extra"),
        ):
            result = runner.invoke(app, [*flags, "add", seed])
        assert result.exit_code == 1
        assert f"{UNPARSED_ADDRESS}: URL has an invalid port" in result.output
        assert "alice" not in result.output
        assert "cret" not in result.output

    @pytest.mark.parametrize("json_mode", [True, False], ids=["json", "human"])
    def test_a_refused_seed_is_never_named_by_a_host_in_its_query(self, json_mode):
        flags = ["--json"] if json_mode else []
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.runner._require_crawler_extra"),
        ):
            result = runner.invoke(
                app, [*flags, "add", "http://example.com:80a/?next=a@evil.example"]
            )
        assert result.exit_code == 1
        assert f"{UNPARSED_ADDRESS}: URL has an invalid port" in result.output
        assert "evil.example" not in result.output

    @pytest.mark.parametrize("json_mode", [True, False], ids=["json", "human"])
    def test_a_credentialed_seed_whose_page_fails_prints_no_password(self, json_mode, monkeypatch):
        monkeypatch.setattr(
            "lilbee.crawler.url_filter.socket.getaddrinfo",
            lambda *a, **kw: [(2, 1, 6, "", ("93.184.216.34", 0))],
        )
        shown = "https://dead.example/page"
        reason = f"not_found: HTTP 404 for {shown}"
        flags = ["--json"] if json_mode else []
        stub = StubCrawlberg([crawlberg_error(shown, reason), complete(0)])
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.runner._require_crawler_extra"),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
            stub.installed(),
        ):
            result = runner.invoke(
                app, [*flags, "add", "https://alice:s3cr%3At!@dead.example/page"]
            )
        assert stub.seeds == ["https://alice:s3cr%3At!@dead.example/page"]
        assert result.exit_code == 1
        assert f"{shown}: {reason}" in result.output
        assert "s3cr" not in result.output
        assert "alice" not in result.output
        if json_mode:
            data = json.loads(result.stdout)
            assert data["failed"] == [{"url": shown, "reason": f"{shown}: {reason}"}]

    def test_the_add_progress_lines_name_no_password(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "lilbee.crawler.url_filter.socket.getaddrinfo",
            lambda *a, **kw: [(2, 1, 6, "", ("93.184.216.34", 0))],
        )
        descriptions: list[str] = []
        real_add_task, real_update = Progress.add_task, Progress.update

        def add_task(progress: Progress, description: str, *args, **kwargs):
            descriptions.append(description)
            return real_add_task(progress, description, *args, **kwargs)

        def update(progress: Progress, task_id, *args, **kwargs):
            descriptions.append(kwargs.get("description") or "")
            return real_update(progress, task_id, *args, **kwargs)

        async def crawl(url, *, on_progress, **_kwargs):
            on_progress(EventType.CRAWL_DONE, CrawlDoneEvent(pages_crawled=1, files_written=1))
            return [tmp_path / "page.md"]

        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=crawl),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
            mock.patch.object(Progress, "add_task", add_task),
            mock.patch.object(Progress, "update", update),
        ):
            result = runner.invoke(app, ["add", "https://alice:s3cr%3At!@example.com/page"])
        assert result.exit_code == 0, result.output
        assert "Crawling https://example.com/page..." in descriptions
        assert "Done: https://example.com/page (1 pages)" in descriptions
        assert not [line for line in descriptions if "s3cr" in line or "alice" in line]

    def test_two_dead_urls_each_carry_only_their_own_reasons(self):
        first = "https://one.example/"
        second = "https://two.example/"

        async def dead(url, *, on_progress, **_kwargs):
            failed = CrawlPageFailedEvent(url=url, reason="not_found: HTTP 404")
            on_progress(EventType.CRAWL_PAGE_FAILED, failed)
            on_progress(EventType.CRAWL_DONE, CrawlDoneEvent(pages_crawled=1, files_written=0))
            return []

        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=dead),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            result = runner.invoke(app, ["--json", "add", first, second])
        assert result.exit_code == 1
        assert json.loads(result.stdout)["failed"] == [
            {"url": first, "reason": f"{first}: not_found: HTTP 404"},
            {"url": second, "reason": f"{second}: not_found: HTTP 404"},
        ]

    def test_a_crawl_that_saves_a_page_and_fails_another_exits_0(self, tmp_path):
        saved = tmp_path / "page.md"

        async def one_failed(url, *, on_progress, **_kwargs):
            failed = CrawlPageFailedEvent(url=f"{url}b", reason="forbidden")
            on_progress(EventType.CRAWL_PAGE_FAILED, failed)
            return [saved]

        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=one_failed),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            result = runner.invoke(app, ["--json", "add", "https://example.com/", "--crawl"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["crawled"] == 1

    def test_a_crawl_whose_pages_are_unchanged_and_one_failed_exits_0(self):
        async def unchanged_and_one_failed(url, *, on_progress, **_kwargs):
            failed = CrawlPageFailedEvent(url=f"{url}gone", reason="not_found: not found")
            on_progress(EventType.CRAWL_PAGE_FAILED, failed)
            on_progress(EventType.CRAWL_DONE, CrawlDoneEvent(pages_crawled=2, files_written=0))
            return []

        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=unchanged_and_one_failed),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=_SYNC_NOOP),
        ):
            result = runner.invoke(app, ["--json", "add", "https://example.com/", "--crawl"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["crawled"] == 0

    @pytest.mark.parametrize("crawl", [[], ["--crawl"]], ids=["one-page", "site"])
    def test_a_seed_with_a_backslash_after_the_port_is_refused_by_name(self, crawl):
        seed = "http://example.com:8080\\path"
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.runner._require_crawler_extra"),
        ):
            result = runner.invoke(app, ["--json", "add", seed, *crawl])
        assert result.exit_code == 1
        assert json.loads(result.stdout)["error"] == (
            "http://example.com:8080\\path: URL has an invalid port"
        )

    def test_add_nonexistent_path_fails(self, tmp_path):
        """Adding a nonexistent file path fails with error."""
        result = runner.invoke(app, ["add", str(tmp_path / "nonexistent_crawl_test_xyz.txt")])
        assert result.exit_code != 0

    def test_add_nonexistent_path_json_fails(self, tmp_path):
        """Adding a nonexistent file path in JSON mode returns error."""
        result = runner.invoke(
            app, ["--json", "add", str(tmp_path / "nonexistent_crawl_test_xyz.txt")]
        )
        assert result.exit_code != 0

    @pytest.mark.parametrize("json_flag", [False, True])
    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        side_effect=RuntimeError("Ingest needs an embedding model"),
    )
    def test_a_failing_sync_still_names_the_refused_url(
        self, mock_sync, mock_avail, isolated_env, tmp_path, json_flag
    ):
        note = tmp_path / "source" / "note.txt"
        note.parent.mkdir()
        note.write_text("content", encoding="utf-8")
        url = "http://127.0.0.1/private"
        reason = f"{url}: address refused"
        outcome = _CrawlOutcome(failed=[_FailedSource(url, reason)])
        args = ["--json"] if json_flag else []
        with mock.patch(
            "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=outcome
        ):
            result = runner.invoke(app, [*args, "add", str(note), url])
        assert result.exit_code == 1
        if json_flag:
            data = json.loads(result.output.strip())
            assert data["error"] == "Ingest needs an embedding model"
            assert data["failed"] == [{"url": url, "reason": reason}]
            return
        output = click.unstyle(result.output)
        assert reason in output
        assert output.index(reason) < output.index("Ingest needs an embedding model")


class TestPlainAddReportsBeforeExit:
    @mock.patch("lilbee.crawler.crawler_available", return_value=True)
    @mock.patch(
        "lilbee.data.ingest.sync",
        new_callable=AsyncMock,
        return_value=SyncResult(failed=["note.txt"]),
    )
    def test_plain_add_prints_the_failed_source_report_before_it_exits(
        self, mock_sync, mock_avail, isolated_env, tmp_path
    ):
        note = tmp_path / "source" / "note.txt"
        note.parent.mkdir()
        note.write_text("content", encoding="utf-8")
        url = "http://127.0.0.1/private"
        reason = f"{url}: address refused"
        outcome = _CrawlOutcome(failed=[_FailedSource(url, reason)])
        with mock.patch(
            "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=outcome
        ):
            result = runner.invoke(app, ["add", str(note), url])
        assert result.exit_code == 1
        assert reason in click.unstyle(result.output)


class TestIsUrl:
    def test_http(self):
        from lilbee.crawler import is_url

        assert is_url("http://example.com")

    def test_https(self):
        from lilbee.crawler import is_url

        assert is_url("https://example.com")

    def test_not_url(self):
        from lilbee.crawler import is_url

        assert not is_url("/some/file.txt")

    def test_ftp_not_url(self):
        from lilbee.crawler import is_url

        assert not is_url("ftp://example.com")


class TestPartitionInputs:
    def test_separates_urls_and_paths(self):
        from lilbee.cli.commands.ingest_sync import _partition_inputs

        paths, urls = _partition_inputs(["/some/a.txt", "https://example.com", "/some/b.txt"])
        assert len(paths) == 2
        assert urls == ["https://example.com"]

    def test_all_urls(self):
        from lilbee.cli.commands.ingest_sync import _partition_inputs

        paths, urls = _partition_inputs(["https://a.com", "http://b.com"])
        assert len(paths) == 0
        assert len(urls) == 2

    def test_all_paths(self):
        from lilbee.cli.commands.ingest_sync import _partition_inputs

        paths, urls = _partition_inputs(["/a.txt", "/b.txt"])
        assert len(paths) == 2
        assert len(urls) == 0


class TestCrawlUrlsBlocking:
    @mock.patch("lilbee.crawler.crawl_and_save", new_callable=AsyncMock)
    def test_single_url(self, mock_crawl, isolated_env):
        from pathlib import Path

        from lilbee.cli.commands.ingest_sync import _crawl_urls_blocking

        async def _fake_crawl(url, **kwargs):
            # Call the on_progress callback to cover the closure body
            from lilbee.runtime.progress import CrawlPageEvent, EventType

            cb = kwargs.get("on_progress")
            if cb:
                cb(EventType.CRAWL_PAGE, CrawlPageEvent(current=1, total=1, url=url))
            return [Path("page.md")]

        mock_crawl.side_effect = _fake_crawl
        result = _crawl_urls_blocking(
            ["https://example.com"],
            crawl=False,
            depth=None,
            max_pages=None,
            cancel_event=SignalFlag(),
        )
        assert len(result.saved) == 1
        mock_crawl.assert_called_once()

    @mock.patch("lilbee.crawler.crawl_and_save", new_callable=AsyncMock)
    def test_with_crawl_flag(self, mock_crawl, isolated_env):
        from lilbee.cli.commands.ingest_sync import _crawl_urls_blocking

        mock_crawl.return_value = []
        _crawl_urls_blocking(
            ["https://example.com"],
            crawl=True,
            depth=None,
            max_pages=None,
            cancel_event=SignalFlag(),
        )
        call_kwargs = mock_crawl.call_args[1]
        assert call_kwargs["depth"] == cfg.crawl_max_depth

    @mock.patch("lilbee.crawler.crawl_and_save", new_callable=AsyncMock)
    def test_with_explicit_depth(self, mock_crawl, isolated_env):
        from lilbee.cli.commands.ingest_sync import _crawl_urls_blocking

        mock_crawl.return_value = []
        _crawl_urls_blocking(
            ["https://example.com"],
            crawl=True,
            depth=5,
            max_pages=20,
            cancel_event=SignalFlag(),
        )
        call_kwargs = mock_crawl.call_args[1]
        assert call_kwargs["depth"] == 5
        assert call_kwargs["max_pages"] == 20

    def test_ctrl_c_during_the_first_url_exits_130_and_skips_the_next(self, isolated_env):

        crawled: list[str] = []

        async def fake_crawl(url, *, cancel, **_kwargs):
            crawled.append(url)
            press_ctrl_c_in_a_run(cancel)
            return []

        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", fake_crawl),
        ):
            result = runner.invoke(app, ["add", "https://example.com/a", "https://example.com/b"])
        assert result.exit_code == 130, result.output
        assert crawled == ["https://example.com/a"]

    def test_a_crawl_that_ends_under_a_set_cancel_raises_the_cancel(self, isolated_env):
        import asyncio

        from lilbee.cli.commands.ingest_sync import _run_crawl_with_signal_cancel

        cancel_event = SignalFlag()
        loops: list[asyncio.AbstractEventLoop] = []

        async def fake_crawl(*_args, cancel, **_kwargs):
            loops.append(asyncio.get_running_loop())
            cancel.set()
            return []

        with pytest.raises(asyncio.CancelledError):
            _run_crawl_with_signal_cancel(
                "https://example.com",
                depth=0,
                max_pages=None,
                on_progress=None,
                cancel_event=cancel_event,
                crawl_and_save=fake_crawl,
            )
        assert [loop.is_closed() for loop in loops] == [True]


class TestTopicsCommand:
    def test_not_installed_shows_error(self):
        with mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=False):
            result = runner.invoke(app, ["topics"])
            assert result.exit_code == 1
            assert "pip install" in result.output.lower()

    def test_not_installed_json_mode(self):
        with mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=False):
            result = runner.invoke(app, ["--json", "topics"])
            assert result.exit_code == 1
            output = json.loads(result.output)
            assert "error" in output

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_disabled_shows_error(self, _mock_avail):
        cfg.concept_graph = False
        result = runner.invoke(app, ["topics"])
        assert result.exit_code == 1
        assert "disabled" in result.output.lower()

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_disabled_json_mode(self, _mock_avail):
        cfg.concept_graph = False
        result = runner.invoke(app, ["--json", "topics"])
        assert result.exit_code == 1
        output = json.loads(result.output)
        assert "error" in output

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_overview_shows_communities(self, _mock_avail, mock_svc):
        from lilbee.retrieval.concepts import Community

        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.top_communities.return_value = [
            Community(cluster_id=0, size=3, concepts=["python", "django", "flask"]),
        ]
        result = runner.invoke(app, ["topics"])
        assert result.exit_code == 0
        assert "python" in result.output

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_overview_prints_a_bracketed_concept_as_written(self, _mock_avail, mock_svc):
        from lilbee.retrieval.concepts import Community

        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.top_communities.return_value = [
            Community(cluster_id=0, size=1, concepts=["arr[/x]"]),
        ]
        result = runner.invoke(app, ["topics"])
        assert result.exit_code == 0, result.output
        assert "arr[/x]" in result.output

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_overview_json_mode(self, _mock_avail, mock_svc):
        from lilbee.retrieval.concepts import Community

        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.top_communities.return_value = [
            Community(cluster_id=0, size=2, concepts=["ml", "ai"]),
        ]
        result = runner.invoke(app, ["--json", "topics"])
        assert result.exit_code == 0
        output = json.loads(result.output)
        assert output["command"] == "topics"
        assert len(output["communities"]) == 1

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_query_shows_related_concepts(self, _mock_avail, mock_svc):
        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.extract_concepts.return_value = ["python"]
        mock_svc.concepts.expand_query.return_value = ["django", "flask"]
        result = runner.invoke(app, ["topics", "python"])
        assert result.exit_code == 0
        assert "django" in result.output

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_query_json_mode(self, _mock_avail, mock_svc):
        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.extract_concepts.return_value = ["python"]
        mock_svc.concepts.expand_query.return_value = ["django"]
        result = runner.invoke(app, ["--json", "topics", "python"])
        assert result.exit_code == 0
        output = json.loads(result.output)
        assert "python" in output["concepts"]
        assert "django" in output["concepts"]

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_no_communities(self, _mock_avail, mock_svc):
        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.top_communities.return_value = []
        result = runner.invoke(app, ["topics"])
        assert result.exit_code == 0
        assert "No concept communities" in result.output

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_query_no_concepts(self, _mock_avail, mock_svc):
        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.extract_concepts.return_value = []
        mock_svc.concepts.expand_query.return_value = []
        result = runner.invoke(app, ["topics", "???"])
        assert result.exit_code == 0
        assert "No concepts found" in result.output

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_graph_none_shows_error(self, _mock_avail, mock_svc):
        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = False
        mock_svc.store.source_summary.return_value = SourceSummary(3, 9, {}, [])
        result = runner.invoke(app, ["topics"])
        assert result.exit_code == 1
        assert " ".join(result.output.split()) == (
            "Concept graph not built yet. Run 'lilbee sync' to build it."
        )
        mock_svc.store.source_summary.assert_called_once_with(0)

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_graph_none_json_mode(self, _mock_avail, mock_svc):
        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = False
        mock_svc.store.source_summary.return_value = SourceSummary(3, 9, {}, [])
        result = runner.invoke(app, ["--json", "topics"])
        assert result.exit_code == 1
        output = json.loads(result.output)
        assert output == {"error": "Concept graph not built yet. Run 'lilbee sync' to build it."}

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_empty_store_names_the_cause_and_the_fix(self, _mock_avail, mock_svc):
        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = False
        mock_svc.store.source_summary.return_value = SourceSummary(0, 0, {}, [])
        result = runner.invoke(app, ["topics"])
        assert result.exit_code == 1
        assert " ".join(result.output.split()) == (
            "No documents indexed. Drop files into the documents directory and run 'lilbee sync'."
        )
        mock_svc.store.source_summary.assert_called_once_with(0)

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_empty_store_json_error_carries_the_same_text(self, _mock_avail, mock_svc):
        from lilbee.cli.helpers import NO_DOCUMENTS_MESSAGE

        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = False
        mock_svc.store.source_summary.return_value = SourceSummary(0, 0, {}, [])
        result = runner.invoke(app, ["--json", "topics"])
        assert result.exit_code == 1
        assert json.loads(result.output) == {"error": NO_DOCUMENTS_MESSAGE}

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_top_k_option(self, _mock_avail, mock_svc):
        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.top_communities.return_value = []
        runner.invoke(app, ["topics", "--top-k", "5"])
        mock_svc.concepts.top_communities.assert_called_once_with(k=5)

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    def test_large_community_shows_more_count(self, _mock_avail, mock_svc):
        from lilbee.retrieval.concepts import Community

        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = True
        many_concepts = [f"concept_{i}" for i in range(8)]
        mock_svc.concepts.top_communities.return_value = [
            Community(cluster_id=0, size=8, concepts=many_concepts),
        ]
        result = runner.invoke(app, ["topics"])
        assert result.exit_code == 0
        assert "concept_0" in result.output
        assert "more)" in result.output


class TestWikiLint:
    def test_lint_all_no_issues(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = runner.invoke(app, ["wiki", "lint"])
        assert result.exit_code == 0
        assert "No issues found" in result.output

    def test_lint_all_with_issues(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        wiki_dir = isolated_env / "wiki" / "summaries"
        wiki_dir.mkdir(parents=True)
        (wiki_dir / "doc.md").write_text("Unmarked claim.\n")
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = runner.invoke(app, ["wiki", "lint"])
        assert result.exit_code == 0
        assert "Unmarked" in result.output

    def test_lint_single_page(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        wiki_dir = isolated_env / "wiki" / "summaries"
        wiki_dir.mkdir(parents=True)
        (wiki_dir / "doc.md").write_text(
            "> Cited.[^src1]\n\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: doc.md, lines 1-5\n"
        )
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = runner.invoke(app, ["wiki", "lint", "wiki/summaries/doc.md"])
        assert result.exit_code == 0

    def test_lint_exits_nonzero_on_errors(self, mock_svc, isolated_env, monkeypatch):
        """An error-severity finding must fail the command so CI can gate on it."""
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        report = LintReport(
            issues=[
                LintIssue(
                    wiki_source="wiki/concepts/brakes.md",
                    severity=IssueSeverity.ERROR,
                    message="cited source is gone",
                    issue_type=IssueType.SOURCE_MISSING,
                )
            ]
        )
        monkeypatch.setattr("lilbee.wiki.lint.lint_all", lambda *a, **kw: report)
        result = runner.invoke(app, ["wiki", "lint"])
        assert result.exit_code == 1
        assert "cited source is gone" in result.output

    def test_lint_warnings_alone_exit_zero(self, mock_svc, isolated_env, monkeypatch):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        report = LintReport(
            issues=[
                LintIssue(
                    wiki_source="wiki/concepts/brakes.md",
                    severity=IssueSeverity.WARNING,
                    message="no inbound links",
                    issue_type=IssueType.ORPHAN,
                )
            ]
        )
        monkeypatch.setattr("lilbee.wiki.lint.lint_all", lambda *a, **kw: report)
        result = runner.invoke(app, ["wiki", "lint"])
        assert result.exit_code == 0

    def test_lint_json_error_count_and_exit_code(self, mock_svc, isolated_env, monkeypatch):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        cfg.json_mode = True
        report = LintReport(
            issues=[
                LintIssue(
                    wiki_source="wiki/concepts/brakes.md",
                    severity=IssueSeverity.ERROR,
                    message="cited source is gone",
                    issue_type=IssueType.SOURCE_MISSING,
                )
            ]
        )
        monkeypatch.setattr("lilbee.wiki.lint.lint_all", lambda *a, **kw: report)
        result = runner.invoke(app, ["--json", "wiki", "lint"])
        assert result.exit_code == 1
        data = json.loads(result.output)
        assert data["errors"] == 1
        assert data["issues"][0]["issue_type"] == "source_missing"

    def test_lint_runs_with_the_wiki_disabled(self, mock_svc, isolated_env):
        """CLI reads stay available on a disabled wiki; only CLI writers are gated.

        The gate is per surface: the long-lived MCP and HTTP surfaces refuse
        wiki reads outright, while a one-shot CLI invocation still inspects a
        tree the user already has on disk.
        """
        cfg.wiki = False
        cfg.wiki_dir = "wiki"
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = runner.invoke(app, ["wiki", "lint"])
        assert result.exit_code == 0
        assert "No issues found" in result.output

    def test_lint_json_output(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        cfg.json_mode = True
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = runner.invoke(app, ["--json", "wiki", "lint"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["command"] == "wiki_lint"
        assert "total" in data


_WIKI_WRITES = [
    ["wiki", "build"],
    ["wiki", "update"],
    ["wiki", "synthesize"],
    ["wiki", "generate", "some-page"],
]


@pytest.mark.usefixtures("wiki_enabled")
class TestWikiWriteWithoutItsSyncLock:
    """A wiki write that cannot take the sync lock exits 1 with one error and writes nothing."""

    @staticmethod
    def _refusal() -> str:
        lock = cfg.data_root / "sync.lock"
        return (
            f"Cannot change the library: {lock} cannot be locked (file is not a database). "
            f"Stop every lilbee process, delete {lock}, and try again."
        )

    @pytest.mark.parametrize("command", _WIKI_WRITES, ids=" ".join)
    def test_the_command_exits_1_with_the_refusal(self, mock_svc, isolated_env, command):
        cfg.data_root.mkdir(parents=True, exist_ok=True)
        (cfg.data_root / "sync.lock").write_bytes(b"not a lock database")
        before = _tree(cfg.data_root)

        result = runner.invoke(app, command)

        assert result.exit_code == 1
        assert f"Error: {self._refusal()}" in " ".join(result.output.split())
        assert "Traceback" not in result.output
        assert result.exception is None or isinstance(result.exception, SystemExit)
        assert _tree(cfg.data_root) == before

    @pytest.mark.parametrize("command", _WIKI_WRITES, ids=" ".join)
    def test_the_command_reports_the_refusal_as_json(self, mock_svc, isolated_env, command):
        cfg.data_root.mkdir(parents=True, exist_ok=True)
        (cfg.data_root / "sync.lock").write_bytes(b"not a lock database")
        before = _tree(cfg.data_root)

        result = runner.invoke(app, ["--json", *command])

        assert result.exit_code == 1
        assert json.loads(result.output) == {"error": self._refusal()}
        assert _tree(cfg.data_root) == before


@pytest.mark.usefixtures("wiki_enabled")
class TestWikiSynthesize:
    def test_no_pages_prints_message(self, mock_svc, isolated_env, monkeypatch):
        monkeypatch.setattr("lilbee.wiki.generation.generate_synthesis_pages", lambda *a, **kw: [])
        result = runner.invoke(app, ["wiki", "synthesize"])
        assert result.exit_code == 0
        assert "No synthesis pages" in result.output

    def test_prints_generated_paths(self, mock_svc, isolated_env, monkeypatch):
        out = isolated_env / "wiki" / "synthesis" / "typing.md"
        monkeypatch.setattr(
            "lilbee.wiki.generation.generate_synthesis_pages", lambda *a, **kw: [out]
        )
        result = runner.invoke(app, ["wiki", "synthesize"])
        assert result.exit_code == 0
        assert "typing.md" in result.output

    def test_json_output(self, mock_svc, isolated_env, monkeypatch):
        cfg.json_mode = True
        out = isolated_env / "wiki" / "synthesis" / "typing.md"
        monkeypatch.setattr(
            "lilbee.wiki.generation.generate_synthesis_pages", lambda *a, **kw: [out]
        )
        result = runner.invoke(app, ["--json", "wiki", "synthesize"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["command"] == "wiki_synthesize"
        assert data["count"] == 1
        assert data["stats"]["pages_generated"] == 0

    def test_prints_what_the_gates_did(self, mock_svc, isolated_env, monkeypatch):
        monkeypatch.setattr("lilbee.wiki.generation.generate_synthesis_pages", lambda *a, **kw: [])
        result = runner.invoke(app, ["wiki", "synthesize"])
        assert result.exit_code == 0
        assert "No synthesis pages" in result.output
        assert "0 published, 0 drafted, 0 markers, 0/0 citations verified" in result.output

    def test_wiki_disabled_exits_nonzero(self, mock_svc, isolated_env):
        cfg.wiki = False
        result = runner.invoke(app, ["wiki", "synthesize"])
        assert result.exit_code == 1
        assert msg.CMD_WIKI_DISABLED in result.output

    def test_wiki_disabled_json_mode_exits_nonzero(self, mock_svc, isolated_env):
        """A --json error envelope with exit 0 read as success to every script."""
        cfg.wiki = False
        cfg.json_mode = True
        result = runner.invoke(app, ["--json", "wiki", "synthesize"])
        assert result.exit_code == 1
        data = json.loads(result.output)
        assert data["error"] == msg.CMD_WIKI_DISABLED


@pytest.mark.usefixtures("wiki_enabled")
class TestWikiBuild:
    def _stub_extraction(self, monkeypatch):
        fake_extractor = MagicMock()
        fake_extractor.extract.return_value = []
        monkeypatch.setattr(
            "lilbee.wiki.generation.get_entity_extractor",
            lambda *a, **kw: fake_extractor,
        )
        return fake_extractor

    def test_no_pages_prints_message(self, mock_svc, isolated_env, monkeypatch):
        monkeypatch.setattr(
            "lilbee.wiki.run_full_build",
            lambda *a, **kw: _stub_build_summary([], 0),
        )
        result = runner.invoke(app, ["wiki", "build"])
        assert result.exit_code == 0
        assert "No concept or entity pages" in result.output

    @pytest.mark.parametrize("command", ["build", "update"])
    def test_a_build_with_no_pages_exits_1_with_the_error(
        self, mock_svc, isolated_env, monkeypatch, command
    ):
        def fail(*a, **kw):
            raise _real_wiki_build_error()

        monkeypatch.setattr("lilbee.wiki.run_full_build", fail)
        result = runner.invoke(app, ["wiki", command])
        assert result.exit_code == 1
        assert "Error:" in result.output
        assert " ".join(result.output.split()) == f"Error: {_real_wiki_build_error()}"

    @pytest.mark.parametrize(
        ("command", "target"),
        [
            (["wiki", "synthesize"], "lilbee.wiki.run_full_synthesize"),
            (["wiki", "generate", "ford"], "lilbee.wiki.lazy.generate_stub_page"),
        ],
    )
    def test_synthesize_and_generate_with_no_pages_exit_1_with_the_error(
        self, mock_svc, isolated_env, monkeypatch, command, target
    ):
        def fail(*a, **kw):
            raise _real_wiki_build_error()

        monkeypatch.setattr(target, fail)
        result = runner.invoke(app, command)
        assert result.exit_code == 1
        assert " ".join(result.output.split()) == f"Error: {_real_wiki_build_error()}"

    def test_a_build_with_no_pages_gives_the_error_as_json(
        self, mock_svc, isolated_env, monkeypatch
    ):
        def fail(*a, **kw):
            raise _real_wiki_build_error()

        cfg.json_mode = True
        monkeypatch.setattr("lilbee.wiki.run_full_build", fail)
        result = runner.invoke(app, ["--json", "wiki", "build"])
        assert result.exit_code == 1
        assert json.loads(result.output) == {"error": str(_real_wiki_build_error())}

    @pytest.mark.parametrize("command", ["build", "update"])
    def test_a_build_that_lost_some_pages_exits_1_with_the_count(
        self, mock_svc, isolated_env, monkeypatch, command
    ):
        monkeypatch.setattr(
            "lilbee.wiki.run_full_build", lambda *a, **kw: _partial_build_summary("ford.md")
        )
        result = runner.invoke(app, ["wiki", command])
        assert result.exit_code == 1
        assert "ford.md" in result.output
        assert result.output.rstrip().endswith(_PARTIAL_BUILD_ERROR)

    def test_a_build_that_lost_some_pages_gives_the_count_as_json(
        self, mock_svc, isolated_env, monkeypatch
    ):
        cfg.json_mode = True
        monkeypatch.setattr(
            "lilbee.wiki.run_full_build", lambda *a, **kw: _partial_build_summary("ford.md")
        )
        result = runner.invoke(app, ["--json", "wiki", "build"])
        assert result.exit_code == 1
        data = json.loads(result.output)
        assert data["paths"] == ["ford.md"]
        assert data["stats"]["pages_failed"] == 2
        assert data["stats"]["last_model_failure"] == "The chat model is not running"

    @pytest.mark.parametrize("command", ["build", "update"])
    def test_the_build_runs_with_the_config_the_command_loaded(
        self, mock_svc, isolated_env, monkeypatch, command
    ):
        received: list[tuple] = []

        def record(*args, **kwargs):
            received.append(args)
            return _stub_build_summary([], 0)

        monkeypatch.setattr("lilbee.wiki.run_full_build", record)
        result = runner.invoke(app, ["wiki", command])
        assert result.exit_code == 0
        assert len(received) == 1
        assert received[0][0] is cfg

    def test_a_synthesize_that_lost_some_pages_exits_1_with_the_count(
        self, mock_svc, isolated_env, monkeypatch
    ):
        summary = _partial_build_summary("typing.md")
        del summary["entities"]
        monkeypatch.setattr("lilbee.wiki.run_full_synthesize", lambda *a, **kw: summary)
        result = runner.invoke(app, ["wiki", "synthesize"])
        assert result.exit_code == 1
        assert "typing.md" in result.output
        assert result.output.rstrip().endswith(_PARTIAL_BUILD_ERROR)

    def test_a_synthesize_that_lost_some_pages_gives_the_count_as_json(
        self, mock_svc, isolated_env, monkeypatch
    ):
        cfg.json_mode = True
        summary = _partial_build_summary("typing.md")
        del summary["entities"]
        monkeypatch.setattr("lilbee.wiki.run_full_synthesize", lambda *a, **kw: summary)
        result = runner.invoke(app, ["--json", "wiki", "synthesize"])
        assert result.exit_code == 1
        assert json.loads(result.output)["stats"]["pages_failed"] == 2

    @pytest.mark.parametrize(
        ("path", "lost", "concept_calls", "lines"),
        [
            (None, 1, (), "1 of 1 page could not be written."),
            ("ford.md", 1, (), "1 of 2 pages could not be written."),
            (
                "ford.md",
                0,
                (False, True),
                "Concepts could not be extracted from 1 of 2 sources.",
            ),
        ],
    )
    def test_the_failure_lines_name_their_counts(
        self, mock_svc, isolated_env, monkeypatch, path, lost, concept_calls, lines
    ):
        summary = _partial_build_summary(path, lost, concept_calls)
        monkeypatch.setattr("lilbee.wiki.run_full_build", lambda *a, **kw: summary)
        result = runner.invoke(app, ["wiki", "build"])
        assert result.exit_code == 1
        assert result.output.rstrip().endswith(
            f"Error: {lines}\nLast error: The chat model is not running."
        )

    def test_a_failed_concept_call_gives_its_counts_as_json(
        self, mock_svc, isolated_env, monkeypatch
    ):
        cfg.json_mode = True
        summary = _partial_build_summary("ford.md", 0, (False, True))
        monkeypatch.setattr("lilbee.wiki.run_full_build", lambda *a, **kw: summary)
        result = runner.invoke(app, ["--json", "wiki", "build"])
        assert result.exit_code == 1
        stats = json.loads(result.output)["stats"]
        assert (stats["concept_sources"], stats["concept_sources_failed"]) == (2, 1)

    def test_the_gates_line_carries_the_lost_pages(self, mock_svc, isolated_env, monkeypatch):
        monkeypatch.setattr(
            "lilbee.wiki.run_full_build", lambda *a, **kw: _partial_build_summary("ford.md")
        )
        result = runner.invoke(app, ["wiki", "build"])
        output = " ".join(result.output.split())
        assert "citations verified, 2 of 3 pages could not be written" in output

    def test_prints_generated_paths(self, mock_svc, isolated_env, monkeypatch):
        out = isolated_env / "wiki" / "concepts" / "braking.md"
        monkeypatch.setattr(
            "lilbee.wiki.run_full_build",
            lambda *a, **kw: _stub_build_summary([str(out)], 1),
        )
        result = runner.invoke(app, ["wiki", "build"])
        assert result.exit_code == 0
        assert "braking.md" in result.output

    def test_json_output(self, mock_svc, isolated_env, monkeypatch):
        cfg.json_mode = True
        out = isolated_env / "wiki" / "entities" / "henry-ford.md"
        monkeypatch.setattr(
            "lilbee.wiki.run_full_build",
            lambda *a, **kw: _stub_build_summary([str(out)], 1),
        )
        result = runner.invoke(app, ["--json", "wiki", "build"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["command"] == "wiki_build"
        assert data["count"] == 1
        assert data["entities"] == 0
        assert data["stats"] == BuildStats().as_dict()

    def test_prints_what_the_gates_did(self, mock_svc, isolated_env, monkeypatch):
        """Every build reports its gate outcomes, including a run that published nothing.

        The three gate counts differ, so the labels have to match the counters
        they name. At one apiece the line reads the same however the fields are
        wired, and a summary that swapped published with drafted would pass."""
        stats = BuildStats()
        stats.record_published("wiki/concepts/braking.md", 2)
        stats.record_drafted()
        stats.record_drafted()
        stats.record_pending_marker()
        stats.record_pending_marker()
        stats.record_pending_marker()
        stats.record_citations(rendered=2, dropped=1)
        monkeypatch.setattr(
            "lilbee.wiki.run_full_build",
            lambda *a, **kw: {"paths": [], "entities": 0, "count": 0, "stats": stats.as_dict()},
        )
        result = runner.invoke(app, ["wiki", "build"])
        assert result.exit_code == 0
        assert "No concept or entity pages" in result.output
        assert "1 published, 2 drafted, 3 markers, 2/3 citations verified" in result.output

    def test_status_counts_all_content_pages(self, mock_svc, isolated_env):
        """wiki status pages counts every content subdir (1 summary + 2 concepts),
        not summaries+drafts; the pending draft is excluded."""
        mock_svc.store.get_citations_for_wiki.return_value = []
        wiki_root = cfg.data_root / cfg.wiki_dir
        (wiki_root / "summaries").mkdir(parents=True)
        (wiki_root / "summaries" / "s.md").write_text("x")
        (wiki_root / "concepts").mkdir(parents=True)
        (wiki_root / "concepts" / "c1.md").write_text("x")
        (wiki_root / "concepts" / "c2.md").write_text("x")
        (wiki_root / "drafts").mkdir(parents=True)
        (wiki_root / "drafts" / "d.md").write_text("x")
        result = runner.invoke(app, ["--json", "wiki", "status"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["pages"] == 3
        assert data["drafts"] == 1

    def test_update_reruns_build(self, mock_svc, isolated_env, monkeypatch):
        """wiki update currently delegates to wiki build (see bb-he8o for smarter version)."""
        monkeypatch.setattr(
            "lilbee.wiki.run_full_build",
            lambda *a, **kw: _stub_build_summary([], 0),
        )
        result = runner.invoke(app, ["wiki", "update"])
        assert result.exit_code == 0
        assert "No concept or entity pages" in result.output

    def test_update_json_names_its_own_command(self, mock_svc, isolated_env, monkeypatch):
        """A script keying on the command field has to be able to tell the two
        apart, and the MCP tool already reports wiki_update."""
        cfg.json_mode = True
        monkeypatch.setattr(
            "lilbee.wiki.run_full_build",
            lambda *a, **kw: _stub_build_summary([], 0),
        )
        result = runner.invoke(app, ["--json", "wiki", "update"])
        assert result.exit_code == 0
        assert json.loads(result.output)["command"] == "wiki_update"

    def test_update_refuses_when_the_wiki_is_disabled(self, mock_svc, isolated_env):
        cfg.wiki = False
        result = runner.invoke(app, ["wiki", "update"])
        assert result.exit_code == 1
        assert msg.CMD_WIKI_DISABLED in result.output

    def test_collects_chunks_from_every_source(self, mock_svc, isolated_env, monkeypatch):
        """wiki_build pulls chunks for every tracked source, not just the first."""
        mock_svc.store.get_sources.return_value = [
            {"filename": "a.txt"},
            {"filename": "b.txt"},
        ]
        chunk_calls: list[str] = []

        def fake_chunks(source: str, source_type: SourceType) -> list:
            chunk_calls.append(source)
            return []

        mock_svc.store.get_chunks_by_source.side_effect = fake_chunks
        self._stub_extraction(monkeypatch)
        monkeypatch.setattr("lilbee.wiki.generation.build_wiki", lambda *a, **kw: [])
        monkeypatch.setattr("lilbee.wiki.generation.update_wiki_index", lambda *a, **kw: None)
        monkeypatch.setattr("lilbee.wiki.generation.append_wiki_log", lambda *a, **kw: None)
        result = runner.invoke(app, ["wiki", "build"])
        assert result.exit_code == 0
        assert chunk_calls == ["a.txt", "b.txt"]

    def test_wiki_disabled_exits_nonzero(self, mock_svc, isolated_env):
        cfg.wiki = False
        result = runner.invoke(app, ["wiki", "build"])
        assert result.exit_code == 1
        assert msg.CMD_WIKI_DISABLED in result.output

    def test_dry_run_skips_build_wiki_and_shows_candidates(
        self, mock_svc, isolated_env, monkeypatch
    ):
        """``--dry-run`` prints the extraction candidates and never
        invokes ``build_wiki``. The page builder is stubbed to raise so
        any call surfaces as a test failure."""
        from lilbee.wiki.entity_extractor import EntityKind, ExtractedEntity
        from lilbee.wiki.entity_extractor.base import ChunkRef

        mock_svc.store.get_sources.return_value = []
        extractor = self._stub_extraction(monkeypatch)
        extractor.extract.return_value = [
            ExtractedEntity(
                slug="chevrolet",
                kind=EntityKind.ENTITY,
                label="Chevrolet",
                type_hint="ORG",
                chunk_refs=(ChunkRef(source="a.md", chunk_index=0),),
            ),
        ]

        def build_boom(*a, **kw):
            raise AssertionError("build_wiki must not run in --dry-run")

        # Patch the impl, not the re-export: `run_full_build` resolves
        # `build_wiki` from `lilbee.wiki.generation`, so a dry-run regression that
        # accidentally fell through to the build path would only trip a
        # boom installed there.
        monkeypatch.setattr("lilbee.wiki.generation.build_wiki", build_boom)
        result = runner.invoke(app, ["wiki", "build", "--dry-run"])
        assert result.exit_code == 0
        assert "chevrolet" in result.output
        assert "dry-run" in result.output.lower()
        assert "No LLM calls were made" in result.output

    def test_dry_run_json_output(self, mock_svc, isolated_env, monkeypatch):
        from lilbee.wiki.entity_extractor import EntityKind, ExtractedEntity
        from lilbee.wiki.entity_extractor.base import ChunkRef

        cfg.json_mode = True
        mock_svc.store.get_sources.return_value = []
        extractor = self._stub_extraction(monkeypatch)
        extractor.extract.return_value = [
            ExtractedEntity(
                slug="x",
                kind=EntityKind.CONCEPT,
                label="x",
                type_hint="noun_phrase",
                chunk_refs=(
                    ChunkRef(source="a.md", chunk_index=0),
                    ChunkRef(source="b.md", chunk_index=3),
                ),
            ),
        ]

        def build_boom(*a, **kw):
            raise AssertionError("build_wiki must not run in --dry-run")

        # Patch the impl, not the re-export: `run_full_build` resolves
        # `build_wiki` from `lilbee.wiki.generation`, so a dry-run regression that
        # accidentally fell through to the build path would only trip a
        # boom installed there.
        monkeypatch.setattr("lilbee.wiki.generation.build_wiki", build_boom)
        result = runner.invoke(app, ["--json", "wiki", "build", "--dry-run"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["command"] == "wiki_build"
        assert data["dry_run"] is True
        assert data["count"] == 1
        assert data["entities"][0]["slug"] == "x"
        assert data["entities"][0]["mentions"] == 2
        assert sorted(data["entities"][0]["sources"]) == ["a.md", "b.md"]

    def test_dry_run_with_no_candidates_prints_empty_note(
        self, mock_svc, isolated_env, monkeypatch
    ):
        mock_svc.store.get_sources.return_value = []
        self._stub_extraction(monkeypatch)
        result = runner.invoke(app, ["wiki", "build", "--dry-run"])
        assert result.exit_code == 0
        assert "No candidate entities" in result.output

    def test_dry_run_collects_chunks_from_each_source(self, mock_svc, isolated_env, monkeypatch):
        """Dry-run iterates every tracked source to feed the entity extractor."""
        mock_svc.store.get_sources.return_value = [
            {"filename": "a.txt"},
            {"filename": "b.txt"},
        ]
        chunk_calls: list[str] = []

        def fake_chunks(source: str, source_type: SourceType) -> list:
            chunk_calls.append(source)
            return []

        mock_svc.store.get_chunks_by_source.side_effect = fake_chunks
        self._stub_extraction(monkeypatch)
        result = runner.invoke(app, ["wiki", "build", "--dry-run"])
        assert result.exit_code == 0
        assert chunk_calls == ["a.txt", "b.txt"]


def _citation_row(**overrides: object) -> dict:
    """A citation record with every field the renderers read."""
    return {
        "wiki_source": "wiki/summaries/doc.md",
        "wiki_chunk_index": 0,
        "citation_key": "src1",
        "claim_type": "fact",
        "source_filename": "doc.md",
        "source_hash": "abc",
        "page_start": 0,
        "page_end": 0,
        "line_start": 1,
        "line_end": 10,
        "excerpt": "Python supports typing.",
        "created_at": "2026-01-01",
        **overrides,
    }


class TestSigintCancel:
    """Ctrl-C stops a build at a boundary instead of dropping it mid-page."""

    @pytest.fixture
    def quits(self, monkeypatch) -> list[str]:
        """Record the force quits instead of ending the test process."""
        seen: list[str] = []
        monkeypatch.setattr(svc_mod, "force_quit", lambda: seen.append("scope"))
        monkeypatch.setattr(svc_mod, "force_quit_from_handler", lambda: seen.append("handler"))
        return seen

    def test_a_second_sigint_force_quits_once_the_scope_has_unwound(self, quits) -> None:
        from lilbee.runtime.cancellation import sigint_cancel

        previous = signal.getsignal(signal.SIGINT)
        with pytest.raises(KeyboardInterrupt), sigint_cancel():
            signal.raise_signal(signal.SIGINT)
            try:
                signal.raise_signal(signal.SIGINT)
            finally:
                assert quits == []
        assert quits == ["scope"]
        assert signal.getsignal(signal.SIGINT) is previous

    def test_a_third_sigint_force_quits_from_the_handler(self, quits) -> None:
        from lilbee.runtime.cancellation import sigint_cancel

        with sigint_cancel():
            signal.raise_signal(signal.SIGINT)
            with pytest.raises(KeyboardInterrupt):
                signal.raise_signal(signal.SIGINT)
            # A raise here would end the test worker.
            with contextlib.suppress(KeyboardInterrupt):
                signal.raise_signal(signal.SIGINT)
            assert quits == ["handler"]

    def test_the_first_sigint_stops_the_bound_run(self) -> None:
        from lilbee.runtime.cancellation import sigint_cancel

        stops: list[str] = []
        with sigint_cancel() as token:
            token.bind_run(lambda: stops.append("stop"))
            signal.raise_signal(signal.SIGINT)
        assert stops == ["stop"]

    def test_a_second_sigint_during_a_run_interrupts_it_from_its_wait(self, quits) -> None:
        """The handler raises nothing in a run, so no raise lands in a lock wait of the start."""
        from lilbee.runtime.cancellation import sigint_cancel

        with sigint_cancel() as token:
            token.bind_run(lambda: None)
            signal.raise_signal(signal.SIGINT)
            assert not token.interrupted
            signal.raise_signal(signal.SIGINT)
            assert token.interrupted
            assert quits == []
        assert quits == ["scope"]

    def test_a_new_run_starts_with_no_interrupt(self) -> None:
        from lilbee.runtime.cancellation import SignalFlag

        token = SignalFlag()
        token.bind_run(lambda: None)
        token.interrupt()
        token.unbind_run()
        token.bind_run(lambda: None)
        assert not token.interrupted

    def test_a_second_sigint_after_the_run_lets_the_wind_down_finish(self, quits) -> None:
        from lilbee.runtime.cancellation import sigint_cancel

        wound_down: list[str] = []
        with sigint_cancel() as token:
            token.bind_run(lambda: None)
            signal.raise_signal(signal.SIGINT)
            token.unbind_run()
            signal.raise_signal(signal.SIGINT)
            wound_down.append("rollback")
            assert quits == []
        assert wound_down == ["rollback"]
        assert quits == ["scope"]

    def test_a_third_sigint_in_the_wind_down_force_quits_from_the_handler(self, quits) -> None:
        from lilbee.runtime.cancellation import sigint_cancel

        with sigint_cancel() as token:
            token.unbind_run()
            for _ in range(3):
                signal.raise_signal(signal.SIGINT)
            assert quits == ["handler"]

    def test_one_sigint_never_force_quits(self, quits) -> None:
        from lilbee.runtime.cancellation import sigint_cancel

        with sigint_cancel():
            signal.raise_signal(signal.SIGINT)
        assert quits == []

    def test_the_token_is_set_when_sigint_arrives(self) -> None:

        from lilbee.runtime.cancellation import sigint_cancel

        with sigint_cancel() as token:
            assert not token.is_set()
            signal.raise_signal(signal.SIGINT)
            assert token.is_set(), "SIGINT did not reach the cancel token"

    def test_the_token_is_a_plain_flag_not_an_event(self) -> None:
        import threading as _threading

        from lilbee.runtime.cancellation import sigint_cancel

        with sigint_cancel() as token:
            assert not isinstance(token, _threading.Event)

    def test_the_handler_records_without_an_event_or_a_lock(self, monkeypatch) -> None:
        import threading as _threading

        from lilbee.runtime.cancellation import sigint_cancel

        def _forbidden(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("the SIGINT handler took a lock")

        with sigint_cancel() as token:
            handler = signal.getsignal(signal.SIGINT)
            monkeypatch.setattr(_threading.Event, "set", _forbidden)
            monkeypatch.setattr(_threading.Condition, "__enter__", _forbidden)
            monkeypatch.setattr(_threading, "Lock", _forbidden)
            monkeypatch.setattr(_threading, "RLock", _forbidden)
            handler(signal.SIGINT, None)
            monkeypatch.undo()
            assert token.is_set()

    def test_the_handler_stays_installed_after_the_first_sigint(self) -> None:
        from lilbee.runtime.cancellation import sigint_cancel

        with sigint_cancel():
            scoped = signal.getsignal(signal.SIGINT)
            signal.raise_signal(signal.SIGINT)
            assert signal.getsignal(signal.SIGINT) is scoped

    def test_the_handler_never_changes_signal_handlers(self, monkeypatch, quits) -> None:
        from lilbee.runtime.cancellation import sigint_cancel

        with sigint_cancel() as token:
            handler = signal.getsignal(signal.SIGINT)

            def _forbidden(*_args: object, **_kwargs: object) -> None:
                raise AssertionError("the SIGINT handler called signal.signal")

            monkeypatch.setattr(signal, "signal", _forbidden)
            handler(signal.SIGINT, None)
            with pytest.raises(KeyboardInterrupt):
                handler(signal.SIGINT, None)
            monkeypatch.undo()
            assert token.is_set()

    def test_a_second_sigint_reaches_the_scoped_handler_and_interrupts(self, quits) -> None:
        """A pass that ignores the token must still be interruptible."""
        from lilbee.runtime.cancellation import sigint_cancel

        outer_calls: list[int] = []

        def outer(signum: int, _frame: object) -> None:
            outer_calls.append(signum)

        original = signal.signal(signal.SIGINT, outer)
        try:
            with sigint_cancel() as token:
                signal.raise_signal(signal.SIGINT)
                assert token.is_set()
                with pytest.raises(KeyboardInterrupt):
                    signal.raise_signal(signal.SIGINT)
            assert outer_calls == []
        finally:
            signal.signal(signal.SIGINT, original)

    def test_the_previous_handler_is_restored_after_a_fired_scope(self) -> None:
        from lilbee.runtime.cancellation import sigint_cancel

        previous = signal.getsignal(signal.SIGINT)
        with sigint_cancel():
            signal.raise_signal(signal.SIGINT)
        assert signal.getsignal(signal.SIGINT) is previous

    def test_the_previous_handler_is_restored_when_the_body_raises(self) -> None:
        from lilbee.runtime.cancellation import sigint_cancel

        previous = signal.getsignal(signal.SIGINT)
        with pytest.raises(RuntimeError, match="boom"), sigint_cancel():
            raise RuntimeError("boom")
        assert signal.getsignal(signal.SIGINT) is previous

    def test_off_the_main_thread_it_installs_no_handler(self) -> None:
        """signal.signal raises off the main thread (xdist workers run there),
        so the token is simply never set and Ctrl-C keeps its default."""
        import threading as _threading

        from lilbee.runtime.cancellation import sigint_cancel

        result: dict[str, object] = {}

        def worker() -> None:
            before = signal.getsignal(signal.SIGINT)
            with sigint_cancel() as token:
                result["token_set"] = token.is_set()
                result["handler_untouched"] = signal.getsignal(signal.SIGINT) is before

        thread = _threading.Thread(target=worker)
        thread.start()
        thread.join(timeout=5)
        assert result["token_set"] is False
        assert result["handler_untouched"] is True

    def test_the_previous_handler_is_restored_on_exit(self) -> None:

        from lilbee.runtime.cancellation import sigint_cancel

        previous = signal.getsignal(signal.SIGINT)
        with sigint_cancel():
            pass
        assert signal.getsignal(signal.SIGINT) is previous

    @staticmethod
    def _left_thread(release: threading.Event, *, pooled: bool = False) -> threading.Thread:
        """A thread that waits for *release*, as a stuck worker of a run does.

        *pooled* starts it as a pool worker from a daemon thread, as the run's
        thread does: the worker is a daemon thread that the exit still joins.
        """
        if not pooled:
            thread = threading.Thread(target=release.wait)
            thread.start()
            return thread
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        submitter = threading.Thread(target=pool.submit, args=(release.wait,), daemon=True)
        submitter.start()
        submitter.join(timeout=5)
        pool.shutdown(wait=False)
        (worker,) = pool._threads
        assert worker.daemon
        return worker

    @pytest.mark.parametrize("pooled", [False, True])
    def test_a_sigint_after_a_cancel_force_quits_while_a_left_thread_lives(
        self, monkeypatch, pooled: bool
    ) -> None:
        from lilbee.runtime.cancellation import sigint_cancel

        class _Quit(Exception):
            pass

        def _quit() -> None:
            raise _Quit

        monkeypatch.setattr(svc_mod, "force_quit_from_handler", _quit)
        outer_calls: list[int] = []
        original = signal.signal(signal.SIGINT, lambda signum, _frame: outer_calls.append(signum))
        release = threading.Event()
        try:
            with sigint_cancel():
                signal.raise_signal(signal.SIGINT)
                thread = self._left_thread(release, pooled=pooled)
            with pytest.raises(_Quit):
                signal.raise_signal(signal.SIGINT)
            assert outer_calls == []
        finally:
            signal.signal(signal.SIGINT, original)
            release.set()
        thread.join(timeout=5)

    def test_a_sigint_after_the_left_thread_ends_goes_to_the_previous_handler(self, quits) -> None:
        from lilbee.runtime.cancellation import sigint_cancel

        outer_calls: list[int] = []
        original = signal.signal(signal.SIGINT, lambda signum, _frame: outer_calls.append(signum))
        release = threading.Event()
        try:
            with sigint_cancel():
                signal.raise_signal(signal.SIGINT)
                thread = self._left_thread(release)
            release.set()
            thread.join(timeout=5)
            signal.raise_signal(signal.SIGINT)
            assert outer_calls == [signal.SIGINT]
            assert quits == []
        finally:
            signal.signal(signal.SIGINT, original)

    def test_a_thread_left_by_an_uncancelled_scope_keeps_the_previous_handler(self) -> None:
        from lilbee.runtime.cancellation import sigint_cancel

        previous = signal.getsignal(signal.SIGINT)
        release = threading.Event()
        with sigint_cancel():
            thread = self._left_thread(release)
        release.set()
        thread.join(timeout=5)
        assert signal.getsignal(signal.SIGINT) is previous


class TestWikiRunProgress:
    """Build, update and synthesize show the events every other surface consumes."""

    @staticmethod
    def _emitting_run(seen: list):
        """Stand-in for a wiki run that records and exercises its progress callback."""

        def run(config=None, on_progress=noop_callback, cancel=None):
            seen.append(on_progress)
            on_progress(EventType.WIKI_PHASE, WikiPhaseEvent(phase=WikiPhase.GENERATE, total=2))
            on_progress(
                EventType.WIKI_PAGE,
                WikiPageEvent(label="a.md", pages=1, current=1, total=2),
            )
            on_progress(EventType.CRAWL_DONE, CrawlDoneEvent(pages_crawled=0, files_written=0))
            return _stub_build_summary([], 0)

        return run

    @pytest.mark.parametrize(
        ("command", "target"),
        [
            (["wiki", "build"], "lilbee.wiki.run_full_build"),
            (["wiki", "update"], "lilbee.wiki.run_full_build"),
            (["wiki", "synthesize"], "lilbee.wiki.run_full_synthesize"),
        ],
    )
    @pytest.mark.usefixtures("wiki_enabled")
    def test_the_run_receives_a_reporting_callback(
        self, mock_svc, isolated_env, monkeypatch, command, target
    ):
        """A run issuing one LLM call per source used to print nothing until it ended."""
        seen: list = []
        monkeypatch.setattr(target, self._emitting_run(seen))
        result = runner.invoke(app, command)
        assert result.exit_code == 0
        assert seen and seen[0] is not noop_callback

    @pytest.mark.parametrize(
        ("command", "target"),
        [
            (["wiki", "build"], "lilbee.wiki.run_full_build"),
            (["wiki", "update"], "lilbee.wiki.run_full_build"),
            (["wiki", "synthesize"], "lilbee.wiki.run_full_synthesize"),
        ],
    )
    @pytest.mark.usefixtures("wiki_enabled")
    def test_the_run_receives_a_cancel_token(
        self, mock_svc, isolated_env, monkeypatch, command, target
    ):
        """Without one, Ctrl-C drops the pass mid-page instead of at a boundary."""
        seen: list = []

        def run(config=None, on_progress=noop_callback, cancel=None):
            seen.append(cancel)
            return _stub_build_summary([], 0)

        monkeypatch.setattr(target, run)
        result = runner.invoke(app, command)
        assert result.exit_code == 0
        assert seen and seen[0] is not None, f"{command} ran the wiki with no cancel token"

    @pytest.mark.parametrize(
        ("command", "target"),
        [
            (["wiki", "build"], "lilbee.wiki.run_full_build"),
            (["wiki", "synthesize"], "lilbee.wiki.run_full_synthesize"),
        ],
    )
    @pytest.mark.usefixtures("wiki_enabled")
    def test_a_force_quit_follows_the_close_of_the_spinner(
        self, mock_svc, isolated_env, monkeypatch, command, target
    ):
        """The spinner hides the cursor, and its close shows it again."""
        steps: list[str] = []
        real_stop = Progress.stop

        def stop(progress: Progress) -> None:
            real_stop(progress)
            steps.append("spinner closed")

        def run(config=None, on_progress=noop_callback, cancel=None):
            # Two signals that arrive together are one handler call, so the presses wait.
            press_ctrl_c_in_a_run(cancel)
            press_ctrl_c_in_a_run()
            # The run is still going when the second Ctrl+C lands, as a stuck run is.
            deadline = time.monotonic() + 10
            while not cancel.interrupted:
                assert time.monotonic() < deadline, "the second Ctrl+C never interrupted the run"
                time.sleep(0.01)

        monkeypatch.setattr(Progress, "stop", stop)
        monkeypatch.setattr(svc_mod, "force_quit", lambda: steps.append("force quit"))
        monkeypatch.setattr(target, run)
        result = runner.invoke(app, command)
        assert result.exit_code == 130
        assert steps == ["spinner closed", "force quit"]

    @pytest.mark.usefixtures("wiki_enabled")
    def test_json_mode_leaves_stdout_a_single_document(self, mock_svc, isolated_env, monkeypatch):
        """FORCE_COLOR makes rich treat the captured stream as a terminal. The
        spinner emits nothing to a non-terminal, so without it the suppression
        this test is named for is unobservable and the flag could be dropped."""
        monkeypatch.setenv("FORCE_COLOR", "1")
        cfg.json_mode = True
        monkeypatch.setattr("lilbee.wiki.run_full_build", self._emitting_run([]))
        result = runner.invoke(app, ["--json", "wiki", "build"])
        assert result.exit_code == 0
        assert json.loads(result.output)["command"] == "wiki_build"

    @pytest.mark.usefixtures("wiki_enabled")
    def test_the_spinner_line_follows_the_run_events(self, mock_svc, isolated_env, monkeypatch):
        lines: list[str] = []
        real_update = Progress.update

        def update(progress: Progress, task_id, *args, **kwargs):
            if "description" in kwargs:
                lines.append(kwargs["description"])
            return real_update(progress, task_id, *args, **kwargs)

        monkeypatch.setattr(Progress, "update", update)
        monkeypatch.setattr("lilbee.wiki.run_full_build", self._emitting_run([]))
        result = runner.invoke(app, ["wiki", "build"])
        assert result.exit_code == 0
        assert lines == ["generate... (0/2)", "a.md (1/2)"]


class TestWikiBrowseCommands:
    """``wiki list`` and ``wiki read`` mirror the HTTP and MCP browse surface."""

    @staticmethod
    def _write_page(root: Path) -> None:
        page_dir = root / "wiki" / "entities"
        page_dir.mkdir(parents=True)
        (page_dir / "chevrolet.md").write_text(
            "---\ntitle: Chevrolet\nsource_count: 2\n"
            "generated_at: 2026-01-02T03:04:05+00:00\n---\n\n# Chevrolet\n\nBody text.\n"
        )

    def test_list_empty(self, mock_svc, isolated_env):
        cfg.wiki_dir = "wiki"
        result = runner.invoke(app, ["wiki", "list"])
        assert result.exit_code == 0
        assert "No wiki pages found" in result.output

    def test_list_shows_pages(self, mock_svc, isolated_env):
        cfg.wiki_dir = "wiki"
        self._write_page(isolated_env)
        result = runner.invoke(app, ["wiki", "list"])
        assert result.exit_code == 0
        assert "chevrolet" in result.output

    def test_list_json_output(self, mock_svc, isolated_env):
        cfg.wiki_dir = "wiki"
        cfg.json_mode = True
        self._write_page(isolated_env)
        result = runner.invoke(app, ["--json", "wiki", "list"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["command"] == "wiki_list"
        assert data["total"] == 1
        assert data["pages"][0]["slug"] == "entities/chevrolet"

    def test_read_prints_markdown(self, mock_svc, isolated_env):
        cfg.wiki_dir = "wiki"
        self._write_page(isolated_env)
        result = runner.invoke(app, ["wiki", "read", "entities/chevrolet"])
        assert result.exit_code == 0
        assert "Body text." in result.output

    def test_read_prints_links_and_brackets_as_written(self, mock_svc, isolated_env):
        """Page content is markdown: link text and a stray ``[/x]`` print as written."""
        cfg.wiki_dir = "wiki"
        page_dir = isolated_env / "wiki" / "entities"
        page_dir.mkdir(parents=True)
        (page_dir / "guide.md").write_text(
            "---\ntitle: Guide\n---\n\nSee [docs](docs/guide.md) and [/x].\n",
            encoding="utf-8",
        )
        result = runner.invoke(app, ["wiki", "read", "entities/guide"])
        assert result.exit_code == 0, result.output
        assert "See [docs](docs/guide.md) and [/x]." in result.output

    def test_read_json_output(self, mock_svc, isolated_env):
        cfg.wiki_dir = "wiki"
        cfg.json_mode = True
        self._write_page(isolated_env)
        result = runner.invoke(app, ["--json", "wiki", "read", "entities/chevrolet"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["command"] == "wiki_read"
        assert data["title"] == "Chevrolet"
        assert data["frontmatter"]["source_count"] == 2
        # Unquoted timestamps parse as datetime objects, which json.dumps cannot encode.
        assert data["frontmatter"]["generated_at"] == "2026-01-02T03:04:05+00:00"

    def test_read_missing_page_exits_nonzero(self, mock_svc, isolated_env):
        cfg.wiki_dir = "wiki"
        result = runner.invoke(app, ["wiki", "read", "entities/nope"])
        assert result.exit_code == 1
        assert "not found" in result.output

    def test_read_missing_page_json_error(self, mock_svc, isolated_env):
        cfg.wiki_dir = "wiki"
        cfg.json_mode = True
        result = runner.invoke(app, ["--json", "wiki", "read", "entities/nope"])
        assert result.exit_code == 1
        assert "not found" in json.loads(result.output)["error"]

    def test_read_missing_bracketed_slug_prints_it_literally(self, mock_svc, isolated_env):
        """A user-typed slug must not go through markup."""
        cfg.wiki_dir = "wiki"
        result = runner.invoke(app, ["wiki", "read", "entities/no[pe]"])
        assert result.exit_code == 1
        assert "wiki page not found: entities/no[pe]" in result.output


class TestWikiCitations:
    def test_citations_empty(self, mock_svc):
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = runner.invoke(app, ["wiki", "citations", "wiki/summaries/doc.md"])
        assert result.exit_code == 0
        assert "No citations found" in result.output

    def test_citations_empty_bracketed_path_prints_it_literally(self, mock_svc):
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = runner.invoke(app, ["wiki", "citations", "wiki/summaries/note[draft].md"])
        assert result.exit_code == 0
        assert "No citations found for wiki/summaries/note[draft].md" in result.output

    def test_citations_with_records(self, mock_svc):
        mock_svc.store.get_citations_for_wiki.return_value = [_citation_row()]
        result = runner.invoke(app, ["wiki", "citations", "wiki/summaries/doc.md"])
        assert result.exit_code == 0
        assert "src1" in result.output
        assert "doc.md" in result.output

    def test_citations_title_prints_a_bracketed_path_as_written(self, mock_svc):
        mock_svc.store.get_citations_for_wiki.return_value = [_citation_row()]
        result = runner.invoke(app, ["wiki", "citations", "w/n[red]x.md"])
        assert result.exit_code == 0, result.output
        assert "Citations: w/n[red]x.md" in result.output

    def test_reverse_lookup_title_prints_a_bracketed_source_as_written(self, mock_svc):
        mock_svc.store.get_citations_for_source.return_value = [_citation_row()]
        result = runner.invoke(app, ["wiki", "citations", "--source", "d[/x].md"])
        assert result.exit_code == 0, result.output
        assert "Pages citing: d[/x].md" in result.output

    def test_citations_long_excerpt_truncated(self, mock_svc):
        long_excerpt = "A" * 80
        mock_svc.store.get_citations_for_wiki.return_value = [_citation_row(excerpt=long_excerpt)]
        result = runner.invoke(app, ["wiki", "citations", "wiki/summaries/doc.md"])
        assert result.exit_code == 0
        # Full 80-char excerpt should not appear: truncated by code or Rich
        assert long_excerpt not in result.output

    def test_citations_json_output(self, mock_svc):
        cfg.json_mode = True
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = runner.invoke(app, ["--json", "wiki", "citations", "wiki/summaries/doc.md"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["command"] == "wiki_citations"
        assert data["total"] == 0

    def test_reverse_lookup_lists_pages_citing_a_source(self, mock_svc):
        mock_svc.store.get_citations_for_source.return_value = [_citation_row()]
        result = runner.invoke(app, ["wiki", "citations", "--source", "doc.md"])
        assert result.exit_code == 0
        assert "Pages citing" in result.output
        assert "summaries" in result.output
        mock_svc.store.get_citations_for_wiki.assert_not_called()

    def test_reverse_lookup_json_output(self, mock_svc):
        cfg.json_mode = True
        mock_svc.store.get_citations_for_source.return_value = [_citation_row()]
        result = runner.invoke(app, ["--json", "wiki", "citations", "--source", "doc.md"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["source"] == "doc.md"
        assert data["total"] == 1

    @pytest.mark.parametrize(
        "args",
        [[], ["wiki/summaries/doc.md", "--source", "doc.md"]],
        ids=["neither", "both"],
    )
    def test_ambiguous_direction_exits_nonzero(self, mock_svc, args):
        result = runner.invoke(app, ["wiki", "citations", *args])
        assert result.exit_code == 1
        assert "not both" in result.output

    def test_ambiguous_direction_json_error(self, mock_svc):
        cfg.json_mode = True
        result = runner.invoke(app, ["--json", "wiki", "citations"])
        assert result.exit_code == 1
        assert "not both" in json.loads(result.output)["error"]


class TestWikiStatus:
    def test_status_no_wiki_dir(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        result = runner.invoke(app, ["wiki", "status"])
        assert result.exit_code == 0
        assert "does not exist" in result.output
        # Sync only generates under wiki_auto_update, so point at the explicit build.
        assert "wiki build" in result.output

    def test_status_with_pages(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        (isolated_env / "wiki" / "summaries").mkdir(parents=True)
        (isolated_env / "wiki" / "summaries" / "a.md").write_text("content")
        (isolated_env / "wiki" / "drafts").mkdir(parents=True)
        (isolated_env / "wiki" / "drafts" / "b.md").write_text("content")
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = runner.invoke(app, ["wiki", "status"])
        assert result.exit_code == 0
        assert "1" in result.output  # summaries count

    def test_status_reports_lint_issues(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        (isolated_env / "wiki" / "summaries").mkdir(parents=True)
        (isolated_env / "wiki" / "summaries" / "a.md").write_text("content")
        mock_svc.store.get_citations_for_wiki.return_value = []
        with mock.patch(
            "lilbee.wiki.lint.lint_all",
            return_value=mock.MagicMock(error_count=2, warning_count=1),
        ):
            result = runner.invoke(app, ["wiki", "status"])
        assert result.exit_code == 0
        assert "error(s)" in result.output and "warning(s)" in result.output

    def test_status_json_output(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        cfg.json_mode = True
        result = runner.invoke(app, ["--json", "wiki", "status"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "wiki_enabled" in data
        assert data["pages"] == 0

    def test_status_json_with_pages(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        cfg.json_mode = True
        (isolated_env / "wiki" / "summaries").mkdir(parents=True)
        (isolated_env / "wiki" / "summaries" / "a.md").write_text("content")
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = runner.invoke(app, ["--json", "wiki", "status"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["summaries"] == 1
        assert data["drafts"] == 0

    def test_status_all_clean(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        (isolated_env / "wiki" / "summaries").mkdir(parents=True)
        (isolated_env / "wiki" / "summaries" / "a.md").write_text(
            "> Cited.[^src1]\n\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: doc.md, lines 1-5\n"
        )
        mock_svc.store.get_citations_for_wiki.return_value = []
        result = runner.invoke(app, ["wiki", "status"])
        assert result.exit_code == 0
        assert "all clean" in result.output

    def test_status_wiki_disabled(self, mock_svc, isolated_env):
        cfg.wiki = False
        cfg.wiki_dir = "wiki"
        result = runner.invoke(app, ["wiki", "status"])
        assert result.exit_code == 0
        assert "disabled" in result.output

    def test_status_disabled_does_not_lint_a_leftover_tree(self, mock_svc, isolated_env):
        """A disabled wiki reports the disabled state, like the HTTP and MCP surfaces."""
        cfg.wiki = False
        cfg.wiki_dir = "wiki"
        (isolated_env / "wiki" / "summaries").mkdir(parents=True)
        (isolated_env / "wiki" / "summaries" / "leftover.md").write_text("content")
        with mock.patch("lilbee.wiki.lint.lint_all") as lint_all:
            result = runner.invoke(app, ["wiki", "status"])
        assert result.exit_code == 0
        assert "disabled" in result.output
        lint_all.assert_not_called()

    def test_status_json_disabled_keeps_the_enabled_shape(self, mock_svc, isolated_env):
        cfg.wiki = False
        cfg.wiki_dir = "wiki"
        cfg.json_mode = True
        (isolated_env / "wiki" / "summaries").mkdir(parents=True)
        result = runner.invoke(app, ["--json", "wiki", "status"])
        assert result.exit_code == 0
        assert json.loads(result.output) == {
            "wiki_enabled": False,
            "summaries": 0,
            "drafts": 0,
            "pages": 0,
            "lint_errors": 0,
            "lint_warnings": 0,
        }

    def test_status_reports_a_missing_tree_on_an_enabled_wiki(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "never-built"
        result = runner.invoke(app, ["wiki", "status"])
        assert result.exit_code == 0
        assert "does not exist yet" in result.output


class TestWikiIndexAndGenerate:
    """The index is free and explicit; generating a page costs one call."""

    def test_index_reports_what_the_corpus_names(self, mock_svc, isolated_env):
        cfg.wiki = True
        with mock.patch("lilbee.wiki.stubs.refresh_stub_index", return_value={"a": 1, "b": 2}):
            result = runner.invoke(app, ["wiki", "index"])
        assert result.exit_code == 0
        assert "2 page" in result.output

    def test_index_refuses_when_the_wiki_is_disabled(self, mock_svc, isolated_env):
        cfg.wiki = False
        with mock.patch("lilbee.wiki.stubs.refresh_stub_index") as refresh:
            result = runner.invoke(app, ["wiki", "index"])
        assert result.exit_code == 1
        refresh.assert_not_called()

    def test_index_json_output(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.json_mode = True
        # Three, not one: this is the scripted surface, and with a single entry
        # the count reads the same as a hardcoded 1 whatever the corpus holds.
        with mock.patch(
            "lilbee.wiki.stubs.refresh_stub_index", return_value={"a": 1, "b": 2, "c": 3}
        ):
            result = runner.invoke(app, ["--json", "wiki", "index"])
        assert json.loads(result.output)["entries"] == 3

    def test_generate_writes_the_page(self, mock_svc, isolated_env):
        cfg.wiki = True
        with mock.patch("lilbee.wiki.lazy.generate_stub_page", return_value=Path("w/ford.md")):
            result = runner.invoke(app, ["wiki", "generate", "ford"])
        assert result.exit_code == 0
        assert "ford.md" in result.output

    def test_generate_reports_an_unknown_slug(self, mock_svc, isolated_env):
        from lilbee.wiki.lazy import UnknownStubError

        cfg.wiki = True
        with mock.patch(
            "lilbee.wiki.lazy.generate_stub_page", side_effect=UnknownStubError("no indexed page")
        ):
            result = runner.invoke(app, ["wiki", "generate", "nope"])
        assert result.exit_code == 1
        assert "no indexed page" in result.output

    def test_generate_reports_a_stale_index_entry(self, mock_svc, isolated_env):
        """Its sources are gone, so there is nothing to write and the exit code
        must say so rather than reporting a page that was never created."""
        cfg.wiki = True
        with mock.patch("lilbee.wiki.lazy.generate_stub_page", return_value=None):
            result = runner.invoke(app, ["wiki", "generate", "ford"])
        assert result.exit_code == 1
        assert "sources are gone" in result.output

    def _index_greywick(self, mock_svc, *, sources_indexed: bool) -> None:
        from lilbee.data.store import SearchChunk
        from lilbee.providers.base import ChatResult, FinishReason
        from lilbee.wiki.entity_extractor import EntityKind
        from lilbee.wiki.stubs import WikiStub, save_stub_index

        cfg.wiki = True
        save_stub_index(
            {
                "greywick": WikiStub(
                    slug="greywick",
                    label="Greywick",
                    kind=EntityKind.ENTITY,
                    type_hint="PLACE",
                    source_mentions=(("a.md", 1),),
                    chunk_refs=(("a.md", 0),),
                )
            }
        )
        chunk = SearchChunk(
            source="a.md",
            content_type="text",
            chunk_type="raw",
            page_start=0,
            page_end=0,
            line_start=0,
            line_end=0,
            chunk="Greywick is a pier.",
            chunk_index=0,
            vector=[0.1] * cfg.embedding_dim,
        )
        store = mock_svc.store
        store.source_paths.side_effect = lambda ids: {i: i for i in ids}
        store.get_chunks_by_source.side_effect = lambda name, source_type: (
            [chunk] if sources_indexed and name == "a.md" else []
        )
        mock_svc.provider.get_capabilities.return_value = []
        mock_svc.provider.chat.return_value = ChatResult(
            text="# Greywick\n\nGreywick is a pier on the coast.\n",
            tool_calls=(),
            finish_reason=FinishReason.STOP,
        )

    def test_generate_with_no_valid_citation_does_not_blame_the_index(self, mock_svc, isolated_env):
        self._index_greywick(mock_svc, sources_indexed=True)
        result = runner.invoke(app, ["wiki", "generate", "greywick"])
        output = " ".join(result.output.split())
        assert result.exit_code == 1
        assert str(NoValidCitationError("greywick")) in output
        assert "wiki index" not in output
        assert "sources are gone" not in output

    def test_generate_with_no_valid_citation_reports_json_error(self, mock_svc, isolated_env):
        self._index_greywick(mock_svc, sources_indexed=True)
        result = runner.invoke(app, ["--json", "wiki", "generate", "greywick"])
        assert result.exit_code == 1
        error = json.loads(result.output)["error"]
        assert error == str(NoValidCitationError("greywick"))
        assert "wiki index" not in error

    def test_generate_with_the_sources_gone_keeps_its_message(self, mock_svc, isolated_env):
        self._index_greywick(mock_svc, sources_indexed=False)
        result = runner.invoke(app, ["wiki", "generate", "greywick"])
        assert result.exit_code == 1
        assert " ".join(result.output.split()) == (
            "Nothing left in the index for greywick; its sources are gone. "
            "Run `lilbee wiki index` to refresh."
        )
        mock_svc.provider.chat.assert_not_called()

    def test_generate_json_output_carries_the_read_slug(self, mock_svc, isolated_env):
        """`wiki read` addresses pages by section, so the JSON slug must be
        the sectioned form, not the bare form the caller typed."""
        cfg.wiki = True
        cfg.json_mode = True
        page = cfg.data_root / cfg.wiki_dir / "entities" / "ford.md"
        with mock.patch("lilbee.wiki.lazy.generate_stub_page", return_value=page):
            result = runner.invoke(app, ["--json", "wiki", "generate", "ford"])
        data = json.loads(result.output)
        assert data["command"] == "wiki_generate"
        assert data["slug"] == "entities/ford"
        assert data["path"] == str(page)

    @pytest.mark.parametrize(
        ("side_effect", "return_value", "needle"),
        [(None, None, "sources are gone"), ("unknown", None, "no indexed page")],
        ids=["stale-entry", "unknown-slug"],
    )
    def test_generate_failures_are_json_errors_in_json_mode(
        self, mock_svc, isolated_env, side_effect, return_value, needle
    ):
        from lilbee.wiki.lazy import UnknownStubError

        cfg.wiki = True
        cfg.json_mode = True
        patched = mock.patch(
            "lilbee.wiki.lazy.generate_stub_page",
            side_effect=UnknownStubError("no indexed page") if side_effect else None,
            return_value=return_value,
        )
        with patched:
            result = runner.invoke(app, ["--json", "wiki", "generate", "ford"])
        assert result.exit_code == 1
        assert needle in json.loads(result.output)["error"]

    def test_generate_refuses_when_the_wiki_is_disabled(self, mock_svc, isolated_env):
        cfg.wiki = False
        with mock.patch("lilbee.wiki.lazy.generate_stub_page") as gen:
            result = runner.invoke(app, ["wiki", "generate", "ford"])
        assert result.exit_code == 1
        gen.assert_not_called()


class TestWikiWipe:
    """``wiki wipe`` deletes generated pages and rows, and stays available with
    the wiki disabled: turning the setting off is when the leftovers matter."""

    @pytest.fixture
    def mock_wipe(self):
        from lilbee.wiki.wipe import WipeReport

        with mock.patch("lilbee.wiki.wipe.wipe_wiki") as patched:
            patched.return_value = WipeReport(pages_removed=3, sources_cleared=3, rows_deleted=True)
            yield patched

    @pytest.mark.parametrize("wiki_enabled", [True, False], ids=["enabled", "disabled"])
    def test_wipes_whether_or_not_the_wiki_is_enabled(
        self, mock_svc, isolated_env, mock_wipe, wiki_enabled
    ):
        cfg.wiki = wiki_enabled
        result = runner.invoke(app, ["wiki", "wipe", "--yes"])
        assert result.exit_code == 0
        assert "3 pages" in result.output
        mock_wipe.assert_called_once()

    def test_prompt_declined_wipes_nothing(self, mock_svc, isolated_env, mock_wipe):
        result = runner.invoke(app, ["wiki", "wipe"], input="n\n")
        assert result.exit_code == 0
        assert "Aborted" in result.output
        mock_wipe.assert_not_called()

    def test_prompt_accepted_wipes(self, mock_svc, isolated_env, mock_wipe):
        result = runner.invoke(app, ["wiki", "wipe"], input="y\n")
        assert result.exit_code == 0
        mock_wipe.assert_called_once()

    def test_json_mode_requires_yes(self, mock_svc, isolated_env, mock_wipe):
        """Nothing can prompt in JSON mode, so an unconfirmed wipe must refuse
        rather than delete on the strength of a scripted call."""
        cfg.json_mode = True
        result = runner.invoke(app, ["--json", "wiki", "wipe"])
        assert result.exit_code == 1
        assert json.loads(result.output)["error"] == msg.CMD_WIKI_WIPE_NEEDS_YES
        mock_wipe.assert_not_called()

    def test_json_output(self, mock_svc, isolated_env, mock_wipe):
        cfg.json_mode = True
        result = runner.invoke(app, ["--json", "wiki", "wipe", "--yes"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["command"] == "wiki_wipe"
        assert data["pages_removed"] == 3
        assert data["rows_deleted"] is True

    def test_failed_row_delete_exits_non_zero(self, mock_svc, isolated_env, mock_wipe):
        """A wipe that left the rows behind is a failure, not a success with a note."""
        from lilbee.wiki.wipe import WipeReport

        mock_wipe.return_value = WipeReport(pages_removed=3, sources_cleared=3, rows_deleted=False)
        result = runner.invoke(app, ["wiki", "wipe", "--yes"])
        assert result.exit_code == 1

    def test_the_warning_prints_a_bracketed_wiki_dir_literally(
        self, mock_svc, isolated_env, mock_wipe
    ):
        """The warning names the user-configured wiki path, unbroken at any width."""
        cfg.wiki_dir = "wiki-" + "x" * 90 + "[draft]"
        result = runner.invoke(app, ["wiki", "wipe"], input="n\n")
        assert result.exit_code == 0
        assert cfg.wiki_dir in result.output
        mock_wipe.assert_not_called()


class TestWikiPrune:
    def test_prune_no_pages(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        with mock.patch("lilbee.wiki.prune.prune_wiki") as mock_prune:
            from lilbee.wiki.prune import PruneReport

            mock_prune.return_value = PruneReport()
            result = runner.invoke(app, ["wiki", "prune"])
        assert result.exit_code == 0
        assert "No pages pruned" in result.output

    def test_prune_json_output(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        cfg.json_mode = True
        with mock.patch("lilbee.wiki.prune.prune_wiki") as mock_prune:
            from lilbee.wiki.prune import PruneReport

            mock_prune.return_value = PruneReport()
            result = runner.invoke(app, ["--json", "wiki", "prune"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["command"] == "wiki_prune"
        assert data["archived"] == 0

    def test_prune_json_reports_reconciled_rows(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        cfg.json_mode = True
        with mock.patch("lilbee.wiki.prune.prune_wiki") as mock_prune:
            from lilbee.wiki.prune import PruneAction, PruneRecord, PruneReport

            mock_prune.return_value = PruneReport(
                records=[
                    PruneRecord(
                        wiki_source="wiki/concepts/gone.md",
                        action=PruneAction.RECONCILED,
                        reason="indexed rows without a page on disk",
                    )
                ]
            )
            result = runner.invoke(app, ["--json", "wiki", "prune"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["reconciled"] == 1
        assert data["archived"] == 0

    def test_prune_refuses_when_the_wiki_is_disabled(self, mock_svc, isolated_env):
        """prune archives pages and rewrites the index; HTTP 404s it when the
        wiki is off, so the CLI must refuse too instead of mutating the tree."""
        cfg.wiki = False
        cfg.wiki_dir = "wiki"
        with mock.patch("lilbee.wiki.prune.prune_wiki") as mock_prune:
            result = runner.invoke(app, ["wiki", "prune"])
        assert result.exit_code == 1
        assert msg.CMD_WIKI_DISABLED in result.output
        mock_prune.assert_not_called()

    def test_prune_with_records(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        with mock.patch("lilbee.wiki.prune.prune_wiki") as mock_prune:
            from lilbee.wiki.prune import PruneAction, PruneRecord, PruneReport

            report = PruneReport()
            report.records = [
                PruneRecord(
                    wiki_source="wiki/summaries/old.md",
                    action=PruneAction.ARCHIVED,
                    reason="all sources deleted",
                ),
            ]
            mock_prune.return_value = report
            result = runner.invoke(app, ["wiki", "prune"])
        assert result.exit_code == 0
        assert "old.md" in result.output


class TestWikiDraftsCli:
    """Phase B1/D: ``wiki drafts list / diff / accept / reject`` CLI surface."""

    def _seed(self, isolated_env: Path) -> Path:
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        summaries = isolated_env / "wiki" / "summaries"
        summaries.mkdir(parents=True)
        (summaries / "x.md").write_text("old body\n", encoding="utf-8")
        # Written after the published page, as a drift regen would: accept
        # refuses a draft its published counterpart has already outrun.
        drafts = isolated_env / "wiki" / "drafts"
        drafts.mkdir(parents=True)
        (drafts / "x.md").write_text(
            "<!-- DRIFT: 25% content changed - flagged for human review -->\n\n"
            "---\nfaithfulness_score: 0.8\n---\n\n# X\n\nnew body\n",
            encoding="utf-8",
        )
        return isolated_env

    def _seed_slug(self, isolated_env: Path, slug: str) -> Path:
        """Like :meth:`_seed`, but the draft's slug is *slug*."""
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        summaries = isolated_env / "wiki" / "summaries"
        summaries.mkdir(parents=True, exist_ok=True)
        (summaries / f"{slug}.md").write_text("old body\n", encoding="utf-8")
        drafts = isolated_env / "wiki" / "drafts"
        drafts.mkdir(parents=True, exist_ok=True)
        (drafts / f"{slug}.md").write_text("new body\n", encoding="utf-8")
        return isolated_env

    def test_list_no_drafts(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        result = runner.invoke(app, ["wiki", "drafts", "list"])
        assert result.exit_code == 0
        assert "No drafts pending review" in result.output

    def test_list_renders_table(self, mock_svc, isolated_env):
        self._seed(isolated_env)
        result = runner.invoke(app, ["wiki", "drafts", "list"])
        assert result.exit_code == 0
        assert "x" in result.output
        assert "25%" in result.output or "0.8" in result.output

    def test_list_json_output(self, mock_svc, isolated_env):
        self._seed(isolated_env)
        cfg.json_mode = True
        result = runner.invoke(app, ["--json", "wiki", "drafts", "list"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["command"] == "wiki_drafts_list"
        assert data["total"] == 1

    def test_diff_shows_unified_diff(self, mock_svc, isolated_env):
        self._seed(isolated_env)
        result = runner.invoke(app, ["wiki", "drafts", "diff", "x"])
        assert result.exit_code == 0
        assert "-old body" in result.output
        assert "+new body" in result.output

    def test_diff_prints_bracketed_lines_as_written(self, mock_svc, isolated_env):
        self._seed_slug(isolated_env, "y")
        (isolated_env / "wiki" / "drafts" / "y.md").write_text(
            "new [red]body[/x]\n", encoding="utf-8"
        )
        result = runner.invoke(app, ["wiki", "drafts", "diff", "y"])
        assert result.exit_code == 0, result.output
        assert "+new [red]body[/x]" in result.output

    def test_diff_json_output(self, mock_svc, isolated_env):
        self._seed(isolated_env)
        cfg.json_mode = True
        result = runner.invoke(app, ["--json", "wiki", "drafts", "diff", "x"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["command"] == "wiki_drafts_diff"

    def test_diff_missing_slug_exits_nonzero(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        result = runner.invoke(app, ["wiki", "drafts", "diff", "missing"])
        assert result.exit_code == 1
        assert "not found" in result.output

    def test_diff_missing_bracketed_slug_prints_it_literally(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        result = runner.invoke(app, ["wiki", "drafts", "diff", "mis[sing]"])
        assert result.exit_code == 1
        assert "draft not found: mis[sing]" in result.output

    def test_diff_missing_slug_json_error(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        cfg.json_mode = True
        result = runner.invoke(app, ["--json", "wiki", "drafts", "diff", "missing"])
        assert result.exit_code == 1
        data = json.loads(result.output)
        assert "error" in data

    def test_diff_traversal_slug_generic_error_no_path_leak(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        with mock.patch(
            "lilbee.wiki.drafts.diff_draft",
            side_effect=PathTraversalError(
                f"Path escapes allowed directory: {isolated_env}/secret.md"
            ),
        ):
            result = runner.invoke(app, ["wiki", "drafts", "diff", "anything"])
        assert result.exit_code == 1
        assert "invalid draft slug" in result.output
        assert str(isolated_env) not in result.output

    def test_diff_traversal_slug_json_mode_generic_error(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        with mock.patch(
            "lilbee.wiki.drafts.diff_draft",
            side_effect=PathTraversalError(
                f"Path escapes allowed directory: {isolated_env}/secret.md"
            ),
        ):
            result = runner.invoke(app, ["--json", "wiki", "drafts", "diff", "anything"])
        assert result.exit_code == 1
        assert json.loads(result.output) == {"error": "invalid draft slug"}
        assert str(isolated_env) not in result.output

    def test_accept_traversal_slug_generic_error_no_path_leak(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        with mock.patch(
            "lilbee.wiki.drafts.accept_draft",
            side_effect=PathTraversalError(
                f"Path escapes allowed directory: {isolated_env}/secret.md"
            ),
        ):
            result = runner.invoke(app, ["wiki", "drafts", "accept", "anything"])
        assert result.exit_code == 1
        assert "invalid draft slug" in result.output
        assert str(isolated_env) not in result.output

    def test_reject_traversal_slug_generic_error_no_path_leak(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        with mock.patch(
            "lilbee.wiki.drafts.reject_draft",
            side_effect=PathTraversalError(
                f"Path escapes allowed directory: {isolated_env}/secret.md"
            ),
        ):
            result = runner.invoke(app, ["wiki", "drafts", "reject", "anything"])
        assert result.exit_code == 1
        assert "invalid draft slug" in result.output
        assert str(isolated_env) not in result.output

    def test_accept_indexing_valueerror_is_not_masked(self, mock_svc, isolated_env):
        # A non-traversal ValueError from re-indexing must not be reported as
        # "invalid draft slug" (only PathTraversalError gets the generic mapping).
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        with mock.patch(
            "lilbee.wiki.drafts.accept_draft",
            side_effect=ValueError("Vector dimension mismatch: expected 768, got 1024"),
        ):
            result = runner.invoke(app, ["wiki", "drafts", "accept", "real-slug"])
        assert "invalid draft slug" not in result.output

    def test_accept_moves_draft_into_published(self, mock_svc, isolated_env):
        self._seed(isolated_env)
        with mock.patch("lilbee.wiki.drafts.index_wiki_page", return_value=2):
            result = runner.invoke(app, ["wiki", "drafts", "accept", "x"])
        assert result.exit_code == 0
        assert "Accepted" in result.output
        assert not (isolated_env / "wiki" / "drafts" / "x.md").exists()

    def test_accept_bracketed_slug_prints_it_literally(self, mock_svc, isolated_env):
        """A user-typed slug must not go through markup."""
        self._seed_slug(isolated_env, "x[red]")
        with mock.patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            result = runner.invoke(app, ["wiki", "drafts", "accept", "x[red]"])
        assert result.exit_code == 0, result.output
        assert "Accepted x[red]" in result.output

    def test_accept_json_output(self, mock_svc, isolated_env):
        self._seed(isolated_env)
        cfg.json_mode = True
        with mock.patch("lilbee.wiki.drafts.index_wiki_page", return_value=2):
            result = runner.invoke(app, ["--json", "wiki", "drafts", "accept", "x"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["command"] == "wiki_drafts_accept"
        assert data["slug"] == "x"

    def test_accept_missing_slug_exits_nonzero(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        result = runner.invoke(app, ["wiki", "drafts", "accept", "missing"])
        assert result.exit_code == 1

    def test_accept_missing_slug_json_error(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        cfg.json_mode = True
        result = runner.invoke(app, ["--json", "wiki", "drafts", "accept", "missing"])
        assert result.exit_code == 1
        data = json.loads(result.output)
        assert "error" in data

    def test_accept_refuses_when_the_wiki_is_disabled(self, mock_svc, isolated_env):
        self._seed(isolated_env)
        cfg.wiki = False
        with mock.patch("lilbee.wiki.drafts.accept_draft") as accept:
            result = runner.invoke(app, ["wiki", "drafts", "accept", "x"])
        assert result.exit_code == 1
        assert msg.CMD_WIKI_DISABLED in result.output
        accept.assert_not_called()

    def test_reject_refuses_when_the_wiki_is_disabled(self, mock_svc, isolated_env):
        self._seed(isolated_env)
        cfg.wiki = False
        result = runner.invoke(app, ["wiki", "drafts", "reject", "x"])
        assert result.exit_code == 1
        assert msg.CMD_WIKI_DISABLED in result.output
        assert (isolated_env / "wiki" / "drafts" / "x.md").exists()

    def test_list_still_reads_when_the_wiki_is_disabled(self, mock_svc, isolated_env):
        """CLI reads stay available on a disabled wiki; only CLI writers are gated."""
        self._seed(isolated_env)
        cfg.wiki = False
        result = runner.invoke(app, ["wiki", "drafts", "list"])
        assert result.exit_code == 0
        assert "x" in result.output

    def test_accept_stale_draft_exits_nonzero(self, mock_svc, isolated_env):
        """A published page newer than the draft means a later build already
        regenerated it; accepting would silently overwrite that."""
        self._seed(isolated_env)
        from lilbee.wiki.drafts import StaleDraftError

        with mock.patch(
            "lilbee.wiki.drafts.accept_draft",
            side_effect=StaleDraftError("published page for x is newer than the draft"),
        ):
            result = runner.invoke(app, ["wiki", "drafts", "accept", "x"])
        assert result.exit_code == 1
        assert "newer than the draft" in result.output

    def test_accept_stale_draft_json_error(self, mock_svc, isolated_env):
        self._seed(isolated_env)
        cfg.json_mode = True
        from lilbee.wiki.drafts import StaleDraftError

        with mock.patch(
            "lilbee.wiki.drafts.accept_draft",
            side_effect=StaleDraftError("published page for x is newer than the draft"),
        ):
            result = runner.invoke(app, ["--json", "wiki", "drafts", "accept", "x"])
        assert result.exit_code == 1
        assert "newer than the draft" in json.loads(result.output)["error"]

    def test_reject_deletes_draft(self, mock_svc, isolated_env):
        self._seed(isolated_env)
        result = runner.invoke(app, ["wiki", "drafts", "reject", "x"])
        assert result.exit_code == 0
        assert "Rejected" in result.output
        assert not (isolated_env / "wiki" / "drafts" / "x.md").exists()

    def test_reject_bracketed_slug_prints_it_literally(self, mock_svc, isolated_env):
        self._seed_slug(isolated_env, "x[red]")
        result = runner.invoke(app, ["wiki", "drafts", "reject", "x[red]"])
        assert result.exit_code == 0, result.output
        assert "Rejected x[red]" in result.output

    def test_reject_json_output(self, mock_svc, isolated_env):
        self._seed(isolated_env)
        cfg.json_mode = True
        result = runner.invoke(app, ["--json", "wiki", "drafts", "reject", "x"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["command"] == "wiki_drafts_reject"

    def test_reject_missing_slug_exits_nonzero(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        result = runner.invoke(app, ["wiki", "drafts", "reject", "missing"])
        assert result.exit_code == 1

    def test_reject_missing_slug_json_error(self, mock_svc, isolated_env):
        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        cfg.json_mode = True
        result = runner.invoke(app, ["--json", "wiki", "drafts", "reject", "missing"])
        assert result.exit_code == 1
        data = json.loads(result.output)
        assert "error" in data


class TestCrawlProgressCallback:
    def test_crawl_page_event(self):
        """Crawl progress callback handles CrawlPageEvent."""
        from lilbee.runtime.progress import CrawlPageEvent

        event = CrawlPageEvent(url="https://example.com", current=3, total=10)
        # The callback in commands.py checks isinstance(data, CrawlPageEvent)
        assert event.current == 3
        assert event.total == 10

    def test_crawl_callback_wrong_type_raises(self):
        """Crawl progress callback raises TypeError for non-CrawlPageEvent."""
        # Simulate what _make_callback does
        from unittest.mock import MagicMock

        from lilbee.runtime.progress import EventType, FileStartEvent

        MagicMock()

        def on_progress(event_type, data):
            if event_type == EventType.CRAWL_PAGE and not isinstance(data, CrawlPageEvent):
                raise TypeError(f"Expected CrawlPageEvent, got {type(data).__name__}")

        from lilbee.runtime.progress import CrawlPageEvent

        bad_event = FileStartEvent(file="x", total_files=1, current_file=1)
        with pytest.raises(TypeError, match="Expected CrawlPageEvent"):
            on_progress(EventType.CRAWL_PAGE, bad_event)

    @mock.patch("lilbee.crawler.crawl_and_save", new_callable=AsyncMock)
    def test_crawl_callback_wrong_type_real_code(self, mock_crawl, isolated_env):
        """Exercise the real _make_callback with a bad event type."""
        from lilbee.cli.commands.ingest_sync import _crawl_urls_blocking
        from lilbee.runtime.progress import EventType, FileStartEvent

        async def _fake_crawl(url, **kwargs):
            cb = kwargs.get("on_progress")
            if cb:
                # Send wrong type for CRAWL_PAGE event
                cb(EventType.CRAWL_PAGE, FileStartEvent(file="x", total_files=1, current_file=1))
            return []

        mock_crawl.side_effect = _fake_crawl
        with pytest.raises(TypeError, match="Expected CrawlPageEvent"):
            _crawl_urls_blocking(
                ["https://example.com"],
                crawl=False,
                depth=None,
                max_pages=None,
                cancel_event=SignalFlag(),
            )


class TestLoginCommand:
    def test_login_already_logged_in_decline(self):
        """Login when already logged in and user declines."""
        with (
            mock.patch("huggingface_hub.login"),
            mock.patch("huggingface_hub.get_token", return_value="existing-token"),
            mock.patch("webbrowser.open"),
        ):
            result = runner.invoke(app, ["login"], input="n\n")
            assert result.exit_code == 0
            assert "Already logged in" in result.output

    def test_login_already_logged_in_confirm_logs_in_again(self):
        """Answering yes to "Log in again?" goes on to take and use a new token."""
        with (
            mock.patch("huggingface_hub.login") as mock_hf_login,
            mock.patch("huggingface_hub.get_token", return_value="existing-token"),
            mock.patch("webbrowser.open") as opened,
        ):
            result = runner.invoke(app, ["login", "--open"], input="y\nhf_new_token_456\n")
            assert result.exit_code == 0, result.output
            assert "Already logged in" in result.output
            assert "Logged in!" in result.output
            opened.assert_called_once()
            assert mock_hf_login.call_args.kwargs["token"] == "hf_new_token_456"

    @pytest.mark.parametrize(
        ("flags", "on_terminal", "browser_opens"),
        [
            ([], False, False),
            ([], True, True),
            (["--open"], False, True),
            (["--no-open"], True, False),
        ],
        ids=["no-terminal", "terminal", "open-flag-no-terminal", "no-open-flag-terminal"],
    )
    def test_login_opens_the_browser_by_terminal_or_flag(
        self, monkeypatch, flags, on_terminal, browser_opens
    ):
        monkeypatch.setattr(
            "lilbee.cli.commands.setup.is_interactive_terminal", lambda: on_terminal
        )
        with (
            mock.patch("huggingface_hub.login") as mock_hf_login,
            mock.patch("huggingface_hub.get_token", return_value=None),
            mock.patch("webbrowser.open") as opened,
        ):
            result = runner.invoke(app, ["login", *flags], input="hf_test_token_123\n")
        assert result.exit_code == 0, result.output
        assert "https://huggingface.co/settings/tokens" in result.output
        assert mock_hf_login.call_args.kwargs["token"] == "hf_test_token_123"
        if browser_opens:
            opened.assert_called_once_with("https://huggingface.co/settings/tokens")
        else:
            opened.assert_not_called()

    def test_login_fresh(self):
        """Login with fresh token."""
        with (
            mock.patch("huggingface_hub.login") as mock_hf_login,
            mock.patch("huggingface_hub.get_token", return_value=None),
            mock.patch("webbrowser.open"),
        ):
            result = runner.invoke(app, ["login"], input="hf_test_token_123\n")
            assert result.exit_code == 0
            assert "Logged in" in result.output
            mock_hf_login.assert_called_once()

    @pytest.mark.parametrize("bad", ["hf_fake\nsecret", "hf_fake\x00secret"])
    def test_login_refuses_a_token_that_cannot_be_a_header_value(self, bad):
        with (
            mock.patch("huggingface_hub.login") as mock_hf_login,
            mock.patch("huggingface_hub.get_token", return_value=None),
            mock.patch("webbrowser.open"),
            mock.patch("typer.prompt", return_value=bad),
        ):
            result = runner.invoke(app, ["login"])
        assert result.exit_code == 1
        assert "cannot be sent" in result.output
        assert "secret" not in result.output
        mock_hf_login.assert_not_called()

    def test_login_failure_prints_no_library_text(self):
        echo = ValueError("Illegal header value b'Bearer hf_fakesecret'")
        with (
            mock.patch("huggingface_hub.login", side_effect=echo),
            mock.patch("huggingface_hub.get_token", return_value=None),
            mock.patch("webbrowser.open"),
        ):
            result = runner.invoke(app, ["login"], input="hf_fakesecret\n")
        assert result.exit_code == 1
        assert "Login failed" in result.output
        assert "fakesecret" not in result.output

    def test_login_asks_again_on_an_empty_answer(self):
        with (
            mock.patch("huggingface_hub.login") as mock_hf_login,
            mock.patch("huggingface_hub.get_token", return_value=None),
            mock.patch("webbrowser.open"),
        ):
            result = runner.invoke(app, ["login"], input="\n\nhf_after_empty\n")
        assert result.exit_code == 0, result.output
        assert result.output.count("Paste your HuggingFace token") == 3
        assert "No token provided." not in result.output
        assert mock_hf_login.call_args.kwargs["token"] == "hf_after_empty"

    def test_login_aborts_when_the_input_ends_before_a_token(self):
        with (
            mock.patch("huggingface_hub.login") as mock_hf_login,
            mock.patch("huggingface_hub.get_token", return_value=None),
            mock.patch("webbrowser.open"),
        ):
            result = runner.invoke(app, ["login"], input="")
        assert result.exit_code == 1
        assert "Aborted." in result.output
        assert "No token provided." not in result.output
        mock_hf_login.assert_not_called()

    @pytest.mark.parametrize("blank", ["   ", "\t", " \t "], ids=["spaces", "tab", "mixed"])
    def test_login_refuses_a_blank_answer_the_prompt_accepts(self, blank):
        """The prompt only asks again on an empty answer, so a blank one reaches the check."""
        with (
            mock.patch("huggingface_hub.login") as mock_hf_login,
            mock.patch("huggingface_hub.get_token", return_value=None),
            mock.patch("webbrowser.open"),
        ):
            result = runner.invoke(app, ["login"], input=f"{blank}\n")
        assert result.exit_code == 1
        assert result.stderr.splitlines()[-1] == "No token provided."
        assert "No token provided." not in result.stdout
        mock_hf_login.assert_not_called()


_LOGIN_PAGE_LINE = "HuggingFace token page: https://huggingface.co/settings/tokens"
_LOGIN_HINT_LINE = "Create a token with 'Read' access, then paste it below."
_LOGIN_TOKEN_PROMPT = "Paste your HuggingFace token: "
_LOGIN_ASK_AGAIN = "Log in again? [y/N]:"
_LOGIN_DONE_LINE = "Logged in! Gated models (Mistral, Llama, etc.) are now accessible."
_LOGIN_ASK_LINES = [_LOGIN_PAGE_LINE, _LOGIN_HINT_LINE, "", _LOGIN_TOKEN_PROMPT]


def _run_login(answers: str, *, token_on_file: bool = False, hf_login=None):
    """Run `lilbee login` with the HuggingFace library stubbed; return the result."""
    stored = "hf_old" if token_on_file else None
    with (
        mock.patch("huggingface_hub.login", new=hf_login or mock.Mock()),
        mock.patch("huggingface_hub.get_token", return_value=stored),
        mock.patch("webbrowser.open"),
    ):
        return runner.invoke(app, ["login", "--no-open"], input=answers)


class TestLoginOutput:
    """Each prompt and message of `lilbee login`, and the stream it goes to."""

    def test_a_fresh_login_prints_its_prompts_and_success_line_on_stdout_only(self):
        result = _run_login("hf_good_token\n")
        assert result.exit_code == 0
        assert result.stdout.splitlines() == [*_LOGIN_ASK_LINES, _LOGIN_DONE_LINE]
        assert result.stderr == ""

    def test_a_declined_login_again_stops_after_the_question(self):
        result = _run_login("n\n", token_on_file=True)
        assert result.exit_code == 0
        assert result.stdout.splitlines() == [
            "Already logged in to HuggingFace.",
            f"{_LOGIN_ASK_AGAIN} n",
        ]
        assert result.stderr == ""

    def test_a_confirmed_login_again_goes_on_to_the_token_prompt(self):
        result = _run_login("y\nhf_new\n", token_on_file=True)
        assert result.exit_code == 0
        assert result.stdout.splitlines() == [
            "Already logged in to HuggingFace.",
            f"{_LOGIN_ASK_AGAIN} y",
            *_LOGIN_ASK_LINES,
            _LOGIN_DONE_LINE,
        ]
        assert result.stderr == ""

    def test_a_blank_token_is_reported_on_stderr_and_stdout_has_no_success_line(self):
        result = _run_login("   \n")
        assert result.exit_code == 1
        assert result.stdout.splitlines() == _LOGIN_ASK_LINES
        assert result.stderr.splitlines() == ["No token provided."]

    def test_a_token_that_cannot_be_sent_is_reported_on_stderr(self):
        hf_login = mock.Mock()
        result = _run_login("hf_bad\x00token\n", hf_login=hf_login)
        assert result.exit_code == 1
        assert result.stdout.splitlines() == _LOGIN_ASK_LINES
        assert result.stderr.splitlines() == [
            "The token holds a character that cannot be sent. Copy it again."
        ]
        hf_login.assert_not_called()

    def test_a_failed_login_is_reported_on_stderr_without_the_library_text(self):
        hf_login = mock.Mock(side_effect=ValueError("library says hf_good_token"))
        result = _run_login("hf_good_token\n", hf_login=hf_login)
        assert result.exit_code == 1
        assert result.stdout.splitlines() == _LOGIN_ASK_LINES
        assert result.stderr.splitlines() == ["Login failed. Check the token and try again."]
        assert "hf_good_token" not in result.stdout + result.stderr

    def test_the_token_is_stripped_and_sent_without_git_credential_storage(self):
        hf_login = mock.Mock()
        _run_login("  hf_spaced  \n", hf_login=hf_login)
        hf_login.assert_called_once_with(token="hf_spaced", add_to_git_credential=False)


class TestSyncProgressPrinter:
    def test_file_start_event(self):
        """_sync_progress_printer handles FILE_START event."""
        from lilbee.cli.sync import _sync_progress_printer
        from lilbee.runtime.progress import EventType, FileStartEvent

        con = MagicMock()
        cb = _sync_progress_printer(con)
        cb(EventType.FILE_START, FileStartEvent(file="doc.md", total_files=5, current_file=2))
        con.print.assert_called_once()
        assert "doc.md" in str(con.print.call_args)

    def test_file_start_event_bracketed_path_prints_it_literally(self):
        """A document path with brackets must not go through markup."""
        from lilbee.cli.sync import _sync_progress_printer
        from lilbee.runtime.progress import EventType, FileStartEvent

        con = MagicMock()
        cb = _sync_progress_printer(con)
        cb(
            EventType.FILE_START,
            FileStartEvent(file="note[draft].md", total_files=5, current_file=2),
        )
        printed = con.print.call_args.args[0]
        assert isinstance(printed, Text)
        assert "note[draft].md" in printed.plain

    def test_done_event(self):
        """_sync_progress_printer handles DONE event with summary."""
        from lilbee.cli.sync import _sync_progress_printer
        from lilbee.runtime.progress import EventType, SyncDoneEvent

        con = MagicMock()
        cb = _sync_progress_printer(con)
        cb(EventType.SYNC_DONE, SyncDoneEvent(added=1, updated=0, removed=0, failed=0, unchanged=0))
        con.print.assert_called_once()
        assert "Synced" in str(con.print.call_args)

    def test_file_start_wrong_type_raises(self):
        """_sync_progress_printer raises TypeError for wrong event type."""
        from lilbee.cli.sync import _sync_progress_printer
        from lilbee.runtime.progress import EventType, SyncDoneEvent

        con = MagicMock()
        cb = _sync_progress_printer(con)
        bad = SyncDoneEvent(added=0, updated=0, removed=0, failed=0, unchanged=0)
        with pytest.raises(TypeError, match="Expected FileStartEvent"):
            cb(EventType.FILE_START, bad)

    def test_done_wrong_type_raises(self):
        """_sync_progress_printer raises TypeError for wrong data type on DONE."""
        from lilbee.cli.sync import _sync_progress_printer
        from lilbee.runtime.progress import EventType, FileStartEvent

        con = MagicMock()
        cb = _sync_progress_printer(con)
        with pytest.raises(TypeError, match="Expected SyncDoneEvent"):
            cb(EventType.SYNC_DONE, FileStartEvent(file="x", total_files=1, current_file=1))


class TestChatSyncCallback:
    def test_file_start_updates_status(self):
        """Background sync callback updates status on FILE_START."""
        from lilbee.cli.sync import SyncStatus, _chat_sync_callback
        from lilbee.runtime.progress import EventType, FileStartEvent

        status = SyncStatus()
        cb = _chat_sync_callback(status)
        cb(EventType.FILE_START, FileStartEvent(file="test.md", total_files=3, current_file=1))
        assert "test.md" in status.text

    def test_extract_updates_status(self):
        """Background sync callback updates status on EXTRACT."""
        from lilbee.cli.sync import SyncStatus, _chat_sync_callback
        from lilbee.runtime.progress import EventType, ExtractEvent, OcrBackendUsed

        status = SyncStatus()
        cb = _chat_sync_callback(status)
        event = ExtractEvent(
            file="scan.pdf", page=2, total_pages=5, ocr_backend=OcrBackendUsed.VISION
        )
        cb(EventType.EXTRACT, event)
        assert "Vision OCR" in status.text
        assert "scan.pdf" in status.text

    def test_ocr_start_updates_status(self):
        """Background sync callback names Tesseract, the file and its page count on OCR_START."""
        from lilbee.cli.sync import SyncStatus, _chat_sync_callback
        from lilbee.runtime.progress import EventType, OcrStartEvent

        status = SyncStatus()
        status.pending = 2
        cb = _chat_sync_callback(status)
        cb(EventType.OCR_START, OcrStartEvent(file="scan.pdf", total_pages=212))
        assert status.text == "⟳ Tesseract OCR on scan.pdf (212 pages in the file) (+2 queued)"

    def test_ocr_start_wrong_type_raises(self):
        from lilbee.cli.sync import SyncStatus, _chat_sync_callback
        from lilbee.runtime.progress import EventType, FileStartEvent

        cb = _chat_sync_callback(SyncStatus())
        with pytest.raises(TypeError, match="Expected OcrStartEvent"):
            cb(EventType.OCR_START, FileStartEvent(file="x", total_files=1, current_file=1))

    def test_done_clears_status(self):
        """Background sync callback clears status on DONE."""
        from lilbee.cli.sync import SyncStatus, _chat_sync_callback
        from lilbee.runtime.progress import EventType, SyncDoneEvent

        status = SyncStatus()
        status.text = "something"
        cb = _chat_sync_callback(status)
        with mock.patch("builtins.print"):
            cb(
                EventType.SYNC_DONE,
                SyncDoneEvent(added=2, updated=0, removed=0, failed=0, unchanged=0),
            )
        assert status.text == ""

    def test_file_start_wrong_type_raises(self):
        from lilbee.cli.sync import SyncStatus, _chat_sync_callback
        from lilbee.runtime.progress import EventType, SyncDoneEvent

        status = SyncStatus()
        cb = _chat_sync_callback(status)
        bad = SyncDoneEvent(added=0, updated=0, removed=0, failed=0, unchanged=0)
        with pytest.raises(TypeError, match="Expected FileStartEvent"):
            cb(EventType.FILE_START, bad)

    def test_extract_wrong_type_raises(self):
        from lilbee.cli.sync import SyncStatus, _chat_sync_callback
        from lilbee.runtime.progress import EventType, FileStartEvent

        status = SyncStatus()
        cb = _chat_sync_callback(status)
        with pytest.raises(TypeError, match="Expected ExtractEvent"):
            cb(EventType.EXTRACT, FileStartEvent(file="x", total_files=1, current_file=1))

    def test_done_wrong_type_raises(self):
        from lilbee.cli.sync import SyncStatus, _chat_sync_callback
        from lilbee.runtime.progress import EventType, FileStartEvent

        status = SyncStatus()
        cb = _chat_sync_callback(status)
        with pytest.raises(TypeError, match="Expected SyncDoneEvent"):
            cb(EventType.SYNC_DONE, FileStartEvent(file="x", total_files=1, current_file=1))


class TestTemporaryOcrConfig:
    def test_ocr_timeout_override(self):
        """temporary_ocr_config overrides the effective timeout without mutating cfg."""
        from lilbee.app.ingest import temporary_ocr_config
        from lilbee.data.extract.document import _effective_ocr_timeout

        original = cfg.ocr_timeout
        with temporary_ocr_config(ocr_timeout=99.0):
            assert _effective_ocr_timeout() == 99.0
            assert cfg.ocr_timeout == original  # global cfg is never mutated
        assert _effective_ocr_timeout() == original


class TestSyncResultToJson:
    def test_non_sync_result_raises(self):
        """sync_result_to_json raises TypeError for non-SyncResult input."""
        from lilbee.cli.helpers import sync_result_to_json

        with pytest.raises(TypeError, match="Expected SyncResult"):
            sync_result_to_json("not a SyncResult")


class TestSetupCrawlerCommand:
    """bb-wq8g: 'lilbee setup crawler' installs Chromium."""

    def test_noop_when_already_installed(self):
        with mock.patch("lilbee.cli.commands.setup.chromium_installed", return_value=True):
            result = runner.invoke(app, ["setup", "crawler"])
        assert result.exit_code == 0
        assert "already installed" in result.stdout.lower()

    def test_runs_bootstrap_when_missing(self):
        async def _fake_bootstrap(on_progress=None):
            return None

        with (
            mock.patch("lilbee.cli.commands.setup.chromium_installed", return_value=False),
            mock.patch("lilbee.cli.commands.setup.bootstrap_chromium", new=_fake_bootstrap),
        ):
            result = runner.invoke(app, ["setup", "crawler"])
        assert result.exit_code == 0
        assert "installed" in result.stdout.lower()

    def test_propagates_bootstrap_failure_as_exit_1(self):
        from lilbee.crawler import CrawlerBrowserError

        async def _fake_bootstrap(on_progress=None):
            raise CrawlerBrowserError("offline")

        with (
            mock.patch("lilbee.cli.commands.setup.chromium_installed", return_value=False),
            mock.patch("lilbee.cli.commands.setup.bootstrap_chromium", new=_fake_bootstrap),
        ):
            result = runner.invoke(app, ["setup", "crawler"])
        assert result.exit_code == 1

    def test_already_installed_json_mode(self):
        """--json with chromium present yields already_installed=True."""
        with mock.patch("lilbee.cli.commands.setup.chromium_installed", return_value=True):
            result = runner.invoke(app, ["--json", "setup", "crawler"])
        assert result.exit_code == 0
        assert '"already_installed": true' in result.stdout

    def test_runs_bootstrap_emits_progress_and_json_success(self):
        """--json with missing chromium emits progress via on_progress, then 'installed: true'."""
        from lilbee.runtime.progress import EventType, SetupProgressEvent

        async def _fake_bootstrap(on_progress=None):
            # Exercise the progress-echo and percent-dedup branches.
            assert on_progress is not None
            on_progress(
                EventType.SETUP_PROGRESS,
                SetupProgressEvent(
                    component="chromium",
                    downloaded_bytes=10,
                    total_bytes=100,
                    detail="...",
                ),
            )
            # Same pct again: should not re-emit.
            on_progress(
                EventType.SETUP_PROGRESS,
                SetupProgressEvent(
                    component="chromium",
                    downloaded_bytes=10,
                    total_bytes=100,
                    detail="...",
                ),
            )
            on_progress(
                EventType.SETUP_PROGRESS,
                SetupProgressEvent(
                    component="chromium",
                    downloaded_bytes=50,
                    total_bytes=100,
                    detail="...",
                ),
            )
            # Non-progress events and non-progress payloads must be ignored.
            on_progress(EventType.SETUP_DONE, object())

        with (
            mock.patch("lilbee.cli.commands.setup.chromium_installed", return_value=False),
            mock.patch("lilbee.cli.commands.setup.bootstrap_chromium", new=_fake_bootstrap),
        ):
            result = runner.invoke(app, ["--json", "setup", "crawler"])
        assert result.exit_code == 0
        assert '"installed": true' in result.stdout

    def test_runs_bootstrap_emits_progress_non_json(self):
        """Non-json mode prints 'chromium: NN%' for each new percent."""
        from lilbee.runtime.progress import EventType, SetupProgressEvent

        async def _fake_bootstrap(on_progress=None):
            assert on_progress is not None
            on_progress(
                EventType.SETUP_PROGRESS,
                SetupProgressEvent(
                    component="chromium", downloaded_bytes=10, total_bytes=100, detail="..."
                ),
            )

        with (
            mock.patch("lilbee.cli.commands.setup.chromium_installed", return_value=False),
            mock.patch("lilbee.cli.commands.setup.bootstrap_chromium", new=_fake_bootstrap),
        ):
            result = runner.invoke(app, ["setup", "crawler"])
        assert result.exit_code == 0
        # The progress line goes to stderr; the typer runner mixes stderr into stdout
        # in default mode only when mix_stderr=True, but the echo's side effect runs
        # regardless. We just confirm successful completion here.

    def test_bootstrap_failure_json_mode(self):
        """--json with a bootstrap failure yields error JSON + exit 1."""
        from lilbee.crawler import CrawlerBrowserError

        async def _fake_bootstrap(on_progress=None):
            raise CrawlerBrowserError("offline")

        with (
            mock.patch("lilbee.cli.commands.setup.chromium_installed", return_value=False),
            mock.patch("lilbee.cli.commands.setup.bootstrap_chromium", new=_fake_bootstrap),
        ):
            result = runner.invoke(app, ["--json", "setup", "crawler"])
        assert result.exit_code == 1
        assert '"error"' in result.stdout
        assert "offline" in result.stdout


class TestSelfCheck:
    """`lilbee self-check` spawns a llama-server for each leg via ``_self_check_chat``
    and ``_self_check_embed``. Tests stub the urllib download and those two helpers
    so they don't hit HuggingFace or require a real llama-server binary.
    """

    @staticmethod
    def _patch_self_check(*, chat_text: str = " Paris", embed_dims: int = 768):
        """Patch ``_self_check_chat`` and ``_self_check_embed`` with stub results."""
        return (
            mock.patch(
                "lilbee.cli.commands.setup._self_check_chat",
                return_value=(chat_text, _unknown_device()),
            ),
            mock.patch(
                "lilbee.cli.commands.setup._self_check_embed",
                return_value=(embed_dims, _unknown_device()),
            ),
        )

    def test_download_failure_cleans_temp_dir(self, tmp_path: Path, monkeypatch) -> None:
        import urllib.error
        import urllib.request

        from lilbee.cli.commands import setup

        d = tmp_path / "dl"
        d.mkdir()
        monkeypatch.setattr("tempfile.mkdtemp", lambda *a, **k: str(d))

        def _down(*_a, **_k):
            raise urllib.error.URLError("offline")

        monkeypatch.setattr(urllib.request, "urlopen", _down)
        with pytest.raises(RuntimeError):
            setup._download_self_check_model("repo/x", "f.gguf")
        assert not d.exists()

    def test_a_leg_reclaims_its_fleet_when_the_request_is_interrupted(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        # A SIGTERM handler raises KeyboardInterrupt (below); the leg must tear the
        # fleet down and remove its temp dir on that exception, not orphan them.
        from lilbee.cli.commands import setup

        work = tmp_path / "wd"
        work.mkdir()
        monkeypatch.setattr("tempfile.mkdtemp", lambda *a, **k: str(work))
        fake_swap = mock.MagicMock()
        fake_client = mock.MagicMock()
        fake_client.chat_result.side_effect = KeyboardInterrupt
        monkeypatch.setattr(
            setup, "_self_check_server", lambda *a, **k: (fake_swap, fake_client, work)
        )

        with pytest.raises(KeyboardInterrupt):
            setup._self_check_chat(tmp_path / "chat.gguf", max_tokens=5)

        fake_swap.shutdown.assert_called_once()
        assert not work.exists()

    def test_sigterm_becomes_an_interrupt_and_the_handler_is_restored(self) -> None:
        import sys

        from lilbee.cli.commands import setup

        if sys.platform == "win32":
            pytest.skip("SIGTERM is not delivered on Windows")

        before = signal.getsignal(signal.SIGTERM)
        with pytest.raises(KeyboardInterrupt), setup._teardown_on_sigterm():
            os.kill(os.getpid(), signal.SIGTERM)
        assert signal.getsignal(signal.SIGTERM) is before

    def test_sigterm_handler_converts_to_an_interrupt_without_delivery(self) -> None:
        """Windows registers the handler but never delivers SIGTERM, so the test
        above skips there and the handler body goes unexercised. Drive it directly
        so the conversion that makes teardown run is covered on every platform."""

        from lilbee.cli.commands import setup

        with setup._teardown_on_sigterm():
            handler = signal.getsignal(signal.SIGTERM)
            assert callable(handler)
            with pytest.raises(KeyboardInterrupt):
                handler(signal.SIGTERM, None)

    def test_self_check_server_cleans_work_dir_on_start_failure(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from lilbee.cli.commands import setup
        from lilbee.providers.roles import WorkerRole

        d = tmp_path / "wd"
        d.mkdir()
        model = tmp_path / "model.gguf"
        model.write_bytes(b"x" * 1024)
        monkeypatch.setattr("tempfile.mkdtemp", lambda *a, **k: str(d))
        # The llama-server binary isn't present in CI; stub the resolver so the
        # function reaches the swap.start cleanup path under test.
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/fake/llama-server"),
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/fake/llama-server"),
        )
        monkeypatch.setattr("lilbee.providers.gguf_meta.read_gguf_metadata", lambda _p: {})
        monkeypatch.setattr("lilbee.providers.fleet.planning._plan_devices", lambda _b, engine: [])
        # The Vulkan adapter probe runs in a child that gets 10 seconds, and on a
        # loaded Windows runner it does not always start inside them. The sizing
        # device read asks that probe, so stub the probe itself.
        monkeypatch.setattr(
            "lilbee.providers.fleet.gpu_select._enumerate_vulkan_devices", lambda: None
        )
        fake_swap = mock.MagicMock()
        fake_swap.start.side_effect = RuntimeError("engine died")
        monkeypatch.setattr(
            "lilbee.providers.fleet.swap_manager.SwapManager", lambda *a, **k: fake_swap
        )
        with pytest.raises(RuntimeError):
            setup._self_check_server(WorkerRole.CHAT, model)
        assert not d.exists()
        fake_swap.shutdown.assert_called_once()

    def test_skips_download_when_model_paths_given(self, tmp_path: Path) -> None:
        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        emb = tmp_path / "emb.gguf"
        emb.write_bytes(b"emb")
        chat_patch, embed_patch = self._patch_self_check()
        with (
            mock.patch(
                "lilbee.cli.commands.setup._download_self_check_model",
                side_effect=AssertionError("must not download when --model-path given"),
            ),
            chat_patch,
            embed_patch,
        ):
            result = runner.invoke(
                app,
                [
                    "--json",
                    "self-check",
                    "--chat-model-path",
                    str(chat),
                    "--embed-model-path",
                    str(emb),
                ],
            )
        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["ok"] is True
        assert payload["chat_response"] == " Paris"
        assert payload["chat_model"] == str(chat)
        assert payload["embedding_dims"] == 768
        assert set(payload["provider"]) == {
            "num_ctx",
            "num_ctx_max",
            "chat_n_ctx_target",
            "flash_attention",
            "kv_cache_type",
            "n_gpu_layers",
            "cpu_moe",
            "n_cpu_moe",
            "ngram_speculation",
            "mtp_speculation",
            "gpu_devices",
        }

    def test_self_check_prints_the_kv_type_the_vulkan_launch_sends(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Vulkan sends flash attention auto even when the setting is true, so the cache is f16."""
        from lilbee.core.config.enums import KvCacheType
        from lilbee.providers.fleet import planning

        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        emb = tmp_path / "emb.gguf"
        emb.write_bytes(b"emb")
        monkeypatch.setattr(planning, "_fleet_backend", lambda engine: "Vulkan")
        monkeypatch.setattr(cfg, "flash_attention", True)
        monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q8_0)
        chat_patch, embed_patch = self._patch_self_check()
        with chat_patch, embed_patch:
            result = runner.invoke(
                app,
                [
                    "--json",
                    "self-check",
                    "--chat-model-path",
                    str(chat),
                    "--embed-model-path",
                    str(emb),
                ],
            )
        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["provider"]["kv_cache_type"] == "f16"

    def test_self_check_prints_the_configured_kv_type_where_the_launch_sends_it(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from lilbee.core.config.enums import KvCacheType
        from lilbee.providers.fleet import planning

        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        emb = tmp_path / "emb.gguf"
        emb.write_bytes(b"emb")
        monkeypatch.setattr(planning, "_fleet_backend", lambda engine: "CUDA")
        monkeypatch.setattr(cfg, "flash_attention", None)
        monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q8_0)
        chat_patch, embed_patch = self._patch_self_check()
        with chat_patch, embed_patch:
            result = runner.invoke(
                app,
                [
                    "--json",
                    "self-check",
                    "--chat-model-path",
                    str(chat),
                    "--embed-model-path",
                    str(emb),
                ],
            )
        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["provider"]["kv_cache_type"] == "q8_0"

    def test_loading_line_prints_a_bracketed_model_path_literally(self, tmp_path: Path) -> None:
        """A user-supplied --chat-model-path can carry brackets verbatim."""
        chat = tmp_path / "note[draft]" / "chat.gguf"
        chat.parent.mkdir()
        chat.write_bytes(b"chat")
        emb = tmp_path / "emb.gguf"
        emb.write_bytes(b"emb")
        chat_patch, embed_patch = self._patch_self_check()
        with chat_patch, embed_patch:
            result = runner.invoke(
                app,
                [
                    "self-check",
                    "--chat-model-path",
                    str(chat),
                    "--embed-model-path",
                    str(emb),
                ],
            )
        assert result.exit_code == 0, result.output
        assert f"Loading chat model {chat}" in result.output

    def test_installed_model_path_raises_when_registry_listing_fails(self) -> None:
        """An unreadable registry is not "no model installed": it must not trigger a download."""
        from lilbee.catalog.types import ModelTask
        from lilbee.cli.commands.setup import _installed_model

        with (
            mock.patch(
                "lilbee.modelhub.registry.ModelRegistry.list_installed",
                side_effect=OSError("corrupt manifest"),
            ),
            pytest.raises(OSError, match="corrupt manifest"),
        ):
            _installed_model(ModelTask.CHAT, "acme/x-GGUF/x.gguf")

    @pytest.mark.parametrize("flags", [[], ["--json"]], ids=["text", "json"])
    def test_an_unreadable_registry_ends_the_check_through_its_failure_output(
        self, flags: list[str]
    ) -> None:
        """The stop shows the check's own failure line or JSON object, never a traceback."""
        with mock.patch(
            "lilbee.cli.commands.setup._installed_model",
            side_effect=OSError("manifests unreadable"),
        ):
            result = runner.invoke(app, [*flags, "self-check"])
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        if flags:
            payload = json.loads(result.stdout.strip().splitlines()[-1])
            assert payload["ok"] is False
            assert "manifests unreadable" in payload["error"]
        else:
            assert "SELF-CHECK FAILED" in result.output
            assert "manifests unreadable" in result.output

    def test_emit_failure_prints_a_bracketed_error_literally(self) -> None:
        """The failure detail is a model exception's repr and can carry a path."""
        from lilbee.cli.commands import setup

        with mock.patch.object(setup.console, "print") as mock_print:
            setup._self_check_emit_failure("FileNotFoundError: note[draft].gguf")
        printed = mock_print.call_args.args[0]
        assert printed.plain == "SELF-CHECK FAILED: FileNotFoundError: note[draft].gguf"

    def test_installed_model_path_skips_unresolvable_refs(self) -> None:
        """A manifest whose blob is gone is skipped; a configured one is an error."""
        from lilbee.catalog.types import ModelTask
        from lilbee.cli.commands.setup import _installed_model
        from lilbee.providers.base import ProviderError
        from tests.conftest import install_fake_model

        ref = install_fake_model("acme/Jan-v3.5-4B-GGUF", "jan.gguf", "chat")
        with mock.patch(
            "lilbee.modelhub.registry.ModelRegistry.resolve",
            side_effect=KeyError("blob missing"),
        ):
            assert _installed_model(ModelTask.CHAT, "").path is None
            with pytest.raises(ProviderError, match="lilbee model pull"):
                _installed_model(ModelTask.CHAT, ref)

    def test_prefers_installed_models_over_download(self) -> None:
        """Installed chat and embedding models are checked in place, nothing is downloaded."""
        from tests.conftest import install_fake_model

        install_fake_model("acme/Jan-v3.5-4B-GGUF", "jan.gguf", "chat")
        install_fake_model("acme/embeddinggemma-GGUF", "embeddinggemma.gguf", "embedding")
        chat_patch, embed_patch = self._patch_self_check()
        with (
            mock.patch(
                "lilbee.cli.commands.setup._download_self_check_model",
                side_effect=AssertionError("must not download when models are installed"),
            ),
            chat_patch,
            embed_patch,
        ):
            result = runner.invoke(app, ["--json", "self-check"])
        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["ok"] is True
        assert payload["chat_model"].startswith(str(cfg.models_dir))
        assert payload["embedding_dims"] == 768

    def test_downloads_when_paths_missing(self, tmp_path: Path) -> None:
        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        emb = tmp_path / "emb.gguf"
        emb.write_bytes(b"emb")
        chat_patch, embed_patch = self._patch_self_check()
        with (
            mock.patch(
                "lilbee.cli.commands.setup._download_self_check_model",
                side_effect=repeat_last(chat, emb),
            ),
            chat_patch,
            embed_patch,
        ):
            result = runner.invoke(app, ["--json", "self-check"])
        assert result.exit_code == 0, result.output

    def test_skip_embedding_short_circuits(self, tmp_path: Path) -> None:
        """--skip-embedding must not download or load the embedding model."""
        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        download = mock.Mock(return_value=chat)
        chat_patch, embed_patch = self._patch_self_check()
        with (
            mock.patch("lilbee.cli.commands.setup._download_self_check_model", download),
            chat_patch,
            embed_patch,
        ):
            result = runner.invoke(app, ["--json", "self-check", "--skip-embedding"])
        assert result.exit_code == 0, result.output
        # Only the chat download fires; embed leg is skipped.
        assert download.call_count == 1
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["ok"] is True
        assert "embedding_dims" not in payload

    def test_skip_embedding_prints_no_dims_line_in_text_mode(self, tmp_path: Path) -> None:
        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        chat_patch, embed_patch = self._patch_self_check()
        with (
            mock.patch("lilbee.cli.commands.setup._download_self_check_model", return_value=chat),
            chat_patch,
            embed_patch,
        ):
            result = runner.invoke(app, ["self-check", "--skip-embedding"])
        assert result.exit_code == 0, result.output
        assert "Chat response:" in result.output
        assert "Embedding dims" not in result.output

    @pytest.mark.parametrize("bad", ["-1", "0"])
    def test_self_check_refuses_a_max_tokens_the_config_refuses(self, bad: str) -> None:
        with mock.patch("lilbee.cli.commands.setup._self_check_chat") as check_chat:
            result = runner.invoke(app, ["self-check", "--max-tokens", bad])
        assert result.exit_code == 2, result.output
        assert "--max-tokens" in plain_cli_text(result.output)
        assert "greater than or equal to 1" in plain_cli_text(result.output)
        check_chat.assert_not_called()

    def test_self_check_passes_a_positive_max_tokens_to_the_chat_leg(self, tmp_path: Path) -> None:
        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        with mock.patch(
            "lilbee.cli.commands.setup._self_check_chat",
            return_value=("Paris", _unknown_device()),
        ) as check_chat:
            result = runner.invoke(
                app,
                [
                    "self-check",
                    "--skip-embedding",
                    "--chat-model-path",
                    str(chat),
                    "--max-tokens",
                    "3",
                ],
            )
        assert result.exit_code == 0, result.output
        assert check_chat.call_args.args[1] == 3
        assert cfg.max_tokens is None

    def test_self_check_invokes_helpers_for_each_leg(self, tmp_path: Path) -> None:
        """Both legs must route through _self_check_chat and _self_check_embed."""
        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        emb = tmp_path / "emb.gguf"
        emb.write_bytes(b"emb")
        with (
            mock.patch(
                "lilbee.cli.commands.setup._self_check_chat",
                return_value=("Paris", _unknown_device()),
            ) as check_chat,
            mock.patch(
                "lilbee.cli.commands.setup._self_check_embed",
                return_value=(4, _unknown_device()),
            ) as check_embed,
        ):
            result = runner.invoke(
                app,
                [
                    "--json",
                    "self-check",
                    "--chat-model-path",
                    str(chat),
                    "--embed-model-path",
                    str(emb),
                ],
            )
        assert result.exit_code == 0, result.output
        check_chat.assert_called_once()
        check_embed.assert_called_once()

    def test_chat_download_failure_emits_json_error(self) -> None:
        with mock.patch(
            "lilbee.cli.commands.setup._download_self_check_model",
            side_effect=RuntimeError("network is down"),
        ):
            result = runner.invoke(app, ["--json", "self-check"])
        assert result.exit_code == 1
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["ok"] is False
        assert "network is down" in payload["error"]

    def test_chat_failure_emits_json_error(self, tmp_path: Path) -> None:
        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        with mock.patch(
            "lilbee.cli.commands.setup._self_check_chat",
            side_effect=RuntimeError("Shared library not found"),
        ):
            result = runner.invoke(
                app,
                [
                    "--json",
                    "self-check",
                    "--chat-model-path",
                    str(chat),
                    "--skip-embedding",
                ],
            )
        assert result.exit_code == 1
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["ok"] is False
        assert "Shared library not found" in payload["error"]

    def test_empty_chat_response_emits_json_error(self, tmp_path: Path) -> None:
        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        chat_patch, embed_patch = self._patch_self_check(chat_text="   ")
        with (
            chat_patch,
            embed_patch,
        ):
            result = runner.invoke(
                app,
                [
                    "--json",
                    "self-check",
                    "--chat-model-path",
                    str(chat),
                    "--skip-embedding",
                ],
            )
        assert result.exit_code == 1
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload == {"ok": False, "error": "empty inference response"}

    def test_empty_chat_response_human_mode(self, tmp_path: Path) -> None:
        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        chat_patch, embed_patch = self._patch_self_check(chat_text="   ")
        with (
            chat_patch,
            embed_patch,
        ):
            result = runner.invoke(
                app,
                [
                    "self-check",
                    "--chat-model-path",
                    str(chat),
                    "--skip-embedding",
                ],
            )
        assert result.exit_code == 1
        assert "SELF-CHECK FAILED" in result.output
        assert "empty inference response" in result.output

    def test_embed_failure_emits_json_error(self, tmp_path: Path) -> None:
        """The Memory-is-not-initialized class of bug: embed leg raises."""
        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        emb = tmp_path / "emb.gguf"
        emb.write_bytes(b"emb")
        with (
            mock.patch(
                "lilbee.cli.commands.setup._self_check_chat",
                return_value=(" Paris", _unknown_device()),
            ),
            mock.patch(
                "lilbee.cli.commands.setup._self_check_embed",
                side_effect=AssertionError("Memory is not initialized"),
            ),
        ):
            result = runner.invoke(
                app,
                [
                    "--json",
                    "self-check",
                    "--chat-model-path",
                    str(chat),
                    "--embed-model-path",
                    str(emb),
                ],
            )
        assert result.exit_code == 1
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["ok"] is False
        assert "Memory is not initialized" in payload["error"]

    def test_empty_embedding_emits_json_error(self, tmp_path: Path) -> None:
        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        emb = tmp_path / "emb.gguf"
        emb.write_bytes(b"emb")
        with (
            mock.patch(
                "lilbee.cli.commands.setup._self_check_chat",
                return_value=(" Paris", _unknown_device()),
            ),
            mock.patch(
                "lilbee.cli.commands.setup._self_check_embed",
                return_value=(0, _unknown_device()),
            ),
        ):
            result = runner.invoke(
                app,
                [
                    "--json",
                    "self-check",
                    "--chat-model-path",
                    str(chat),
                    "--embed-model-path",
                    str(emb),
                ],
            )
        assert result.exit_code == 1
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload == {"ok": False, "error": "empty embedding vector"}

    def test_human_mode_on_success_with_embedding(self, tmp_path: Path) -> None:
        """Non-JSON mode prints chat response, embedding dims, provider snapshot, and PASSED."""
        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        emb = tmp_path / "emb.gguf"
        emb.write_bytes(b"emb")
        chat_patch, embed_patch = self._patch_self_check(chat_text=" Paris!", embed_dims=384)
        with (
            chat_patch,
            embed_patch,
        ):
            result = runner.invoke(
                app,
                [
                    "self-check",
                    "--chat-model-path",
                    str(chat),
                    "--embed-model-path",
                    str(emb),
                ],
            )
        assert result.exit_code == 0, result.output
        assert "SELF-CHECK PASSED" in result.output
        assert "Paris!" in result.output
        assert "384" in result.output
        assert "Provider:" in result.output
        assert "kv_cache_type=" in result.output
        assert "flash_attention=" in result.output

    def test_human_mode_on_failure(self, tmp_path: Path) -> None:
        chat = tmp_path / "chat.gguf"
        chat.write_bytes(b"chat")
        with mock.patch(
            "lilbee.cli.commands.setup._self_check_chat",
            side_effect=OSError("boom"),
        ):
            result = runner.invoke(
                app,
                [
                    "self-check",
                    "--chat-model-path",
                    str(chat),
                    "--skip-embedding",
                ],
            )
        assert result.exit_code == 1
        assert "SELF-CHECK FAILED" in result.output


class TestSelfCheckHelpers:
    """The leg helpers run one model through a one-off llama-swap and do inference."""

    @staticmethod
    def _patch_fleet_primitives(monkeypatch, *, swap, client) -> None:
        """Stub the launch the planner would build, plus SwapManager and client.

        One seam rather than six: the self-check no longer assembles a launch, it
        asks the planner for one, so stubbing the argv builder and the ctx math
        underneath it would be stubbing machinery this code no longer drives.
        """
        from lilbee.providers.fleet.launch import InstanceLaunch

        def _launch(role, model_path, *, engine, model_ref):
            return InstanceLaunch(
                role=role,
                argv=["/bin/llama-server"],
                env_overrides={},
                model=str(model_path),
                ctx=4096,
            )

        monkeypatch.setattr("lilbee.providers.fleet.planning.build_single_role_launch", _launch)
        swap.endpoint.return_value = "http://127.0.0.1:5800"
        monkeypatch.setattr("lilbee.providers.fleet.swap_manager.SwapManager", lambda _d, _g: swap)
        monkeypatch.setattr(
            "lilbee.providers.fleet.client.LlamaServerClient",
            lambda _endpoint, _model, **_kw: client,
        )

    def test_self_check_chat_runs_completion(self, monkeypatch, tmp_path: Path) -> None:
        from unittest import mock

        from lilbee.cli.commands import setup

        client = mock.MagicMock()
        client.chat_result.return_value.text = " 4"
        swap = mock.MagicMock()
        self._patch_fleet_primitives(monkeypatch, swap=swap, client=client)

        result = setup._self_check_chat(tmp_path / "chat.gguf", max_tokens=5)
        assert result == (" 4", swap.device_report.return_value)
        swap.device_report.assert_called_once_with(WorkerRole.CHAT)
        swap.start.assert_called_once()
        swap.shutdown.assert_called_once()  # always torn down

    def test_self_check_embed_returns_dimensionality(self, monkeypatch, tmp_path: Path) -> None:
        from unittest import mock

        from lilbee.cli.commands import setup

        client = mock.MagicMock()
        client.embed.return_value = [[0.1, 0.2, 0.3]]
        swap = mock.MagicMock()
        self._patch_fleet_primitives(monkeypatch, swap=swap, client=client)

        dims, _report = setup._self_check_embed(tmp_path / "embed.gguf")
        assert dims == 3
        swap.device_report.assert_called_once_with(WorkerRole.EMBED)
        swap.shutdown.assert_called_once()

    def test_self_check_embed_empty_vectors_returns_zero(self, monkeypatch, tmp_path: Path) -> None:
        from unittest import mock

        from lilbee.cli.commands import setup

        client = mock.MagicMock()
        client.embed.return_value = []
        swap = mock.MagicMock()
        self._patch_fleet_primitives(monkeypatch, swap=swap, client=client)

        dims, _report = setup._self_check_embed(tmp_path / "embed.gguf")
        assert dims == 0

    def test_self_check_tears_down_swap_on_inference_failure(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        # The upstream loads on the first request; a load/inference failure surfaces
        # from that call, and the one-off swap is still torn down.
        from unittest import mock

        from lilbee.cli.commands import setup

        client = mock.MagicMock()
        client.embed.side_effect = RuntimeError("upstream exited prematurely")
        swap = mock.MagicMock()
        self._patch_fleet_primitives(monkeypatch, swap=swap, client=client)

        with pytest.raises(RuntimeError, match="upstream exited"):
            setup._self_check_embed(tmp_path / "embed.gguf")
        swap.shutdown.assert_called_once()

    def test_self_check_client_addresses_the_replica_model_id(self, monkeypatch, tmp_path) -> None:
        # The client must address the model by its llama-swap id (role-0), matching
        # the generated config, or the request would not route.
        from unittest import mock

        from lilbee.cli.commands import setup
        from lilbee.providers.roles import WorkerRole

        swap = mock.MagicMock()
        self._patch_fleet_primitives(monkeypatch, swap=swap, client=mock.MagicMock())
        seen: dict[str, str] = {}
        monkeypatch.setattr(
            "lilbee.providers.fleet.client.LlamaServerClient",
            lambda _endpoint, model, **_kw: seen.update(model=model) or mock.MagicMock(),
        )
        setup._self_check_server(WorkerRole.CHAT, tmp_path / "chat.gguf")
        assert seen["model"] == "chat-0"

    def test_self_check_client_loads_through_the_device_gate(self, monkeypatch, tmp_path) -> None:
        # The self-check client checks its device like a fleet client: its gate loads the
        # model with the role's own load request before it reads the device.
        from unittest import mock

        from lilbee.cli.commands import setup
        from lilbee.providers.fleet import provider
        from lilbee.providers.roles import WorkerRole

        self._patch_fleet_primitives(monkeypatch, swap=mock.MagicMock(), client=mock.MagicMock())
        seen: dict[str, object] = {}
        monkeypatch.setattr(
            "lilbee.providers.fleet.client.LlamaServerClient",
            lambda _endpoint, _model, **kw: seen.update(kw) or mock.MagicMock(),
        )
        setup._self_check_server(WorkerRole.CHAT, tmp_path / "chat.gguf")
        load = seen["load"]
        assert isinstance(load, functools.partial)
        assert load.func is provider.load_role
        assert load.args == (WorkerRole.CHAT,)

    @pytest.mark.parametrize(("role_name", "lifts"), [("CHAT", True), ("EMBED", False)])
    def test_self_check_client_lifts_reasoning_only_for_chat(
        self, monkeypatch, tmp_path, role_name, lifts
    ) -> None:
        from unittest import mock

        from lilbee.cli.commands import setup
        from lilbee.providers.roles import WorkerRole

        self._patch_fleet_primitives(monkeypatch, swap=mock.MagicMock(), client=mock.MagicMock())
        seen: dict[str, object] = {}
        monkeypatch.setattr(
            "lilbee.providers.fleet.client.LlamaServerClient",
            lambda _endpoint, _model, **kw: seen.update(kw) or mock.MagicMock(),
        )
        setup._self_check_server(WorkerRole[role_name], tmp_path / "m.gguf")
        assert seen["lift_reasoning"] is lifts

    def test_self_check_embed_applies_decoder_pooling(self, monkeypatch, tmp_path) -> None:
        # The embed self-check must launch with the same pooling a real ingest uses,
        # so a decoder embedder is exercised with --pooling last (bb-872r).
        from unittest import mock

        from lilbee.cli.commands import setup
        from lilbee.providers.roles import WorkerRole

        model = tmp_path / "embed.gguf"
        model.write_bytes(GGUF_MAGIC + b"x" * 1024)
        swap = mock.MagicMock()
        swap.endpoint.return_value = "http://127.0.0.1:5800"
        monkeypatch.setattr("lilbee.providers.fleet.swap_manager.SwapManager", lambda _d, _g: swap)
        monkeypatch.setattr(
            "lilbee.providers.fleet.client.LlamaServerClient",
            lambda _e, _m, **_k: mock.MagicMock(),
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.resolve_llama_server",
            lambda: Path("/bin/llama-server"),
        )
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata",
            lambda _p: {"architecture": "qwen3"},
        )
        monkeypatch.setattr("lilbee.providers.fleet.planning._plan_devices", lambda _b, engine: [])
        setup._self_check_server(WorkerRole.EMBED, model)
        argv = swap.start.call_args[0][0][0].argv
        assert argv[argv.index("--pooling") + 1] == "last"


class TestSelfCheckExtras:
    """`lilbee self-check-extras` probes the optional extras for the frozen-binary smoke test."""

    @staticmethod
    def _import_module_stub(missing: set[str]):
        """Return a side_effect that raises ImportError for names in *missing*."""

        def _stub(name: str):
            if name in missing:
                raise ImportError(f"No module named {name!r}")
            return MagicMock(__name__=name)

        return _stub

    def test_all_extras_present_json(self) -> None:
        with (
            mock.patch(
                "lilbee.cli.commands.setup.importlib.import_module",
                side_effect=self._import_module_stub(missing=set()),
            ),
        ):
            result = runner.invoke(app, ["--json", "self-check-extras"])
        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload == {
            "ok": True,
            "providers": True,
            "crawlberg": True,
            "ada_url": True,
            "spacy": True,
            "graspologic_native": True,
            "xberg": True,
        }

    def test_one_extra_missing_exits_nonzero_json(self) -> None:
        with (
            mock.patch(
                "lilbee.cli.commands.setup.importlib.import_module",
                side_effect=self._import_module_stub(missing={"crawlberg"}),
            ),
        ):
            result = runner.invoke(app, ["--json", "self-check-extras"])
        assert result.exit_code == 1, result.output
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["ok"] is False
        assert payload["providers"] is True
        assert payload["crawlberg"] is False
        assert "crawlberg_error" in payload
        assert payload["spacy"] is True
        assert payload["graspologic_native"] is True

    def test_providers_extra_is_probed_by_its_importable_module(self) -> None:
        from lilbee.providers.factory import sdk_library

        sdk_module = sdk_library().module
        with (
            mock.patch(
                "lilbee.cli.commands.setup.importlib.import_module",
                side_effect=self._import_module_stub(missing={sdk_module}),
            ),
        ):
            result = runner.invoke(app, ["--json", "self-check-extras"])
        assert result.exit_code == 1, result.output
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["providers"] is False
        assert payload["crawlberg"] is True
        assert sdk_module in payload["providers_error"]

    def test_one_extra_missing_human_mode_reports_failure(self) -> None:
        with (
            mock.patch(
                "lilbee.cli.commands.setup.importlib.import_module",
                side_effect=self._import_module_stub(missing={"spacy"}),
            ),
        ):
            result = runner.invoke(app, ["self-check-extras"])
        assert result.exit_code == 1, result.output
        assert "spacy" in result.output
        assert "MISSING" in result.output


class TestDownloadSelfCheckModel:
    """`_download_self_check_model` retries URLError up to 3 times."""

    def test_successful_download_returns_path(self, tmp_path: Path) -> None:
        from lilbee.cli.commands import setup as cmds

        payload = b"gguf-bytes"

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return payload

        with (
            mock.patch("tempfile.mkdtemp", return_value=str(tmp_path)),
            mock.patch("urllib.request.urlopen", return_value=_Resp()),
        ):
            path = cmds._download_self_check_model("repo/x", "tiny.gguf")

        assert path == tmp_path / "tiny.gguf"
        assert path.read_bytes() == payload

    def test_retries_then_raises_after_three_attempts(self, tmp_path: Path) -> None:
        import urllib.error

        from lilbee.cli.commands import setup as cmds

        err = urllib.error.URLError("dns failed")
        with (
            mock.patch("tempfile.mkdtemp", return_value=str(tmp_path)),
            mock.patch("urllib.request.urlopen", side_effect=err) as opened,
            pytest.raises(RuntimeError, match="3 attempts"),
        ):
            cmds._download_self_check_model("repo/x", "tiny.gguf")

        assert opened.call_count == 3

    def test_verifies_against_the_certifi_bundle(self, tmp_path: Path) -> None:
        """A fresh Windows root store lacks the CDN's root; the bundled one always has it."""
        import certifi

        from lilbee.cli.commands import setup as cmds

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b"ok"

        with (
            mock.patch("tempfile.mkdtemp", return_value=str(tmp_path)),
            mock.patch("ssl.create_default_context") as ctx,
            mock.patch("urllib.request.urlopen", return_value=_Resp()) as opened,
        ):
            cmds._download_self_check_model("repo/x", "tiny.gguf")
        ctx.assert_called_once_with(cafile=certifi.where())
        assert opened.call_args.kwargs["context"] is ctx.return_value

    def test_retry_then_succeed(self, tmp_path: Path) -> None:
        import urllib.error

        from lilbee.cli.commands import setup as cmds

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b"ok"

        urlopen = mock.Mock(
            side_effect=repeat_last(urllib.error.URLError("flaky"), _Resp()),
        )
        with (
            mock.patch("tempfile.mkdtemp", return_value=str(tmp_path)),
            mock.patch("urllib.request.urlopen", urlopen),
        ):
            path = cmds._download_self_check_model("repo/x", "tiny.gguf")

        assert urlopen.call_count == 2
        assert path.read_bytes() == b"ok"


class TestCrawlDefaultCapNotice:
    """A bare --crawl that fills the protective default tells the user how to go unlimited."""

    def test_prints_notice_when_default_filled(self, monkeypatch, capsys) -> None:
        from pathlib import Path

        from lilbee.cli.commands.ingest_sync import _crawl_urls_blocking
        from lilbee.core.config import cfg
        from lilbee.runtime.progress import CrawlDoneEvent, EventType

        cfg.crawl_max_pages = None
        cfg.crawl_safety_max_pages = 5

        async def fake_crawl_and_save(url, *, on_progress, **kwargs):
            on_progress(EventType.CRAWL_DONE, CrawlDoneEvent(pages_crawled=5, files_written=5))
            return [Path("p0.md")]

        monkeypatch.setattr("lilbee.crawler.crawl_and_save", fake_crawl_and_save)
        _crawl_urls_blocking(
            ["https://example.com"],
            crawl=True,
            depth=None,
            max_pages=None,
            cancel_event=SignalFlag(),
        )
        out = capsys.readouterr().err
        assert "--max-pages 0" in out and "5-page" in out

    def test_no_notice_when_under_default(self, monkeypatch, capsys) -> None:
        from pathlib import Path

        from lilbee.cli.commands.ingest_sync import _crawl_urls_blocking
        from lilbee.core.config import cfg
        from lilbee.runtime.progress import CrawlDoneEvent, EventType

        cfg.crawl_max_pages = None
        cfg.crawl_safety_max_pages = 5

        async def fake_crawl_and_save(url, *, on_progress, **kwargs):
            on_progress(EventType.CRAWL_DONE, CrawlDoneEvent(pages_crawled=2, files_written=2))
            return [Path("p0.md")]

        monkeypatch.setattr("lilbee.crawler.crawl_and_save", fake_crawl_and_save)
        _crawl_urls_blocking(
            ["https://example.com"],
            crawl=True,
            depth=None,
            max_pages=None,
            cancel_event=SignalFlag(),
        )
        assert "--max-pages 0" not in capsys.readouterr().err

    def test_no_notice_when_explicit_max_pages(self, monkeypatch, capsys) -> None:
        from pathlib import Path

        from lilbee.cli.commands.ingest_sync import _crawl_urls_blocking
        from lilbee.core.config import cfg
        from lilbee.runtime.progress import CrawlDoneEvent, EventType

        cfg.crawl_safety_max_pages = 5

        async def fake_crawl_and_save(url, *, on_progress, **kwargs):
            on_progress(EventType.CRAWL_DONE, CrawlDoneEvent(pages_crawled=9, files_written=9))
            return [Path("p0.md")]

        monkeypatch.setattr("lilbee.crawler.crawl_and_save", fake_crawl_and_save)
        _crawl_urls_blocking(
            ["https://example.com"],
            crawl=True,
            depth=None,
            max_pages=9,
            cancel_event=SignalFlag(),
        )
        assert "--max-pages 0" not in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "main"),
    [("mcp", "lilbee.mcp_server.main"), ("acp", "lilbee.acp_server.main")],
)
def test_a_stdio_server_logs_the_reasons_that_it_shortens(tmp_path, command, main):
    from lilbee.core import client_text

    levels: list[int] = []
    try:
        with mock.patch(main, side_effect=lambda: levels.append(client_text.log.level)):
            result = runner.invoke(app, [command, "--data-dir", str(tmp_path / "alt")])
    finally:
        client_text.log.setLevel(logging.NOTSET)

    assert result.exit_code == 0, result.output
    assert levels == [logging.INFO]


def test_mcp_command_applies_data_dir_then_starts(tmp_path):
    """The stdio MCP command accepts --data-dir/--global like its serve sibling and
    applies the override (mutating cfg to point at the alt root) before main()."""
    from lilbee.core.config import cfg

    alt = tmp_path / "alt"
    applied_root: list = []
    with mock.patch(
        "lilbee.mcp_server.main", side_effect=lambda: applied_root.append(cfg.data_root)
    ) as mock_main:
        result = runner.invoke(app, ["mcp", "--data-dir", str(alt)])
    assert result.exit_code == 0, result.output
    assert "No such option" not in result.output
    mock_main.assert_called_once()
    # The override was applied before the server started, not merely parsed: main()
    # observed cfg.data_root already pointing at the alt root.
    assert applied_root == [alt]


def test_self_check_applies_expert_offload_to_embed_like_the_fleet(monkeypatch, tmp_path) -> None:
    """The diagnostic must launch the same command line the fleet would.

    The fleet applies expert offload to every role it launches. When the
    self-check gated it on the embed role, an MoE embedding model with offload
    configured got a launch with no --override-tensor from the diagnostic and
    one with it from the fleet, so the check could fail a full-VRAM load the
    fleet would have offloaded -- the disagreement this shared-flags work exists
    to remove. The diagnostic gets the tensor patterns the fleet builds from the
    model file.
    """
    from lilbee.cli.commands import setup as setup_mod
    from lilbee.providers.fleet import adapters as adapters_mod
    from lilbee.providers.roles import WorkerRole

    captured: dict[str, object] = {}
    real_build = adapters_mod.build_server_argv

    def _spy(**kwargs):
        captured.update(kwargs)
        return real_build(**kwargs)

    # planning binds this name at import, so patching the adapters module alone
    # would leave the real one in the call path.
    monkeypatch.setattr("lilbee.providers.fleet.engines.llama.build_server_argv", _spy)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.read_gguf_metadata",
        lambda _p: {"architecture": "qwen3moe", "expert_count": "128"},
    )
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.resolve_llama_server",
        lambda: Path("/fake/llama-server"),
    )
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.resolve_llama_server",
        lambda: Path("/fake/llama-server"),
    )
    # The launch now comes from the planner, which probes for devices first; the
    # suppress below would otherwise swallow that and the spy would never fire.
    monkeypatch.setattr("lilbee.providers.fleet.planning._plan_devices", lambda _b, engine: [])
    expert_names = ("blk.0.ffn_up_exps.weight", "blk.1.ffn_up_exps.weight")
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_expert_tensor_names", lambda _p, _count: expert_names
    )
    from lilbee.core.config import cfg as real_cfg

    monkeypatch.setattr(real_cfg, "cpu_moe", True, raising=False)
    monkeypatch.setattr(real_cfg, "n_cpu_moe", None, raising=False)

    model = tmp_path / "embed.gguf"
    model.write_bytes(GGUF_MAGIC)
    with contextlib.suppress(Exception):  # spawning the server is not under test
        setup_mod._self_check_server(WorkerRole.EMBED, model)

    assert captured, "build_server_argv was never reached; the test proves nothing"
    assert captured.get("expert_offload") == adapters_mod.expert_offload_patterns(
        expert_names, cpu_moe=True, n_cpu_moe=None
    ), "embed self-check dropped the fleet's offload"


def _source_rows(stamps: dict[str, str]) -> list[dict[str, str]]:
    """Source table rows carrying *stamps* as each file's ``ingested_at``."""
    return [{"filename": name, "ingested_at": stamp} for name, stamp in stamps.items()]


async def _ctrl_c_sync(*, cancel, **_kwargs):
    """A sync the user stops with Ctrl+C: the handler sets the cancel, the sync raises."""
    import asyncio

    cancel.set()
    raise asyncio.CancelledError


_DISK_FULL_NOTE = "It also hit an error: [Errno 28] No space left on device."


async def _ctrl_c_then_disk_full(*, cancel, **_kwargs):
    """A sync the user stops with Ctrl+C that then fails on a full disk."""
    import errno

    cancel.set()
    raise OSError(errno.ENOSPC, "No space left on device")


def _cancel_error_records(caplog) -> list[logging.LogRecord]:
    """The WARNING-or-higher records the add's cancel scope logged with an exception."""
    return [
        r
        for r in caplog.records
        if r.name == "lilbee.app.ingest" and r.levelno >= logging.WARNING and r.exc_info
    ]


class TestSyncCancelledExit:
    """A sync cancelled by Ctrl+C ends the command with status 130 and no traceback."""

    @pytest.mark.parametrize("command", [["sync"], ["rebuild"]])
    def test_a_cancelled_sync_exits_130_with_a_message(self, mock_svc, command):
        with mock.patch("lilbee.data.ingest.sync", side_effect=_ctrl_c_sync):
            result = runner.invoke(app, command)
        assert result.exit_code == 130, result.output
        assert "Sync cancelled." in result.output
        assert isinstance(result.exception, SystemExit)

    @pytest.mark.parametrize("command", [["sync"], ["rebuild"], ["--json", "sync"]])
    def test_one_ctrl_c_ends_a_sync_that_waits_for_a_reset(self, isolated_env, mock_svc, command):
        (cfg.documents_dir / "doc.txt").write_text("content", encoding="utf-8")
        assert threading.current_thread() is threading.main_thread()
        interrupts: list[str] = []

        @contextlib.contextmanager
        def _ctrl_c_once(_lock, _timeout):
            if not interrupts:
                interrupts.append("ctrl-c")
                _thread.interrupt_main()
            yield

        def _library() -> list[str]:
            """Every path of the data root but the files of the sync lock and the sync turn."""
            paths = (
                path.relative_to(cfg.data_root).as_posix() for path in cfg.data_root.rglob("*")
            )
            return sorted(
                path
                for path in paths
                if not path.startswith(("sync.lock", "sync.turn.", ".filelock-"))
            )

        # The reset holds until this block ends; its own limit only ends a test that hangs.
        with reset_held_on_a_thread(cfg.data_root, ends_after_s=_HANG_LIMIT_S) as resetter:
            before = _library()
            with read_takes_hooked(_ctrl_c_once), ctrl_c_reaches_python():
                result = runner.invoke(app, command)
            reset_still_held = resetter.is_alive()

        assert interrupts == ["ctrl-c"]
        assert reset_still_held, "the sync ended only when the reset did"
        assert result.exit_code == 130, result.output
        if "--json" in command:
            assert json.loads(result.output) == {"error": "Sync cancelled."}
        else:
            # A refusal behind the cancel adds its own sentence to this line.
            assert result.output.strip() == "Sync cancelled."
        assert before == ["documents", "documents/doc.txt"]
        assert _library() == before
        assert mock_svc.store.method_calls == [], "the sync started under the held reset"
        with _no_sync_running(cfg.data_root):
            pass

    @staticmethod
    def _source(tmp_path: Path, name: str = "scan.txt") -> Path:
        src = tmp_path / "source" / name
        src.parent.mkdir(exist_ok=True)
        src.write_text("content", encoding="utf-8")
        return src

    def test_a_cancelled_add_removes_the_file_it_did_not_add(
        self, isolated_env, tmp_path, mock_svc
    ):
        import asyncio

        src = self._source(tmp_path)
        registered_during_sync: list[dict[str, str]] = []

        async def cancelled_sync(*, cancel, **_kwargs):
            registered_during_sync.append(dict(cfg.linked_roots))
            cancel.set()  # the Ctrl+C handler
            raise asyncio.CancelledError

        with mock.patch("lilbee.data.ingest.sync", side_effect=cancelled_sync):
            result = runner.invoke(app, ["add", str(src)])
        assert result.exit_code == 130, result.output
        assert "Add cancelled. scan.txt was not added." in result.output
        assert "Traceback" not in result.output
        assert registered_during_sync == [{"scan.txt": str(src.resolve())}]
        assert cfg.linked_roots == {}  # the next sync does not resume it

    def test_a_cancelled_add_names_every_file_it_did_not_add(
        self, isolated_env, tmp_path, mock_svc
    ):
        first, second = self._source(tmp_path, "a.txt"), self._source(tmp_path, "b.txt")
        with mock.patch("lilbee.data.ingest.sync", side_effect=_ctrl_c_sync):
            result = runner.invoke(app, ["add", str(first), str(second)])
        assert result.exit_code == 130, result.output
        assert "Add cancelled. a.txt, b.txt were not added." in result.output
        assert cfg.linked_roots == {}

    @pytest.mark.parametrize("flags", [[], ["--json"]], ids=["plain", "json"])
    def test_a_ctrl_c_in_the_crawl_names_each_file_the_corpus_lacks_once(
        self, isolated_env, tmp_path, mock_svc, flags
    ):
        from lilbee.app.ingest import register_sources

        owned = cfg.documents_dir / "owned.txt"
        owned.parent.mkdir(parents=True, exist_ok=True)
        owned.write_text("owned", encoding="utf-8")
        holder = tmp_path / "holder" / "held.txt"
        holder.parent.mkdir()
        holder.write_text("holder", encoding="utf-8")
        register_sources([holder])
        taken, fresh = self._source(tmp_path, "held.txt"), self._source(tmp_path, "fresh.txt")
        logo = self._source(tmp_path, "logo.svg")
        given = [owned, holder, fresh, fresh, taken, logo, logo]

        async def _crawl_stopped_by_ctrl_c(_url, *, cancel, **_kwargs):
            cancel.set()  # the Ctrl+C handler
            return []

        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", _crawl_stopped_by_ctrl_c),
        ):
            result = runner.invoke(app, [*flags, "add", *map(str, given), "https://u0.example"])
        assert result.exit_code == 130, result.output
        # The owned file and the registered root are in the corpus; nothing is named twice.
        stopped = "Add cancelled. held.txt, logo.svg, fresh.txt were not added."
        if flags:
            assert json.loads(result.output) == {
                "error": stopped,
                "not_added": ["held.txt", "logo.svg", "fresh.txt"],
            }
        else:
            assert " ".join(result.output.split()).endswith(stopped)
        assert cfg.linked_roots == {"held.txt": str(holder.resolve())}

    @pytest.mark.parametrize("flags", [[], ["--json"]], ids=["plain", "json"])
    def test_a_cancelled_add_of_the_parent_of_a_registered_folder_restores_the_folder(
        self, isolated_env, tmp_path, mock_svc, flags
    ):
        from lilbee.app.ingest import register_sources

        stopped_message = "Add cancelled. parent was not added."
        sub = tmp_path / "parent" / "sub"
        sub.mkdir(parents=True)
        (sub.parent / "loose.txt").write_text("loose", encoding="utf-8")
        register_sources([sub])
        with mock.patch("lilbee.data.ingest.sync", side_effect=_ctrl_c_sync):
            stopped = runner.invoke(app, [*flags, "add", str(sub.parent)])
        assert stopped.exit_code == 130, stopped.output
        if flags:
            assert json.loads(stopped.output) == {
                "error": stopped_message,
                "not_added": ["parent"],
            }
        else:
            printed = " ".join(stopped.output.split())
            assert printed.endswith(stopped_message)
            assert "Registered 1 source(s); parent now includes sub" in printed
            assert "contains a source" not in printed
        # The cancel gives sub back as its own source and drops the parent.
        assert cfg.linked_roots == {"sub": str(sub.resolve())}
        mock_svc.store.fill_locations.assert_called()

    @pytest.mark.parametrize("flags", [[], ["--json"]], ids=["plain", "json"])
    def test_a_cancelled_add_names_a_taken_name_and_not_a_source_the_corpus_holds(
        self, isolated_env, tmp_path, mock_svc, flags
    ):
        from lilbee.app.ingest import register_sources

        held = tmp_path / "a" / "held"
        held.mkdir(parents=True)
        register_sources([held])
        taken = tmp_path / "b" / "held"
        taken.mkdir(parents=True)
        fresh = self._source(tmp_path, "fresh.txt")
        with mock.patch("lilbee.data.ingest.sync", side_effect=_ctrl_c_sync):
            result = runner.invoke(app, [*flags, "add", str(held), str(taken), str(fresh)])
        assert result.exit_code == 130, result.output
        # One "held" is the tracked source and stays; the other is the taken name.
        stopped = "Add cancelled. held, fresh.txt were not added."
        if flags:
            assert json.loads(result.output) == {
                "error": stopped,
                "not_added": ["held", "fresh.txt"],
            }
        else:
            assert " ".join(result.output.split()).endswith(stopped)
        assert cfg.linked_roots == {"held": str(held.resolve())}

    @pytest.mark.skipif(sys.platform == "win32", reason="symlinks require admin on Windows")
    @pytest.mark.parametrize("flags", [[], ["--json"]], ids=["plain", "json"])
    @pytest.mark.parametrize("held_by", ["documents_dir", "registered_root"])
    def test_a_cancelled_add_does_not_name_a_source_given_as_a_symlink(
        self, isolated_env, tmp_path, mock_svc, flags, held_by
    ):
        from lilbee.app.ingest import register_sources

        if held_by == "documents_dir":
            target = cfg.documents_dir / "real.txt"
        else:
            target = self._source(tmp_path, "real.txt")
            register_sources([target.parent])
        target.write_text("content", encoding="utf-8")
        link = tmp_path / "link.txt"
        link.symlink_to(target)
        assert link.is_symlink()
        roots = dict(cfg.linked_roots)
        with mock.patch("lilbee.data.ingest.sync", side_effect=_ctrl_c_sync) as fake_sync:
            result = runner.invoke(app, [*flags, "add", str(link)])
        assert result.exit_code == 130, result.output
        assert fake_sync.call_count == 1
        # The corpus holds the file under its own name, so nothing was left out.
        if flags:
            assert json.loads(result.output) == {"error": "Sync cancelled."}
        else:
            assert " ".join(result.output.split()).endswith("link.txt Sync cancelled.")
        assert cfg.linked_roots == roots

    @pytest.mark.parametrize("flags", [[], ["--json"]], ids=["plain", "json"])
    def test_a_cancelled_add_names_a_refused_file_beside_the_root_it_drops(
        self, isolated_env, tmp_path, mock_svc, flags
    ):
        refused, fresh = self._source(tmp_path, "logo.svg"), self._source(tmp_path, "fresh.txt")
        with mock.patch("lilbee.data.ingest.sync", side_effect=_ctrl_c_sync) as fake_sync:
            result = runner.invoke(app, [*flags, "add", str(refused), str(fresh)])
        assert result.exit_code == 130, result.output
        assert fake_sync.call_count == 1
        stopped = "Add cancelled. logo.svg, fresh.txt were not added."
        if flags:
            assert json.loads(result.output) == {
                "error": stopped,
                "not_added": ["logo.svg", "fresh.txt"],
            }
        else:
            assert " ".join(result.output.split()).endswith(stopped)
        assert cfg.linked_roots == {}

    def test_a_failed_add_keeps_its_source_for_the_next_sync(
        self, isolated_env, tmp_path, mock_svc
    ):
        # Only a cancel drops what the add did not finish; a failed sync is retried.
        src = self._source(tmp_path)
        with mock.patch(
            "lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=RuntimeError("boom")
        ):
            result = runner.invoke(app, ["add", str(src)])
        assert result.exit_code == 1, result.output
        assert cfg.linked_roots == {"scan.txt": str(src.resolve())}

    def test_a_cancelled_add_keeps_a_file_that_finished(self, isolated_env, tmp_path, mock_svc):
        import asyncio

        done, pending = self._source(tmp_path, "done.txt"), self._source(tmp_path, "pending.txt")
        mock_svc.store.get_sources.return_value = _source_rows({"done.txt": "old"})

        async def cancelled_sync(*, cancel, **_kwargs):
            # done.txt was re-indexed before the cancel; pending.txt never was.
            mock_svc.store.get_sources.return_value = _source_rows({"done.txt": "new"})
            cancel.set()
            raise asyncio.CancelledError

        with mock.patch("lilbee.data.ingest.sync", side_effect=cancelled_sync):
            result = runner.invoke(app, ["add", str(done), str(pending)])
        assert result.exit_code == 130, result.output
        assert "Add cancelled. pending.txt was not added." in result.output
        assert cfg.linked_roots == {"done.txt": str(done.resolve())}

    def test_a_cancelled_add_does_not_count_a_file_indexed_before_it(
        self, isolated_env, tmp_path, mock_svc
    ):
        # A source indexed under the label before the add, with its stamp unchanged,
        # was not finished by this add, so the root still goes.
        src = self._source(tmp_path)
        mock_svc.store.get_sources.return_value = _source_rows({"scan.txt": "old"})
        with mock.patch("lilbee.data.ingest.sync", side_effect=_ctrl_c_sync):
            result = runner.invoke(app, ["add", str(src)])
        assert result.exit_code == 130, result.output
        assert "Add cancelled. scan.txt was not added." in result.output
        assert cfg.linked_roots == {}

    def test_a_cancelled_add_does_not_count_a_file_under_a_sibling_with_the_same_prefix(
        self, isolated_env, tmp_path, mock_svc
    ):
        # corpus-2/b.txt finished; it sits under corpus-2, not under corpus.
        import asyncio

        corpus = tmp_path / "source" / "corpus"
        sibling = tmp_path / "source" / "corpus-2"
        for root, name in ((corpus, "a.txt"), (sibling, "b.txt")):
            root.mkdir(parents=True)
            (root / name).write_text("content", encoding="utf-8")
        mock_svc.store.get_sources.return_value = _source_rows({})

        async def cancelled_sync(*, cancel, **_kwargs):
            mock_svc.store.get_sources.return_value = _source_rows({"corpus-2/b.txt": "new"})
            cancel.set()
            raise asyncio.CancelledError

        with mock.patch("lilbee.data.ingest.sync", side_effect=cancelled_sync):
            result = runner.invoke(app, ["add", str(corpus), str(sibling)])
        assert result.exit_code == 130, result.output
        assert "Add cancelled. corpus was not added." in result.output
        assert cfg.linked_roots == {"corpus-2": str(sibling.resolve())}

    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            pytest.param(["sync"], "Sync cancelled.", id="sync"),
            pytest.param(["add"], "Add cancelled. scan.txt was not added.", id="add"),
        ],
    )
    def test_an_error_after_ctrl_c_is_logged_and_named(
        self, isolated_env, tmp_path, mock_svc, caplog, command, expected
    ):
        args = [*command, str(self._source(tmp_path))] if command == ["add"] else command
        with (
            caplog.at_level(logging.WARNING, logger="lilbee.app.ingest"),
            mock.patch("lilbee.data.ingest.sync", side_effect=_ctrl_c_then_disk_full),
        ):
            result = runner.invoke(app, args)
        assert result.exit_code == 130, result.output
        assert " ".join(result.output.split()).endswith(f"{expected} {_DISK_FULL_NOTE}")
        assert [type(r.exc_info[1]) for r in _cancel_error_records(caplog)] == [OSError]

    def test_a_cancel_that_carries_an_error_names_it(self, mock_svc):
        import asyncio

        async def cancelled_with_a_failed_write(*, cancel, **_kwargs):
            cancel.set()
            raise asyncio.CancelledError from OSError("disk full")

        with mock.patch("lilbee.data.ingest.sync", side_effect=cancelled_with_a_failed_write):
            result = runner.invoke(app, ["--json", "sync"])
        assert result.exit_code == 130, result.output
        assert json.loads(result.output) == {
            "error": "Sync cancelled. It also hit an error: disk full."
        }

    def test_a_plain_ctrl_c_logs_no_error(self, isolated_env, tmp_path, mock_svc, caplog):
        with (
            caplog.at_level(logging.WARNING, logger="lilbee.app.ingest"),
            mock.patch("lilbee.data.ingest.sync", side_effect=_ctrl_c_sync),
        ):
            result = runner.invoke(app, ["add", str(self._source(tmp_path))])
        assert result.exit_code == 130, result.output
        assert "Add cancelled. scan.txt was not added." in result.output
        assert "error" not in result.output
        assert _cancel_error_records(caplog) == []

    def test_an_error_after_ctrl_c_in_a_json_add_is_named(
        self, isolated_env, tmp_path, mock_svc, caplog
    ):
        with (
            caplog.at_level(logging.WARNING, logger="lilbee.app.ingest"),
            mock.patch("lilbee.data.ingest.sync", side_effect=_ctrl_c_then_disk_full),
        ):
            result = runner.invoke(app, ["--json", "add", str(self._source(tmp_path))])
        assert result.exit_code == 130, result.output
        assert json.loads(result.output) == {
            "error": f"Add cancelled. scan.txt was not added. {_DISK_FULL_NOTE}",
            "not_added": ["scan.txt"],
        }
        assert [type(r.exc_info[1]) for r in _cancel_error_records(caplog)] == [OSError]

    @pytest.mark.parametrize("flags", [[], ["--json"]], ids=["plain", "json"])
    @pytest.mark.parametrize("kind", ["owned", "new"])
    def test_a_cancelled_add_that_cannot_read_the_registry_still_exits_as_a_cancel(
        self, isolated_env, tmp_path, mock_svc, caplog, kind, flags
    ):
        """config.toml breaks as the Ctrl+C lands; an owned file has no root to un-register."""
        import asyncio
        import tomllib

        src = cfg.documents_dir / "owned.txt" if kind == "owned" else self._source(tmp_path)
        src.write_text("content", encoding="utf-8")

        async def _ctrl_c_as_the_registry_breaks(*, cancel, **_kwargs):
            (cfg.data_root / "config.toml").write_text("linked_roots = [", encoding="utf-8")
            cancel.set()
            raise asyncio.CancelledError

        with (
            caplog.at_level(logging.WARNING, logger="lilbee.app.ingest"),
            mock.patch("lilbee.data.ingest.sync", side_effect=_ctrl_c_as_the_registry_breaks),
        ):
            result = runner.invoke(app, [*flags, "add", str(src)])
        assert result.exit_code == 130, result.output
        # The un-registration of a new root reads the file first, then the naming reads it.
        failures = [r.exc_info[1] for r in _cancel_error_records(caplog)]
        assert [type(failure) for failure in failures] == [tomllib.TOMLDecodeError] * (
            1 if kind == "owned" else 2
        )
        stopped = f"Sync cancelled. It also hit an error: {failures[-1]}."
        if flags:
            assert json.loads(result.output) == {"error": stopped}
        else:
            assert " ".join(result.output.split()).endswith(stopped)

    def test_a_cancelled_add_names_its_file_when_the_held_out_records_cannot_change(
        self, isolated_env, tmp_path, mock_svc
    ):
        """The root goes though its held-out records failed, so the file is still named."""
        import asyncio

        src = self._source(tmp_path)

        async def _ctrl_c_as_the_records_break(*, cancel, **_kwargs):
            broken.start()
            cancel.set()
            raise asyncio.CancelledError

        broken = mock.patch(
            "lilbee.app.ingest.unmark_sources_under", side_effect=OSError("store busy")
        )
        try:
            with mock.patch("lilbee.data.ingest.sync", side_effect=_ctrl_c_as_the_records_break):
                result = runner.invoke(app, ["--json", "add", str(src)])
        finally:
            broken.stop()
        assert result.exit_code == 130, result.output
        assert json.loads(result.output) == {
            "error": "Add cancelled. scan.txt was not added. It also hit an error: store busy.",
            "not_added": ["scan.txt"],
        }
        assert cfg.linked_roots == {}

    def test_a_cancelled_sync_reports_json_in_json_mode(self, mock_svc):
        with mock.patch("lilbee.data.ingest.sync", side_effect=_ctrl_c_sync):
            result = runner.invoke(app, ["--json", "sync"])
        assert result.exit_code == 130, result.output
        assert json.loads(result.output) == {"error": "Sync cancelled."}

    def test_a_cancelled_json_add_reports_json_and_exits_130(
        self, isolated_env, tmp_path, mock_svc
    ):
        src = tmp_path / "source" / "test.txt"
        src.parent.mkdir()
        src.write_text("content", encoding="utf-8")
        with mock.patch("lilbee.data.ingest.sync", side_effect=_ctrl_c_sync) as fake_sync:
            result = runner.invoke(app, ["--json", "add", str(src)])
        assert result.exit_code == 130, result.output
        assert json.loads(result.output) == {
            "error": "Add cancelled. test.txt was not added.",
            "not_added": ["test.txt"],
        }
        _assert_signal_token(fake_sync.call_args.kwargs["cancel"])
        assert cfg.linked_roots == {}

    _STAGES_BEFORE_THE_SYNC = ("crawl", "nothing_registered")

    @staticmethod
    def _crawl_saves_a_page(*, ctrl_c: bool) -> contextlib.ExitStack:
        """Patch the crawler to save one page; with *ctrl_c* the Ctrl+C lands in the crawl."""

        async def _crawl(_url, *, cancel, **_kwargs):
            page = cfg.documents_dir / "_web" / "page.md"
            page.parent.mkdir(parents=True, exist_ok=True)
            page.write_text("hello world " * 50, encoding="utf-8")
            if ctrl_c:
                press_ctrl_c_in_a_run(cancel)
            return [page]

        stage_patch = contextlib.ExitStack()
        stage_patch.enter_context(mock.patch("lilbee.crawler.crawler_available", return_value=True))
        stage_patch.enter_context(mock.patch("lilbee.crawler.crawl_and_save", _crawl))
        return stage_patch

    @staticmethod
    def _ctrl_c_then_the_write_fails(events: list[threading.Event]):
        """A store write the Ctrl+C lands in, which then fails."""

        def _write(_items, _present=None, chunk_settings=None):
            # The write runs on a pool thread; the handler's effect is set here directly.
            events[0].set()
            raise OSError("disk full")

        return _write

    @staticmethod
    def _ctrl_c_as_registration_refuses() -> contextlib.ExitStack:
        """Patch registration so the Ctrl+C lands in it and no path reaches the corpus."""

        from lilbee.app.ingest import RegisterResult

        def _refuse(paths, **_kwargs):
            signal.raise_signal(signal.SIGINT)
            return RegisterResult(name_taken=[path.name for path in paths])

        stage_patch = contextlib.ExitStack()
        for target in ("lilbee.cli.helpers", "lilbee.cli.commands.ingest_sync"):
            stage_patch.enter_context(mock.patch(f"{target}.register_sources", _refuse))
        return stage_patch

    @classmethod
    def _ctrl_c_in(cls, stage: str, events: list[threading.Event], services):
        """Patch an add so the user's Ctrl+C lands at *stage*, a sync stage or one before it."""
        stage_patch, sync_patch = cls._ctrl_c_at(stage, events)
        if stage in ("nothing_registered", "name_taken_with_url"):
            stage_patch = cls._ctrl_c_as_registration_refuses()
        if stage == "name_taken_with_url":
            stage_patch.enter_context(cls._crawl_saves_a_page(ctrl_c=False))
        if stage == "write":
            services.store.write_chunks_batch.side_effect = cls._ctrl_c_then_the_write_fails(events)
        return stage_patch, sync_patch

    @staticmethod
    def _sync_recording_its_cancel(events: list[threading.Event], *, ctrl_c_after: bool):
        """Patch the real sync to record its cancel; with *ctrl_c_after* a Ctrl+C follows it."""

        from lilbee.data import ingest as ingest_mod

        real_sync = ingest_mod.sync

        async def _sync(**kwargs):
            events.append(kwargs["cancel"])
            result = await real_sync(**kwargs)
            if ctrl_c_after:
                press_ctrl_c_in_a_run(kwargs["cancel"])
            return result

        return mock.patch.object(ingest_mod, "sync", _sync)

    @staticmethod
    def _ctrl_c_at(stage: str, events: list[threading.Event]):
        """Patch the real sync so the user's Ctrl+C lands at *stage*."""

        from lilbee.data.ingest import pipeline

        stage_patch: contextlib.AbstractContextManager = contextlib.nullcontext()
        if stage == "registration":
            from lilbee.app.ingest import register_sources

            def _register(paths, **kwargs):
                result = register_sources(paths, **kwargs)
                signal.raise_signal(signal.SIGINT)
                return result

            # The human add registers through the CLI helpers, the JSON add directly.
            stage_patch = contextlib.ExitStack()
            for target in ("lilbee.cli.helpers", "lilbee.cli.commands.ingest_sync"):
                stage_patch.enter_context(mock.patch(f"{target}.register_sources", _register))
        elif stage == "crawl":
            stage_patch = TestSyncCancelledExit._crawl_saves_a_page(ctrl_c=True)
        elif stage == "planning":
            real_discover = pipeline.discover_corpus

            def _discover(*args, **kwargs):
                press_ctrl_c_in_a_run(events[0])
                return real_discover(*args, **kwargs)

            stage_patch = mock.patch.object(pipeline, "discover_corpus", _discover)
        elif stage == "post_ingest":
            real_passes = pipeline._run_post_ingest_passes

            async def _passes(*args, **kwargs):
                press_ctrl_c_in_a_run(events[0])
                return await real_passes(*args, **kwargs)

            stage_patch = mock.patch.object(pipeline, "_run_post_ingest_passes", _passes)
        sync_patch = TestSyncCancelledExit._sync_recording_its_cancel(
            events, ctrl_c_after=stage == "after_sync"
        )
        return stage_patch, sync_patch

    _NOT_ADDED = "Add cancelled. corpus was not added."
    _STAGES_WITH_A_URL = ("crawl", "name_taken_with_url")
    # stage, flags, what the add says as it stops (None: it ends with its result), kept
    _STOPS = (
        ("crawl", [], _NOT_ADDED, False),
        ("nothing_registered", [], _NOT_ADDED, False),
        ("name_taken_with_url", [], _NOT_ADDED, False),
        ("name_taken_with_url", ["--json"], _NOT_ADDED, False),
        ("registration", [], _NOT_ADDED, False),
        ("planning", [], _NOT_ADDED, False),
        ("write", [], f"{_NOT_ADDED} It also hit an error: disk full.", False),
        ("write", ["--json"], f"{_NOT_ADDED} It also hit an error: disk full.", False),
        ("post_ingest", [], "Sync cancelled.", True),
        ("after_sync", [], None, True),
        ("after_sync", ["--json"], None, True),
    )

    @pytest.mark.parametrize(
        ("stage", "flags", "stopped", "kept"),
        [pytest.param(*row, id="-".join([row[0], *row[1]]).replace("--", "")) for row in _STOPS],
    )
    def test_ctrl_c_at_any_stage_of_an_add_follows_one_rule(
        self, isolated_env, tmp_path, monkeypatch, stage, flags, stopped, kept
    ):
        """A Ctrl+C before the add's work is done exits 130 and names what was not added."""
        from tests._ingesting_services import ingesting_services

        corpus = tmp_path / "source" / "corpus"
        corpus.mkdir(parents=True)
        (corpus / "notes.txt").write_text("hello world " * 50, encoding="utf-8")
        services, sources = ingesting_services()
        svc_mod.set_services(services)
        monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
        events: list[threading.Event] = []
        stage_patch, sync_patch = self._ctrl_c_in(stage, events, services)
        args = [*flags, "add", "--data-dir", str(tmp_path), str(corpus)]
        if stage in self._STAGES_WITH_A_URL:
            args.append("https://example.com")
        with stage_patch, sync_patch:
            result = runner.invoke(app, args)
        # A page the crawl saved stays, and a sync that starts sees the Ctrl+C.
        assert (cfg.documents_dir / "_web" / "page.md").is_file() is (
            stage in self._STAGES_WITH_A_URL
        )
        if stage in self._STAGES_BEFORE_THE_SYNC:
            assert events == []
        else:
            assert events and events[0].is_set()
        indexed = stage in ("post_ingest", "after_sync")
        assert ("corpus/notes.txt" in sources) is indexed
        assert ("corpus" in cfg.linked_roots) is kept
        if stopped is None:
            # The work was done when the Ctrl+C arrived: the add reports it and exits 0.
            assert result.exit_code == 0, result.output
            assert "cancelled" not in result.output
            if flags:
                assert json.loads(result.output)["sync"]["added"] == ["corpus/notes.txt"]
            else:
                assert "Added: 1" in result.output
            return
        assert result.exit_code == 130, result.output
        assert isinstance(result.exception, SystemExit)
        assert ("Sync cancelled." in result.output) is (stopped == "Sync cancelled.")
        if flags:
            not_added = {} if kept else {"not_added": ["corpus"]}
            assert json.loads(result.output) == {"error": stopped, **not_added}
        else:
            assert " ".join(result.output.split()).endswith(stopped)

    def test_ctrl_c_while_a_json_add_registers_reports_what_was_not_added(
        self, isolated_env, tmp_path, monkeypatch
    ):
        from tests._ingesting_services import ingesting_services

        src = self._source(tmp_path)
        services, sources = ingesting_services()
        svc_mod.set_services(services)
        monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
        events: list[threading.Event] = []
        stage_patch, sync_patch = self._ctrl_c_at("registration", events)
        with stage_patch, sync_patch:
            result = runner.invoke(app, ["--json", "add", "--data-dir", str(tmp_path), str(src)])
        assert events and events[0].is_set()
        assert result.exit_code == 130, result.output
        assert json.loads(result.output) == {
            "error": "Add cancelled. scan.txt was not added.",
            "not_added": ["scan.txt"],
        }
        assert sources == {}
        assert cfg.linked_roots == {}

    def test_ctrl_c_while_a_json_add_crawls_reports_json_and_starts_no_sync(
        self, isolated_env, tmp_path, monkeypatch
    ):
        from tests._ingesting_services import ingesting_services

        services, sources = ingesting_services()
        svc_mod.set_services(services)
        monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
        events: list[threading.Event] = []
        stage_patch, sync_patch = self._ctrl_c_at("crawl", events)
        with stage_patch, sync_patch:
            result = runner.invoke(
                app, ["--json", "add", "--data-dir", str(tmp_path), "https://example.com"]
            )
        assert result.exit_code == 130, result.output
        assert json.loads(result.output) == {"error": "Add cancelled."}
        assert events == []
        assert sources == {}
        assert (cfg.documents_dir / "_web" / "page.md").is_file()

    @pytest.mark.parametrize("stage", _STAGES_BEFORE_THE_SYNC)
    def test_ctrl_c_before_the_sync_of_a_json_add_names_every_file_given(
        self, isolated_env, tmp_path, monkeypatch, stage
    ):
        from tests._ingesting_services import ingesting_services

        first, second = self._source(tmp_path, "a.txt"), self._source(tmp_path, "b.txt")
        services, sources = ingesting_services()
        svc_mod.set_services(services)
        monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
        events: list[threading.Event] = []
        stage_patch, sync_patch = self._ctrl_c_in(stage, events, services)
        args = ["--json", "add", "--data-dir", str(tmp_path), str(first), str(second)]
        if stage == "crawl":
            args.append("https://example.com")
        with stage_patch, sync_patch:
            result = runner.invoke(app, args)
        assert result.exit_code == 130, result.output
        assert json.loads(result.output) == {
            "error": "Add cancelled. a.txt, b.txt were not added.",
            "not_added": ["a.txt", "b.txt"],
        }
        assert events == []
        assert sources == {}
        assert cfg.linked_roots == {}

    def test_ctrl_c_while_a_sync_plans_exits_130(self, isolated_env, tmp_path, monkeypatch):
        (tmp_path / "documents" / "notes.txt").write_text("hello world", encoding="utf-8")
        monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
        events: list[threading.Event] = []
        stage_patch, sync_patch = self._ctrl_c_at("planning", events)
        with stage_patch, sync_patch:
            result = runner.invoke(app, ["sync", "--data-dir", str(tmp_path)])
        assert events and events[0].is_set()
        assert result.exit_code == 130, result.output
        assert "Sync cancelled." in result.output
        assert isinstance(result.exception, SystemExit)

    def test_a_cancelled_sync_before_ask_exits_130_without_answering(self, mock_svc):
        import asyncio

        with mock.patch(
            "lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=asyncio.CancelledError
        ) as fake_sync:
            result = runner.invoke(app, ["ask", "q"])
        assert result.exit_code == 130, result.output
        assert "Sync cancelled." in result.output
        _assert_signal_token(fake_sync.call_args.kwargs["cancel"])
        mock_svc.searcher.ask_stream.assert_not_called()

    def test_a_cancelled_sync_before_json_ask_reports_json_and_exits_130(self, mock_svc):
        import asyncio

        with mock.patch(
            "lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=asyncio.CancelledError
        ) as fake_sync:
            result = runner.invoke(app, ["--json", "ask", "q"])
        assert result.exit_code == 130, result.output
        assert json.loads(result.output) == {"error": "Sync cancelled."}
        _assert_signal_token(fake_sync.call_args.kwargs["cancel"])
        mock_svc.searcher.ask_raw.assert_not_called()


class TestTerminalSafeSourceNames:
    """A stored source name reaches the terminal without a control character."""

    @pytest.mark.parametrize("name", CONTROL_TITLES)
    def test_the_search_table_writes_no_control_character_of_a_source(self, mock_svc, name):
        from tests._crafted_titles import TERMINAL_CONTROL_RE

        mock_svc.searcher.search_report.return_value = SearchReport(
            [_MOCK_SEARCH_RESULTS[0].model_copy(update={"source": name})]
        )
        result = runner.invoke(app, ["search", "engine oil"])
        assert result.exit_code == 0, result.output
        assert TERMINAL_CONTROL_RE.search(result.output) is None

    @pytest.mark.parametrize("name", CONTROL_TITLES)
    def test_search_json_keeps_the_source_as_stored(self, mock_svc, name):
        mock_svc.searcher.search_report.return_value = SearchReport(
            [_MOCK_SEARCH_RESULTS[0].model_copy(update={"source": name})]
        )
        result = runner.invoke(app, ["--json", "search", "engine oil"])
        assert json.loads(result.output.strip())["results"][0]["source"] == name

    @pytest.mark.parametrize("name", CONTROL_TITLES)
    def test_the_status_table_writes_no_control_character_of_a_filename(
        self, isolated_env, mock_svc, name
    ):
        from tests._crafted_titles import TERMINAL_CONTROL_RE

        mock_svc.store.source_summary.return_value = summary_of(
            [{"filename": name, "file_hash": "h", "chunk_count": 1, "ingested_at": "t"}]
        )
        result = runner.invoke(app, ["status"])
        assert result.exit_code == 0, result.output
        assert TERMINAL_CONTROL_RE.search(result.output) is None

    @pytest.mark.parametrize("name", CONTROL_TITLES)
    def test_the_source_listing_writes_no_control_character_of_a_name(self, mock_svc, name):
        from tests._crafted_titles import TERMINAL_CONTROL_RE

        mock_svc.store.iter_source_heads.return_value = iter([{"filename": name}])
        result = runner.invoke(app, ["status", "--list-sources"])
        assert result.exit_code == 0, result.output
        assert TERMINAL_CONTROL_RE.search(result.output) is None

    @pytest.mark.parametrize("name", CONTROL_TITLES)
    def test_the_wiki_citation_table_writes_no_control_character_of_a_source(self, mock_svc, name):
        from tests._crafted_titles import TERMINAL_CONTROL_RE

        mock_svc.store.get_citations_for_wiki.return_value = [_citation_row(source_filename=name)]
        result = runner.invoke(app, ["wiki", "citations", "wiki/summaries/doc.md"])
        assert result.exit_code == 0, result.output
        assert TERMINAL_CONTROL_RE.search(result.output) is None

    @pytest.mark.parametrize("name", CONTROL_TITLES)
    def test_remove_writes_no_control_character_of_a_name(self, isolated_env, mock_svc, name):
        from lilbee.data.store import RemoveResult
        from tests._crafted_titles import TERMINAL_CONTROL_RE

        mock_svc.store.remove_documents.return_value = RemoveResult(removed=[name], not_found=[])
        result = runner.invoke(app, ["remove", name])
        assert result.exit_code == 0, result.output
        assert "Removed" in result.output
        assert TERMINAL_CONTROL_RE.search(result.output) is None

    @pytest.mark.parametrize("name", CONTROL_TITLES)
    def test_chunks_writes_no_control_character_of_the_source(self, isolated_env, mock_svc, name):
        from tests._crafted_titles import TERMINAL_CONTROL_RE

        mock_svc.store.get_sources.return_value = [{"filename": name, "source": name}]
        mock_svc.store.get_chunks_by_source.return_value = []
        result = runner.invoke(app, ["chunks", name])
        assert result.exit_code == 0, result.output
        assert "0 chunks from" in result.output
        assert TERMINAL_CONTROL_RE.search(result.output) is None


class TestTerminalSafeStoredText:
    """Stored text reaches the terminal without a control character or escape sequence.

    Each test feeds one surface a crafted value and checks the output. The matching
    ``--json`` tests check that the stored value is unchanged.
    """

    @staticmethod
    def _chunk(text: str, source: str = "test.txt") -> SearchChunk:
        return SearchChunk(
            source=source,
            content_type="text",
            page_start=0,
            page_end=0,
            line_start=0,
            line_end=0,
            chunk=text,
            chunk_index=0,
            vector=[0.1] * 768,
        )

    @pytest.mark.parametrize("text", CONTROL_TITLES)
    def test_the_search_table_writes_no_control_character_of_a_preview(self, mock_svc, text):
        from tests._crafted_titles import TERMINAL_CONTROL_RE

        mock_svc.searcher.search_report.return_value = SearchReport(
            [_MOCK_SEARCH_RESULTS[0].model_copy(update={"chunk": text})]
        )
        result = runner.invoke(app, ["search", "engine oil"])
        assert result.exit_code == 0, result.output
        assert TERMINAL_CONTROL_RE.search(result.output) is None

    @pytest.mark.parametrize("text", CONTROL_TITLES)
    def test_search_json_keeps_the_chunk_as_stored(self, mock_svc, text):
        mock_svc.searcher.search_report.return_value = SearchReport(
            [_MOCK_SEARCH_RESULTS[0].model_copy(update={"chunk": text})]
        )
        result = runner.invoke(app, ["--json", "search", "engine oil"])
        assert json.loads(result.output.strip())["results"][0]["chunk"] == text

    @pytest.mark.parametrize("text", CONTROL_TITLES)
    def test_chunks_writes_no_control_character_of_a_preview(self, isolated_env, mock_svc, text):
        from tests._crafted_titles import TERMINAL_CONTROL_RE

        mock_svc.store.get_sources.return_value = [{"filename": "test.txt", "source": "test.txt"}]
        mock_svc.store.get_chunks_by_source.return_value = [self._chunk(text)]
        result = runner.invoke(app, ["chunks", "test.txt"])
        assert result.exit_code == 0, result.output
        assert "1 chunks from" in result.output
        assert TERMINAL_CONTROL_RE.search(result.output) is None

    @pytest.mark.parametrize("text", CONTROL_TITLES)
    def test_chunks_json_keeps_the_chunk_as_stored(self, isolated_env, mock_svc, text):
        mock_svc.store.get_sources.return_value = [{"filename": "test.txt", "source": "test.txt"}]
        mock_svc.store.get_chunks_by_source.return_value = [self._chunk(text)]
        result = runner.invoke(app, ["--json", "chunks", "test.txt"])
        assert json.loads(result.output)["chunks"][0]["chunk"] == text

    @pytest.mark.parametrize("title", CONTROL_TITLES)
    def test_wiki_list_writes_no_control_character_of_a_title(
        self, mock_svc, isolated_env, monkeypatch, title
    ):
        from lilbee.wiki.browse import WikiPageInfo
        from tests._crafted_titles import TERMINAL_CONTROL_RE

        pages = [WikiPageInfo("entities/x", title, "entity", 1, "2026-01-01")]
        monkeypatch.setattr("lilbee.wiki.browse.list_pages", lambda root: pages)
        result = runner.invoke(app, ["wiki", "list"])
        assert result.exit_code == 0, result.output
        assert TERMINAL_CONTROL_RE.search(result.output) is None

    @pytest.mark.parametrize("title", CONTROL_TITLES)
    def test_wiki_list_json_keeps_the_title_as_stored(
        self, mock_svc, isolated_env, monkeypatch, title
    ):
        from lilbee.wiki.browse import WikiPageInfo

        pages = [WikiPageInfo("entities/x", title, "entity", 1, "2026-01-01")]
        monkeypatch.setattr("lilbee.wiki.browse.list_pages", lambda root: pages)
        result = runner.invoke(app, ["--json", "wiki", "list"])
        assert json.loads(result.output)["pages"][0]["title"] == title

    @pytest.mark.parametrize("body", CONTROL_TITLES)
    def test_wiki_read_writes_no_control_character_of_the_body(
        self, mock_svc, isolated_env, monkeypatch, body
    ):
        from lilbee.wiki.browse import WikiPageContent
        from tests._crafted_titles import TERMINAL_CONTROL_RE

        page = WikiPageContent("entities/x", "X", body)
        monkeypatch.setattr("lilbee.wiki.browse.read_page", lambda root, slug: page)
        result = runner.invoke(app, ["wiki", "read", "entities/x"])
        assert result.exit_code == 0, result.output
        assert TERMINAL_CONTROL_RE.search(result.output) is None

    def test_wiki_read_keeps_the_lines_of_a_markdown_body(
        self, mock_svc, isolated_env, monkeypatch
    ):
        body = "# Title\n\n- a\n- b\n\n```py\nx = 1\n```\n"
        from lilbee.wiki.browse import WikiPageContent

        page = WikiPageContent("entities/x", "X", body + "\x1b[31m")
        monkeypatch.setattr("lilbee.wiki.browse.read_page", lambda root, slug: page)
        result = runner.invoke(app, ["wiki", "read", "entities/x"])
        assert result.exit_code == 0, result.output
        assert result.output == body + "\n"

    def test_the_search_table_keeps_the_lines_of_a_preview(self, mock_svc):
        mock_svc.searcher.search_report.return_value = SearchReport(
            [_MOCK_SEARCH_RESULTS[0].model_copy(update={"chunk": "alpha\nbeta\x1b[31m"})]
        )
        result = runner.invoke(app, ["search", "engine oil"])
        assert result.exit_code == 0, result.output
        assert "alpha" in result.output and "beta" in result.output
        assert "alphabeta" not in result.output.replace(" ", "").replace("\n", "|")

    def test_chunks_keeps_the_lines_of_a_preview(self, isolated_env, mock_svc):
        mock_svc.store.get_sources.return_value = [{"filename": "test.txt", "source": "test.txt"}]
        mock_svc.store.get_chunks_by_source.return_value = [self._chunk("alpha\nbeta\x1b[31m")]
        result = runner.invoke(app, ["chunks", "test.txt"])
        assert result.exit_code == 0, result.output
        lines = [line.strip() for line in result.output.splitlines()]
        assert "[0] alpha" in lines and "beta" in lines

    @pytest.mark.parametrize("body", CONTROL_TITLES)
    def test_wiki_read_json_keeps_the_body_as_stored(
        self, mock_svc, isolated_env, monkeypatch, body
    ):
        from lilbee.wiki.browse import WikiPageContent

        page = WikiPageContent("entities/x", "X", body)
        monkeypatch.setattr("lilbee.wiki.browse.read_page", lambda root, slug: page)
        result = runner.invoke(app, ["--json", "wiki", "read", "entities/x"])
        assert json.loads(result.output)["content"] == body

    @pytest.mark.parametrize("text", CONTROL_TITLES)
    def test_the_wiki_citation_table_writes_no_control_character_of_an_excerpt(
        self, mock_svc, text
    ):
        from tests._crafted_titles import TERMINAL_CONTROL_RE

        mock_svc.store.get_citations_for_wiki.return_value = [_citation_row(excerpt=text)]
        result = runner.invoke(app, ["wiki", "citations", "wiki/summaries/doc.md"])
        assert result.exit_code == 0, result.output
        assert TERMINAL_CONTROL_RE.search(result.output) is None

    @pytest.mark.parametrize("text", CONTROL_TITLES)
    def test_the_wiki_prune_table_writes_no_control_character(self, mock_svc, isolated_env, text):
        from lilbee.wiki.prune import PruneAction, PruneRecord, PruneReport
        from tests._crafted_titles import TERMINAL_CONTROL_RE

        cfg.wiki = True
        cfg.wiki_dir = "wiki"
        report = PruneReport(records=[PruneRecord(text, PruneAction.FLAGGED, text)])
        with mock.patch("lilbee.wiki.prune.prune_wiki", return_value=report):
            result = runner.invoke(app, ["wiki", "prune"])
        assert result.exit_code == 0, result.output
        assert TERMINAL_CONTROL_RE.search(result.output) is None

    @pytest.mark.parametrize("name", CONTROL_TITLES)
    def test_the_wiki_dry_run_table_writes_no_control_character_of_a_source(
        self, mock_svc, isolated_env, monkeypatch, name
    ):
        from lilbee.wiki.entity_extractor import EntityKind, ExtractedEntity
        from lilbee.wiki.entity_extractor.base import ChunkRef
        from tests._crafted_titles import TERMINAL_CONTROL_RE

        cfg.wiki = True
        mock_svc.store.get_sources.return_value = []
        extractor = MagicMock()
        extractor.extract.return_value = [
            ExtractedEntity(
                slug="chevrolet",
                kind=EntityKind.ENTITY,
                label="Chevrolet",
                type_hint="ORG",
                chunk_refs=(ChunkRef(source=name, chunk_index=0),),
            ),
        ]
        monkeypatch.setattr(
            "lilbee.wiki.generation.get_entity_extractor", lambda *a, **kw: extractor
        )
        result = runner.invoke(app, ["wiki", "build", "--dry-run"])
        assert result.exit_code == 0, result.output
        assert "chevrolet" in result.output
        assert TERMINAL_CONTROL_RE.search(result.output) is None

    @mock.patch("lilbee.retrieval.concepts.concepts_available", return_value=True)
    @pytest.mark.parametrize("concept", CONTROL_TITLES)
    def test_topics_writes_no_control_character_of_a_concept(self, _avail, mock_svc, concept):
        from lilbee.retrieval.concepts import Community
        from tests._crafted_titles import TERMINAL_CONTROL_RE

        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.top_communities.return_value = [
            Community(cluster_id=0, size=2, concepts=[concept, "plain"]),
        ]
        result = runner.invoke(app, ["topics"])
        assert result.exit_code == 0, result.output
        assert "plain" in result.output
        assert TERMINAL_CONTROL_RE.search(result.output) is None


class TestPartlyReadCliOutput:
    """sync and rebuild report files indexed without some pages."""

    @pytest.mark.parametrize("json_flag", [[], ["--json"]], ids=["plain", "json"])
    def test_rebuild_reports_partly_read_files(self, json_flag):
        from lilbee.data.ingest import SyncResult
        from lilbee.data.store import FailedPage
        from lilbee.data.types import PartialFile

        partly_read = SyncResult(
            added=["scan.pdf"],
            partial=[PartialFile("scan.pdf", [FailedPage.ocr(2, recovered=False)])],
            skipped=["blank.pdf"],
            reasons={"blank.pdf": "no text extracted (0 chunks)"},
        )
        with mock.patch(
            "lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=partly_read
        ):
            result = runner.invoke(app, [*json_flag, "rebuild"])

        assert result.exit_code == 0
        if json_flag:
            payload = json.loads(result.output)
            assert payload["partial"] == [
                {
                    "name": "scan.pdf",
                    "pages": [{"page": 2, "error": "OCR failed", "recovered": False}],
                }
            ]
            assert payload["reasons"] == {"blank.pdf": "no text extracted (0 chunks)"}
        else:
            assert "Partly read: 1" in result.output
            assert "Could not read page 2 of scan.pdf: OCR failed." in result.output

    def test_rebuild_without_partly_read_files_prints_no_partly_read_line(self):
        from lilbee.data.ingest import SyncResult

        clean = SyncResult(added=["a.txt"])
        with mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=clean):
            result = runner.invoke(app, ["rebuild"])

        assert "Partly read" not in result.output

    def test_sync_json_carries_partial_files_and_reasons(self):
        from lilbee.data.ingest import SyncResult
        from lilbee.data.store import FailedPage
        from lilbee.data.types import PartialFile

        partly_read = SyncResult(
            added=["scan.pdf"],
            partial=[PartialFile("scan.pdf", [FailedPage.ocr(2, recovered=False)])],
            failed=["bad.pdf"],
            reasons={"bad.pdf": "the file is encrypted"},
        )
        with mock.patch(
            "lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=partly_read
        ):
            result = runner.invoke(app, ["--json", "sync"])

        payload = json.loads(result.output)
        assert payload["partial"] == [
            {"name": "scan.pdf", "pages": [{"page": 2, "error": "OCR failed", "recovered": False}]}
        ]
        assert payload["reasons"] == {"bad.pdf": "the file is encrypted"}

    @pytest.mark.parametrize("json_flag", [[], ["--json"]], ids=["plain", "json"])
    def test_add_reports_partly_read_files(self, json_flag, isolated_env, tmp_path):
        from lilbee.data.ingest import SyncResult
        from lilbee.data.store import FailedPage
        from lilbee.data.types import PartialFile

        src = tmp_path / "source" / "scan.pdf"
        src.parent.mkdir()
        src.write_bytes(b"%PDF-1.4")
        partly_read = SyncResult(
            added=["scan.pdf"],
            partial=[PartialFile("scan.pdf", [FailedPage.ocr(2, recovered=False)])],
        )
        with mock.patch(
            "lilbee.data.ingest.sync", new_callable=AsyncMock, return_value=partly_read
        ):
            result = runner.invoke(app, [*json_flag, "add", str(src)])

        assert result.exit_code == 0
        if json_flag:
            sync = json.loads(result.output.strip())["sync"]
            assert sync["partial"] == [
                {
                    "name": "scan.pdf",
                    "pages": [{"page": 2, "error": "OCR failed", "recovered": False}],
                }
            ]
        else:
            assert "Partly read: 1" in result.output
            assert "Could not read page 2 of scan.pdf: OCR failed." in result.output


_Site = tuple[contextlib.AbstractContextManager[object], list[str]]


def _sync_site(failure: BaseException) -> _Site:
    return (
        mock.patch(
            "lilbee.cli.commands.ingest_sync.run_sync_with_signal_cancel", side_effect=failure
        ),
        ["sync"],
    )


def _rebuild_site(failure: BaseException) -> _Site:
    return (
        mock.patch(
            "lilbee.cli.commands.ingest_sync.run_sync_with_signal_cancel", side_effect=failure
        ),
        ["rebuild"],
    )


def _chat_model_site(failure: BaseException) -> _Site:
    return (
        mock.patch("lilbee.modelhub.models.ensure_chat_model", side_effect=failure),
        ["ask", "--no-sync", "oil capacity?"],
    )


def _embedder_site(failure: BaseException) -> _Site:
    return (
        mock.patch.object(svc_mod.get_services().embedder, "validate_model", side_effect=failure),
        ["ask", "--no-sync", "oil capacity?"],
    )


def _answer_site(failure: BaseException) -> _Site:
    searcher = svc_mod.get_services().searcher
    stack = contextlib.ExitStack()
    stack.enter_context(mock.patch.object(searcher, "ask_raw", side_effect=failure))
    stack.enter_context(mock.patch.object(searcher, "ask_stream", side_effect=failure))
    return stack, ["ask", "--no-sync", "oil capacity?"]


_JSON_ERROR_SITES = pytest.mark.parametrize(
    "site",
    [_sync_site, _rebuild_site, _chat_model_site, _embedder_site, _answer_site],
    ids=["sync", "rebuild", "chat-model-check", "embedder-check", "answer"],
)


class TestJsonErrorOnOsAndValueErrors:
    """Under --json, an OSError or ValueError from a step is the one JSON error object."""

    @_JSON_ERROR_SITES
    @pytest.mark.parametrize("kind", ["os-error", "value-error", "lock-timeout"])
    def test_json_prints_one_error_object_and_exits_1(self, isolated_env, site, kind):
        from lilbee.runtime.lock import LockTimeoutError

        failure = {
            "os-error": OSError("disk full"),
            "value-error": ValueError("bad state"),
            "lock-timeout": LockTimeoutError("lock busy"),
        }[kind]
        patcher, args = site(failure)
        with patcher:
            result = runner.invoke(app, ["--json", *args])

        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert json.loads(result.stdout) == {"error": str(failure)}

    @_JSON_ERROR_SITES
    @pytest.mark.parametrize(
        "failure",
        [OSError("disk full"), ValueError("bad state")],
        ids=["os-error", "value-error"],
    )
    def test_text_mode_lets_the_error_escape(self, isolated_env, site, failure):
        patcher, args = site(failure)
        with patcher:
            result = runner.invoke(app, args)

        assert result.exception is failure
        assert result.stdout == ""

    @_JSON_ERROR_SITES
    def test_json_lets_a_key_error_escape(self, isolated_env, site):
        bug = KeyError("bug")
        patcher, args = site(bug)
        with patcher:
            result = runner.invoke(app, ["--json", *args])

        assert result.exception is bug
        assert result.stdout == ""


_AddSite = Callable[[BaseException], contextlib.AbstractContextManager[object]]
_ADD_URL = "https://example.com"


def _add_validate_site(failure: BaseException) -> contextlib.AbstractContextManager[object]:
    return mock.patch("lilbee.cli.commands.ingest_sync._validate_file_paths", side_effect=failure)


def _add_register_site(failure: BaseException) -> contextlib.AbstractContextManager[object]:
    stack = contextlib.ExitStack()
    stack.enter_context(
        mock.patch("lilbee.cli.commands.ingest_sync.register_sources", side_effect=failure)
    )
    stack.enter_context(mock.patch("lilbee.cli.helpers.register_paths", side_effect=failure))
    return stack


def _add_sync_site(failure: BaseException) -> contextlib.AbstractContextManager[object]:
    return mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=failure)


_ADD_FILE_SITES = pytest.mark.parametrize(
    "site",
    [_add_validate_site, _add_register_site, _add_sync_site],
    ids=["validate-paths", "register", "sync"],
)


def _add_source(tmp_path: Path) -> str:
    src = tmp_path / "source" / "manual.txt"
    src.parent.mkdir()
    src.write_text("Engine oil capacity is 5 quarts.", encoding="utf-8")
    return str(src)


class TestAddJsonErrorOnOsAndValueErrors:
    """Under --json, an OSError or ValueError from a step of add is the one JSON error object."""

    @_ADD_FILE_SITES
    @pytest.mark.parametrize(
        "failure",
        [OSError("disk full"), ValueError("bad state")],
        ids=["os-error", "value-error"],
    )
    def test_json_prints_one_error_object_and_exits_1(
        self, isolated_env, tmp_path, site: _AddSite, failure
    ):
        with site(failure):
            result = runner.invoke(app, ["--json", "add", _add_source(tmp_path)])

        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert json.loads(result.stdout) == {"error": str(failure)}

    @_ADD_FILE_SITES
    @pytest.mark.parametrize(
        "failure",
        [OSError("disk full"), ValueError("bad state")],
        ids=["os-error", "value-error"],
    )
    def test_text_mode_lets_the_error_escape(self, isolated_env, tmp_path, site: _AddSite, failure):
        with site(failure):
            result = runner.invoke(app, ["add", _add_source(tmp_path)])

        assert type(result.exception) is type(failure)
        assert str(result.exception) == str(failure)
        assert '"error"' not in result.stdout

    @_ADD_FILE_SITES
    def test_json_lets_a_key_error_escape(self, isolated_env, tmp_path, site: _AddSite):
        bug = KeyError("bug")
        with site(bug):
            result = runner.invoke(app, ["--json", "add", _add_source(tmp_path)])

        assert type(result.exception) is KeyError
        assert result.stdout == ""

    def test_json_prints_a_crawl_os_error_as_the_one_error_object(self, isolated_env):
        failure = OSError("cannot read the crawl record")
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=failure),
        ):
            result = runner.invoke(app, ["--json", "add", _ADD_URL])

        assert result.exit_code == 1
        assert json.loads(result.stdout) == {"error": str(failure)}

    def test_text_mode_lets_a_crawl_os_error_escape(self, isolated_env):
        failure = OSError("cannot read the crawl record")
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=failure),
        ):
            result = runner.invoke(app, ["add", _ADD_URL])

        assert result.exception is failure
        assert result.stdout == ""

    def test_json_lets_a_crawl_key_error_escape(self, isolated_env):
        bug = KeyError("bug")
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch("lilbee.crawler.crawl_and_save", side_effect=bug),
        ):
            result = runner.invoke(app, ["--json", "add", _ADD_URL])

        assert result.exception is bug
        assert result.stdout == ""


class TestAddJsonErrorKeepsTheCrawlFailures:
    """A late OSError or ValueError still reports the sources and pages the crawl lost."""

    @pytest.mark.parametrize(
        "failure",
        [OSError("disk full"), ValueError("bad state")],
        ids=["os-error", "value-error"],
    )
    def test_json_error_lists_the_failed_sources_and_pages(self, isolated_env, failure):
        outcome = _CrawlOutcome(
            saved=[Path("a.md")],
            failed=[_FailedSource("https://gone.example", "refused")],
            page_failures=[_FailedSource("https://example.com/b", "HTTP 500")],
        )
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch(
                "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=outcome
            ),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=failure),
        ):
            result = runner.invoke(app, ["--json", "add", "https://example.com"])

        assert result.exit_code == 1
        assert json.loads(result.stdout) == {
            "error": str(failure),
            "failed_pages": [{"url": "https://example.com/b", "reason": "HTTP 500"}],
            "failed": [{"url": "https://gone.example", "reason": "refused"}],
        }

    def test_text_mode_still_lets_the_error_escape(self, isolated_env):
        failure = OSError("disk full")
        outcome = _CrawlOutcome(
            saved=[Path("a.md")],
            failed=[_FailedSource("https://gone.example", "refused")],
        )
        with (
            mock.patch("lilbee.crawler.crawler_available", return_value=True),
            mock.patch(
                "lilbee.cli.commands.ingest_sync._crawl_urls_blocking", return_value=outcome
            ),
            mock.patch("lilbee.data.ingest.sync", new_callable=AsyncMock, side_effect=failure),
        ):
            result = runner.invoke(app, ["add", "https://example.com"])

        assert type(result.exception) is OSError
        assert '"error"' not in result.stdout

    def test_json_prints_an_unreadable_path_as_the_one_error_object(self, isolated_env, tmp_path):
        src = _add_source(tmp_path)
        real_exists = Path.exists

        def _exists(self: Path) -> bool:
            if str(self) == src:
                raise PermissionError(13, "Permission denied", src)
            return real_exists(self)

        with mock.patch.object(Path, "exists", _exists):
            result = runner.invoke(app, ["--json", "add", src])

        assert result.exit_code == 1
        assert json.loads(result.stdout) == {"error": f"[Errno 13] Permission denied: {src!r}"}
