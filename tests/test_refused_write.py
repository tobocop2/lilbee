"""What each surface says, and keeps, when the library cannot be written."""

from __future__ import annotations

import errno
import json
import os
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from filelock import FileLock
from litestar.testing import TestClient
from typer.testing import CliRunner

from lilbee.app import services as svc_mod
from lilbee.cli import app
from lilbee.cli.tui.screens.chat_helpers import remember_from_input
from lilbee.core.client_text import client_words
from lilbee.core.config import cfg
from lilbee.data.store import ChunkWrite, Store
from lilbee.runtime.lock import LibraryUnlockableError, write_lock
from lilbee.wiki.shared import WikiSubdir
from tests._mcp_client import mcp_client
from tests.conftest import make_mock_services, write_wiki_page

SOURCE = "notes.md"
REASON = "Permission denied"
PLAIN = "Cannot write to the library"
WHAT_TO_DO = "its disk has free space, then try again."

COMMANDS = {
    "remove": ["remove", SOURCE],
    "wiki-wipe": ["wiki", "wipe", "--yes"],
    "memory-add": ["memory", "add", "uses rust"],
}
TOOLS = {
    "remove": ("remove", {"names": [SOURCE]}),
    "wiki-wipe": ("wiki_wipe", {"confirm": True}),
    "memory-add": ("memory_remember", {"text": "uses rust", "agent_id": "tester"}),
}
ROUTES = {
    "remove": ("POST", "/api/documents/remove", {"names": [SOURCE]}),
    "wiki-wipe": ("DELETE", "/api/wiki", None),
    "memory-add": ("POST", "/api/memories", {"text": "uses rust"}),
}


@pytest.fixture(autouse=True)
def library(wiki_isolated_env: Path, monkeypatch):
    """A library with one source and one wiki page."""
    monkeypatch.delenv("LILBEE_DATA", raising=False)
    cfg.memory_enabled = True
    store = Store(cfg)
    record = {
        "source": SOURCE,
        "content_type": "text",
        "chunk_type": "raw",
        "page_start": 0,
        "page_end": 0,
        "line_start": 0,
        "line_end": 0,
        "chunk": "text",
        "chunk_index": 0,
        "vector": [0.1] * cfg.embedding_dim,
    }
    store.write_chunks_batch([ChunkWrite(SOURCE, "h1", [record], needs_cleanup=True)])
    embedder = mock.MagicMock()
    embedder.embed.return_value = np.full(cfg.embedding_dim, 0.1, dtype=np.float32)
    svc_mod.set_services(make_mock_services(store=store, embedder=embedder))
    write_wiki_page(wiki_isolated_env, str(WikiSubdir.CONCEPTS), "topic", "# Topic\n")
    yield store
    svc_mod.set_services(None)


@pytest.fixture
def unlockable():
    """Refuse the lock file of the library, as a folder without write permission does."""
    real = FileLock.acquire

    def acquire(self: FileLock, *args, **kwargs):
        if Path(self.lock_file).parent == cfg.lancedb_dir:
            raise PermissionError(errno.EACCES, REASON, self.lock_file)
        return real(self, *args, **kwargs)

    with mock.patch.object(FileLock, "acquire", acquire):
        yield


def _kept(store: Store) -> bool:
    page = cfg.data_root / "wiki" / WikiSubdir.CONCEPTS / "topic.md"
    return page.is_file() and [row["filename"] for row in store.get_sources()] == [SOURCE]


def _logged_once(caplog: pytest.LogCaptureFixture) -> bool:
    """Whether one record of the log names the folder and the cause."""
    texts = [caplog.handler.format(record) for record in caplog.records]
    named = [text for text in texts if str(cfg.lancedb_dir) in text]
    return len(named) == 1 and REASON in named[0]


@pytest.mark.parametrize("change", COMMANDS)
@pytest.mark.parametrize("flags", [[], ["--json"]], ids=["text", "json"])
def test_a_command_ends_with_the_plain_error(library, unlockable, change, flags):
    result = CliRunner().invoke(app, [*flags, *COMMANDS[change]])

    said = json.loads(result.output)["error"] if flags else " ".join(result.output.split())
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert PLAIN in said
    assert REASON in said
    assert WHAT_TO_DO in said
    assert _kept(library)


@pytest.mark.parametrize("change", TOOLS)
async def test_a_tool_returns_the_plain_error(library, unlockable, change, caplog):
    name, arguments = TOOLS[change]
    async with mcp_client() as (session, _init, _drop):
        result = await session.call_tool(name, arguments)

    said = json.loads(result.content[0].text)["error"]
    assert said.startswith(f"{PLAIN}: ")
    assert REASON in said
    assert said.endswith(WHAT_TO_DO)
    assert str(cfg.data_root) not in result.content[0].text
    assert _logged_once(caplog)
    assert _kept(library)


@pytest.mark.parametrize("change", ROUTES)
def test_a_route_answers_409_with_the_plain_error_and_no_path(library, unlockable, change, caplog):
    import lilbee.server.auth as auth_mod
    from lilbee.server.app import create_app

    method, path, body = ROUTES[change]
    auth_mod.session_manager.disable()
    try:
        answer = TestClient(create_app()).request(method, path, json=body)
    finally:
        auth_mod.session_manager.cleanup()

    said = answer.json()["detail"]
    assert answer.status_code == 409
    assert said.startswith(f"{PLAIN}: ")
    assert REASON in said
    assert said.endswith(WHAT_TO_DO)
    assert str(cfg.data_root) not in answer.text
    assert _logged_once(caplog)
    assert _kept(library)


@contextmanager
def _full_disk() -> Iterator[None]:
    """A full disk under the library alone: the bytes of a file made there are refused."""
    make_file, sync = tempfile.TemporaryFile, os.fsync
    in_library: set[tuple[int, int]] = set()

    def identity(descriptor: int) -> tuple[int, int]:
        status = os.fstat(descriptor)
        return status.st_dev, status.st_ino

    def temporary_file(*args, **kwargs):
        made = make_file(*args, **kwargs)
        if kwargs.get("dir") == cfg.lancedb_dir:
            in_library.add(identity(made.fileno()))
        return made

    def fsync(descriptor: int) -> None:
        if identity(descriptor) in in_library:
            raise OSError(errno.ENOSPC, "No space left on device")
        sync(descriptor)

    with (
        mock.patch("tempfile.TemporaryFile", temporary_file),
        mock.patch("os.fsync", fsync),
    ):
        yield


def test_a_wipe_on_a_full_disk_keeps_the_pages(library):
    """The lock file is there already, so only a write finds the full disk."""
    with _full_disk():
        result = CliRunner().invoke(app, ["wiki", "wipe", "--yes"])

    assert result.exit_code == 1
    assert "No space left on device" in " ".join(result.output.split())
    assert _kept(library)


def test_a_refused_wipe_keeps_the_record_of_the_page_index(library):
    from lilbee.wiki.wipe import wipe_wiki

    with (
        _full_disk(),
        mock.patch.object(library, "forget_wiki_refreshed") as forget,
        pytest.raises(LibraryUnlockableError),
    ):
        wipe_wiki(library)

    forget.assert_not_called()


def test_the_check_of_a_library_leaves_nothing_behind(library):
    before = sorted(cfg.lancedb_dir.rglob("*"))

    library.require_writable()

    assert sorted(cfg.lancedb_dir.rglob("*")) == before


def _write_is_refused(_library: Store) -> None:
    with write_lock(cfg.lancedb_dir):
        pass


@pytest.mark.parametrize(
    "change", [_write_is_refused, Store.require_writable], ids=["any-write", "the-check"]
)
def test_the_error_for_a_person_names_the_folder(
    library, unlockable, change: Callable[[Store], None]
):
    with pytest.raises(LibraryUnlockableError) as refused:
        change(library)

    assert str(cfg.lancedb_dir) in str(refused.value)
    assert str(cfg.lancedb_dir) not in client_words(refused.value)


def test_a_refused_wipe_names_the_folder(library):
    with _full_disk(), pytest.raises(LibraryUnlockableError) as refused:
        library.require_writable()

    assert f"at {cfg.lancedb_dir}: " in str(refused.value)


def test_remember_in_the_terminal_app_says_why_it_failed(library, unlockable):
    outcome = remember_from_input("uses rust")
    assert outcome.severity == "error"
    assert outcome.message.startswith(PLAIN)
    assert str(cfg.lancedb_dir) in outcome.message


def test_an_export_in_the_terminal_app_says_why_it_failed(library, tmp_path):
    from lilbee.cli.tui.screens.chat import ChatScreen

    screen = mock.MagicMock()
    refused = LibraryUnlockableError(f"{PLAIN} at {tmp_path}")
    with (
        mock.patch("lilbee.app.dataset.export_to_path", side_effect=refused),
        mock.patch("lilbee.cli.tui.screens.chat.call_from_thread") as shown,
        pytest.raises(RuntimeError, match=PLAIN),
    ):
        ChatScreen._do_export(screen, str(tmp_path / "pages.parquet"), mock.MagicMock())

    shown.assert_called_once_with(screen, screen.notify, str(refused), severity="error")
