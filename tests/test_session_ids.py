"""A session id names one saved session, on every surface that takes an id."""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import AsyncMock
from urllib.parse import quote

import acp
import pytest
from litestar.testing import TestClient
from typer.testing import CliRunner

from lilbee import mcp_server
from lilbee.acp_server import LilbeeAgent
from lilbee.app import services as svc_mod
from lilbee.cli import app
from lilbee.core.config import cfg
from lilbee.server import auth
from lilbee.server.app import create_app
from lilbee.server.handlers import rag
from lilbee.server.models import CompactionInfo
from lilbee.sessions import (
    MessageRole,
    SessionMessage,
    SessionNotFoundError,
    SessionOrigin,
    SessionStore,
    TitleSource,
)
from tests.conftest import make_mock_services

needs_symlinks = pytest.mark.skipif(
    sys.platform == "win32", reason="a symlink needs a privilege on Windows"
)

MESSAGE = SessionMessage(role=MessageRole.USER, content="hello")

IdMaker = Callable[[Path, str], str]

# Each maker gets the sessions folder and the id of a saved session. The folder
# "elsewhere" and the subfolder "nested" each hold a whole session log, "log".
OTHER_IDS: dict[str, IdMaker] = {
    "unknown": lambda folder, saved: "nope",
    "climbing": lambda folder, saved: "../../elsewhere/log",
    "absolute": lambda folder, saved: str(folder.parent.parent / "elsewhere" / "log"),
    "in-a-subfolder": lambda folder, saved: "nested/log",
    "name-in-a-subfolder": lambda folder, saved: "log",
    "saved-by-its-absolute-path": lambda folder, saved: str(folder / saved),
    "saved-behind-a-dot": lambda folder, saved: f"./{saved}",
    "saved-behind-a-double-separator": lambda folder, saved: f".//{saved}",
    "saved-through-a-subfolder": lambda folder, saved: f"nested/../{saved}",
    "saved-with-its-suffix": lambda folder, saved: f"{saved}.jsonl",
    "saved-in-upper-case": lambda folder, saved: saved.upper(),
    "backslashes": lambda folder, saved: "..\\..\\elsewhere\\log",
    "drive": lambda folder, saved: "C:log",
    "share": lambda folder, saved: "\\\\server\\share\\log",
    "stream": lambda folder, saved: f"{saved}.jsonl:log",
    "device": lambda folder, saved: "NUL",
    "empty": lambda folder, saved: "",
    "dot": lambda folder, saved: ".",
    "two-dots": lambda folder, saved: "..",
    "null-character": lambda folder, saved: f"{saved}\0",
    "newline": lambda folder, saved: f"{saved}\n",
    "lone-surrogate": lambda folder, saved: f"{saved}\ud800",
    "too-long": lambda folder, saved: "x" * 5000,
}

STORE_CALLS: dict[str, Callable[[SessionStore, str], object]] = {
    "get": lambda store, sid: store.get(sid),
    "fork": lambda store, sid: store.fork(sid),
    "add_message": lambda store, sid: store.add_message(sid, MESSAGE),
    "add_message_as_a_surface": lambda store, sid: store.add_message(
        sid, MESSAGE, surface=SessionOrigin.TUI
    ),
    "transfer": lambda store, sid: store.transfer(sid, SessionOrigin.MCP),
    "set_title": lambda store, sid: store.set_title(sid, "t", TitleSource.CUSTOM),
    "set_summary": lambda store, sid: store.set_summary(sid, "s"),
    "delete": lambda store, sid: store.delete(sid),
}

MCP_CALLS: dict[str, Callable[[str], dict[str, object]]] = {
    "session_get": mcp_server.session_get,
    "session_fork": mcp_server.session_fork,
    "session_add_message": lambda sid: mcp_server.session_add_message(sid, "user", "hello"),
    "session_add_message_claim": lambda sid: mcp_server.session_add_message(
        sid, "user", "hello", claim=True
    ),
    "session_set_summary": lambda sid: mcp_server.session_set_summary(sid, "s"),
    "session_rename": lambda sid: mcp_server.session_rename(sid, "t"),
    "session_delete": mcp_server.session_delete,
}

REST_CALLS: dict[str, tuple[str, str, dict[str, object] | None]] = {
    "get": ("GET", "", None),
    "markdown": ("GET", "/markdown", None),
    "messages": ("POST", "/messages", {"role": "user", "content": "hello"}),
    "fork": ("POST", "/fork", {}),
    "claim": ("POST", "/claim", None),
    "summary": ("PUT", "/summary", {"summary": "s"}),
    "rename": ("PATCH", "", {"title": "t"}),
    "delete": ("DELETE", "", None),
}

CLI_CALLS: dict[str, tuple[str, ...]] = {
    "show": (),
    "fork": (),
    "export": (),
    "rename": ("t",),
    "delete": ("--yes",),
}


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The sessions folder of an isolated library, with agent sessions on."""
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(cfg, "data_dir", tmp_path / "data")
    monkeypatch.setattr(cfg, "mcp_sessions_enabled", True)
    return tmp_path / "data" / "sessions"


@pytest.fixture
def store(folder: Path) -> Iterator[SessionStore]:
    services = make_mock_services()
    svc_mod.set_services(services)
    yield services.session_store
    svc_mod.set_services(None)


@pytest.fixture
def saved(store: SessionStore, folder: Path, tmp_path: Path) -> str:
    """A saved agent session, with a copy of its log in two other folders."""
    session_id = store.create("m", "both", SessionOrigin.MCP)
    store.add_message(session_id, MESSAGE)
    for other in (tmp_path / "elsewhere", folder / "nested"):
        other.mkdir()
        shutil.copy(folder / f"{session_id}.jsonl", other / "log.jsonl")
    return session_id


@pytest.fixture
def client(store: SessionStore) -> Iterator[TestClient]:
    auth.session_manager.disable()
    yield TestClient(create_app())
    auth.session_manager.cleanup()


def _files(root: Path) -> dict[str, bytes]:
    """Every file below *root* with its bytes."""
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _import_log(store: SessionStore, folder: Path, name: str) -> Path:
    """Save a session's log under the file name *name*, as a user who copies a file does."""
    path = folder / f"{store.create('m', 'both', SessionOrigin.MCP)}.jsonl"
    return path.rename(folder / f"{name}.jsonl")


@pytest.mark.parametrize("call", STORE_CALLS)
@pytest.mark.parametrize("kind", OTHER_IDS)
def test_the_store_knows_only_the_ids_of_saved_sessions(
    store: SessionStore, saved: str, folder: Path, tmp_path: Path, kind: str, call: str
) -> None:
    session_id = OTHER_IDS[kind](folder, saved)
    before = _files(tmp_path)

    with pytest.raises(SessionNotFoundError) as raised:
        STORE_CALLS[call](store, session_id)

    assert raised.value.session_id == session_id
    assert _files(tmp_path) == before


@pytest.mark.parametrize("call", MCP_CALLS)
@pytest.mark.parametrize("kind", OTHER_IDS)
def test_an_mcp_tool_answers_as_for_an_unknown_session(
    store: SessionStore, saved: str, folder: Path, tmp_path: Path, kind: str, call: str
) -> None:
    session_id = OTHER_IDS[kind](folder, saved)
    before = _files(tmp_path)

    assert MCP_CALLS[call](session_id) == {"error": f"No session with id {session_id!r}"}
    assert _files(tmp_path) == before


@pytest.mark.parametrize("call", REST_CALLS)
@pytest.mark.parametrize("kind", [k for k in OTHER_IDS if k not in ("empty", "lone-surrogate")])
def test_a_route_answers_404(
    client: TestClient, saved: str, folder: Path, tmp_path: Path, kind: str, call: str
) -> None:
    method, tail, body = REST_CALLS[call]
    session_id = quote(OTHER_IDS[kind](folder, saved), safe="").replace(".", "%2E")
    before = _files(tmp_path)

    reply = client.request(method, f"/api/sessions/{session_id}{tail}", json=body)

    assert reply.status_code == 404
    assert _files(tmp_path) == before


@pytest.mark.parametrize("kind", OTHER_IDS)
def test_the_notes_of_a_chat_go_to_no_other_file(
    store: SessionStore, saved: str, folder: Path, tmp_path: Path, kind: str
) -> None:
    before = _files(tmp_path)

    warning = rag._persist_summary(
        OTHER_IDS[kind](folder, saved), CompactionInfo(summary="notes", condensed=1, stranded=0)
    )

    assert warning is None
    assert _files(tmp_path) == before


@pytest.mark.parametrize("kind", OTHER_IDS)
async def test_an_editor_loads_no_other_file(
    store: SessionStore, saved: str, folder: Path, tmp_path: Path, kind: str
) -> None:
    session_id = OTHER_IDS[kind](folder, saved)
    # An editor loads the sessions of a person, so the log elsewhere is one.
    for log in (tmp_path / "elsewhere" / "log.jsonl", folder / "nested" / "log.jsonl"):
        log.write_text(log.read_text(encoding="utf-8").replace('"mcp"', '"tui"'), encoding="utf-8")
    store.transfer(saved, SessionOrigin.TUI)
    before = _files(tmp_path)
    agent = LilbeeAgent(AsyncMock())
    agent.on_connect(AsyncMock())

    with pytest.raises(acp.RequestError) as raised:
        await agent.load_session(session_id=session_id)

    assert str(raised.value) == f"No session with id {session_id!r}"
    assert _files(tmp_path) == before


@pytest.mark.parametrize("call", CLI_CALLS)
@pytest.mark.parametrize("kind", ["climbing", "absolute", "in-a-subfolder", "saved-behind-a-dot"])
def test_a_command_finds_no_other_file(
    store: SessionStore, saved: str, folder: Path, tmp_path: Path, kind: str, call: str
) -> None:
    session_id = OTHER_IDS[kind](folder, saved)
    before = _files(tmp_path / "elsewhere") | _files(folder)

    result = CliRunner().invoke(
        app,
        ["--json", "--data-dir", str(tmp_path), "sessions", call, session_id, *CLI_CALLS[call]],
    )

    assert result.exit_code == 1
    assert json.loads(result.output) == {"error": f"No session matching {session_id!r}."}
    assert _files(tmp_path / "elsewhere") | _files(folder) == before


@pytest.mark.parametrize(
    "name",
    ["2024 notes", "chat.backup", "Übersicht", "-dash", "~home", "a%2Fb", "..two", "x" * 100],
)
def test_an_imported_session_keeps_its_file_name_as_its_id(
    store: SessionStore, folder: Path, name: str
) -> None:
    path = _import_log(store, folder, name)

    (listed,) = [meta.id for meta in store.list()]
    store.set_title(listed, "renamed", TitleSource.CUSTOM)
    store.add_message(listed, MESSAGE, surface=SessionOrigin.MCP)

    session = store.get(listed)
    assert (session.meta.title, session.messages[0].content) == ("renamed", "hello")
    assert store.get(store.fork(listed, origin=SessionOrigin.MCP)).meta.forked_from == listed
    store.delete(listed)
    assert not path.exists()


@needs_symlinks
def test_a_session_folder_that_is_a_link_still_works(
    store: SessionStore, folder: Path, tmp_path: Path
) -> None:
    session_id = store.create("m", "both")
    synced = folder.rename(tmp_path / "synced")
    os.symlink(synced, folder, target_is_directory=True)

    store.set_title(session_id, "renamed", TitleSource.CUSTOM)

    assert store.get(session_id).meta.title == "renamed"


@needs_symlinks
def test_a_session_that_the_user_linked_into_the_folder_opens(
    store: SessionStore, folder: Path, tmp_path: Path
) -> None:
    kept = _import_log(store, folder, "kept").rename(tmp_path / "kept.jsonl")
    os.symlink(kept, folder / "kept.jsonl")

    store.set_title("kept", "renamed", TitleSource.CUSTOM)
    assert store.get("kept").meta.title == "renamed"
    before = kept.read_bytes()
    store.delete("kept")

    assert not os.path.lexists(folder / "kept.jsonl")
    assert kept.read_bytes() == before


@needs_symlinks
@pytest.mark.parametrize("call", STORE_CALLS)
def test_a_link_to_a_missing_file_is_no_session(
    store: SessionStore, saved: str, folder: Path, tmp_path: Path, call: str
) -> None:
    os.symlink(tmp_path / "missing.jsonl", folder / "gone.jsonl")

    with pytest.raises(SessionNotFoundError):
        STORE_CALLS[call](store, "gone")

    assert not (tmp_path / "missing.jsonl").exists()
    assert not (folder / "gone.jsonl.lock").exists()


@pytest.mark.parametrize("call", STORE_CALLS)
def test_a_folder_with_a_session_name_is_no_session(
    store: SessionStore, saved: str, folder: Path, call: str
) -> None:
    (folder / "dir.jsonl").mkdir()

    with pytest.raises(SessionNotFoundError):
        STORE_CALLS[call](store, "dir")

    assert not (folder / "dir.jsonl.lock").exists()


def test_no_session_is_known_before_the_first_one(store: SessionStore, folder: Path) -> None:
    with pytest.raises(SessionNotFoundError):
        store.get("nope")
    assert not folder.exists()
