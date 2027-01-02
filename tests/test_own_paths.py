"""lilbee takes none of its own files as a source, however a caller names them."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

import lilbee.app.services as svc_mod
from lilbee.app.ingest import names_outside_corpus, register_sources
from lilbee.core import settings
from lilbee.core.config import cfg
from lilbee.core.system import DiskSpelling
from lilbee.data.ingest import discover_files, sync
from lilbee.data.ingest.discovery import discover_dir
from lilbee.data.ingest.own_paths import OwnPaths
from lilbee.data.store import SourceType, Store
from lilbee.data.types import ShardId
from lilbee.server import auth as auth_mod
from lilbee.server.auth import AuthMiddleware
from lilbee.server.mcp_mount import build_mcp_mount
from tests._mcp_client import mcp_client
from tests.conftest import make_mock_services
from tests.test_store import _titled_records
from tests.test_system import _lstat_ignoring_case

_AGENT_KEY = "agent-" + "a" * 40
_PERSON_KEY = "person-" + "p" * 40
_PRESET_KEY = "preset-" + "s" * 40


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_library(root: Path) -> Path:
    """The files a served library keeps in *root*, with a key in two of them."""
    _write(root / "data" / "server.json", json.dumps({"token": _PERSON_KEY}))
    _write(root / "data" / "server.lock", "")
    _write(root / "config.toml", f'chat_model = ""\nnote = "{_PRESET_KEY}"\n')
    _write(root / "logs" / "server.log", "started\n")
    return root


@pytest.fixture(autouse=True)
def library(tmp_path, monkeypatch):
    """A served library with a real store and a counting embedder."""
    snapshot = cfg.model_copy()
    root = _write_library(tmp_path / "library")
    cfg.data_root = root
    cfg.documents_dir = root / "documents"
    cfg.data_dir = root / "data"
    cfg.lancedb_dir = root / "data" / "lancedb"
    cfg.concept_graph = False
    cfg.query_expansion_count = 0
    cfg.linked_roots = {}
    monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
    services = make_mock_services(store=Store(cfg))
    svc_mod.set_services(services)
    yield services
    svc_mod.set_services(None)
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture
def agent_key(monkeypatch) -> str:
    monkeypatch.setattr(auth_mod.session_manager, "token", _PERSON_KEY)
    monkeypatch.setattr(auth_mod.session_manager, "agent_token", _AGENT_KEY)
    monkeypatch.setattr(auth_mod.session_manager, "_initialized", True)
    return _AGENT_KEY


async def _over_http(key: str, calls: list[tuple[str, dict[str, Any]]]) -> list[str]:
    """The answer to each tool call, sent to the ``/mcp`` mount with *key*."""
    from litestar import Litestar
    from litestar.middleware.base import DefineMiddleware

    from tests.server.test_mcp_mount import _call, _client, _initialize

    handler, lifespan = build_mcp_mount()
    app = Litestar(
        route_handlers=[handler],
        middleware=[DefineMiddleware(AuthMiddleware)],
        lifespan=[lifespan],
        logging_config=None,
    )
    answers = []
    async with _client(app) as client:
        session_id = await _initialize(client, key)
        for number, (name, arguments) in enumerate(calls, start=2):
            request = {
                "jsonrpc": "2.0",
                "id": number,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
            answers.append(json.dumps(await _call(client, key, session_id, request)))
    return answers


def _indexed(services) -> set[str]:
    return {source["filename"] for source in services.store.get_sources()}


def _register_by_hand(**roots: Path) -> None:
    """Write *roots* to config.toml as a person does who edits the file."""
    named = {label: str(root) for label, root in roots.items()}
    settings.update_values(cfg.data_root, {"linked_roots": named})
    cfg.linked_roots = named


def _index(services, key: str, text: str) -> None:
    """Put *key* into the index as an earlier sync did."""
    records = _titled_records(key, 1, title=None, dim=cfg.embedding_dim)
    services.store.add_chunks([{**record, "chunk": text} for record in records])
    services.store.upsert_source(key, f"hash of {key}", 1, SourceType.DOCUMENT)


_OWN_TARGETS = {
    "the session file": "data/server.json",
    "the data folder": "data",
    "the settings file": "config.toml",
    "the logs": "logs",
}


class TestAnAgentOverMcp:
    @pytest.mark.parametrize("linked", [False, True], ids=["named", "by a link"])
    @pytest.mark.parametrize("target", _OWN_TARGETS.values(), ids=_OWN_TARGETS.keys())
    async def test_add_refuses_a_path_of_lilbee(self, library, agent_key, tmp_path, target, linked):
        path = cfg.data_root / target
        if linked:
            link = tmp_path / f"mine{path.suffix}"
            link.symlink_to(path, target_is_directory=path.is_dir())
            path = link

        added, found = await _over_http(
            agent_key, [("add", {"paths": [str(path)]}), ("search", {"query": "token note"})]
        )

        assert path.name in added and "belongs to lilbee and cannot be added." in added
        assert _PERSON_KEY not in added + found and _PRESET_KEY not in added + found
        assert _indexed(library) == set()
        assert cfg.linked_roots == {}

    async def test_add_takes_a_folder_beside_them(self, library, agent_key, tmp_path):
        notes = tmp_path / "notes"
        _write(notes / "a.md", "# Harbour\n\nThe harbour opens at six.\n")
        _write(notes / "server.json", '{"port": "harbour master"}\n')
        _write(notes / "config.toml", 'title = "harbour settings"\n')

        calls = [("add", {"paths": [str(notes)]}), ("search", {"query": "harbour"})]
        _added, found = await _over_http(agent_key, calls)

        assert _indexed(library) == {"notes/a.md", "notes/server.json", "notes/config.toml"}
        assert "The harbour opens at six." in found

    async def test_add_over_stdio_refuses_them_too(self, library):
        path = cfg.data_dir / "server.json"
        async with mcp_client() as (session, _init, _drop):
            answer = await session.call_tool("add", {"paths": [str(path)]})

        assert "belongs to lilbee and cannot be added." in str(answer.content)
        assert _indexed(library) == set()

    async def test_add_takes_the_rest_of_one_call(self, library, agent_key, tmp_path):
        page = _write(tmp_path / "a.md", "# A\n\nA page.\n")

        paths = [str(cfg.data_dir), str(page)]
        (added,) = await _over_http(agent_key, [("add", {"paths": paths})])

        assert "belongs to lilbee" in added
        assert _indexed(library) == {"a.md"}


class TestRegistration:
    def test_a_path_in_another_letter_case_is_refused(self, tmp_path):
        typed = tmp_path / "LIBRARY" / "Data" / "SERVER.json"

        with mock.patch.object(os, "lstat", _lstat_ignoring_case):
            result = register_sources([typed])

        assert result.refused == [f"{typed} belongs to lilbee and cannot be added."]
        assert not result.reached_corpus

    def test_it_is_named_among_the_paths_outside_the_library(self):
        assert names_outside_corpus([cfg.data_dir]) == ["data"]

    def test_a_document_of_the_library_is_still_tracked(self):
        page = _write(cfg.documents_dir / "data" / "config.toml", "a = 1\n")

        result = register_sources([page])

        assert (result.tracked, result.refused) == (["config.toml"], [])

    def test_a_project_that_holds_its_library_is_taken_without_it(self, tmp_path):
        project = tmp_path / "project"
        _write(project / "a.md", "# A\n")
        root = _write_library(project / ".lilbee")
        cfg.data_root, cfg.data_dir = root, root / "data"
        cfg.documents_dir = tmp_path / "documents"

        result = register_sources([project])

        assert result.registered == ["project"]
        assert set(discover_files()) == {"project/a.md"}

    def test_the_command_line_and_the_terminal_app_show_the_reason(self):
        from rich.console import Console

        from lilbee.cli.helpers import register_paths
        from lilbee.cli.tui.screens.chat import ChatScreen

        console = Console(record=True, width=400)
        result = register_paths([cfg.data_dir], console)
        screen = ChatScreen.__new__(ChatScreen)
        notify = mock.MagicMock()
        with mock.patch("lilbee.cli.tui.screens.chat.call_from_thread", notify):
            screen._notify_registration(result)

        (reason,) = result.refused
        assert f"Warning: {reason}" in console.export_text()
        assert reason in [call.args[2] for call in notify.call_args_list]

    def test_the_library_instance_logs_the_reason(self, library, caplog):
        from lilbee.api import Lilbee

        instance = Lilbee.__new__(Lilbee)
        instance._config, instance._services = cfg, library
        instance._running_sync = mock.MagicMock()

        assert instance.add([cfg.data_dir]).added == []
        assert "belongs to lilbee and cannot be added." in caplog.text


class TestAnotherLibrary:
    @pytest.mark.parametrize("mark", ["data/server.lock", "data/lancedb/_sources.lance/x"])
    def test_its_own_files_are_refused_and_its_folder_is_walked_without_them(self, tmp_path, mark):
        other = tmp_path / "other"
        _write(other / mark, "")
        _write(other / "data" / "server.json", "{}\n")
        _write(other / "config.toml", "a = 1\n")
        _write(other / "documents" / "a.md", "# A\n")

        refused = register_sources([other / "data" / "server.json", other / "config.toml"]).refused
        taken = register_sources([other])

        assert len(refused) == 2
        assert taken.registered == ["other"]
        assert set(discover_files()) == {"other/documents/a.md"}
        assert set(discover_dir(other).files) == {"documents/a.md"}

    def test_a_project_library_needs_no_other_mark(self, tmp_path):
        key = _write(tmp_path / "project" / ".lilbee" / "data" / "server.json", "{}\n")

        assert register_sources([key]).refused

    def test_the_default_library_needs_no_other_mark(self, tmp_path):
        default = tmp_path / "default"
        key = _write(default / "data" / "server.json", "{}\n")

        with mock.patch("lilbee.data.ingest.own_paths.default_data_dir", return_value=default):
            assert register_sources([key]).refused

    def test_a_project_with_a_vector_store_of_its_own_is_no_library(self, tmp_path):
        project = tmp_path / "project"
        _write(project / "data" / "lancedb" / "vectors.lance" / "x", "")
        _write(project / "data" / "a.md", "# A\n")
        _write(project / "config.toml", "a = 1\n")

        assert register_sources([project, project / "data"]).refused == []
        assert set(discover_files()) == {"project/data/a.md", "project/config.toml"}


class TestTheWalk:
    def test_a_root_in_the_settings_file_gives_nothing(self, tmp_path):
        notes = tmp_path / "notes"
        _write(notes / "a.md", "# A\n")
        session = cfg.data_dir / "server.json"
        _register_by_hand(data=cfg.data_dir, session=session, notes=notes)

        assert set(discover_files()) == {"notes/a.md"}

    def test_a_root_that_becomes_a_link_gives_nothing(self, tmp_path):
        root = tmp_path / "notes"
        _write(root / "a.md", "# A\n")
        register_sources([root])
        root.rename(tmp_path / "before")
        root.symlink_to(cfg.data_dir, target_is_directory=True)

        assert discover_files() == {}

    def test_a_link_in_a_folder_gives_nothing(self, tmp_path):
        notes = tmp_path / "notes"
        page = _write(tmp_path / "page.md", "# Page\n")
        notes.mkdir()
        (notes / "session.json").symlink_to(cfg.data_dir / "server.json")
        (notes / "page.md").symlink_to(page)
        register_sources([notes])

        assert set(discover_files()) == {"notes/page.md"}

    def test_a_link_in_the_documents_folder_gives_nothing(self):
        cfg.documents_dir.mkdir()
        (cfg.documents_dir / "session.json").symlink_to(cfg.data_dir / "server.json")

        assert discover_files() == {}

    def test_a_documents_folder_at_the_data_folder_gives_nothing(self):
        cfg.documents_dir = cfg.data_dir

        assert discover_files() == {}

    def test_a_documents_folder_in_the_data_folder_is_walked(self):
        cfg.documents_dir = cfg.data_dir / "pages"
        page = _write(cfg.documents_dir / "a.md", "# A\n")

        assert discover_files() == {"a.md": page}
        assert register_sources([page]).tracked == ["a.md"]

    def test_a_scan_of_the_data_folder_gives_nothing(self):
        assert discover_dir(cfg.data_dir).files == {}

    def test_a_worker_of_a_split_sync_gives_nothing(self):
        root = cfg.data_root
        _register_by_hand(data=cfg.data_dir)
        cfg.data_root = root / "shards" / "w0"
        cfg.data_dir = cfg.data_root / "data"

        assert discover_files(ShardId(index=0, count=1, corpus_root=root)) == {}


class TestTheNextSync:
    async def test_what_such_a_root_gave_leaves_the_index(self, library, tmp_path):
        other = _write_library(tmp_path / "other")
        session = cfg.data_dir / "server.json"
        gone = tmp_path / "gone"
        toml = cfg.data_root / "config.toml"
        _register_by_hand(data=cfg.data_dir, toml=toml, other=other, gone=gone)
        link = tmp_path / "notes" / "link.json"
        link.parent.mkdir()
        link.symlink_to(session)
        register_sources([link.parent])
        own = ["data/server.json", "toml", "other/data/server.json", "notes/link.json"]
        for key in [*own, "gone/a.md"]:
            _index(library, key, _PERSON_KEY)

        result = await sync(quiet=True)

        assert sorted(result.removed) == sorted(own)
        # A file that only vanished stays searchable.
        assert _indexed(library) == {"gone/a.md"}

    async def test_a_rebuild_drops_it_too(self, library):
        _register_by_hand(data=cfg.data_dir)
        _index(library, "data/server.json", _PERSON_KEY)

        result = await sync(quiet=True, force_rebuild=True)

        assert _indexed(library) == set()
        assert result.failed == []


class TestOwnPaths:
    def test_each_folder_is_asked_once_for_the_files_it_lists(self, tmp_path):
        own = OwnPaths(cfg.data_root, DiskSpelling())

        with mock.patch.object(own, "holds", wraps=own.holds) as asked:
            held = [own.holds_listed(tmp_path / "far" / f"{n}.md") for n in range(5)]

        assert held == [False] * 5
        asked.assert_called_once_with(tmp_path / "far")

    def test_a_listed_settings_file_is_held(self):
        own = OwnPaths(cfg.data_root, DiskSpelling())

        assert own.holds_listed(cfg.data_root / "config.toml")
        assert not own.holds_listed(cfg.data_root / "readme.md")
