"""A memory write that fails, or meets a table without the exact owner column, loses no row."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import lancedb
import numpy as np
import pytest
from lancedb.table import LanceTable
from litestar.testing import TestClient
from typer.testing import CliRunner

from lilbee import mcp_server
from lilbee.app import services as svc_mod
from lilbee.app.memory import forget, make_memory_row, remember, set_memory_shared
from lilbee.cli.app import app
from lilbee.core.config import MEMORIES_TABLE, cfg
from lilbee.data.store import LOCAL_OWNER, Store, agent_owner, owned_predicate
from lilbee.data.store.lance_helpers import OWNER_EXACT_COLUMN, has_owner_exact
from lilbee.runtime.lock import LibraryRefusedError
from lilbee.server import auth as auth_mod
from lilbee.server.app import create_app
from tests.conftest import make_mock_services

# The axis of the vector of each text: "strong tea" is a near duplicate of "tea".
_AXES = {"tea": 0, "strong tea": 0, "rice": 1, "salt": 2}
# The calls of LanceDB that store a row.
_ROW_WRITES = ("add", "_do_merge", "update")


def _embed(text: str) -> np.ndarray:
    vector = np.zeros(cfg.embedding_dim, dtype=np.float32)
    vector[_AXES[text]] = 1.0
    return vector


@pytest.fixture
def store(tmp_path, monkeypatch):
    """The open library of this process, with memories on."""
    monkeypatch.delenv("LILBEE_DATA", raising=False)
    snapshot = cfg.model_copy()
    cfg.data_root = tmp_path
    cfg.data_dir = tmp_path / "data"
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    cfg.memory_enabled = True
    cfg.json_mode = False
    embedder = MagicMock()
    embedder.embed.side_effect = _embed
    opened = Store(cfg)
    svc_mod.set_services(make_mock_services(store=opened, embedder=embedder))
    yield opened
    svc_mod.set_services(None)
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture
def client(store):
    auth_mod.session_manager.disable()
    yield TestClient(create_app())
    auth_mod.session_manager.cleanup()


def _rows(owner: str = LOCAL_OWNER) -> dict[str, tuple[str, bool]]:
    """The text and the shared flag of each memory of *owner* by id, read by a new open."""
    memories = Store(cfg.model_copy()).get_memories(owner_predicate=owned_predicate(owner))
    return {memory.id: (memory.text, memory.shared) for memory in memories}


def _rebuild_by_an_earlier_version() -> None:
    """Replace the memory table with one that has no exact owner column."""
    db = lancedb.connect(str(cfg.lancedb_dir))
    rows = db.open_table(MEMORIES_TABLE).to_arrow().drop_columns([OWNER_EXACT_COLUMN])
    db.create_table(MEMORIES_TABLE, data=rows, mode="overwrite")


class TestTableReplacedWhileOpen:
    """An earlier version writes the memory table of a library that is open here."""

    @pytest.fixture(params=["rebuilt", "made"])
    def tea(self, store, request):
        """The id of a memory in a table that an earlier version rebuilt, or made."""
        store.get_db()
        writer = store if request.param == "rebuilt" else Store(cfg.model_copy())
        memory_id = writer.add_memory(make_memory_row("tea", _embed))
        _rebuild_by_an_earlier_version()
        return memory_id

    @pytest.fixture
    def repaired(self, store):
        """Whether the open library has the exact owner column; ask before a new open adds it."""
        return lambda: has_owner_exact(store.open_table(MEMORIES_TABLE))

    def test_http_changes_the_shared_flag(self, client, tea, repaired):
        response = client.patch(f"/api/memories/{tea}", json={"shared": True})
        assert (response.status_code, response.json()) == (200, {"id": tea, "updated": True})
        assert repaired()
        assert _rows() == {tea: ("tea", True)}

    def test_http_replaces_a_near_duplicate(self, client, tea, repaired):
        response = client.post("/api/memories", json={"text": "strong tea"})
        assert (response.status_code, response.json()["id"]) == (201, tea)
        assert repaired()
        assert _rows() == {tea: ("strong tea", False)}

    def test_http_deletes_the_memory(self, client, tea, repaired):
        assert client.delete(f"/api/memories/{tea}").json() == {"id": tea, "deleted": True}
        assert repaired()
        assert _rows() == {}

    def test_an_agent_changes_and_deletes_an_older_memory(self, store):
        """The query for such an agent reads the column, so a write without it fails."""
        owner = agent_owner("Café")
        memory_id = remember("tea", owner=owner)
        _rebuild_by_an_earlier_version()
        assert set_memory_shared(memory_id, shared=True, owner=owner) is True
        _rebuild_by_an_earlier_version()
        assert forget(memory_id, owner=owner) is True
        assert _rows(owner) == {}

    def test_the_command_line_replaces_a_near_duplicate(self, tea):
        result = CliRunner().invoke(app, ["memory", "add", "strong tea"])
        assert result.exit_code == 0, result.output
        assert _rows() == {tea: ("strong tea", False)}

    def test_the_command_line_deletes_the_memory(self, tea):
        result = CliRunner().invoke(app, ["memory", "remove", tea])
        assert result.exit_code == 0, result.output
        assert _rows() == {}

    def test_mcp_stores_and_deletes(self, store):
        first = mcp_server.memory_remember("tea", agent_id="opencode")["id"]
        _rebuild_by_an_earlier_version()
        second = mcp_server.memory_remember("strong tea", agent_id="opencode")["id"]
        owner = "agent:opencode"
        assert _rows(owner) == {first: ("tea", False), second: ("strong tea", False)}
        _rebuild_by_an_earlier_version()
        assert mcp_server.memory_forget(first, agent_id="opencode") == {"ok": True, "id": first}
        assert _rows(owner) == {second: ("strong tea", False)}


class TestInsertThatFails:
    """A row that LanceDB refuses leaves each memory as it was."""

    @pytest.fixture
    def kept(self, store, monkeypatch):
        """The memories before the disk fills up, at the cap of the owner."""
        remember("tea")
        remember("rice")
        cfg.memory_max_per_owner = 2
        before = _rows()

        def refuse(*_args, **_kwargs):
            raise OSError("No space left on device")

        for name in _ROW_WRITES:
            monkeypatch.setattr(LanceTable, name, refuse)
        return before

    @pytest.mark.parametrize("text", ["strong tea", "salt"], ids=["duplicate", "past-the-cap"])
    def test_a_new_memory(self, kept, text):
        with pytest.raises(LibraryRefusedError, match="No space left"):
            remember(text)
        assert _rows() == kept

    def test_the_shared_flag(self, kept):
        with pytest.raises(LibraryRefusedError, match="No space left"):
            set_memory_shared(next(iter(kept)), shared=True)
        assert _rows() == kept


_STOP_DURING_WRITE = """
import os
import sys
from pathlib import Path

from lancedb.table import LanceTable

from lilbee.core.config import cfg
from lilbee.data.store import LOCAL_OWNER, MemoryKind, MemoryRow, MemorySource, Store

folder, stop_at, write, value = sys.argv[1:]
update = {"lancedb_dir": Path(folder), "memory_max_per_owner": 2}
store = Store(cfg.model_copy(update=update))


def stop(*args, **kwargs):
    os._exit(9)


for name in stop_at.split(","):
    setattr(LanceTable, name, stop)
if write == "share":
    store.update_memory(value, shared=True, owner=LOCAL_OWNER)
else:
    vector = [0.0] * cfg.embedding_dim
    vector[int(write)] = 1.0
    now = "2030-01-01T00:00:00+00:00"
    store.add_memory(
        MemoryRow(
            id="new",
            owner=LOCAL_OWNER,
            shared=False,
            kind=MemoryKind.FACT,
            source=MemorySource.MANUAL,
            text=value,
            vector=vector,
            created_at=now,
            updated_at=now,
        )
    )
"""


class TestStopDuringAWrite:
    """A process that ends inside a write leaves each memory of the library."""

    @pytest.fixture
    def kept(self, store):
        remember("tea")
        remember("rice")
        return _rows()

    @staticmethod
    def _stop(folder: Path, stop_at: str, write: str, value: str) -> None:
        """Run *write* in a process that ends at the first call of *stop_at*."""
        script = folder / "stop_during_write.py"
        script.write_text(_STOP_DURING_WRITE, encoding="utf-8")
        done = subprocess.run(
            [sys.executable, str(script), str(cfg.lancedb_dir), stop_at, write, value],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=120,
        )
        assert done.returncode == 9, done.stderr

    @pytest.mark.parametrize("text", ["strong tea", "salt"], ids=["duplicate", "past-the-cap"])
    def test_at_the_insert_of_a_new_memory(self, kept, tmp_path, text):
        self._stop(tmp_path, ",".join(_ROW_WRITES), str(_AXES[text]), text)
        assert _rows() == kept

    def test_at_the_change_of_the_shared_flag(self, kept, tmp_path):
        self._stop(tmp_path, ",".join(_ROW_WRITES), "share", next(iter(kept)))
        assert _rows() == kept

    def test_at_the_delete_of_the_oldest_memory(self, kept, tmp_path):
        self._stop(tmp_path, "delete", str(_AXES["salt"]), "salt")
        assert _rows() == {**kept, "new": ("salt", False)}
