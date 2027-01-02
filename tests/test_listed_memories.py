"""The memories a person lists and removes are the ones their answers use."""

from __future__ import annotations

import json
from collections.abc import Iterator
from unittest.mock import MagicMock

import numpy as np
import pytest
from litestar.testing import TestClient
from textual.app import ComposeResult
from textual.widgets import DataTable, Footer, Label
from typer.testing import CliRunner

from lilbee import mcp_server
from lilbee.app import memory as app_memory
from lilbee.app import services as svc_mod
from lilbee.cli.app import app as cli_app
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.memories import MemoriesScreen
from lilbee.core.config import cfg
from lilbee.data.store import (
    ANONYMOUS_OWNER,
    LOCAL_OWNER,
    MemoryKind,
    Store,
    agent_name,
    agent_owner,
)
from lilbee.retrieval.query import Searcher
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.conftest import make_mock_services

_AGENT = agent_owner("Open Code")
_QUERY = "what do you know"
# More rows than a terminal of 24 lines shows.
_OWN_FACTS = [f"own fact {index:02d}" for index in range(30)]
_SHOWN = {*_OWN_FACTS, "own preference", "agent shared fact", "agent shared preference"}
_HIDDEN = "agent private fact"


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.delenv("LILBEE_DATA", raising=False)
    snapshot = cfg.model_copy()
    cfg.data_root = tmp_path
    cfg.documents_dir = tmp_path / "documents"
    cfg.data_dir = tmp_path / "data"
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    cfg.json_mode = False
    cfg.memory_enabled = True
    cfg.memory_top_k = 100
    cfg.memory_max_distance = 1.0
    cfg.memory_token_budget = 100_000
    yield
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


def _vector(index: int) -> np.ndarray:
    """A unit vector of its own, so that no memory counts as a duplicate of another."""
    vector = np.zeros(cfg.embedding_dim, dtype=np.float32)
    vector[index] = 1.0
    return vector


@pytest.fixture
def services() -> Iterator[MagicMock]:
    """A real store that holds own, shared agent and private agent memories."""
    texts = [*_SHOWN, _HIDDEN]
    embedder = MagicMock()
    embedder.embed.side_effect = lambda text: _vector(texts.index(text))
    # A query at the same distance from every memory, inside the limit.
    query = sum(_vector(index) for index in range(len(texts)))
    embedder.embed_query.return_value = query / np.linalg.norm(query)
    embedder.embedding_available.return_value = True
    built = make_mock_services(store=Store(cfg), embedder=embedder)
    svc_mod.set_services(built)
    for text in [*_OWN_FACTS, "own preference", "agent shared fact", "agent shared preference"]:
        app_memory.remember(
            text,
            owner=_AGENT if text.startswith("agent") else LOCAL_OWNER,
            kind=MemoryKind.PREFERENCE if "preference" in text else MemoryKind.FACT,
            shared=text.startswith("agent"),
        )
    app_memory.remember(_HIDDEN, owner=_AGENT)
    yield built
    svc_mod.set_services(None)


def _prompt_texts(services: MagicMock) -> set[str]:
    searcher = Searcher(
        cfg, MagicMock(), services.store, services.embedder, MagicMock(), MagicMock()
    )
    block = searcher._system_with_memory("base", _QUERY)
    return {line.removeprefix("- ") for line in block.splitlines() if line.startswith("- ")}


def _id_of(text: str) -> str:
    rows = app_memory.list_memories(_AGENT) + app_memory.list_memories()
    return next(row.id for row in rows if row.text == text)


@pytest.fixture
def client(services) -> Iterator[TestClient]:
    import lilbee.server.auth as auth_mod
    from lilbee.server.app import create_app

    auth_mod.session_manager.disable()
    yield TestClient(create_app())
    auth_mod.session_manager.cleanup()


def test_the_prompt_holds_the_shared_agent_memories_and_not_the_private_one(services):
    assert _prompt_texts(services) == _SHOWN


def test_the_app_list_holds_what_the_prompt_holds(services):
    assert {m.text for m in app_memory.list_memories()} == _prompt_texts(services)


def test_the_http_list_holds_what_the_prompt_holds_with_the_owner(services, client):
    rows = client.get("/api/memories").json()["memories"]
    assert {row["text"] for row in rows} == _prompt_texts(services)
    assert {row["owner"] for row in rows if row["text"].startswith("agent")} == {_AGENT}
    assert {row["owner"] for row in rows if row["text"].startswith("own")} == {LOCAL_OWNER}


def test_the_command_list_holds_what_the_prompt_holds_with_the_owner(services):
    result = CliRunner().invoke(cli_app, ["--json", "memory", "list"])
    rows = json.loads(result.output)["memories"]
    assert {row["text"] for row in rows} == _prompt_texts(services)
    assert {row["owner"] for row in rows if row["text"].startswith("agent")} == {_AGENT}


def test_the_command_table_names_the_agent_and_gives_the_whole_id(services):
    result = CliRunner().invoke(cli_app, ["memory", "list"], env={"COLUMNS": "160"})
    shared_id = _id_of("agent shared fact")
    row = next(line for line in result.output.splitlines() if shared_id in line)
    assert "open-code" in row
    own_row = next(line for line in result.output.splitlines() if _id_of("own fact 00") in line)
    assert "you" in own_row


def test_a_narrow_command_table_cuts_no_name_and_no_id(services):
    result = CliRunner().invoke(cli_app, ["memory", "list"], env={"COLUMNS": "80"})
    assert "…" not in result.output
    assert _id_of("agent shared fact") in result.output


def test_the_library_list_holds_what_the_prompt_holds(services, monkeypatch):
    from lilbee import Lilbee

    monkeypatch.setattr("lilbee.api.build_services", lambda *args, **kwargs: services)
    bee = Lilbee(config=cfg, provider=MagicMock())
    assert {m.text for m in bee.memories()} == _prompt_texts(services)
    assert bee.forget(_id_of("agent shared fact"))
    assert "agent shared fact" not in _prompt_texts(services)


def test_the_app_removes_a_shared_agent_memory_from_the_prompt(services):
    assert app_memory.forget(_id_of("agent shared preference"))
    assert _prompt_texts(services) == _SHOWN - {"agent shared preference"}


def test_http_removes_a_shared_agent_memory(services, client):
    resp = client.delete(f"/api/memories/{_id_of('agent shared fact')}")
    assert resp.json()["deleted"] is True
    assert "agent shared fact" not in _prompt_texts(services)


def test_the_command_removes_a_shared_agent_memory(services):
    result = CliRunner().invoke(cli_app, ["memory", "remove", _id_of("agent shared fact")])
    assert result.exit_code == 0
    assert "agent shared fact" not in _prompt_texts(services)


def test_the_person_cannot_change_whether_an_agent_memory_is_shared(services, client):
    shared_id = _id_of("agent shared fact")
    resp = client.patch(f"/api/memories/{shared_id}", json={"shared": False})
    assert resp.status_code == 409
    assert "you cannot change whether it is shared" in resp.json()["detail"]
    assert _prompt_texts(services) == _SHOWN


@pytest.mark.parametrize("text", [_HIDDEN, None], ids=["private-agent-memory", "unknown-id"])
def test_a_share_change_of_an_unlisted_id_answers_not_updated(services, client, text):
    memory_id = _id_of(text) if text else "no-such-memory"
    resp = client.patch(f"/api/memories/{memory_id}", json={"shared": True})
    assert (resp.status_code, resp.json()["updated"]) == (200, False)


def test_removing_an_agent_memory_says_the_agent_loses_it(services):
    memory_id = _id_of("agent shared fact")
    result = CliRunner().invoke(cli_app, ["memory", "remove", memory_id])
    assert result.output.strip() == f"Removed {memory_id}. {msg.MEMORIES_REMOVED_AGENT_NOTE}"


def test_removing_your_own_memory_says_only_that_it_is_removed(services):
    memory_id = _id_of("own fact 00")
    result = CliRunner().invoke(cli_app, ["memory", "remove", memory_id])
    assert result.output.strip() == f"Removed {memory_id}."


def test_the_json_of_a_removed_agent_memory_names_the_agent(services):
    memory_id = _id_of("agent shared fact")
    result = CliRunner().invoke(cli_app, ["--json", "memory", "remove", memory_id])
    assert json.loads(result.output) == {"id": memory_id, "deleted": True, "owner": _AGENT}


def test_the_help_of_remove_says_an_agent_loses_its_memory():
    result = CliRunner().invoke(cli_app, ["memory", "remove", "--help"], env={"COLUMNS": "160"})
    assert "the agent loses it too" in result.output


@pytest.mark.parametrize(
    ("owner", "shown"),
    [
        (LOCAL_OWNER, msg.MEMORIES_FROM_YOU),
        (agent_owner("you"), "agent you"),
        (agent_owner("You"), "agent you"),
        (agent_owner(" you "), "agent you"),
        (ANONYMOUS_OWNER, msg.MEMORIES_FROM_UNNAMED_AGENT),
        (agent_owner("unnamed agent"), "unnamed-agent"),
    ],
)
def test_no_agent_shows_as_you(owner, shown):
    assert msg.memory_stored_by(owner) == shown


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("agent shared fact", msg.MEMORIES_DELETE_AGENT_CONFIRM_MESSAGE),
        ("own fact 00", msg.MEMORIES_DELETE_CONFIRM_MESSAGE),
    ],
)
async def test_the_delete_confirm_says_whose_memory_goes(services, text, message):
    app = _MemoriesApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await wait_until(pilot, lambda: _table(app).row_count > 0, timeout=30)
        await _select(app, text)
        await pilot.press("d")
        await wait_until(pilot, lambda: app.screen.query("#confirm-message"), timeout=30)
        assert str(app.screen.query_one("#confirm-message", Label).render()) == message
        await pilot.press("n")


def test_the_person_cannot_remove_a_private_agent_memory(services):
    private_id = _id_of(_HIDDEN)
    assert not app_memory.forget(private_id)
    assert private_id in {m.id for m in app_memory.list_memories(_AGENT)}


def test_an_agent_lists_and_removes_only_its_own(services):
    shared_id = _id_of("agent shared fact")
    own_id = _id_of("own fact 00")
    listed = mcp_server.memory_list(agent_id="other")["memories"]
    assert listed == []
    assert "error" in mcp_server.memory_forget(shared_id, agent_id="other")
    assert "error" in mcp_server.memory_forget(own_id, agent_id="other")
    assert _prompt_texts(services) == _SHOWN


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        (_AGENT, "open-code"),
        (agent_owner("C++"), "c"),
        (ANONYMOUS_OWNER, ""),
    ],
)
def test_agent_name_drops_the_prefix_and_the_digest(owner, name):
    assert agent_name(owner) == name


class _MemoriesApp(LilbeeAppHost):
    CSS = ""

    def compose(self) -> ComposeResult:
        yield Footer()

    def on_mount(self) -> None:
        self.push_screen(MemoriesScreen())


def _table(app: _MemoriesApp) -> DataTable:
    return app.screen.query_one("#memories-table", DataTable)


def _rows(app: _MemoriesApp) -> dict[str, str]:
    """Memory text to the label of who stored it, as the table holds them."""
    table = _table(app)
    rows = (table.get_row_at(index) for index in range(table.row_count))
    return {str(row[3]): str(row[2]) for row in rows}


async def _select(app: _MemoriesApp, text: str) -> None:
    table = _table(app)
    index = next(i for i in range(table.row_count) if str(table.get_row_at(i)[3]) == text)
    table.move_cursor(row=index)


@pytest.mark.parametrize("size", [(80, 24), (160, 40)])
async def test_the_screen_holds_what_the_prompt_holds_and_names_the_agent(services, size):
    app = _MemoriesApp()
    async with app.run_test(size=size) as pilot:
        await wait_until(pilot, lambda: _table(app).row_count > 0, timeout=30)
        rows = _rows(app)
        assert set(rows) == _prompt_texts(services)
        assert rows["agent shared fact"] == "open-code"
        assert rows["own fact 00"] == msg.MEMORIES_FROM_YOU


async def test_the_screen_names_an_agent_that_gave_no_name(services):
    services.embedder.embed.side_effect = lambda text: _vector(100)
    app_memory.remember("unnamed", owner=ANONYMOUS_OWNER, shared=True)
    app = _MemoriesApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await wait_until(pilot, lambda: _table(app).row_count > 0, timeout=30)
        assert _rows(app)["unnamed"] == msg.MEMORIES_FROM_UNNAMED_AGENT


async def test_the_screen_deletes_a_shared_agent_memory(services):
    app = _MemoriesApp()
    async with app.run_test(size=(120, 24)) as pilot:
        await wait_until(pilot, lambda: _table(app).row_count > 0, timeout=30)
        await _select(app, "agent shared fact")
        await pilot.press("d")
        await wait_until(pilot, lambda: app.screen.query("#confirm-yes"), timeout=30)
        await pilot.press("y")
        await wait_until(
            pilot, lambda: "agent shared fact" not in _prompt_texts(services), timeout=30
        )
        await wait_until(
            pilot,
            lambda: (
                isinstance(app.screen, MemoriesScreen) and "agent shared fact" not in _rows(app)
            ),
            timeout=30,
        )


async def test_the_screen_leaves_the_sharing_of_an_agent_memory_to_the_agent(services, monkeypatch):
    notes: list[str] = []
    monkeypatch.setattr(
        MemoriesScreen, "notify", lambda self, message, **kwargs: notes.append(message)
    )
    app = _MemoriesApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await wait_until(pilot, lambda: _table(app).row_count > 0, timeout=30)
        await _select(app, "agent shared fact")
        await pilot.press("s")
        await wait_until(pilot, lambda: bool(notes), timeout=30)
        assert notes == [msg.MEMORIES_SHARED_BY_AGENT]
        assert "agent shared fact" in _prompt_texts(services)
