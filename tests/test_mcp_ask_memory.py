"""Which memories an MCP ``ask`` answers with: the calling agent's, not the person's."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import numpy as np
import pytest
from mcp.server.mcpserver import Context
from mcp.server.session import ServerSession
from mcp.types import ClientCapabilities, Implementation, InitializeRequestParams

import lilbee.app.services as svc_mod
import lilbee.mcp_server as mcp_mod
from lilbee.core.config import cfg
from lilbee.data.store import (
    LOCAL_OWNER,
    MemoryKind,
    MemoryRow,
    MemorySource,
    SearchChunk,
    Store,
    agent_owner,
)
from lilbee.providers.base import ChatResult, FinishReason
from lilbee.server import handlers
from lilbee.server.chat_dispatch import concurrency

CHAT_REF = "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf"
PRIVATE_PREF = "Address me as Captain Fernleaf."
PRIVATE_FACT = "My cat is called Quibbleworth."
SHARED_FACT = "My boat is called Marigold."
ASKING_FACT = "The office cat food is in the Tangerine cupboard."
OTHER_FACT = "The spare key is under the Juniper pot."
UNNAMED_FACT = "The garden hose is behind the Saffron shed."
ALL_TEXTS = (PRIVATE_PREF, PRIVATE_FACT, SHARED_FACT, ASKING_FACT, OTHER_FACT, UNNAMED_FACT)
PERSON_SEES = {PRIVATE_PREF, PRIVATE_FACT, SHARED_FACT}
AGENT_SEES = {SHARED_FACT, ASKING_FACT}


def _ctx(name: str) -> MagicMock:
    ctx = MagicMock(spec_set=Context)
    ctx.session = MagicMock(spec_set=ServerSession)
    ctx.session.client_params = InitializeRequestParams(
        protocol_version="2025-06-18",
        capabilities=ClientCapabilities(),
        client_info=Implementation(name=name, version="1"),
    )
    return ctx


def _document() -> SearchChunk:
    return SearchChunk(
        source="manual.md",
        content_type="text",
        page_start=0,
        page_end=0,
        line_start=1,
        line_end=1,
        chunk="The resonator is calibrated to 432 megahertz.",
        chunk_index=0,
        vector=[0.1] * cfg.embedding_dim,
        distance=0.2,
    )


def _vector(axis: int) -> np.ndarray:
    """A vector near the query, far enough from the other axes to stay its own memory."""
    vector = np.full(cfg.embedding_dim, 0.1, dtype=np.float32)
    vector[axis] = 1.0
    return vector


def _memory(
    text: str, owner: str, *, shared: bool = False, kind: MemoryKind = MemoryKind.FACT
) -> MemoryRow:
    return MemoryRow(
        id=f"m{ALL_TEXTS.index(text)}",
        owner=owner,
        shared=shared,
        kind=kind,
        source=MemorySource.MANUAL,
        text=text,
        vector=_vector(ALL_TEXTS.index(text)).tolist(),
        created_at="t",
        updated_at="t",
    )


@pytest.fixture(params=["empty library", "with a document"])
def documents(request) -> list[SearchChunk]:
    return [_document()] if request.param == "with a document" else []


@pytest.fixture(autouse=True)
def services(monkeypatch, tmp_path, documents):
    from tests.conftest import make_mock_services

    monkeypatch.delenv("LILBEE_AGENT_ID", raising=False)
    cfg.data_root = tmp_path
    cfg.lancedb_dir = tmp_path / "lancedb"
    cfg.chat_model = CHAT_REF
    cfg.memory_enabled = True
    cfg.memory_auto_extract = False
    cfg.memory_top_k = 5
    cfg.memory_token_budget = 512  # room for every memory, so only the owner decides
    cfg.intent_routing = False
    store = Store(cfg)
    vector = np.full(cfg.embedding_dim, 0.1, dtype=np.float32)
    embedder = MagicMock()
    embedder.embedding_available.return_value = True
    embedder.embed.return_value = _vector(len(ALL_TEXTS))  # for a memory saved later
    embedder.embed_query.return_value = vector
    built = make_mock_services(store=store, embedder=embedder)
    built.provider.role_ready.return_value = True
    built.provider.warm_progress.return_value = None
    built.provider.max_concurrent_chats.return_value = 1
    built.provider.chat.return_value = ChatResult(
        text="An answer.", tool_calls=(), finish_reason=FinishReason.STOP
    )
    monkeypatch.setattr(built.searcher, "_candidates", lambda *args: list(documents))
    monkeypatch.setattr(built.searcher, "select_context", lambda results, _query: results)
    monkeypatch.setattr(built.searcher, "search_unavailable", lambda: False)
    monkeypatch.setattr(built.searcher, "skip_retrieval", lambda: False)
    store.add_memory(_memory(PRIVATE_PREF, LOCAL_OWNER, kind=MemoryKind.PREFERENCE))
    store.add_memory(_memory(PRIVATE_FACT, LOCAL_OWNER))
    store.add_memory(_memory(SHARED_FACT, LOCAL_OWNER, shared=True))
    store.add_memory(_memory(ASKING_FACT, agent_owner("agent-b")))
    store.add_memory(_memory(OTHER_FACT, agent_owner("agent-a")))
    svc_mod.set_services(built)
    concurrency.chat_gate.cache_clear()
    yield built
    svc_mod.set_services(None)
    concurrency.chat_gate.cache_clear()


def _shown(value: object) -> set[str]:
    rendered = json.dumps(value, default=str)
    return {text for text in ALL_TEXTS if text in rendered}


def _prompt(services) -> set[str]:
    return _shown(services.provider.chat.call_args_list[0].args[0])


async def test_an_agent_answer_holds_its_own_and_the_shared_memories_only(services):
    reply = await mcp_mod.ask(question="cat?", ctx=_ctx("agent-b"))
    assert _prompt(services) == AGENT_SEES
    assert _shown(reply["sources"]) == AGENT_SEES


async def test_the_agent_id_argument_names_the_owner_as_the_memory_tools_do(services):
    reply = await mcp_mod.ask(question="key?", agent_id="agent-a", ctx=_ctx("agent-b"))
    assert _shown(reply["sources"]) == {SHARED_FACT, OTHER_FACT}
    assert PRIVATE_PREF not in _prompt(services)


async def test_an_agent_with_no_name_gets_the_memories_of_the_unnamed_agents(services):
    services.store.add_memory(_memory(UNNAMED_FACT, agent_owner("")))
    reply = await mcp_mod.ask(question="hose?")
    assert _prompt(services) == {SHARED_FACT, UNNAMED_FACT}
    assert _shown(reply["sources"]) == {SHARED_FACT, UNNAMED_FACT}


async def test_the_agent_id_variable_names_the_owner_over_the_client_name(services, monkeypatch):
    monkeypatch.setenv("LILBEE_AGENT_ID", "agent-a")
    reply = await mcp_mod.ask(question="key?", ctx=_ctx("agent-b"))
    assert _prompt(services) == {SHARED_FACT, OTHER_FACT}
    assert _shown(reply["sources"]) == {SHARED_FACT, OTHER_FACT}


async def test_an_owner_that_cannot_be_read_takes_no_chat_slot(services, monkeypatch):
    def unreadable(agent_id: str, ctx: Context | None) -> str:
        raise RuntimeError("no owner")

    monkeypatch.setattr(mcp_mod, "_derive_owner", unreadable)
    with pytest.raises(RuntimeError, match="no owner"):
        await mcp_mod.ask(question="cat?", ctx=_ctx("agent-b"))
    assert concurrency.chat_gate().in_flight == 0


async def test_the_answer_of_the_person_keeps_their_private_memories(services):
    result = await handlers.ask_answer("cat?")
    assert _prompt(services) == PERSON_SEES
    assert _shown([s.chunk for s in result.sources]) == {PRIVATE_FACT, SHARED_FACT}


async def test_the_person_asks_as_themself_after_an_agent_call(services):
    await mcp_mod.ask(question="cat?", ctx=_ctx("agent-b"))
    services.provider.chat.reset_mock()
    await handlers.ask_answer("cat?")
    assert _prompt(services) == PERSON_SEES


@pytest.mark.parametrize(
    ("asker", "owner"), [("agent", agent_owner("agent-b")), ("person", LOCAL_OWNER)]
)
async def test_a_memory_saved_from_an_answer_belongs_to_the_asker(
    services, monkeypatch, asker, owner
):
    from lilbee.retrieval.query.memory_extract import ExtractedMemory

    cfg.memory_auto_extract = True
    monkeypatch.setattr(
        "lilbee.retrieval.query.memory_extract.extract_memories",
        lambda *args: [ExtractedMemory(text="Saved from the turn.", kind=MemoryKind.FACT)],
    )
    if asker == "agent":
        await mcp_mod.ask(question="cat?", ctx=_ctx("agent-b"))
    else:
        await handlers.ask_answer("cat?")
    saved = [
        row
        for row in services.store.get_memories(owner_predicate="owner IS NOT NULL")
        if row.text == "Saved from the turn."
    ]
    assert [row.owner for row in saved] == [owner]
