"""Tests for the MCP memory tools and agent-owner derivation."""

from unittest.mock import MagicMock

import pytest
from mcp.client.client import Client
from mcp.server.mcpserver import Context
from mcp.server.session import ServerSession
from mcp.types import ClientCapabilities, Implementation, InitializeRequestParams

from lilbee import mcp_server
from lilbee.app.memory import MEMORY_DISABLED_HINT
from lilbee.core.config import cfg
from lilbee.data.store import (
    ANONYMOUS_OWNER,
    MemoryKind,
    MemoryRow,
    MemorySource,
    agent_owner,
)
from lilbee.providers.base import BACKEND_FAILURE_MESSAGE


def _row(text: str, *, kind: MemoryKind = MemoryKind.FACT, shared: bool = False) -> MemoryRow:
    return MemoryRow(
        id="abc123",
        owner="agent:opencode",
        shared=shared,
        kind=kind,
        source=MemorySource.AGENT,
        text=text,
        vector=[0.0],
        created_at="t",
        updated_at="t",
    )


def _ctx(name: str | None) -> MagicMock:
    """A context whose session holds the library's own initialize params."""
    params = None
    if name is not None:
        params = InitializeRequestParams(
            protocol_version="2025-06-18",
            capabilities=ClientCapabilities(),
            client_info=Implementation(name=name, version="1"),
        )
    ctx = MagicMock(spec_set=Context)
    ctx.session = MagicMock(spec_set=ServerSession)
    ctx.session.client_params = params
    return ctx


class TestClientName:
    def test_none_ctx(self):
        assert mcp_server._client_name(None) == ""

    def test_uninitialized_session(self):
        assert mcp_server._client_name(_ctx(None)) == ""

    def test_reads_client_info(self):
        assert mcp_server._client_name(_ctx("opencode")) == "opencode"


class TestDeriveOwner:
    def test_explicit_agent_id_wins(self, monkeypatch):
        monkeypatch.setenv("LILBEE_AGENT_ID", "from-env")
        assert mcp_server._derive_owner("Explicit", _ctx("client")) == "agent:explicit"

    def test_env_used_when_no_explicit(self, monkeypatch):
        monkeypatch.setenv("LILBEE_AGENT_ID", "from-env")
        assert mcp_server._derive_owner("", _ctx("client")) == "agent:from-env"

    def test_client_name_when_no_explicit_or_env(self, monkeypatch):
        monkeypatch.delenv("LILBEE_AGENT_ID", raising=False)
        assert mcp_server._derive_owner("", _ctx("OpenCode")) == "agent:opencode"

    @pytest.mark.parametrize("name", [None, ""])
    def test_agents_that_give_no_name_have_one_owner(self, monkeypatch, name):
        monkeypatch.delenv("LILBEE_AGENT_ID", raising=False)
        owners = {mcp_server._derive_owner("", ctx) for ctx in (None, _ctx(name), _ctx(name))}
        assert owners == {ANONYMOUS_OWNER}

    @pytest.mark.parametrize("source", ["argument", "env", "client"])
    def test_each_source_of_a_name_keeps_the_exact_name(self, monkeypatch, source):
        monkeypatch.delenv("LILBEE_AGENT_ID", raising=False)

        def owner(name: str) -> str:
            if source == "env":
                monkeypatch.setenv("LILBEE_AGENT_ID", name)
            argument = name if source == "argument" else ""
            return mcp_server._derive_owner(argument, _ctx(name if source == "client" else None))

        assert owner("Café") == agent_owner("Café") != owner("caf")


class TestMemoryRememberTool:
    def test_disabled_returns_hint(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "memory_enabled", lambda: False)
        assert mcp_server.memory_remember("x") == {"error": MEMORY_DISABLED_HINT}

    def test_stores_under_derived_agent_owner(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "memory_enabled", lambda: True)
        remember = MagicMock(return_value="mid")
        monkeypatch.setattr(mcp_server, "remember", remember)
        result = mcp_server.memory_remember(
            "uses rust", kind=MemoryKind.PREFERENCE, shared=True, agent_id="opencode"
        )
        assert result == {"ok": True, "id": "mid", "owner": "agent:opencode"}
        remember.assert_called_once_with(
            "uses rust",
            owner="agent:opencode",
            kind=MemoryKind.PREFERENCE,
            source=MemorySource.AGENT,
            shared=True,
        )


class TestMemoryRecallTool:
    def test_disabled_returns_hint(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "memory_enabled", lambda: False)
        assert mcp_server.memory_recall("q") == {"error": MEMORY_DISABLED_HINT}

    def test_returns_serialized_memories(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "memory_enabled", lambda: True)
        monkeypatch.setattr(mcp_server, "recall", MagicMock(return_value=[_row("uses rust")]))
        result = mcp_server.memory_recall("q", agent_id="opencode")
        assert result == {
            "memories": [
                {"id": "abc123", "text": "uses rust", "kind": "fact", "owner": "agent:opencode"}
            ]
        }


class TestMemoryEngineChange:
    def _stopped(self):
        from lilbee.data.store import EmbeddingEngineChangedError

        return EmbeddingEngineChangedError(model="m", dim=8, distance=0.2, verified=True)

    def test_remember_carries_the_shared_code(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "memory_enabled", lambda: True)
        monkeypatch.setattr(mcp_server, "remember", MagicMock(side_effect=self._stopped()))
        result = mcp_server.memory_remember("x", agent_id="opencode")
        assert result["code"] == "embedding_mismatch"
        assert "ok" not in result

    def test_recall_carries_the_shared_code(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "memory_enabled", lambda: True)
        monkeypatch.setattr(mcp_server, "recall", MagicMock(side_effect=self._stopped()))
        result = mcp_server.memory_recall("q", agent_id="opencode")
        assert result["code"] == "embedding_mismatch"
        assert "memories" not in result


class TestMemoryProviderFailure:
    def _failure(self):
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        return ProviderError("The embedder is not running.", kind=ProviderErrorKind.CONNECTION)

    def test_remember_returns_the_failure_as_a_tool_error(self, monkeypatch):
        failure = self._failure()
        monkeypatch.setattr(mcp_server, "memory_enabled", lambda: True)
        monkeypatch.setattr(mcp_server, "remember", MagicMock(side_effect=failure))
        assert mcp_server.memory_remember("x", agent_id="opencode") == {
            "error": BACKEND_FAILURE_MESSAGE
        }

    def test_recall_returns_the_failure_as_a_tool_error(self, monkeypatch):
        failure = self._failure()
        monkeypatch.setattr(mcp_server, "memory_enabled", lambda: True)
        monkeypatch.setattr(mcp_server, "recall", MagicMock(side_effect=failure))
        assert mcp_server.memory_recall("q", agent_id="opencode") == {
            "error": BACKEND_FAILURE_MESSAGE
        }


class TestMemoryListTool:
    def test_returns_serialized_with_shared(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "memory_enabled", lambda: True)
        monkeypatch.setattr(
            mcp_server, "list_memories", MagicMock(return_value=[_row("note", shared=True)])
        )
        result = mcp_server.memory_list(agent_id="opencode")
        assert result == {
            "memories": [{"id": "abc123", "text": "note", "kind": "fact", "shared": True}]
        }

    def test_disabled_returns_hint(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "memory_enabled", lambda: False)
        assert mcp_server.memory_list() == {"error": MEMORY_DISABLED_HINT}


class TestMemoryForgetTool:
    def test_forgets_within_own_namespace(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "memory_enabled", lambda: True)
        forget = MagicMock(return_value=True)
        monkeypatch.setattr(mcp_server, "forget", forget)
        assert mcp_server.memory_forget("d1", agent_id="opencode") == {"ok": True, "id": "d1"}
        forget.assert_called_once_with("d1", owner="agent:opencode")

    def test_unowned_id_is_rejected(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "memory_enabled", lambda: True)
        monkeypatch.setattr(mcp_server, "forget", MagicMock(return_value=False))
        result = mcp_server.memory_forget("other", agent_id="opencode")
        assert "error" in result
        assert "other" in result["error"]

    def test_disabled_returns_hint(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "memory_enabled", lambda: False)
        assert mcp_server.memory_forget("d1") == {"error": MEMORY_DISABLED_HINT}


@pytest.mark.parametrize("mode", ["legacy", "auto"])
class TestMemoryToolsOverASession:
    """Each memory tool, called by a real client that gives no agent id."""

    @pytest.fixture
    def store(self, monkeypatch):
        monkeypatch.delenv("LILBEE_AGENT_ID", raising=False)
        # The server registers the memory tools from the config when it is built.
        monkeypatch.setattr(cfg, "memory_enabled", True)
        store = MagicMock()
        store.remember.return_value = "mid"
        store.recall.return_value = []
        store.list_memories.return_value = []
        store.forget.return_value = True
        for name in ("remember", "recall", "list_memories", "forget"):
            monkeypatch.setattr(mcp_server, name, getattr(store, name))
        return store

    @staticmethod
    async def _call(mode: str, tool: str, arguments: dict[str, str]) -> None:
        info = Implementation(name="Open Code", version="1")
        async with Client(mcp_server.build_mcp_server(), client_info=info, mode=mode) as client:
            result = await client.call_tool(tool, arguments)
        assert not result.is_error, result.content

    async def test_remember_stores_under_the_client_name(self, store, mode):
        await self._call(mode, "memory_remember", {"text": "uses rust"})
        assert store.remember.call_args.kwargs["owner"] == "agent:open-code"

    async def test_recall_reads_under_the_client_name(self, store, mode):
        await self._call(mode, "memory_recall", {"query": "rust"})
        assert store.recall.call_args.args == ("rust", "agent:open-code")

    async def test_list_reads_under_the_client_name(self, store, mode):
        await self._call(mode, "memory_list", {})
        store.list_memories.assert_called_once_with("agent:open-code")

    async def test_forget_deletes_under_the_client_name(self, store, mode):
        await self._call(mode, "memory_forget", {"memory_id": "d1"})
        store.forget.assert_called_once_with("d1", owner="agent:open-code")
