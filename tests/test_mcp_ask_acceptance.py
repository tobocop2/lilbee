"""Acceptance rows of the MCP ask tool, with the controls that pin what must not change."""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import lilbee.app.services as svc_mod
import lilbee.mcp_server as mcp_mod
from lilbee.core.config import cfg
from lilbee.data.store import ChunkType, SearchChunk
from lilbee.providers.warm_progress import WarmPhase, WarmProgress
from lilbee.retrieval.query.searcher import (
    EMPTY_LIBRARY,
    GROUNDED_REFUSAL,
    AskResult,
    SearchReport,
)
from lilbee.runtime.cancellation import TaskCancelledError
from tests._recorded_waits import recording_limits

REPO = Path(mcp_mod.__file__).resolve().parents[2]
OPENCODE_TIMEOUT_S = 120.0
CHAT_REF = "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf"


def _chunk(source: str = "doc.pdf", n: int = 0) -> SearchChunk:
    return SearchChunk(
        source=source,
        content_type="pdf",
        page_start=1,
        page_end=1,
        line_start=0,
        line_end=0,
        chunk="the oil filter is changed every 5000 km",
        chunk_index=n,
        vector=[0.1] * 8,
        distance=0.2,
    )


@pytest.fixture(autouse=True)
def svc(monkeypatch, tmp_path):
    from tests.conftest import make_mock_services

    searcher = MagicMock()
    searcher.search_unavailable.return_value = False
    searcher.search_report.return_value = SearchReport([_chunk()])
    services = make_mock_services(searcher=searcher)
    services.provider.role_ready.return_value = True
    services.provider.warm_progress.return_value = None
    services.provider.max_concurrent_chats.return_value = 1
    svc_mod.set_services(services)
    monkeypatch.setattr(cfg, "chat_model", CHAT_REF)
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    yield services
    svc_mod.set_services(None)


def _call(**kwargs):
    return asyncio.run(mcp_mod.ask(**kwargs))


# ---- Expected behaviour rows (one per cell of the table in the plan) ----


def test_row_normal_question(svc):
    sources = [_chunk("a.pdf", 0), _chunk("b.pdf", 1)]
    svc.searcher.ask_raw.return_value = AskResult(
        answer="Every 5000 km [1].", sources=sources, cited_sources=sources[:1]
    )
    reply = _call(question="how often do I change the oil filter?")
    assert reply["answer"] == "Every 5000 km [1]."
    assert [s["source"] for s in reply["sources"]] == ["a.pdf", "b.pdf"]
    assert [s["source"] for s in reply["cited_sources"]] == ["a.pdf"]
    assert "vector" not in reply["sources"][0]
    # same fields search returns for a source row
    search_row = mcp_mod.clean_results([sources[0]])[0]
    assert set(search_row) <= set(reply["sources"][0])
    assert {"retrieval_query", "dropped_sources", "warnings"} <= set(reply)
    args, kwargs = svc.searcher.ask_raw.call_args
    assert args[0] == "how often do I change the oil filter?"
    assert kwargs["top_k"] == 0
    assert kwargs["chunk_type"] is None


def test_row_top_k_passes_through(svc):
    svc.searcher.ask_raw.return_value = AskResult(answer="x", sources=[])
    _call(question="q", top_k=3)
    assert svc.searcher.ask_raw.call_args.kwargs["top_k"] == 3


def test_row_nonpositive_top_k_uses_default(svc):
    svc.searcher.ask_raw.return_value = AskResult(answer="x", sources=[])
    _call(question="q", top_k=-2)
    assert svc.searcher.ask_raw.call_args.kwargs["top_k"] == 0


def test_row_empty_index(svc):
    svc.searcher.ask_raw.return_value = AskResult(answer=EMPTY_LIBRARY, sources=[])
    reply = _call(question="anything")
    assert reply["answer"] == EMPTY_LIBRARY
    assert reply["sources"] == []
    assert "error" not in reply


def test_row_no_chat_model(svc, monkeypatch):
    monkeypatch.setattr(cfg, "chat_model", "")
    started = time.monotonic()
    reply = _call(question="anything")
    assert time.monotonic() - started < 5
    assert "chat model" in reply["error"].lower()
    assert "lilbee model pull" not in reply["error"]  # a command is named as its MCP tool
    svc.searcher.ask_raw.assert_not_called()


def test_row_model_warming(svc):
    svc.provider.role_ready.return_value = False
    svc.provider.warm_progress.return_value = WarmProgress(phase=WarmPhase.LOADING_ENGINE)
    started = time.monotonic()
    reply = _call(question="anything")
    assert time.monotonic() - started < 5
    assert "loading" in reply["error"].lower()
    svc.searcher.ask_raw.assert_not_called()


def test_row_model_warm_failed(svc):
    svc.provider.role_ready.return_value = False
    svc.provider.warm_progress.return_value = WarmProgress(
        phase=WarmPhase.ERROR, error="out of memory"
    )
    reply = _call(question="anything")
    assert "out of memory" in reply["error"]
    svc.searcher.ask_raw.assert_not_called()


def test_row_filter_with_no_hit(svc):
    svc.searcher.ask_raw.return_value = AskResult(answer=GROUNDED_REFUSAL, sources=[])
    reply = _call(question="anything", scope="wiki")
    assert reply["answer"] == GROUNDED_REFUSAL
    assert reply["sources"] == [] and reply["cited_sources"] == []
    assert svc.searcher.ask_raw.call_args.kwargs["chunk_type"] == ChunkType.WIKI


def test_row_unknown_scope_falls_back_to_both(svc):
    svc.searcher.ask_raw.return_value = AskResult(answer="x", sources=[])
    _call(question="q", scope="indexed docs")
    assert svc.searcher.ask_raw.call_args.kwargs["chunk_type"] is None


@pytest.mark.parametrize("question", ["", "   "])
def test_row_empty_question(svc, question):
    reply = _call(question=question)
    assert reply == {"error": "question must not be empty"}
    svc.searcher.ask_raw.assert_not_called()


def test_row_provider_error_is_an_error_reply(svc):
    from lilbee.providers.base import ProviderError, ProviderErrorKind

    svc.searcher.ask_raw.side_effect = ProviderError(
        "engine fell over", kind=ProviderErrorKind.SERVER
    )
    reply = _call(question="q")
    # A server failure's own text can hold engine output: a client gets the general words.
    assert reply == {
        "error": "The model backend is unavailable. Check the server logs for details."
    }


def test_row_chat_busy_is_an_error_not_a_hang(svc, monkeypatch):
    from lilbee.server.chat_dispatch import concurrency

    async def _busy(capacity, timeout=None):
        raise concurrency.ChatBusyError("busy")

    monkeypatch.setattr(concurrency, "acquire_chat_slot_or_busy", _busy)
    svc.searcher.ask_raw.return_value = AskResult(answer="x", sources=[])
    reply = _call(question="q")
    assert "busy" in reply["error"].lower()
    svc.searcher.ask_raw.assert_not_called()


def test_row_a_stopped_ask_logs_no_failure_and_frees_the_slot(svc, monkeypatch, caplog):
    freed = []

    async def stopped(*_args, **_kwargs):
        raise TaskCancelledError

    async def free():
        freed.append(True)

    monkeypatch.setattr(mcp_mod.handlers, "ask_answer", stopped)
    monkeypatch.setattr(mcp_mod.concurrency, "release_chat_slot", free)
    ended = threading.Event()
    ended.set()
    asyncio.run(mcp_mod._answer_then_release("Where?", 0, None, ended))
    assert (caplog.records, freed) == ([], [True])


def test_row_a_cut_ask_that_nobody_stopped_says_so(svc, monkeypatch, caplog):
    async def closed(*_args, **_kwargs):
        raise TaskCancelledError

    async def free():
        return None

    monkeypatch.setattr(mcp_mod.handlers, "ask_answer", closed)
    monkeypatch.setattr(mcp_mod.concurrency, "release_chat_slot", free)
    reply = asyncio.run(mcp_mod._answer_then_release("Where?", 0, None, threading.Event()))
    assert reply == {"error": mcp_mod.ASK_CUT_MESSAGE}
    assert [r.getMessage() for r in caplog.records] == ["Chat request failed"]


def test_row_deadline_is_below_the_launcher_timeout():
    assert 0 < mcp_mod.ASK_DEADLINE_S < OPENCODE_TIMEOUT_S


def test_row_deadline_returns_an_error_and_frees_the_slot(svc, monkeypatch):
    monkeypatch.setattr(mcp_mod, "ASK_DEADLINE_S", 0.2)

    release = threading.Event()
    answered = threading.Event()

    def _slow(*a, **k):
        release.wait(10.0)
        answered.set()
        return AskResult(answer="late", sources=[])

    svc.searcher.ask_raw.side_effect = _slow
    limits: list[float] = []
    monkeypatch.setattr(asyncio, "timeout", recording_limits(asyncio.timeout, limits))

    async def _held_call():
        try:
            return await mcp_mod.ask(question="q"), answered.is_set()
        finally:
            release.set()  # the loop joins its worker threads as it closes

    reply, waited_for_the_answer = asyncio.run(_held_call())
    assert limits == [0.2]
    assert not waited_for_the_answer
    assert "retry" in reply["error"].lower()


# ---- Entry-point parity rows (docs, skill, pinned tool list) ----


async def test_row_ask_is_a_default_registered_tool():
    server = mcp_mod.build_mcp_server()
    names = {t.name for t in await server.list_tools()}
    assert "ask" in names


def test_row_agents_md_lists_ask():
    assert "`ask(" in (REPO / "AGENTS.md").read_text(encoding="utf-8")


def test_row_skill_table_lists_ask():
    skill = REPO / "plugins/lilbee/skills/lilbee-mcp/SKILL.md"
    assert "lilbee_ask" in skill.read_text(encoding="utf-8")


def test_row_usage_doc_lists_ask():
    assert "lilbee_ask" in (REPO / "docs/usage.md").read_text(encoding="utf-8")


def test_row_server_instructions_name_ask():
    assert "lilbee_ask" in mcp_mod._INSTRUCTIONS


# ---- Controls: unchanged at the head ----


def test_control_search_still_returns_cleaned_rows(svc):
    out = mcp_mod.search("oil", top_k=2)
    rows = out.structured_content["result"]
    assert rows and "vector" not in rows[0]
    svc.searcher.search_report.assert_called_once()


def test_control_opencode_timeout_is_the_cold_load_floor():
    from lilbee.app.agent_configs import opencode

    assert opencode._MCP_TIMEOUT_MS == 600_000


def test_control_ask_path_signature_unchanged():
    from lilbee.retrieval.query.searcher import Searcher

    params = inspect.signature(Searcher.ask_raw).parameters
    assert list(params) == [
        "self",
        "question",
        "top_k",
        "history",
        "options",
        "chunk_type",
        "cancel",
    ]
