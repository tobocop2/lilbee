"""The MCP ``ask`` tool: readiness, the chat gate, the deadline and the reply shape."""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import MagicMock

import pytest

import lilbee.app.services as svc_mod
import lilbee.mcp_server as mcp_mod
from lilbee.core.client_text import UNEXPECTED_FAILURE_MESSAGE, for_client
from lilbee.core.config import cfg
from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.data.store import (
    EmbeddingEngineChangedError,
    EmbeddingModelMismatchError,
    SearchChunk,
)
from lilbee.providers.warm_progress import WarmPhase, WarmProgress
from lilbee.retrieval.query.searcher import AskResult
from lilbee.server.chat_dispatch import concurrency

CHAT_REF = "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf"


def _chunk(source: str = "doc.pdf", index: int = 0) -> SearchChunk:
    return SearchChunk(
        source=source,
        content_type="pdf",
        page_start=1,
        page_end=1,
        line_start=0,
        line_end=0,
        chunk="the oil filter is changed every 5000 km",
        chunk_index=index,
        vector=[0.1] * 8,
        distance=0.2,
    )


@pytest.fixture(autouse=True)
def svc(monkeypatch, tmp_path):
    from tests.conftest import make_mock_services

    services = make_mock_services(searcher=MagicMock())
    services.provider.role_ready.return_value = True
    services.provider.warm_progress.return_value = None
    services.provider.max_concurrent_chats.return_value = 1
    svc_mod.set_services(services)
    concurrency.chat_gate.cache_clear()
    monkeypatch.setattr(cfg, "chat_model", CHAT_REF)
    monkeypatch.setattr(cfg, "data_root", tmp_path)
    yield services
    svc_mod.set_services(None)
    concurrency.chat_gate.cache_clear()


async def _pending_work() -> None:
    """Wait for the answer tasks that outlive a call, such as one past its deadline."""
    current = asyncio.current_task()
    await asyncio.gather(*(t for t in asyncio.all_tasks() if t is not current))


async def test_a_cited_source_carries_its_number_and_a_label(svc):
    sources = [_chunk("a.pdf", 0), _chunk("b.pdf", 1)]
    svc.searcher.ask_raw.return_value = AskResult(
        answer="Every 5000 km [2].", sources=sources, cited_sources=sources[1:]
    )
    reply = await mcp_mod.ask(question="oil filter?")
    assert reply["cited_sources"][0]["source"] == "b.pdf"
    assert reply["cited_sources"][0]["citation_number"] == 2
    assert reply["cited_sources"][0]["label"]


async def test_the_failed_search_steps_reach_the_reply(svc):
    degraded = [HealthWarning(code=WarningCode.FTS_UNAVAILABLE, message="Keyword search is off.")]
    svc.searcher.ask_raw.return_value = AskResult(answer="x", sources=[], degraded=degraded)
    reply = await mcp_mod.ask(question="q")
    assert [w["code"] for w in reply["warnings"]] == ["fts_unavailable"]


async def test_the_default_top_k_is_sent_as_zero_and_the_slot_is_freed(svc):
    svc.searcher.ask_raw.return_value = AskResult(answer="x", sources=[])
    await mcp_mod.ask(question="q")
    assert svc.searcher.ask_raw.call_args.kwargs["top_k"] == 0
    assert concurrency.chat_gate().in_flight == 0


async def test_a_cold_model_that_was_never_started_still_answers(svc):
    svc.provider.role_ready.return_value = False
    svc.provider.warm_progress.return_value = None
    svc.searcher.ask_raw.return_value = AskResult(answer="loaded on demand", sources=[])
    reply = await mcp_mod.ask(question="q")
    assert reply["answer"] == "loaded on demand"
    svc.searcher.ask_raw.assert_called_once()


async def test_a_failed_load_without_a_reason_still_says_it_failed(svc):
    svc.provider.role_ready.return_value = False
    svc.provider.warm_progress.return_value = WarmProgress(phase=WarmPhase.ERROR)
    reply = await mcp_mod.ask(question="q")
    assert reply == {"error": "The chat model failed to load."}
    svc.searcher.ask_raw.assert_not_called()


async def test_a_busy_gate_names_the_wait_and_leaves_the_slot_count_alone(svc, monkeypatch):
    gate = concurrency.chat_gate()
    await gate.acquire(1, 1.0)
    monkeypatch.setattr(concurrency, "DEFAULT_BUSY_WAIT_S", 0.0)
    reply = await mcp_mod.ask(question="q")
    assert "Chat backend busy" in reply["error"]
    assert gate.in_flight == 1
    svc.searcher.ask_raw.assert_not_called()


async def test_a_call_past_its_deadline_keeps_the_slot_until_the_worker_ends(svc, monkeypatch):
    monkeypatch.setattr(mcp_mod, "ASK_DEADLINE_S", 0.05)
    worker_may_end = threading.Event()

    def _slow_ask(*args, **kwargs):
        worker_may_end.wait(10)
        return AskResult(answer="late", sources=[])

    svc.searcher.ask_raw.side_effect = _slow_ask
    reply = await mcp_mod.ask(question="q")
    assert reply == {"error": "The answer is not ready. Retry the question."}
    assert concurrency.chat_gate().in_flight == 1
    worker_may_end.set()
    await _pending_work()
    assert concurrency.chat_gate().in_flight == 0


async def test_a_second_ask_waits_for_the_worker_that_outlived_its_deadline(svc, monkeypatch):
    monkeypatch.setattr(mcp_mod, "ASK_DEADLINE_S", 0.05)
    worker_may_end = threading.Event()

    def _slow_ask(*args, **kwargs):
        worker_may_end.wait(10)
        return AskResult(answer="late", sources=[])

    svc.searcher.ask_raw.side_effect = _slow_ask
    await mcp_mod.ask(question="first")
    reply = await mcp_mod.ask(question="second")
    assert reply == {"error": "The answer is not ready. Retry the question."}
    assert svc.searcher.ask_raw.call_count == 1
    worker_may_end.set()
    await _pending_work()


@pytest.mark.parametrize(
    "error",
    [
        EmbeddingModelMismatchError(
            persisted_model="orgA/repoA/modelA.gguf",
            persisted_dim=768,
            current_model="orgB/repoB/modelB.gguf",
            current_dim=768,
        ),
        EmbeddingEngineChangedError(model="m", dim=8, distance=0.2, verified=True),
    ],
)
async def test_an_embedding_mismatch_is_a_coded_reply_and_frees_the_slot(svc, error):
    svc.searcher.ask_raw.side_effect = error
    reply = await mcp_mod.ask(question="q")
    assert reply["code"] in {"INDEX_EMBEDDER_MISMATCH", "embedding_mismatch"}
    assert concurrency.chat_gate().in_flight == 0


async def test_a_runtime_error_is_an_error_reply_and_frees_the_slot(svc):
    svc.searcher.ask_raw.side_effect = RuntimeError("model file is gone")
    reply = await mcp_mod.ask(question="q")
    assert reply == {"error": UNEXPECTED_FAILURE_MESSAGE}
    assert concurrency.chat_gate().in_flight == 0


async def test_a_cancelled_call_still_frees_the_slot_when_the_worker_ends(svc):
    worker_may_end = threading.Event()
    worker_started = threading.Event()

    def _slow_ask(*args, **kwargs):
        worker_started.set()
        worker_may_end.wait(10)
        return AskResult(answer="late", sources=[])

    svc.searcher.ask_raw.side_effect = _slow_ask
    call = asyncio.ensure_future(mcp_mod.ask(question="q"))
    while not worker_started.is_set():
        await asyncio.sleep(0)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert concurrency.chat_gate().in_flight == 1
    worker_may_end.set()
    await _pending_work()
    assert concurrency.chat_gate().in_flight == 0


def test_the_server_instructions_point_a_lookup_to_search_and_an_answer_to_ask():
    assert "call lilbee_search first" in mcp_mod._INSTRUCTIONS
    assert "call lilbee_ask" in mcp_mod._INSTRUCTIONS


@pytest.mark.parametrize("top_k", [1, 2, 7])
async def test_a_top_k_of_one_or_more_reaches_the_answer_path(svc, top_k):
    svc.searcher.ask_raw.return_value = AskResult(answer="x", sources=[])
    await mcp_mod.ask(question="q", top_k=top_k)
    assert svc.searcher.ask_raw.call_args.kwargs["top_k"] == top_k


async def test_reply_rows_are_numbered_by_the_retrieved_list(svc):
    a, b, c = _chunk("a.pdf", 0), _chunk("b.pdf", 1), _chunk("c.pdf", 2)
    svc.searcher.ask_raw.return_value = AskResult(
        answer="x [2]", sources=[a, b, c], cited_sources=[b], dropped_sources=[c]
    )
    reply = await mcp_mod.ask(question="q")
    assert [r["citation_number"] for r in reply["sources"]] == [1, 2, 3]
    assert [r["citation_number"] for r in reply["cited_sources"]] == [2]
    assert [(r["source"], r["citation_number"]) for r in reply["dropped_sources"]] == [("c.pdf", 3)]


async def test_the_retrieval_query_reaches_the_reply(svc):
    svc.searcher.ask_raw.return_value = AskResult(
        answer="x", sources=[], retrieval_query="oil filter interval"
    )
    reply = await mcp_mod.ask(question="q")
    assert reply["retrieval_query"] == "oil filter interval"


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (for_client(ValueError("bad input")), "bad input"),
        (OSError("disk gone"), UNEXPECTED_FAILURE_MESSAGE),
    ],
)
async def test_any_other_error_is_an_error_reply_and_frees_the_slot(svc, error, shown):
    svc.searcher.ask_raw.side_effect = error
    reply = await mcp_mod.ask(question="q")
    assert reply == {"error": shown}
    assert concurrency.chat_gate().in_flight == 0


async def test_a_failing_reply_builder_is_an_error_reply_and_frees_the_slot(svc, monkeypatch):
    svc.searcher.ask_raw.return_value = AskResult(answer="x", sources=[])

    def _boom(*args, **kwargs):
        raise OSError("store unreadable")

    monkeypatch.setattr(mcp_mod, "clean_results", _boom)
    reply = await mcp_mod.ask(question="q")
    assert reply == {"error": UNEXPECTED_FAILURE_MESSAGE}
    assert concurrency.chat_gate().in_flight == 0


async def test_the_reply_is_built_off_the_event_loop(svc, monkeypatch):
    svc.searcher.ask_raw.return_value = AskResult(answer="x", sources=[])
    loop_thread = threading.get_ident()
    built_on: list[int] = []
    real = mcp_mod._ask_reply

    def _spy(result):
        built_on.append(threading.get_ident())
        return real(result)

    monkeypatch.setattr(mcp_mod, "_ask_reply", _spy)
    await mcp_mod.ask(question="q")
    assert built_on
    assert built_on[0] != loop_thread


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
@pytest.mark.parametrize("state", ["busy", "loading"])
async def test_a_blank_question_is_refused_before_the_gate_and_the_readiness_check(
    svc, monkeypatch, question, state
):
    gate = concurrency.chat_gate()
    if state == "busy":
        await gate.acquire(1, 1.0)
        monkeypatch.setattr(concurrency, "DEFAULT_BUSY_WAIT_S", 0.0)
    else:
        svc.provider.role_ready.return_value = False
        svc.provider.warm_progress.return_value = WarmProgress(phase=WarmPhase.LOADING_ENGINE)
    held = gate.in_flight
    reply = await mcp_mod.ask(question=question)
    assert reply == {"error": "question must not be empty"}
    assert gate.in_flight == held
    svc.searcher.ask_raw.assert_not_called()
