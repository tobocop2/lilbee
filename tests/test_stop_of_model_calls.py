"""A stop ends the model calls around a chat turn: retrieval, a remote model, a one-shot route."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from litestar.exceptions import HTTPException

from lilbee.app.services import set_services
from lilbee.core.config import cfg
from lilbee.providers.backends.liter_llm import backend as sdk_backend
from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.routing_provider import RoutingProvider
from lilbee.providers.sdk_llm_provider import SdkLLMProvider
from lilbee.runtime.cancellation import TaskCancelledError
from lilbee.server import handlers
from lilbee.server.disconnect import until_client_leaves
from lilbee.server.models import AskRequest, ChatRequest
from lilbee.server.routes import search
from tests import _fake_sdk as fakes
from tests.conftest import make_mock_services

_WAIT_S = 30.0
_MESSAGES = [{"role": "user", "content": "Where are the seedlings?"}]
_REMOTE = "ollama/qwen3:0.6b"


class _Parked:
    """A blocking model call that tells when it began and ends when the test lets it."""

    def __init__(self) -> None:
        self.began = threading.Event()
        self.let_go = threading.Event()

    def __call__(self, *_args: Any, **_kwargs: Any) -> Any:
        self.began.set()
        self.let_go.wait(_WAIT_S)
        raise AssertionError("the stopped call used a late answer")


def _outcome_after_stop(work: Callable[[threading.Event], object], began: threading.Event) -> str:
    """Run *work* on a thread, stop it once *began* is set, and return how it ended."""
    stop = threading.Event()
    ended: list[str] = []

    def run() -> None:
        try:
            ended.append(f"answered: {work(stop)}")
        except BaseException as exc:
            ended.append(type(exc).__name__)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert began.wait(_WAIT_S), f"the call never began: {ended}"
    stop.set()
    thread.join(_WAIT_S)
    assert not thread.is_alive(), "the stop did not end the call"
    return ended.pop()


@pytest.mark.parametrize("step", ["embed", "rerank"])
def test_a_stop_ends_the_retrieval_step_that_blocks(step: str, monkeypatch) -> None:
    services = make_mock_services()
    parked = _Parked()
    monkeypatch.setattr(cfg, "chat_mode", "search")
    monkeypatch.setattr(cfg, "query_expansion_count", 0)
    monkeypatch.setattr(cfg, "hyde", False)
    if step == "embed":
        services.embedder.embed_query.side_effect = parked
    else:
        monkeypatch.setattr(cfg, "reranker_model", "org/reranker")
        services.reranker.rerank.side_effect = parked
    searcher = services.searcher
    try:
        outcome = _outcome_after_stop(
            lambda stop: searcher.ask_raw("Where are the seedlings?", cancel=stop), parked.began
        )
    finally:
        parked.let_go.set()
    assert outcome == "TaskCancelledError"


_QUESTION = "Where are the seedlings that came in spring?"
_HISTORY = [{"role": "user", "content": "Which plants came?"}]
# The settings that leave one model call before the answer.
_STEPS = {
    "intent": {"intent_routing": True},
    "condense": {"history_rewrite": True},
    "expansion": {"query_expansion_count": 2},
    "hyde": {"hyde": True},
}


def _only(monkeypatch, **settings: object) -> None:
    """Turn off every step that asks a model before the answer, except *settings*."""
    quiet = {
        "chat_mode": "search",
        "intent_routing": False,
        "temporal_filtering": False,
        "history_rewrite": False,
        "query_expansion_count": 0,
        "hyde": False,
        "memory_enabled": False,
    }
    for name, value in {**quiet, **settings}.items():
        monkeypatch.setattr(cfg, name, value)


class _StoppedChat:
    """A chat call that ends when its own stop is set, as the provider's does."""

    def __init__(self) -> None:
        self.began = threading.Event()
        self.stops: list[object] = []

    def __call__(self, *_args: Any, cancel: threading.Event, **_kwargs: Any) -> Any:
        self.stops.append(cancel)
        self.began.set()
        assert cancel.wait(_WAIT_S)
        raise TaskCancelledError


@pytest.mark.parametrize("step", _STEPS)
def test_a_stop_in_a_step_before_the_answer_ends_the_whole_turn(step: str, monkeypatch) -> None:
    services = make_mock_services()
    chat = _StoppedChat()
    services.provider.chat.side_effect = chat
    services.store.bm25_probe.return_value = []
    _only(monkeypatch, **_STEPS[step])
    asked: list[object] = []

    def ask(stop: threading.Event) -> object:
        asked.append(stop)
        return services.searcher.ask_raw(_QUESTION, history=_HISTORY, cancel=stop)

    outcome = _outcome_after_stop(ask, chat.began)
    # A turn that takes the stop for a failed step would go on to its next call.
    assert (outcome, chat.stops) == ("TaskCancelledError", asked)


def test_a_stop_in_the_count_check_ends_the_whole_turn(monkeypatch) -> None:
    services = make_mock_services()
    chat = _StoppedChat()

    def classify_then_park(*args: Any, **kwargs: Any) -> Any:
        services.provider.chat.side_effect = chat
        return SimpleNamespace(text='{"kind": "total_sources"}')

    services.provider.chat.side_effect = classify_then_park
    _only(monkeypatch, **_STEPS["intent"])
    asked: list[object] = []

    def ask(stop: threading.Event) -> object:
        asked.append(stop)
        return services.searcher.ask_raw(_QUESTION, cancel=stop)

    outcome = _outcome_after_stop(ask, chat.began)
    assert (outcome, chat.stops) == ("TaskCancelledError", asked)


def test_a_stop_during_the_summary_drops_no_turn(monkeypatch) -> None:
    services = make_mock_services()
    chat = _StoppedChat()
    services.provider.chat.side_effect = chat
    outcome = _outcome_after_stop(
        lambda stop: services.searcher.summarize_history(_HISTORY, cancel=stop), chat.began
    )
    assert (outcome, len(chat.stops)) == ("TaskCancelledError", 1)


def test_a_stop_ends_the_embedding_of_the_question_variants(monkeypatch) -> None:
    services = make_mock_services()
    parked = _Parked()
    services.provider.chat.side_effect = None
    services.provider.chat.return_value = SimpleNamespace(text="When did the seedlings arrive?")
    services.store.bm25_probe.return_value = []
    services.embedder.embed_query_batch.side_effect = parked
    _only(monkeypatch, query_expansion_count=2)
    try:
        outcome = _outcome_after_stop(
            lambda stop: services.searcher.ask_raw(_QUESTION, cancel=stop), parked.began
        )
    finally:
        parked.let_go.set()
    assert outcome == "TaskCancelledError"


@pytest.mark.parametrize("mode", ["chat", "search"])
def test_a_stop_ends_the_recall_of_memories(mode: str, monkeypatch) -> None:
    services = make_mock_services()
    parked = _Parked()
    services.embedder.embed_query.side_effect = parked
    _only(monkeypatch, chat_mode=mode, memory_enabled=True)
    monkeypatch.setattr(type(services.searcher), "library_empty", lambda _self: True)
    try:
        outcome = _outcome_after_stop(
            lambda stop: services.searcher.ask_raw(_QUESTION, cancel=stop), parked.began
        )
    finally:
        parked.let_go.set()
    assert outcome == "TaskCancelledError"


class _SilentSdk(fakes.FakeSdk):
    """A remote provider that takes the request and stays silent, before or after a first word."""

    def __init__(self, *, first_word: bool = False) -> None:
        super().__init__()
        self.first_word = first_word
        self.silent = threading.Event()
        self.ended = threading.Event()

    async def _stay_silent(self) -> None:
        self.silent.set()
        try:
            await asyncio.sleep(_WAIT_S)
        finally:
            self.ended.set()

    async def _chat(self, client: Any, req: Any) -> Any:
        await self._stay_silent()

    async def _chat_stream_items(self, client: Any, req: Any) -> AsyncIterator[Any]:
        if self.first_word:
            yield fakes.chunk("first")
        await self._stay_silent()
        yield fakes.chunk("late")


@pytest.mark.parametrize(
    ("stream", "first_word"),
    [(False, False), (True, False), (True, True)],
    ids=["whole answer", "stream before its first word", "stream after its first word"],
)
def test_a_stop_ends_a_request_to_a_remote_provider(stream: bool, first_word: bool) -> None:
    sdk = _SilentSdk(first_word=first_word)

    def ask(stop: threading.Event) -> object:
        provider = SdkLLMProvider(LiterLlmBackend())
        if not stream:
            return provider.chat(_MESSAGES, model=_REMOTE, cancel=stop)
        return list(provider.chat(_MESSAGES, stream=True, model=_REMOTE, cancel=stop))

    with fakes.installed(sdk):
        assert _outcome_after_stop(ask, sdk.silent) == "TaskCancelledError"
        assert sdk.ended.wait(_WAIT_S), "the request to the provider ran on"


def test_a_stop_before_the_first_word_closes_the_remote_stream(monkeypatch) -> None:
    sdk, closed = _SilentSdk(), []
    monkeypatch.setattr(sdk_backend, "_close_chunk_stream", closed.append)

    def ask(stop: threading.Event) -> object:
        provider = SdkLLMProvider(LiterLlmBackend())
        return list(provider.chat(_MESSAGES, stream=True, model=_REMOTE, cancel=stop))

    with fakes.installed(sdk):
        assert _outcome_after_stop(ask, sdk.silent) == "TaskCancelledError"
    assert [hasattr(stream, "aclose") for stream in closed] == [True]


def test_an_engine_stream_that_opens_after_its_stop_is_closed() -> None:
    opening, opens, closed = threading.Event(), threading.Event(), threading.Event()

    def open_chat(*_args: object, **_kwargs: object) -> object:
        opening.set()
        assert opens.wait(_WAIT_S)
        return SimpleNamespace(close=closed.set)

    fleet = SimpleNamespace(_open_chat=open_chat)
    outcome = _outcome_after_stop(
        lambda stop: FleetProvider.chat(fleet, _MESSAGES, stream=True, cancel=stop),
        opening,
    )
    opens.set()
    assert outcome == "TaskCancelledError"
    assert closed.wait(_WAIT_S)


def test_the_routing_provider_hands_the_stop_to_its_backend(monkeypatch) -> None:
    provider, backend = RoutingProvider(), MagicMock()
    monkeypatch.setattr(provider, "_pick_backend", lambda _ref: backend)
    monkeypatch.setattr(cfg, "chat_model", "org/repo/model.gguf")
    stop = threading.Event()
    provider.chat(_MESSAGES, cancel=stop)
    provider.chat(_MESSAGES, stream=True, cancel=stop)
    provider.count_chat_text_tokens("seedlings", stop)
    assert [call.kwargs["cancel"] for call in backend.chat.call_args_list] == [stop, stop]
    backend.count_chat_text_tokens.assert_called_once_with("seedlings", stop)


class _Request:
    """The one part of a request that the watch reads: its ASGI messages."""

    def __init__(self) -> None:
        self.messages: asyncio.Queue[dict[str, str]] = asyncio.Queue()

    async def receive(self) -> dict[str, str]:
        return await self.messages.get()


async def test_a_client_that_leaves_ends_its_one_shot_request_with_499() -> None:
    request = _Request()
    request.messages.put_nowait({"type": "http.request"})
    request.messages.put_nowait({"type": "http.disconnect"})

    async def work(left: threading.Event) -> str:
        assert await asyncio.to_thread(left.wait, _WAIT_S)
        raise TaskCancelledError

    with pytest.raises(HTTPException) as caught:
        await until_client_leaves(request, work)  # type: ignore[arg-type]
    assert caught.value.status_code == 499


@pytest.mark.parametrize("name", ["ask", "chat"])
async def test_a_native_route_keeps_the_499_of_a_client_that_left(name: str, monkeypatch) -> None:
    async def stopped(*, cancel: threading.Event, **_kwargs: Any) -> None:
        assert await asyncio.to_thread(cancel.wait, _WAIT_S)
        raise TaskCancelledError

    monkeypatch.setattr(handlers, name, stopped)
    request = _Request()
    request.messages.put_nowait({"type": "http.disconnect"})
    route, body = {
        "ask": (search.ask_route, AskRequest(question="Where?")),
        "chat": (search.chat_route, ChatRequest(question="Where?")),
    }[name]
    set_services(make_mock_services())
    try:
        with pytest.raises(HTTPException) as caught:
            await route.fn(request, body)
    finally:
        set_services(None)
    assert caught.value.status_code == 499


async def test_work_that_ends_while_its_client_stays_is_no_499() -> None:
    async def work(_left: threading.Event) -> str:
        raise TaskCancelledError

    with pytest.raises(TaskCancelledError):
        await until_client_leaves(_Request(), work)  # type: ignore[arg-type]


async def test_a_client_that_stays_gets_the_result_and_leaves_no_watch() -> None:
    async def work(left: threading.Event) -> str:
        assert not left.is_set()
        return "answer"

    before = asyncio.all_tasks()
    assert await until_client_leaves(_Request(), work) == "answer"  # type: ignore[arg-type]
    await asyncio.gather(*(asyncio.all_tasks() - before), return_exceptions=True)
    assert asyncio.all_tasks() == before
