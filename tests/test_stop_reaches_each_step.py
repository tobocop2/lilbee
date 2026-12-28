"""Each step of a turn that takes a stop gets the stop of that turn."""

from __future__ import annotations

import contextlib
import sys
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from types import FrameType, SimpleNamespace
from typing import Any

import pytest

import lilbee
from lilbee.app.services import Services, set_services
from lilbee.core.config import cfg
from lilbee.data.store import LOCAL_OWNER, MemoryKind, MemoryRow, MemorySource, SearchChunk
from lilbee.providers.base import ChatResult, FinishReason, ProviderError, ProviderErrorKind
from lilbee.runtime.cancellation import CancelSignal
from lilbee.server.handlers import rag
from tests.conftest import make_mock_services

_LILBEE = str(Path(lilbee.__file__).parent)
_QUESTION = "Where are the seedlings that came in spring?"
_HISTORY = [
    {"role": "user" if turn % 2 == 0 else "assistant", "content": f"Bed {turn} has tomatoes. " * 8}
    for turn in range(8)
]
_WINDOW = 2048


class _Steps:
    """The calls of lilbee and of this file that take a ``cancel``, with the one each got."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, CancelSignal | None]] = []

    def _note(self, frame: FrameType, event: str, _arg: object) -> None:
        code = frame.f_code
        if event != "call" or not code.co_filename.startswith((_LILBEE, __file__)):
            return
        if "cancel" in code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]:
            self.calls.append((code.co_name, frame.f_locals["cancel"]))

    @contextlib.contextmanager
    def recorded(self) -> Iterator[None]:
        """Record on this thread and on each thread that starts inside the block."""
        threading.setprofile(self._note)
        sys.setprofile(self._note)
        try:
            yield
        finally:
            sys.setprofile(None)
            threading.setprofile(None)

    def names(self) -> set[str]:
        return {name for name, _cancel in self.calls}

    def without(self, stop: CancelSignal) -> list[str]:
        """The steps that got another stop than *stop*, or none."""
        return [name for name, cancel in self.calls if cancel is not stop]


class _Model:
    """A chat model that answers at once; the first *overflows* calls of one kind overflow."""

    def __init__(self, *, text: str = "When did the seedlings arrive?", tokens: int = 0) -> None:
        self.text = text
        self.tokens = tokens
        self.overflows = {"internal": 0, "answer": 0}

    def chat(
        self,
        _messages: object,
        *,
        stream: bool = False,
        internal: bool = False,
        cancel: CancelSignal | None = None,
        **_rest: Any,
    ) -> Any:
        kind = "internal" if internal else "answer"
        if self.overflows[kind]:
            self.overflows[kind] -= 1
            raise ProviderError("The prompt is too long.", kind=ProviderErrorKind.CONTEXT_OVERFLOW)
        if stream:
            return (word for word in self.text.split())
        return ChatResult(text=self.text, tool_calls=(), finish_reason=FinishReason.STOP)

    def count(self, _text: str, cancel: CancelSignal | None = None) -> int | None:
        return self.tokens or None


def _source(number: int) -> SearchChunk:
    return SearchChunk(
        source=f"bed{number}.txt",
        content_type="text",
        page_start=1,
        page_end=1,
        line_start=0,
        line_end=0,
        # No word is shared, because retrieval drops near-identical passages.
        chunk=" ".join(f"bed{number}row{row}" for row in range(70)),
        chunk_index=number,
        vector=[0.1] * 8,
        distance=0.2,
    )


def _memory() -> MemoryRow:
    return MemoryRow(
        id="1",
        owner=LOCAL_OWNER,
        shared=False,
        kind=MemoryKind.FACT,
        source=MemorySource.MANUAL,
        text="The seedlings are in bed three.",
        vector=[0.0],
        created_at="t",
        updated_at="t",
    )


def _use(model: _Model, *, sources: int) -> Services:
    """Serve *model* and *sources* search hits to the turn."""
    services = make_mock_services()
    services.provider.chat.side_effect = model.chat
    services.provider.count_chat_text_tokens.side_effect = model.count
    services.store.search.return_value = [_source(n) for n in range(sources)]
    services.store.search_memories.return_value = [_memory()]
    set_services(services)
    return services


@pytest.fixture(autouse=True)
def every_step(monkeypatch) -> Iterator[None]:
    """Turn on each step that asks a model; a test turns off what it does not want."""
    settings = {
        "chat_mode": "search",
        "intent_routing": True,
        "temporal_filtering": True,
        "history_rewrite": True,
        "query_expansion_count": 2,
        "hyde": True,
        "reranker_model": "org/reranker",
        "memory_enabled": True,
        "memory_auto_extract": False,
        "chat_compaction": False,
        "chat_n_ctx_target": _WINDOW,
    }
    for name, value in settings.items():
        monkeypatch.setattr(cfg, name, value)
    yield
    set_services(None)


_PLAIN = {"_condense_question", "_candidates", "_search_typed_arm", "_finalize_context", "chat"}
_CASES = {
    "plain": ({}, _QUESTION, _HISTORY, _Model, 4, _PLAIN),
    "vector prefix": ({}, f"vec: {_QUESTION}", None, _Model, 4, {"_search_structured"}),
    "passage prefix": ({}, f"hyde: {_QUESTION}", None, _Model, 4, {"_hyde_search"}),
    "scope prefix": ({}, f"raw: {_QUESTION}", None, _Model, 4, {"_search_structured"}),
    "prefix in a follow-up": (
        {},
        f"vec: {_QUESTION}",
        _HISTORY,
        _Model,
        4,
        {"_search_typed_arm", "_search_structured"},
    ),
    "memories only": ({}, _QUESTION, _HISTORY, _Model, 0, {"_memory_sources", "direct_messages"}),
    "too long by the count": (
        {},
        _QUESTION,
        None,
        lambda: _Model(tokens=100 * _WINDOW),
        4,
        {"_fit_measured", "_search_kept_count", "_measure", "count"},
    ),
    "no search": ({"chat_mode": "chat"}, _QUESTION, _HISTORY, _Model, 4, {"direct_messages"}),
}


@pytest.mark.parametrize("surface", ["ask_raw", "ask_stream"])
@pytest.mark.parametrize("case", _CASES)
def test_each_step_of_an_answer_gets_the_stop_of_its_turn(
    surface: str, case: str, monkeypatch
) -> None:
    settings, question, history, model, sources, expected = _CASES[case]
    for name, value in settings.items():
        monkeypatch.setattr(cfg, name, value)
    searcher = _use(model(), sources=sources).searcher
    steps, stop = _Steps(), threading.Event()
    with steps.recorded():
        answer = getattr(searcher, surface)(question, history=history, cancel=stop)
        if surface == "ask_stream":
            list(answer)
    assert steps.without(stop) == []
    assert expected <= steps.names()


def test_a_retry_with_fewer_sources_gets_the_stop_of_its_turn() -> None:
    model = _Model()
    model.overflows["answer"] = 1
    searcher = _use(model, sources=4).searcher
    steps, stop = _Steps(), threading.Event()
    with steps.recorded():
        searcher.ask_raw(_QUESTION, cancel=stop)
    assert steps.without(stop) == []
    assert [name for name, _cancel in steps.calls].count("_finalize_context") == 2


def test_a_context_built_without_an_intent_gets_its_stop(monkeypatch) -> None:
    """Several sources are left after the refits, so the search over their count measures too."""
    window = 8 * _WINDOW
    monkeypatch.setattr(cfg, "chat_n_ctx_target", window)
    monkeypatch.setattr(cfg, "max_context_sources", 12)
    searcher = _use(_Model(tokens=window), sources=12).searcher
    steps, stop = _Steps(), threading.Event()
    with steps.recorded():
        searcher.build_rag_context(_QUESTION, top_k=12, cancel=stop)
    assert steps.without(stop) == []
    names = [name for name, _cancel in steps.calls]
    assert {"begin_intent", "_search_kept_count"} <= set(names)
    # Three measurements refit the prompt; the later ones search the count.
    assert names.count("_measure") > 3


def test_an_empty_library_with_memories_gets_the_stop_of_its_turn(monkeypatch) -> None:
    searcher = _use(_Model(), sources=0).searcher
    monkeypatch.setattr(type(searcher), "library_empty", lambda _self: True)
    steps, stop = _Steps(), threading.Event()
    with steps.recorded():
        searcher.ask_raw(_QUESTION, cancel=stop)
    assert steps.without(stop) == []
    assert {"pre_retrieval_answer", "_memory_facts"} <= steps.names()


def test_each_call_of_a_summary_gets_its_stop() -> None:
    """The first batch overflows and splits, and the merged notes need a call of their own."""
    model = _Model(text="The beds have tomatoes. " * 400)
    model.overflows["internal"] = 1
    searcher = _use(model, sources=0).searcher
    steps, stop = _Steps(), threading.Event()
    with steps.recorded():
        searcher.summarize_history(_HISTORY, cancel=stop)
    assert steps.without(stop) == []
    # The batch, its two halves, and the merged notes.
    assert [name for name, _cancel in steps.calls].count("_summarize_batch") >= 4


async def _no_events(_req: object) -> AsyncIterator[object]:
    for event in ():
        yield event


async def _drained(frames: AsyncIterator[str]) -> None:
    async for _frame in frames:
        pass


def _ask(stop: CancelSignal) -> Any:
    return rag.ask(_QUESTION, cancel=stop)


def _ask_stream(_stop: CancelSignal) -> Any:
    return _drained(rag.ask_stream(_QUESTION))


def _chat(stop: CancelSignal) -> Any:
    return rag.chat(_QUESTION, _HISTORY, cancel=stop)


def _chat_stream(_stop: CancelSignal) -> Any:
    return _drained(rag.chat_stream(_QUESTION, _HISTORY))


_FOLD = {"chat_compaction": True}
_CHAT_ONLY = {"chat_mode": "chat"}


@pytest.mark.parametrize(
    ("turn", "settings", "expected"),
    [
        pytest.param(_ask, {}, {"build_rag_context"}, id="ask"),
        pytest.param(_ask_stream, {}, {"build_rag_context", "_run_llm_stream"}, id="ask-stream"),
        pytest.param(_ask_stream, _CHAT_ONLY, {"direct_messages"}, id="ask-stream-no-search"),
        pytest.param(_chat, {}, {"build_rag_context", "_history_share"}, id="chat"),
        pytest.param(_chat, _CHAT_ONLY, {"direct_messages"}, id="chat-no-search"),
        pytest.param(_chat, _FOLD, {"summarize_history"}, id="chat-fold"),
        pytest.param(_chat_stream, {}, {"build_rag_context"}, id="chat-stream"),
        pytest.param(_chat_stream, _CHAT_ONLY, {"direct_messages"}, id="chat-stream-no-search"),
        pytest.param(_chat_stream, _FOLD, {"summarize_history"}, id="chat-stream-fold"),
    ],
)
async def test_each_step_of_a_route_gets_the_stop_of_its_turn(
    turn: Callable[[CancelSignal], Any],
    settings: dict[str, object],
    expected: set[str],
    monkeypatch,
) -> None:
    for name, value in settings.items():
        monkeypatch.setattr(cfg, name, value)
    monkeypatch.setattr(rag, "dispatch_chat", lambda _req, cancel: SimpleNamespace(content=[]))
    monkeypatch.setattr(rag, "_chat_events", _no_events)
    _use(_Model(tokens=_WINDOW), sources=4)
    steps, stop = _Steps(), threading.Event()
    with steps.recorded():
        await turn(stop)
    if turn in (_ask, _chat):
        assert steps.without(stop) == []
    # A streamed route makes the stop itself.
    assert [name for name, cancel in steps.calls if cancel is None] == []
    assert expected <= steps.names()


async def test_a_failed_fold_keeps_the_stop_of_its_turn(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "chat_compaction", True)
    monkeypatch.setattr(rag, "_chat_events", _no_events)
    services = _use(_Model(tokens=_WINDOW), sources=4)

    def broken(*_args: object, cancel: CancelSignal | None = None, **_kwargs: object) -> None:
        raise RuntimeError("the fold failed")

    monkeypatch.setattr(type(services.searcher), "summarize_history", broken)
    steps = _Steps()
    with steps.recorded():
        await _chat_stream(threading.Event())
    assert [name for name, cancel in steps.calls if cancel is None] == []
    assert {"broken", "_history_share"} <= steps.names()
