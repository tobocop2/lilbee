"""One intent call serves a whole request, whichever entry point carries it."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from lilbee.app.services import get_services, set_services
from lilbee.core.config import cfg
from lilbee.core.llm_json import json_reply_format
from lilbee.data.store.types import ChunkType
from lilbee.retrieval.query.intent import (
    INTENT_CLASSIFY_DATE_MAX_TOKENS,
    INTENT_CLASSIFY_MAX_TOKENS,
    QueryIntent,
    RequestIntent,
    intent_prompt,
)
from lilbee.server.handlers import rag as rag_handlers
from tests.test_query import _make_result, _text_result

QUESTION = "what changed last week?"
NOW = datetime(2026, 3, 22, 15, 30, tzinfo=UTC)
TODAY_LINE = "Today is 2026-03-22 (Sunday)."
RANGE_REPLY = json.dumps({"kind": "topical", "start": "2026-03-09", "end": "2026-03-15"})
HISTORY = [{"role": "user", "content": "earlier"}]
ENTRY_POINTS = {
    "ask_raw": lambda searcher: searcher.ask_raw(QUESTION),
    "ask_stream": lambda searcher: list(searcher.ask_stream(QUESTION)),
    "route_direct_answer": lambda searcher: searcher.route_direct_answer(QUESTION),
    "build_rag_context": lambda searcher: searcher.build_rag_context(QUESTION),
    "chat handler": lambda searcher: rag_handlers._prepare_chat_turn(
        searcher, QUESTION, [], "", None, None, None
    ),
    "stream handler": lambda searcher: rag_handlers._resolve_stream_context(
        searcher, QUESTION, None, None, None, retrieval_off=False
    ),
}


@pytest.fixture(autouse=True)
def _filter_and_routing_on(monkeypatch, frozen_clock, process_zone):
    """Both consumers of the classification run: the route and the date filter."""
    monkeypatch.setattr(cfg, "temporal_filtering", True)
    monkeypatch.setattr(cfg, "intent_routing", True)
    monkeypatch.setattr(cfg, "concept_graph", False)
    monkeypatch.setattr(cfg, "chat_mode", "search")
    process_zone("UTC0")
    frozen_clock(NOW)


@pytest.fixture
def svc():
    """A real searcher over a provider that tells classification calls from answers."""
    from tests.conftest import make_mock_services

    services = make_mock_services()
    classified: list[str] = []
    budgets: list[int] = []
    sent: list[tuple[list[dict[str, str]], dict[str, Any]]] = []

    def chat(messages, **kwargs):
        content = messages[0]["content"]
        if "Classify this question for a document-search engine" in content:
            classified.append(content)
            budgets.append(kwargs["options"]["num_predict"])
            sent.append((messages, kwargs["options"]))
            return _text_result(RANGE_REPLY)
        return iter(["answer"]) if kwargs.get("stream") else _text_result("answer")

    services.provider.chat.side_effect = chat
    services.store.search.return_value = [_make_result(source="in.md")]
    services.store.dates_of.return_value = {"in.md": ("2026-03-12", "")}
    set_services(services)
    yield SimpleNamespace(
        classified=classified, budgets=budgets, sent=sent, provider=services.provider
    )
    set_services(None)


@pytest.fixture
def rewritten(svc, monkeypatch):
    """The searcher, set to condense every question with history, so the typed arm runs."""
    searcher = get_services().searcher
    monkeypatch.setattr(cfg, "history_rewrite", True)
    monkeypatch.setattr(searcher, "_condense_question", lambda q, h, cancel: "condensed question")
    return searcher


def _spy(monkeypatch, target: object, name: str) -> list[tuple[tuple, dict]]:
    """Record each call to *target*.*name* and pass it through unchanged."""
    calls: list[tuple[tuple, dict]] = []
    real = getattr(target, name)

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(target, name, record)
    return calls


class TestOneCallPerRequest:
    def test_ask_raw_asks_once_for_the_route_and_the_filter(self, svc):
        get_services().searcher.ask_raw(QUESTION)
        assert len(svc.classified) == 1

    def test_ask_stream_asks_once_for_the_route_and_the_filter(self, svc):
        list(get_services().searcher.ask_stream(QUESTION))
        assert len(svc.classified) == 1

    def test_the_chat_handler_asks_once_for_the_route_and_the_filter(self, svc):
        turn = rag_handlers._prepare_chat_turn(
            get_services().searcher, QUESTION, [], "", None, None, None
        )
        assert turn.sources
        assert len(svc.classified) == 1

    def test_the_stream_handler_asks_once_for_the_route_and_the_filter(self, svc):
        resolution = rag_handlers._resolve_stream_context(
            get_services().searcher, QUESTION, None, None, None, retrieval_off=False
        )
        assert resolution.messages
        assert len(svc.classified) == 1

    def test_a_context_build_with_no_passed_classification_asks_once_itself(self, svc):
        get_services().searcher.build_rag_context(QUESTION)
        assert len(svc.classified) == 1

    def test_a_rewritten_question_asks_once_more_for_its_own_route(self, svc, rewritten):
        """The typed arm and the condensed search share the question's call for the date
        filter. The rewrite names the document, so it is classified once itself, first."""
        rewritten.build_rag_context(QUESTION, history=HISTORY)
        assert svc.classified == [
            intent_prompt("condensed question", NOW, []),
            intent_prompt(QUESTION, NOW, []),
        ]

    def test_the_context_build_reuses_the_classification_it_is_given(self, svc):
        searcher = get_services().searcher
        intent = searcher.begin_intent(QUESTION)
        searcher.pre_retrieval_answer(QUESTION, intent)
        searcher.build_rag_context(QUESTION, intent=intent)
        assert len(svc.classified) == 1

    def test_with_the_filter_off_routing_alone_asks_once(self, svc, monkeypatch):
        monkeypatch.setattr(cfg, "temporal_filtering", False)
        get_services().searcher.ask_raw(QUESTION)
        assert len(svc.classified) == 1

    def test_with_routing_and_the_filter_off_no_call_is_made(self, svc, monkeypatch):
        monkeypatch.setattr(cfg, "temporal_filtering", False)
        monkeypatch.setattr(cfg, "intent_routing", False)
        get_services().searcher.ask_raw(QUESTION)
        assert not svc.classified

    def test_a_bare_search_asks_once_for_the_known_item_route(self, svc):
        get_services().searcher.search(QUESTION)
        assert len(svc.classified) == 1

    def test_a_second_request_for_the_same_question_asks_again(self, svc):
        searcher = get_services().searcher
        searcher.ask_raw(QUESTION)
        searcher.ask_raw(QUESTION)
        assert len(svc.classified) == 2


class TestTokenBudgetSentToTheProvider:
    """A dated reply cut short loses its end date and applies no filter, so the budget is pinned."""

    def test_the_filter_on_sends_the_dated_budget(self, svc):
        get_services().searcher.build_rag_context(QUESTION)
        assert svc.budgets == [INTENT_CLASSIFY_DATE_MAX_TOKENS]

    def test_the_filter_off_sends_the_plain_budget(self, svc, monkeypatch):
        monkeypatch.setattr(cfg, "temporal_filtering", False)
        get_services().searcher.route_direct_answer(QUESTION)
        assert svc.budgets == [INTENT_CLASSIFY_MAX_TOKENS]
        assert INTENT_CLASSIFY_MAX_TOKENS == 96


class TestTheIntentCallTheProviderReceives:
    def test_the_dated_call_sends_one_user_message_and_asks_for_json(self, svc):
        get_services().searcher.build_rag_context(QUESTION)
        [([message], options)] = svc.sent
        assert message == {"role": "user", "content": intent_prompt(QUESTION, NOW, [])}
        assert TODAY_LINE in message["content"]
        assert options["response_format"] == json_reply_format()

    def test_the_plain_call_sends_one_user_message_and_asks_for_json(self, svc, monkeypatch):
        monkeypatch.setattr(cfg, "temporal_filtering", False)
        get_services().searcher.route_direct_answer(QUESTION)
        [(messages, options)] = svc.sent
        assert messages == [{"role": "user", "content": intent_prompt(QUESTION, None, [])}]
        assert options["response_format"] == json_reply_format()

    @pytest.mark.parametrize("entry", ENTRY_POINTS.values(), ids=ENTRY_POINTS.keys())
    def test_every_entry_point_classifies_the_question_it_was_asked(self, svc, entry):
        entry(get_services().searcher)
        assert svc.classified == [intent_prompt(QUESTION, NOW, [])]


class TestAPassedClassificationIsNotAskedAgain:
    """The route reads the classification first, so a filter that dropped it asks twice."""

    def test_a_structured_question_asks_once(self, svc):
        question = f"vec: {QUESTION}"
        get_services().searcher.ask_raw(question)
        assert svc.classified == [intent_prompt(question, NOW, [])]

    def test_a_structured_question_on_the_typed_arm_asks_once_per_question(self, svc, rewritten):
        question = f"vec: {QUESTION}"
        rewritten.ask_raw(question, history=HISTORY)
        assert svc.classified == [
            intent_prompt(question, NOW, []),
            intent_prompt("condensed question", NOW, []),
        ]


class TestTheContextBuildReceivesTheCallersArguments:
    @pytest.mark.parametrize(
        "entry",
        [
            lambda searcher: searcher.ask_raw(
                QUESTION, top_k=7, history=HISTORY, chunk_type=ChunkType.RAW
            ),
            lambda searcher: list(
                searcher.ask_stream(QUESTION, top_k=7, history=HISTORY, chunk_type=ChunkType.RAW)
            ),
        ],
        ids=["ask_raw", "ask_stream"],
    )
    def test_the_searcher_passes_top_k_history_and_scope(self, svc, monkeypatch, entry):
        searcher = get_services().searcher
        calls = _spy(monkeypatch, searcher, "build_rag_context")
        entry(searcher)
        [(args, kwargs)] = calls
        assert args == (QUESTION,)
        assert kwargs["top_k"] == 7
        assert kwargs["history"] is HISTORY
        assert kwargs["chunk_type"] is ChunkType.RAW
        assert isinstance(kwargs["intent"], RequestIntent)

    @pytest.mark.parametrize(("top_k", "expected"), [(5, 5), (None, 0)])
    def test_the_stream_handler_passes_top_k_history_and_scope(
        self, svc, monkeypatch, top_k, expected
    ):
        searcher = get_services().searcher
        calls = _spy(monkeypatch, searcher, "build_rag_context")
        rag_handlers._resolve_stream_context(
            searcher, QUESTION, HISTORY, top_k, ChunkType.RAW, retrieval_off=False
        )
        [(args, kwargs)] = calls
        assert args == (QUESTION,)
        assert kwargs["top_k"] == expected
        assert kwargs["history"] is HISTORY
        assert kwargs["chunk_type"] is ChunkType.RAW
        assert isinstance(kwargs["intent"], RequestIntent)


class TestTheTypedArmReceivesTheRetrievalDepth:
    def test_the_typed_arm_gets_the_depth_and_the_same_classification(self, rewritten, monkeypatch):
        monkeypatch.setattr(cfg, "reranker_model", "")
        calls = _spy(monkeypatch, rewritten, "_search_typed_arm")
        intent = rewritten.begin_intent(QUESTION)
        rewritten.build_rag_context(QUESTION, top_k=7, history=HISTORY, intent=intent)
        [((typed_question, depth, scope, passed_intent, cancel), kwargs)] = calls
        assert (typed_question, depth, scope) == (QUESTION, 7, None)
        assert passed_intent is intent
        assert cancel is None
        assert kwargs == {}


class TestRequestIntent:
    def test_the_classifier_runs_on_first_use_only(self):
        calls: list[int] = []

        def classify():
            calls.append(1)
            return QueryIntent()

        intent = RequestIntent(classify)
        assert not calls
        assert intent.get() is intent.get()
        assert len(calls) == 1

    def test_one_request_never_hands_its_classification_to_another(self, svc):
        searcher = get_services().searcher
        first = searcher.begin_intent(QUESTION)
        second = searcher.begin_intent(QUESTION)
        first.get()
        second.get()
        assert len(svc.classified) == 2
