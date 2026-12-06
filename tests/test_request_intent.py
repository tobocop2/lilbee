"""One intent call serves a whole request, whichever entry point carries it."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from lilbee.app.services import get_services, set_services
from lilbee.core.config import cfg
from lilbee.retrieval.query.intent import (
    INTENT_CLASSIFY_DATE_MAX_TOKENS,
    INTENT_CLASSIFY_MAX_TOKENS,
    QueryIntent,
    RequestIntent,
)
from lilbee.server.handlers import rag as rag_handlers
from tests.test_query import _make_result, _text_result

QUESTION = "what changed last week?"
RANGE_REPLY = json.dumps({"kind": "topical", "start": "2026-03-09", "end": "2026-03-15"})


@pytest.fixture(autouse=True)
def _filter_and_routing_on(monkeypatch, frozen_clock, process_zone):
    """Both consumers of the classification run: the route and the date filter."""
    monkeypatch.setattr(cfg, "temporal_filtering", True)
    monkeypatch.setattr(cfg, "intent_llm", True)
    monkeypatch.setattr(cfg, "intent_routing", True)
    monkeypatch.setattr(cfg, "concept_graph", False)
    monkeypatch.setattr(cfg, "chat_mode", "search")
    process_zone("UTC0")
    frozen_clock(datetime(2026, 3, 22, 15, 30, tzinfo=UTC))


@pytest.fixture
def svc():
    """A real searcher over a provider that tells classification calls from answers."""
    from tests.conftest import make_mock_services

    services = make_mock_services()
    classified: list[str] = []
    budgets: list[int] = []

    def chat(messages, **kwargs):
        content = messages[0]["content"]
        if "Classify this question for a document-search engine" in content:
            classified.append(content)
            budgets.append(kwargs["options"]["num_predict"])
            return _text_result(RANGE_REPLY)
        return iter(["answer"]) if kwargs.get("stream") else _text_result("answer")

    services.provider.chat.side_effect = chat
    services.store.search.return_value = [_make_result(source="in.md")]
    services.store.dates_of.return_value = {"in.md": ("2026-03-12", "")}
    set_services(services)
    yield SimpleNamespace(classified=classified, budgets=budgets, provider=services.provider)
    set_services(None)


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

    def test_a_rewritten_question_still_asks_once(self, svc, monkeypatch):
        """The typed arm and the condensed search both filter, and share the one call."""
        searcher = get_services().searcher
        monkeypatch.setattr(cfg, "history_rewrite", True)
        monkeypatch.setattr(
            "lilbee.retrieval.query.searcher.refers_to_history", lambda question: True
        )
        monkeypatch.setattr(searcher, "_condense_question", lambda q, h: "condensed question")
        searcher.build_rag_context(QUESTION, history=[{"role": "user", "content": "earlier"}])
        assert len(svc.classified) == 1

    def test_the_context_build_reuses_the_classification_it_is_given(self, svc):
        searcher = get_services().searcher
        intent = searcher.begin_intent(QUESTION)
        searcher.pre_retrieval_answer(QUESTION, intent)
        searcher.build_rag_context(QUESTION, intent=intent)
        assert len(svc.classified) == 1

    def test_with_intent_llm_off_the_filter_alone_adds_one_call(self, svc, monkeypatch):
        """Main makes no model call here; the filter adds the one and routing adds none."""
        monkeypatch.setattr(cfg, "intent_llm", False)
        get_services().searcher.ask_raw(QUESTION)
        assert len(svc.classified) == 1

    def test_with_the_filter_off_and_intent_llm_off_no_call_is_made(self, svc, monkeypatch):
        monkeypatch.setattr(cfg, "intent_llm", False)
        monkeypatch.setattr(cfg, "temporal_filtering", False)
        get_services().searcher.ask_raw(QUESTION)
        assert not svc.classified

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
