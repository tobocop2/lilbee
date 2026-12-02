"""Each variant search carries its own query vector and its own text."""

from unittest.mock import MagicMock

from lilbee.core.config import cfg
from lilbee.retrieval.query.searcher import Searcher

QUESTION_VEC = [1.0, 0.0, 0.0]
LLM_VECS = {"alpha": [0.0, 1.0, 0.0], "beta": [0.0, 0.0, 1.0]}
CONCEPT_VEC = [0.5, 0.5, 0.0]


def _searcher(*, concepts: bool = False):
    """A searcher whose chat model proposes two variants, with guardrails off."""
    config = cfg.model_copy(
        update={
            "query_expansion_count": 2,
            "expansion_short_query_tokens": 0,
            "expansion_guardrails": False,
            "concept_graph": concepts,
        }
    )
    store = MagicMock()
    store.search.return_value = []
    embedder = MagicMock()
    embedder.embed_query_batch.side_effect = lambda texts: [
        LLM_VECS.get(text, CONCEPT_VEC) for text in texts
    ]
    graph = MagicMock()
    graph.get_graph.return_value = {"cluster": ["gamma"]}
    graph.expand_query.return_value = ["gamma"]
    searcher = Searcher(config, MagicMock(), store, embedder, MagicMock(), graph)
    searcher._llm_expand = MagicMock(return_value=["alpha", "beta"])
    return searcher, store


def _variant_searches(store):
    # The variant searches run at the same time, so their call order is not fixed.
    calls = [(call.args[0], call.kwargs["query_text"]) for call in store.search.call_args_list]
    return sorted(calls, key=lambda call: call[1])


def test_each_chat_model_variant_searches_with_its_own_vector():
    searcher, store = _searcher()

    searcher._search_widened(list, "question", QUESTION_VEC, 5, None, [])

    assert _variant_searches(store) == [
        (LLM_VECS["alpha"], "alpha"),
        (LLM_VECS["beta"], "beta"),
    ]


def test_a_concept_variant_searches_with_its_own_vector():
    searcher, store = _searcher(concepts=True)

    searcher._search_widened(list, "question", QUESTION_VEC, 5, None, [])

    assert _variant_searches(store) == [
        (LLM_VECS["alpha"], "alpha"),
        (LLM_VECS["beta"], "beta"),
        (CONCEPT_VEC, "gamma"),
    ]
