"""Tests for cross-encoder reranking (provider-backed, mocked)."""

from contextlib import contextmanager
from unittest import mock

import pytest

from lilbee.app.services import set_services
from lilbee.core.config import cfg
from lilbee.core.health_warnings import WarningCode
from lilbee.data.store import SearchChunk
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.retrieval import rerank_failure as rerank_failure_module
from lilbee.retrieval.query.searcher import Searcher
from lilbee.retrieval.rerank_failure import RerankScoreError, rerank_failure
from lilbee.retrieval.reranker import _BLEND_SCHEDULE, Reranker

_RERANKER_MODEL = "gpustack/bge-reranker-v2-m3-GGUF/bge-Q4_K_M.gguf"


@pytest.fixture(autouse=True)
def _reset():
    """Snapshot + restore reranker config between tests."""
    snapshot = {
        "reranker_model": cfg.reranker_model,
        "rerank_candidates": cfg.rerank_candidates,
        "rerank_blend": cfg.rerank_blend,
        "rerank_min_score": cfg.rerank_min_score,
    }
    yield
    for key, value in snapshot.items():
        setattr(cfg, key, value)


@pytest.fixture()
def reranker():
    """Create a fresh Reranker instance for each test."""
    return Reranker(cfg)


def _chunk(
    source: str, chunk: str, distance: float = 0.5, relevance: float | None = None
) -> SearchChunk:
    """Store-contract row: ``relevance`` is the canonical fusion score
    (defaulting to the distance-derived similarity, like the store)."""
    score = relevance if relevance is not None else max(0.0, min(1.0, 1.0 - distance))
    return SearchChunk(
        source=source,
        content_type="text",
        page_start=0,
        page_end=0,
        line_start=0,
        line_end=0,
        chunk=chunk,
        chunk_index=0,
        vector=[0.1],
        distance=distance,
        score=score,
    )


@contextmanager
def _patch_provider(rerank_fn):
    """Set the services singleton so its provider's rerank routes to *rerank_fn*."""
    provider = mock.MagicMock()
    provider.rerank.side_effect = rerank_fn
    services = mock.MagicMock(provider=provider)
    set_services(services)
    yield services


class TestPureOrderRerank:
    def test_blend_off_applies_pure_cross_encoder_order(self, reranker):
        """With rerank_blend off, ordering follows the reranker scores alone;
        a strong fusion hit at the top no longer resists demotion."""
        cfg.reranker_model = _RERANKER_MODEL
        cfg.rerank_blend = False
        results = [
            _chunk("fusion_top.md", "strong hybrid hit", distance=0.05),
            _chunk("mid.md", "middling", distance=0.5),
            _chunk("reranker_pick.md", "cross-encoder favourite", distance=0.9),
        ]
        with _patch_provider(lambda q, docs: [0.1, 0.5, 0.9]):
            reranked = reranker.rerank("query", results)
        assert [r.source for r in reranked] == ["reranker_pick.md", "mid.md", "fusion_top.md"]
        # rerank_score carries the normalized reranker score, unblended.
        assert reranked[0].rerank_score == pytest.approx(1.0)
        assert reranked[-1].rerank_score == pytest.approx(0.0)

    def test_blend_on_keeps_position_aware_default(self, reranker):
        """Default behavior unchanged: the top fusion hit resists demotion."""
        cfg.reranker_model = _RERANKER_MODEL
        cfg.rerank_blend = True
        results = [
            _chunk("fusion_top.md", "strong hybrid hit", distance=0.05),
            _chunk("mid.md", "middling", distance=0.5),
            _chunk("reranker_pick.md", "cross-encoder favourite", distance=0.9),
        ]
        with _patch_provider(lambda q, docs: [0.1, 0.5, 0.9]):
            reranked = reranker.rerank("query", results)
        assert reranked[0].source == "fusion_top.md"


class TestRerank:
    def test_returns_unchanged_when_no_model(self, reranker):
        cfg.reranker_model = ""
        results = [_chunk("a.md", "text")]
        assert reranker.rerank("query", results) == results

    def test_reranks_with_provider_scores(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        results = [
            _chunk("a.md", "chunk A", relevance=0.3),
            _chunk("b.md", "chunk B", relevance=0.8),
            _chunk("c.md", "chunk C", relevance=0.5),
        ]
        # Fusion is min-max normalized across the set ([0.3,0.8,0.5] -> [0,1,0.4])
        # then blended 0.7/0.3 with the normalized reranker scores at the top slots.
        with _patch_provider(lambda query, cands: [0.9, 0.1, 0.5]):
            reranked = reranker.rerank("test query", results)
        assert [c.chunk for c in reranked] == ["chunk B", "chunk C", "chunk A"]

    def test_strong_fusion_hit_resists_reranker_demotion(self, reranker):
        """A hybrid hit that clearly leads the fusion field keeps the top slot even
        when the cross-encoder favours a weaker chunk. Realistic RRF magnitudes
        (~0.03) once made fusion negligible in the blend; normalization restores it."""
        cfg.reranker_model = _RERANKER_MODEL
        results = [
            _chunk("a.md", "exact match", relevance=0.033),
            _chunk("b.md", "reranker favorite", relevance=0.005),
            _chunk("c.md", "mid", relevance=0.004),
        ]
        with _patch_provider(lambda query, cands: [0.0, 1.0, 0.5]):
            reranked = reranker.rerank("test", results)
        assert reranked[0].chunk == "exact match"

    def test_mixed_pool_does_not_demote_strong_hybrid_top(self, reranker):
        """Hybrid and HyDE rows share the canonical score scale, and the
        position-aware blend still protects a leading hybrid hit from a
        cross-encoder that favours a down-weighted HyDE row."""
        cfg.reranker_model = _RERANKER_MODEL
        results = [
            _chunk("hybrid_top.md", "exact match", relevance=0.5),
            _chunk("hybrid_low.md", "weaker hybrid", relevance=0.4),
            _chunk("hyde.md", "hyde recall", distance=0.4, relevance=0.42),
        ]
        # The cross-encoder favours the HyDE chunk; the hybrid top must still win.
        with _patch_provider(lambda query, cands: [0.5, 0.5, 0.9]):
            reranked = reranker.rerank("test", results)
        assert reranked[0].chunk == "exact match"

    def test_perfect_vector_match_not_penalized(self, reranker):
        """A vector-only chunk with distance 0.0 is the strongest possible hit; it
        must read as a full fusion signal, not the falsy-``or`` 0.5 default."""
        cfg.reranker_model = _RERANKER_MODEL
        results = [
            _chunk("near.md", "near match", distance=0.4, relevance=None),
            _chunk("perfect.md", "perfect match", distance=0.0, relevance=None),
        ]
        with _patch_provider(lambda query, cands: [0.5, 0.5]):
            reranked = reranker.rerank("test", results)
        assert reranked[0].chunk == "perfect match"

    def test_handles_remainder(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        cfg.rerank_candidates = 2
        results = [
            _chunk("a.md", "chunk A"),
            _chunk("b.md", "chunk B"),
            _chunk("c.md", "chunk C"),
        ]
        with _patch_provider(lambda query, cands: [0.5, 0.8]):
            reranked = reranker.rerank("test", results, candidates=2)
        assert len(reranked) == 3
        assert reranked[-1].chunk == "chunk C"

    def test_empty_results(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        assert reranker.rerank("query", []) == []

    def test_equal_scores(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        results = [_chunk("a.md", "A"), _chunk("b.md", "B")]
        with _patch_provider(lambda query, cands: [0.5, 0.5]):
            reranked = reranker.rerank("test", results)
        assert len(reranked) == 2
        chunks = {r.chunk for r in reranked}
        assert chunks == {"A", "B"}

    def test_provider_error_propagates(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL

        def explode(query: str, cands: list[str]) -> list[float]:
            raise RuntimeError("backend down")

        with _patch_provider(explode), pytest.raises(RuntimeError, match="backend down"):
            reranker.rerank("test", [_chunk("a.md", "A"), _chunk("b.md", "B")])

    @pytest.mark.parametrize("returned", [[0.9], [0.9, 0.5, 0.1], []])
    def test_score_count_mismatch_raises(self, reranker, returned):
        """Scores that cannot be paired with the candidates are a failed pass."""
        cfg.reranker_model = _RERANKER_MODEL
        results = [_chunk("a.md", "A"), _chunk("b.md", "B")]
        with (
            _patch_provider(lambda query, cands: returned),
            pytest.raises(ValueError, match=f"{len(returned)} scores for 2 candidates"),
        ):
            reranker.rerank("test", results)

    def test_none_scores_raise_a_score_error_not_a_type_error(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        results = [_chunk("a.md", "A"), _chunk("b.md", "B")]
        with (
            _patch_provider(lambda query, cands: None),
            pytest.raises(RerankScoreError, match="no scores for 2 candidates"),
        ):
            reranker.rerank("test", results)

    def test_score_count_mismatch_raises_without_blending(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        cfg.rerank_blend = False
        results = [_chunk("a.md", "A"), _chunk("b.md", "B")]
        with (
            _patch_provider(lambda query, cands: [0.9]),
            pytest.raises(ValueError, match="1 scores for 2 candidates"),
        ):
            reranker.rerank("test", results)

    def test_stamps_rerank_score_on_candidates_only(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        results = [
            _chunk("a.md", "chunk A"),
            _chunk("b.md", "chunk B"),
            _chunk("c.md", "chunk C"),
        ]
        with _patch_provider(lambda query, cands: [0.9, 0.1]):
            reranked = reranker.rerank("test", results, candidates=2)
        scored = [r.chunk for r in reranked if r.rerank_score is not None]
        unscored = [r.chunk for r in reranked if r.rerank_score is None]
        assert sorted(scored) == ["chunk A", "chunk B"]
        assert unscored == ["chunk C"]
        assert all(r.rerank_score is None for r in results)  # inputs stay untouched

    def test_protected_top_keeps_real_blended_score(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        results = [
            _chunk("a.md", "exact match", relevance=0.033),
            _chunk("b.md", "reranker favorite", relevance=0.005),
            _chunk("c.md", "mid", relevance=0.004),
        ]
        with _patch_provider(lambda query, cands: [0.0, 1.0, 0.5]):
            reranked = reranker.rerank("test", results)
        assert reranked[0].chunk == "exact match"
        assert len(reranked) == 3  # no duplication
        # Every stamped score is a real blended value in [0, 1], no sentinel.
        assert all(r.rerank_score is not None and r.rerank_score <= 1.0 for r in reranked)

    def test_sends_chunk_text_to_provider(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        results = [_chunk("a.md", "alpha"), _chunk("b.md", "beta")]
        captured: dict[str, list[str] | str] = {}

        def capture(query: str, cands: list[str]) -> list[float]:
            captured["query"] = query
            captured["cands"] = list(cands)
            return [0.1, 0.2]

        with _patch_provider(capture):
            reranker.rerank("q", results)
        assert captured["query"] == "q"
        assert captured["cands"] == ["alpha", "beta"]


class TestSearchAppliesReranker:
    """search() reranks whenever a reranker is loaded, so every surface (HTTP,
    MCP, CLI, ask) gets reranked order, and retrieves the reranker's candidate
    depth. Without a reranker configured, search() neither bumps depth nor reranks.
    """

    def _searcher(self, reranker):
        store = mock.MagicMock()
        store.search.return_value = [_chunk("a.md", "A"), _chunk("b.md", "B")]
        embedder = mock.MagicMock()
        embedder.embed_query.return_value = [0.1]
        searcher = Searcher(cfg, mock.MagicMock(), store, embedder, reranker, mock.MagicMock())
        return searcher, store

    def _isolate(self, monkeypatch, searcher):
        monkeypatch.setattr(cfg, "intent_routing", False)
        monkeypatch.setattr(searcher, "_should_skip_expansion", lambda *a, **k: True)
        monkeypatch.setattr(searcher, "_apply_temporal_filter", lambda r, q, i: r)
        monkeypatch.setattr(searcher, "_apply_concept_boost", lambda r, q, degraded: r)

    @staticmethod
    def _report(searcher, scores):
        with _patch_provider(scores):
            return searcher.search_report("plain multi word query", top_k=5)

    def test_a_failed_rerank_keeps_the_rows_and_reports_a_warning(self, monkeypatch):
        cfg.reranker_model = _RERANKER_MODEL
        searcher, _ = self._searcher(Reranker(cfg))
        self._isolate(monkeypatch, searcher)

        def explode(query: str, cands: list[str]) -> list[float]:
            raise RuntimeError("backend down")

        report = self._report(searcher, explode)
        assert [w.code for w in report.degraded] == [WarningCode.RERANK_FAILED]
        assert [r.chunk for r in report.rows] == ["A", "B"]
        assert all(r.rerank_score is None for r in report.rows)

    def test_a_score_count_mismatch_reports_a_rerank_warning(self, monkeypatch):
        cfg.reranker_model = _RERANKER_MODEL
        searcher, _ = self._searcher(Reranker(cfg))
        self._isolate(monkeypatch, searcher)
        report = self._report(searcher, lambda query, cands: [0.9])
        assert [w.code for w in report.degraded] == [WarningCode.RERANK_FAILED]
        assert [r.chunk for r in report.rows] == ["A", "B"]

    def test_a_reranker_that_returns_none_degrades_to_the_unranked_rows(self, monkeypatch):
        cfg.reranker_model = _RERANKER_MODEL
        searcher, _ = self._searcher(Reranker(cfg))
        self._isolate(monkeypatch, searcher)
        report = self._report(searcher, lambda query, cands: None)
        assert [r.chunk for r in report.rows] == ["A", "B"]
        assert [w.code for w in report.degraded] == [WarningCode.RERANK_FAILED]
        assert "returned no scores for 2 candidates" in report.degraded[0].message

    def test_a_score_count_mismatch_names_both_counts_and_a_remedy(self, monkeypatch):
        cfg.reranker_model = _RERANKER_MODEL
        searcher, _ = self._searcher(Reranker(cfg))
        self._isolate(monkeypatch, searcher)
        report = self._report(searcher, lambda query, cands: [0.9])
        assert "returned 1 scores for 2 candidates" in report.degraded[0].message
        assert "reranker_model" in (report.degraded[0].remedy or "")

    @pytest.mark.parametrize(
        ("error", "cause", "remedy"),
        [
            (
                ProviderError("preset 404 at http://u:pw@host", kind=ProviderErrorKind.NOT_FOUND),
                "model or preset was not found",
                "reranker_model",
            ),
            (
                ProviderError("bad key sk-secret", kind=ProviderErrorKind.AUTH),
                "refused the credentials",
                "API key",
            ),
            (OSError("refused by http://u:pw@host"), "did not answer", "server runs"),
            (RuntimeError("boom http://u:pw@host"), "raised an error", "reranker_model"),
        ],
    )
    def test_the_warning_names_the_kind_of_failure_and_never_the_error_text(
        self, monkeypatch, caplog, error, cause, remedy
    ):
        cfg.reranker_model = _RERANKER_MODEL
        searcher, _ = self._searcher(Reranker(cfg))
        self._isolate(monkeypatch, searcher)

        def explode(query: str, cands: list[str]) -> list[float]:
            raise error

        with caplog.at_level("WARNING"):
            report = self._report(searcher, explode)
        [warning] = report.degraded
        assert cause in warning.message
        assert remedy in (warning.remedy or "")
        assert "u:pw" not in warning.line
        assert "sk-secret" not in warning.line
        assert str(error) in caplog.text

    def test_every_provider_error_kind_has_a_warning_that_names_a_remedy(self):
        for kind in ProviderErrorKind:
            warning = rerank_failure(ProviderError("x", kind=kind))
            assert warning.code is WarningCode.RERANK_FAILED
            assert warning.message.startswith("Reranking failed: results are in retrieval order.")
            assert warning.remedy

    def test_a_missing_engine_says_it_is_not_installed_and_where_to_look(self):
        warning = rerank_failure(ProviderError("x", kind=ProviderErrorKind.ENGINE_MISSING))
        assert warning.message == (
            "Reranking failed: results are in retrieval order. "
            "The reranker engine is not installed."
        )
        assert warning.remedy == "Run lilbee status to see which engine is missing."

    def test_a_starting_reranker_keeps_its_own_text_apart_from_a_missing_engine(self):
        starting = rerank_failure(ProviderError("x", kind=ProviderErrorKind.STARTING))
        missing = rerank_failure(ProviderError("x", kind=ProviderErrorKind.ENGINE_MISSING))
        assert starting.message.endswith("The reranker is still starting.")
        assert starting.remedy == "Search again in a moment."
        assert missing != starting

    def test_the_remedies_of_the_rerank_failure_module_are_distinct(self):
        remedies = [remedy for _, remedy in rerank_failure_module._FAILURE_TEXTS.values()]
        remedies.append(rerank_failure_module._UNKNOWN_TEXT[1])
        assert len(set(remedies)) == len(remedies)

    def test_a_working_rerank_reports_no_warning(self, monkeypatch):
        cfg.reranker_model = _RERANKER_MODEL
        searcher, _ = self._searcher(Reranker(cfg))
        self._isolate(monkeypatch, searcher)
        report = self._report(searcher, lambda query, cands: [0.2, 0.9])
        assert report.degraded == ()
        assert all(r.rerank_score is not None for r in report.rows)

    def test_search_reranks_and_bumps_depth_when_loaded(self, monkeypatch):
        cfg.reranker_model = _RERANKER_MODEL
        cfg.rerank_candidates = 100
        reranker = mock.MagicMock()
        reranker.rerank.side_effect = lambda q, r: r
        searcher, store = self._searcher(reranker)
        self._isolate(monkeypatch, searcher)
        searcher.search("plain multi word query", top_k=5)
        reranker.rerank.assert_called_once()
        assert store.search.call_args.kwargs["top_k"] == 100  # bumped from top_k=5

    def test_search_skips_rerank_without_model(self, monkeypatch):
        cfg.reranker_model = ""
        reranker = mock.MagicMock()
        searcher, store = self._searcher(reranker)
        self._isolate(monkeypatch, searcher)
        searcher.search("plain multi word query", top_k=5)
        reranker.rerank.assert_not_called()
        assert store.search.call_args.kwargs["top_k"] == 5  # not bumped

    def test_mode_prefix_stays_unreranked(self, monkeypatch):
        """A mode: escape (vec:/term:/...) forces a raw strategy and skips rerank."""
        cfg.reranker_model = _RERANKER_MODEL
        reranker = mock.MagicMock()
        searcher, _ = self._searcher(reranker)
        monkeypatch.setattr(searcher, "_search_structured", lambda *a, **k: [_chunk("a.md", "A")])
        monkeypatch.setattr(searcher, "_apply_temporal_filter", lambda r, q, i: r)
        searcher.search("vec:plain query", top_k=5)
        reranker.rerank.assert_not_called()


class TestBlendSchedule:
    def test_schedule_weights_sum_to_one(self):
        for key, (fw, rw) in _BLEND_SCHEDULE.items():
            assert abs(fw + rw - 1.0) < 0.01, f"{key} weights don't sum to 1.0"


class TestRerankerBlendPositions:
    def test_mid_and_bottom_positions(self):
        cfg.reranker_model = _RERANKER_MODEL
        r = Reranker(cfg)
        scores = [0.9 - i * 0.05 for i in range(12)]

        results = [_chunk(f"s{i}.md", f"chunk {i}", relevance=0.5 - i * 0.02) for i in range(12)]
        with _patch_provider(lambda query, cands: scores):
            reranked = r.rerank("test", results, candidates=12)
        assert len(reranked) == 12

    def test_reranker_wins_when_fusion_field_is_flat(self):
        """When the top retrieval hit barely leads the fusion field, the
        cross-encoder is free to promote a different chunk."""
        cfg.reranker_model = _RERANKER_MODEL
        r = Reranker(cfg)
        results = [
            _chunk("a.md", "barely ahead", relevance=0.020),
            _chunk("b.md", "high rerank", relevance=0.019),
            _chunk("c.md", "trailing", relevance=0.001),
        ]
        with _patch_provider(lambda query, cands: [0.0, 1.0, 0.0]):
            reranked = r.rerank("test", results)
        assert reranked[0].chunk == "high rerank"


class TestGoldenOrdering:
    """Empirical gate: controlled scores -> asserted output order.

    Higher rerank score sorts first; all-equal scores preserve input
    order; both-scores-None falls back to the 0.5 fusion default.
    """

    def test_higher_rerank_score_sorts_first(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        results = [
            _chunk("a.md", "least", relevance=0.5),
            _chunk("b.md", "most", relevance=0.5),
            _chunk("c.md", "middle", relevance=0.5),
        ]
        # Equal fusion isolates the reranker signal: 0.2 < 0.6 < 0.95.
        with _patch_provider(lambda query, cands: [0.2, 0.95, 0.6]):
            reranked = reranker.rerank("test", results)
        assert [c.chunk for c in reranked] == ["most", "middle", "least"]

    def test_all_equal_scores_preserve_input_order(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        results = [_chunk(f"{i}.md", f"chunk {i}", relevance=0.5) for i in range(5)]
        with _patch_provider(lambda query, cands: [0.5] * len(cands)):
            reranked = reranker.rerank("test", results)
        # Stable sort on equal blended scores keeps retrieval order intact.
        assert [c.chunk for c in reranked] == [f"chunk {i}" for i in range(5)]

    def test_both_scores_none_uses_fusion_default(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL

        def _bare(source: str, chunk: str) -> SearchChunk:
            return SearchChunk(
                source=source,
                content_type="text",
                page_start=0,
                page_end=0,
                line_start=0,
                line_end=0,
                chunk=chunk,
                chunk_index=0,
                vector=[0.1],
            )

        results = [_bare("a.md", "A"), _bare("b.md", "B")]
        # Both fusion signals default to 0.5 and normalize equal, so the reranker
        # scores decide order: B over A.
        with _patch_provider(lambda query, cands: [0.1, 0.9]):
            reranked = reranker.rerank("test", results)
        assert [c.chunk for c in reranked] == ["B", "A"]


class TestRerankChangesContext:
    """Empirical gate: reranking changes WHICH chunks reach the model.

    The cross-encoder favorite shares no surface terms with the question,
    so term-coverage set cover alone can never select it.
    """

    _QUESTION = "radio resets and headlights dim at idle"

    def _candidates(self) -> list[SearchChunk]:
        return [
            _chunk("dock.md", "radio resets when the laptop dock is plugged", relevance=0.9),
            _chunk("lightbar.md", "headlights dim with the light bar load", relevance=0.8),
            _chunk("battery.md", "battery log shows the radio and headlights draw", relevance=0.7),
            _chunk("grounding.md", "grounding upgrade with one zero gauge cable", relevance=0.6),
        ]

    def test_reranking_changes_selected_context_set(self):
        cfg.reranker_model = _RERANKER_MODEL
        reranker = Reranker(cfg)
        searcher = Searcher(
            cfg,
            mock.MagicMock(),
            mock.MagicMock(),
            mock.MagicMock(),
            reranker,
            mock.MagicMock(),
        )

        baseline = searcher.select_context(self._candidates(), self._QUESTION, max_sources=3)
        assert "grounding.md" not in {r.source for r in baseline}

        with _patch_provider(lambda query, cands: [0.1, 0.2, 0.1, 1.0]):
            reranked = reranker.rerank(self._QUESTION, self._candidates())
        selected = searcher.select_context(reranked, self._QUESTION, max_sources=3)
        sources = {r.source for r in selected}
        assert "grounding.md" in sources
        assert sources != {r.source for r in baseline}


class TestMixedPoolBias:
    """A mixed wiki+raw pool shouldn't drop one side entirely when the
    reranker returns ambiguous scores. Regression guard against a future
    reranker model that happened to score markdown differently from
    plain text.
    """

    def _wiki_chunk(self, source: str, text: str, relevance: float) -> SearchChunk:
        return SearchChunk(
            source=source,
            content_type="text/markdown",
            chunk_type="wiki",
            page_start=1,
            page_end=1,
            line_start=1,
            line_end=1,
            chunk=text,
            chunk_index=0,
            vector=[0.1],
            relevance_score=relevance,
        )

    def test_ambiguous_scores_keep_both_sides(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        results = [
            self._wiki_chunk("wiki/summaries/a.md", "wiki a", relevance=0.5),
            _chunk("a.md", "raw a", relevance=0.5),
            self._wiki_chunk("wiki/summaries/b.md", "wiki b", relevance=0.5),
            _chunk("b.md", "raw b", relevance=0.5),
        ]
        # Identical provider scores. Tie-break falls to blended fusion
        # weighting; no systematic wiki or raw bias should drop either.
        with _patch_provider(lambda query, cands: [0.5] * len(cands)):
            reranked = reranker.rerank("query", results)
        assert len(reranked) == 4
        chunk_types = {r.chunk_type for r in reranked}
        assert chunk_types == {"wiki", "raw"}


class TestRerankMinScore:
    def test_floor_drops_low_raw_scores(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        cfg.rerank_min_score = 0.4
        results = [
            _chunk("keep.md", "relevant", distance=0.3),
            _chunk("drop.md", "irrelevant", distance=0.4),
        ]
        try:
            with _patch_provider(lambda q, docs: [0.9, 0.1]):
                reranked = reranker.rerank("query", results)
        finally:
            cfg.rerank_min_score = None
        assert [r.source for r in reranked] == ["keep.md"]

    def test_all_below_floor_returns_only_the_unranked_remainder(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        cfg.rerank_min_score = 0.5
        results = [_chunk(f"{i}.md", f"text {i}", distance=0.4) for i in range(3)]
        try:
            with _patch_provider(lambda q, docs: [0.1] * len(docs)):
                reranked = reranker.rerank("query", results, candidates=2)
        finally:
            cfg.rerank_min_score = None
        assert [r.source for r in reranked] == ["2.md"]

    def test_floor_below_every_score_keeps_all_candidates(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        cfg.rerank_min_score = 0.1
        results = [_chunk("a.md", "text a", distance=0.3), _chunk("b.md", "text b", distance=0.4)]
        try:
            with _patch_provider(lambda q, docs: [0.2, 0.9]):
                reranked = reranker.rerank("query", results)
        finally:
            cfg.rerank_min_score = None
        assert sorted(r.source for r in reranked) == ["a.md", "b.md"]

    def test_unset_floor_is_off(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        cfg.rerank_min_score = None
        results = [_chunk("a.md", "text a", distance=0.3), _chunk("b.md", "text b", distance=0.4)]
        with _patch_provider(lambda q, docs: [-5.0, -9.0]):
            reranked = reranker.rerank("query", results)
        assert len(reranked) == 2

    def test_negative_floor_works_for_logit_scale_rerankers(self, reranker):
        # bge-style rerankers emit logits; a floor below zero must be honored.
        cfg.reranker_model = _RERANKER_MODEL
        cfg.rerank_min_score = -2.0
        results = [
            _chunk("keep.md", "relevant", distance=0.3),
            _chunk("drop.md", "junk", distance=0.4),
        ]
        try:
            with _patch_provider(lambda q, docs: [1.5, -6.0]):
                reranked = reranker.rerank("query", results)
        finally:
            cfg.rerank_min_score = None
        assert [r.source for r in reranked] == ["keep.md"]


class TestRerankInputComposition:
    def test_title_is_prepended_to_the_candidate_text(self, reranker):
        cfg.reranker_model = _RERANKER_MODEL
        titled = _chunk("a.md", "body text", distance=0.3).model_copy(
            update={"title": "Annual Report"}
        )
        bare = _chunk("b.md", "other text", distance=0.4)
        seen: list[list[str]] = []

        def capture(q, docs):
            seen.append(list(docs))
            return [0.5, 0.4]

        with _patch_provider(capture):
            reranker.rerank("query", [titled, bare])
        assert seen[0] == ["Annual Report\nbody text", "other text"]
