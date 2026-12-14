"""Tests for the concept graph module.

All heavy deps (spacy, graspologic-native) are mocked at the boundary so these
tests run without the ``graph`` extra installed.
"""

from dataclasses import fields
from unittest.mock import MagicMock, patch

import pytest

import lilbee.app.services as svc_mod
from lilbee.core.config import CHUNK_CONCEPTS_TABLE, cfg
from lilbee.data.store import ConceptRecords, SearchChunk, SourceType
from lilbee.retrieval.concepts import ConceptGraph
from tests._sys_modules import inject_modules


@pytest.fixture(autouse=True)
def isolated_env(tmp_path):
    """Redirect config paths to temp dir for every test."""
    snapshot = {name: getattr(cfg, name) for name in type(cfg).model_fields}
    cfg.documents_dir = tmp_path / "documents"
    cfg.documents_dir.mkdir()
    cfg.data_dir = tmp_path / "data"
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    cfg.concept_graph = True
    cfg.concept_max_per_chunk = 10
    cfg.concept_boost_weight = 0.3
    yield
    for name, val in snapshot.items():
        setattr(cfg, name, val)


@pytest.fixture(autouse=True)
def mock_svc():
    """Provide a mock Services container for all concept tests."""
    from tests.conftest import make_mock_services

    mock_store = MagicMock()
    mock_store.search.return_value = []
    mock_store.bm25_probe.return_value = []
    mock_store.get_sources.return_value = []
    mock_store.open_table.return_value = None
    # The stand-in store names each source by its path.
    mock_store.source_ids.side_effect = lambda paths, source_type: {path: path for path in paths}
    mock_store.source_paths.side_effect = lambda ids: {i: i for i in ids}
    concepts = ConceptGraph(cfg, mock_store)
    services = make_mock_services(store=mock_store, concepts=concepts)
    svc_mod.set_services(services)
    yield services
    svc_mod.set_services(None)


@pytest.fixture(autouse=True)
def reset_singletons(mock_svc):
    """Reset ConceptGraph nlp cache between tests."""
    mock_svc.concepts.reset_nlp_cache()
    yield
    mock_svc.concepts.reset_nlp_cache()


@pytest.fixture()
def cg(mock_svc):
    """Return the real ConceptGraph from the mock services."""
    return mock_svc.concepts


def _make_mock_doc(noun_chunks):
    """Create a mock spaCy Doc with the given noun chunks."""
    doc = MagicMock()
    chunks = []
    for text in noun_chunks:
        chunk = MagicMock()
        chunk.text = text
        chunks.append(chunk)
    doc.noun_chunks = chunks
    return doc


def _make_mock_nlp(noun_chunks_per_doc):
    """Create a mock spaCy nlp that returns docs with specified noun chunks."""
    nlp = MagicMock()

    def call_fn(text):
        return _make_mock_doc(noun_chunks_per_doc.get(text, []))

    nlp.side_effect = call_fn

    def pipe_fn(texts):
        return [_make_mock_doc(noun_chunks_per_doc.get(t, [])) for t in texts]

    nlp.pipe = pipe_fn
    return nlp


def _make_result(
    source="test.pdf",
    chunk_index=0,
    chunk="some text",
    distance=0.5,
    relevance_score=None,
    score=None,
) -> SearchChunk:
    return SearchChunk(
        source=source,
        content_type="pdf",
        page_start=1,
        page_end=1,
        line_start=0,
        line_end=0,
        chunk=chunk,
        chunk_index=chunk_index,
        distance=distance,
        relevance_score=relevance_score,
        score=score,
        vector=[0.1],
    )


class TestConceptsAvailable:
    """The probe is cached, so each case clears it before injecting its module state."""

    def test_returns_true_when_installed(self):
        mock_spacy = MagicMock()
        mock_graspologic = MagicMock()
        with patch.dict(
            "sys.modules", {"spacy": mock_spacy, "graspologic_native": mock_graspologic}
        ):
            from lilbee.retrieval.concepts import concepts_available

            concepts_available.cache_clear()
            assert concepts_available() is True

    def test_returns_false_when_not_installed(self):
        with inject_modules({"spacy": None}):
            from lilbee.retrieval.concepts import concepts_available

            concepts_available.cache_clear()
            assert concepts_available() is False

    def test_result_is_cached_across_calls(self):
        """One sys.path walk per process: ingest calls this once per file."""
        from lilbee.retrieval.concepts import concepts_available

        concepts_available.cache_clear()
        with inject_modules({"spacy": None}):
            assert concepts_available() is False
        # Same answer without the injected absence: the probe did not re-run.
        assert concepts_available() is False
        concepts_available.cache_clear()


class TestExtractConcepts:
    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_basic_extraction(self, mock_spacy, cg):
        mock_spacy.return_value = _make_mock_nlp(
            {"hello world": ["machine learning", "neural networks"]}
        )
        result = cg.extract_concepts("hello world")
        assert result == ["machine learning", "neural networks"]

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_deduplication(self, mock_spacy, cg):
        mock_spacy.return_value = _make_mock_nlp({"text": ["Concept", "concept", "Other"]})
        result = cg.extract_concepts("text")
        assert result == ["concept", "other"]

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_max_cap(self, mock_spacy, cg):
        mock_spacy.return_value = _make_mock_nlp({"text": ["alpha", "beta", "gamma", "delta"]})
        result = cg.extract_concepts("text", max_concepts=2)
        assert len(result) == 2

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_empty_input(self, mock_spacy, cg):
        result = cg.extract_concepts("")
        assert result == []
        mock_spacy.assert_not_called()

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_filters_short_concepts(self, mock_spacy, cg):
        """Sub-three-char fragments are rejected by ``is_valid_label``.

        Three-char and longer PDF-split noise (``cro``, ``fus``) is
        intentionally NOT caught by the length gate; A3's entity-type
        filter and the ``wiki_entity_min_mentions`` threshold catch it
        downstream, and tightening the length gate further would reject
        legitimate short labels like ``CPU`` or ``API``.
        """
        mock_spacy.return_value = _make_mock_nlp(
            {"text": ["a", "ok", "good concept", "brake pads"]}
        )
        result = cg.extract_concepts("text")
        assert "a" not in result
        assert "ok" not in result
        assert "good concept" in result
        assert "brake pads" in result

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_filters_structural_noise_concepts(self, mock_spacy, cg):
        """QA-driven (bb-8b7s): markdown table, page-number, and
        pipe-prefixed concepts never enter the graph."""
        mock_spacy.return_value = _make_mock_nlp(
            {"text": ["| | body", "158 vehicle", "chevrolet caprice"]}
        )
        result = cg.extract_concepts("text")
        assert "| | body" not in result
        assert "158 vehicle" not in result
        assert "chevrolet caprice" in result

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_holds_nlp_lock_during_processing(self, mock_spacy, cg):
        """The shared (non-thread-safe) spaCy Language is used under _nlp_lock."""
        locked_during: list[bool] = []
        nlp = MagicMock()

        def call_fn(text):
            locked_during.append(cg._nlp_lock.locked())
            return _make_mock_doc(["good concept"])

        nlp.side_effect = call_fn
        mock_spacy.return_value = nlp

        cg.extract_concepts("text")
        assert locked_during == [True]  # lock held while nlp() runs
        assert not cg._nlp_lock.locked()  # released afterwards

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_repeated_query_reuses_memo(self, mock_spacy, cg):
        """One search() extracts the same query twice (expand + boost); the second
        call hits the single-entry memo instead of re-running spaCy."""
        nlp = MagicMock(return_value=_make_mock_doc(["good concept"]))
        mock_spacy.return_value = nlp
        first = cg.extract_concepts("same query")
        second = cg.extract_concepts("same query")
        assert first == second == ["good concept"]
        assert nlp.call_count == 1  # second call served from the memo
        # A different query is not served from the memo.
        cg.extract_concepts("other query")
        assert nlp.call_count == 2


class TestExtractConceptsBatch:
    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_batch_extraction(self, mock_spacy, cg):
        mock_spacy.return_value = _make_mock_nlp(
            {"doc1": ["concept a"], "doc2": ["concept b", "concept c"]}
        )
        result = cg.extract_concepts_batch(["doc1", "doc2"])
        assert len(result) == 2
        assert result[0] == ["concept a"]
        assert result[1] == ["concept b", "concept c"]

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_empty_input(self, mock_spacy, cg):
        result = cg.extract_concepts_batch([])
        assert result == []
        mock_spacy.assert_not_called()

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_batch_filters_short_concepts(self, mock_spacy, cg):
        mock_spacy.return_value = _make_mock_nlp({"text": ["a", "ok", "good"]})
        result = cg.extract_concepts_batch(["text"])
        assert result == [["good"]]

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_batch_deduplicates(self, mock_spacy, cg):
        mock_spacy.return_value = _make_mock_nlp({"text": ["Alpha", "alpha", "Beta"]})
        result = cg.extract_concepts_batch(["text"])
        assert result == [["alpha", "beta"]]

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_batch_caps_at_max(self, mock_spacy, cg):
        cfg.concept_max_per_chunk = 2
        mock_spacy.return_value = _make_mock_nlp({"text": ["alpha", "beta", "gamma", "delta"]})
        result = cg.extract_concepts_batch(["text"])
        assert len(result[0]) == 2

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_holds_nlp_lock_across_pipe(self, mock_spacy, cg):
        """nlp.pipe is lazy, so the lock must stay held across the iteration."""
        locked_during: list[bool] = []
        nlp = MagicMock()
        nlp.side_effect = lambda text: _make_mock_doc([])

        # A generator (like real spaCy nlp.pipe): each doc is produced during
        # iteration, so the lock must still be held as the comprehension pulls
        # items -- not merely when pipe() is first called.
        def pipe_fn(texts):
            for _ in texts:
                locked_during.append(cg._nlp_lock.locked())
                yield _make_mock_doc(["good concept"])

        nlp.pipe = pipe_fn
        mock_spacy.return_value = nlp

        cg.extract_concepts_batch(["a", "b", "c"])
        assert locked_during == [True, True, True]  # held for every yielded doc
        assert not cg._nlp_lock.locked()


class TestGetNlp:
    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_caches_nlp_model(self, mock_ensure, cg):
        """ConceptGraph._ensure_nlp caches the spaCy model after first call."""
        mock_ensure.return_value = MagicMock()
        cg.reset_nlp_cache()
        nlp1 = cg._ensure_nlp()
        nlp2 = cg._ensure_nlp()
        mock_ensure.assert_called_once()
        assert nlp1 is nlp2

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_model_loaded_by_another_thread_is_not_reloaded(self, mock_ensure, cg):
        """A first-caller that waited on the lock finds the model already loaded."""
        loaded = MagicMock()

        class _LoadsWhileWaiting:
            def __enter__(self):
                cg._nlp = loaded

            def __exit__(self, *exc):
                return False

        cg.reset_nlp_cache()
        cg._nlp_lock = _LoadsWhileWaiting()
        assert cg._ensure_nlp() is loaded
        mock_ensure.assert_not_called()


class TestEnsureSpacyModel:
    def test_loads_existing(self):
        mock_spacy = MagicMock()
        mock_spacy.load.return_value = MagicMock()
        with inject_modules({"spacy": mock_spacy, "spacy.cli": MagicMock()}):
            from lilbee.retrieval.concepts.nlp import _ensure_spacy_model

            result = _ensure_spacy_model()
            mock_spacy.load.assert_called_once_with("en_core_web_sm")
            assert result is not None

    def test_raises_import_error_with_install_hint_when_model_missing(self):
        """Missing spaCy model emits a manual-install hint rather than shelling out.

        Auto-download via ``spacy.cli.download`` surfaced uv stderr in the
        chat panel under ``uv tool install`` layouts; we now degrade
        gracefully and instruct the user to run the install themselves.
        """
        mock_spacy = MagicMock()
        mock_spacy.load.side_effect = OSError("not found")
        with inject_modules({"spacy": mock_spacy}):
            from lilbee.retrieval.concepts.nlp import _ensure_spacy_model

            with pytest.raises(ImportError, match="python -m spacy download en_core_web_sm"):
                _ensure_spacy_model()

    def test_load_spacy_pipeline_delegates_to_ensure(self):
        """Public wrapper just forwards to the private loader."""
        from lilbee.retrieval.concepts import load_spacy_pipeline

        sentinel = object()
        with patch(
            "lilbee.retrieval.concepts.nlp._ensure_spacy_model", return_value=sentinel
        ) as ensure:
            assert load_spacy_pipeline() is sentinel
            ensure.assert_called_once_with()


class TestGracefulDegradation:
    @patch(
        "lilbee.retrieval.concepts.graph._ensure_spacy_model", side_effect=ImportError("no model")
    )
    def test_ensure_nlp_returns_none_on_failure(self, mock_spacy, cg):
        assert cg._ensure_nlp() is None

    @patch(
        "lilbee.retrieval.concepts.graph._ensure_spacy_model", side_effect=ImportError("no model")
    )
    def test_caches_failure_state(self, mock_spacy, cg):
        cg._ensure_nlp()
        cg._ensure_nlp()
        mock_spacy.assert_called_once()

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_caches_successful_load(self, mock_spacy, cg):
        mock_nlp = MagicMock()
        mock_spacy.return_value = mock_nlp
        assert cg._ensure_nlp() is mock_nlp
        assert cg._ensure_nlp() is mock_nlp
        mock_spacy.assert_called_once()

    @patch(
        "lilbee.retrieval.concepts.graph._ensure_spacy_model", side_effect=ImportError("no model")
    )
    def test_extract_concepts_returns_empty(self, mock_spacy, cg):
        assert cg.extract_concepts("some text about python") == []

    @patch(
        "lilbee.retrieval.concepts.graph._ensure_spacy_model", side_effect=ImportError("no model")
    )
    def test_extract_concepts_batch_returns_empty_lists(self, mock_spacy, cg):
        result = cg.extract_concepts_batch(["text one", "text two"])
        assert result == [[], []]

    @patch(
        "lilbee.retrieval.concepts.graph._ensure_spacy_model", side_effect=ImportError("no model")
    )
    def test_expand_query_returns_empty(self, mock_spacy, cg):
        assert cg.expand_query("python frameworks") == []


class TestBuildConceptRecords:
    def test_builds_rows_without_store_access(self, cg, mock_svc):
        chunk_ids = [("doc.md", 0), ("doc.md", 1)]
        concept_lists = [["python", "machine learning"], ["python", "deep learning"]]
        records = cg.build_concept_records(chunk_ids, concept_lists)
        node_by_concept = {n["concept"]: n for n in records.nodes}
        assert set(node_by_concept) == {"python", "machine learning", "deep learning"}
        assert node_by_concept["python"]["degree"] == 2
        assert {(e["source"], e["target"]) for e in records.edges} == {
            ("machine learning", "python"),
            ("deep learning", "python"),
        }
        assert len(records.chunk_concepts) == 4
        mock_svc.store.get_db.assert_not_called()

    def test_build_empty_chunks_returns_empty_records(self, cg):
        records = cg.build_concept_records([], [])
        assert (records.nodes, records.edges, records.chunk_concepts) == ([], [], [])

    def test_edge_weights_are_raw_cooccurrence_counts(self, cg):
        """Edges carry raw co-occurrence counts (not per-file PMI); PMI is computed
        corpus-wide later in rebuild_clusters. python+ml co-occur in two chunks -> 2.0."""
        records = cg.build_concept_records(
            [("a.md", 0), ("a.md", 1)],
            [["python", "ml"], ["python", "ml"]],
        )
        weights = {(e["source"], e["target"]): e["weight"] for e in records.edges}
        assert weights == {("ml", "python"): 2.0}

    def test_merged_concatenates_per_file_records(self, cg):
        from lilbee.data.store import ConceptRecords

        per_file = [
            cg.build_concept_records([("a.md", 0)], [["python", "rust"]]),
            cg.build_concept_records([("b.md", 0)], [["python", "go"]]),
        ]
        merged = ConceptRecords.merged(per_file)
        assert merged.nodes == per_file[0].nodes + per_file[1].nodes
        assert merged.edges == per_file[0].edges + per_file[1].edges
        assert merged.chunk_concepts == per_file[0].chunk_concepts + per_file[1].chunk_concepts


class TestWriteConceptRecords:
    def _records(self):
        from lilbee.data.store import ConceptRecords

        return ConceptRecords(
            nodes=[{"concept": "python", "cluster_id": 0, "degree": 1}],
            edges=[{"source": "a", "target": "b", "weight": 1.0}],
            chunk_concepts=[{"chunk_source": "doc.md", "chunk_index": 0, "concept": "python"}],
        )

    @patch("lilbee.runtime.lock.write_lock")
    @patch("lilbee.data.store.ensure_table")
    def test_one_add_per_table(self, mock_ensure, mock_lock, cg, mock_svc):
        mock_lock.return_value.__enter__ = MagicMock()
        mock_lock.return_value.__exit__ = MagicMock(return_value=False)
        tables = [MagicMock(), MagicMock(), MagicMock()]
        mock_ensure.side_effect = tables
        mock_svc.store.get_db.return_value = MagicMock()

        cg.write_concept_records(self._records())
        for table in tables:
            table.add.assert_called_once()

    @patch("lilbee.runtime.lock.write_lock")
    @patch("lilbee.data.store.ensure_table")
    def test_empty_records_still_create_tables(self, mock_ensure, mock_lock, cg, mock_svc):
        from lilbee.data.store import ConceptRecords

        mock_lock.return_value.__enter__ = MagicMock()
        mock_lock.return_value.__exit__ = MagicMock(return_value=False)
        tables = [MagicMock(), MagicMock(), MagicMock()]
        mock_ensure.side_effect = tables
        mock_svc.store.get_db.return_value = MagicMock()

        cg.write_concept_records(ConceptRecords(nodes=[], edges=[], chunk_concepts=[]))
        assert mock_ensure.call_count == 3
        for table in tables:
            table.add.assert_not_called()

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_batched_write_rebuilds_same_clusters_as_per_file(self, mock_leiden, mock_svc):
        """End-state regression: one merged write equals per-file writes."""
        from lilbee.core.config import CONCEPT_NODES_TABLE
        from lilbee.data.store import ConceptRecords, Store
        from lilbee.retrieval.concepts import ConceptGraph

        per_file = [
            ConceptGraph(cfg, MagicMock()).build_concept_records([(name, 0)], [concepts])
            for name, concepts in (
                ("a.md", ["python", "rust"]),
                ("b.md", ["python", "go"]),
                # A chunk without python keeps the pairs above chance (PPMI > 0);
                # a concept in every chunk has zero PMI with everything.
                ("c.md", ["notes"]),
            )
        ]
        mock_leiden.side_effect = lambda edge_rows: (
            {c: 0 for row in edge_rows for c in (row["source"], row["target"])},
            {c: 1 for row in edge_rows for c in (row["source"], row["target"])},
        )

        def _rebuild(write_units: list[ConceptRecords], lancedb_dir) -> list[dict]:
            cfg.lancedb_dir = lancedb_dir
            store = Store(cfg)
            graph = ConceptGraph(cfg, store)
            for unit in write_units:
                _write(graph, unit)
            graph.rebuild_clusters()
            table = store.open_table(CONCEPT_NODES_TABLE)
            rows = table.search().limit(None).to_list()
            return sorted(rows, key=lambda r: r["concept"])

        per_file_rows = _rebuild(per_file, cfg.data_dir / "per_file")
        batched_rows = _rebuild([ConceptRecords.merged(per_file)], cfg.data_dir / "batched")
        assert batched_rows == per_file_rows
        assert len(batched_rows) > 0


def _write(graph: ConceptGraph, records: ConceptRecords) -> None:
    """Index each source the *records* name, as an ingest does before its concepts."""
    for path in {row["chunk_source"] for row in records.chunk_concepts}:
        graph._store.upsert_source(path, f"hash of {path}", 1)
    graph.write_concept_records(records)


def _cc_row(source: str, chunk_index: int, concept: str) -> dict:
    """A chunk_concepts table row as the batched boost query returns it."""
    return {"source_id": source, "chunk_index": chunk_index, "concept": concept}


class TestBoostResults:
    def test_boost_scoreless_row_is_untouched(self, cg, mock_svc):
        """A hand-built row without the canonical score has nothing to boost
        in; the pre-score per-arm adjustments are gone with the code that
        produced such rows."""
        results = [_make_result(distance=0.5, chunk_index=0)]
        mock_table = MagicMock()
        mock_table.search.return_value.where.return_value.to_list.return_value = [
            _cc_row("test.pdf", 0, "python"),
        ]
        mock_svc.store.open_table.return_value = mock_table
        boosted = cg.boost_results(results, ["python"])
        assert boosted[0].distance == 0.5
        assert boosted[0].score is None

    def test_boost_canonical_score_bounded(self, cg, mock_svc):
        """Boost applies in canonical [0, 1] score space and clamps at 1.0."""
        results = [
            _make_result(chunk_index=0, score=0.5),
            _make_result(chunk_index=1, score=0.95),
        ]
        mock_table = MagicMock()
        # The concept rows name the source by its id, which is not its path.
        mock_svc.store.source_ids.side_effect = lambda paths, source_type: {
            p: f"id of {p}" for p in paths
        }
        mock_table.search.return_value.where.return_value.to_list.return_value = [
            _cc_row("id of test.pdf", 0, "python"),
            _cc_row("id of test.pdf", 1, "python"),
        ]
        mock_svc.store.open_table.return_value = mock_table
        boosted = cg.boost_results(results, ["python"])
        assert boosted[0].score == pytest.approx(0.5 + cfg.concept_boost_weight)
        assert boosted[1].score == 1.0

    def test_boost_results_no_overlap(self, cg, mock_svc):
        results = [_make_result(distance=0.5, chunk_index=0)]
        mock_table = MagicMock()
        mock_table.search.return_value.where.return_value.to_list.return_value = [
            _cc_row("test.pdf", 0, "java"),
        ]
        mock_svc.store.open_table.return_value = mock_table
        boosted = cg.boost_results(results, ["python"])
        assert boosted[0].distance == 0.5

    def test_boost_results_returns_unchanged_when_table_missing(self, cg, mock_svc):
        """No chunk_concepts table -> results pass through (table opened once, up front)."""
        results = [_make_result(distance=0.5, chunk_index=0)]
        mock_svc.store.open_table.return_value = None
        boosted = cg.boost_results(results, ["python"])
        assert boosted == results

    def test_boost_results_single_query_for_many_results(self, cg, mock_svc):
        """The whole result set is served by ONE batched chunk_concepts query
        (source_id IN ... AND chunk_index IN ...), not one query per result:
        the table has no scalar index, so each per-result predicate was a full
        table scan."""
        results = [
            _make_result(source="a.md", chunk_index=0, score=0.5),
            _make_result(source="a.md", chunk_index=3, score=0.5),
            _make_result(source="b.md", chunk_index=1, score=0.5),
        ]
        mock_table = MagicMock()
        mock_table.search.return_value.where.return_value.to_list.return_value = [
            _cc_row("a.md", 0, "python"),
        ]
        mock_svc.store.open_table.return_value = mock_table
        boosted = cg.boost_results(results, ["python"])
        mock_svc.store.open_table.assert_called_once()
        assert mock_table.search.call_count == 1
        where_arg = mock_table.search.return_value.where.call_args.args[0]
        assert "source_id IN (" in where_arg
        assert "'a.md'" in where_arg
        assert "'b.md'" in where_arg
        assert "chunk_index IN (" in where_arg
        assert boosted[0].score > 0.5

    def test_boost_ignores_cross_product_rows_for_unrequested_chunks(self, cg, mock_svc):
        """The batched predicate is a source x index cross product; rows for
        pairs that were not requested must not leak concepts into any result."""
        results = [
            _make_result(source="a.md", chunk_index=0, score=0.5),
            _make_result(source="b.md", chunk_index=1, score=0.5),
        ]
        mock_table = MagicMock()
        # (a.md, 1) matches the cross product but is not a requested chunk.
        mock_table.search.return_value.where.return_value.to_list.return_value = [
            _cc_row("a.md", 1, "python"),
        ]
        mock_svc.store.open_table.return_value = mock_table
        boosted = cg.boost_results(results, ["python"])
        assert boosted[0].score == 0.5
        assert boosted[1].score == 0.5

    def test_boost_results_unchanged_when_batch_query_fails(self, cg, mock_svc):
        results = [_make_result(chunk_index=0, score=0.5)]
        mock_table = MagicMock()
        mock_table.search.return_value.where.return_value.to_list.side_effect = RuntimeError(
            "query failed"
        )
        mock_svc.store.open_table.return_value = mock_table
        boosted = cg.boost_results(results, ["python"])
        assert boosted[0].score == 0.5

    def test_boost_results_empty_query_concepts(self, cg):
        results = [_make_result()]
        boosted = cg.boost_results(results, [])
        assert boosted == results

    def test_boost_results_empty_results(self, cg):
        boosted = cg.boost_results([], ["python"])
        assert boosted == []

    def test_boost_raises_score_and_leaves_distance_alone(self, cg, mock_svc):
        """The boost lives in canonical score space; the provenance distance
        is evidence of what the vector arm saw and must not be rewritten."""
        results = [_make_result(distance=0.1, chunk_index=0, score=0.4)]
        mock_table = MagicMock()
        mock_table.search.return_value.where.return_value.to_list.return_value = [
            _cc_row("test.pdf", 0, "python"),
            _cc_row("test.pdf", 0, "ml"),
        ]
        mock_svc.store.open_table.return_value = mock_table
        boosted = cg.boost_results(results, ["python", "ml"])
        assert boosted[0].score > results[0].score
        assert boosted[0].score <= 1.0
        assert boosted[0].distance == results[0].distance


class TestExpandQuery:
    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_expand_query(self, mock_spacy, cg, mock_svc):
        mock_spacy.return_value = _make_mock_nlp({"python frameworks": ["python"]})
        mock_table = MagicMock()
        mock_table.search.return_value.where.return_value.to_list.return_value = [
            {"source": "python", "target": "django", "weight": 1.0},
            {"source": "python", "target": "flask", "weight": 0.8},
        ]
        mock_svc.store.open_table.return_value = mock_table
        related = cg.expand_query("python frameworks")
        assert "django" in related
        assert "flask" in related

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_expand_query_no_concepts(self, mock_spacy, cg):
        mock_spacy.return_value = _make_mock_nlp({"???": []})
        assert cg.expand_query("???") == []

    @patch("lilbee.retrieval.concepts.graph._ensure_spacy_model")
    def test_expand_query_skips_neighbors_already_seen(self, mock_spacy, cg):
        """A neighbor shared by two concepts, or equal to a query concept, appears once."""
        mock_spacy.return_value = _make_mock_nlp({"python flask": ["python", "flask"]})
        neighbors = {
            "python": ["flask", "django"],
            "flask": ["django", "jinja"],
        }
        with patch.object(cg, "get_related_concepts", side_effect=lambda c: neighbors[c]):
            assert cg.expand_query("python flask") == ["django", "jinja"]


class TestGetRelatedConcepts:
    def test_get_related_concepts(self, cg, mock_svc):
        mock_table = MagicMock()
        mock_table.search.return_value.where.return_value.to_list.return_value = [
            {"source": "python", "target": "django", "weight": 1.0},
        ]
        mock_svc.store.open_table.return_value = mock_table

        related = cg.get_related_concepts("python")
        assert "django" in related

    def test_get_related_concepts_no_table(self, cg, mock_svc):
        mock_svc.store.open_table.return_value = None
        assert cg.get_related_concepts("python") == []

    def test_get_related_concepts_query_exception(self, cg, mock_svc):
        mock_table = MagicMock()
        mock_table.search.return_value.where.return_value.to_list.side_effect = RuntimeError(
            "query failed"
        )
        mock_svc.store.open_table.return_value = mock_table

        result = cg.get_related_concepts("python")
        assert result == []

    def test_single_batched_query_per_depth_level(self, cg, mock_svc):
        """Frontier expansion must fire one query per depth level, not one per node."""
        mock_table = MagicMock()
        mock_table.search.return_value.where.return_value.to_list.return_value = [
            {"source": "python", "target": "django", "weight": 1.0},
            {"source": "python", "target": "flask", "weight": 0.9},
        ]
        mock_svc.store.open_table.return_value = mock_table

        cg.get_related_concepts("python", depth=1)
        # One depth level => exactly one .search() call.
        assert mock_table.search.call_count == 1
        # The WHERE clause should use IN with all frontier nodes, not per-node equality.
        where_args = mock_table.search.return_value.where.call_args.args[0]
        assert " IN (" in where_args
        assert "'python'" in where_args

    def test_depth_two_batches_both_levels(self, cg, mock_svc):
        """depth=2 triggers exactly 2 batched queries (one per level)."""
        mock_table = MagicMock()
        mock_table.search.return_value.where.return_value.to_list.side_effect = [
            [
                {"source": "python", "target": "django", "weight": 1.0},
                {"source": "python", "target": "flask", "weight": 0.9},
            ],
            [
                {"source": "django", "target": "rest", "weight": 0.8},
                {"source": "flask", "target": "werkzeug", "weight": 0.7},
            ],
        ]
        mock_svc.store.open_table.return_value = mock_table

        related = cg.get_related_concepts("python", depth=2)
        assert mock_table.search.call_count == 2
        # Level-2 WHERE clause should include both frontier nodes found at level 1.
        level_two_where = mock_table.search.return_value.where.call_args_list[1].args[0]
        assert "'django'" in level_two_where
        assert "'flask'" in level_two_where
        # All neighbors from both levels end up in the result.
        assert set(related) >= {"django", "flask", "rest", "werkzeug"}

    def test_empty_frontier_mid_traversal_breaks(self, cg, mock_svc):
        """Depth > 1 but no new neighbors at level 1 → loop breaks on empty frontier."""
        mock_table = MagicMock()
        mock_table.search.return_value.where.return_value.to_list.return_value = []
        mock_svc.store.open_table.return_value = mock_table

        related = cg.get_related_concepts("isolated", depth=3)
        assert related == []
        # depth=3 would normally fire 3 queries; empty frontier after level 1
        # breaks out after the first.
        assert mock_table.search.call_count == 1


class TestTopCommunities:
    def test_top_communities(self, cg, mock_svc):
        import pyarrow as pa

        mock_table = MagicMock()
        # Real Arrow table so pyarrow.compute ops actually run.
        mock_table.to_arrow.return_value = pa.table(
            {
                "concept": ["python", "ml", "web"],
                "cluster_id": [0, 0, 1],
                "degree": [5, 3, 2],
            }
        )
        mock_svc.store.open_table.return_value = mock_table

        communities = cg.top_communities(k=2)
        assert len(communities) == 2
        assert communities[0].size == 2
        assert communities[0].cluster_id == 0

    def test_top_communities_no_table(self, cg, mock_svc):
        mock_svc.store.open_table.return_value = None
        assert cg.top_communities() == []

    def test_top_communities_empty_table(self, cg, mock_svc):
        import pyarrow as pa

        mock_table = MagicMock()
        mock_table.to_arrow.return_value = pa.table(
            {"concept": [], "cluster_id": [], "degree": []},
            schema=pa.schema(
                [
                    pa.field("concept", pa.utf8()),
                    pa.field("cluster_id", pa.int32()),
                    pa.field("degree", pa.int32()),
                ]
            ),
        )
        mock_svc.store.open_table.return_value = mock_table
        assert cg.top_communities() == []

    def test_top_communities_only_null_cluster_ids(self, cg, mock_svc):
        """Rows with NULL cluster_id yield no top clusters."""
        import pyarrow as pa

        mock_table = MagicMock()
        mock_table.to_arrow.return_value = pa.table(
            {
                "concept": ["python", "ml"],
                "cluster_id": pa.array([None, None], type=pa.int32()),
                "degree": [5, 3],
            }
        )
        mock_svc.store.open_table.return_value = mock_table
        assert cg.top_communities() == []


class TestGetChunkConcepts:
    def test_get_chunk_concepts(self, cg, mock_svc):
        mock_table = MagicMock()
        mock_table.search.return_value.where.return_value.to_list.return_value = [
            {"concept": "python"},
            {"concept": "ml"},
        ]
        mock_svc.store.open_table.return_value = mock_table

        concepts = cg.get_chunk_concepts("doc.md", 0)
        assert concepts == ["python", "ml"]
        mock_svc.store.source_ids.assert_called_once_with(["doc.md"], SourceType.DOCUMENT)

    def test_get_chunk_concepts_no_table(self, cg, mock_svc):
        mock_svc.store.open_table.return_value = None
        assert cg.get_chunk_concepts("doc.md", 0) == []

    def test_get_chunk_concepts_exception(self, cg, mock_svc):
        mock_table = MagicMock()
        mock_table.search.side_effect = RuntimeError("query failed")
        mock_svc.store.open_table.return_value = mock_table

        assert cg.get_chunk_concepts("doc.md", 0) == []


class TestRebuildClusters:
    @staticmethod
    def _chunk_concepts(rows):
        """An open_table side effect serving *rows* as the chunk_concepts table."""
        import pyarrow as pa

        cc_tbl = MagicMock()
        cc_tbl.to_arrow.return_value = pa.table(rows)
        return cc_tbl, lambda name: cc_tbl if name == CHUNK_CONCEPTS_TABLE else MagicMock()

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_rebuild_no_chunk_concepts_table(self, mock_leiden, cg, mock_svc):
        """No chunk_concepts table -> no corpus stats -> nothing to cluster."""
        mock_svc.store.open_table.return_value = None
        cg.rebuild_clusters()
        mock_leiden.assert_not_called()
        mock_svc.store.clear_and_add.assert_not_called()

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_rebuild_empty_chunk_concepts(self, mock_leiden, cg, mock_svc):
        """An emptied corpus clears the graph instead of leaving the last one.

        Returning early here is what let a vault whose documents were all
        deleted keep serving its old concepts through query expansion forever.
        """
        from lilbee.core.config import CONCEPT_EDGES_TABLE, CONCEPT_NODES_TABLE

        _cc, side = self._chunk_concepts({"source_id": [], "chunk_index": [], "concept": []})
        mock_svc.store.open_table.side_effect = side
        cg.rebuild_clusters()
        mock_leiden.assert_not_called()
        cleared = {
            call.args[0]: call.args[2] for call in mock_svc.store.clear_and_add.call_args_list
        }
        assert cleared[CONCEPT_NODES_TABLE] == []
        assert cleared[CONCEPT_EDGES_TABLE] == []

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_rebuild_recomputes_corpus_pmi(self, mock_leiden, cg, mock_svc):
        """Leiden runs on corpus PMI computed from the chunk_concepts map (not the
        edge table's weights, whose meaning can drift across versions)."""
        # python & ml each appear in 2 of 4 chunks, co-occurring in 2:
        # PPMI = log2(0.5 / (0.5 * 0.5)) = 1.0.
        _cc, side = self._chunk_concepts(
            {
                "source_id": ["d.md"] * 6,
                "chunk_index": [0, 0, 1, 1, 2, 3],
                "concept": ["python", "ml", "python", "ml", "rust", "rust"],
            }
        )
        mock_svc.store.open_table.side_effect = side
        mock_leiden.return_value = ({"python": 0, "ml": 0}, {"python": 1, "ml": 1})

        cg.rebuild_clusters()
        mock_leiden.assert_called_once_with([{"source": "ml", "target": "python", "weight": 1.0}])
        # Nodes are replaced atomically (delete+add under one lock), not a bare add.
        from lilbee.core.config import CONCEPT_NODES_TABLE

        rewrites = {call.args[0]: call for call in mock_svc.store.clear_and_add.call_args_list}
        node_records = rewrites[CONCEPT_NODES_TABLE].args[2]
        assert {r["concept"] for r in node_records} == {"python", "ml"}

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_rebuild_rewrites_edges_from_corpus(self, mock_leiden, cg, mock_svc):
        """rebuild_clusters replaces the edges table with the corpus PPMI edge
        set. Per-file writes only ever append, so without this rewrite the
        table grows monotonically and expand_query serves edges for concepts
        that left the corpus long ago."""
        from lilbee.core.config import CONCEPT_EDGES_TABLE

        _cc, side = self._chunk_concepts(
            {
                "source_id": ["d.md"] * 6,
                "chunk_index": [0, 0, 1, 1, 2, 3],
                "concept": ["python", "ml", "python", "ml", "rust", "rust"],
            }
        )
        mock_svc.store.open_table.side_effect = side
        mock_leiden.return_value = ({"python": 0, "ml": 0}, {"python": 1, "ml": 1})

        cg.rebuild_clusters()
        rewrites = {call.args[0]: call for call in mock_svc.store.clear_and_add.call_args_list}
        assert CONCEPT_EDGES_TABLE in rewrites
        edge_rows = rewrites[CONCEPT_EDGES_TABLE].args[2]
        assert edge_rows == [{"source": "ml", "target": "python", "weight": 1.0}]

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_reingest_then_rebuild_leaves_no_stale_or_duplicate_edges(self, mock_leiden, mock_svc):
        """End-state: re-ingesting a file appends its edges again, and the
        following rebuild collapses the table back to the corpus edge set."""
        from lilbee.core.config import CONCEPT_EDGES_TABLE
        from lilbee.data.store import Store

        mock_leiden.side_effect = lambda edge_rows: (
            {c: 0 for row in edge_rows for c in (row["source"], row["target"])},
            {c: 1 for row in edge_rows for c in (row["source"], row["target"])},
        )
        store = Store(cfg)
        graph = ConceptGraph(cfg, store)
        chunks = [("a.md", 0), ("b.md", 0)]
        concepts = [["python", "rust"], ["notes"]]
        _write(graph, graph.build_concept_records(chunks, concepts))
        graph.rebuild_clusters()
        # A sync re-ingests a.md: its full co-occurrence edge set is appended again.
        _write(graph, graph.build_concept_records(chunks[:1], concepts[:1]))
        graph.rebuild_clusters()

        rows = store.open_table(CONCEPT_EDGES_TABLE).search().limit(None).to_list()
        assert [(r["source"], r["target"]) for r in rows] == [("python", "rust")]

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_rebuild_counts_cooccurrence_per_distinct_chunk(self, mock_leiden, cg, mock_svc):
        """A pair counts once per distinct chunk it shares; a duplicate concept row
        within the same chunk does not inflate the co-occurrence."""
        # chunk 0 has a duplicate 'ml' row; python+ml still co-occur in 2 chunks.
        _cc, side = self._chunk_concepts(
            {
                "source_id": ["d.md"] * 7,
                "chunk_index": [0, 0, 0, 1, 1, 2, 3],
                "concept": ["python", "ml", "ml", "python", "ml", "x", "x"],
            }
        )
        mock_svc.store.open_table.side_effect = side
        mock_leiden.return_value = ({"python": 0, "ml": 0}, {"python": 1, "ml": 1})

        cg.rebuild_clusters()
        # python & ml in 2 of 4 chunks, co-occur in 2 -> PPMI 1.0 (not 3 from the dup).
        mock_leiden.assert_called_once_with([{"source": "ml", "target": "python", "weight": 1.0}])

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_all_pairs_at_or_below_chance_clears_the_stale_graph(self, mock_leiden, cg, mock_svc):
        """When PPMI drops every pair (all co-occur at or below chance), Leiden
        must not run on an empty graph AND any previous graph is cleared: it no
        longer describes the corpus."""
        # python co-occurs with ml in both chunks; with only 2 chunks each pair
        # sits exactly at chance (PMI 0) and is dropped.
        _cc, side = self._chunk_concepts(
            {
                "source_id": ["d.md"] * 4,
                "chunk_index": [0, 0, 1, 1],
                "concept": ["python", "ml", "python", "ml"],
            }
        )
        mock_svc.store.open_table.side_effect = side
        cg.rebuild_clusters()
        mock_leiden.assert_not_called()
        cleared = [c.args[2] for c in mock_svc.store.clear_and_add.call_args_list]
        assert cleared == [[], []]  # nodes and edges emptied, tables kept

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_no_cooccurrence_clears_the_stale_graph(self, mock_leiden, cg, mock_svc):
        """Chunks that each carry a single concept produce no pairs: nothing to
        cluster, and the previous graph is cleared rather than left stale."""
        _cc, side = self._chunk_concepts(
            {"source_id": ["d.md", "d.md"], "chunk_index": [0, 1], "concept": ["a", "b"]}
        )
        mock_svc.store.open_table.side_effect = side
        cg.rebuild_clusters()
        mock_leiden.assert_not_called()
        cleared = [c.args[2] for c in mock_svc.store.clear_and_add.call_args_list]
        assert cleared == [[], []]

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_rebuild_compacts_concept_tables(self, mock_leiden, cg, mock_svc):
        """rebuild_clusters ends with optimize() on the concept tables."""
        cc_tbl, side = self._chunk_concepts(
            {
                "source_id": ["d.md"] * 3,
                "chunk_index": [0, 0, 1],
                "concept": ["a", "b", "c"],
            }
        )
        mock_svc.store.open_table.side_effect = side
        mock_leiden.return_value = ({"a": 0}, {"a": 1})

        with patch("lilbee.retrieval.concepts.graph.data_store.prune_old_versions") as prune:
            cg.rebuild_clusters()
        # compact_tables opens each concept table by name; chunk_concepts resolves to
        # its mock (the others to fresh mocks) -> the prune fires once on it.
        tables = [call.args[0] for call in prune.call_args_list]
        assert tables.count(cc_tbl) == 1
        assert prune.call_count == 3

    def test_compact_tables_survives_optimize_failure(self, cg, mock_svc):
        mock_table = MagicMock()
        mock_svc.store.open_table.return_value = mock_table
        with patch(
            "lilbee.retrieval.concepts.graph.data_store.prune_old_versions",
            side_effect=RuntimeError("compaction failed"),
        ) as prune:
            cg.compact_tables()
        assert prune.call_count == 3

    def test_compact_tables_skips_missing_tables(self, cg, mock_svc):
        mock_svc.store.open_table.return_value = None
        cg.compact_tables()
        assert mock_svc.store.open_table.call_count == 3


def _connected_components(edge_rows):
    """Deterministic Leiden stand-in: connected components over the edge set."""
    from collections import Counter

    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for row in edge_rows:
        parent[find(row["source"])] = find(row["target"])
    groups: dict[str, list[str]] = {}
    for node in parent:
        groups.setdefault(find(node), []).append(node)
    partition = {node: cid for cid, members in enumerate(groups.values()) for node in members}
    degrees: Counter[str] = Counter()
    for row in edge_rows:
        degrees[row["source"]] += 1
        degrees[row["target"]] += 1
    return partition, dict(degrees)


def _comembership(partition: dict[str, int]) -> set[tuple[str, str]]:
    """Pairs of concepts sharing a community, for id-agnostic comparison."""
    concepts = sorted(partition)
    return {
        (a, b)
        for i, a in enumerate(concepts)
        for b in concepts[i + 1 :]
        if partition[a] == partition[b]
    }


class TestRebuildIncremental:
    @staticmethod
    def _seeded_graph():
        """Real store holding two disjoint topic pairs across four chunks."""
        from lilbee.data.store import Store

        store = Store(cfg)
        graph = ConceptGraph(cfg, store)
        chunks = [("a.md", 0), ("a.md", 1), ("b.md", 0), ("b.md", 1)]
        concepts = [["alpha", "beta"], ["alpha", "beta"], ["gamma", "delta"], ["gamma", "delta"]]
        _write(graph, graph.build_concept_records(chunks, concepts))
        return store, graph

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_added_sources_recluster_only_their_communities(self, mock_leiden, mock_svc):
        """Leiden runs on the touched subgraph; the untouched cluster keeps its rows."""
        from lilbee.core.config import CONCEPT_NODES_TABLE

        mock_leiden.side_effect = _connected_components
        store, graph = self._seeded_graph()
        graph.rebuild_clusters()
        before = {
            r["concept"]: r["cluster_id"]
            for r in store.open_table(CONCEPT_NODES_TABLE).search().to_list()
        }
        _write(graph, graph.build_concept_records([("c.md", 0)], [["alpha", "beta"]]))

        graph.rebuild_clusters(added=["c.md"])

        touched_edges = mock_leiden.call_args.args[0]
        assert {c for row in touched_edges for c in (row["source"], row["target"])} == {
            "alpha",
            "beta",
        }
        after = {
            r["concept"]: r["cluster_id"]
            for r in store.open_table(CONCEPT_NODES_TABLE).search().to_list()
        }
        assert after["gamma"] == before["gamma"] and after["delta"] == before["delta"]

    @staticmethod
    def _node_map(store):
        from lilbee.core.config import CONCEPT_NODES_TABLE

        return {
            r["concept"]: r["cluster_id"]
            for r in store.open_table(CONCEPT_NODES_TABLE).search().to_list()
        }

    @staticmethod
    def _edge_map(store):
        from lilbee.core.config import CONCEPT_EDGES_TABLE

        return {
            (r["source"], r["target"]): r["weight"]
            for r in store.open_table(CONCEPT_EDGES_TABLE).search().to_list()
        }

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_missing_nodes_table_falls_back_to_full_rebuild(self, mock_leiden, cg, mock_svc):
        """No stored clustering to merge into: the named sources still get a full pass."""
        import pyarrow as pa

        from lilbee.core.config import CHUNK_CONCEPTS_TABLE, CONCEPT_NODES_TABLE

        cc_tbl = MagicMock()
        cc_tbl.to_arrow.return_value = pa.table(
            {
                "source_id": ["a.md", "a.md", "b.md", "b.md"],
                "chunk_index": [0, 0, 0, 0],
                "concept": ["alpha", "beta", "gamma", "delta"],
            }
        )

        def side(name):
            if name == CHUNK_CONCEPTS_TABLE:
                return cc_tbl
            if name == CONCEPT_NODES_TABLE:
                return None
            return MagicMock()

        mock_svc.store.open_table.side_effect = side
        mock_leiden.side_effect = _connected_components

        cg.rebuild_clusters(added=["a.md"])

        [edges] = [call.args[0] for call in mock_leiden.call_args_list]
        assert {(r["source"], r["target"]) for r in edges} == {
            ("alpha", "beta"),
            ("delta", "gamma"),
        }

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_empty_nodes_table_falls_back_to_full_rebuild(self, mock_leiden, mock_svc):
        """A present-but-empty nodes table is a cold start, not a merge base."""
        from lilbee.core.config import CONCEPT_NODES_TABLE

        mock_leiden.side_effect = _connected_components
        store, graph = self._seeded_graph()
        store.clear_table(CONCEPT_NODES_TABLE, "concept IS NOT NULL")

        graph.rebuild_clusters(added=["a.md"])

        [edges] = [call.args[0] for call in mock_leiden.call_args_list]
        assert {(r["source"], r["target"]) for r in edges} == {
            ("alpha", "beta"),
            ("delta", "gamma"),
        }

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_missing_chunk_concepts_map_is_a_noop(self, mock_leiden, cg, mock_svc):
        """No map, no stats: like the full pass, the scoped pass changes nothing."""
        import pyarrow as pa

        from lilbee.core.config import CONCEPT_NODES_TABLE

        nodes_tbl = MagicMock()
        nodes_tbl.to_arrow.return_value = pa.table(
            {"concept": ["alpha"], "cluster_id": [0], "degree": [1]}
        )
        mock_svc.store.open_table.side_effect = lambda name: (
            nodes_tbl if name == CONCEPT_NODES_TABLE else None
        )

        cg.rebuild_clusters(added=["a.md"])

        mock_leiden.assert_not_called()
        mock_svc.store.clear_and_add.assert_not_called()

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_updated_sources_sweep_orphaned_concepts(self, mock_leiden, mock_svc):
        """An update that drops every concept orphans its nodes; the sweep clears them."""
        mock_leiden.side_effect = _connected_components
        store, graph = self._seeded_graph()
        graph.rebuild_clusters()
        before = self._node_map(store)
        store.delete_by_source("a.md", SourceType.DOCUMENT)
        mock_leiden.reset_mock()

        graph.rebuild_clusters(updated=["a.md"])

        mock_leiden.assert_not_called()
        after = self._node_map(store)
        assert set(after) == {"gamma", "delta"}
        assert after["gamma"] == before["gamma"] and after["delta"] == before["delta"]

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_added_conceptless_sources_are_a_noop(self, mock_leiden, mock_svc):
        """A pure add carrying no concepts has no community to recluster."""
        mock_leiden.side_effect = _connected_components
        store, graph = self._seeded_graph()
        graph.rebuild_clusters()
        nodes_before = self._node_map(store)
        edges_before = self._edge_map(store)
        mock_leiden.reset_mock()

        graph.rebuild_clusters(added=["ghost.md"])

        mock_leiden.assert_not_called()
        assert self._node_map(store) == nodes_before
        assert self._edge_map(store) == edges_before

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_updated_sources_keep_live_concepts(self, mock_leiden, mock_svc):
        """An update that keeps its concepts reclusters normally; the sweep is empty."""
        mock_leiden.side_effect = _connected_components
        store, graph = self._seeded_graph()
        graph.rebuild_clusters()
        before = self._node_map(store)

        graph.rebuild_clusters(updated=["a.md"])

        after = self._node_map(store)
        assert set(after) == set(before)
        assert after["gamma"] == before["gamma"] and after["delta"] == before["delta"]
        assert after["alpha"] == after["beta"] != before["alpha"]

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_affected_pairs_below_chance_clear_only_their_region(self, mock_leiden, mock_svc):
        """Touched pairs at/below chance dissolve their region; the rest of the graph stands."""
        from lilbee.data.store import Store

        store = Store(cfg)
        graph = ConceptGraph(cfg, store)
        chunks = [("g0.md", 0), ("g1.md", 0), ("s.md", 0), ("t.md", 0)]
        concepts = [["g", "d"], ["g", "d"], ["s"], ["t"]]
        _write(graph, graph.build_concept_records(chunks, concepts))
        calls = 0

        def fake_leiden(edge_rows):
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"g": 1, "d": 1}, {"g": 1, "d": 1}
            return _connected_components(edge_rows)

        mock_leiden.side_effect = fake_leiden
        graph.rebuild_clusters()
        assert self._node_map(store) == {"g": 1, "d": 1}
        mock_leiden.reset_mock()
        _write(graph, graph.build_concept_records([("c1.md", 0), ("c2.md", 0)], [["s"], ["t"]]))

        graph.rebuild_clusters(added=["c1.md", "c2.md"])

        mock_leiden.assert_not_called()
        assert self._node_map(store) == {"g": 1, "d": 1}

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_cross_boundary_pairs_keep_outside_nodes_in_place(self, mock_leiden, mock_svc):
        """Cross pairs join the subgraph for attraction but keep their old clusters."""
        from lilbee.data.store import Store

        store = Store(cfg)
        graph = ConceptGraph(cfg, store)
        chunks = [("a.md", 0), ("a.md", 1), ("b.md", 0), ("b.md", 1)]
        concepts = [
            ["alpha", "beta", "omega", "zeta"],
            ["alpha", "beta"],
            ["gamma", "delta"],
            ["gamma", "delta"],
        ]
        _write(graph, graph.build_concept_records(chunks, concepts))
        seed_partition = {
            "alpha": 0,
            "beta": 0,
            "gamma": 1,
            "delta": 1,
            "omega": 9,
            "zeta": 9,
        }
        calls = 0

        def fake_leiden(edge_rows):
            nonlocal calls
            calls += 1
            if calls == 1:
                return dict(seed_partition), dict.fromkeys(seed_partition, 1)
            return _connected_components(edge_rows)

        mock_leiden.side_effect = fake_leiden
        graph.rebuild_clusters()
        _write(graph, graph.build_concept_records([("c.md", 0)], [["alpha", "beta"]]))

        graph.rebuild_clusters(added=["c.md"])

        [edges] = [call.args[0] for call in mock_leiden.call_args_list[1:]]
        assert {(r["source"], r["target"]) for r in edges} == {
            ("alpha", "beta"),
            ("alpha", "omega"),
            ("alpha", "zeta"),
            ("beta", "omega"),
            ("beta", "zeta"),
        }
        after = self._node_map(store)
        assert after["alpha"] == after["beta"] == 10
        assert after["gamma"] == after["delta"] == 1
        assert after["omega"] == after["zeta"] == 9

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_brand_new_concepts_join_as_a_fresh_community(self, mock_leiden, mock_svc):
        """Per-file appends land unclustered; the merge absorbs them with their cluster."""
        mock_leiden.side_effect = _connected_components
        store, graph = self._seeded_graph()
        graph.rebuild_clusters()
        old_max = max(self._node_map(store).values())
        _write(graph, graph.build_concept_records([("c.md", 0)], [["new1", "new2"]]))

        graph.rebuild_clusters(added=["c.md"])

        [edges] = [call.args[0] for call in mock_leiden.call_args_list[1:]]
        assert {(r["source"], r["target"]) for r in edges} == {
            ("alpha", "beta"),
            ("new1", "new2"),
        }
        after = self._node_map(store)
        assert after["alpha"] == after["beta"] > old_max
        assert after["new1"] == after["new2"] > old_max
        assert len(after) == 6

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_touched_concepts_outside_every_cluster_rejoin(self, mock_leiden, mock_svc):
        """Touched concepts with no stored rows are partitioned fresh and re-added."""
        from lilbee.core.config import CONCEPT_NODES_TABLE

        mock_leiden.side_effect = _connected_components
        store, graph = self._seeded_graph()
        graph.rebuild_clusters()
        store.clear_table(CONCEPT_NODES_TABLE, "concept IN ('alpha', 'beta')")
        _write(graph, graph.build_concept_records([("c.md", 0)], [["alpha", "beta"]]))
        # The append re-adds unclustered rows; drop them so the touched pair is
        # genuinely outside every stored cluster.
        store.clear_table(CONCEPT_NODES_TABLE, "concept IN ('alpha', 'beta')")

        graph.rebuild_clusters(added=["c.md"])

        [edges] = [call.args[0] for call in mock_leiden.call_args_list[1:]]
        assert [(r["source"], r["target"]) for r in edges] == [("alpha", "beta")]
        after = self._node_map(store)
        assert after["alpha"] == after["beta"] > after["gamma"]
        assert after["gamma"] == after["delta"]
        assert len(after) == 4

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_incremental_matches_full_rebuild_on_a_partial_add(self, mock_leiden, mock_svc):
        """Same partition structure and affected weights; untouched weights stay stale."""
        mock_leiden.side_effect = _connected_components
        store, graph = self._seeded_graph()
        graph.rebuild_clusters()
        stale_weight = self._edge_map(store)[("delta", "gamma")]
        _write(graph, graph.build_concept_records([("c.md", 0)], [["alpha", "beta"]]))

        graph.rebuild_clusters(added=["c.md"])
        inc_nodes, inc_edges = self._node_map(store), self._edge_map(store)
        graph.rebuild_clusters()
        full_nodes, full_edges = self._node_map(store), self._edge_map(store)

        assert set(inc_nodes) == set(full_nodes)
        assert _comembership(inc_nodes) == _comembership(full_nodes)
        assert inc_edges[("alpha", "beta")] == full_edges[("alpha", "beta")]
        assert inc_edges[("delta", "gamma")] == stale_weight
        assert full_edges[("delta", "gamma")] != stale_weight

    @patch("lilbee.retrieval.concepts.graph._leiden_partition")
    def test_empty_batch_map_with_existing_keys_falls_back_to_full_rebuild(
        self, mock_leiden, mock_svc
    ):
        """An empty batch map over existing keys means the lookup failed: run a full pass."""
        mock_leiden.side_effect = _connected_components
        store, graph = self._seeded_graph()
        graph.rebuild_clusters()
        _write(graph, graph.build_concept_records([("c.md", 0)], [["alpha", "beta"]]))

        with patch.object(ConceptGraph, "_chunk_concepts_batch", return_value={}):
            graph.rebuild_clusters(added=["c.md"])

        [edges] = [call.args[0] for call in mock_leiden.call_args_list[1:]]
        assert {(r["source"], r["target"]) for r in edges} == {
            ("alpha", "beta"),
            ("delta", "gamma"),
        }
        assert set(self._node_map(store)) == {"alpha", "beta", "gamma", "delta"}


class TestGetGraph:
    def test_returns_true_when_enabled(self, cg, mock_svc):
        mock_svc.store.open_table.return_value = MagicMock()
        cfg.concept_graph = True
        assert cg.get_graph() is True

    def test_returns_false_when_disabled(self, cg):
        cfg.concept_graph = False
        assert cg.get_graph() is False

    def test_returns_false_when_no_tables(self, cg, mock_svc):
        mock_svc.store.open_table.return_value = None
        cfg.concept_graph = True
        assert cg.get_graph() is False


class TestResetGraph:
    def test_clears_nlp_cache(self, cg):
        """reset_nlp_cache clears the spaCy model cache."""
        cg._nlp = MagicMock()
        cg.reset_nlp_cache()
        assert cg._nlp is None


class TestComputePmi:
    def test_basic_ppmi(self):
        from collections import Counter

        from lilbee.retrieval.concepts.community import _compute_pmi

        cooccurrences = Counter({("a", "b"): 5})
        concept_counts = Counter({"a": 8, "b": 6})
        pmi = _compute_pmi(cooccurrences, concept_counts, 10)
        assert ("a", "b") in pmi
        # PPMI: all values >= 0
        assert pmi[("a", "b")] >= 0.0

    def test_ppmi_discards_anticorrelated_pairs(self):
        """Anti-correlated pairs are dropped, not stored with weight 0.

        A stored 0.0 would later be floored to a positive Leiden weight,
        actively pulling pairs that co-occur less than chance into the
        same community.
        """
        from collections import Counter

        from lilbee.retrieval.concepts.community import _compute_pmi

        # a and b rarely co-occur but each appear often -> negative PMI -> dropped
        cooccurrences = Counter({("a", "b"): 1})
        concept_counts = Counter({"a": 9, "b": 9})
        pmi = _compute_pmi(cooccurrences, concept_counts, 10)
        assert ("a", "b") not in pmi

    def test_ppmi_discards_independent_pairs(self):
        """Pairs co-occurring exactly at chance (PMI == 0) carry no signal."""
        from collections import Counter

        from lilbee.retrieval.concepts.community import _compute_pmi

        # P(a,b) = 0.25 = P(a) * P(b) -> PMI exactly 0 -> dropped
        cooccurrences = Counter({("a", "b"): 1})
        concept_counts = Counter({"a": 2, "b": 2})
        pmi = _compute_pmi(cooccurrences, concept_counts, 4)
        assert ("a", "b") not in pmi

    def test_ppmi_skips_zero_count_concepts(self):
        """Concepts with zero count are skipped (avoid division by zero)."""
        from collections import Counter

        from lilbee.retrieval.concepts.community import _compute_pmi

        cooccurrences = Counter({("a", "b"): 1})
        concept_counts = Counter({"a": 0, "b": 5})
        pmi = _compute_pmi(cooccurrences, concept_counts, 10)
        assert ("a", "b") not in pmi


class TestLeidenPartition:
    def test_returns_partition_and_degrees(self):
        mock_graspologic = MagicMock()
        mock_graspologic.leiden.return_value = (0.5, {"a": 0, "b": 0, "c": 1})
        with inject_modules({"graspologic_native": mock_graspologic}):
            from lilbee.retrieval.concepts.community import _leiden_partition

            edge_rows = [
                {"source": "a", "target": "b", "weight": 2.0},
                {"source": "b", "target": "c", "weight": 1.5},
            ]
            partition, degrees = _leiden_partition(edge_rows)
            assert partition == {"a": 0, "b": 0, "c": 1}
            assert degrees["a"] == 1
            assert degrees["b"] == 2
            assert degrees["c"] == 1

    def test_clamps_low_weights(self):
        """Weights below _MIN_LEIDEN_WEIGHT are clamped up."""
        mock_graspologic = MagicMock()
        mock_graspologic.leiden.return_value = (0.5, {"a": 0, "b": 0})
        with inject_modules({"graspologic_native": mock_graspologic}):
            from lilbee.retrieval.concepts.community import _MIN_LEIDEN_WEIGHT, _leiden_partition

            edge_rows = [{"source": "a", "target": "b", "weight": 0.0}]
            _leiden_partition(edge_rows)
            call_args = mock_graspologic.leiden.call_args
            edges_passed = call_args[1]["edges"]
            assert edges_passed[0][2] == _MIN_LEIDEN_WEIGHT

    def test_passes_deterministic_seed(self):
        """Leiden is randomized; the call must pin a seed so the same edge set
        always yields the same communities."""
        mock_graspologic = MagicMock()
        mock_graspologic.leiden.return_value = (0.5, {"a": 0, "b": 0})
        with inject_modules({"graspologic_native": mock_graspologic}):
            from lilbee.retrieval.concepts.community import _LEIDEN_SEED, _leiden_partition

            _leiden_partition([{"source": "a", "target": "b", "weight": 1.0}])
            assert mock_graspologic.leiden.call_args[1]["seed"] == _LEIDEN_SEED


class TestCommunityDataclass:
    def test_community_fields(self):
        from lilbee.retrieval.concepts import Community

        c = Community(cluster_id=0, size=3, concepts=["a", "b", "c"])
        assert c.cluster_id == 0
        assert c.size == 3
        assert c.concepts == ["a", "b", "c"]

    def test_community_is_dataclass(self):
        from lilbee.retrieval.concepts import Community

        assert len(fields(Community)) == 3


class TestGetClusterSources:
    def test_returns_clusters_spanning_min_sources(self, cg, mock_svc):
        import pyarrow as pa

        nodes_table = MagicMock()
        nodes_table.to_arrow.return_value = pa.table(
            {
                "concept": ["python", "ml", "web"],
                "cluster_id": [0, 0, 1],
                "degree": [3, 2, 1],
            }
        )
        cc_table = MagicMock()
        cc_table.to_arrow.return_value = pa.table(
            {
                "source_id": ["a.md", "b.md", "c.md", "d.md"],
                "chunk_index": [0, 0, 0, 0],
                "concept": ["python", "python", "ml", "web"],
            }
        )

        def open_table(name):
            from lilbee.core.config import CHUNK_CONCEPTS_TABLE, CONCEPT_NODES_TABLE

            if name == CONCEPT_NODES_TABLE:
                return nodes_table
            if name == CHUNK_CONCEPTS_TABLE:
                return cc_table
            return None

        mock_svc.store.open_table.side_effect = open_table
        mock_svc.store.source_paths.side_effect = lambda ids: {i: f"docs/{i}" for i in ids}
        result = cg.get_cluster_sources(min_sources=3)
        assert 0 in result
        assert result[0] == {"docs/a.md", "docs/b.md", "docs/c.md"}
        assert 1 not in result

    def test_skips_orphan_concepts(self, cg, mock_svc):
        """Chunk-concepts referencing concepts not in any cluster are ignored."""
        import pyarrow as pa

        nodes_table = MagicMock()
        nodes_table.to_arrow.return_value = pa.table(
            {"concept": ["python"], "cluster_id": [0], "degree": [3]}
        )
        cc_table = MagicMock()
        cc_table.to_arrow.return_value = pa.table(
            {
                "source_id": ["a.md", "b.md"],
                "chunk_index": [0, 0],
                "concept": ["python", "orphan_concept"],
            }
        )

        def open_table(name):
            from lilbee.core.config import CHUNK_CONCEPTS_TABLE, CONCEPT_NODES_TABLE

            if name == CONCEPT_NODES_TABLE:
                return nodes_table
            if name == CHUNK_CONCEPTS_TABLE:
                return cc_table
            return None

        mock_svc.store.open_table.side_effect = open_table
        result = cg.get_cluster_sources(min_sources=1)
        assert 0 in result
        assert result[0] == {"a.md"}

    def test_returns_empty_when_no_tables(self, cg, mock_svc):
        mock_svc.store.open_table.return_value = None
        assert cg.get_cluster_sources() == {}

    def test_returns_empty_when_no_qualifying_clusters(self, cg, mock_svc):
        import pyarrow as pa

        nodes_table = MagicMock()
        nodes_table.to_arrow.return_value = pa.table(
            {"concept": ["python"], "cluster_id": [0], "degree": [1]}
        )
        cc_table = MagicMock()
        cc_table.to_arrow.return_value = pa.table(
            {"source_id": ["a.md"], "chunk_index": [0], "concept": ["python"]}
        )

        def open_table(name):
            from lilbee.core.config import CHUNK_CONCEPTS_TABLE, CONCEPT_NODES_TABLE

            if name == CONCEPT_NODES_TABLE:
                return nodes_table
            if name == CHUNK_CONCEPTS_TABLE:
                return cc_table
            return None

        mock_svc.store.open_table.side_effect = open_table
        assert cg.get_cluster_sources(min_sources=3) == {}


class TestGetClusterLabel:
    def test_returns_highest_degree_concept(self, cg, mock_svc):
        mock_table = MagicMock()
        # New implementation pushes the cluster_id filter to the DB, so
        # the mock only needs to return the rows for that cluster.
        mock_table.search.return_value.where.return_value.to_list.return_value = [
            {"concept": "python", "cluster_id": 0, "degree": 5},
            {"concept": "ml", "cluster_id": 0, "degree": 3},
        ]
        mock_svc.store.open_table.return_value = mock_table
        assert cg.get_cluster_label(0) == "python"
        # Confirm the filter was actually pushed down.
        where_args = mock_table.search.return_value.where.call_args.args[0]
        assert "cluster_id = 0" in where_args

    def test_returns_fallback_when_no_table(self, cg, mock_svc):
        mock_svc.store.open_table.return_value = None
        assert cg.get_cluster_label(42) == "cluster-42"

    def test_returns_fallback_for_unknown_cluster(self, cg, mock_svc):
        mock_table = MagicMock()
        # Unknown cluster => DB returns zero rows for the WHERE clause.
        mock_table.search.return_value.where.return_value.to_list.return_value = []
        mock_svc.store.open_table.return_value = mock_table
        assert cg.get_cluster_label(99) == "cluster-99"

    def test_returns_fallback_on_query_exception(self, cg, mock_svc):
        mock_table = MagicMock()
        mock_table.search.return_value.where.return_value.to_list.side_effect = RuntimeError(
            "query failed"
        )
        mock_svc.store.open_table.return_value = mock_table
        assert cg.get_cluster_label(7) == "cluster-7"


class TestFilterNounChunks:
    def test_filter_noun_chunks(self):
        from lilbee.retrieval.concepts.nlp import _filter_noun_chunks

        doc = _make_mock_doc(["Hello World", "a", "Good Stuff", "Hello World"])
        result = _filter_noun_chunks(doc, max_concepts=10)
        assert result == ["hello world", "good stuff"]

    def test_a_wrapped_chunk_folds_into_its_unwrapped_form(self):
        """spaCy noun chunks cross wrapped lines in PDF text. The label gate
        rejects a line break, so without collapsing first the wrapped mention
        is dropped and the concept splits or disappears."""
        from lilbee.retrieval.concepts.nlp import _filter_noun_chunks

        # The wrapped form alone: pairing it with an unwrapped one would pass
        # either way, since dropping the wrapped chunk still leaves the other.
        assert _filter_noun_chunks(_make_mock_doc(["the brake\nsystem"]), max_concepts=10) == [
            "the brake system"
        ]
        # And the two forms are one concept, not two.
        doc = _make_mock_doc(["the brake\nsystem", "the brake system"])
        assert _filter_noun_chunks(doc, max_concepts=10) == ["the brake system"]

    def test_filter_noun_chunks_max(self):
        from lilbee.retrieval.concepts.nlp import _filter_noun_chunks

        doc = _make_mock_doc(["alpha", "beta", "gamma"])
        result = _filter_noun_chunks(doc, max_concepts=2)
        assert len(result) == 2

    def test_filter_noun_chunks_rejects_structural_noise(self):
        """Direct coverage of the structural-rejection branch inside
        ``_filter_noun_chunks`` (bb-8b7s). Asserts that the module's
        own filter drops the table, page-number, and paren-prefix
        patterns even without going through ``extract_concepts``.
        """
        from lilbee.retrieval.concepts.nlp import _filter_noun_chunks

        doc = _make_mock_doc(
            [
                "| | body",
                "158 vehicle",
                "(7.0 l)",
                "-answers",
                "chevrolet caprice",
            ]
        )
        result = _filter_noun_chunks(doc, max_concepts=10)
        assert result == ["chevrolet caprice"]
