"""Canary vectors: the store stops search and writes when the embedder gives other vectors."""

import logging
from unittest import mock

import lancedb
import numpy as np
import pyarrow as pa
import pytest
from lancedb.db import LanceDBConnection

from lilbee.core.config import META_TABLE, cfg
from lilbee.core.health_warnings import WarningCode
from lilbee.data.store import (
    EmbeddingEngineChangedError,
    EmbeddingModelMismatchError,
    MemoryKind,
    MemoryRow,
    Store,
)
from lilbee.data.store.canary import (
    CANARY_MAX_DISTANCE,
    CANARY_TEXTS,
    CanaryProbe,
    CanaryState,
    canary_distance,
)
from lilbee.data.store.schema import _meta_schema
from lilbee.data.store.types import META_SCHEMA_VERSION, ChunkWrite
from lilbee.providers.base import ProviderError
from lilbee.runtime.lock import write_lock
from tests._silent_embedder import SilentEmbedder
from tests.test_store import _make_records

DIM = 16
T = CANARY_MAX_DISTANCE


class Engine:
    """An embedder whose canary vectors sit a set cosine distance from a fixed space."""

    def __init__(self, trigger: str = "A", distance: float = 0.0) -> None:
        self.trigger_name: str | None = trigger
        self.distance = distance
        self.moved: set[int] | None = None
        self.calls = 0
        self.failure: Exception | None = None

    def trigger(self) -> str | None:
        return self.trigger_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        out = []
        for i, _ in enumerate(texts):
            rng = np.random.default_rng(i)
            base = rng.normal(size=DIM)
            base /= np.linalg.norm(base)
            other = rng.normal(size=DIM)
            other -= other.dot(base) * base
            other /= np.linalg.norm(other)
            d = self.distance if self.moved is None or i in self.moved else 0.0
            cos = 1.0 - d
            out.append((cos * base + np.sqrt(1.0 - cos * cos) * other).tolist())
        return out

    def probe(self) -> CanaryProbe:
        return CanaryProbe(embed=self.embed, trigger=self.trigger)


@pytest.fixture()
def test_config(tmp_path):
    return cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb_canary"})


@pytest.fixture()
def engine():
    return Engine()


@pytest.fixture()
def store(test_config, engine):
    return Store(test_config, canary_probe=engine.probe())


def _records_of(source):
    return [{**record, "source": source} for record in _make_records()]


def _reopen(test_config, engine):
    """A new process over the same library: a new store, no verdict in memory."""
    return Store(test_config, canary_probe=engine.probe())


def _memory(config, axis=0):
    vec = [0.0] * config.embedding_dim
    vec[axis] = 1.0
    return MemoryRow(
        id=f"m{axis}",
        owner="local",
        shared=False,
        kind=MemoryKind.FACT,
        source="manual",
        text="fact",
        vector=vec,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )


class TestCanaryDistance:
    def test_identical_vectors_are_at_distance_zero(self):
        vectors = Engine().embed(list(CANARY_TEXTS))

        assert canary_distance(vectors, vectors) == pytest.approx(0.0, abs=1e-9)

    def test_the_largest_distance_of_any_canary_decides(self):
        base = Engine()
        moved = Engine(distance=0.2)
        moved.moved = {4}

        distance = canary_distance(base.embed(list(CANARY_TEXTS)), moved.embed(list(CANARY_TEXTS)))

        assert distance == pytest.approx(0.2, abs=1e-6)

    def test_there_are_twelve_canaries(self):
        assert len(CANARY_TEXTS) == 12
        assert len(set(CANARY_TEXTS)) == 12


class TestBaseline:
    def test_the_first_write_stores_a_verified_baseline(self, store, engine):
        store.add_chunks(_make_records())

        state = store.canary_state()

        assert state is not None
        assert state.verified is True
        assert state.trigger == "A"
        assert len(state.vectors) == len(CANARY_TEXTS)

    def test_the_same_embedder_embeds_no_canary(self, store, test_config, engine):
        store.add_chunks(_make_records())
        engine.calls = 0

        assert store.canary_mismatch() is None
        assert _reopen(test_config, engine).canary_mismatch() is None
        assert engine.calls == 0

    def test_a_store_with_no_probe_never_checks(self, test_config):
        plain = Store(test_config)
        plain.add_chunks(_make_records())

        assert plain.canary_state() is None
        assert plain.canary_mismatch() is None

    def test_an_embedder_with_no_trigger_is_not_checked(self, store, engine):
        store.add_chunks(_make_records())
        engine.trigger_name = None
        engine.calls = 0

        assert store.canary_mismatch() is None
        assert engine.calls == 0

    def test_a_baseline_of_another_length_is_no_baseline(self, store, test_config):
        store.add_chunks(_make_records())
        with write_lock():
            store._write_meta_unlocked(
                embedding_model=test_config.embedding_model,
                embedding_dim=test_config.embedding_dim,
                canary=CanaryState([[1.0, 0.0]], "A", True),
            )

        assert store.canary_state() is None

    def test_a_meta_rewrite_keeps_the_baseline(self, store, test_config):
        store.add_chunks(_make_records())
        before = store.canary_state()

        with write_lock():
            store._write_meta_unlocked(
                embedding_model=test_config.embedding_model,
                embedding_dim=test_config.embedding_dim,
            )

        assert store.canary_state() == before

    def test_an_embedder_that_is_down_at_the_first_write_leaves_no_baseline(
        self, test_config, engine
    ):
        engine.failure = ProviderError("down")
        down = _reopen(test_config, engine)

        down.add_chunks(_make_records())

        assert down.get_meta() is not None
        assert down.canary_state() is None


def _batch(records):
    return [ChunkWrite("a.md", "h", records, needs_cleanup=False)]


FIRST_WRITES = {
    "add_chunks": lambda store: store.add_chunks(_make_records()),
    "replace_chunks": lambda store: store.replace_chunks("doc0.md", "raw", _records_of("doc0.md")),
    "write_chunks_batch": lambda store: store.write_chunks_batch(_batch(_records_of("a.md"))),
    "add_memory": lambda store: store.add_memory(_memory(store._config)),
}


class TestFirstWrite:
    """The write that makes the meta row embeds the canaries after it released the lock."""

    @pytest.mark.parametrize("write", FIRST_WRITES.values(), ids=FIRST_WRITES)
    def test_an_exit_does_not_wait_for_an_embedder_that_never_answers(self, test_config, write):
        silent = SilentEmbedder()
        store = Store(test_config, canary_probe=CanaryProbe(embed=silent, trigger=lambda: "A"))

        assert silent.exit_ends_during(lambda: write(store))
        assert store.get_meta()["embedding_model"] == test_config.embedding_model
        assert store.canary_state() is None

    def test_an_exit_does_not_wait_for_the_stamp_of_an_old_library(self, test_config):
        plain = Store(test_config)
        plain.add_chunks(_make_records())
        plain.get_db().drop_table(META_TABLE)
        silent = SilentEmbedder()
        store = Store(test_config, canary_probe=CanaryProbe(embed=silent, trigger=lambda: "A"))

        assert silent.exit_ends_during(store.initialize_meta_if_legacy)
        assert store.get_meta()["embedding_model"] == test_config.embedding_model
        assert store.canary_state() is None

    def test_the_stamp_of_an_old_library_stores_an_unverified_baseline(self, test_config, engine):
        plain = Store(test_config)
        plain.add_chunks(_make_records())
        plain.get_db().drop_table(META_TABLE)
        store = _reopen(test_config, engine)

        assert store.initialize_meta_if_legacy() is True
        assert store.canary_state().verified is False

    @pytest.mark.parametrize("write", FIRST_WRITES.values(), ids=FIRST_WRITES)
    def test_the_canaries_are_embedded_once(self, store, engine, write):
        write(store)
        engine.trigger_name = "B"
        write(store)

        assert store.canary_state().verified is True
        # One call for the baseline, one for the check of the changed trigger.
        assert engine.calls == 2

    @pytest.mark.parametrize(
        "write",
        [
            lambda store: store.add_chunks([]),
            lambda store: store.replace_chunks("doc0.md", "raw", []),
            lambda store: store.write_chunks_batch(_batch([])),
        ],
        ids=["add_chunks", "replace_chunks", "write_chunks_batch"],
    )
    def test_a_write_of_no_chunks_embeds_no_canary(self, store, engine, write):
        write(store)

        assert engine.calls == 0
        assert store.get_meta() is None

    def test_an_embedder_with_no_trigger_makes_a_row_without_a_baseline(self, store, engine):
        engine.trigger_name = None

        store.add_chunks(_make_records())

        assert engine.calls == 0
        assert store.get_meta() is not None
        assert store.canary_state() is None

    def test_a_model_change_while_the_canaries_embed_leaves_the_row_without_a_baseline(
        self, test_config, engine
    ):
        """The row names the model of its rows, and the next check of that model adds a baseline."""
        first = test_config.embedding_model

        def embed(texts):
            if engine.calls == 0:
                test_config.embedding_model = "acme/other-GGUF/other.gguf"
            return engine.embed(texts)

        store = Store(test_config, canary_probe=CanaryProbe(embed=embed, trigger=engine.trigger))
        store.add_chunks(_make_records())

        assert engine.calls == 1
        assert store.get_meta()["embedding_model"] == first
        assert store.canary_state() is None

        test_config.embedding_model = first
        assert store.canary_mismatch() is None
        assert store.canary_state().trigger == "A"

    @pytest.mark.parametrize("failure", [OSError("refused"), ValueError("bad reply")], ids=repr)
    def test_a_baseline_that_fails_does_not_fail_the_write(self, store, engine, failure):
        engine.failure = failure

        store.add_chunks(_make_records())

        assert store.has_chunks()
        assert store.get_meta() is not None
        assert store.canary_state() is None

    def test_a_baseline_that_cannot_be_stored_does_not_fail_the_write(self, store, caplog):
        with mock.patch.object(store, "_takes_baseline", side_effect=OSError("disk full")):
            store.add_chunks(_make_records())

        assert store.has_chunks()
        assert store.canary_state() is None
        assert "No canary baseline was stored" in caplog.text

    def test_a_library_that_is_reset_while_the_canaries_embed_gets_no_row(
        self, test_config, engine
    ):
        def embed(texts):
            Store(test_config).drop_all()
            return engine.embed(texts)

        store = Store(test_config, canary_probe=CanaryProbe(embed=embed, trigger=engine.trigger))
        store.add_chunks(_make_records())

        assert store.get_meta() is None

    def test_a_library_that_another_model_took_meanwhile_keeps_its_row(self, test_config, engine):
        other_config = test_config.model_copy(
            update={"embedding_model": "acme/other-GGUF/other.gguf"}
        )

        def embed(texts):
            other = Store(other_config)
            other.drop_all()
            other.add_chunks(_make_records())
            return engine.embed(texts)

        store = Store(test_config, canary_probe=CanaryProbe(embed=embed, trigger=engine.trigger))
        store.add_chunks(_make_records())

        assert store.get_meta()["embedding_model"] == other_config.embedding_model
        assert store.canary_state() is None

    def test_a_baseline_that_another_writer_stored_meanwhile_stays(self, test_config, engine):
        other = _reopen(test_config, Engine(trigger="other"))

        def embed(texts):
            other.add_chunks(_make_records())
            return engine.embed(texts)

        store = Store(test_config, canary_probe=CanaryProbe(embed=embed, trigger=engine.trigger))
        store.add_chunks(_make_records())

        assert engine.calls == 1
        assert store.canary_state().trigger == "other"

    def test_an_unverified_baseline_of_the_same_embedder_gives_way(self, test_config, engine):
        checker = _reopen(test_config, Engine(trigger="A"))

        def embed(texts):
            checker.canary_mismatch()
            assert checker.canary_state().verified is False
            return engine.embed(texts)

        store = Store(test_config, canary_probe=CanaryProbe(embed=embed, trigger=engine.trigger))
        store.add_chunks(_make_records())

        assert store.canary_state().trigger == "A"
        assert store.canary_state().verified is True

    def test_a_model_change_before_the_canaries_asks_no_embedder(self, store, engine):
        store.add_chunks([])
        store._write_meta_unlocked(embedding_model="acme/old-GGUF/old.gguf", embedding_dim=8)

        store._add_baseline(store.get_meta(), verified=True)

        assert engine.calls == 0
        assert store.canary_state() is None


class TestChangedEmbedder:
    def test_a_far_embedder_stops_search(self, store, engine):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 2 * T

        with pytest.raises(EmbeddingEngineChangedError, match="different vectors"):
            store.search([0.1] * store._config.embedding_dim)

    def test_one_canary_past_the_threshold_is_enough(self, store, engine):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance, engine.moved = "B", 4 * T, {7}

        assert store.canary_mismatch() is not None

    @pytest.mark.parametrize("factor", [0.0, 0.5, 0.98])
    def test_a_near_embedder_passes(self, store, engine, factor):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", factor * T

        assert store.canary_mismatch() is None

    @pytest.mark.parametrize("factor", [1.02, 1.5, 4.0])
    def test_a_far_embedder_stops(self, store, engine, factor):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", factor * T

        assert store.canary_mismatch() is not None

    def test_a_pass_is_remembered_by_the_next_process(self, store, test_config, engine):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 0.5 * T
        assert store.canary_mismatch() is None
        engine.calls = 0

        assert _reopen(test_config, engine).canary_mismatch() is None
        assert engine.calls == 0

    @pytest.mark.parametrize(
        "refusal", [PermissionError(13, "denied"), RuntimeError("No space left on device")]
    )
    def test_a_pass_that_cannot_be_stored_holds_for_this_process(
        self, store, test_config, engine, refusal
    ):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 0.5 * T
        with mock.patch.object(LanceDBConnection, "create_table", side_effect=refusal) as write:
            assert store.canary_mismatch() is None
            assert write.call_count == 1
            engine.calls = 0
            assert store.canary_mismatch() is None
            assert engine.calls == 0
        assert store.canary_state().trigger == "A"

        assert _reopen(test_config, engine).canary_mismatch() is None
        assert store.canary_state().trigger == "B"

    def test_a_pass_keeps_the_first_baseline(self, store, test_config, engine):
        """B passes at 0.9T and C sits 1.1T from A: C stops, though it is near B."""
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 0.9 * T
        assert store.canary_mismatch() is None

        engine.trigger_name, engine.distance = "C", 1.1 * T

        assert _reopen(test_config, engine).canary_mismatch() is not None

    def test_the_verdict_is_taken_once_per_embedder(self, store, engine):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 2 * T
        first = store.canary_mismatch()
        engine.calls = 0

        assert store.canary_mismatch() is first
        assert engine.calls == 0

    def test_a_restart_under_the_stopped_embedder_checks_again(self, store, test_config, engine):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 2 * T
        assert store.canary_mismatch() is not None
        engine.calls = 0

        assert _reopen(test_config, engine).canary_mismatch() is not None
        assert engine.calls == 1

    def test_switching_back_serves_with_no_check(self, store, test_config, engine):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 2 * T
        assert store.canary_mismatch() is not None
        engine.trigger_name, engine.distance = "A", 0.0
        engine.calls = 0

        assert _reopen(test_config, engine).canary_mismatch() is None
        assert engine.calls == 0

    def test_an_embedder_that_is_down_during_the_check_is_not_a_stop(self, store, engine):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 2 * T
        engine.failure = OSError("refused")

        assert store.canary_mismatch() is None

        engine.failure = None
        assert store.canary_mismatch() is not None

    @pytest.mark.parametrize("failure", [RuntimeError("worker died"), ValueError("NaN vector")])
    def test_an_embedder_that_fails_in_other_ways_is_not_a_stop(self, store, engine, failure):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 2 * T
        engine.failure = failure

        assert store.canary_mismatch() is None
        assert store.health_warnings() == []

    def test_a_rebuild_in_the_same_process_ends_the_stop(self, store, engine):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 2 * T
        assert store.canary_mismatch() is not None

        store.drop_all()
        store.add_chunks(_make_records())

        assert store.canary_mismatch() is None
        assert store.canary_state().trigger == "B"

    def test_a_rebuild_by_another_process_ends_the_stop_here(self, store, test_config, engine):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 2 * T
        assert store.canary_mismatch() is not None

        other = _reopen(test_config, engine)
        other.drop_all()
        other.add_chunks(_make_records())

        assert store.canary_mismatch() is None

    def test_a_swapped_engine_is_checked_again_in_the_same_process(self, store, engine):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 2 * T
        assert store.canary_mismatch() is not None
        engine.trigger_name, engine.distance = "C", 0.0

        assert store.canary_mismatch() is None

    def test_a_ratchet_write_from_a_stale_snapshot_is_refused(self, store, engine):
        store.add_chunks(_make_records())
        seen = store.get_meta()
        with write_lock():
            store._write_meta_unlocked(embedding_model="other-model", embedding_dim=DIM)

        stored = store._store_canary(seen, CanaryState([[1.0]], "B", True))

        assert stored is None
        assert store.get_meta()["embedding_model"] == "other-model"

    def test_a_ratchet_that_lost_the_race_decides_on_the_next_check(
        self, store, test_config, engine, monkeypatch
    ):
        store.add_chunks(_make_records())
        engine.trigger_name = "B"
        real = store._store_canary
        raced = []

        def race(seen, canary):
            if not raced:
                raced.append(True)
                with write_lock():
                    store._write_meta_unlocked(
                        embedding_model=seen["embedding_model"], embedding_dim=seen["embedding_dim"]
                    )
            return real(seen, canary)

        monkeypatch.setattr(store, "_store_canary", race)

        assert store.canary_mismatch() is None
        assert raced == [True]
        assert store.canary_state().trigger == "A"

        assert store.canary_mismatch() is None
        assert store.canary_state().trigger == "B"

    def test_a_rebuild_under_the_new_embedder_makes_it_the_baseline(
        self, store, test_config, engine
    ):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 2 * T
        assert store.canary_mismatch() is not None

        store.drop_all()
        rebuilt = _reopen(test_config, engine)
        rebuilt.add_chunks(_make_records())
        engine.calls = 0

        assert rebuilt.canary_mismatch() is None
        assert _reopen(test_config, engine).canary_mismatch() is None
        assert engine.calls == 0

    def test_the_stop_is_an_embedding_mismatch_that_names_no_adopt_fix(self, store, engine):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 2 * T

        mismatch = store.embedding_mismatch()

        assert isinstance(mismatch, EmbeddingModelMismatchError)
        assert mismatch.dims_match is False
        assert mismatch.describe().adoptable is False
        assert "no verified baseline" not in str(mismatch)

    def test_the_embedder_name_check_comes_first(self, store, test_config, engine):
        store.add_chunks(_make_records())
        test_config.embedding_model = "acme/other-GGUF/other.gguf"
        engine.trigger_name, engine.distance = "B", 2 * T
        engine.calls = 0

        mismatch = store.embedding_mismatch()

        assert not isinstance(mismatch, EmbeddingEngineChangedError)
        assert engine.calls == 0

    def test_a_write_under_another_embedder_name_is_refused_before_any_canary(
        self, store, test_config, engine
    ):
        store.add_chunks(_make_records())
        before = store.open_table("chunks").count_rows()
        test_config.embedding_model = "acme/other-GGUF/other.gguf"
        engine.calls = 0

        with pytest.raises(EmbeddingModelMismatchError, match=r"other\.gguf"):
            store.add_chunks(_make_records())

        assert store.open_table("chunks").count_rows() == before
        assert engine.calls == 0

    def test_a_name_change_after_the_first_check_is_refused_under_the_write_lock(
        self, store, test_config, monkeypatch
    ):
        store.add_chunks(_make_records())
        before = store.open_table("chunks").count_rows()

        def change_name_after_the_check() -> None:
            test_config.embedding_model = "acme/other-GGUF/other.gguf"

        monkeypatch.setattr(store, "_ensure_embedding_servable", change_name_after_the_check)

        with pytest.raises(EmbeddingModelMismatchError, match=r"other\.gguf"):
            store.add_chunks(_make_records())

        assert store.open_table("chunks").count_rows() == before


class TestGates:
    @pytest.fixture()
    def stopped(self, store, engine):
        store.add_chunks(_make_records())
        before = store.open_table("chunks").count_rows()
        engine.trigger_name, engine.distance = "B", 2 * T
        return store, before

    def test_add_chunks_stops(self, stopped):
        store, before = stopped

        with pytest.raises(EmbeddingEngineChangedError):
            store.add_chunks(_make_records())

        assert store.open_table("chunks").count_rows() == before

    def test_replace_chunks_stops(self, stopped):
        store, before = stopped

        with pytest.raises(EmbeddingEngineChangedError):
            store.replace_chunks("doc0.md", "raw", _make_records())

        assert store.open_table("chunks").count_rows() == before

    def test_a_batched_write_stops(self, stopped):
        store, before = stopped
        item = ChunkWrite("new.md", "hash", _records_of("new.md"), needs_cleanup=False)

        with pytest.raises(EmbeddingEngineChangedError):
            store.write_chunks_batch([item])

        assert store.open_table("chunks").count_rows() == before

    def test_a_memory_write_stops(self, stopped):
        store, _ = stopped

        with pytest.raises(EmbeddingEngineChangedError):
            store.add_memory(_memory(store._config))

        assert store.open_table("_memories") is None

    def test_memory_search_stops(self, store, engine):
        store.add_memory(_memory(store._config))
        engine.trigger_name, engine.distance = "B", 2 * T

        with pytest.raises(EmbeddingEngineChangedError):
            store.search_memories(
                _memory(store._config).vector,
                owner_predicate="owner = 'local'",
                top_k=3,
                max_distance=1.0,
            )

    def test_the_first_memory_write_stores_a_verified_baseline(self, store):
        store.add_memory(_memory(store._config))

        state = store.canary_state()

        assert state is not None
        assert state.verified is True

    def test_the_first_batched_write_stores_a_verified_baseline(self, store):
        store.write_chunks_batch(
            [ChunkWrite("a.md", "h", _records_of("a.md"), needs_cleanup=False)]
        )

        state = store.canary_state()

        assert state is not None
        assert state.verified is True


def _make_v3_library(config):
    """A library the schema 3 code wrote: its meta row holds no canary columns."""
    Store(config).add_chunks(_make_records())
    legacy = pa.schema([_meta_schema().field(n) for n in _meta_schema().names[:4]])
    row = {
        "embedding_model": config.embedding_model,
        "embedding_dim": config.embedding_dim,
        "schema_version": 3,
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    db = lancedb.connect(str(config.lancedb_dir))
    db.drop_table(META_TABLE)
    db.create_table(META_TABLE, pa.Table.from_pylist([row], schema=legacy))


class TestOldIndex:
    def test_the_first_open_stores_an_unverified_baseline_and_does_not_stop(
        self, test_config, engine, caplog
    ):
        _make_v3_library(test_config)
        old = _reopen(test_config, engine)

        with caplog.at_level(logging.WARNING):
            assert old.search([0.1] * test_config.embedding_dim) is not None

        state = old.canary_state()
        assert state is not None
        assert state.verified is False
        assert old.get_meta()["schema_version"] == META_SCHEMA_VERSION
        assert "canary check starts" in caplog.text

    def test_a_baseline_that_cannot_be_stored_waits_for_a_later_process(
        self, test_config, engine, caplog
    ):
        _make_v3_library(test_config)
        old = _reopen(test_config, engine)

        with (
            caplog.at_level(logging.WARNING),
            mock.patch.object(old, "_write_lock", side_effect=PermissionError(13, "denied")),
        ):
            assert old.canary_mismatch() is None
        assert old.canary_state() is None
        assert "canary check starts" not in caplog.text

        assert _reopen(test_config, engine).canary_mismatch() is None
        assert old.canary_state() is not None

    def test_the_second_process_embeds_no_canary(self, test_config, engine):
        _make_v3_library(test_config)
        assert _reopen(test_config, engine).canary_mismatch() is None
        engine.calls = 0

        assert _reopen(test_config, engine).canary_mismatch() is None
        assert engine.calls == 0

    def test_a_later_swap_stops_and_says_there_is_no_verified_baseline(self, test_config, engine):
        _make_v3_library(test_config)
        assert _reopen(test_config, engine).canary_mismatch() is None
        engine.trigger_name, engine.distance = "B", 2 * T

        mismatch = _reopen(test_config, engine).canary_mismatch()

        assert mismatch is not None
        assert "no verified baseline" in str(mismatch)

    def test_an_embedder_that_is_down_writes_no_baseline(self, test_config, engine):
        _make_v3_library(test_config)
        engine.failure = ProviderError("down")

        assert _reopen(test_config, engine).canary_mismatch() is None
        assert Store(test_config).get_meta()["schema_version"] == 3

    def test_an_index_with_no_meta_row_is_not_checked(self, store, engine):
        engine.calls = 0

        assert store.canary_mismatch() is None
        assert engine.calls == 0


class TestHealthWarning:
    def _engine_changes(self, store, engine):
        store.add_chunks(_make_records())
        engine.trigger_name, engine.distance = "B", 2 * T

    def _stale(self, store):
        return [
            w for w in store.health_warnings() if w.code is WarningCode.INDEX_EMBEDDING_MISMATCH
        ]

    def test_a_stop_a_search_found_is_a_health_warning_with_the_stop_message(self, store, engine):
        self._engine_changes(store, engine)
        assert store.canary_mismatch() is not None

        stale = self._stale(store)

        assert len(stale) == 1
        assert "different vectors" in stale[0].message
        assert "lilbee rebuild" in stale[0].remedy

    def test_health_embeds_no_canary_and_reports_nothing_before_a_check(self, store, engine):
        self._engine_changes(store, engine)
        engine.calls = 0

        assert self._stale(store) == []
        assert engine.calls == 0

    def test_health_stops_reporting_a_stop_once_the_engine_is_swapped_back(self, store, engine):
        self._engine_changes(store, engine)
        assert store.canary_mismatch() is not None
        engine.trigger_name = "A"

        assert self._stale(store) == []

    def test_health_stops_reporting_a_stop_once_the_library_is_dropped(self, store, engine):
        self._engine_changes(store, engine)
        assert store.canary_mismatch() is not None
        store.drop_all()

        assert self._stale(store) == []

    def test_a_store_with_no_probe_reports_no_canary_stop(self, test_config):
        bare = Store(test_config)
        bare.add_chunks(_make_records())

        assert bare.last_canary_mismatch() is None

    def test_no_change_is_no_warning(self, store):
        store.add_chunks(_make_records())

        assert self._stale(store) == []


class TestImport:
    async def test_an_import_under_a_changed_engine_stops_before_any_embedding(
        self, store, engine, monkeypatch
    ):
        from lilbee.data import export

        store.add_chunks(_make_records())
        before = store.open_table("chunks").count_rows()
        engine.trigger_name, engine.distance = "B", 2 * T

        async def embedded(*args, **kwargs):
            raise AssertionError("the import embedded page texts under the changed engine")

        monkeypatch.setattr(export, "chunk_and_embed_pages", embedded)
        row = {"source": "new.txt", "page": 1, "text": "hello", "content_type": "text"}

        with pytest.raises(EmbeddingEngineChangedError, match="lilbee rebuild"):
            await export.import_dataset(store, [row])

        assert store.open_table("chunks").count_rows() == before


class TestEngineChangedMessage:
    def test_the_message_names_the_fix(self):
        error = EmbeddingEngineChangedError(model="m", dim=8, distance=0.123, verified=True)

        assert "0.123" in str(error)
        assert "lilbee rebuild" in str(error)
        assert "earlier engine" in str(error)
        assert "verified baseline" not in str(error)


class TestWrongShapeCanaryVectors:
    @pytest.mark.parametrize(
        "vectors",
        [
            pytest.param([[1.0, 0.0] for _ in CANARY_TEXTS], id="other-dimension"),
            pytest.param([[1.0] * DIM for _ in CANARY_TEXTS[:3]], id="fewer-vectors"),
        ],
    )
    def test_vectors_of_another_shape_read_as_a_mismatch(self, store, engine, vectors):
        store.add_chunks(_make_records())
        engine.trigger_name = "B"
        store._canary_probe = CanaryProbe(embed=lambda texts: vectors, trigger=engine.trigger)

        mismatch = store.canary_mismatch()

        assert isinstance(mismatch, EmbeddingEngineChangedError)
        assert "lilbee rebuild" in str(mismatch)
        with pytest.raises(EmbeddingEngineChangedError):
            store.search([0.1] * store._config.embedding_dim)

    def test_no_vectors_is_not_a_stop(self, store, engine):
        store.add_chunks(_make_records())
        engine.trigger_name = "B"
        store._canary_probe = CanaryProbe(embed=lambda texts: [], trigger=engine.trigger)

        assert store.canary_mismatch() is None

    def test_the_distance_of_vectors_that_do_not_compare_is_the_largest_possible(self):
        assert canary_distance([[1.0, 0.0]], [[1.0, 0.0, 0.0]]) == 2.0


class TestRebuildKeepsMemoriesStopped:
    """A forced rebuild never leaves memory vectors of the old embedder behind a lifted stop."""

    @pytest.fixture()
    def rebuilt_with(self, store, engine, monkeypatch):
        from lilbee.data.ingest import pipeline

        def run(*, available=True, failure=None):
            embedder = mock.MagicMock()
            embedder.embedding_available.return_value = available
            embedder.embed_batch.side_effect = failure or (
                lambda texts: [np.eye(store._config.embedding_dim)[1] for _ in texts]
            )
            monkeypatch.setattr(pipeline, "get_services", lambda: mock.MagicMock(embedder=embedder))
            pipeline._prepare_forced_rebuild(store)

        store.add_chunks(_make_records())
        store.add_memory(_memory(store._config))
        engine.trigger_name, engine.distance = "B", 2 * T
        return run

    def _recall(self, store):
        return store.search_memories(
            _memory(store._config).vector,
            owner_predicate="owner = 'local'",
            top_k=3,
            max_distance=1.0,
        )

    def test_a_token_that_cannot_be_written_stops_the_rebuild_as_a_library_refusal(
        self, store, rebuilt_with, monkeypatch
    ):
        from lilbee.app.ingest import SYNC_REFUSALS

        def refuse(path, text):
            raise OSError("disk full")

        monkeypatch.setattr("lilbee.data.store.core.write_private_text", refuse)

        with pytest.raises(SYNC_REFUSALS, match=r"Cannot record the table reset.*disk full"):
            rebuilt_with()

        assert store.has_chunks()
        assert store.get_meta() is not None

    def test_an_embedder_that_is_down_stops_the_rebuild_before_it_drops_anything(
        self, store, rebuilt_with
    ):
        with pytest.raises(RuntimeError, match="embedding model is not available"):
            rebuilt_with(available=False)

        assert store.has_chunks()
        assert store.get_meta() is not None
        with pytest.raises(EmbeddingEngineChangedError):
            self._recall(store)

    def test_an_embedder_that_fails_stops_the_rebuild_before_it_drops_anything(
        self, store, rebuilt_with
    ):
        with pytest.raises(RuntimeError, match="worker died"):
            rebuilt_with(failure=ProviderError("worker died"))

        assert store.has_chunks()
        assert store.get_meta() is not None
        with pytest.raises(EmbeddingEngineChangedError):
            self._recall(store)

    def test_a_rebuild_with_a_working_embedder_gives_the_memories_new_vectors(
        self, store, rebuilt_with
    ):
        rebuilt_with()

        assert not store.has_chunks()
        assert store.get_meta()["embedding_model"] == store._config.embedding_model
        assert store.canary_state().verified is True
        old = store.search_memories(
            _memory(store._config).vector,
            owner_predicate="owner = 'local'",
            top_k=3,
            max_distance=0.1,
        )
        assert old == []
        store.add_chunks(_make_records())
        recalled = store.search_memories(
            np.eye(store._config.embedding_dim)[1].tolist(),
            owner_predicate="owner = 'local'",
            top_k=3,
            max_distance=0.1,
        )
        assert [m.text for m in recalled] == ["fact"]
        assert store.search([0.1] * store._config.embedding_dim)

    def test_an_in_place_rebuild_re_embeds_the_memories_and_keeps_the_index(
        self, store, engine, rebuilt_with
    ):
        engine.trigger_name = None

        rebuilt_with()

        assert store.has_chunks()
        recalled = store.search_memories(
            np.eye(store._config.embedding_dim)[1].tolist(),
            owner_predicate="owner = 'local'",
            top_k=3,
            max_distance=0.1,
        )
        assert [m.text for m in recalled] == ["fact"]

    def test_a_rebuild_with_no_memories_needs_no_embedder(self, store, engine, rebuilt_with):
        store.delete_memory("m0", owner="local")

        rebuilt_with(available=False)

        assert not store.has_chunks()


def _rewrite_meta(store, config, **kwargs):
    with write_lock():
        store._write_meta_unlocked(
            embedding_model=config.embedding_model,
            embedding_dim=config.embedding_dim,
            **kwargs,
        )


def _killed_before_commit():
    """Every step of a rewrite that follows its first destructive step dies."""
    return (
        mock.patch.object(
            lancedb.db.LanceDBConnection, "create_table", side_effect=RuntimeError("killed")
        ),
        mock.patch.object(lancedb.table.LanceTable, "add", side_effect=RuntimeError("killed")),
    )


class TestMetaReplaceHasNoGap:
    """A process killed in the middle of a meta rewrite leaves the old table, not none."""

    @pytest.fixture(params=["old columns", "current columns"])
    def library(self, request, test_config, engine):
        """A library whose meta table holds the old four columns, or all seven."""
        if request.param == "old columns":
            _make_v3_library(test_config)
        else:
            Store(test_config, canary_probe=engine.probe()).add_chunks(_make_records())
        return _reopen(test_config, engine)

    def test_a_kill_during_the_rewrite_leaves_the_meta_table_and_its_row(
        self, library, test_config
    ):
        before = library.get_meta()
        assert before is not None
        killed_create, killed_add = _killed_before_commit()

        with killed_create, killed_add, pytest.raises(RuntimeError, match="killed"):
            _rewrite_meta(library, test_config, canary=CanaryState([[0.5]] * 12, "A", True))

        assert Store(test_config).get_meta() == before

    def test_a_kill_during_the_rewrite_leaves_the_baseline(self, test_config, engine):
        Store(test_config, canary_probe=engine.probe()).add_chunks(_make_records())
        store = _reopen(test_config, engine)
        before = store.canary_state()
        assert before is not None
        killed_create, killed_add = _killed_before_commit()

        with killed_create, killed_add, pytest.raises(RuntimeError, match="killed"):
            _rewrite_meta(store, test_config)

        assert Store(test_config).canary_state() == before

    def test_a_rewrite_commits_a_new_version_of_the_same_table(self, store, test_config):
        store.add_chunks(_make_records())
        versions = len(store.open_table(META_TABLE).list_versions())

        _rewrite_meta(store, test_config)

        assert len(store.open_table(META_TABLE).list_versions()) == versions + 1
        assert store.open_table(META_TABLE).count_rows() == 1

    def test_a_rewrite_of_old_columns_keeps_the_new_baseline_and_the_identity(
        self, test_config, engine
    ):
        _make_v3_library(test_config)
        old = _reopen(test_config, engine)
        baseline = CanaryState([[0.5, 0.25]] * len(CANARY_TEXTS), "A", True)

        _rewrite_meta(old, test_config, canary=baseline)

        meta = old.get_meta()
        assert meta["embedding_model"] == test_config.embedding_model
        assert meta["embedding_dim"] == test_config.embedding_dim
        assert meta["schema_version"] == META_SCHEMA_VERSION
        assert old.canary_state() == baseline
        assert old.open_table(META_TABLE).schema.names == _meta_schema().names
        assert old.open_table(META_TABLE).count_rows() == 1

    def test_a_rewrite_with_the_current_columns_keeps_the_baseline(self, store, test_config):
        store.add_chunks(_make_records())
        before = store.canary_state()
        assert before is not None
        embedding_model = store.get_meta()["embedding_model"]

        _rewrite_meta(store, test_config)

        assert store.canary_state() == before
        assert store.get_meta()["embedding_model"] == embedding_model
        assert store.open_table(META_TABLE).count_rows() == 1
