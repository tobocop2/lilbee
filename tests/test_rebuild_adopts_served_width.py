"""A forced rebuild adopts the width the embedder serves, so the rebuild the error names works."""

from __future__ import annotations

from unittest.mock import MagicMock

import lancedb
import pyarrow as pa
import pytest

from lilbee.app.services import get_services, set_services
from lilbee.core.config import META_TABLE, cfg
from lilbee.data.ingest import sync
from lilbee.data.store import Store
from lilbee.data.store.schema import _meta_schema
from lilbee.data.store.types import MemoryKind, MemoryRow
from lilbee.retrieval.embedder import Embedder
from tests.conftest import make_mock_services

OLD_WIDTH = 8
NEW_WIDTH = 16
OLD_MODEL = "ollama/old-embed:latest"
NEW_MODEL = "ollama/new-embed:latest"
TEXT = "alpha beta gamma delta " * 150


class _Engine:
    """An engine whose model answers at whatever width it is set to."""

    def __init__(self, width: int) -> None:
        self.width = width
        self.calls = 0

    def embed_token_cap(self, *, known_only: bool = False) -> int | None:
        return None

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[0.1] * self.width for _ in texts]


@pytest.fixture(autouse=True)
def isolated_cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("LILBEE_DATA", str(tmp_path / "global-data"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr("lilbee.retrieval.embedder.is_model_available", lambda *_: True)
    snapshot = cfg.model_copy()
    cfg.documents_dir = tmp_path / "docs"
    cfg.documents_dir.mkdir()
    cfg.data_root = tmp_path
    cfg.data_dir = tmp_path / "data"
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    cfg.concept_graph = False
    cfg.embedding_model = OLD_MODEL
    cfg.embedding_dim = OLD_WIDTH
    yield
    set_services(None)
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


def _use(store: Store, engine: _Engine) -> None:
    set_services(
        make_mock_services(
            store=store,
            embedder=Embedder(cfg, engine),
            worker_pool=MagicMock(),
            pool_runtime=MagicMock(),
            pool_health_ticker=MagicMock(),
        )
    )


def _memory_of_the_old_model() -> MemoryRow:
    return MemoryRow(
        id="m",
        owner="local",
        shared=False,
        kind=MemoryKind.FACT,
        source="manual",
        text="a memory",
        vector=[0.1] * OLD_WIDTH,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )


async def _index_then_swap_to_a_wider_model() -> tuple[Store, _Engine]:
    for name in ("a.txt", "b.txt"):
        (cfg.documents_dir / name).write_text(f"{name} {TEXT}", encoding="utf-8")
    engine = _Engine(OLD_WIDTH)
    store = Store(cfg)
    _use(store, engine)
    await sync(quiet=True)
    assert store.count_chunks() > 0, "setup: the first sync must index the files"
    engine.width = NEW_WIDTH
    cfg.embedding_model = NEW_MODEL
    return store, engine


async def test_a_rebuild_after_a_width_change_re_embeds_at_the_width_served():
    store, _ = await _index_then_swap_to_a_wider_model()

    result = await sync(force_rebuild=True, quiet=True)

    assert result.failed == []
    assert sorted(result.added) == ["a.txt", "b.txt"]
    assert cfg.embedding_dim == NEW_WIDTH
    meta = store.get_meta()
    assert meta is not None
    assert (meta["embedding_model"], meta["embedding_dim"]) == (cfg.embedding_model, NEW_WIDTH)
    stored = store.open_table("chunks").to_arrow()["vector"][0].as_py()
    assert len(stored) == NEW_WIDTH


async def test_a_rebuild_whose_embedder_does_not_answer_stops_with_the_index_unchanged():
    for name in ("a.txt", "b.txt"):
        (cfg.documents_dir / name).write_text(f"{name} {TEXT}", encoding="utf-8")
    engine = _Engine(OLD_WIDTH)
    store = Store(cfg)
    _use(store, engine)
    await sync(quiet=True)
    chunks = store.count_chunks()
    engine.embed = MagicMock(side_effect=RuntimeError("down"))

    with pytest.raises(RuntimeError, match="Rebuild stopped and the index is unchanged"):
        await sync(force_rebuild=True, quiet=True)

    assert cfg.embedding_dim == OLD_WIDTH
    assert store.count_chunks() == chunks


async def test_a_rebuild_after_a_model_switch_is_refused_when_the_new_model_is_missing(monkeypatch):
    store, _ = await _index_then_swap_to_a_wider_model()
    chunks = store.count_chunks()
    monkeypatch.setattr("lilbee.retrieval.embedder.is_model_available", lambda *_: False)

    with pytest.raises(RuntimeError, match="Ingest needs an embedding model"):
        await sync(force_rebuild=True, quiet=True)

    assert store.count_chunks() == chunks
    assert cfg.embedding_dim == OLD_WIDTH


async def test_a_rebuild_adopts_the_width_of_one_embed_call():
    _, engine = await _index_then_swap_to_a_wider_model()
    before = engine.calls

    embedder = Embedder(cfg, engine)
    embedder.adopt_served_width("probe")

    assert engine.calls == before + 1
    assert cfg.embedding_dim == NEW_WIDTH


def test_an_embedder_that_answers_with_no_vector_is_refused():
    class _Silent:
        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[] for _ in texts]

    with pytest.raises(ValueError, match="no vector"):
        Embedder(cfg, _Silent()).adopt_served_width("probe")

    assert cfg.embedding_dim == OLD_WIDTH


async def test_a_same_name_rebuild_drops_the_store_and_writes_it_at_the_wider_width():
    for name in ("a.txt", "b.txt"):
        (cfg.documents_dir / name).write_text(f"{name} {TEXT}", encoding="utf-8")
    engine = _Engine(OLD_WIDTH)
    store = Store(cfg)
    _use(store, engine)
    await sync(quiet=True)
    engine.width = NEW_WIDTH

    result = await sync(force_rebuild=True, quiet=True)

    assert result.failed == []
    assert cfg.embedding_model == OLD_MODEL
    meta = store.get_meta()
    assert meta is not None
    assert (meta["embedding_model"], meta["embedding_dim"]) == (OLD_MODEL, NEW_WIDTH)
    assert len(store.open_table("chunks").to_arrow()["vector"][0].as_py()) == NEW_WIDTH


async def test_a_rebuild_stopped_at_the_memory_step_puts_the_width_back(monkeypatch):
    store, _ = await _index_then_swap_to_a_wider_model()
    monkeypatch.setattr(cfg, "embedding_model", OLD_MODEL)
    store.add_memory(_memory_of_the_old_model())
    cfg.embedding_model = NEW_MODEL
    embedder = get_services().embedder
    monkeypatch.setattr(embedder, "embed_batch", MagicMock(side_effect=RuntimeError("down")))

    with pytest.raises(RuntimeError, match="Rebuild stopped and the index is unchanged"):
        await sync(force_rebuild=True, quiet=True)

    assert cfg.embedding_dim == OLD_WIDTH
    meta = store.get_meta()
    assert meta is not None
    assert meta["embedding_dim"] == OLD_WIDTH


async def test_a_new_process_reads_the_width_the_rebuild_wrote():
    from lilbee.app.settings import reconcile_embedding_dim

    store, _ = await _index_then_swap_to_a_wider_model()
    await sync(force_rebuild=True, quiet=True)
    meta = store.get_meta()
    assert meta is not None
    assert meta["embedding_dim"] == NEW_WIDTH
    cfg.embedding_dim = OLD_WIDTH  # a new process starts at the config default

    reconcile_embedding_dim()

    assert cfg.embedding_dim == NEW_WIDTH


async def test_startup_leaves_the_width_when_the_store_holds_another_model():
    from lilbee.app.settings import reconcile_embedding_dim

    store, _ = await _index_then_swap_to_a_wider_model()
    meta = store.get_meta()
    assert meta is not None
    assert (meta["embedding_model"], meta["embedding_dim"]) == (OLD_MODEL, OLD_WIDTH)
    assert cfg.embedding_model == NEW_MODEL
    cfg.embedding_dim = NEW_WIDTH  # differs from the stored width, so an adoption shows

    reconcile_embedding_dim()

    assert cfg.embedding_dim == NEW_WIDTH


def _write_meta(schema: pa.Schema, rows: list[dict[str, object]]) -> None:
    cfg.lancedb_dir.mkdir(parents=True)
    db = lancedb.connect(str(cfg.lancedb_dir))
    db.create_table(META_TABLE, pa.Table.from_pylist(rows, schema=schema))


def _meta_fields(*names: str) -> list[pa.Field]:
    return [_meta_schema().field(name) for name in names]


_ROW = {"embedding_model": OLD_MODEL, "embedding_dim": NEW_WIDTH, "updated_at": "2026-01-01"}
_WIDTH_FIELDS = ("embedding_model", "embedding_dim", "updated_at")
_TEXT_WIDTH = pa.field("embedding_dim", pa.utf8())


def test_startup_takes_the_width_of_a_meta_row_it_can_read():
    from lilbee.app.settings import reconcile_embedding_dim

    _write_meta(pa.schema(_meta_fields(*_WIDTH_FIELDS)), [_ROW])

    reconcile_embedding_dim()

    assert cfg.embedding_dim == NEW_WIDTH


@pytest.mark.parametrize(
    ("schema", "rows"),
    [
        pytest.param(pa.schema([pa.field("foo", pa.int64())]), [{"foo": 1}], id="other-columns"),
        pytest.param(
            pa.schema(_meta_fields("embedding_model", "embedding_dim")),
            [_ROW],
            id="no-updated_at",
        ),
        pytest.param(
            pa.schema(_meta_fields("embedding_dim", "updated_at")), [_ROW], id="no-embedding_model"
        ),
        pytest.param(
            pa.schema(_meta_fields("embedding_model", "updated_at")), [_ROW], id="no-embedding_dim"
        ),
        pytest.param(
            pa.schema(_meta_fields(*_WIDTH_FIELDS)),
            [{**_ROW, "embedding_dim": None}],
            id="embedding_dim-null",
        ),
        pytest.param(
            pa.schema([*_meta_fields("embedding_model", "updated_at"), _TEXT_WIDTH]),
            [{**_ROW, "embedding_dim": "wide"}],
            id="embedding_dim-text",
        ),
        pytest.param(
            pa.schema(_meta_fields(*_WIDTH_FIELDS)),
            [_ROW, {**_ROW, "updated_at": None}],
            id="updated_at-null-on-one-of-two-rows",
        ),
    ],
)
def test_startup_leaves_the_width_when_it_cannot_read_the_meta_row(schema, rows):
    from lilbee.app.settings import reconcile_embedding_dim

    _write_meta(schema, rows)

    reconcile_embedding_dim()

    assert cfg.embedding_dim == OLD_WIDTH


def test_startup_with_no_library_leaves_the_width():
    from lilbee.app.settings import reconcile_embedding_dim

    assert not cfg.lancedb_dir.exists()

    reconcile_embedding_dim()

    assert cfg.embedding_dim == OLD_WIDTH
