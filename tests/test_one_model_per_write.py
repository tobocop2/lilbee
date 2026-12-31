"""A vector is stored under the name of the model that made it, also when the setting moves."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from unittest.mock import MagicMock

import numpy as np
import pytest

from lilbee.app import services as svc_mod
from lilbee.app.memory import remember
from lilbee.app.services import follow_config_long_running, get_services, set_services
from lilbee.core.config import CHUNKS_TABLE, MEMORIES_TABLE, active_config, cfg
from lilbee.core.config.context import (
    config_scope,
    one_config_scope,
    published_config_scope,
    request_config_scope,
)
from lilbee.core.config.model import published_config
from lilbee.core.vectors import Vector
from lilbee.data.export import import_dataset
from lilbee.data.ingest import SyncResult, sync
from lilbee.data.store import EmbeddingModelMismatchError, Store
from lilbee.data.store.canary import CANARY_TEXTS, CanaryProbe
from lilbee.providers.base import EmbeddingModelChangedError
from lilbee.retrieval.embedder import Embedder
from lilbee.wiki.page import index_wiki_page
from tests.conftest import make_mock_services

ONE, TWO = "ollama/one-embed:latest", "ollama/two-embed:latest"
WIDTH = 8
TEXT = "The green tea of Kyushu has a curled leaf. " * 12


class _Models:
    """Two models of one width, each with an axis of its own, asked by the caller's setting."""

    def __init__(self) -> None:
        self.move_during: Callable[[list[str]], bool] = lambda _texts: False
        self.batches: list[list[str]] = []

    def embed_token_cap(self, *, known_only: bool = False) -> int | None:
        return None

    def embed(self, texts: list[str]) -> list[Vector]:
        model = active_config().embedding_model
        self.batches.append(texts)
        if self.move_during(texts):
            self.move_during = lambda _texts: False
            _choose(TWO)
        axis = (ONE, TWO).index(model)
        return [np.eye(WIDTH, dtype=np.float32)[axis] for _ in texts]


def _choose(model: str) -> None:
    """Change the setting the way another request does: the pin of this caller stays."""
    with published_config_scope():
        cfg.embedding_model = model


def _of_the_canaries(texts: list[str]) -> bool:
    return CANARY_TEXTS[0] in texts


def _of_the_text(texts: list[str]) -> bool:
    return any("Kyushu" in text for text in texts)


@pytest.fixture(autouse=True)
def isolated_cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("LILBEE_DATA", str(tmp_path / "global-data"))
    monkeypatch.setattr("lilbee.retrieval.embedder.is_model_available", lambda *_: True)
    snapshot = cfg.model_copy()
    cfg.documents_dir = tmp_path / "docs"
    cfg.documents_dir.mkdir()
    cfg.data_root = tmp_path
    cfg.data_dir = tmp_path / "data"
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    cfg.concept_graph = False
    cfg.embedding_model = ONE
    cfg.embedding_dim = WIDTH
    yield
    set_services(None)
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture
def models(isolated_cfg) -> _Models:
    models = _Models()
    embedder = Embedder(cfg, models)
    probe = CanaryProbe(embed=embedder.embed_batch, trigger=lambda: active_config().embedding_model)
    set_services(
        make_mock_services(
            store=Store(cfg, canary_probe=probe),
            embedder=embedder,
            worker_pool=MagicMock(),
            pool_runtime=MagicMock(),
            pool_health_ticker=MagicMock(),
        )
    )
    return models


def _remember() -> None:
    remember(TEXT)


def _run_sync(rebuild: bool = False) -> SyncResult:
    (cfg.documents_dir / "tea.txt").write_text(TEXT, encoding="utf-8")
    return asyncio.run(sync(quiet=True, force_rebuild=rebuild))


def _sync(rebuild: bool = False) -> None:
    assert _run_sync(rebuild).failed == []


def _import() -> None:
    row = {"source": "tea.txt", "page": 1, "text": TEXT, "content_type": "text"}
    asyncio.run(import_dataset(get_services().store, [row]))


def _wiki() -> None:
    source = f"{cfg.wiki_dir}/concepts/tea.md"
    index_wiki_page(f"# Tea\n\n{TEXT}\n", source, get_services().store, cfg)


WRITES = {
    "remember": _remember,
    "sync": _sync,
    "rebuild": lambda: _sync(rebuild=True),
    "import": _import,
    "wiki": _wiki,
}
each_write = pytest.mark.parametrize("write", WRITES.values(), ids=WRITES)


def _makers() -> set[str]:
    """The models that made the vectors the library holds."""
    makers = set()
    for name in (CHUNKS_TABLE, MEMORIES_TABLE):
        table = get_services().store.open_table(name)
        for row in [] if table is None else table.search().limit(None).to_list():
            makers.add((ONE, TWO)[list(row["vector"]).index(1.0)])
    return makers


@pytest.mark.parametrize("filled", [False, True], ids=["empty library", "library of the model"])
@each_write
def test_a_model_change_during_the_text_keeps_the_name_and_the_vectors_together(
    models, write, filled
):
    if filled:
        remember("The harbour opens at six.")
    models.move_during = _of_the_text

    write()

    assert published_config().embedding_model == TWO
    assert get_services().store.get_meta()["embedding_model"] == ONE
    assert _makers() == {ONE}


def _read_the_registry_again() -> None:
    """Write the linked folders as a registry refresh writes them: the value they have."""
    cfg.linked_roots = dict(cfg.linked_roots)


STEPS_OF_THE_WORK = {
    "a registry refresh": _read_the_registry_again,
    "an engine retry": svc_mod._take_through_the_process_follower,
}


@pytest.mark.parametrize("step", STEPS_OF_THE_WORK.values(), ids=STEPS_OF_THE_WORK)
@each_write
def test_a_model_change_then_a_step_of_the_work_keeps_the_name_and_the_vectors_together(
    models, write, step
):
    follow_config_long_running(frozenset(), keeper="the server")

    def change_then_step(texts: list[str]) -> bool:
        if _of_the_text(texts):
            _choose(TWO)
            step()
        return False

    models.move_during = change_then_step

    write()

    assert published_config().embedding_model == TWO
    assert get_services().store.get_meta()["embedding_model"] == ONE
    assert _makers() == {ONE}


@each_write
def test_a_model_change_during_the_canaries_leaves_the_right_name_and_no_wrong_baseline(
    models, write
):
    models.move_during = _of_the_canaries

    write()

    assert published_config().embedding_model == TWO
    store = get_services().store
    assert store.get_meta()["embedding_model"] == ONE
    assert _makers() == {ONE}
    baseline = store.canary_state()
    assert baseline is None or baseline.trigger == ONE


def test_a_sync_into_a_library_of_the_new_model_stores_nothing_and_names_the_file(models):
    cfg.embedding_model = TWO
    remember("The harbour opens at six.")
    cfg.embedding_model = ONE
    models.move_during = _of_the_text

    result = _run_sync()

    assert result.failed == ["tea.txt"]
    assert result.index_mismatch is not None
    assert get_services().store.get_meta()["embedding_model"] == TWO
    assert _makers() == {TWO}


@pytest.mark.parametrize("name", ["remember", "import", "wiki"])
def test_a_library_of_the_new_model_refuses_the_vectors_of_the_old_one(models, name):
    cfg.embedding_model = TWO
    remember("The harbour opens at six.")
    cfg.embedding_model = ONE
    models.move_during = _of_the_text

    with pytest.raises(EmbeddingModelMismatchError):
        WRITES[name]()

    assert get_services().store.get_meta()["embedding_model"] == TWO
    assert _makers() == {TWO}


def test_a_rebuild_of_a_library_of_the_new_model_gives_it_the_model_it_started_with(models):
    cfg.embedding_model = TWO
    remember("The harbour opens at six.")
    cfg.embedding_model = ONE
    models.move_during = _of_the_text

    _sync(rebuild=True)

    assert get_services().store.get_meta()["embedding_model"] == ONE
    assert _makers() == {ONE}


def test_a_scope_of_one_config_ignores_a_change_from_elsewhere():
    with one_config_scope():
        _choose(TWO)
        assert cfg.embedding_model == ONE
    assert cfg.embedding_model == TWO


def test_a_scope_of_one_config_follows_its_own_write():
    with one_config_scope():
        cfg.embedding_model = TWO
        assert cfg.embedding_model == TWO


def test_a_scope_of_one_config_keeps_the_pin_of_its_caller():
    with request_config_scope():
        _choose(TWO)
        with one_config_scope():
            assert cfg.embedding_model == ONE


def test_a_scope_of_one_config_keeps_the_config_of_a_library_instance():
    own = published_config().model_copy(update={"embedding_model": TWO})
    with config_scope(own), one_config_scope():
        assert active_config() is own


def test_an_embed_of_two_batches_with_a_change_between_them_returns_no_vector(models):
    cfg.embed_batch_sequences = 1
    cfg.chunk_size = 64
    long_text = "x" * Embedder(cfg, models).batch_char_budget
    models.move_during = lambda texts: len(models.batches) == 1

    with pytest.raises(EmbeddingModelChangedError, match="changed while lilbee read the text"):
        get_services().embedder.embed_batch([long_text, long_text])

    assert len(models.batches) == 2
