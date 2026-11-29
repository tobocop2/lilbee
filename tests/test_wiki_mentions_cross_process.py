"""A full rebuild keeps a mention write that another process makes while it extracts."""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from lilbee.core.config import cfg
from lilbee.data.store import SourceType, Store
from lilbee.wiki.stubs import _rebuild
from tests.test_store import _make_records, _mention
from tests.test_wiki_mentions_atomic import _Extractor, _slugs

_CHILD = Path(__file__).parent / "_mention_child.py"
_WAIT_S = 60.0


@pytest.fixture(autouse=True)
def isolated_env(wiki_isolated_env: Path):
    yield wiki_isolated_env


def _corpus(tmp_path: Path, docs: int) -> Store:
    store = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb_test"}))
    store.add_chunks(_make_records(docs))
    for n in range(docs):
        store.upsert_source(f"doc{n}.md", f"hash {n}", 1, SourceType.DOCUMENT)
    return store


@pytest.fixture()
def store(tmp_path):
    """Three sources, each with an old mention row."""
    store = _corpus(tmp_path, 3)
    for n in range(3):
        name = f"doc{n}.md"
        store.replace_wiki_mentions_for_source(name, [_mention(f"old{n}", name, 2, [0])])
    return store


@pytest.fixture()
def cold_store(tmp_path):
    """Three sources and no mention table yet."""
    return _corpus(tmp_path, 3)


@pytest.fixture()
def store_with_unmentioned_doc(tmp_path):
    """Four sources; the fourth has no mention row at the snapshot."""
    store = _corpus(tmp_path, 4)
    for n in range(3):
        name = f"doc{n}.md"
        store.replace_wiki_mentions_for_source(name, [_mention(f"old{n}", name, 2, [0])])
    return store


def _rebuild_beside_a_second_process(
    store: Store, tmp_path: Path, action: str, after: Callable[[], None] | None = None
) -> None:
    """Rebuild in this process while a second process acts on the store mid-extraction.

    The extractor raises the barrier file the child waits on, then waits for the
    child's write to land, so the write falls between the snapshot and the swap.
    *after* runs in this process once the child's write has landed.
    """
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    child = subprocess.Popen(
        [sys.executable, str(_CHILD), str(store._config.lancedb_dir), str(barrier), action],
        stdin=subprocess.DEVNULL,
    )

    def probe() -> None:
        (barrier / "extracting").touch()
        deadline = time.monotonic() + _WAIT_S
        while not (barrier / "written").exists():
            assert child.poll() in (None, 0), "the second process failed before its write"
            assert time.monotonic() < deadline, "the second process never wrote"
            time.sleep(0.02)
        if after is not None:
            after()

    try:
        _rebuild(store, cfg, _Extractor(probe=probe), None)  # type: ignore[arg-type]
    finally:
        child.wait(timeout=_WAIT_S)
    assert child.returncode == 0


def _run_second_process_now(store: Store, tmp_path: Path, action: str) -> None:
    """Run the second process to its end before this process does anything else."""
    barrier = tmp_path / "barrier-now"
    barrier.mkdir()
    (barrier / "extracting").touch()
    done = subprocess.run(
        [sys.executable, str(_CHILD), str(store._config.lancedb_dir), str(barrier), action],
        stdin=subprocess.DEVNULL,
        timeout=_WAIT_S,
    )
    assert done.returncode == 0


class TestWipeBesideARebuild:
    def test_a_wipe_during_extraction_empties_a_warm_table(self, store, tmp_path):
        _rebuild_beside_a_second_process(store, tmp_path, "wipe")

        assert _slugs(store) == set()

    def test_a_wipe_during_extraction_empties_a_cold_table(self, cold_store, tmp_path):
        _rebuild_beside_a_second_process(cold_store, tmp_path, "wipe")

        assert _slugs(cold_store) == set()

    def test_a_wipe_during_extraction_empties_a_source_that_had_no_rows(
        self, store_with_unmentioned_doc, tmp_path
    ):
        store = store_with_unmentioned_doc

        _rebuild_beside_a_second_process(store, tmp_path, "wipe")

        assert _slugs(store) == set()

    def test_a_write_after_the_wipe_is_kept(self, cold_store, tmp_path):
        store = cold_store

        def write_after_wipe() -> None:
            store.replace_wiki_mentions_for_source("doc1.md", [_mention("late", "doc1.md", 1, [0])])

        _rebuild_beside_a_second_process(store, tmp_path, "wipe", after=write_after_wipe)

        assert _slugs(store) == {"late"}

    def test_a_rebuild_that_starts_after_a_wipe_writes_its_rows(self, store, tmp_path):
        _run_second_process_now(store, tmp_path, "wipe")

        _rebuild(store, cfg, _Extractor(), None)  # type: ignore[arg-type]

        assert _slugs(store) == {"new0", "new1", "new2"}

    def test_a_wipe_after_the_rebuild_empties_the_table(self, store, tmp_path):
        _rebuild(store, cfg, _Extractor(), None)  # type: ignore[arg-type]

        _run_second_process_now(store, tmp_path, "wipe")

        assert _slugs(store) == set()


class TestRebuildBesideAnotherProcess:
    def test_a_source_the_other_process_wrote_keeps_its_rows(self, store, tmp_path):
        _rebuild_beside_a_second_process(store, tmp_path, "write")

        assert _slugs(store) == {"new0", "other-process", "new2"}

    def test_a_source_the_other_process_emptied_stays_empty(self, store, tmp_path):
        _rebuild_beside_a_second_process(store, tmp_path, "empty")

        assert _slugs(store) == {"new0", "new2"}

    def test_a_source_written_on_a_cold_store_keeps_its_rows(self, cold_store, tmp_path):
        _rebuild_beside_a_second_process(cold_store, tmp_path, "write")

        assert _slugs(cold_store) == {"new0", "other-process", "new2"}

    @pytest.mark.parametrize(
        ("action", "expected"),
        [("rewrite-count", ("old1", 7, [0])), ("rewrite-indices", ("old1", 2, [3]))],
    )
    def test_a_rewrite_of_the_same_subject_keeps_the_new_rows(
        self, store, tmp_path, action, expected
    ):
        _rebuild_beside_a_second_process(store, tmp_path, action)

        rows = [r for r in store.wiki_mention_rows() if r["source"] == "doc1.md"]
        assert [(r["slug"], r["mention_count"], r["chunk_indices"]) for r in rows] == [expected]

    def test_a_source_deleted_during_extraction_does_not_come_back(
        self, store_with_unmentioned_doc, tmp_path
    ):
        store = store_with_unmentioned_doc

        _rebuild_beside_a_second_process(store, tmp_path, "delete")

        assert _slugs(store) == {"new0", "new1", "new2"}
        assert store.source_ids(["doc3.md"], SourceType.DOCUMENT) == {}

    def test_a_source_nobody_wrote_takes_the_extracted_rows(self, store):
        since = store.wiki_mention_snapshot()
        store.replace_wiki_mentions_for_source("doc1.md", [_mention("late", "doc1.md", 1, [0])])

        store.replace_all_wiki_mentions(
            [_mention("fresh0", "doc0.md", 1, [0]), _mention("fresh1", "doc1.md", 1, [0])],
            since,
        )

        assert _slugs(store) == {"fresh0", "late"}
