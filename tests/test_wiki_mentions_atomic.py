"""A full rebuild of the wiki mention table replaces it in one commit."""

from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path

import pytest

from lilbee.core.config import CHUNKS_TABLE, CITATIONS_TABLE, WIKI_MENTIONS_TABLE, cfg
from lilbee.data.store import SourceType, Store, core
from lilbee.data.store.schema import _wiki_mentions_schema
from lilbee.runtime.lock import LibraryUnlockableError
from lilbee.wiki.entity_extractor import ChunkRef, EntityKind, ExtractedEntity
from lilbee.wiki.stubs import _rebuild
from tests.test_store import _make_records, _mention


@pytest.fixture(autouse=True)
def isolated_env(wiki_isolated_env: Path):
    yield wiki_isolated_env


@pytest.fixture()
def store(tmp_path):
    return Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "lancedb_test"}))


def _entity(slug: str, source: str) -> ExtractedEntity:
    return ExtractedEntity(
        slug=slug,
        kind=EntityKind.ENTITY,
        label=slug.title(),
        type_hint="ORG",
        chunk_refs=(ChunkRef(source=source, chunk_index=0),),
    )


def _slugs(store: Store) -> set[str]:
    return {row["slug"] for row in store.wiki_mention_rows()}


@pytest.fixture()
def seeded(store):
    """A store with three sources and an old mention row for each."""
    store.add_chunks(_make_records(3))
    for n in range(3):
        name = f"doc{n}.md"
        store.upsert_source(name, f"hash {n}", 1, SourceType.DOCUMENT)
        store.replace_wiki_mentions_for_source(name, [_mention(f"old{n}", name, 2, [0])])
    return store


class _Extractor:
    """An extractor that runs *during* *probe* and names one new subject per source."""

    def __init__(self, probe=None, fail: Exception | None = None):
        self.probe = probe
        self.fail = fail

    def extract(self, chunks):
        if self.probe is not None:
            self.probe()
        if self.fail is not None:
            raise self.fail
        return [_entity(f"new{c.source[3]}", c.source) for c in chunks]


class TestReplaceAllWikiMentions:
    def test_replaces_every_row_and_drops_a_source_that_names_nothing(self, seeded):
        seeded.replace_all_wiki_mentions(
            [_mention("fresh", "doc0.md", 1, [0])], seeded.wiki_mention_snapshot()
        )

        assert _slugs(seeded) == {"fresh"}

    def test_empty_rows_empty_the_table(self, seeded):
        seeded.replace_all_wiki_mentions([], seeded.wiki_mention_snapshot())

        assert seeded.wiki_mention_rows() == []
        assert seeded.has_wiki_mentions() is False

    def test_an_emptied_table_keeps_its_schema_and_accepts_later_writes(self, seeded):
        seeded.replace_all_wiki_mentions([], seeded.wiki_mention_snapshot())

        table = seeded.open_table(WIKI_MENTIONS_TABLE)
        assert table is not None
        assert table.schema.names == _wiki_mentions_schema().names
        seeded.replace_wiki_mentions_for_source("doc1.md", [_mention("again", "doc1.md", 1, [0])])
        assert _slugs(seeded) == {"again"}
        seeded.replace_all_wiki_mentions(
            [_mention("whole", "doc2.md", 1, [0])], seeded.wiki_mention_snapshot()
        )
        assert _slugs(seeded) == {"whole"}

    def test_empty_rows_create_the_table_on_a_cold_store(self, store):
        store.replace_all_wiki_mentions([], store.wiki_mention_snapshot())

        assert store.wiki_mention_rows() == []
        store.add_chunks(_make_records(1))
        store.upsert_source("doc0.md", "h", 1, SourceType.DOCUMENT)
        store.replace_wiki_mentions_for_source("doc0.md", [_mention("a", "doc0.md", 1, [0])])
        assert _slugs(store) == {"a"}

    def test_creates_the_table_on_a_cold_store(self, store):
        store.add_chunks(_make_records(1))
        store.upsert_source("doc0.md", "h", 1, SourceType.DOCUMENT)

        store.replace_all_wiki_mentions(
            [_mention("fresh", "doc0.md", 1, [0])], store.wiki_mention_snapshot()
        )

        assert _slugs(store) == {"fresh"}

    def test_a_failed_write_keeps_the_old_rows(self, seeded, monkeypatch):
        def fail(*args, **kwargs):
            raise RuntimeError("write failed")

        monkeypatch.setattr(seeded, "_ensure_ids_unlocked", fail)

        with pytest.raises(RuntimeError, match="write failed"):
            seeded.replace_all_wiki_mentions(
                [_mention("fresh", "doc0.md", 1, [0])], seeded.wiki_mention_snapshot()
            )

        assert _slugs(seeded) == {"old0", "old1", "old2"}


class TestFullRebuildIsAtomic:
    def test_a_reader_during_extraction_sees_the_old_mentions(self, seeded):
        seen: list[set[str]] = []
        extractor = _Extractor(probe=lambda: seen.append(_slugs(seeded)))

        _rebuild(seeded, cfg, extractor, None)  # type: ignore[arg-type]

        assert seen == [{"old0", "old1", "old2"}]
        assert _slugs(seeded) == {"new0", "new1", "new2"}

    def test_a_rebuild_that_names_nothing_leaves_an_empty_table_that_still_accepts_writes(
        self, seeded
    ):
        class _Nothing:
            def extract(self, chunks):
                return []

        _rebuild(seeded, cfg, _Nothing(), None)  # type: ignore[arg-type]

        assert seeded.wiki_mention_rows() == []
        assert seeded.has_wiki_mentions() is False
        seeded.replace_wiki_mentions_for_source("doc0.md", [_mention("a", "doc0.md", 1, [0])])
        assert _slugs(seeded) == {"a"}

    def test_a_failed_extraction_keeps_the_old_mentions(self, seeded):
        extractor = _Extractor(fail=RuntimeError("extractor down"))

        with pytest.raises(RuntimeError, match="extractor down"):
            _rebuild(seeded, cfg, extractor, None)  # type: ignore[arg-type]

        assert _slugs(seeded) == {"old0", "old1", "old2"}

    def test_a_write_that_fails_partway_keeps_the_old_mentions(self, seeded, monkeypatch):
        def fail(*args, **kwargs):
            raise RuntimeError("write failed")

        monkeypatch.setattr(seeded, "_ensure_ids_unlocked", fail)

        with pytest.raises(RuntimeError, match="write failed"):
            _rebuild(seeded, cfg, _Extractor(), None)  # type: ignore[arg-type]

        assert _slugs(seeded) == {"old0", "old1", "old2"}


class _Db:
    """The store's connection with the table swap observed, or made to fail."""

    def __init__(self, db, events: list[str], fail: Exception | None = None):
        self._db = db
        self._events = events
        self._fail = fail

    def create_table(self, *args, **kwargs):
        self._events.append("overwrite")
        if self._fail is not None:
            raise self._fail
        return self._db.create_table(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._db, name)


class TestTheOverwriteItself:
    def test_the_overwrite_runs_under_the_write_lock(self, seeded, monkeypatch):
        events: list[str] = []
        real = seeded.get_db()
        since = seeded.wiki_mention_snapshot()

        @contextmanager
        def _lock(_dir, _timeout):
            events.append("lock")
            try:
                yield
            finally:
                events.append("unlock")

        monkeypatch.setattr("lilbee.data.store.core.write_lock", _lock)
        monkeypatch.setattr(seeded, "get_db", lambda: _Db(real, events))

        seeded.replace_all_wiki_mentions([_mention("fresh", "doc0.md", 1, [0])], since)

        assert events == ["lock", "overwrite", "unlock"]
        assert _slugs(seeded) == {"fresh"}

    def test_a_failed_overwrite_keeps_the_old_rows(self, seeded, monkeypatch):
        events: list[str] = []
        real = seeded.get_db()
        broken = _Db(real, events, RuntimeError("overwrite failed"))
        monkeypatch.setattr(seeded, "get_db", lambda: broken)

        with pytest.raises(RuntimeError, match="overwrite failed"):
            seeded.replace_all_wiki_mentions(
                [_mention("fresh", "doc0.md", 1, [0])], seeded.wiki_mention_snapshot()
            )

        assert events == ["overwrite"]
        assert _slugs(seeded) == {"old0", "old1", "old2"}

    def test_a_rebuild_whose_overwrite_fails_keeps_the_old_mentions(self, seeded, monkeypatch):
        events: list[str] = []
        real = seeded.get_db()
        broken = _Db(real, events, RuntimeError("overwrite failed"))
        monkeypatch.setattr(seeded, "get_db", lambda: broken)

        with pytest.raises(RuntimeError, match="overwrite failed"):
            _rebuild(seeded, cfg, _Extractor(), None)  # type: ignore[arg-type]

        assert events == ["overwrite"]
        assert _slugs(seeded) == {"old0", "old1", "old2"}


def _record_lock_events(monkeypatch) -> list[str]:
    """Record the write lock taken and released, a token written and a token read."""
    events: list[str] = []

    @contextmanager
    def _lock(_dir, _timeout):
        events.append("lock")
        try:
            yield
        finally:
            events.append("unlock")

    real_write = core.write_private_text
    real_read = Store._wiki_mentions_cleared

    def write(path, text):
        events.append("token")
        real_write(path, text)

    def read(self):
        events.append("check")
        return real_read(self)

    monkeypatch.setattr("lilbee.data.store.core.write_lock", _lock)
    monkeypatch.setattr("lilbee.data.store.core.write_private_text", write)
    monkeypatch.setattr(Store, "_wiki_mentions_cleared", read)
    return events


class TestClearWikiMentions:
    def test_a_clear_between_the_snapshot_and_the_swap_stops_the_swap(self, seeded):
        since = seeded.wiki_mention_snapshot()

        assert seeded.clear_wiki_mentions() is True
        seeded.replace_all_wiki_mentions([_mention("fresh", "doc0.md", 1, [0])], since)

        assert _slugs(seeded) == set()

    def test_a_clear_while_the_snapshot_reads_its_rows_stops_the_swap(self, store, monkeypatch):
        store.add_chunks(_make_records(1))
        store.upsert_source("doc0.md", "hash 0", 1, SourceType.DOCUMENT)
        read_rows = store.wiki_mention_rows

        def rows_then_a_clear(*args, **kwargs):
            rows = read_rows(*args, **kwargs)
            store.clear_wiki_mentions()
            return rows

        monkeypatch.setattr(store, "wiki_mention_rows", rows_then_a_clear)
        since = store.wiki_mention_snapshot()
        monkeypatch.setattr(store, "wiki_mention_rows", read_rows)

        store.replace_all_wiki_mentions([_mention("fresh", "doc0.md", 1, [0])], since)

        assert _slugs(store) == set()

    def test_a_clear_on_a_missing_table_still_stops_the_swap(self, store):
        store.add_chunks(_make_records(1))
        store.upsert_source("doc0.md", "hash 0", 1, SourceType.DOCUMENT)
        since = store.wiki_mention_snapshot()

        assert store.clear_wiki_mentions() is True
        store.replace_all_wiki_mentions([_mention("fresh", "doc0.md", 1, [0])], since)

        assert _slugs(store) == set()

    def test_a_snapshot_taken_after_the_clear_does_not_stop_the_swap(self, seeded):
        seeded.clear_wiki_mentions()
        since = seeded.wiki_mention_snapshot()

        seeded.replace_all_wiki_mentions([_mention("fresh", "doc0.md", 1, [0])], since)

        assert _slugs(seeded) == {"fresh"}

    def test_a_clear_that_cannot_record_itself_deletes_nothing(self, seeded, monkeypatch):
        def refuse(path, text):
            raise OSError("disk full")

        monkeypatch.setattr("lilbee.data.store.core.write_private_text", refuse)

        assert seeded.clear_wiki_mentions() is False
        assert _slugs(seeded) == {"old0", "old1", "old2"}

    @pytest.mark.parametrize("bad", ["non-utf8", "directory", "unreadable"])
    def test_a_token_record_that_cannot_be_read_does_not_stop_a_rebuild(
        self, seeded, monkeypatch, caplog, bad
    ):
        record = seeded._config.lancedb_dir / ".wiki_mentions_cleared"
        if bad == "non-utf8":
            record.write_bytes(b"\xff\xfe\x00")
        elif bad == "directory":
            record.mkdir()
        else:
            real_read = Path.read_text

            def refuse(path, *args, **kwargs):
                if path == record:
                    raise PermissionError("denied")
                return real_read(path, *args, **kwargs)

            record.write_text("token", encoding="utf-8")
            monkeypatch.setattr(Path, "read_text", refuse)

        with caplog.at_level("WARNING"):
            since = seeded.wiki_mention_snapshot()
            seeded.replace_all_wiki_mentions([_mention("fresh", "doc0.md", 1, [0])], since)

        assert _slugs(seeded) == {"fresh"}
        assert "Cannot read" in caplog.text

    def test_the_clear_writes_its_token_under_the_write_lock(self, seeded, monkeypatch):
        events = _record_lock_events(monkeypatch)

        seeded.clear_wiki_mentions()

        assert events == ["lock", "token", "unlock"]

    def test_the_clear_deletes_the_mention_rows_under_the_same_lock_after_its_token(
        self, seeded, monkeypatch
    ):
        events = _record_lock_events(monkeypatch)
        real_clear = Store._clear_unlocked

        def clear(self, name, predicate):
            events.append(f"delete {name}")
            return real_clear(self, name, predicate)

        monkeypatch.setattr(Store, "_clear_unlocked", clear)

        assert seeded.clear_wiki_mentions() is True

        assert events == ["lock", "token", f"delete {WIKI_MENTIONS_TABLE}", "unlock"]
        assert _slugs(seeded) == set()

    def test_the_swap_checks_the_token_then_overwrites_under_one_lock(self, seeded, monkeypatch):
        since = seeded.wiki_mention_snapshot()
        events = _record_lock_events(monkeypatch)
        real = seeded.get_db()
        monkeypatch.setattr(seeded, "get_db", lambda: _Db(real, events))

        seeded.replace_all_wiki_mentions([_mention("fresh", "doc0.md", 1, [0])], since)

        assert events == ["lock", "check", "overwrite", "unlock"]
        assert _slugs(seeded) == {"fresh"}

    def test_the_wipe_deletes_everything_under_one_lock_after_its_token(self, seeded, monkeypatch):
        events = _record_lock_events(monkeypatch)
        real_clear = Store._clear_unlocked

        def clear(self, name, predicate):
            events.append(f"delete {name}")
            return real_clear(self, name, predicate)

        monkeypatch.setattr(Store, "_clear_unlocked", clear)

        assert seeded.delete_all_wiki_rows() is True

        assert events == [
            "lock",
            "token",
            f"delete {CHUNKS_TABLE}",
            f"delete {CITATIONS_TABLE}",
            f"delete {WIKI_MENTIONS_TABLE}",
            "unlock",
        ]

    def test_the_snapshot_reads_the_token_under_the_write_lock(self, seeded, monkeypatch):
        events = _record_lock_events(monkeypatch)

        seeded.wiki_mention_snapshot()

        assert events == ["lock", "check", "unlock"]

    def test_the_swap_checks_the_token_under_the_write_lock(self, seeded, monkeypatch):
        since = seeded.wiki_mention_snapshot()
        events = _record_lock_events(monkeypatch)

        seeded.replace_all_wiki_mentions([_mention("fresh", "doc0.md", 1, [0])], since)

        assert events == ["lock", "check", "unlock"]

    def test_a_failed_row_delete_returns_false(self, seeded, monkeypatch):
        monkeypatch.setattr("lilbee.data.store.core._safe_delete_unlocked", lambda *_: False)

        assert seeded.clear_wiki_mentions() is False


class _DropDb:
    """The store's connection with each table drop recorded."""

    def __init__(self, db, events: list[str]):
        self._db = db
        self._events = events

    def drop_table(self, name):
        self._events.append(f"drop {name}")
        return self._db.drop_table(name)

    def __getattr__(self, name):
        return getattr(self._db, name)


def _reingest(store: Store, count: int = 3) -> None:
    """Add the sources of a fresh ingest after a reset, with no mention rows."""
    store.add_chunks(_make_records(count))
    for n in range(count):
        store.upsert_source(f"doc{n}.md", f"hash {n}", 1, SourceType.DOCUMENT)


class TestResetIsOrderedAgainstARebuild:
    def test_a_reset_and_a_re_ingest_during_a_rebuild_on_a_cold_table_stop_the_rebuild(self, store):
        store.add_chunks(_make_records(3))
        for n in range(3):
            store.upsert_source(f"doc{n}.md", f"hash {n}", 1, SourceType.DOCUMENT)

        def reset_and_re_ingest():
            store.drop_all()
            _reingest(store)

        _rebuild(store, cfg, _Extractor(probe=reset_and_re_ingest), None)  # type: ignore[arg-type]

        assert _slugs(store) == set()

    def test_a_reset_and_a_re_ingest_during_a_rebuild_on_a_warm_table_leave_no_rows(self, seeded):
        def reset_and_re_ingest():
            seeded.drop_all()
            _reingest(seeded)

        _rebuild(seeded, cfg, _Extractor(probe=reset_and_re_ingest), None)  # type: ignore[arg-type]

        assert _slugs(seeded) == set()

    def test_a_rebuild_that_starts_after_the_reset_keeps_its_rows(self, seeded):
        seeded.drop_all()
        _reingest(seeded)

        _rebuild(seeded, cfg, _Extractor(), None)  # type: ignore[arg-type]

        assert _slugs(seeded) == {"new0", "new1", "new2"}

    def test_the_reset_writes_its_token_first_and_drops_every_table_under_one_lock(
        self, seeded, monkeypatch
    ):
        events = _record_lock_events(monkeypatch)
        real = seeded.get_db()
        monkeypatch.setattr(seeded, "get_db", lambda: _DropDb(real, events))

        seeded.drop_all()

        assert events[:2] == ["lock", "token"]
        assert events[-1] == "unlock"
        dropped = [event for event in events if event.startswith("drop ")]
        assert f"drop {WIKI_MENTIONS_TABLE}" in dropped
        assert events[2:-1] == dropped

    def test_a_reset_that_cannot_record_itself_drops_nothing(self, seeded, monkeypatch):
        def refuse(path, text):
            raise OSError("disk full")

        monkeypatch.setattr("lilbee.data.store.core.write_private_text", refuse)

        token = seeded._config.lancedb_dir / ".wiki_mentions_cleared"
        with pytest.raises(
            LibraryUnlockableError,
            match=rf"Cannot record the table reset in {re.escape(str(token))}, "
            r"so nothing was dropped: disk full",
        ):
            seeded.drop_all()

        assert _slugs(seeded) == {"old0", "old1", "old2"}
        assert seeded.count_chunks() == 3


class _OneWideEntity:
    """An extractor that finds one subject named by five chunks of one source."""

    def extract(self, chunks):
        refs = tuple(ChunkRef(source="doc0.md", chunk_index=i) for i in range(5))
        return [
            ExtractedEntity(
                slug="wide",
                kind=EntityKind.ENTITY,
                label="Wide",
                type_hint="ORG",
                chunk_refs=refs,
            )
        ]


class TestFullRebuildCapsChunkIndices:
    def test_the_stored_indices_stop_at_the_cap_and_the_count_does_not(self, seeded):
        config = cfg.model_copy(update={"wiki_stub_max_chunk_refs": 2})

        _rebuild(seeded, config, _OneWideEntity(), None)  # type: ignore[arg-type]

        (row,) = seeded.wiki_mention_rows()
        assert row["mention_count"] == 5
        assert row["chunk_indices"] == [0, 1]
