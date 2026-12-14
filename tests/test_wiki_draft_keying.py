"""The library upgrade records source ids in the wiki drafts that name none, once."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import lancedb
import pytest

import lilbee.data.store.draft_keying as keying_mod
from lilbee.core.config import Config, cfg
from lilbee.data.store import SourceMove, SourceType, Store
from lilbee.data.store.core import _WIKI_DRAFTS_KEYED_NAME, _WIKI_DRAFTS_SUBDIR
from lilbee.wiki.persistence import draft_held_by_other_sources
from lilbee.wiki.shared import WikiSubdir, remove_dead_temp_files
from tests.test_store import _path_keyed_tables

_OLD_NS = 1_700_000_000_000_000_000


def _md5(name: str) -> str:
    return hashlib.md5(name.encode("utf-8"), usedforsecurity=False).hexdigest()


def _draft(sources: list[str], ids: dict[str, str] | None = None) -> str:
    """A draft as an older lilbee wrote it; *ids* adds the line a newer one writes."""
    lines = ["<!-- origin: concepts -->", "", "---", "title: T", f"sources: {json.dumps(sources)}"]
    if ids is not None:
        lines.append(f"source_ids: {json.dumps(ids)}")
    lines += ["faithfulness_score: 0.2", "---", "# T", "", "Body.[^src1]", ""]
    lines += ['[^src1]: x, excerpt: "e"']
    return "\n".join(lines) + "\n"


def _with_ids(text: str, ids: dict[str, str]) -> str:
    """*text* with the one line a keyed draft gains, before the closing fence."""
    lines = text.split("\n")
    fences = [i for i, line in enumerate(lines) if line == "---"]
    lines.insert(fences[1], f"source_ids: {json.dumps(dict(sorted(ids.items())))}")
    return "\n".join(lines)


def _lay(path: Path, content: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    os.utime(path, ns=(_OLD_NS, _OLD_NS))
    return path


def _config(tmp_path: Path, wiki_dir: str = "wiki") -> Config:
    data = tmp_path / "data"
    return cfg.model_copy(
        update={
            "data_root": tmp_path,
            "documents_dir": tmp_path / "documents",
            "data_dir": data,
            "lancedb_dir": data / "lancedb",
            "wiki_dir": wiki_dir,
        }
    )


def _upgraded(config: Config) -> Store:
    """An open library that the keying of source ids has run on, with a.md and b.md in it."""
    config.lancedb_dir.mkdir(parents=True)
    db = lancedb.connect(str(config.lancedb_dir))
    for name, rows in _path_keyed_tables(config).items():
        db.create_table(name, rows)
    store = Store(config)
    store.get_db()
    return store


def _drafts(config: Config) -> Path:
    return config.data_root / config.wiki_dir / "drafts"


def _marker(config: Config) -> Path:
    return config.lancedb_dir / ".wiki_drafts_keyed"


def _open_new(config: Config) -> list:
    """Open the library in a new Store; return the upgrade events it reported."""
    events: list = []
    Store(config, on_upgrade=lambda kind, event: events.append(event)).get_db()
    return events


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return _config(tmp_path)


class TestDraftsAreKeyedAtOpen:
    def test_a_draft_citing_a_held_name_gains_its_id_and_keeps_its_time(self, config):
        _upgraded(config)
        text = _draft(["b.md"])
        draft = _lay(_drafts(config) / "one.md", text)

        _open_new(config)

        assert draft.read_text(encoding="utf-8") == _with_ids(text, {"b.md": _md5("b.md")})
        assert draft.stat().st_mtime_ns == _OLD_NS

    def test_a_source_renamed_since_the_upgrade_is_keyed_by_its_old_name(self, config):
        store = _upgraded(config)
        store.relocate_sources([SourceMove(("a.md",), "moved/a.md", None)])
        text = _draft(["a.md"])
        draft = _lay(_drafts(config) / "renamed.md", text)

        _open_new(config)

        assert draft.read_text(encoding="utf-8") == _with_ids(text, {"a.md": _md5("a.md")})

    def test_a_draft_citing_one_held_and_one_missing_name_records_the_held_one(self, config):
        _upgraded(config)
        text = _draft(["b.md", "nobody.md"])
        draft = _lay(_drafts(config) / "partial.md", text)

        _open_new(config)

        assert draft.read_text(encoding="utf-8") == _with_ids(text, {"b.md": _md5("b.md")})

    def test_a_draft_citing_only_missing_names_stays_as_written(self, config):
        _upgraded(config)
        text = _draft(["nobody.md"])
        draft = _lay(_drafts(config) / "missing.md", text)

        _open_new(config)

        assert draft.read_text(encoding="utf-8") == text
        assert draft.stat().st_mtime_ns == _OLD_NS

    def test_a_name_that_another_file_took_after_removal_is_not_keyed(self, config):
        store = _upgraded(config)
        store.delete_source("b.md")
        store.upsert_source("b.md", "h-other", 1)
        text = _draft(["b.md"])
        draft = _lay(_drafts(config) / "retaken.md", text)

        _open_new(config)

        assert draft.read_text(encoding="utf-8") == text

    def test_a_wiki_page_with_the_name_of_a_document_does_not_change_the_id(self, config):
        store = _upgraded(config)
        store.upsert_source("a.md", "h-page", 1, SourceType.WIKI)
        text = _draft(["a.md"])
        draft = _lay(_drafts(config) / "same-name.md", text)

        _open_new(config)

        assert draft.read_text(encoding="utf-8") == _with_ids(text, {"a.md": _md5("a.md")})

    def test_a_nested_draft_is_keyed_like_the_others(self, config):
        _upgraded(config)
        text = _draft(["b.md", "a.md"])
        draft = _lay(_drafts(config) / "sub" / "dir" / "nested.md", text)

        _open_new(config)

        assert draft.read_text(encoding="utf-8") == _with_ids(
            text, {"a.md": _md5("a.md"), "b.md": _md5("b.md")}
        )

    @pytest.mark.parametrize("wiki_dir", ["wiki", "notes/my-wiki"])
    def test_the_wiki_folder_setting_names_where_the_drafts_are(self, tmp_path, wiki_dir):
        config = _config(tmp_path, wiki_dir)
        _upgraded(config)
        text = _draft(["b.md"])
        draft = _lay(_drafts(config) / "one.md", text)

        _open_new(config)

        assert draft.read_text(encoding="utf-8") == _with_ids(text, {"b.md": _md5("b.md")})
        assert _marker(config).exists()

    def test_a_draft_that_cannot_be_keyed_is_left_untouched(self, config):
        _upgraded(config)
        folder = _drafts(config)
        kept = {
            "has-ids.md": _draft(["b.md"], {"b.md": _md5("b.md")}).encode(),
            "pending.md": b"<!-- PENDING: needs a review -->\n\n# stub\n",
            "no-sources.md": b"---\ntitle: T\n---\n# T\n",
            "scalar.md": b"---\ntitle: T\nsources: b.md\n---\n# T\n",
            "empty-list.md": b"---\ntitle: T\nsources: []\n---\n# T\n",
            "empty-ids.md": b"---\ntitle: T\nsources: [b.md]\nsource_ids: {}\n---\n# T\n",
            "bad-bytes.md": b'---\ntitle: \xff\xfe\nsources: ["b.md"]\n---\n',
            "mapping.md": b"---\ntitle: T\nsources:\n  b.md: x\n---\n# T\n",
            "notes.txt": _draft(["b.md"]).encode(),
        }
        for name, content in kept.items():
            _lay(folder / name, content)
        (folder / "folder.md").mkdir()
        published = _lay(config.data_root / config.wiki_dir / "concepts" / "p.md", _draft(["b.md"]))
        before = published.read_bytes()

        _open_new(config)

        assert {name: (folder / name).read_bytes() for name in kept} == kept
        assert published.read_bytes() == before
        assert (folder / "folder.md").is_dir()
        assert _marker(config).exists()

    @pytest.mark.parametrize(
        "frontmatter", ["a plain string", "- b.md\n- a.md", "42"], ids=["string", "list", "number"]
    )
    def test_a_draft_whose_frontmatter_is_not_a_mapping_is_skipped_and_the_open_succeeds(
        self, config, frontmatter
    ):
        _upgraded(config)
        odd = _lay(_drafts(config) / "a-odd.md", f"---\n{frontmatter}\n---\n# T\n")
        before = odd.read_bytes()
        good_text = _draft(["b.md"])
        good = _lay(_drafts(config) / "z-good.md", good_text)

        _open_new(config)

        assert odd.read_bytes() == before
        assert good.read_text(encoding="utf-8") == _with_ids(good_text, {"b.md": _md5("b.md")})
        assert _marker(config).exists()

    def test_a_draft_that_cannot_be_read_does_not_stop_the_drafts_after_it(self, config):
        _upgraded(config)
        unreadable = b'---\ntitle: \xff\xfe\nsources: ["b.md"]\n---\n'
        bad = _lay(_drafts(config) / "a-bad-bytes.md", unreadable)
        later_text = _draft(["b.md", "a.md"])
        later = _lay(_drafts(config) / "z-later.md", later_text)

        _open_new(config)

        assert bad.read_bytes() == unreadable
        assert later.read_text(encoding="utf-8") == _with_ids(
            later_text, {"a.md": _md5("a.md"), "b.md": _md5("b.md")}
        )

    def test_a_draft_with_nothing_to_record_does_not_stop_the_drafts_after_it(self, config):
        _upgraded(config)
        nothing_text = _draft(["nobody.md"])
        nothing = _lay(_drafts(config) / "a-nothing.md", nothing_text)
        later_text = _draft(["b.md", "a.md"])
        later = _lay(_drafts(config) / "z-later.md", later_text)

        _open_new(config)

        assert nothing.read_text(encoding="utf-8") == nothing_text
        assert later.read_text(encoding="utf-8") == _with_ids(
            later_text, {"a.md": _md5("a.md"), "b.md": _md5("b.md")}
        )

    def test_the_source_rows_are_left_as_they_were(self, config):
        store = _upgraded(config)
        _lay(_drafts(config) / "one.md", _draft(["b.md"]))
        before = store.open_table("_sources").to_arrow().to_pylist()

        _open_new(config)

        assert Store(config).open_table("_sources").to_arrow().to_pylist() == before

    def test_a_draft_that_a_writer_replaced_during_the_pass_keeps_the_writers_text(self, config):
        _upgraded(config)
        draft = _lay(_drafts(config) / "one.md", _draft(["b.md"]))
        newer = _draft(["b.md"]).replace("Body.", "Newer body.")

        def _writer_lands(names):
            draft.write_text(newer, encoding="utf-8")
            return {"b.md": _md5("b.md")}

        keying_mod.key_drafts(_drafts(config), _writer_lands)

        assert draft.read_text(encoding="utf-8") == newer

    def test_a_draft_that_cannot_be_written_stays_as_written_and_the_open_finishes(
        self, config, caplog
    ):
        _upgraded(config)
        text = _draft(["b.md"])
        draft = _lay(_drafts(config) / "locked.md", text)

        with mock.patch.object(keying_mod, "rewrite_keeping_time", side_effect=OSError("ro")):
            _open_new(config)

        assert draft.read_text(encoding="utf-8") == text
        assert "stays as written" in caplog.text
        assert _marker(config).exists()


class TestThePassRunsOnce:
    def test_the_marker_is_written_and_a_second_open_writes_nothing(self, config):
        _upgraded(config)
        text = _draft(["b.md"])
        draft = _lay(_drafts(config) / "one.md", text)
        assert not _marker(config).exists()

        first = _open_new(config)
        keyed = draft.read_text(encoding="utf-8")
        with mock.patch("lilbee.data.store.core.key_drafts") as again:
            second = _open_new(config)

        assert keyed == _with_ids(text, {"b.md": _md5("b.md")})
        assert _marker(config).is_file()
        assert first
        assert second == []
        again.assert_not_called()

    def test_a_draft_laid_after_the_marker_is_left_to_the_lazy_path(self, config):
        _upgraded(config)
        _lay(_drafts(config) / "first.md", _draft(["b.md"]))
        _open_new(config)
        text = _draft(["b.md"])
        late = _lay(_drafts(config) / "late.md", text)

        events = _open_new(config)

        assert late.read_text(encoding="utf-8") == text
        assert events == []

    def test_a_library_with_no_drafts_runs_no_pass_and_writes_no_marker(self, config):
        _upgraded(config)

        events = _open_new(config)

        assert events == []
        assert not _marker(config).exists()

    def test_a_drafts_folder_with_no_markdown_runs_no_pass(self, config):
        _upgraded(config)
        _lay(_drafts(config) / "notes.txt", "b.md")

        events = _open_new(config)

        assert events == []
        assert not _marker(config).exists()

    def test_drafts_that_all_record_ids_write_nothing_and_the_marker(self, config):
        _upgraded(config)
        text = _draft(["b.md"], {"b.md": _md5("b.md")})
        draft = _lay(_drafts(config) / "keyed.md", text)

        events = _open_new(config)

        assert draft.read_text(encoding="utf-8") == text
        assert _marker(config).is_file()
        assert events

    def test_a_marker_that_cannot_be_written_does_not_fail_the_open(self, config, caplog):
        _upgraded(config)
        draft = _lay(_drafts(config) / "one.md", _draft(["b.md"]))

        with mock.patch("lilbee.data.store.core.write_private_text", side_effect=OSError("ro")):
            _open_new(config)

        assert "the next open keys the drafts again" in caplog.text
        assert not _marker(config).exists()
        assert "source_ids" in draft.read_text(encoding="utf-8")

    def test_the_drafts_folder_name_is_the_wikis(self):
        assert _WIKI_DRAFTS_SUBDIR == WikiSubdir.DRAFTS
        assert _WIKI_DRAFTS_KEYED_NAME == ".wiki_drafts_keyed"


class TestACrashHalfWay:
    def test_each_draft_is_whole_and_the_next_open_keys_the_rest(self, config):
        _upgraded(config)
        texts = {name: _draft(["b.md", "a.md"]) for name in ("one.md", "three.md", "two.md")}
        for name, text in texts.items():
            _lay(_drafts(config) / name, text)
        ids = {"a.md": _md5("a.md"), "b.md": _md5("b.md")}
        want = {name: _with_ids(text, ids) for name, text in texts.items()}
        real = keying_mod.rewrite_keeping_time
        calls: list[Path] = []

        class _Crash(BaseException):
            pass

        def _dies_on_the_second(path, text):
            calls.append(path)
            if len(calls) == 2:
                raise _Crash
            real(path, text)

        with (
            mock.patch.object(keying_mod, "rewrite_keeping_time", _dies_on_the_second),
            pytest.raises(_Crash),
        ):
            _open_new(config)

        after = {name: (_drafts(config) / name).read_text(encoding="utf-8") for name in texts}
        assert after["one.md"] == want["one.md"]
        assert after["three.md"] == texts["three.md"]
        assert after["two.md"] == texts["two.md"]
        assert not _marker(config).exists()

        with mock.patch.object(keying_mod, "rewrite_keeping_time", wraps=real) as writes:
            _open_new(config)

        assert [c.args[0].name for c in writes.call_args_list] == ["three.md", "two.md"]
        final = {name: (_drafts(config) / name).read_text(encoding="utf-8") for name in texts}
        assert final == want
        assert _marker(config).is_file()


_DIES_AT_THE_RENAME = """
import os
import sys
from pathlib import Path
from unittest import mock

from lilbee.data.store.draft_keying import key_drafts

with mock.patch("lilbee.core.atomic_write.replace_past_sharing_refusal", lambda *_: os._exit(9)):
    key_drafts(Path(sys.argv[1]), lambda names: {name: "id" for name in names})
"""


class TestAKillAtTheRename:
    def test_the_temp_file_it_leaves_is_one_the_wiki_sweep_removes(self, config):
        wiki_root = config.data_root / config.wiki_dir
        text = _draft(["b.md"])
        draft = _lay(_drafts(config) / "one.md", text)

        died = subprocess.run(
            [sys.executable, "-c", _DIES_AT_THE_RENAME, str(_drafts(config))],
            check=False,
            capture_output=True,
        )
        left = sorted(path.name for path in _drafts(config).iterdir() if path != draft)
        remove_dead_temp_files(wiki_root)

        assert died.returncode == 9
        assert len(left) == 1 and left[0].startswith(".lilbee-") and left[0].endswith(".tmp")
        assert [path.name for path in _drafts(config).iterdir()] == ["one.md"]
        assert draft.read_text(encoding="utf-8") == text


class TestEveryWayToOpenKeysTheDrafts:
    def test_a_library_still_keyed_by_path_is_keyed_and_then_its_drafts_in_one_open(self, config):
        config.lancedb_dir.mkdir(parents=True)
        db = lancedb.connect(str(config.lancedb_dir))
        for name, rows in _path_keyed_tables(config).items():
            db.create_table(name, rows)
        text = _draft(["b.md", "gone.md"])
        draft = _lay(_drafts(config) / "one.md", text)

        Store(config).get_db()

        assert draft.read_text(encoding="utf-8") == _with_ids(
            text, {"b.md": _md5("b.md"), "gone.md": _md5("gone.md")}
        )
        assert _marker(config).is_file()

    def test_the_write_lock_opens_the_library_and_keys_the_drafts(self, config):
        _upgraded(config)
        draft = _lay(_drafts(config) / "one.md", _draft(["b.md"]))

        Store(config).upsert_source("z.md", "hz", 1)

        assert "source_ids" in draft.read_text(encoding="utf-8")

    def test_the_open_in_the_background_keys_the_drafts(self, config):
        _upgraded(config)
        draft = _lay(_drafts(config) / "one.md", _draft(["b.md"]))
        store = Store(config)

        store.open_in_background()

        assert store.wait_for_open(timeout=60)
        assert "source_ids" in draft.read_text(encoding="utf-8")


class TestReadersFindTheRecordedIds:
    @staticmethod
    def _held(store: Store, draft: Path) -> bool:
        """Whether *draft* counts as held by sources other than the ones the store now has."""
        names = ["a.md", "b.md"]
        now = store.source_ids(names, SourceType.DOCUMENT)
        return draft_held_by_other_sources(
            draft, names, now, lambda ids: set(store.source_paths(ids))
        )

    def test_a_draft_that_records_no_ids_is_matched_by_name(self, config):
        store = _upgraded(config)
        draft = _lay(_drafts(config) / "pair.md", _draft(["a.md", "b.md"]))
        store.delete_source("b.md")
        store.upsert_source("b.md", "h-other-file", 1)

        assert not self._held(store, draft)

    def test_a_different_file_taking_a_name_does_not_take_a_keyed_draft(self, config):
        store = _upgraded(config)
        draft = _lay(_drafts(config) / "pair.md", _draft(["a.md", "b.md"]))
        _open_new(config)
        store.delete_source("b.md")
        store.upsert_source("b.md", "h-other-file", 1)

        assert self._held(store, draft)
