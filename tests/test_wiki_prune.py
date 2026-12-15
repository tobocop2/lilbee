"""Tests for wiki page pruning."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from conftest import make_citation, source_hash, write_source, write_wiki_page
from lilbee.core.config import cfg
from lilbee.data.store import SourceType, Store
from lilbee.data.store.types import CitationRecord
from lilbee.wiki.prune import (
    PruneAction,
    PruneRecord,
    PruneReport,
    _archive_page,
    _check_all_sources_deleted,
    _check_cluster_below_threshold,
    _check_stale_majority,
    _live_sources,
    prune_wiki,
)
from tests.test_source_writes import _batch, _replace


@pytest.fixture(autouse=True)
def isolated_env(wiki_isolated_env: Path):
    yield wiki_isolated_env


class TestPruneReport:
    def test_empty_report(self):
        report = PruneReport()
        assert report.archived_count == 0
        assert report.flagged_count == 0

    def test_counts(self):
        report = PruneReport(
            records=[
                PruneRecord("a.md", PruneAction.ARCHIVED, "reason1"),
                PruneRecord("b.md", PruneAction.FLAGGED, "reason2"),
                PruneRecord("c.md", PruneAction.ARCHIVED, "reason3"),
            ]
        )
        assert report.archived_count == 2
        assert report.flagged_count == 1


class TestPruneRecordToDict:
    def test_serializes_fields(self):
        rec = PruneRecord("wiki/a.md", PruneAction.ARCHIVED, "sources deleted")
        d = rec.to_dict()
        assert d == {
            "wiki_source": "wiki/a.md",
            "action": "archived",
            "reason": "sources deleted",
        }

    def test_flagged_action(self):
        rec = PruneRecord("wiki/b.md", PruneAction.FLAGGED, "stale citations")
        assert rec.to_dict()["action"] == "flagged"


class TestCheckAllSourcesDeleted:
    def test_all_deleted(self, tmp_path: Path):
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="gone.md"),
        ]
        assert _check_all_sources_deleted("wiki/summaries/doc.md", store)

    def test_some_still_exist(self, tmp_path: Path):
        write_source(tmp_path, "alive.md", "content")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="gone.md"),
            make_citation(source_filename="alive.md", citation_key="src2"),
        ]
        store.source_ingested_at_map.return_value = {"alive.md": "2024-01-01"}
        assert not _check_all_sources_deleted("wiki/summaries/doc.md", store)

    def test_no_citations(self, tmp_path: Path):
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        assert not _check_all_sources_deleted("wiki/summaries/doc.md", store)

    def test_source_unindexed_but_file_on_disk(self, tmp_path: Path):
        # `lilbee remove` unregisters a source but may leave its file on disk.
        # The page's evidence is gone from the library, so it must archive even
        # though a bare filesystem check would still find the file.
        write_source(tmp_path, "removed.md", "content")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="removed.md"),
        ]
        store.source_ingested_at_map.return_value = {}
        assert _check_all_sources_deleted("wiki/entities/removed.md", store)

    def test_pruned_raw_source_stays_live(self, tmp_path: Path):
        # wiki_prune_raw clears a source's chunks at publish but keeps it
        # registered; such a page must not be archived.
        write_source(tmp_path, "kept.md", "content")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="kept.md"),
        ]
        store.source_ingested_at_map.return_value = {"kept.md": "2024-01-01"}
        assert not _check_all_sources_deleted("wiki/entities/kept.md", store)

    def test_cited_wiki_page_on_disk_is_live(self, tmp_path: Path):
        # A synthesis page cites another wiki page. The page lives under the
        # wiki folder, so the real resolver (which looks under documents) cannot
        # find it; the source row's wiki type sends the check to the wiki folder.
        write_wiki_page(tmp_path, "entities", "member", "# Member\n")
        store = Store(cfg)
        _replace(store, "wiki/entities/member.md", SourceType.WIKI)
        store.add_citations(
            [
                make_citation(
                    wiki_source="wiki/synthesis/topic.md",
                    source_filename="wiki/entities/member.md",
                    source_type=SourceType.WIKI,
                )
            ]
        )
        assert not _check_all_sources_deleted("wiki/synthesis/topic.md", store)

    def test_cited_wiki_page_missing_from_disk_is_not_live(self, tmp_path: Path):
        store = Store(cfg)
        _replace(store, "wiki/entities/member.md", SourceType.WIKI)
        store.add_citations(
            [
                make_citation(
                    wiki_source="wiki/synthesis/topic.md",
                    source_filename="wiki/entities/member.md",
                    source_type=SourceType.WIKI,
                )
            ]
        )
        assert _check_all_sources_deleted("wiki/synthesis/topic.md", store)

    def test_document_in_a_folder_named_like_the_wiki_is_not_a_page(self, tmp_path: Path):
        # documents/wiki/notes.md is a document, not a page: a page file of that
        # name under the wiki folder must not keep a citation of the document live.
        write_wiki_page(tmp_path, "entities", "notes", "# Page\n")
        write_source(tmp_path, "wiki/entities/notes.md", "doc")
        store = Store(cfg)
        _batch(store, "wiki/entities/notes.md", SourceType.DOCUMENT)
        store.add_citations(
            [
                make_citation(
                    wiki_source="wiki/synthesis/topic.md", source_filename="wiki/entities/notes.md"
                )
            ]
        )
        assert not _check_all_sources_deleted("wiki/synthesis/topic.md", store)
        (tmp_path / "documents" / "wiki" / "entities" / "notes.md").unlink()
        assert _check_all_sources_deleted("wiki/synthesis/topic.md", store)


class TestLivenessByCitedType:
    NAME = "wiki/entities/notes.md"

    def _store(self, kind: dict[str, SourceType]) -> tuple[Store, list[CitationRecord]]:
        store = Store(cfg)
        _batch(store, self.NAME, SourceType.DOCUMENT)
        _replace(store, self.NAME, SourceType.WIKI)
        record = make_citation(
            wiki_source="wiki/synthesis/topic.md", source_filename=self.NAME, **kind
        )
        store.add_citations([record])
        return store, store.get_citations_for_wiki("wiki/synthesis/topic.md")

    def test_a_document_sharing_a_name_with_a_page_is_judged_by_its_own_file(self, tmp_path: Path):
        write_source(tmp_path, self.NAME, "the document")
        store, _ = self._store({})
        assert not _check_all_sources_deleted("wiki/synthesis/topic.md", store)
        (tmp_path / "documents" / self.NAME).unlink()
        assert _check_all_sources_deleted("wiki/synthesis/topic.md", store)

    def test_a_page_sharing_a_name_with_a_document_is_judged_by_its_own_file(self, tmp_path: Path):
        write_source(tmp_path, self.NAME, "the document")
        store, citations = self._store({"source_type": SourceType.WIKI})
        assert _live_sources(citations, store, cfg) == set()
        write_wiki_page(tmp_path, "entities", "notes", "# Page\n")
        assert _live_sources(citations, store, cfg) == {self.NAME}


class TestADocumentCitedBesideAPageOfTheSameName:
    NAME = "wiki/entities/notes.md"

    def _citations(self, store: Store) -> list[CitationRecord]:
        store.add_citations(
            [
                make_citation(
                    wiki_source="wiki/synthesis/topic.md",
                    source_filename=self.NAME,
                    source_type=SourceType.WIKI,
                    citation_key="src1",
                ),
                make_citation(
                    wiki_source="wiki/synthesis/topic.md",
                    source_filename=self.NAME,
                    citation_key="src2",
                ),
            ]
        )
        return store.get_citations_for_wiki("wiki/synthesis/topic.md")

    def test_the_document_keeps_its_name_live_while_the_page_file_is_gone(self, tmp_path: Path):
        write_source(tmp_path, self.NAME, "the document")
        store = Store(cfg)
        _batch(store, self.NAME, SourceType.DOCUMENT)
        _replace(store, self.NAME, SourceType.WIKI)
        citations = self._citations(store)
        assert _live_sources(citations, store, cfg) == {self.NAME}
        assert not _check_all_sources_deleted("wiki/synthesis/topic.md", store)


class TestLivePagesCounted:
    def test_only_cited_wiki_pages_on_disk_count_as_live(self, tmp_path: Path):
        write_wiki_page(tmp_path, "entities", "a", "# A\n")
        write_wiki_page(tmp_path, "entities", "b", "# B\n")
        store = Store(cfg)
        names = ("wiki/entities/a.md", "wiki/entities/b.md", "wiki/entities/gone.md")
        for name in names:
            _replace(store, name, SourceType.WIKI)
        citations = [
            make_citation(
                wiki_source="wiki/synthesis/topic.md",
                source_filename=name,
                citation_key=f"src{i}",
                source_type=SourceType.WIKI,
            )
            for i, name in enumerate(names)
        ]
        store.add_citations(citations)
        assert _live_sources(citations, store, cfg) == {"wiki/entities/a.md", "wiki/entities/b.md"}
        assert not _check_cluster_below_threshold("wiki/synthesis/topic.md", store, cfg, 2)
        assert _check_cluster_below_threshold("wiki/synthesis/topic.md", store, cfg, 3)

    def test_wiki_row_climbing_out_of_the_data_root_is_not_live(self, tmp_path: Path):
        write_wiki_page(tmp_path, "entities", "member", "# Member\n")
        (cfg.data_root.parent / "outside.md").write_text("secret\n", encoding="utf-8")
        store = Store(cfg)
        _replace(store, "wiki/../../outside.md", SourceType.WIKI)
        citations = [
            make_citation(
                wiki_source="wiki/synthesis/topic.md",
                source_filename="wiki/../../outside.md",
                source_type=SourceType.WIKI,
            )
        ]
        store.add_citations(citations)
        assert _live_sources(citations, store, cfg) == set()


class TestCheckClusterBelowThreshold:
    def test_concepts_page_below_threshold(self, tmp_path: Path):
        write_source(tmp_path, "a.md", "content a")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="a.md"),
            make_citation(source_filename="gone1.md", citation_key="src2"),
            make_citation(source_filename="gone2.md", citation_key="src3"),
        ]
        store.source_ingested_at_map.return_value = {"a.md": "2024-01-01"}
        assert _check_cluster_below_threshold("wiki/synthesis/topic.md", store, cfg)

    def test_concepts_page_above_threshold(self, tmp_path: Path):
        write_source(tmp_path, "a.md", "content a")
        write_source(tmp_path, "b.md", "content b")
        write_source(tmp_path, "c.md", "content c")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="a.md"),
            make_citation(source_filename="b.md", citation_key="src2"),
            make_citation(source_filename="c.md", citation_key="src3"),
        ]
        store.source_ingested_at_map.return_value = {
            "a.md": "2024-01-01",
            "b.md": "2024-01-01",
            "c.md": "2024-01-01",
        }
        assert not _check_cluster_below_threshold("wiki/synthesis/topic.md", store, cfg)

    def test_unindexed_sources_drop_below_threshold(self, tmp_path: Path):
        # Sources removed with `lilbee remove` stay on disk but leave the index;
        # a synthesis page must count them gone and fall below the threshold, the
        # same rule the all-sources-deleted check applies to entity pages.
        write_source(tmp_path, "a.md", "a")
        write_source(tmp_path, "b.md", "b")
        write_source(tmp_path, "c.md", "c")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="a.md"),
            make_citation(source_filename="b.md", citation_key="src2"),
            make_citation(source_filename="c.md", citation_key="src3"),
        ]
        store.source_ingested_at_map.return_value = {}
        assert _check_cluster_below_threshold("wiki/synthesis/topic.md", store, cfg)

    def test_non_synthesis_page_skipped(self, tmp_path: Path):
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="gone.md"),
        ]
        assert not _check_cluster_below_threshold("wiki/summaries/doc.md", store, cfg)

    def test_synthesis_in_the_slug_is_not_a_synthesis_page(self, tmp_path: Path):
        """A summary whose slug happens to contain ``synthesis`` is under the
        summaries subdir, not synthesis. A substring match would treat it as a
        shrunken cluster and delete its rows on the first prune."""
        write_source(tmp_path, "a.md", "content a")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="a.md"),
            make_citation(source_filename="gone1.md", citation_key="src2"),
        ]
        assert not _check_cluster_below_threshold("wiki/summaries/synthesis/report.md", store, cfg)

    def test_synthesis_page_below_threshold(self, tmp_path: Path):
        write_source(tmp_path, "a.md", "content a")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="a.md"),
            make_citation(source_filename="gone1.md", citation_key="src2"),
            make_citation(source_filename="gone2.md", citation_key="src3"),
        ]
        store.source_ingested_at_map.return_value = {"a.md": "2024-01-01"}
        assert _check_cluster_below_threshold("wiki/synthesis/topic.md", store, cfg)

    def test_no_citations(self, tmp_path: Path):
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        assert not _check_cluster_below_threshold("wiki/synthesis/topic.md", store, cfg)


class TestCheckStaleMajority:
    def test_majority_stale(self, tmp_path: Path):
        write_source(tmp_path, "doc.md", "Updated content.")
        write_wiki_page(tmp_path, "summaries", "doc", "> Fact.[^src1]\n> Fact2.[^src2]\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_hash="old_hash", excerpt="old text"),
            make_citation(source_hash="old_hash", excerpt="old text 2", citation_key="src2"),
        ]
        assert _check_stale_majority("wiki/summaries/doc.md", store, cfg)

    def test_minority_stale(self, tmp_path: Path):
        source = write_source(tmp_path, "doc.md", "Good content here.")
        write_wiki_page(
            tmp_path,
            "summaries",
            "doc",
            "> Good content here.[^src1]\n> Other.[^src2]\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: doc.md, lines 1-5\n"
            "[^src2]: doc.md, lines 1-5\n",
        )
        store = MagicMock(spec=Store)
        good_hash = source_hash(source)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_hash=good_hash, excerpt="Good content"),
            make_citation(source_hash="old_hash", excerpt="old text", citation_key="src2"),
        ]
        # 1 out of 2 is stale = 50%, not >50%
        assert not _check_stale_majority("wiki/summaries/doc.md", store, cfg)

    def test_no_issues(self, tmp_path: Path):
        source = write_source(tmp_path, "doc.md", "Content.")
        write_wiki_page(
            tmp_path,
            "summaries",
            "doc",
            "> Content.[^src1]\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: doc.md, lines 1-5\n",
        )
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_hash=source_hash(source), excerpt="Content"),
        ]
        assert not _check_stale_majority("wiki/summaries/doc.md", store, cfg)

    def test_no_citations(self, tmp_path: Path):
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        assert not _check_stale_majority("wiki/summaries/doc.md", store, cfg)

    def test_issues_but_no_citations(self, tmp_path: Path):
        """Lint finds unmarked claims but store has no citation records."""
        write_wiki_page(
            tmp_path,
            "summaries",
            "orphan",
            "---\ntitle: Orphan\nsources: [doc.md]\n---\n\n"
            "An unmarked claim without any citation.\n",
        )
        store = MagicMock(spec=Store)
        # Lint finds unmarked claims, but no citations exist in the store
        store.get_citations_for_wiki.return_value = []
        assert not _check_stale_majority("wiki/summaries/orphan.md", store, cfg)


class TestArchivePage:
    def test_moves_file_and_cleans_store(self, tmp_path: Path):
        page = write_wiki_page(tmp_path, "summaries", "doc", "# Doc\n")
        wiki_root = tmp_path / "wiki"
        store = MagicMock(spec=Store)

        _archive_page("wiki/summaries/doc.md", wiki_root, store, cfg)

        assert not page.exists()
        # Archive mirrors the source subdir so cross-subdir slugs can't collide.
        archive_path = wiki_root / "archive" / "summaries" / "doc.md"
        assert archive_path.exists()
        assert archive_path.read_text() == "# Doc\n"
        store.delete_by_source.assert_called_once_with("wiki/summaries/doc.md", SourceType.WIKI)
        store.delete_citations_for_wiki.assert_called_once_with("wiki/summaries/doc.md")

    def test_the_file_moves_before_the_store_is_cleaned(self, tmp_path: Path):
        """The file goes first: a crash between the two steps leaves rows without a
        page, which reconciliation deletes. Rows-first would leave an uncited page
        on disk that every archival check reads as nothing to do."""
        page = write_wiki_page(tmp_path, "summaries", "doc", "# Doc\n")
        wiki_root = tmp_path / "wiki"
        store = MagicMock(spec=Store)
        page_present_at_delete: list[bool] = []
        store.delete_by_source.side_effect = lambda _s, _t: page_present_at_delete.append(
            page.exists()
        )

        _archive_page("wiki/summaries/doc.md", wiki_root, store, cfg)

        assert page_present_at_delete == [False]
        assert (wiki_root / "archive" / "summaries" / "doc.md").exists()

    def test_same_slug_across_subdirs_archived_separately(self, tmp_path: Path):
        """Same-slug pages from different subdirs archive to distinct paths instead
        of overwriting each other under a flat archive/."""
        write_wiki_page(tmp_path, "concepts", "foo", "# Concept foo\n")
        write_wiki_page(tmp_path, "entities", "foo", "# Entity foo\n")
        wiki_root = tmp_path / "wiki"
        store = MagicMock(spec=Store)

        _archive_page("wiki/concepts/foo.md", wiki_root, store, cfg)
        _archive_page("wiki/entities/foo.md", wiki_root, store, cfg)

        assert (wiki_root / "archive" / "concepts" / "foo.md").read_text() == "# Concept foo\n"
        assert (wiki_root / "archive" / "entities" / "foo.md").read_text() == "# Entity foo\n"

    def test_missing_file_still_cleans_store(self, tmp_path: Path):
        wiki_root = tmp_path / "wiki"
        wiki_root.mkdir(parents=True, exist_ok=True)
        store = MagicMock(spec=Store)

        _archive_page("wiki/summaries/missing.md", wiki_root, store, cfg)

        store.delete_by_source.assert_called_once()
        store.delete_citations_for_wiki.assert_called_once()

    def test_delete_failure_still_archives_the_file(self, tmp_path: Path):
        """A failed row delete does not undo the move: the page is archived and the
        stranded rows are reconciled on the next pass."""
        page = write_wiki_page(tmp_path, "summaries", "doc", "# Doc\n")
        wiki_root = tmp_path / "wiki"
        store = MagicMock(spec=Store)
        store.delete_by_source.side_effect = RuntimeError("commit conflict")

        _archive_page("wiki/summaries/doc.md", wiki_root, store, cfg)

        assert not page.exists()
        assert (wiki_root / "archive" / "summaries" / "doc.md").exists()


class TestPruneWiki:
    def test_archives_page_with_all_sources_deleted(self, tmp_path: Path):
        write_wiki_page(tmp_path, "summaries", "doc", "# Doc\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="deleted.md"),
        ]

        report = prune_wiki(store)

        assert report.archived_count == 1
        assert report.records[0].reason == "all cited sources deleted"
        assert not (tmp_path / "wiki" / "summaries" / "doc.md").exists()
        assert (tmp_path / "wiki" / "archive" / "summaries" / "doc.md").exists()

    def test_archives_synthesis_page_below_threshold(self, tmp_path: Path):
        write_wiki_page(tmp_path, "synthesis", "topic", "# Topic\n")
        write_source(tmp_path, "a.md", "content")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(
                wiki_source="wiki/synthesis/topic.md",
                source_filename="a.md",
            ),
            make_citation(
                wiki_source="wiki/synthesis/topic.md",
                source_filename="gone1.md",
                citation_key="src2",
            ),
            make_citation(
                wiki_source="wiki/synthesis/topic.md",
                source_filename="gone2.md",
                citation_key="src3",
            ),
        ]
        store.source_ingested_at_map.return_value = {"a.md": "2024-01-01"}

        report = prune_wiki(store)

        assert report.archived_count == 1
        assert "below 3" in report.records[0].reason

    def test_flags_page_with_stale_majority(self, tmp_path: Path):
        write_source(tmp_path, "doc.md", "New content.")
        write_wiki_page(tmp_path, "summaries", "doc", "> Old.[^src1]\n> Old2.[^src2]\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_hash="old_hash", excerpt="old text"),
            make_citation(source_hash="old_hash", excerpt="old text 2", citation_key="src2"),
        ]
        store.source_ingested_at_map.return_value = {"doc.md": "2024-01-01"}

        report = prune_wiki(store)

        assert report.flagged_count == 1
        assert report.records[0].action == PruneAction.FLAGGED
        # Page should still exist (not archived, just flagged)
        assert (tmp_path / "wiki" / "summaries" / "doc.md").exists()

    def test_no_wiki_dir_returns_empty(self, tmp_path: Path):
        store = MagicMock(spec=Store)
        report = prune_wiki(store)
        assert report.records == []

    def test_empty_wiki_dir(self, tmp_path: Path):
        (tmp_path / "wiki").mkdir()
        store = MagicMock(spec=Store)
        report = prune_wiki(store)
        assert report.records == []

    def test_healthy_page_not_pruned(self, tmp_path: Path):
        source = write_source(tmp_path, "doc.md", "Good content here.")
        write_wiki_page(
            tmp_path,
            "summaries",
            "doc",
            "> Good content here.[^src1]\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: doc.md, lines 1-5\n",
        )
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_hash=source_hash(source), excerpt="Good content"),
        ]
        store.source_ingested_at_map.return_value = {"doc.md": "2024-01-01"}

        report = prune_wiki(store)

        assert report.records == []
        assert (tmp_path / "wiki" / "summaries" / "doc.md").exists()

    def test_synthesis_page_with_enough_sources_not_pruned(self, tmp_path: Path):
        source_a = write_source(tmp_path, "a.md", "a")
        source_b = write_source(tmp_path, "b.md", "b")
        source_c = write_source(tmp_path, "c.md", "c")
        write_wiki_page(
            tmp_path,
            "synthesis",
            "topic",
            "> Content.[^src1]\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: a.md, lines 1-5\n",
        )
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(
                wiki_source="wiki/synthesis/topic.md",
                source_filename="a.md",
                source_hash=source_hash(source_a),
                excerpt="a",
            ),
            make_citation(
                wiki_source="wiki/synthesis/topic.md",
                source_filename="b.md",
                source_hash=source_hash(source_b),
                excerpt="b",
                citation_key="src2",
            ),
            make_citation(
                wiki_source="wiki/synthesis/topic.md",
                source_filename="c.md",
                source_hash=source_hash(source_c),
                excerpt="c",
                citation_key="src3",
            ),
        ]
        store.source_ingested_at_map.return_value = {
            "a.md": "2024-01-01",
            "b.md": "2024-01-01",
            "c.md": "2024-01-01",
        }

        report = prune_wiki(store)

        assert report.records == []

    def test_failed_cleanup_still_archives_and_reports(self, tmp_path: Path):
        """A page whose rows cannot be deleted is still archived and reported: the
        rows it left behind are reconciled on the next pass."""
        page = write_wiki_page(tmp_path, "summaries", "doc", "# Doc\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [make_citation(source_filename="deleted.md")]
        store.delete_by_source.side_effect = RuntimeError("commit conflict")

        report = prune_wiki(store)

        assert [r.action for r in report.records] == [PruneAction.ARCHIVED]
        assert not page.exists()
        assert (tmp_path / "wiki" / "archive" / "summaries" / "doc.md").exists()

    def test_uses_default_config_when_none(self, tmp_path: Path):
        store = MagicMock(spec=Store)
        # Should not raise: uses cfg as default
        report = prune_wiki(store, config=None)
        assert isinstance(report, PruneReport)


class TestReconcileOrphanRows:
    """Rows whose page is gone from the content subdirs are deleted on the next pass."""

    @staticmethod
    def _store(sources: set[str], citation_sources: set[str] | None = None) -> MagicMock:
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        store.wiki_chunk_sources.return_value = sources
        store.wiki_citation_sources.return_value = citation_sources or set()
        return store

    def test_page_still_on_disk_keeps_its_rows(self, tmp_path: Path):
        write_wiki_page(tmp_path, "summaries", "doc", "# Doc\n")
        store = self._store({"wiki/summaries/doc.md"})

        report = prune_wiki(store)

        assert report.records == []
        store.delete_by_source.assert_not_called()

    @pytest.mark.parametrize(
        ("wiki_source", "on_disk"),
        [
            ("wiki/summaries/gone.md", False),  # page deleted or never archived cleanly
            ("wiki/archive/summaries/old.md", True),  # archived, outside the content subdirs
            ("malformed", True),  # no subdir component at all
        ],
        ids=["deleted-page", "archived-page", "malformed-source"],
    )
    def test_orphaned_rows_are_deleted_and_recorded(
        self, tmp_path: Path, wiki_source: str, on_disk: bool
    ):
        """The last two are reconciled while their file is still on disk, which
        is the state _archive_page leaves behind. Only a page under a content
        subdir keeps its rows. With every case's file absent the is_file() half
        decides all three alone and the subdir classification could be deleted
        outright, letting archived pages serve from search forever."""
        write_wiki_page(tmp_path, "summaries", "keeper", "# Keeper\n")
        if on_disk:
            page = tmp_path / "wiki" / wiki_source.removeprefix("wiki/")
            page.parent.mkdir(parents=True, exist_ok=True)
            page.write_text("# Retired\n")
        store = self._store({wiki_source})

        report = prune_wiki(store)

        assert [r.wiki_source for r in report.records] == [wiki_source]
        assert report.records[0].action == PruneAction.RECONCILED
        store.delete_by_source.assert_called_once_with(wiki_source, SourceType.WIKI)
        store.delete_citations_for_wiki.assert_called_once_with(wiki_source)
        assert "reconciled" in (tmp_path / "wiki" / "log.md").read_text()

    def test_a_deleted_wiki_dir_is_not_recreated(self, tmp_path: Path):
        """Reconciling rows for a wiki the user removed must not write it back."""
        store = self._store({"wiki/summaries/gone.md"})

        report = prune_wiki(store)

        assert report.reconciled_count == 1
        assert not (tmp_path / "wiki").exists()

    def test_citation_only_orphan_is_reconciled(self, tmp_path: Path):
        store = self._store(set(), citation_sources={"wiki/entities/ghost.md"})

        report = prune_wiki(store)

        assert [r.wiki_source for r in report.records] == ["wiki/entities/ghost.md"]
        assert report.records[0].action == PruneAction.RECONCILED
        store.delete_citations_for_wiki.assert_called_once_with("wiki/entities/ghost.md")

    def test_failed_delete_is_not_recorded(self, tmp_path: Path):
        store = self._store({"wiki/summaries/gone.md"})
        store.delete_by_source.side_effect = RuntimeError("commit conflict")

        report = prune_wiki(store)

        assert report.records == []

    def test_swallowed_citation_delete_is_not_recorded(self, tmp_path: Path):
        store = self._store({"wiki/summaries/gone.md"})
        store.delete_citations_for_wiki.return_value = False

        report = prune_wiki(store)

        assert report.records == []


class TestPruneCancellation:
    """Each page costs a store lookup, so a large wiki has to be stoppable."""

    def test_a_set_token_stops_the_scan_before_touching_pages(self, tmp_path: Path):
        import threading

        write_wiki_page(tmp_path, "summaries", "doc", "# Doc\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="deleted.md"),
        ]

        cancel = threading.Event()
        cancel.set()
        report = prune_wiki(store, cancel=cancel)

        assert report.archived_count == 0, "a cancelled prune still archived a page"
        assert (tmp_path / "wiki" / "summaries" / "doc.md").exists()

    def test_an_unset_token_prunes_as_usual(self, tmp_path: Path):
        import threading

        write_wiki_page(tmp_path, "summaries", "doc", "# Doc\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="deleted.md"),
        ]

        report = prune_wiki(store, cancel=threading.Event())

        assert report.archived_count == 1
        assert not (tmp_path / "wiki" / "summaries" / "doc.md").exists()
