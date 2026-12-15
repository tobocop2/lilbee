"""Tests for wiki page linting."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from conftest import make_citation, source_hash, write_source, write_wiki_page
from lilbee.core.config import cfg
from lilbee.core.frontmatter import parse_frontmatter
from lilbee.data.store import SearchChunk, SourceType, Store
from lilbee.wiki.lint import (
    IssueSeverity,
    IssueType,
    LintIssue,
    LintReport,
    _lint_model_changed,
    lint_all,
    lint_changed_sources,
    lint_wiki_page,
)
from tests.test_source_writes import _batch, _replace


@pytest.fixture(autouse=True)
def isolated_env(wiki_isolated_env: Path):
    yield wiki_isolated_env


class TestLintReport:
    def test_empty_report(self):
        report = LintReport()
        assert report.error_count == 0
        assert report.warning_count == 0

    def test_counts(self):
        report = LintReport(
            issues=[
                LintIssue("p.md", IssueSeverity.ERROR, "bad"),
                LintIssue("p.md", IssueSeverity.WARNING, "meh"),
                LintIssue("p.md", IssueSeverity.WARNING, "meh2"),
            ]
        )
        assert report.error_count == 1
        assert report.warning_count == 2


def _chunk(text: str, source: str = "doc.md") -> SearchChunk:
    return SearchChunk(
        source=source,
        content_type="text",
        chunk_type="raw",
        page_start=0,
        page_end=0,
        line_start=0,
        line_end=0,
        chunk=text,
        chunk_index=0,
        vector=[0.1] * cfg.embedding_dim,
    )


class TestLintWikiPage:
    def test_valid_citation_no_issues(self, tmp_path: Path):
        source = write_source(tmp_path, "doc.md", "Python supports gradual typing.")
        write_wiki_page(
            tmp_path,
            "summaries",
            "doc",
            "> Python supports gradual typing.[^src1]\n\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: doc.md, lines 1-5\n",
        )
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(
                source_hash=source_hash(source),
                excerpt="gradual typing",
            ),
        ]
        store.get_chunks_by_source.side_effect = lambda name, source_type: (
            [_chunk("Python supports gradual typing.")]
            if source_type == SourceType.DOCUMENT
            else []
        )
        issues = lint_wiki_page("wiki/summaries/doc.md", store)
        assert issues == []
        assert store.get_chunks_by_source.call_args.args[1] == SourceType.DOCUMENT

    def test_excerpt_from_extracted_text_verifies_against_a_binary_source(self, tmp_path: Path):
        """The excerpt came from the extracted chunks; a PDF's raw bytes never contain it."""
        source = write_source(tmp_path, "manual.pdf", "%PDF-1.4 binary garble")
        write_wiki_page(tmp_path, "summaries", "doc", "> Brakes wear.[^src1]\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(
                source_filename="manual.pdf",
                source_hash=source_hash(source),
                excerpt="Brakes wear over time",
            ),
        ]
        store.get_chunks_by_source.return_value = [
            _chunk("Brakes wear over time.", source="manual.pdf")
        ]
        issues = lint_wiki_page("wiki/summaries/doc.md", store)
        assert issues == []

    def test_source_pruned_of_its_chunks_is_not_flagged(self, tmp_path: Path):
        """``wiki_prune_raw`` deletes a published page's source chunks, leaving the
        file present and unchanged. Those citations were verified at build time and
        must not warn on every lint run afterwards."""
        source = write_source(tmp_path, "doc.md", "Python supports gradual typing.")
        write_wiki_page(tmp_path, "summaries", "doc", "> Fact.[^src1]\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_hash=source_hash(source), excerpt="gradual typing"),
        ]
        store.get_chunks_by_source.return_value = []
        assert lint_wiki_page("wiki/summaries/doc.md", store) == []

    def test_cited_wiki_page_on_disk_is_not_missing(self, tmp_path: Path):
        """A synthesis page cites a wiki page. The real resolver looks under the documents
        folder, so only the source row's wiki type sends the check to the wiki folder."""
        member = write_wiki_page(tmp_path, "entities", "member", "# Member\n")
        write_wiki_page(tmp_path, "synthesis", "topic", "> Fact.[^src1]\n")
        store = Store(cfg)
        _replace(store, "wiki/entities/member.md", SourceType.WIKI)
        store.add_citations(
            [
                make_citation(
                    wiki_source="wiki/synthesis/topic.md",
                    source_filename="wiki/entities/member.md",
                    source_type=SourceType.WIKI,
                    source_hash=source_hash(member),
                    excerpt="member.md body",
                )
            ]
        )
        assert lint_wiki_page("wiki/synthesis/topic.md", store) == []

    def test_cited_wiki_page_missing_from_disk_is_error(self, tmp_path: Path):
        write_wiki_page(tmp_path, "synthesis", "topic", "> Fact.[^src1]\n")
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
        issues = lint_wiki_page("wiki/synthesis/topic.md", store)
        assert [i.issue_type for i in issues] == [IssueType.SOURCE_MISSING]

    def test_document_in_a_folder_named_like_the_wiki_is_not_a_page(self, tmp_path: Path):
        """The row's type picks the folder: a document row under a wiki-looking name is read
        from the documents folder, and a page file of that name does not stand in for it."""
        write_wiki_page(tmp_path, "entities", "notes", "# Page\n")
        write_wiki_page(tmp_path, "synthesis", "topic", "> Fact.[^src1]\n")
        store = Store(cfg)
        _replace(store, "wiki/entities/notes.md", SourceType.DOCUMENT)
        store.add_citations(
            [
                make_citation(
                    wiki_source="wiki/synthesis/topic.md",
                    source_filename="wiki/entities/notes.md",
                )
            ]
        )
        issues = lint_wiki_page("wiki/synthesis/topic.md", store)
        assert [i.issue_type for i in issues] == [IssueType.SOURCE_MISSING]

    def test_a_document_sharing_a_name_with_a_page_is_linted_as_a_document(self, tmp_path: Path):
        """A citation of the document reads the documents folder though a page row has the name."""
        name = "wiki/entities/notes.md"
        document = write_source(tmp_path, name, "the document")
        write_wiki_page(tmp_path, "synthesis", "topic", "> Fact.[^src1]\n")
        store = Store(cfg)
        _batch(store, name, SourceType.DOCUMENT)
        _replace(store, name, SourceType.WIKI)
        store.add_citations(
            [
                make_citation(
                    wiki_source="wiki/synthesis/topic.md",
                    source_filename=name,
                    source_hash=source_hash(document),
                    excerpt="notes.md body",
                )
            ]
        )
        assert lint_wiki_page("wiki/synthesis/topic.md", store) == []

    def test_a_page_sharing_a_name_with_a_document_is_linted_as_a_page(self, tmp_path: Path):
        name = "wiki/entities/notes.md"
        write_source(tmp_path, name, "the document")
        write_wiki_page(tmp_path, "synthesis", "topic", "> Fact.[^src1]\n")
        store = Store(cfg)
        _batch(store, name, SourceType.DOCUMENT)
        _replace(store, name, SourceType.WIKI)
        store.add_citations(
            [
                make_citation(
                    wiki_source="wiki/synthesis/topic.md",
                    source_filename=name,
                    source_type=SourceType.WIKI,
                )
            ]
        )
        issues = lint_wiki_page("wiki/synthesis/topic.md", store)
        assert [i.issue_type for i in issues] == [IssueType.SOURCE_MISSING]

    def test_wiki_row_climbing_out_of_the_data_root_is_path_traversal(self, tmp_path: Path):
        outside = cfg.data_root.parent / "outside.md"
        outside.write_text("secret\n", encoding="utf-8")
        write_wiki_page(tmp_path, "synthesis", "topic", "> Fact.[^src1]\n")
        store = Store(cfg)
        _replace(store, "wiki/../../outside.md", SourceType.WIKI)
        store.add_citations(
            [
                make_citation(
                    wiki_source="wiki/synthesis/topic.md",
                    source_filename="wiki/../../outside.md",
                    source_type=SourceType.WIKI,
                    source_hash=source_hash(outside),
                )
            ]
        )
        issues = lint_wiki_page("wiki/synthesis/topic.md", store)
        assert [i.issue_type for i in issues] == [IssueType.PATH_TRAVERSAL]

    def test_citations_of_one_page_make_one_wiki_lookup(self, tmp_path: Path):
        write_wiki_page(tmp_path, "synthesis", "topic", "> Fact.[^src1]\n")
        store = Store(cfg)
        for name in ("wiki/entities/a.md", "wiki/entities/b.md"):
            _replace(store, name, SourceType.WIKI)
        store.add_citations(
            [
                make_citation(
                    wiki_source="wiki/synthesis/topic.md",
                    source_filename=name,
                    source_type=SourceType.WIKI,
                    citation_key=key,
                )
                for name, key in (("wiki/entities/a.md", "src1"), ("wiki/entities/b.md", "src2"))
            ]
        )
        lookups = MagicMock(wraps=store.source_ids)
        store.source_ids = lookups  # type: ignore[method-assign]
        lint_wiki_page("wiki/synthesis/topic.md", store)
        assert lookups.call_count == 1

    def test_deleted_source_is_error(self, tmp_path: Path):
        write_wiki_page(tmp_path, "summaries", "doc", "> Fact.[^src1]\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="deleted.md"),
        ]
        issues = lint_wiki_page("wiki/summaries/doc.md", store)
        assert len(issues) == 1
        assert issues[0].severity == IssueSeverity.ERROR
        assert "deleted" in issues[0].message.lower()

    def test_stale_hash_is_warning(self, tmp_path: Path):
        write_source(tmp_path, "doc.md", "Updated content.")
        write_wiki_page(tmp_path, "summaries", "doc", "> Fact.[^src1]\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(source_hash="old_hash", excerpt="Updated content"),
        ]
        issues = lint_wiki_page("wiki/summaries/doc.md", store)
        assert any(i.severity == IssueSeverity.WARNING for i in issues)
        assert any("stale" in i.message.lower() for i in issues)

    def test_excerpt_missing_is_warning(self, tmp_path: Path):
        source = write_source(tmp_path, "doc.md", "Completely different text.")
        write_wiki_page(tmp_path, "summaries", "doc", "> Fact.[^src1]\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(
                source_hash=source_hash(source),
                excerpt="not in source at all",
            ),
        ]
        store.get_chunks_by_source.return_value = [_chunk("Completely different text.")]
        issues = lint_wiki_page("wiki/summaries/doc.md", store)
        assert any("excerpt" in i.message.lower() for i in issues)

    def test_unmarked_claims_detected(self, tmp_path: Path):
        write_wiki_page(
            tmp_path,
            "summaries",
            "doc",
            "# Title\n\nUnmarked claim here.\n\n> Cited.[^src1]\n",
        )
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        issues = lint_wiki_page("wiki/summaries/doc.md", store)
        assert any("unmarked" in i.message.lower() for i in issues)

    def test_no_issues_when_wiki_page_missing(self, tmp_path: Path):
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        issues = lint_wiki_page("wiki/summaries/missing.md", store)
        assert issues == []

    def test_no_citations_only_checks_unmarked(self, tmp_path: Path):
        write_wiki_page(
            tmp_path,
            "summaries",
            "doc",
            "> All cited.[^src1]\n\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: doc.md, lines 1-5\n",
        )
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        issues = lint_wiki_page("wiki/summaries/doc.md", store)
        assert issues == []


class TestLintChangedSources:
    def test_lints_pages_citing_changed_source(self, tmp_path: Path):
        write_wiki_page(tmp_path, "summaries", "doc", "> Fact.[^src1]\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_source.return_value = [
            make_citation(source_filename="doc.md"),
        ]
        store.get_citations_for_wiki.return_value = [
            make_citation(source_filename="doc.md"),
        ]
        report = lint_changed_sources(["doc.md"], store)
        assert isinstance(report, LintReport)
        # Source doesn't exist, so we get an error
        assert report.error_count >= 1

    def test_deduplicates_pages(self, tmp_path: Path):
        write_wiki_page(tmp_path, "summaries", "doc", "> Fact.[^src1]\n")
        rec = make_citation(source_filename="doc.md")
        store = MagicMock(spec=Store)
        # Both changed sources point to the same wiki page
        store.get_citations_for_source.return_value = [rec]
        store.get_citations_for_wiki.return_value = [rec]
        lint_changed_sources(["doc.md", "doc2.md"], store)
        # Should only lint the page once
        store.get_citations_for_wiki.assert_called_once()

    def test_an_explicit_config_is_used_for_the_lint(self, tmp_path: Path):
        other_root = tmp_path / "other"
        write_wiki_page(other_root, "summaries", "doc", "# Title\n\nUnmarked claim here.\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_source.return_value = [make_citation(source_filename="doc.md")]
        store.get_citations_for_wiki.return_value = []
        explicit = cfg.model_copy(update={"data_root": other_root})
        assert explicit.data_root != cfg.data_root
        report = lint_changed_sources(["doc.md"], store, config=explicit)
        # The page exists only under the explicit config's root, so a lint that read the
        # global config would find nothing to flag.
        assert any("unmarked" in i.message.lower() for i in report.issues)

    def test_empty_sources_returns_empty_report(self):
        store = MagicMock(spec=Store)
        report = lint_changed_sources([], store)
        assert report.error_count == 0
        assert report.warning_count == 0

    def test_no_citations_for_source(self):
        store = MagicMock(spec=Store)
        store.get_citations_for_source.return_value = []
        report = lint_changed_sources(["orphan.md"], store)
        assert report.issues == []


class TestLintAll:
    def test_lints_all_wiki_pages(self, tmp_path: Path):
        write_wiki_page(
            tmp_path,
            "summaries",
            "a",
            "Unmarked claim.\n",
        )
        write_wiki_page(
            tmp_path,
            "synthesis",
            "b",
            "Another unmarked claim.\n",
        )
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        report = lint_all(store)
        assert report.warning_count >= 2

    def test_ignores_drafts_and_archive(self, tmp_path: Path):
        write_wiki_page(tmp_path, "drafts", "d", "Unmarked in draft.\n")
        write_wiki_page(tmp_path, "archive", "a", "Unmarked in archive.\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        report = lint_all(store)
        assert report.issues == []

    def test_no_wiki_dir_returns_empty(self, tmp_path: Path):
        store = MagicMock(spec=Store)
        report = lint_all(store)
        assert report.issues == []

    def test_empty_wiki_dir(self, tmp_path: Path):
        (tmp_path / "wiki").mkdir()
        store = MagicMock(spec=Store)
        report = lint_all(store)
        assert report.issues == []

    def test_lints_nested_per_source_pages(self, tmp_path: Path):
        """Pages under per-source subdirectories (stage-1 layout) are lint-scanned."""
        source = write_source(tmp_path, "cv-manual.pdf", "Content.")
        write_wiki_page(
            tmp_path,
            "summaries",
            "cv-manual/page-0001",
            '> Content.[^src1]\n\n[^src1]: cv-manual.pdf, excerpt: "Content."\n',
        )
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [
            make_citation(
                wiki_source="wiki/summaries/cv-manual/page-0001.md",
                source_filename="cv-manual.pdf",
                source_hash=source_hash(source),
                excerpt="Content.",
            )
        ]
        store.get_chunks_by_source.return_value = [_chunk("Content.", source="cv-manual.pdf")]
        report = lint_all(store)
        # Reverse lookup must have been called with the nested wiki_source key.
        store.get_citations_for_wiki.assert_any_call("wiki/summaries/cv-manual/page-0001.md")
        assert report.error_count == 0


class TestLintWritesLogEntry:
    def test_lint_all_appends_lint_entry_to_log(self, tmp_path: Path) -> None:
        write_wiki_page(tmp_path, "concepts", "braking", "# Braking\n\nText.\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        lint_all(store)
        log_path = tmp_path / "wiki" / "log.md"
        assert log_path.exists()
        content = log_path.read_text()
        assert "lint |" in content

    def test_lint_all_record_log_false_does_not_write_log(self, tmp_path: Path) -> None:
        """A read-only status check (record_log=False) must not mutate log.md."""
        write_wiki_page(tmp_path, "concepts", "braking", "# Braking\n\nText.\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        lint_all(store, record_log=False)
        assert not (tmp_path / "wiki" / "log.md").exists()


class TestOrphanDetection:
    def test_links_with_a_blank_target_count_for_no_page(self, tmp_path: Path):
        write_wiki_page(tmp_path, "concepts", "braking", "# Braking\n\nText.\n")
        write_wiki_page(tmp_path, "summaries", "doc", "Blank [[ ]] and [[ |label]] links.\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        report = lint_all(store)
        orphans = {
            i.wiki_source
            for i in report.issues
            if i.issue_type is not None and i.issue_type.value == "orphan"
        }
        assert orphans == {"wiki/concepts/braking.md"}

    def test_orphan_concept_flagged(self, tmp_path: Path):
        write_wiki_page(tmp_path, "concepts", "braking", "# Braking\n\nText.\n")
        write_wiki_page(tmp_path, "concepts", "linked", "# Linked\n\nText.\n")
        # Someone links to "linked" but nobody links to "braking".
        write_wiki_page(tmp_path, "summaries", "doc", "See [[linked]] for details.\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        report = lint_all(store)
        orphan_issues = [
            i for i in report.issues if i.issue_type is not None and i.issue_type.value == "orphan"
        ]
        slugs = {issue.wiki_source for issue in orphan_issues}
        assert "wiki/concepts/braking.md" in slugs
        assert "wiki/concepts/linked.md" not in slugs

    def test_orphan_detection_ignores_non_concept_subdirs(self, tmp_path: Path):
        # Summaries/synthesis pages are never flagged as orphans even if
        # nobody links to them; the graph centerpiece is concepts+entities.
        write_wiki_page(tmp_path, "summaries", "loose-doc", "# Loose doc\n\nText.\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        report = lint_all(store)
        orphan_issues = [
            i for i in report.issues if i.issue_type is not None and i.issue_type.value == "orphan"
        ]
        assert orphan_issues == []

    def test_link_only_from_draft_does_not_exempt_orphan(self, tmp_path: Path):
        # A [[slug]] living only in a draft must not keep the live
        # concept page off the orphan list (no published page links it).
        write_wiki_page(tmp_path, "concepts", "braking", "# Braking\n\nText.\n")
        write_wiki_page(tmp_path, "drafts", "wip", "Mentions [[braking]] but unpublished.\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        report = lint_all(store)
        orphan_slugs = {
            i.wiki_source
            for i in report.issues
            if i.issue_type is not None and i.issue_type.value == "orphan"
        }
        assert "wiki/concepts/braking.md" in orphan_slugs

    def test_link_only_from_archive_does_not_exempt_orphan(self, tmp_path: Path):
        write_wiki_page(tmp_path, "concepts", "braking", "# Braking\n\nText.\n")
        write_wiki_page(tmp_path, "archive", "old", "Mentions [[braking]].\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        report = lint_all(store)
        orphan_slugs = {
            i.wiki_source
            for i in report.issues
            if i.issue_type is not None and i.issue_type.value == "orphan"
        }
        assert "wiki/concepts/braking.md" in orphan_slugs

    def test_entity_page_with_incoming_link_is_not_orphan(self, tmp_path: Path):
        write_wiki_page(tmp_path, "entities", "henry-ford", "# Henry Ford\n\nText.\n")
        write_wiki_page(
            tmp_path,
            "concepts",
            "motor-company",
            "Linked via [[henry-ford]] alias.\n",
        )
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        report = lint_all(store)
        orphan_slugs = {
            i.wiki_source
            for i in report.issues
            if i.issue_type is not None and i.issue_type.value == "orphan"
        }
        assert "wiki/entities/henry-ford.md" not in orphan_slugs

    def test_alias_link_form_counts_as_inbound(self, tmp_path: Path):
        # [[slug|display text]] should still count: slug is the left side.
        write_wiki_page(tmp_path, "concepts", "braking", "# Braking\n\nText.\n")
        write_wiki_page(tmp_path, "summaries", "doc", "See [[braking|the brake chapter]].\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        report = lint_all(store)
        orphan_slugs = {
            i.wiki_source
            for i in report.issues
            if i.issue_type is not None and i.issue_type.value == "orphan"
        }
        assert "wiki/concepts/braking.md" not in orphan_slugs


class TestPathTraversalDefense:
    def test_citation_with_traversal_path_returns_error(self, tmp_path: Path):
        write_source(tmp_path, "legit.md", "content")
        cit = make_citation(
            wiki_source="wiki/summaries/doc.md",
            source_filename="../../etc/passwd",
        )
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [cit]
        issues = lint_wiki_page("wiki/summaries/doc.md", store)
        error_issues = [i for i in issues if i.severity == IssueSeverity.ERROR]
        assert any("escapes its root" in i.message for i in error_issues)

    def test_wiki_source_traversal_does_not_read_outside_wiki_root(self, tmp_path: Path):
        """A traversal wiki_source must not read/disclose a file outside wiki_root."""
        secret = cfg.data_root.parent / "secret.md"
        secret.write_text("UNMARKEDSECRET disclosed claim line\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        issues = lint_wiki_page("../../secret.md", store)
        assert issues == []
        assert all("UNMARKEDSECRET" not in i.message for i in issues)


class TestParseFrontmatter:
    def test_extracts_field(self):
        text = "---\ngenerated_by: qwen3:8b\ngenerated_at: 2026-01-01\n---\n\n# Page"
        assert parse_frontmatter(text).get("generated_by") == "qwen3:8b"

    def test_missing_field(self):
        text = "---\ngenerated_at: 2026-01-01\n---\n\n# Page"
        assert parse_frontmatter(text).get("generated_by") is None

    def test_no_frontmatter(self):
        text = "# Just a heading\n\nSome content."
        assert parse_frontmatter(text) == {}

    def test_unclosed_frontmatter(self):
        text = "---\ngenerated_by: model\nno closing fence"
        assert parse_frontmatter(text) == {}


class TestLintModelChanged:
    def test_same_model_no_issue(self):
        text = f"---\ngenerated_by: {cfg.chat_model}\n---\n\n# Doc\n"
        result = _lint_model_changed("wiki/summaries/doc.md", text, cfg)
        assert result is None

    def test_different_model_flags_issue(self):
        text = "---\ngenerated_by: org/Old-Model-GGUF/old-Q4_K_M.gguf\n---\n\n# Doc\n"
        result = _lint_model_changed("wiki/summaries/doc.md", text, cfg)
        assert result is not None
        assert result.severity == IssueSeverity.WARNING
        assert "model_changed" in result.message
        assert "old" in result.message.lower()
        assert cfg.chat_model in result.message

    def test_no_frontmatter_no_issue(self):
        text = "# No frontmatter\n\nJust content.\n"
        result = _lint_model_changed("wiki/summaries/doc.md", text, cfg)
        assert result is None

    def test_model_changed_in_lint_wiki_page(self, tmp_path: Path):
        """model_changed shows up through lint_wiki_page integration."""
        write_wiki_page(
            tmp_path,
            "summaries",
            "doc",
            "---\ngenerated_by: different-model\n---\n\n> Cited.[^src1]\n",
        )
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        issues = lint_wiki_page("wiki/summaries/doc.md", store)
        assert any("model_changed" in i.message for i in issues)

    def test_model_changed_does_not_trigger_regen(self):
        """Model change is a warning, not an error: no auto-regeneration."""
        text = "---\ngenerated_by: old-model\n---\n\n# Doc\n"
        result = _lint_model_changed("wiki/summaries/doc.md", text, cfg)
        assert result is not None
        assert result.severity == IssueSeverity.WARNING  # warning, not error


class TestLintCancellation:
    """Each page costs a citation lookup, so a large wiki has to be stoppable."""

    def test_a_set_token_stops_the_scan_and_reports_what_it_found(self, tmp_path: Path):
        import threading

        write_wiki_page(tmp_path, "entities", "a", "Unmarked claim one.\n")
        write_wiki_page(tmp_path, "entities", "b", "Unmarked claim two.\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []

        cancel = threading.Event()
        cancel.set()  # already cancelled on entry
        report = lint_all(store, cancel=cancel)

        assert store.get_citations_for_wiki.call_count == 0, "the scan kept looking up pages"
        assert report.issues == [] or all(i is not None for i in report.issues)

    def test_an_unset_token_scans_every_page(self, tmp_path: Path):
        import threading

        write_wiki_page(tmp_path, "entities", "a", "Unmarked claim one.\n")
        write_wiki_page(tmp_path, "entities", "b", "Unmarked claim two.\n")
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []

        lint_all(store, cancel=threading.Event())
        assert store.get_citations_for_wiki.call_count == 2


class TestACitationAmongPageCitationsOfTheSameName:
    def test_a_document_citation_is_read_from_the_documents_folder_beside_a_page_citation(
        self, tmp_path: Path
    ):
        name = "wiki/entities/notes.md"
        document = write_source(tmp_path, name, "the document")
        page = write_wiki_page(tmp_path, "entities", "notes", "# Page\n")
        write_wiki_page(tmp_path, "synthesis", "topic", "> Fact.[^src1] More.[^src2]\n")
        store = Store(cfg)
        _batch(store, name, SourceType.DOCUMENT)
        _replace(store, name, SourceType.WIKI)
        store.add_citations(
            [
                make_citation(
                    wiki_source="wiki/synthesis/topic.md",
                    source_filename=name,
                    source_type=SourceType.WIKI,
                    source_hash=source_hash(page),
                    excerpt="notes.md body",
                    citation_key="src1",
                ),
                make_citation(
                    wiki_source="wiki/synthesis/topic.md",
                    source_filename=name,
                    source_hash=source_hash(document),
                    excerpt="notes.md body",
                    citation_key="src2",
                ),
            ]
        )
        assert lint_wiki_page("wiki/synthesis/topic.md", store) == []


class TestEachIssueNamesItsPage:
    PAGE = "wiki/summaries/doc.md"

    def _lint(self, tmp_path: Path, record: dict[str, Any], content: str) -> list[LintIssue]:
        write_wiki_page(tmp_path, "summaries", "doc", content)
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = [make_citation(**record)]
        store.get_chunks_by_source.return_value = [_chunk("Other text entirely.")]
        return lint_wiki_page(self.PAGE, store)

    def test_a_citation_climbing_out_of_every_root(self, tmp_path: Path):
        issues = self._lint(tmp_path, {"source_filename": "../../outside.md"}, "> Fact.[^src1]\n")
        assert [(i.issue_type, i.wiki_source) for i in issues] == [
            (IssueType.PATH_TRAVERSAL, self.PAGE)
        ]

    def test_a_deleted_source(self, tmp_path: Path):
        issues = self._lint(tmp_path, {"source_filename": "gone.md"}, "> Fact.[^src1]\n")
        assert [(i.issue_type, i.wiki_source) for i in issues] == [
            (IssueType.SOURCE_MISSING, self.PAGE)
        ]

    def test_a_changed_source(self, tmp_path: Path):
        write_source(tmp_path, "doc.md", "changed")
        issues = self._lint(tmp_path, {"source_hash": "old"}, "> Fact.[^src1]\n")
        assert [(i.issue_type, i.wiki_source) for i in issues] == [
            (IssueType.STALE_HASH, self.PAGE)
        ]

    def test_an_excerpt_missing_from_the_source(self, tmp_path: Path):
        source = write_source(tmp_path, "doc.md", "the document")
        record = {"source_hash": source_hash(source), "excerpt": "absent words"}
        issues = self._lint(tmp_path, record, "> Fact.[^src1]\n")
        assert [(i.issue_type, i.wiki_source) for i in issues] == [
            (IssueType.EXCERPT_MISSING, self.PAGE)
        ]

    def test_an_unmarked_claim_and_a_changed_model(self, tmp_path: Path):
        content = "---\ngenerated_by: old/model\n---\n\nPlain.\n"
        write_wiki_page(tmp_path, "summaries", "doc", content)
        store = MagicMock(spec=Store)
        store.get_citations_for_wiki.return_value = []
        issues = lint_wiki_page(self.PAGE, store)
        assert {i.issue_type for i in issues} == {IssueType.UNMARKED_CLAIM, IssueType.MODEL_CHANGED}
        assert {i.wiki_source for i in issues} == {self.PAGE}
