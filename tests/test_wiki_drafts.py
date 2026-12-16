"""Tests for the wiki drafts review surface (B1)."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from lilbee.core.config import cfg
from lilbee.data.store import SearchChunk, SourceType
from lilbee.wiki.drafts import (
    AcceptResult,
    DraftInfo,
    PendingKind,
    StaleDraftError,
    UnindexedDraftError,
    UnverifiedDraftError,
    _base_slug_for_collision,
    accept_draft,
    diff_draft,
    list_drafts,
    reject_draft,
)
from lilbee.wiki.persistence import divert_concept_collision, divert_to_drafts
from lilbee.wiki.prune import prune_wiki
from lilbee.wiki.shared import (
    PENDING_MARKER_KEYWORD_COLLISION,
    PENDING_MARKER_KEYWORD_PARSE,
    WikiSubdir,
)

pytestmark = pytest.mark.usefixtures("counting_provider")


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _make_newer(path: Path, reference: Path) -> None:
    """Set *path*'s mtime a second past *reference*'s, deterministically."""
    stamp = reference.stat().st_mtime + 1
    os.utime(path, (stamp, stamp))


def _draft_content(
    body: str = "body",
    *,
    faithfulness: float | None = 0.85,
    drift_pct: int | None = None,
    bad_title: bool = False,
    origin: str | None = None,
) -> str:
    drift_marker = ""
    if drift_pct is not None:
        origin_note = f"; origin: {origin}" if origin else ""
        drift_marker = (
            f"<!-- DRIFT: {drift_pct}% content changed{origin_note} "
            "- flagged for human review -->\n\n"
        )
    fm_lines = ["---"]
    if faithfulness is not None:
        fm_lines.append(f"faithfulness_score: {faithfulness}")
    if bad_title:
        fm_lines.append("bad_title: true")
    fm_lines.append("---")
    frontmatter = "\n".join(fm_lines) + "\n"
    return f"{drift_marker}{frontmatter}\n{body}\n"


class TestListDrafts:
    def test_returns_empty_when_no_drafts_dir(self, tmp_path: Path) -> None:
        assert list_drafts(tmp_path / "wiki") == []

    def test_returns_empty_when_drafts_dir_is_empty(self, tmp_path: Path) -> None:
        (tmp_path / "wiki" / WikiSubdir.DRAFTS).mkdir(parents=True)
        assert list_drafts(tmp_path / "wiki") == []

    def test_lists_drafts_with_frontmatter_fields(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(
            wiki_root / WikiSubdir.DRAFTS / "chevrolet.md",
            _draft_content("Chevrolet body", faithfulness=0.85, drift_pct=32),
        )
        drafts = list_drafts(wiki_root)
        assert len(drafts) == 1
        d = drafts[0]
        assert d.slug == "chevrolet"
        assert d.faithfulness_score == pytest.approx(0.85)
        assert d.drift_ratio == pytest.approx(0.32)
        assert d.bad_title is False
        assert d.published_exists is False

    def test_pairs_draft_with_existing_published_page(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.DRAFTS / "chevrolet.md", _draft_content())
        _write(
            wiki_root / WikiSubdir.SUMMARIES / "chevrolet.md",
            "---\n---\n\nPublished chevrolet summary\n",
        )
        drafts = list_drafts(wiki_root)
        assert drafts[0].published_exists is True
        assert drafts[0].published_path is not None
        assert drafts[0].published_path.name == "chevrolet.md"
        assert WikiSubdir.SUMMARIES in drafts[0].published_path.parts

    def test_recurses_into_per_source_draft_nesting(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.DRAFTS / "cars" / "caprice.md", _draft_content())
        drafts = list_drafts(wiki_root)
        assert len(drafts) == 1
        assert drafts[0].slug == "cars/caprice"

    def test_bad_title_flag_surfaces_from_frontmatter(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(
            wiki_root / WikiSubdir.DRAFTS / "garbage.md",
            _draft_content(bad_title=True),
        )
        [d] = list_drafts(wiki_root)
        assert d.bad_title is True

    def test_non_numeric_faithfulness_coerces_to_none(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(
            wiki_root / WikiSubdir.DRAFTS / "weird.md",
            "---\nfaithfulness_score: not-a-number\n---\n\nbody\n",
        )
        [d] = list_drafts(wiki_root)
        assert d.faithfulness_score is None

    def test_draft_info_to_dict_shape(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.DRAFTS / "x.md", _draft_content(drift_pct=20))
        d = list_drafts(wiki_root)[0]
        payload = d.to_dict()
        assert payload["slug"] == "x"
        assert payload["drift_ratio"] == pytest.approx(0.20)
        assert payload["bad_title"] is False
        assert payload["published_exists"] is False


class TestDiffDraft:
    def test_raises_when_draft_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            diff_draft("absent", tmp_path / "wiki", MagicMock())

    def test_diff_against_published_shows_delta(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.SUMMARIES / "x.md", "old line\n")
        _write(wiki_root / WikiSubdir.DRAFTS / "x.md", "new line\n")
        diff = diff_draft("x", wiki_root, MagicMock())
        assert "-old line" in diff
        assert "+new line" in diff

    def test_diff_against_no_published_shows_all_new(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.DRAFTS / "x.md", "new body\n")
        diff = diff_draft("x", wiki_root, MagicMock())
        assert "+new body" in diff
        assert "(new draft)" in diff


class TestMarkerReadersAgree:
    """Every reader of a marker line must reach the same verdict about it."""

    def test_a_first_line_quoting_a_marker_is_content(self):
        """Under an unanchored search this classifies as PENDING-PARSE, and
        accepting it deletes the draft without publishing anything."""
        from lilbee.wiki.drafts import _classify_and_strip_markers

        text = (
            "Wrote <!-- PENDING: batch parse failed for source s.txt --> then retried.\n"
            "\nReal reviewed content.\n"
        )
        kind, _drift, body = _classify_and_strip_markers(text)
        assert kind is None
        assert "Wrote <!--" in body

    def test_a_collision_marker_naming_an_odd_filename_keeps_its_origin(self):
        """The source name is interpolated raw and > is legal in a filename, so
        a reader that stops at the first > loses the origin field and the page
        accepts into summaries/ instead of its own type."""
        from lilbee.wiki.drafts import _parse_origin_subdir

        marker = (
            "<!-- PENDING: concept slug collision with source drafts/brakes.md, "
            "content from q3>q2.pdf held for review; origin: concepts -->"
        )
        assert _parse_origin_subdir(marker) == WikiSubdir.CONCEPTS

    def test_a_filename_containing_origin_does_not_hijack_the_field(self):
        """Source names are interpolated ahead of the real origin field, so the
        last one on the line has to win."""
        from lilbee.wiki.drafts import _parse_origin_subdir

        marker = (
            "<!-- PENDING: concept slug collision with source drafts/brakes.md, "
            "content from Origin: Species.pdf held for review; origin: concepts -->"
        )
        assert _parse_origin_subdir(marker) == WikiSubdir.CONCEPTS


class TestAcceptDraft:
    def test_accepts_into_published_subdir_when_match_exists(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.CONCEPTS / "brakes.md", "old\n")
        _write(wiki_root / WikiSubdir.DRAFTS / "brakes.md", _draft_content("new brakes body"))
        store = MagicMock()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=3) as idx:
            result = accept_draft("brakes", wiki_root, store)
        assert isinstance(result, AcceptResult)
        assert result.slug == "brakes"
        assert WikiSubdir.CONCEPTS in result.moved_to.parts
        assert result.reindexed_chunks == 3
        idx.assert_called_once()
        # Draft file gone, published content replaced.
        assert not (wiki_root / WikiSubdir.DRAFTS / "brakes.md").exists()
        assert "new brakes body" in (wiki_root / WikiSubdir.CONCEPTS / "brakes.md").read_text()

    def test_an_accepted_draft_is_linked_into_the_wiki(self, tmp_path: Path) -> None:
        """An accepted draft is a published page. Without the link pass it
        arrived with no ``[[links]]`` and sat alone in the graph."""
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.ENTITIES / "mars.md", "Mars is the fourth planet.\n")
        _write(
            wiki_root / WikiSubdir.ENTITIES / "olympus-mons.md",
            "old body mentioning nothing\n",
        )
        _write(
            wiki_root / WikiSubdir.DRAFTS / "olympus-mons.md",
            _draft_content("Olympus Mons is a volcano on mars."),
        )
        store = MagicMock()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            accept_draft("olympus-mons", wiki_root, store)

        published = (wiki_root / WikiSubdir.ENTITIES / "olympus-mons.md").read_text(
            encoding="utf-8"
        )
        assert "[[mars]]" in published, "the accepted page reached the wiki with no links"

    def test_accepts_into_summaries_when_no_published_counterpart(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.DRAFTS / "fresh.md", _draft_content("fresh body"))
        store = MagicMock()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            result = accept_draft("fresh", wiki_root, store)
        assert WikiSubdir.SUMMARIES in result.moved_to.parts
        assert (wiki_root / WikiSubdir.SUMMARIES / "fresh.md").is_file()

    @pytest.mark.parametrize("body", ["", "#", "---"], ids=["empty", "heading", "rule"])
    def test_unindexable_draft_leaves_the_published_page_intact(
        self, tmp_path: Path, body: str
    ) -> None:
        """A body can be non-empty and still chunk to nothing, so the guard
        tests what the indexer chunks rather than whether text is present. It
        runs before the write: the old order overwrote the published page and
        then reported an index failure whose suggested retry repeated the
        destruction and could never succeed."""
        from lilbee.wiki.drafts import BodylessDraftError

        wiki_root = tmp_path / "wiki"
        published = wiki_root / WikiSubdir.CONCEPTS / "brakes.md"
        _write(published, _draft_content("the published prose"))
        _write(wiki_root / WikiSubdir.DRAFTS / "brakes.md", _draft_content(body))
        store = MagicMock()

        with pytest.raises(BodylessDraftError, match="nothing to index"):
            accept_draft("brakes", wiki_root, store)

        assert "the published prose" in published.read_text()
        store.replace_citations_for_wiki.assert_not_called()

    def test_accept_chunks_the_body_once(self, tmp_path: Path) -> None:
        """The guard and the indexer share one definition of indexable, but the
        body must be chunked once: with semantic chunking on, the second pass
        re-embeds every sentence of the page while holding the build lock."""
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.CONCEPTS / "brakes.md", _draft_content("old prose"))
        _write(wiki_root / WikiSubdir.DRAFTS / "brakes.md", _draft_content("new brakes prose"))
        store = MagicMock()
        store.replace_chunks.return_value = 1

        with (
            patch("lilbee.wiki.page.chunk_text", return_value=["new brakes prose"]) as chunker,
            patch("lilbee.wiki.page.get_services") as services,
        ):
            services.return_value.embedder.embed_batch.return_value = [[0.1, 0.2]]
            accept_draft("brakes", wiki_root, store)

        assert chunker.call_count == 1

    def test_quality_gate_draft_accepts_into_its_own_page_type(self, tmp_path: Path) -> None:
        """A first-build concept held only by the faithfulness gate has no
        published counterpart, so without an origin marker of its own it would
        land in summaries/, invisible to concept reuse and to the next build's
        drift check, which then publishes a second copy."""
        from lilbee.wiki.page import _write_draft_page

        wiki_root = tmp_path / "wiki"
        drafts_dir = wiki_root / WikiSubdir.DRAFTS
        drafts_dir.mkdir(parents=True)
        _write_draft_page(
            draft_path=drafts_dir / "torque.md",
            drafts_dir=drafts_dir,
            slug="torque",
            full_content=_draft_content("torque body"),
            source_names=["manual.pdf"],
            page_type=WikiSubdir.CONCEPTS,
            source_ids={},
            live_ids=None,
        )
        store = MagicMock()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            result = accept_draft("torque", wiki_root, store)
        assert WikiSubdir.CONCEPTS in result.moved_to.parts
        published = (wiki_root / WikiSubdir.CONCEPTS / "torque.md").read_text()
        assert "origin:" not in published

    def test_accepts_into_origin_subdir_when_no_published_counterpart(self, tmp_path: Path) -> None:
        # A concept page whose published counterpart was deleted drifts to a draft;
        # accepting it must restore it under concepts/, not misfile it to summaries/.
        wiki_root = tmp_path / "wiki"
        _write(
            wiki_root / WikiSubdir.DRAFTS / "torque.md",
            _draft_content("torque body", drift_pct=50, origin=WikiSubdir.CONCEPTS),
        )
        store = MagicMock()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            result = accept_draft("torque", wiki_root, store)
        assert WikiSubdir.CONCEPTS in result.moved_to.parts
        assert (wiki_root / WikiSubdir.CONCEPTS / "torque.md").is_file()
        assert not (wiki_root / WikiSubdir.SUMMARIES / "torque.md").exists()

    def test_origin_marker_outside_content_subdirs_falls_back_to_summaries(
        self, tmp_path: Path
    ) -> None:
        # A marker naming a non-content subdir (drafts/archive) or an unknown value
        # must not route there; the summaries fallback still applies.
        wiki_root = tmp_path / "wiki"
        _write(
            wiki_root / WikiSubdir.DRAFTS / "bogus.md",
            _draft_content("body", drift_pct=50, origin=WikiSubdir.ARCHIVE),
        )
        store = MagicMock()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            result = accept_draft("bogus", wiki_root, store)
        assert WikiSubdir.SUMMARIES in result.moved_to.parts

    def test_strips_drift_marker_from_accepted_content(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.SUMMARIES / "x.md", "old\n")
        _write(wiki_root / WikiSubdir.DRAFTS / "x.md", _draft_content(drift_pct=40))
        store = MagicMock()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            accept_draft("x", wiki_root, store)
        accepted = (wiki_root / WikiSubdir.SUMMARIES / "x.md").read_text()
        assert "DRIFT" not in accepted

    def test_raises_when_draft_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            accept_draft("missing", tmp_path / "wiki", MagicMock())

    def test_refreshes_the_wiki_index(self) -> None:
        """Accept is a tree mutation like build and prune, so index.md must list
        the page it just published."""
        wiki_root = cfg.data_root / cfg.wiki_dir
        _write(wiki_root / WikiSubdir.DRAFTS / "brakes.md", _draft_content("# Brakes\n\nbody"))
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            accept_draft("brakes", wiki_root, MagicMock())
        assert "summaries/brakes.md" in (wiki_root / "index.md").read_text()

    def test_collision_accept_returns_rename_result(self, tmp_path: Path) -> None:
        """End-to-end: a PENDING-COLLISION draft under the hashed slug
        lands at the de-hashed base slug, and the AcceptResult surfaces
        both so HTTP clients can follow the rename."""
        wiki_root = tmp_path / "wiki"
        collision_slug = "brakes-collision-a1b2c3d4"
        collision_marker = (
            f"<!-- {PENDING_MARKER_KEYWORD_COLLISION} with source first.md, "
            "content from second.md held for review -->\n\n"
        )
        _write(
            wiki_root / WikiSubdir.DRAFTS / f"{collision_slug}.md",
            collision_marker + _draft_content("brake system body"),
        )
        store = MagicMock()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=2):
            result = accept_draft(collision_slug, wiki_root, store)
        assert result.requested_slug == collision_slug
        assert result.slug == "brakes"
        assert result.moved_to.name == "brakes.md"
        # Collision marker stripped from the landed content.
        landed = result.moved_to.read_text(encoding="utf-8")
        assert PENDING_MARKER_KEYWORD_COLLISION not in landed
        # Draft file gone.
        assert not (wiki_root / WikiSubdir.DRAFTS / f"{collision_slug}.md").exists()


_EXCERPT = "Henry Ford founded Ford Motor."


def _cited_draft(source: str = "a.md") -> str:
    return (
        "---\n"
        f'sources: ["{source}"]\n'
        "faithfulness_score: 0.9\n"
        "---\n\n"
        "# Brakes\n\n"
        f"> {_EXCERPT}[^src1]\n\n"
        "---\n"
        "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
        f'[^src1]: {source}, excerpt: "{_EXCERPT}"\n'
    )


def _two_cited_draft(source: str = "a.md") -> str:
    """A draft citing one excerpt the source still holds and one it never did."""
    return (
        "---\n"
        f'sources: ["{source}"]\n'
        "faithfulness_score: 0.9\n"
        "---\n\n"
        "# Brakes\n\n"
        f"> {_EXCERPT}[^src1]\n\n"
        "> Ford built a monorail.[^src2]\n\n"
        "---\n"
        "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
        f'[^src1]: {source}, excerpt: "{_EXCERPT}"\n'
        f'[^src2]: {source}, excerpt: "Ford built a monorail."\n'
    )


def _chunk(text: str, source: str = "a.md") -> SearchChunk:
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


def _store_with_chunk(source: str = "a.md") -> MagicMock:
    chunk = _chunk(_EXCERPT, source)
    store = MagicMock()
    store.get_chunks_by_source.side_effect = lambda name, source_type: (
        [chunk] if name == source and source_type == SourceType.DOCUMENT else []
    )
    return store


class TestAcceptRegistersCitations:
    """Drafts carry no store state, so accept is where provenance lands."""

    def test_rows_are_written_under_the_published_wiki_source(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.CONCEPTS / "brakes.md", "old\n")
        _write(wiki_root / WikiSubdir.DRAFTS / "brakes.md", _cited_draft())
        store = _store_with_chunk()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            accept_draft("brakes", wiki_root, store, cfg)
        wiki_source, records = store.replace_citations_for_wiki.call_args.args
        assert wiki_source == f"{wiki_root.name}/{WikiSubdir.CONCEPTS}/brakes.md"
        assert [rec["citation_key"] for rec in records] == ["src1"]
        assert records[0]["wiki_source"] == wiki_source
        assert records[0]["source_filename"] == "a.md"
        assert records[0]["excerpt"] == _EXCERPT

    def test_a_source_without_chunks_keeps_its_records(self, tmp_path: Path) -> None:
        """Matches lint: no extracted text means verified at build, not unverifiable."""
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.DRAFTS / "brakes.md", _cited_draft())
        store = MagicMock()
        store.get_chunks_by_source.return_value = []
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            accept_draft("brakes", wiki_root, store, cfg)
        _wiki_source, records = store.replace_citations_for_wiki.call_args.args
        assert [rec["citation_key"] for rec in records] == ["src1"]

    def test_refuses_when_every_excerpt_is_gone_from_present_chunks(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        draft = wiki_root / WikiSubdir.DRAFTS / "brakes.md"
        _write(draft, _cited_draft())
        store = _store_with_chunk()
        store.get_chunks_by_source.side_effect = lambda name, source_type: [
            _chunk("Nothing this page quotes.", name)
        ]
        with pytest.raises(UnverifiedDraftError, match="no citation whose excerpt"):
            accept_draft("brakes", wiki_root, store, cfg)
        assert draft.is_file()
        assert not (wiki_root / WikiSubdir.SUMMARIES / "brakes.md").exists()
        store.replace_citations_for_wiki.assert_not_called()

    def test_a_dropped_citation_is_scrubbed_from_the_published_body(self, tmp_path: Path) -> None:
        """A surviving citation publishes; the dropped one leaves no bare marker."""
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.DRAFTS / "brakes.md", _two_cited_draft())
        store = _store_with_chunk()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            result = accept_draft("brakes", wiki_root, store, cfg)
        published = result.moved_to.read_text(encoding="utf-8")
        assert "[^src2]" not in published
        assert "[^src1]" in published
        _wiki_source, records = store.replace_citations_for_wiki.call_args.args
        assert [rec["citation_key"] for rec in records] == ["src1"]

    @pytest.mark.parametrize(
        "frontmatter",
        ["---\nfaithfulness_score: 0.9\n---\n", "---\nsources: a.md\n---\n"],
        ids=["absent", "not-a-list"],
    )
    def test_a_draft_naming_no_sources_stores_no_rows(
        self, tmp_path: Path, frontmatter: str
    ) -> None:
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.DRAFTS / "brakes.md", f"{frontmatter}\n# Brakes\n\nbody\n")
        store = MagicMock()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            accept_draft("brakes", wiki_root, store, cfg)
        _wiki_source, records = store.replace_citations_for_wiki.call_args.args
        assert records == []
        store.get_chunks_by_source.assert_not_called()


class TestAcceptUnderNestedWikiDir:
    """``wiki_dir`` may be nested (``notes/wiki``); wiki_source must carry it."""

    def test_rows_and_chunks_land_under_the_configured_wiki_dir(self, tmp_path: Path) -> None:
        config = cfg.model_copy(update={"data_root": tmp_path, "wiki_dir": "notes/wiki"})
        wiki_root = config.data_root / config.wiki_dir
        _write(wiki_root / WikiSubdir.CONCEPTS / "brakes.md", "old\n")
        _write(wiki_root / WikiSubdir.DRAFTS / "brakes.md", _cited_draft())
        store = _store_with_chunk()
        store.replace_chunks.return_value = 2

        with patch("lilbee.wiki.page.get_services") as services:
            services.return_value.embedder.embed_batch.side_effect = lambda texts: [
                [0.1] * config.embedding_dim for _ in texts
            ]
            result = accept_draft("brakes", wiki_root, store, config)

        expected = f"notes/wiki/{WikiSubdir.CONCEPTS}/brakes.md"
        wiki_source, _records = store.replace_citations_for_wiki.call_args.args
        assert wiki_source == expected
        assert result.reindexed_chunks > 0

    def test_a_following_prune_keeps_the_rows_accept_wrote(self, tmp_path: Path) -> None:
        config = cfg.model_copy(update={"data_root": tmp_path, "wiki_dir": "notes/wiki"})
        wiki_root = config.data_root / config.wiki_dir
        _write(wiki_root / WikiSubdir.CONCEPTS / "brakes.md", "old\n")
        _write(wiki_root / WikiSubdir.DRAFTS / "brakes.md", _cited_draft())
        store = _store_with_chunk()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            accept_draft("brakes", wiki_root, store, config)
        wiki_source, _records = store.replace_citations_for_wiki.call_args.args

        store.wiki_chunk_sources.return_value = {wiki_source}
        store.wiki_citation_sources.return_value = {wiki_source}
        store.get_citations_for_wiki.return_value = []
        report = prune_wiki(store, config)

        assert report.reconciled_count == 0
        store.delete_citations_for_wiki.assert_not_called()


class TestAcceptRefusesStaleDrafts:
    """A draft the wiki has already outrun must not clobber the newer page."""

    def test_a_retry_after_a_failed_index_completes(self, tmp_path: Path) -> None:
        """The first attempt writes the published file, so its mtime outruns the
        draft; the documented retry has to get past the staleness gate."""
        wiki_root = tmp_path / "wiki"
        draft = wiki_root / WikiSubdir.DRAFTS / "brakes.md"
        published = wiki_root / WikiSubdir.CONCEPTS / "brakes.md"
        _write(published, "old\n")
        _write(draft, _cited_draft())
        store = _store_with_chunk()

        boom = MagicMock(side_effect=RuntimeError("indexer down"))
        with patch("lilbee.wiki.drafts.index_wiki_page", boom), pytest.raises(RuntimeError):
            accept_draft("brakes", wiki_root, store, cfg)
        assert draft.is_file()
        _make_newer(published, draft)

        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=2):
            result = accept_draft("brakes", wiki_root, store, cfg)
        assert result.reindexed_chunks == 2
        assert not draft.exists()

    def test_refuses_when_the_published_page_is_newer(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        draft = wiki_root / WikiSubdir.DRAFTS / "brakes.md"
        published = wiki_root / WikiSubdir.CONCEPTS / "brakes.md"
        _write(draft, _draft_content("old proposal"))
        _write(published, "regenerated body\n")
        _make_newer(published, draft)
        store = MagicMock()
        with pytest.raises(StaleDraftError, match="older than the published page"):
            accept_draft("brakes", wiki_root, store, cfg)
        assert draft.is_file()
        assert published.read_text() == "regenerated body\n"
        store.replace_citations_for_wiki.assert_not_called()


class TestRejectDraft:
    def test_deletes_draft_file(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        draft_path = wiki_root / WikiSubdir.DRAFTS / "x.md"
        _write(draft_path, _draft_content())
        reject_draft("x", wiki_root)
        assert not draft_path.exists()

    def test_does_not_touch_published_or_store(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.SUMMARIES / "x.md", "published\n")
        _write(wiki_root / WikiSubdir.DRAFTS / "x.md", _draft_content())
        reject_draft("x", wiki_root)
        assert (wiki_root / WikiSubdir.SUMMARIES / "x.md").read_text() == "published\n"

    def test_raises_when_draft_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            reject_draft("missing", tmp_path / "wiki")


class TestDraftInfoDefaults:
    """Edge cases on :class:`DraftInfo` surfaced via direct construction."""

    def test_published_exists_is_false_for_none_path(self) -> None:
        d = DraftInfo(
            slug="x",
            path=Path("/tmp/x.md"),
            drift_ratio=None,
            faithfulness_score=None,
            bad_title=False,
            published_path=None,
            mtime=0.0,
        )
        assert d.published_exists is False


class TestAcceptResultToDict:
    """``AcceptResult.to_dict`` is the JSON shape returned over HTTP/MCP/CLI."""

    def test_to_dict_serialises_all_fields(self) -> None:
        result = AcceptResult(
            slug="cv-manual",
            requested_slug="cv-manual",
            moved_to=Path("/wiki/summaries/cv-manual.md"),
            reindexed_chunks=7,
        )
        assert result.to_dict() == {
            "slug": "cv-manual",
            "requested_slug": "cv-manual",
            "moved_to": "/wiki/summaries/cv-manual.md",
            "reindexed_chunks": 7,
        }

    def test_to_dict_reports_rename_on_collision_accept(self) -> None:
        """Collision drafts are published under a different slug than
        the one the caller requested; both are surfaced so HTTP clients
        can follow the rename."""
        result = AcceptResult(
            slug="brakes",
            requested_slug="brakes-collision-a1b2c3d4",
            moved_to=Path("/wiki/concepts/brakes.md"),
            reindexed_chunks=4,
        )
        payload = result.to_dict()
        assert payload["requested_slug"] == "brakes-collision-a1b2c3d4"
        assert payload["slug"] == "brakes"


class TestAcceptCrashSafety:
    """Review-driven: the draft file survives a re-index failure so
    accept is idempotent and no content is lost."""

    def test_reindex_failure_keeps_draft_on_disk(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.SUMMARIES / "x.md", "old\n")
        _write(wiki_root / WikiSubdir.DRAFTS / "x.md", _draft_content("new"))

        boom = MagicMock(side_effect=RuntimeError("indexer down"))
        with patch("lilbee.wiki.drafts.index_wiki_page", boom), pytest.raises(RuntimeError):
            accept_draft("x", wiki_root, MagicMock())

        # Published page was updated (first write), but the draft
        # survives so the user can re-run accept once the indexer is back.
        assert (wiki_root / WikiSubdir.DRAFTS / "x.md").is_file()


class TestAcceptAbortsBeforeConsumingTheDraft:
    """A failed store step must leave the draft on disk, not report success over it."""

    def test_a_failed_citation_replace_keeps_the_draft(self, tmp_path: Path) -> None:
        """The store propagates a failed delete, so accept never reaches the unlink."""
        wiki_root = tmp_path / "wiki"
        draft = wiki_root / WikiSubdir.DRAFTS / "brakes.md"
        _write(wiki_root / WikiSubdir.CONCEPTS / "brakes.md", "old\n")
        _write(draft, _cited_draft())
        store = _store_with_chunk()
        store.replace_citations_for_wiki.side_effect = RuntimeError("delete failed")

        with pytest.raises(RuntimeError, match="delete failed"):
            accept_draft("brakes", wiki_root, store, cfg)
        assert draft.is_file()

    def test_a_store_write_that_landed_no_rows_keeps_the_draft(self, tmp_path: Path) -> None:
        """Guards the store write, not the draft's content: the accept-time guard
        already refused every body that chunks to nothing, so this mocks the
        indexer rather than exercising a reachable production path."""
        wiki_root = tmp_path / "wiki"
        draft = wiki_root / WikiSubdir.DRAFTS / "brakes.md"
        _write(wiki_root / WikiSubdir.CONCEPTS / "brakes.md", "old\n")
        _write(draft, _cited_draft())
        store = _store_with_chunk()

        with (
            patch("lilbee.wiki.drafts.index_wiki_page", return_value=0),
            pytest.raises(UnindexedDraftError, match="no searchable chunks"),
        ):
            accept_draft("brakes", wiki_root, store, cfg)
        assert draft.is_file()


class TestUnpairedCollisionAccept:
    """A collision draft carries its origin, so accepting it restores its page type."""

    def test_accepts_into_the_origin_subdir_from_the_marker(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        path = divert_concept_collision(
            slug="brakes",
            source="b.md",
            source_names=["b.md"],
            first_source="a.md",
            content=_cited_draft(),
            drafts_dir=wiki_root / WikiSubdir.DRAFTS,
            origin_subdir=WikiSubdir.CONCEPTS,
            source_ids={},
        )
        store = _store_with_chunk()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            result = accept_draft(path.stem, wiki_root, store, cfg)
        assert result.moved_to == wiki_root / WikiSubdir.CONCEPTS / "brakes.md"
        assert not (wiki_root / WikiSubdir.SUMMARIES / "brakes.md").exists()


class TestListDraftsWithOnlyDriftMarker:
    """Drift marker parses even when frontmatter is missing."""

    def test_drift_marker_without_frontmatter(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(
            wiki_root / WikiSubdir.DRAFTS / "x.md",
            "<!-- DRIFT: 15% content changed - flagged for human review -->\n\nbody\n",
        )
        [d] = list_drafts(wiki_root)
        assert d.drift_ratio == pytest.approx(0.15)
        assert d.faithfulness_score is None
        assert d.bad_title is False


class TestPendingKindDetection:
    """Batched-generation markers surface via ``pending_kind``."""

    def test_pending_parse_marker_surfaces_kind(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(
            wiki_root / WikiSubdir.DRAFTS / "henry-ford.md",
            f"<!-- {PENDING_MARKER_KEYWORD_PARSE} for source s.txt, "
            "entity/concept Henry Ford - retry -->\n",
        )
        [d] = list_drafts(wiki_root)
        assert d.pending_kind == PendingKind.PARSE
        assert d.drift_ratio is None

    def test_a_marker_quoted_in_the_body_does_not_classify_the_draft(self, tmp_path: Path) -> None:
        """Markers are written as the first line. A drift draft that quotes one
        further down would otherwise accept as a marker and be deleted unpublished."""
        wiki_root = tmp_path / "wiki"
        _write(
            wiki_root / WikiSubdir.DRAFTS / "x.md",
            "<!-- DRIFT: 20% content changed - flagged for human review -->\n\n"
            f"The build wrote <!-- {PENDING_MARKER_KEYWORD_PARSE} for source s.txt -->\n",
        )
        [d] = list_drafts(wiki_root)
        assert d.pending_kind is None
        assert d.drift_ratio == pytest.approx(0.20)

    def test_pending_collision_marker_surfaces_kind(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(
            wiki_root / WikiSubdir.DRAFTS / "brakes-collision-deadbeef.md",
            f"<!-- {PENDING_MARKER_KEYWORD_COLLISION} with source s1.txt, "
            "content from s2.txt held for review -->\n\nbody\n",
        )
        [d] = list_drafts(wiki_root)
        assert d.pending_kind == PendingKind.COLLISION
        assert d.drift_ratio is None


def _stacked_drift_collision_draft(wiki_root: Path) -> str:
    """Write a drift draft whose target already holds another source's proposal.

    The collision branch stacks the PENDING marker above the drift note, so the
    draft carries two leading marker lines. Returns the resulting draft slug.
    """
    drafts_dir = wiki_root / WikiSubdir.DRAFTS
    _write(drafts_dir / "brakes.md", _cited_draft("other.md"))
    path = divert_to_drafts(
        _cited_draft(),
        drafts_dir,
        "brakes",
        0.4,
        "diff text",
        WikiSubdir.CONCEPTS,
        ["a.md"],
        source_ids={},
        live_ids=None,
    )
    return path.stem


class TestDriftCollisionDraftsWithStackedMarkers:
    """A drift that also collides carries a PENDING marker and a DRIFT marker."""

    def test_listing_reports_both_the_kind_and_the_drift_ratio(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        slug = _stacked_drift_collision_draft(wiki_root)
        [draft] = [d for d in list_drafts(wiki_root) if d.slug == slug]
        assert draft.pending_kind == PendingKind.COLLISION
        assert draft.drift_ratio == pytest.approx(0.4)
        assert draft.faithfulness_score == pytest.approx(0.9)

    def test_accept_publishes_it_with_its_frontmatter_honored(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        slug = _stacked_drift_collision_draft(wiki_root)
        store = _store_with_chunk()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            result = accept_draft(slug, wiki_root, store, cfg)
        # Origin subdir rides the drift marker, so the accept lands in concepts/.
        assert result.moved_to == wiki_root / WikiSubdir.CONCEPTS / "brakes.md"
        published = result.moved_to.read_text(encoding="utf-8")
        assert published.startswith("---")
        assert "[^src1]" in published
        _wiki_source, records = store.replace_citations_for_wiki.call_args.args
        assert [rec["citation_key"] for rec in records] == ["src1"]


_QUOTED_DRIFT_MARKER = (
    "<!-- DRIFT: 42% content changed; origin: concepts - flagged for human review -->"
)
_QUOTED_MARKERS = [
    _QUOTED_DRIFT_MARKER,
    f"<!-- {PENDING_MARKER_KEYWORD_PARSE} for source s.txt -->",
    f"<!-- {PENDING_MARKER_KEYWORD_COLLISION} with source s1.txt -->",
]


def _quoting_body(marker: str) -> str:
    return f"The page under review quotes {marker} verbatim.\n"


class TestMarkersQuotedInADraftBody:
    """A marker is the leading line only; one quoted in the body is content.

    A wiki page that documents the wiki's own markers is the realistic case.
    """

    def test_a_quoted_drift_marker_reports_no_ratio_and_no_kind(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(
            wiki_root / WikiSubdir.DRAFTS / "x.md",
            _draft_content(_quoting_body(_QUOTED_DRIFT_MARKER)),
        )
        [d] = list_drafts(wiki_root)
        assert (d.drift_ratio, d.pending_kind) == (None, None)

    @pytest.mark.parametrize("marker", _QUOTED_MARKERS)
    def test_a_quoted_marker_survives_the_accept(self, tmp_path: Path, marker: str) -> None:
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.DRAFTS / "x.md", _draft_content(_quoting_body(marker)))
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            result = accept_draft("x", wiki_root, MagicMock())
        assert marker in result.moved_to.read_text(encoding="utf-8")

    def test_a_quoted_origin_does_not_route_the_accept(self, tmp_path: Path) -> None:
        """Origin is read off the leading marker, so the summaries fallback holds."""
        wiki_root = tmp_path / "wiki"
        _write(
            wiki_root / WikiSubdir.DRAFTS / "x.md",
            _draft_content(_quoting_body(_QUOTED_DRIFT_MARKER)),
        )
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=1):
            result = accept_draft("x", wiki_root, MagicMock())
        assert WikiSubdir.SUMMARIES in result.moved_to.parts


class TestBaseSlugForCollision:
    """Collision suffix stripping so accept lands on the winning slug."""

    def test_strips_collision_hash(self) -> None:
        assert _base_slug_for_collision("brakes-collision-deadbeef") == "brakes"

    def test_leaves_non_collision_slugs_untouched(self) -> None:
        assert _base_slug_for_collision("brakes") == "brakes"

    def test_only_strips_trailing_suffix(self) -> None:
        # Slug with "collision" in the middle should NOT be stripped;
        # only the trailing ``-collision-<8hex>`` pattern is recognized.
        assert _base_slug_for_collision("collision-course-12345678") == "collision-course-12345678"


class TestAcceptPendingParse:
    """Accepting a PENDING-PARSE marker deletes the marker and reports zero chunks."""

    def test_accept_pending_parse_deletes_marker_and_returns_zero(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        marker = wiki_root / WikiSubdir.DRAFTS / "henry-ford.md"
        _write(
            marker,
            f"<!-- {PENDING_MARKER_KEYWORD_PARSE} for source s.txt, "
            "entity/concept Henry Ford - retry -->\n",
        )
        store = MagicMock()
        # No call to index_wiki_page should occur on a PENDING-PARSE
        # accept; patching to blow up if called would make the failure
        # mode obvious.
        with patch("lilbee.wiki.drafts.index_wiki_page") as idx:
            result = accept_draft("henry-ford", wiki_root, store)
        assert isinstance(result, AcceptResult)
        assert result.slug == "henry-ford"
        assert result.reindexed_chunks == 0
        assert result.moved_to == marker
        assert not marker.exists()
        idx.assert_not_called()

    def test_accept_pending_collision_lands_on_base_slug(self, tmp_path: Path) -> None:
        """Collision draft accepts overwrite the winning page."""
        wiki_root = tmp_path / "wiki"
        # Winning source already wrote the concept page.
        _write(wiki_root / WikiSubdir.CONCEPTS / "brakes.md", "winning body\n")
        # Losing source's collision marker.
        draft = wiki_root / WikiSubdir.DRAFTS / "brakes-collision-deadbeef.md"
        _write(
            draft,
            f"<!-- {PENDING_MARKER_KEYWORD_COLLISION} with source s1.txt, "
            "content from s2.txt held for review -->\n\n"
            "---\nfaithfulness_score: 0.9\n---\n\n"
            "# Brakes\n\nlosing body that won curation\n",
        )
        store = MagicMock()
        with patch("lilbee.wiki.drafts.index_wiki_page", return_value=2):
            result = accept_draft("brakes-collision-deadbeef", wiki_root, store)
        # The accepted slug collapses to the winning base slug.
        assert result.slug == "brakes"
        assert WikiSubdir.CONCEPTS in result.moved_to.parts
        # Published page was overwritten with the collision draft's body.
        body = (wiki_root / WikiSubdir.CONCEPTS / "brakes.md").read_text()
        assert "losing body that won curation" in body
        assert "PENDING" not in body
        assert not draft.exists()


class TestPathTraversalRejected:
    """A crafted slug must not let draft routes touch files outside the wiki tree."""

    def test_diff_draft_rejects_traversal_slug(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        secret = tmp_path / "secret.md"
        _write(secret, "TOP SECRET")
        with pytest.raises(ValueError, match="escapes"):
            diff_draft("../../secret", wiki_root, MagicMock())
        assert secret.read_text() == "TOP SECRET"

    def test_reject_draft_rejects_traversal_slug(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        victim = tmp_path / "victim.md"
        _write(victim, "do not delete")
        with pytest.raises(ValueError, match="escapes"):
            reject_draft("../../victim", wiki_root)
        assert victim.exists()

    def test_accept_draft_rejects_traversal_slug(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        victim = tmp_path / "victim.md"
        _write(victim, "original")
        with pytest.raises(ValueError, match="escapes"):
            accept_draft("../../victim", wiki_root, MagicMock())
        assert victim.read_text() == "original"

    def test_legitimate_nested_slug_still_resolves(self, tmp_path: Path) -> None:
        wiki_root = tmp_path / "wiki"
        _write(wiki_root / WikiSubdir.DRAFTS / "src" / "page.md", _draft_content("hi"))
        # No traversal: diff against an absent published page returns the draft body.
        out = diff_draft("src/page", wiki_root, MagicMock())
        assert "hi" in out


def _base_draft(wiki_root: Path, sources: list[str]) -> Path:
    """A draft as lilbee wrote it before drafts named ids: paths only."""
    from lilbee.wiki.page import assemble_content, build_frontmatter

    content = assemble_content(
        build_frontmatter(cfg, sources, 0.2),
        "# Roadmap\n\nThe roadmap.[^src1]\n",
        '[^src1]: a.md, excerpt: "a.md body"\n',
    )
    draft = wiki_root / WikiSubdir.DRAFTS / "roadmap.md"
    _write(draft, f"<!-- origin: concepts -->\n\n{content}")
    return draft


class TestADraftWrittenBeforeIds:
    """A draft laid after the library opened takes the id its keying gave each cited path."""

    @pytest.fixture()
    def library(self, tmp_path: Path):
        from tests.test_store import _path_keyed_library

        config = cfg.model_copy(update={"data_root": tmp_path, "lancedb_dir": tmp_path / "db"})
        store = _path_keyed_library(config)
        store.get_db()
        return config, store

    def test_it_is_accepted_under_the_path_its_source_moved_to(self, library) -> None:
        from lilbee.data.store import SourceMove

        config, store = library
        wiki_root = config.data_root / config.wiki_dir
        draft = _base_draft(wiki_root, ["a.md"])
        store.relocate_sources([SourceMove(("a.md",), "moved/a.md", None)])

        with (
            patch("lilbee.wiki.drafts.index_wiki_page", return_value=1),
            patch("lilbee.wiki.drafts.rewrite_links_across_wiki"),
        ):
            accepted = accept_draft("roadmap", wiki_root, store, config)

        published = accepted.moved_to.read_text(encoding="utf-8")
        assert '[^src1]: moved/a.md, excerpt: "a.md body"' in published
        assert 'sources: ["moved/a.md"]' in published
        rows = store.get_citations_for_source("moved/a.md")
        assert "wiki/concepts/roadmap.md" in [row["wiki_source"] for row in rows]
        assert not draft.exists()

    def test_a_cited_path_no_row_was_keyed_from_stays_as_written_and_is_logged(
        self, library, caplog: pytest.LogCaptureFixture
    ) -> None:
        from lilbee.wiki.persistence import recorded_source_ids

        config, store = library
        wiki_root = config.data_root / config.wiki_dir
        draft = _base_draft(wiki_root, ["a.md", "never.md"])
        stamp = draft.stat().st_mtime_ns

        with caplog.at_level("WARNING", logger="lilbee.wiki.drafts"):
            diff = diff_draft("roadmap", wiki_root, store)

        recorded = recorded_source_ids(draft.read_text(encoding="utf-8"))
        assert recorded == {"a.md": store.source_ids(["a.md"], SourceType.DOCUMENT)["a.md"]}
        assert "never.md" in caplog.text and "a.md," not in caplog.text
        assert '+sources: ["a.md", "never.md"]' in diff
        assert draft.stat().st_mtime_ns == stamp
        diff_draft("roadmap", wiki_root, store)
        assert caplog.text.count("never.md") == 1

    def test_a_draft_a_writer_replaced_meanwhile_keeps_the_newer_text(
        self, library, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config, store = library
        wiki_root = config.data_root / config.wiki_dir
        draft = _base_draft(wiki_root, ["a.md"])
        newer = draft.read_text(encoding="utf-8").replace("The roadmap.", "A newer roadmap.")
        keyed = store.keyed_source_ids

        def _a_build_writes_the_draft(paths):
            draft.write_text(newer, encoding="utf-8")
            return keyed(paths)

        monkeypatch.setattr(store, "keyed_source_ids", _a_build_writes_the_draft)

        diff_draft("roadmap", wiki_root, store)

        assert draft.read_text(encoding="utf-8") == newer


class TestSourceIdsField:
    def test_a_page_with_no_frontmatter_records_and_drops_nothing(self) -> None:
        from lilbee.data.store.draft_keying import with_source_ids
        from lilbee.wiki.persistence import recorded_source_ids, without_source_ids

        page = "# No frontmatter\n\nbody\n"

        assert with_source_ids(page, {"a.md": "1"}) == page
        assert without_source_ids(page) == page
        assert recorded_source_ids(page) is None

    def test_the_field_round_trips_and_a_hand_edited_value_reads_as_none(self) -> None:
        from lilbee.data.store.draft_keying import with_source_ids
        from lilbee.wiki.persistence import recorded_source_ids, without_source_ids

        page = _draft_content("body")
        recorded = with_source_ids(page, {"b.md": "2", 'a "q".md': "1"})

        assert recorded_source_ids(recorded) == {'a "q".md': "1", "b.md": "2"}
        assert without_source_ids(recorded) == page
        edited = page.replace("---\n\n", "source_ids: [1]\n---\n\n", 1)
        assert "source_ids: [1]" in edited
        assert recorded_source_ids(edited) is None
