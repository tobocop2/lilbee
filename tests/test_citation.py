"""Tests for wiki citation parsing, rendering, verification, and linting."""

import pytest

from lilbee.core.config import cfg
from lilbee.data.store import ChunkType, CitationRecord, SearchChunk
from lilbee.wiki.citations import (
    CitationStatus,
    ParsedCitation,
    _extract_excerpt,
    find_unmarked_claims,
    footnote_marker_keys,
    parse_wiki_citations,
    render_citation_block,
    scrub_unverified_markers,
    strip_citation_block,
    verify_citation,
    verify_citations,
    wiki_pages_in,
    wiki_sourced_count,
)
from tests.conftest import make_citation as _citation_record

SAMPLE_WIKI_PAGE = """\
---
generated_by: qwen3:8b
generated_at: 2026-04-04T12:00:00Z
sources: [documents/pep-695.txt, documents/mypy-tutorial.pdf]
faithfulness_score: 0.87
---
# Python Type System

> Python supports gradual typing through the `typing` module.[^src1]

This suggests a design philosophy where type safety is opt-in rather than
enforced, similar to TypeScript's approach to JavaScript.[*inference*]

> PEP 695 simplified generic syntax in Python 3.12.[^src2]

---
<!-- citations (auto-generated from _citations table -- do not edit) -->
[^src1]: python-docs/typing.md, lines 12-45
[^src2]: pep-695.txt, lines 1-30
"""


class TestParseWikiCitations:
    def test_extracts_citations_from_block(self):
        result = parse_wiki_citations(SAMPLE_WIKI_PAGE)
        assert len(result) == 2
        assert result[0] == ParsedCitation(
            citation_key="src1",
            source_ref="python-docs/typing.md, lines 12-45",
            line_number=18,
        )
        assert result[1] == ParsedCitation(
            citation_key="src2",
            source_ref="pep-695.txt, lines 1-30",
            line_number=19,
        )

    def test_a_key_defined_twice_parses_once(self):
        """A mid-body definition repeated in the trailing block is one citation,
        so accept cannot store duplicate rows for the same key."""
        md = (
            '[^src1]: doc.md, excerpt: "first"\n\nBody text.\n\n[^src1]: doc.md, excerpt: "first"\n'
        )
        result = parse_wiki_citations(md)
        assert [c.citation_key for c in result] == ["src1"]

    def test_a_mid_body_definition_parses_alongside_the_block(self):
        """The scan used to start at the block comment, so a definition the model
        left above it was never resolved and its claim lost its citation."""
        md = (
            'Claim one.[^src1]\n\n[^src1]: doc.md, excerpt: "quote one"\n\n'
            "More prose.[^src2]\n\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            '[^src2]: doc.md, excerpt: "quote two"\n'
        )
        result = parse_wiki_citations(md)
        assert [c.citation_key for c in result] == ["src1", "src2"]
        assert result[0].line_number == 3

    def test_a_definition_repeated_in_the_block_keeps_its_body_position(self):
        md = (
            'Claim one.[^src1]\n\n[^src1]: doc.md, excerpt: "quote one"\n\n'
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            '[^src1]: doc.md, excerpt: "quote one"\n'
        )
        [citation] = parse_wiki_citations(md)
        assert citation.line_number == 3

    def test_a_definition_inside_a_code_fence_is_an_example_not_a_citation(self):
        md = (
            "```markdown\n"
            '[^src1]: example.md, excerpt: "sample"\n'
            "```\n\n"
            '[^src2]: doc.md, excerpt: "quote"\n'
        )
        assert [c.citation_key for c in parse_wiki_citations(md)] == ["src2"]

    def test_returns_empty_for_no_citation_block(self):
        assert parse_wiki_citations("# Just a heading\n\nSome text.") == []

    def test_returns_empty_for_empty_string(self):
        assert parse_wiki_citations("") == []

    def test_handles_citation_block_without_footnotes(self):
        md = "---\n<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
        assert parse_wiki_citations(md) == []

    def test_ignores_inline_anchors_outside_block(self):
        md = (
            "Some text [^src1] here.\n\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: doc.md, lines 1-5\n"
        )
        result = parse_wiki_citations(md)
        assert len(result) == 1
        assert result[0].citation_key == "src1"


class TestRenderCitationBlock:
    def test_renders_with_lines(self):
        records = [
            _citation_record(
                wiki_source="wiki/summaries/typing.md",
                source_filename="python-docs/typing.md",
                source_hash="abc123",
                excerpt="some text",
                line_start=12,
                line_end=45,
            ),
        ]
        result = render_citation_block(records)
        assert '[^src1]: python-docs/typing.md, lines 12-45, excerpt: "some text"' in result
        assert "<!-- citations" in result
        assert result.startswith("---\n")

    def test_renders_with_pages(self):
        records = [
            _citation_record(
                wiki_source="wiki/summaries/manual.md",
                source_filename="mypy-manual.pdf",
                source_hash="def456",
                excerpt="some text",
                page_start=3,
                page_end=3,
            ),
        ]
        result = render_citation_block(records)
        assert '[^src1]: mypy-manual.pdf, page 3, excerpt: "some text"' in result

    def test_renders_page_range(self):
        records = [
            _citation_record(
                wiki_source="wiki/summaries/manual.md",
                source_filename="manual.pdf",
                excerpt="text",
                page_start=2,
                page_end=5,
            ),
        ]
        result = render_citation_block(records)
        assert '[^src1]: manual.pdf, pages 2-5, excerpt: "text"' in result

    def test_renders_filename_only_when_no_location(self):
        records = [
            _citation_record(
                wiki_source="wiki/summaries/notes.md",
                source_filename="notes.txt",
                excerpt="text",
            ),
        ]
        result = render_citation_block(records)
        assert '[^src1]: notes.txt, excerpt: "text"' in result

    def test_renders_multiple_citations(self):
        records = [
            _citation_record(
                source_filename="a.md",
                source_hash="h1",
                excerpt="t1",
                line_start=1,
                line_end=10,
            ),
            _citation_record(
                citation_key="src2",
                source_filename="b.pdf",
                source_hash="h2",
                excerpt="t2",
                page_start=5,
                page_end=5,
            ),
        ]
        result = render_citation_block(records)
        assert '[^src1]: a.md, lines 1-10, excerpt: "t1"' in result
        assert '[^src2]: b.pdf, page 5, excerpt: "t2"' in result

    def test_renders_empty_list(self):
        assert render_citation_block([]) == ""

    def test_renders_no_excerpt_when_empty(self):
        records = [
            _citation_record(
                source_filename="notes.txt",
                excerpt="",
            ),
        ]
        result = render_citation_block(records)
        assert "[^src1]: notes.txt\n" in result
        assert "excerpt" not in result

    def test_page_zero_treated_as_no_location(self):
        """page_start=0 should not produce a 'page 0' reference."""
        records = [
            _citation_record(
                source_filename="doc.txt",
                excerpt="text",
                page_start=0,
                page_end=0,
                line_start=0,
                line_end=0,
            ),
        ]
        result = render_citation_block(records)
        assert '[^src1]: doc.txt, excerpt: "text"' in result
        assert "page" not in result
        assert "lines" not in result


class TestExcerptRenderParseRoundTrip:
    """A rendered block must re-parse to the excerpt it was rendered from.

    Accepting a draft re-parses its rendered citation block, so anything render
    loses is lost from the stored citation with no signal.
    """

    @pytest.mark.parametrize(
        "excerpt",
        [
            "line one\nline two",
            "col one\tcol two",
            'he said "hello" once',
            "a path C:\\docs",
            "plain unremarkable text",
        ],
    )
    def test_excerpt_survives_render_then_parse(self, excerpt: str):
        block = render_citation_block([_citation_record(source_filename="doc.md", excerpt=excerpt)])
        parsed = parse_wiki_citations(block)
        assert len(parsed) == 1
        assert _extract_excerpt(parsed[0].source_ref) == excerpt

    def test_a_multiline_excerpt_stays_on_one_footnote_line(self):
        """A raw newline would split the definition and break the footnote grammar."""
        block = render_citation_block(
            [_citation_record(source_filename="doc.md", excerpt="line one\nline two")]
        )
        definitions = [line for line in block.splitlines() if line.startswith("[^src1]:")]
        assert len(definitions) == 1
        assert block.splitlines()[-1] == definitions[0]


class TestVerifyCitation:
    def test_valid_when_excerpt_found(self):
        rec = _citation_record(excerpt="gradual typing")
        assert verify_citation(rec, ["Python supports gradual typing."]) == CitationStatus.VALID

    def test_valid_when_excerpt_found_in_a_later_chunk(self):
        rec = _citation_record(excerpt="gradual typing")
        chunks = ["Unrelated opening.", "Python supports gradual typing."]
        assert verify_citation(rec, chunks) == CitationStatus.VALID

    def test_excerpt_missing_when_not_found(self):
        rec = _citation_record(excerpt="something completely different")
        status = verify_citation(rec, ["Python supports gradual typing."])
        assert status == CitationStatus.EXCERPT_MISSING

    def test_excerpt_missing_when_empty_excerpt(self):
        rec = _citation_record(excerpt="")
        assert verify_citation(rec, ["any text"]) == CitationStatus.EXCERPT_MISSING

    def test_excerpt_spanning_two_chunks_is_missing(self):
        """A quote stitched across a chunk boundary exists in no single chunk."""
        rec = _citation_record(excerpt="chunk one end start chunk two")
        chunks = ["chunk one end", "start chunk two"]
        assert verify_citation(rec, chunks) == CitationStatus.EXCERPT_MISSING

    def test_unverifiable_when_source_has_no_chunks(self):
        rec = _citation_record(excerpt="gradual typing")
        assert verify_citation(rec, []) == CitationStatus.UNVERIFIABLE

    def test_whitespace_normalized_for_matching(self):
        rec = _citation_record(excerpt="gradual\n  typing")
        assert verify_citation(rec, ["supports gradual typing here"]) == CitationStatus.VALID

    def test_case_sensitive_matching(self):
        # Verification is case-sensitive (xberg.verify_excerpt, adopted via bb-548):
        # a case mismatch fails, an exact-case (whitespace-normalized) match passes.
        rec = _citation_record(excerpt="Gradual Typing")
        assert verify_citation(rec, ["gradual typing module"]) == CitationStatus.EXCERPT_MISSING
        assert verify_citation(rec, ["uses Gradual Typing here"]) == CitationStatus.VALID


class TestFindUnmarkedClaims:
    def test_finds_unmarked_lines(self):
        md = (
            "# Heading\n\n"
            "> Cited fact.[^src1]\n\n"
            "Unmarked claim here.\n\n"
            "Inference statement.[*inference*]\n"
        )
        result = find_unmarked_claims(md)
        assert result == ["Unmarked claim here."]

    def test_no_unmarked_when_all_cited(self):
        md = (
            "# Heading\n\n"
            "> Cited fact.[^src1]\n\n"
            "Inference.[*inference*]\n\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: doc.md, lines 1-5\n"
        )
        assert find_unmarked_claims(md) == []

    def test_ignores_headings(self):
        md = "# This is a heading\n## Also a heading\nUnmarked claim.\n"
        result = find_unmarked_claims(md)
        assert result == ["Unmarked claim."]

    def test_ignores_blank_lines(self):
        md = "\n\n\nUnmarked.\n\n"
        result = find_unmarked_claims(md)
        assert result == ["Unmarked."]

    def test_ignores_citation_block(self):
        md = (
            "Unmarked body line.\n\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: doc.md, lines 1-5\n"
        )
        result = find_unmarked_claims(md)
        assert result == ["Unmarked body line."]

    def test_empty_markdown(self):
        assert find_unmarked_claims("") == []

    def test_multiline_unmarked_paragraph(self):
        md = "First unmarked line.\nSecond unmarked line.\n> Cited.[^src1]\n"
        result = find_unmarked_claims(md)
        assert "First unmarked line." in result
        assert "Second unmarked line." in result

    def test_strips_frontmatter(self):
        md = "---\ngenerated_by: qwen3:8b\n---\nUnmarked claim.\n> Cited.[^src1]\n"
        result = find_unmarked_claims(md)
        assert result == ["Unmarked claim."]

    def test_frontmatter_fields_not_flagged(self):
        md = (
            "---\n"
            "generated_by: qwen3:8b\n"
            "generated_at: 2026-04-04T12:00:00Z\n"
            "---\n"
            "> All cited.[^src1]\n"
        )
        assert find_unmarked_claims(md) == []

    def test_unclosed_frontmatter_treated_as_body(self):
        md = "---\nfield: value\nUnmarked claim.\n"
        result = find_unmarked_claims(md)
        assert "Unmarked claim." in result

    def test_separator_line_not_flagged(self):
        md = (
            "> Cited.[^src1]\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: doc.md, lines 1-5\n"
        )
        assert find_unmarked_claims(md) == []


class TestStripCitationBlock:
    def test_strips_citation_block(self):
        md = (
            "# Heading\n\n"
            "> Cited fact.[^src1]\n\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: doc.md, lines 1-5\n"
        )
        result = strip_citation_block(md)
        assert "# Heading" in result
        assert "> Cited fact.[^src1]" in result
        assert "<!-- citations" not in result
        assert "[^src1]: doc.md" not in result

    def test_no_citation_block_returns_unchanged(self):
        md = "# Heading\n\nSome text.\n"
        assert strip_citation_block(md) == md

    def test_empty_string(self):
        assert strip_citation_block("") == ""

    def test_strips_block_without_separator(self):
        md = (
            "# Heading\n\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            "[^src1]: doc.md, lines 1-5\n"
        )
        result = strip_citation_block(md)
        assert "# Heading" in result
        assert "<!-- citations" not in result

    def test_strips_footnotes_when_model_omits_the_comment(self):
        """parse_wiki_citations reads these definitions, so stripping must remove them."""
        md = (
            "# Heading\n\n"
            "> Cited fact.[^src1]\n\n"
            "---\n"
            "[^src1]: doc.md, lines 1-5\n"
            "[^src2]: doc.md, lines 6-9\n"
        )
        result = strip_citation_block(md)
        assert "> Cited fact.[^src1]" in result
        assert "[^src1]: doc.md" not in result
        assert "[^src2]: doc.md" not in result
        assert not result.rstrip().endswith("---")

    def test_keeps_trailing_blank_lines_when_there_are_no_footnotes(self):
        assert strip_citation_block("Some text.\n\n\n") == "Some text.\n\n\n"

    def test_body_footnote_definitions_are_kept(self):
        """Only the trailing run is a citation block; a definition mid-body stays."""
        md = "[^src1]: doc.md, lines 1-5\n\n# Heading\n\nBody text.\n"
        assert strip_citation_block(md) == md

    def test_strips_from_full_wiki_page(self):
        result = strip_citation_block(SAMPLE_WIKI_PAGE)
        assert "<!-- citations" not in result
        assert "[^src1]: python-docs/typing.md" not in result
        assert "Python Type System" in result
        assert "[^src1]" in result  # inline anchors preserved


class TestCitationStatusEnum:
    def test_values(self):
        assert CitationStatus.VALID.value == "valid"
        assert CitationStatus.EXCERPT_MISSING.value == "excerpt_missing"
        assert CitationStatus.UNVERIFIABLE.value == "unverifiable"


class TestParsedCitationDataclass:
    def test_frozen(self):
        pc = ParsedCitation(citation_key="src1", source_ref="doc.md", line_number=5)
        with pytest.raises(AttributeError):
            pc.citation_key = "src2"  # type: ignore[misc]


class TestCitationRecordTypedDict:
    def test_required_fields(self):
        rec: CitationRecord = {
            "wiki_source": "page.md",
            "wiki_chunk_index": 0,
            "citation_key": "src1",
            "claim_type": "fact",
            "source_filename": "doc.md",
            "source_hash": "abc",
            "page_start": 0,
            "page_end": 0,
            "line_start": 0,
            "line_end": 0,
            "excerpt": "text",
            "created_at": "2026-01-01",
        }
        assert rec["page_start"] == 0
        assert rec["citation_key"] == "src1"


class TestMatchCitationSource:
    def test_longest_filename_wins_over_substring(self):
        """A filename that is a substring of another must not shadow it."""
        from lilbee.wiki.citations import _match_citation_source

        names = ["doc.md", "mydoc.md"]
        assert _match_citation_source("see mydoc.md p.2", names) == "mydoc.md"

    def test_returns_empty_when_no_match(self):
        from lilbee.wiki.citations import _match_citation_source

        assert _match_citation_source("see other.md", ["doc.md"]) == ""


class TestScrubUnverifiedMarkers:
    """A marker whose definition was dropped must not survive into the body."""

    def test_drops_markers_with_no_verified_definition(self):
        body = "Cited claim.[^src1]\n\nDropped claim.[^src2]\n"
        result = scrub_unverified_markers(body, [_citation_record(citation_key="src1")])
        assert result == "Cited claim.[^src1]\n\nDropped claim.\n"

    def test_a_scrubbed_claim_becomes_visible_to_the_unmarked_gate(self):
        body = "Dropped claim.[^src2]\n"
        assert find_unmarked_claims(body) == []
        assert find_unmarked_claims(scrub_unverified_markers(body, [])) == ["Dropped claim."]

    def test_an_in_body_definition_for_a_verified_key_is_removed(self):
        """The block is re-rendered from the verified records, so a definition left
        in the body would publish a second, possibly divergent, reference."""
        body = 'Claim one.[^src1]\n\n[^src1]: doc.md, excerpt: "quote one"\n\nMore prose.\n'
        result = scrub_unverified_markers(body, [_citation_record(citation_key="src1")])
        assert "Claim one.[^src1]" in result
        assert "More prose.\n" in result
        assert "quote one" not in result

    def test_an_in_body_definition_for_a_dropped_key_leaves_no_remainder(self):
        """Scrubbing the marker alone used to leave the excerpt text as prose."""
        body = 'Claim one.[^src1]\n\n[^src1]: doc.md, excerpt: "quote one"\n\nMore prose.\n'
        result = scrub_unverified_markers(body, [])
        assert result.startswith("Claim one.\n")
        assert "doc.md" not in result
        assert "quote one" not in result

    def test_strips_a_chunk_label_glued_to_a_blockquote_arrow(self):
        """The observed leak: prose citing the prompt's evidence label instead
        of a footnote, e.g. 'outgassing >[Chunk 6]'. The label names nothing a
        reader can see, so it must not reach the page."""
        body = "Formed by volcanic activity and outgassing >[Chunk 6].\n"
        result = scrub_unverified_markers(body, [])
        assert result == "Formed by volcanic activity and outgassing.\n"

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            ("Plain label [Chunk 2] mid-sentence.\n", "Plain label mid-sentence.\n"),
            ("Lowercase [chunk 12] variant.\n", "Lowercase variant.\n"),
            ("Plural [Chunks 3 and 4] variant.\n", "Plural variant.\n"),
            ("Comma [Chunks 1, 2] variant.\n", "Comma variant.\n"),
        ],
        ids=["bare", "lowercase", "plural-and", "plural-comma"],
    )
    def test_strips_chunk_label_variants(self, body: str, expected: str):
        assert scrub_unverified_markers(body, []) == expected

    def test_a_real_blockquote_keeps_its_arrow_when_the_label_goes(self):
        body = "> [Chunk 3] the plant opened in 1913.[^src1]\n"
        result = scrub_unverified_markers(body, [_citation_record(citation_key="src1")])
        assert result == "> the plant opened in 1913.[^src1]\n"

    def test_a_fenced_chunk_label_is_example_syntax(self):
        body = "Prose.\n\n```markdown\nEvidence arrives as [Chunk 1] blocks\n```\n"
        assert scrub_unverified_markers(body, []) == body

    def test_a_stripped_chunk_claim_becomes_visible_to_the_unmarked_gate(self):
        """Stripping must not fabricate a citation: the claim goes back to
        uncited prose, where the unmarked-claims gate can flag it."""
        body = "Dropped claim >[Chunk 6].\n"
        assert find_unmarked_claims(scrub_unverified_markers(body, [])) == ["Dropped claim."]

    def test_fenced_footnote_syntax_survives_untouched(self):
        """A page documenting footnote syntax quotes it in a fence; the scrub must
        leave the example verbatim, like the link and title scanners do."""
        body = (
            "Cited claim.[^src1]\n\n"
            "```markdown\n"
            '[^src2]: example.md, excerpt: "sample"\n'
            "Use [^src2] markers\n"
            "```\n\n"
            "Dropped claim.[^src3]\n"
        )
        result = scrub_unverified_markers(body, [_citation_record(citation_key="src1")])
        assert '[^src2]: example.md, excerpt: "sample"' in result
        assert "Use [^src2] markers" in result
        assert "Dropped claim.\n" in result


class TestFootnoteMarkerKeys:
    def test_reads_in_body_marker_keys(self):
        assert footnote_marker_keys("a[^src1] b[^src2] b[^src1]") == {"src1", "src2"}

    def test_empty_when_body_has_no_markers(self):
        assert footnote_marker_keys("plain text") == set()

    def test_a_fenced_marker_is_example_syntax(self):
        """Third reader of the same fence contract: counting a fenced marker lets a
        section pass the citation gate with no citation in its prose."""
        body = "Prose.[^src1]\n\n```markdown\nUse [^src2] markers\n```\n"
        assert footnote_marker_keys(body) == {"src1"}


def _chunk(source: str, chunk_type: ChunkType) -> SearchChunk:
    return SearchChunk(
        source=source,
        content_type="text",
        chunk_type=chunk_type,
        page_start=0,
        page_end=0,
        line_start=0,
        line_end=0,
        chunk="some text",
        chunk_index=0,
        vector=[0.1] * cfg.embedding_dim,
    )


class TestWikiPagesIn:
    def test_names_only_the_sources_with_wiki_chunks(self):
        chunks = [
            _chunk(f"{cfg.wiki_dir}/summaries/page.md", ChunkType.WIKI),
            _chunk("doc.md", ChunkType.RAW),
        ]
        assert wiki_pages_in(chunks) == {f"{cfg.wiki_dir}/summaries/page.md"}

    def test_a_document_under_the_wiki_folder_name_is_not_a_page(self):
        assert wiki_pages_in([_chunk(f"{cfg.wiki_dir}/notes.md", ChunkType.RAW)]) == frozenset()


class TestWikiSourcedCount:
    def test_counts_only_citations_naming_a_wiki_page(self):
        pages = frozenset({f"{cfg.wiki_dir}/summaries/page.md"})
        records = [
            _citation_record(source_filename=f"{cfg.wiki_dir}/summaries/page.md"),
            _citation_record(source_filename="doc.md"),
        ]
        assert wiki_sourced_count(records, pages) == 1

    def test_verify_citations_skips_a_citation_of_a_wiki_page(self):
        chunks = [_chunk("wiki/summaries/page.md", ChunkType.WIKI)]
        records = [_citation_record(source_filename="wiki/summaries/page.md")]
        assert verify_citations(records, chunks, "label", wiki_pages_in(chunks)) == []

    def test_a_document_under_the_wiki_folder_name_is_verified_against_its_chunks(self):
        """The excerpt is in the document's own chunk, so the citation publishes."""
        chunks = [_chunk(f"{cfg.wiki_dir}/notes.md", ChunkType.RAW)]
        name = f"{cfg.wiki_dir}/notes.md"
        records = [_citation_record(source_filename=name, excerpt="some text")]
        assert verify_citations(records, chunks, "label", wiki_pages_in(chunks)) == records
