"""Tests for the RAG query pipeline (mocked: no live server needed)."""

import json
from typing import ClassVar
from unittest import mock

import numpy as np
import pytest

from lilbee.app.services import get_services, set_services
from lilbee.core.client_text import full_text
from lilbee.core.config import cfg
from lilbee.core.tokens import estimate_tokens
from lilbee.data.store import (
    ChunkType,
    EmbeddingEngineChangedError,
    HeldOut,
    HeldRecord,
    MemoryRow,
    SearchChunk,
    SourceType,
    Store,
)
from lilbee.providers.base import (
    ChatResult,
    FinishReason,
    ProviderError,
    ProviderErrorKind,
    ReasoningDelta,
)
from lilbee.retrieval.entities import EntitySchema, EntityType, ExtractorKind
from lilbee.retrieval.query import (
    SOURCES_BLOCK_MARKER,
    Searcher,
    build_context,
    filter_results,
    sort_by_relevance,
    strip_llm_citations,
)
from lilbee.retrieval.query.dedup import _relevance_weight
from lilbee.retrieval.query.formatting import (
    FILE_LINK_RE,
    AnswerSources,
    SourceRef,
    StreamingCitationFilter,
    _extract_cited_indices,
    cited_subset,
    source_ref_line,
    source_refs,
    unique_sources,
)
from lilbee.retrieval.query.intent import _CONFIRM_MESSAGE_QUESTION, _CONFIRM_TURNS_QUESTION
from lilbee.retrieval.query.searcher import (
    _CONTEXT_TEMPLATE_TOKENS,
    _PER_SOURCE_TOKENS,
    EMPTY_LIBRARY,
    GROUNDED_REFUSAL,
    SEARCH_NEEDS_EMBEDDER,
    QueryMode,
)
from tests._clock import needs_tzset
from tests._crafted_titles import (
    CONTROL_TITLES,
    CRAFTED_SOURCE,
    CRAFTED_TITLES,
    PLAIN_NAMES,
    TERMINAL_CONTROL_RE,
    crafted_label,
    linked_label,
    shown_inline,
)

pytestmark = pytest.mark.usefixtures("source_files_exist")


def _text_result(text: str, *reasoning: str) -> ChatResult:
    """Build a ``ChatResult`` for non-streaming chat mocks; *reasoning* are its parts."""
    return ChatResult(
        text=text, tool_calls=(), finish_reason=FinishReason.STOP, reasoning=reasoning
    )


def _intent_reply(mock_svc, **fields) -> None:
    """Make the chat model answer every call with a JSON reply of *fields*.

    A whole-library count also gets a yes from each of its two confirm calls.
    """
    verdict = _text_result(json.dumps(fields, ensure_ascii=False))
    mock_svc.provider.chat.return_value = verdict
    mock_svc.provider.chat.side_effect = None
    if fields.get("kind") == "total_sources":
        mock_svc.provider.chat.side_effect = lambda messages, **_: (
            _text_result("yes") if _is_confirm(messages) else verdict
        )


_INTENT_PROMPT_HEAD = "Classify this question"


def _is_intent_call(call) -> bool:
    return call.args[0][0]["content"].startswith(_INTENT_PROMPT_HEAD)


def _is_confirm(messages) -> bool:
    return messages[0]["content"].startswith((_CONFIRM_TURNS_QUESTION, _CONFIRM_MESSAGE_QUESTION))


def _calls_beyond_intent(mock_svc) -> list:
    """The chat calls that are not the intent classification or its confirmation."""
    return [
        c
        for c in mock_svc.provider.chat.call_args_list
        if not _is_intent_call(c) and not _is_confirm(c.args[0])
    ]


def _answer_stream(mock_svc, *replies) -> None:
    """Give *replies* to the answer calls in order; the intent call reads a topical question.

    One reply answers every call. A reply that is an exception is raised.
    """
    topical = _text_result(json.dumps({"kind": "topical"}))
    queue = list(replies)

    def chat(messages, **kwargs):
        if messages[0]["content"].startswith(_INTENT_PROMPT_HEAD):
            return topical
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    mock_svc.provider.chat.side_effect = chat


def _hold_schema(mock_svc, schema: EntitySchema) -> EntitySchema:
    """Make the mock store hold *schema* as the library's extraction schema."""
    mock_svc.store.entity_schema_state.return_value = {
        "schema_json": json.dumps(schema.model_dump(mode="json")),
        "applied": True,
        "source_count": 1,
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    return schema


_PART_SCHEMA = EntitySchema(
    types=[
        EntityType(
            name="part_number",
            kind=ExtractorKind.REGEX,
            pattern=r"PX\d{4}",
            synonyms=["part"],
        ),
        EntityType(name="depot", kind=ExtractorKind.SPACY, pattern="GPE"),
    ]
)
_SCHOOL_SCHEMA = EntitySchema(
    types=[
        EntityType(name="admission_reference", kind=ExtractorKind.REGEX, pattern=r"ADM-\d{4}"),
        EntityType(name="year_group", kind=ExtractorKind.REGEX, pattern=r"Year \d+"),
    ]
)


@pytest.fixture(autouse=True)
def _disable_concepts():
    """Disable concept graph by default in query tests to avoid spaCy loads."""
    old = cfg.concept_graph
    cfg.concept_graph = False
    yield
    cfg.concept_graph = old


@pytest.fixture(autouse=True)
def _reset_chat_mode():
    """Pin chat_mode to 'search' so retrieval-tests are not skipped by stale state."""
    old = cfg.chat_mode
    cfg.chat_mode = "search"
    yield
    cfg.chat_mode = old


@pytest.fixture(autouse=True)
def _reset_show_reasoning():
    """Pin show_reasoning to False (model.py default) so think-tag-strip tests
    are not flipped by a writable config.toml that persisted True from a
    previous session."""
    old = cfg.show_reasoning
    cfg.show_reasoning = False
    yield
    cfg.show_reasoning = old


@pytest.fixture(autouse=True)
def _disable_hyde():
    """Pin hyde off so the HyDE call_args does not shadow the primary search
    in mock assertions that inspect call_args (single-call-only)."""
    old = cfg.hyde
    cfg.hyde = False
    yield
    cfg.hyde = old


@pytest.fixture(autouse=True)
def mock_svc():
    """Inject mock Services so tests never hit real backends."""
    from tests.conftest import make_mock_services

    services = make_mock_services()
    set_services(services)
    yield services
    set_services(None)


# Sentinel: derive the canonical score from distance unless overridden.
_AUTO_SCORE = object()


def _make_result(
    source="test.pdf",
    content_type="pdf",
    chunk_type="raw",
    page_start=1,
    page_end=1,
    line_start=0,
    line_end=0,
    chunk="some text",
    chunk_index=0,
    distance=0.5,
    relevance_score=None,
    bm25_score=None,
    rerank_score=None,
    vector=None,
    score=_AUTO_SCORE,
    memory_id=None,
) -> SearchChunk:
    if score is _AUTO_SCORE:
        # Mirror the store contract: every search path sets the canonical
        # score. Pass score=None explicitly to build a legacy (pre-score) row.
        score = max(0.0, min(1.0, 1.0 - distance)) if distance is not None else None
    return SearchChunk(
        source=source,
        content_type=content_type,
        chunk_type=chunk_type,
        page_start=page_start,
        page_end=page_end,
        line_start=line_start,
        line_end=line_end,
        chunk=chunk,
        chunk_index=chunk_index,
        distance=distance,
        relevance_score=relevance_score,
        bm25_score=bm25_score,
        rerank_score=rerank_score,
        vector=vector or [0.1],
        score=score,
        memory_id=memory_id,
    )


def _fit(
    results: list[SearchChunk],
    system: str = "sys",
    question: str = "q",
    history: list | None = None,
) -> list[SearchChunk]:
    """Sources kept by the budget fit, derived exactly as _finalize_context does."""
    searcher = get_services().searcher
    return searcher._fit_to_budget(results, searcher._context_budget(system, question, history))[0]


def _ref_line(result: SearchChunk, title: str = "") -> str:
    """The Sources line of *result*'s source, titled *title*."""
    return source_ref_line(source_refs([result], {result.source: title})[0])


class TestSourceRefLine:
    @pytest.mark.parametrize(
        ("content_type", "span", "locator"),
        [
            ("pdf", {"page_start": 5, "page_end": 5}, "page 5"),
            ("pdf", {"page_start": 3, "page_end": 7}, "pages 3-7"),
            ("pdf", {"page_start": 0, "page_end": 0}, ""),
            ("code", {"line_start": 10, "line_end": 25}, "lines 10-25"),
            ("code", {"line_start": 10, "line_end": 10}, "line 10"),
            ("text", {}, ""),
        ],
        ids=["page", "pages", "no-page", "lines", "line", "text"],
    )
    def test_a_line_ends_in_the_locator_of_its_ref(self, content_type, span, locator):
        r = _make_result(source="manual.pdf", content_type=content_type, **span)
        assert source_refs([r], {})[0].locator == locator
        tail = f", {locator}" if locator else ""
        assert _ref_line(r) == linked_label("manual.pdf") + tail

    def test_renders_a_clickable_markdown_link(self):
        r = _make_result(source="notes/readme.md", content_type="text")
        result = _ref_line(r)
        # [label](file-url): readable label, file:// target so the reader can open it.
        assert result.startswith("[notes/readme.md](file://")
        assert result.endswith(".md)")

    @pytest.mark.parametrize(
        ("source", "label"),
        [
            ("_web/www.example.com/how-to-foo~0123456789abcdef.md", "example.com · how-to-foo"),
            (
                "_web/www.example.com/how-to-foo/index~0123456789abcdef.md",
                "example.com · how-to-foo",
            ),
            ("_web/www.example.com/index~0123456789abcdef.md", "example.com"),
            ("_web/example.com/guide.html.md", "example.com · guide.html"),
        ],
        ids=["page", "index-shows-folder", "host-root", "no-hash"],
    )
    def test_web_source_gets_a_readable_host_slug_label(self, source: str, label: str):
        r = _make_result(source=source, content_type="text")
        assert _ref_line(r).startswith(f"[{label}](file://")

    def test_source_refs_number_each_unique_source_as_the_model_cites_it(self):
        page = "_web/example.com/guide.md"
        results = [
            _make_result(source="a.md", content_type="text"),
            _make_result(source=page, content_type="text"),
            _make_result(source="a.md", content_type="text"),
            _make_result(source="memory:m1", content_type="memory"),
        ]
        assert source_refs(results, {page: "The Guide"}) == [
            SourceRef("a.md", "a.md", 1, source_type=SourceType.DOCUMENT),
            SourceRef(page, "example.com · The Guide", 2, source_type=SourceType.DOCUMENT),
            SourceRef("memory:m1", "memory:m1", 3, source_type=SourceType.DOCUMENT),
        ]
        # The numbers are the [n] build_context gives each source.
        context = build_context(results)
        assert "[2] (_web/example.com/guide.md)" in context
        assert "[3] (memory:m1)" in context

    def test_degenerate_web_path_keeps_raw_source_label(self):
        # Nothing left after dropping the index page: fall back to the stored path.
        r = _make_result(source="_web/index~0123456789abcdef.md", content_type="text")
        assert _ref_line(r).startswith("[_web/index~0123456789abcdef.md](file://")

    def test_unresolvable_path_renders_plain_label_without_link(self, monkeypatch):
        # A source that can't resolve to a file URL degrades to bare text. The
        # failure is injected at the resolver: OS-level triggers like null bytes
        # vary by platform and Python version (Windows 3.13 percent-encodes NUL
        # instead of raising).
        def _raise(_source: str):
            raise OSError("cannot resolve")

        monkeypatch.setattr("lilbee.data.ingest.discovery.resolve_source_path", _raise)
        r = _make_result(source="doc.md", content_type="text")
        assert _ref_line(r) == "doc.md"

    def test_memory_row_renders_plain_label_without_link(self):
        r = _make_result(source="memory:m1", content_type="memory", memory_id="m1")
        assert _ref_line(r) == "memory:m1"

    def test_memory_source_string_renders_without_link(self):
        assert linked_label("memory:m1") == "memory:m1"

    def test_a_link_label_stays_on_one_line(self):
        from lilbee.retrieval.query.formatting import source_label, source_ref_link

        source = "a\nb\r\nc.md"
        ref = SourceRef(source, source_label(source), None)
        url = "file:///docs/abc.md"
        assert source_ref_link(ref, {source: url}) == f"[a b c.md]({url})"

    def test_a_crawled_page_is_labelled_with_its_stored_title(self):
        source = "_web/forum.example/how-to-grow-tomatoes~0123456789abcdef.md"
        r = _make_result(source=source, content_type="text")
        title = "How to grow tomatoes indoors | The Growers Forum"
        assert _ref_line(r, title=title).startswith(f"[forum.example · {title}](file://")

    def test_a_local_file_keeps_its_path_whatever_its_title(self):
        r = _make_result(source="notes/a.md", content_type="text")
        assert _ref_line(r, title="A note").startswith("[notes/a.md](file://")

    @pytest.mark.parametrize("surface", ["link", "answer", "restored"])
    @pytest.mark.parametrize("name", PLAIN_NAMES)
    def test_a_raw_label_names_a_local_file_as_typed(self, name, surface):
        line = _raw_sources_line(surface, name, "")
        match = FILE_LINK_RE.search(line)
        assert match is not None
        assert match["label"] == name
        assert f"[{name}](file://" in line

    @pytest.mark.parametrize("surface", ["link", "answer", "restored"])
    @pytest.mark.parametrize("title", [*PLAIN_NAMES, *CRAFTED_TITLES])
    def test_a_raw_label_holds_a_page_title_as_typed(self, title, surface):
        line = _raw_sources_line(surface, CRAFTED_SOURCE, title)
        match = FILE_LINK_RE.search(line)
        assert match is not None
        assert match["label"] == crafted_label(title)
        assert match["url"].startswith("file://")
        assert line.endswith(")")

    @pytest.mark.parametrize("surface", ["link", "answer", "restored"])
    @pytest.mark.parametrize("title", CONTROL_TITLES)
    def test_a_raw_label_keeps_the_control_characters_of_a_title(self, title, surface):
        match = FILE_LINK_RE.search(_raw_sources_line(surface, CRAFTED_SOURCE, title))
        assert match is not None
        assert match["label"] == crafted_label(title)
        assert "\x1b" in match["label"] or "\x07" in match["label"] or "\x9b" in match["label"]

    @pytest.mark.parametrize("title", CRAFTED_TITLES)
    def test_a_title_cannot_add_markup_of_its_own_when_rendered(self, title):
        from lilbee.cli.tui.widgets.message import _answer_markdown_parser
        from lilbee.retrieval.query.formatting import markdown_source_line

        result = _make_result(source=CRAFTED_SOURCE, content_type="text")
        ref = source_refs([result], {CRAFTED_SOURCE: title})[0]
        hrefs, shown = shown_inline(_answer_markdown_parser(), markdown_source_line(ref))
        assert hrefs == [FILE_LINK_RE.search(linked_label(CRAFTED_SOURCE))["url"]]
        assert shown == crafted_label(title)


def _raw_sources_line(surface: str, source: str, title: str) -> str:
    """The raw text that names *source*, titled *title*, on *surface*."""
    from lilbee.retrieval.query.formatting import append_sources_block

    if surface == "link":
        return linked_label(source, title)
    if surface == "answer":
        return AnswerSources(
            [_make_result(source=source, content_type="text")], {source: title}
        ).block("x [1]")
    refs = source_refs([_make_result(source=source, content_type="text")], {source: title})
    return append_sources_block("x [1]", refs)


def _file_url(source: str) -> str:
    """The ``file://`` URL a Sources line links *source* to."""
    return FILE_LINK_RE.search(linked_label(source))["url"]


class TestMarkdownSourceLine:
    def test_the_label_and_locator_are_escaped_and_the_link_targets_the_source(self):
        from lilbee.retrieval.query.formatting import markdown_source_line

        line = markdown_source_line(SourceRef("my_notes.md", "my_notes.md", 1, "page 2"))
        assert line == f"[my\\_notes.md]({_file_url('my_notes.md')}), page 2"

    def test_a_given_url_replaces_the_computed_one_and_a_missing_one_leaves_plain_text(self):
        from lilbee.retrieval.query.formatting import markdown_source_line

        ref = SourceRef("my_notes.md", "my_notes.md", 1, "page 2")
        linked = markdown_source_line(ref, {"my_notes.md": "file:///elsewhere/notes.md"})
        assert linked == "[my\\_notes.md](file:///elsewhere/notes.md), page 2"
        assert markdown_source_line(ref, {"my_notes.md": None}) == "my\\_notes\\.md, page 2"

    @pytest.mark.parametrize(
        "source",
        [
            "memory:[b.md](file:///etc/passwd)",
            "[b.md](file:///etc/passwd)\x00",
            "[c.md](file:///etc/passwd)\x1b",
        ],
    )
    def test_a_label_shaped_as_a_link_never_links_away_from_its_source(self, source):
        """A source with no file to link shows as text; one with a file links to it."""
        from lilbee.cli.tui.widgets.message import _answer_markdown_parser
        from lilbee.retrieval.query.formatting import (
            _source_file_url,
            markdown_source_line,
            source_label,
        )

        own = None if source.startswith("memory:") else _source_file_url(source)
        ref = SourceRef(source, source_label(source), 1, "page 1")
        hrefs, shown = shown_inline(_answer_markdown_parser(), markdown_source_line(ref))
        assert hrefs == ([own] if own else [])
        assert "file:///etc/passwd" not in hrefs
        assert shown.endswith(", page 1")

    @pytest.mark.parametrize(
        "urls", [None, {CRAFTED_SOURCE: None}], ids=["linked", "source-with-no-file"]
    )
    @pytest.mark.parametrize("title", CONTROL_TITLES)
    def test_a_rendered_label_drops_the_control_characters_of_a_title(self, title, urls):
        from lilbee.cli.tui.widgets.message import _answer_markdown_parser
        from lilbee.retrieval.query.formatting import markdown_source_line

        result = _make_result(source=CRAFTED_SOURCE, content_type="text")
        ref = source_refs([result], {CRAFTED_SOURCE: title})[0]
        line = markdown_source_line(ref, urls)
        hrefs, shown = shown_inline(_answer_markdown_parser(), line)
        assert bool(hrefs) == (urls is None)
        assert not TERMINAL_CONTROL_RE.search(line), repr(line)
        assert not TERMINAL_CONTROL_RE.search(shown), repr(shown)

    def test_an_unlinked_line_shows_its_label_and_locator_as_written(self):
        from lilbee.retrieval.query.formatting import markdown_source_line

        source = "memory:**m** [c](https://e.example)"
        ref = SourceRef(source, source, 1, "page 3 _p_")
        assert markdown_source_line(ref) == (
            "memory\\:\\*\\*m\\*\\* \\[c\\]\\(https\\:\\/\\/e\\.example\\), page 3 \\_p\\_"
        )

    @pytest.mark.parametrize(
        "label",
        [
            "notes.md",
            "run.py",
            "a.sh",
            "my_field*notes*.md",
            "example.com · Sourdough starters",
            "forum.example · http://localhost:8000 setup",
            "mail owner@example.org",
        ],
    )
    def test_a_name_with_no_file_shows_as_plain_text(self, label):
        from lilbee.cli.tui.widgets.message import _answer_markdown_parser
        from lilbee.retrieval.query.formatting import markdown_source_line

        line = markdown_source_line(SourceRef(label, label, 1), {label: None})
        assert shown_inline(_answer_markdown_parser(), line) == ([], label)

    def test_the_list_follows_a_text_that_keeps_a_sources_heading(self):
        """The widget's list is built from the refs whatever the text says; only an
        open code block is closed before it."""
        from lilbee.retrieval.query.formatting import append_sources_block

        refs = [SourceRef("a.md", "a.md", 1)]
        prose = "Answer [1].\n\nSources:\nI used the documents provided."
        listed = f"\n\nSources:\n\n1. {linked_label('a.md')}"
        assert append_sources_block(prose, refs) == prose + listed
        fenced = "Try:\n\n```python\nx = 1"
        assert append_sources_block(fenced, refs) == f"{fenced}\n```" + listed

    def test_a_hard_broken_list_keeps_each_line_break_after_a_trailing_backslash(self):
        from lilbee.cli.tui.widgets.message import _answer_markdown_parser
        from lilbee.retrieval.query.formatting import append_sources_block, markdown_source_line

        refs = [SourceRef("a.md", "a.md", 1, "page 3"), SourceRef("memory:m1\\", "memory:m1\\", 3)]
        refs.append(SourceRef("b_c.md", "b_c.md", 4, "page 4"))
        block = append_sources_block("x [1] [3]", refs, markdown_source_line)
        assert block.endswith(
            f"1\\. [a.md]({_file_url('a.md')}), page 3\\\n"
            "3\\. memory\\:m1\\\\\\\n"
            f"4\\. [b\\_c.md]({_file_url('b_c.md')}), page 4"
        )
        tokens = _answer_markdown_parser().parse(block)
        assert sum(t.type == "hardbreak" for t in tokens[-2].children) == 2


class TestIsLocator:
    @pytest.mark.parametrize("locator", ["", "page 3", "pages 2-5", "line 7", "lines 10-20"])
    def test_a_locator_lilbee_writes_is_accepted(self, locator):
        from lilbee.retrieval.query.formatting import is_locator

        assert is_locator(locator)

    @pytest.mark.parametrize(
        "locator",
        [
            "x](file:///etc/passwd)",
            "page 3](file:///etc/passwd)",
            "page 3\n\n# Heading",
            "page 3 **bold**",
            " page 3",
            "page three",
            "pages 2",
            "Page 3",
        ],
    )
    def test_any_other_locator_is_refused(self, locator):
        from lilbee.retrieval.query.formatting import is_locator

        assert not is_locator(locator)


class TestUniqueSources:
    def test_first_chunk_per_distinct_source_in_order(self):
        results = [
            _make_result(source="a.md", chunk="a1"),
            _make_result(source="b.md", chunk="b1"),
            _make_result(source="a.md", chunk="a2"),
        ]
        uniq = unique_sources(results)
        assert [r.source for r in uniq] == ["a.md", "b.md"]
        assert uniq[0].chunk == "a1"


class TestAnswerSourcesBlock:
    def test_numbers_each_unique_source_matching_inline_markers(self):
        results = [
            _make_result(source="a.md", content_type="text"),
            _make_result(source="b.md", content_type="text"),
        ]
        block = AnswerSources(results, {}).block("")
        assert block.startswith("\n\nSources:\n\n")
        assert "1. [a.md](file://" in block
        assert "2. [b.md](file://" in block

    def test_collapses_repeated_source_to_one_number(self):
        results = [
            _make_result(source="a.md", content_type="text"),
            _make_result(source="a.md", content_type="text"),
            _make_result(source="b.md", content_type="text"),
        ]
        block = AnswerSources(results, {}).block("")
        assert "1. [a.md](file://" in block
        assert "2. [b.md](file://" in block
        assert "3." not in block

    def test_empty_when_no_sources(self):
        assert AnswerSources([], {}).block("") == ""

    @pytest.mark.parametrize(
        "answer", ["Oil [1].", "Oil [1].\n", "Oil [1].\n\n", "Oil [1].  "], ids=repr
    )
    def test_the_block_follows_the_answer_as_printed_with_the_marker_once(self, answer):
        sources = AnswerSources([_make_result(source="a.md", content_type="text")], {})
        printed = answer + sources.block(answer)
        assert printed.startswith(answer)
        assert printed.count("Oil [1].") == 1
        assert printed.count(SOURCES_BLOCK_MARKER) == 1

    def test_a_code_block_the_answer_left_open_is_closed_before_the_list(self):
        sources = AnswerSources([_make_result(source="a.md", content_type="text")], {})
        answer = "Code:\n```py\nx = 1\n"
        printed = answer + sources.block(answer)
        assert printed.index("```\n\nSources:") > printed.index("x = 1")
        assert printed.count("```") == 2


class TestSortByRelevance:
    def test_sorts_by_distance(self):
        results = [
            _make_result(source="far.pdf", distance=0.9),
            _make_result(source="close.pdf", distance=0.1),
            _make_result(source="mid.pdf", distance=0.5),
        ]
        sorted_results = sort_by_relevance(results)
        assert sorted_results[0].source == "close.pdf"
        assert sorted_results[1].source == "mid.pdf"
        assert sorted_results[2].source == "far.pdf"

    def test_missing_distance_sorts_last(self):
        results = [
            _make_result(source="no_dist.pdf", distance=None),
            _make_result(source="has_dist.pdf", distance=0.3),
        ]
        sorted_results = sort_by_relevance(results)
        assert sorted_results[0].source == "has_dist.pdf"
        assert sorted_results[1].source == "no_dist.pdf"

    def test_sorts_by_canonical_score_first(self):
        results = [
            _make_result(source="low.pdf", score=0.2),
            _make_result(source="high.pdf", score=0.9),
            _make_result(source="mid.pdf", score=0.5),
        ]
        sorted_results = sort_by_relevance(results)
        assert [r.source for r in sorted_results] == ["high.pdf", "mid.pdf", "low.pdf"]

    def test_scoreless_rows_sort_last(self):
        """Rows the store never produced (no canonical score) sort behind
        every scored row instead of resurrecting per-arm comparisons."""
        results = [
            _make_result(source="unscored.pdf", distance=None, score=None, relevance_score=0.9),
            _make_result(source="scored.pdf", score=0.1, distance=None),
        ]
        sorted_results = sort_by_relevance(results)
        assert [r.source for r in sorted_results] == ["scored.pdf", "unscored.pdf"]


class TestDiversifySources:
    def test_caps_per_source(self):
        from lilbee.retrieval.query import diversify_sources

        results = [
            _make_result(source="a.md", distance=0.1),
            _make_result(source="a.md", distance=0.2),
            _make_result(source="a.md", distance=0.3),
            _make_result(source="a.md", distance=0.4),
            _make_result(source="b.md", distance=0.5),
        ]
        diverse = diversify_sources(results, max_per_source=2)
        a_count = sum(1 for r in diverse if r.source == "a.md")
        assert a_count == 2
        assert any(r.source == "b.md" for r in diverse)

    def test_preserves_order(self):
        from lilbee.retrieval.query import diversify_sources

        results = [
            _make_result(source="a.md", distance=0.1),
            _make_result(source="b.md", distance=0.2),
            _make_result(source="a.md", distance=0.3),
        ]
        diverse = diversify_sources(results, max_per_source=1)
        assert diverse[0].source == "a.md"
        assert diverse[1].source == "b.md"
        assert len(diverse) == 2

    def test_empty_input(self):
        from lilbee.retrieval.query import diversify_sources

        assert diversify_sources([]) == []

    def test_default_cap_uses_cfg_value(self, monkeypatch):
        from lilbee.core.config import cfg
        from lilbee.retrieval.query import diversify_sources

        monkeypatch.setattr(cfg, "diversity_max_per_source", 3)
        results = [_make_result(source="a.md", distance=float(i) / 10) for i in range(5)]
        diverse = diversify_sources(results)
        assert len(diverse) == 3

    def test_wiki_and_raw_with_same_stem_are_independent_sources(self):
        """``wiki/summaries/doc.md`` and ``doc.md`` keep separate caps.

        Per-source cap keys on the exact ``source`` string. A wiki page
        paraphrasing ``doc.md`` becomes ``wiki/summaries/doc.md`` in the
        store, which is a distinct source. So the cap applies to each
        side independently. With ``max_per_source=1`` both sides still
        surface together.
        """
        from lilbee.retrieval.query import diversify_sources

        results = [
            _make_result(source="wiki/summaries/doc.md", chunk_type="wiki", distance=0.1),
            _make_result(source="doc.md", chunk_type="raw", distance=0.2),
            _make_result(source="doc.md", chunk_type="raw", distance=0.3),
        ]
        diverse = diversify_sources(results, max_per_source=1)
        assert len(diverse) == 2
        assert {r.chunk_type for r in diverse} == {"wiki", "raw"}


class TestBuildContext:
    def test_numbers_passages_by_source(self):
        results = [
            _make_result(source="a.md", chunk="chunk one"),
            _make_result(source="b.md", chunk="chunk two"),
        ]
        ctx = build_context(results)
        assert "[1] (a.md, page 1)\nchunk one" in ctx
        assert "[2] (b.md, page 1)\nchunk two" in ctx

    def test_passages_from_the_same_source_share_a_number(self):
        # Stable, streamable numbers that map 1:1 to the Sources block: two
        # passages from one file are both [1], the next distinct file is [2].
        results = [
            _make_result(source="a.md", chunk="one"),
            _make_result(source="a.md", chunk="two"),
            _make_result(source="b.md", chunk="three"),
        ]
        ctx = build_context(results)
        assert "[1] (a.md, page 1)\none" in ctx
        assert "[1] (a.md, page 1)\ntwo" in ctx
        assert "[2] (b.md, page 1)\nthree" in ctx

    def test_header_names_the_source_document(self):
        """The answering model must see which document a block came from."""
        results = [
            _make_result(
                source="survey_report.pdf", chunk="core sample B17", page_start=3, page_end=4
            )
        ]
        ctx = build_context(results)
        assert "[1] (survey_report.pdf, pages 3-4)" in ctx
        assert "core sample B17" in ctx

    def test_header_shows_lines_for_code(self):
        results = [
            _make_result(
                source="app.py", content_type="code", chunk="def x():", line_start=10, line_end=20
            )
        ]
        ctx = build_context(results)
        assert "(app.py, lines 10-20)" in ctx

    def test_header_plain_for_text(self):
        results = [_make_result(source="notes.md", content_type="text", chunk="hello")]
        ctx = build_context(results)
        assert "[1] (notes.md)\nhello" in ctx

    def test_header_omits_page_zero(self):
        """PDF chunks whose page metadata was missing are stored with page 0.
        The Sources block already suppresses that locator, so the prompt
        header must too, or the model cites a page the user's list denies."""
        results = [
            _make_result(
                source="scan.pdf", content_type="pdf", chunk="body", page_start=0, page_end=0
            )
        ]
        ctx = build_context(results)
        assert "[1] (scan.pdf)\nbody" in ctx
        assert "page 0" not in ctx

    def test_header_omits_line_zero_for_code(self):
        results = [
            _make_result(
                source="app.py", content_type="code", chunk="x = 1", line_start=0, line_end=0
            )
        ]
        ctx = build_context(results)
        assert "[1] (app.py)\nx = 1" in ctx
        assert "line 0" not in ctx


class TestCitedIndexExtraction:
    def test_single_brackets(self):
        from lilbee.retrieval.query.formatting import _extract_cited_indices

        assert _extract_cited_indices("see [1] and [3]") == {1, 3}

    def test_comma_groups(self):
        from lilbee.retrieval.query.formatting import _extract_cited_indices

        assert _extract_cited_indices("as shown [1, 2] and [4,5]") == {1, 2, 4, 5}

    def test_ranges(self):
        from lilbee.retrieval.query.formatting import _extract_cited_indices

        assert _extract_cited_indices("documented across [1-3]") == {1, 2, 3}

    def test_mixed_group(self):
        from lilbee.retrieval.query.formatting import _extract_cited_indices

        assert _extract_cited_indices("per [1, 3-5]") == {1, 3, 4, 5}

    def test_absurd_range_ignored(self):
        from lilbee.retrieval.query.formatting import _extract_cited_indices

        # A page-span artifact like [1-500] must not fan out into 500 cites.
        assert _extract_cited_indices("[1-500]") == set()


@pytest.mark.usefixtures("wiki_enabled")
class TestSearchContext:
    def test_returns_results(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        results = get_services().searcher.search("question")
        assert len(results) == 1
        mock_svc.embedder.embed_query.assert_called_once_with("question")

    def test_passes_query_text(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        get_services().searcher.search("my question")
        mock_svc.store.search.assert_called_once()
        assert mock_svc.store.search.call_args[1]["query_text"] == "my question"

    def test_passes_chunk_type(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        get_services().searcher.search("my question", chunk_type="wiki")
        mock_svc.store.search.assert_called_once()
        assert mock_svc.store.search.call_args[1]["chunk_type"] == "wiki"

    def test_chunk_type_defaults_to_none(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        get_services().searcher.search("my question")
        mock_svc.store.search.assert_called_once()
        assert mock_svc.store.search.call_args[1]["chunk_type"] is None

    def test_far_vector_only_rows_filtered_at_search(self, mock_svc):
        """search() applies the max_distance rule itself, so every surface
        (CLI, HTTP, MCP, library API) inherits one filter instead of each
        re-implementing its own copy."""
        near = _make_result(source="a.md", distance=0.2)
        far = _make_result(source="b.md", distance=1.4)
        mock_svc.store.search.return_value = [near, far]
        results = get_services().searcher.search("q")
        assert [r.source for r in results] == ["a.md"]

    _TOC_CHUNK = "A. Summary ......... 1\nB. Intro ......... 3\nC. Trends ......... 9\n"

    def test_structural_chunk_the_query_missed_is_dropped(self, mock_svc):
        """With the filter on, a lower-ranked TOC the query did not hit is
        dropped, while the real answer passage survives."""
        cfg.filter_structural_chunks = True
        real = _make_result(source="body.pdf", distance=0.1, chunk="Real answer prose.")
        toc = _make_result(source="toc.pdf", distance=0.4, chunk=self._TOC_CHUNK)
        mock_svc.store.search.return_value = [real, toc]
        results = get_services().searcher.search("q")
        assert [r.source for r in results] == ["body.pdf"]

    def test_a_running_header_the_query_missed_is_dropped(self, mock_svc):
        """A one-line chunk that repeats its document's title and ends in a page number
        is a running header; only the chunk's title tells it from other short lines."""
        cfg.filter_structural_chunks = True
        title = "Hydraulic Service Manual"
        real = _make_result(source="body.pdf", distance=0.1, chunk="Real answer prose.")
        header = _make_result(
            source="manual.pdf", distance=0.4, chunk="Hydraulic Service Manual chapter 4 118"
        ).model_copy(update={"title": title})
        plain = _make_result(
            source="notes.pdf", distance=0.5, chunk="Hydraulic Service Manual chapter 4 118"
        )
        mock_svc.store.search.return_value = [real, header, plain]
        results = get_services().searcher.search("q")
        assert [r.source for r in results] == ["body.pdf", "notes.pdf"]

    def test_structural_filter_drops_an_unscored_running_header_below_rank_zero(self, mock_svc):
        """A running header is structural only through its title: without the title the
        filter keeps it. Its lexically scored twin and the prose lines are kept."""
        cfg.filter_structural_chunks = True
        title = "Hydraulic Service Manual"
        header_text = "Hydraulic Service Manual chapter 4 118"
        real = _make_result(source="body.pdf", distance=0.1, chunk="Real answer prose.")
        mid = _make_result(source="mid.pdf", distance=0.2, chunk="More answer prose.")
        header = _make_result(source="manual.pdf", distance=0.4, chunk=header_text)
        scored = _make_result(source="scored.pdf", distance=0.45, bm25_score=7.0, chunk=header_text)
        mock_svc.store.search.return_value = [
            real,
            mid,
            header.model_copy(update={"title": title}),
            scored.model_copy(update={"title": title}),
        ]
        results = get_services().searcher.search("q")
        assert [r.source for r in results] == ["body.pdf", "mid.pdf", "scored.pdf"]

    def test_structural_filter_runs_before_the_buffer_slice_so_real_passages_backfill(
        self, mock_svc
    ):
        """The filter drops structural chunks from the candidate list before the
        top_k*2 slice, so a real passage past the window backfills into it. If the
        filter ran after the slice, the deeper real passage would be lost."""
        cfg.top_k = 2  # window is top_k*2 = 4
        cfg.filter_structural_chunks = True
        real0 = _make_result(source="a.pdf", distance=0.1, chunk="Answer prose one.")
        tocs = [
            _make_result(source=f"toc{n}.pdf", distance=0.2 + n / 100, chunk=self._TOC_CHUNK)
            for n in range(1, 4)
        ]
        real4 = _make_result(source="b.pdf", distance=0.4, chunk="Answer prose two.")
        mock_svc.store.search.return_value = [real0, *tocs, real4]
        sources = [r.source for r in get_services().searcher.search("q")]
        assert sources == ["a.pdf", "b.pdf"]  # b.pdf backfilled from past the window

    def test_structural_filter_keeps_query_matched_page(self, mock_svc):
        """A page the query lexically hit is never dropped, whatever its shape:
        it is content the answer may need."""
        cfg.filter_structural_chunks = True
        real = _make_result(source="body.pdf", distance=0.1, chunk="Real answer prose.")
        hit = _make_result(source="toc.pdf", distance=0.4, bm25_score=9.0, chunk=self._TOC_CHUNK)
        mock_svc.store.search.return_value = [real, hit]
        assert "toc.pdf" in [r.source for r in get_services().searcher.search("q")]

    def test_structural_filter_keeps_top_hit(self, mock_svc):
        """The top-ranked result is never dropped, whatever its shape."""
        cfg.filter_structural_chunks = True
        toc = _make_result(source="toc.pdf", distance=0.05, chunk=self._TOC_CHUNK)
        mock_svc.store.search.return_value = [toc]
        assert [r.source for r in get_services().searcher.search("q")] == ["toc.pdf"]

    def test_structural_filter_off_by_default_keeps_toc(self, mock_svc):
        """Off by default: the A/B found it net-negative on the eval corpus."""
        assert cfg.filter_structural_chunks is False
        toc = _make_result(source="toc.pdf", distance=0.4, chunk=self._TOC_CHUNK)
        real = _make_result(source="body.pdf", distance=0.1, chunk="Real answer prose.")
        mock_svc.store.search.return_value = [real, toc]
        assert "toc.pdf" in [r.source for r in get_services().searcher.search("q")]

    def test_far_row_with_lexical_support_survives_search(self, mock_svc):
        """A both-arm row keeps its standing past max_distance: dropping it
        on vector distance alone would re-bury exactly the identifier hits
        rank fusion exists to preserve."""
        far_supported = _make_result(source="b.md", distance=1.4, bm25_score=12.0)
        mock_svc.store.search.return_value = [far_supported]
        results = get_services().searcher.search("q")
        assert [r.source for r in results] == ["b.md"]

    def test_expansion_merges_results(self, mock_svc):
        original = _make_result(source="a.md", chunk_index=0)
        expanded = _make_result(source="b.md", chunk_index=0)
        mock_svc.store.search.side_effect = [[original], [expanded]]
        mock_svc.embedder.embed.return_value = np.full(768, 0.1, dtype=np.float32)
        mock_svc.provider.chat.return_value = _text_result("kubernetes deployment internals")
        results = get_services().searcher.search("kubernetes deployment internals")
        assert len(results) == 2
        sources = {r.source for r in results}
        assert "a.md" in sources
        assert "b.md" in sources

    def test_expansion_deduplicates(self, mock_svc):
        same = _make_result(source="a.md", chunk_index=0)
        mock_svc.store.search.side_effect = [[same], [same]]
        mock_svc.embedder.embed.return_value = np.full(768, 0.1, dtype=np.float32)
        mock_svc.provider.chat.return_value = _text_result("kubernetes deployment internals")
        results = get_services().searcher.search("kubernetes deployment internals")
        assert len(results) == 1


class TestExpandQuery:
    _QUESTION_VEC = [0.1] * 768  # matches mock_svc.embedder default

    def test_returns_variants(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result(
            "explain how X works in detail\nexplain the purpose of X"
        )
        variants = _expand_query(
            get_services().searcher, "explain X in detail", self._QUESTION_VEC, []
        )
        assert len(variants) == 2
        for text, vec in variants:
            assert isinstance(text, str)
            assert len(vec) == 768

    def test_seeds_the_variants_with_the_search_seed(self, mock_svc):
        from lilbee.retrieval.query.expansion import SEARCH_SEED

        mock_svc.provider.chat.return_value = _text_result("explain how X works")
        get_services().searcher._llm_expand("explain X", 1)
        assert mock_svc.provider.chat.call_args.kwargs["options"]["seed"] == SEARCH_SEED

    def test_the_variants_skip_the_prompt_cache_of_the_engine(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("explain how X works")
        get_services().searcher._llm_expand("explain X", 1)
        assert mock_svc.provider.chat.call_args.kwargs["options"]["cache_prompt"] is False

    def test_a_seed_the_user_set_wins_over_the_search_seed(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("explain how X works")
        searcher = get_services().searcher
        seeded = searcher._config.model_copy(update={"seed": 7})
        with mock.patch.object(searcher, "_config", seeded):
            searcher._llm_expand("explain X", 1)
        assert mock_svc.provider.chat.call_args.kwargs["options"]["seed"] == 7

    def test_caps_at_three(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("A\nB\nC\nD\nE")
        variants = _expand_query(
            get_services().searcher, "explain how kubernetes pods schedule", self._QUESTION_VEC, []
        )
        assert len(variants) == 3

    def test_reasoning_parts_do_not_become_expansion_variants(self, mock_svc):
        """A reasoning chat model's reasoning must not become variants that
        get embedded and searched."""
        mock_svc.provider.chat.return_value = _text_result(
            "how do pods get scheduled\nkubernetes pod scheduling",
            "the user wants alternatives, let me consider",
        )
        variants = get_services().searcher._llm_expand("explain pod scheduling", 3)
        assert variants == ["how do pods get scheduled", "kubernetes pod scheduling"]

    def test_a_reply_with_no_answer_text_gives_no_variants(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("", "only reasoning")
        assert get_services().searcher._llm_expand("explain pod scheduling", 3) == []

    def test_strips_list_markers_from_variants(self, mock_svc):
        """Models number their output despite the prompt; '1.' must not reach
        the BM25 arm of the variant search."""
        mock_svc.provider.chat.return_value = _text_result(
            "1. first phrasing\n2) second phrasing\n- third phrasing"
        )
        variants = get_services().searcher._llm_expand("anything at all", 3)
        assert variants == ["first phrasing", "second phrasing", "third phrasing"]

    def test_expansion_turns_thinking_off(self, mock_svc):
        """The user's log: 9 of 18 completions in a day were expansion calls
        that produced zero variants. A reasoning model spends the whole cap
        reasoning, and the answer text has nothing to split into lines."""
        mock_svc.provider.chat.return_value = _text_result("A\nB")
        get_services().searcher._llm_expand("explain pod scheduling", 2)
        assert mock_svc.provider.chat.call_args.kwargs["options"]["think"] is False

    def test_returns_empty_on_error(self, mock_svc):
        mock_svc.provider.chat.side_effect = RuntimeError("no provider")
        assert (
            _expand_query(
                get_services().searcher,
                "explain how kubernetes pods schedule",
                self._QUESTION_VEC,
                [],
            )
            == []
        )

    def test_disabled_when_count_zero(self, mock_svc):
        cfg.query_expansion_count = 0
        assert _expand_query(get_services().searcher, "anything", self._QUESTION_VEC, []) == []
        cfg.query_expansion_count = 3

    def test_count_zero_still_runs_concept_expansion_when_enabled(self, mock_svc):
        # Regression: setting query_expansion_count=0 should not
        # short-circuit concept-graph expansion. Users who want an
        # off-switch for LLM expansion while keeping concept expansion
        # need this to stay live.
        old_count = cfg.query_expansion_count
        old_concept = cfg.concept_graph
        cfg.query_expansion_count = 0
        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.expand_query.return_value = ["kubernetes"]
        try:
            variants = _expand_query(get_services().searcher, "k8s", self._QUESTION_VEC, [])
            assert [text for text, _ in variants] == ["kubernetes"]
            mock_svc.provider.chat.assert_not_called()
        finally:
            cfg.query_expansion_count = old_count
            cfg.concept_graph = old_concept

    def test_count_zero_and_concepts_off_returns_empty(self, mock_svc):
        # Both off-switches should short-circuit before any LLM or
        # embedder calls.
        old = cfg.query_expansion_count
        cfg.query_expansion_count = 0
        try:
            assert _expand_query(get_services().searcher, "q", self._QUESTION_VEC, []) == []
            mock_svc.provider.chat.assert_not_called()
            mock_svc.embedder.embed_query_batch.assert_not_called()
        finally:
            cfg.query_expansion_count = old

    def test_returns_empty_on_non_string(self, mock_svc):
        _answer_stream(mock_svc, iter(["stream"]))
        assert (
            _expand_query(
                get_services().searcher, "kubernetes scheduling internals", self._QUESTION_VEC, []
            )
            == []
        )

    def test_skips_llm_for_short_query(self, mock_svc):
        # 1-token query is below the default threshold of 2, so LLM expansion
        # should not fire. Concept-graph is off in this test, so the result is [].
        mock_svc.provider.chat.return_value = _text_result("should not be reached")
        assert _expand_query(get_services().searcher, "k8s", self._QUESTION_VEC, []) == []
        mock_svc.provider.chat.assert_not_called()

    def test_skips_llm_at_threshold_boundary(self, mock_svc):
        # 2-token query == threshold; ≤ short_threshold means skip.
        mock_svc.provider.chat.return_value = _text_result("should not be reached")
        assert _expand_query(get_services().searcher, "k8s pods", self._QUESTION_VEC, []) == []
        mock_svc.provider.chat.assert_not_called()

    def test_runs_llm_above_threshold(self, mock_svc):
        # 3-token query > threshold; LLM expansion runs.
        mock_svc.provider.chat.return_value = _text_result("v one\nv two")
        variants = _expand_query(
            get_services().searcher, "kubernetes scheduling internals", self._QUESTION_VEC, []
        )
        assert len(variants) == 2
        mock_svc.provider.chat.assert_called_once()

    def test_counts_single_character_terms_for_short_query(self, mock_svc):
        # "R" is query content, so a 3-token query with a single-character
        # subject runs LLM expansion instead of skipping as short.
        mock_svc.provider.chat.return_value = _text_result("v one\nv two")
        variants = _expand_query(get_services().searcher, "R intro guide", self._QUESTION_VEC, [])
        assert len(variants) == 2
        mock_svc.provider.chat.assert_called_once()

    def test_long_cjk_question_runs_llm_expansion(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("v one\nv two")
        question = "委員会が承認した新しい保守計画の内容と実施時期について教えてください"
        variants = _expand_query(get_services().searcher, question, self._QUESTION_VEC, [])
        assert len(variants) == 2
        mock_svc.provider.chat.assert_called_once()

    def test_one_cjk_word_skips_llm_expansion(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("should not be reached")
        assert _expand_query(get_services().searcher, "猫", self._QUESTION_VEC, []) == []
        mock_svc.provider.chat.assert_not_called()

    def test_short_threshold_zero_disables_skip(self, mock_svc):
        old = cfg.expansion_short_query_tokens
        cfg.expansion_short_query_tokens = 0
        mock_svc.provider.chat.return_value = _text_result("v one\nv two")
        try:
            variants = _expand_query(get_services().searcher, "k8s", self._QUESTION_VEC, [])
            assert len(variants) == 2
            mock_svc.provider.chat.assert_called_once()
        finally:
            cfg.expansion_short_query_tokens = old

    def test_short_query_still_runs_concept_expansion(self, mock_svc):
        # Skip-LLM path must not short-circuit concept-graph expansion.
        old_concept = cfg.concept_graph
        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.expand_query.return_value = ["kubernetes"]
        try:
            variants = _expand_query(get_services().searcher, "k8s", self._QUESTION_VEC, [])
            assert [text for text, _ in variants] == ["kubernetes"]
            mock_svc.provider.chat.assert_not_called()
        finally:
            cfg.concept_graph = old_concept

    def test_batches_llm_variants_in_one_call(self, mock_svc):
        """LLM variants should embed via a single embed_query_batch call, not N embed calls."""
        mock_svc.provider.chat.return_value = _text_result(
            "variant one\nvariant two\nvariant three"
        )
        _expand_query(
            get_services().searcher, "kubernetes scheduling internals", self._QUESTION_VEC, []
        )
        assert mock_svc.embedder.embed_query_batch.call_count >= 1
        batch_call_args = mock_svc.embedder.embed_query_batch.call_args_list[0].args[0]
        assert len(batch_call_args) == 3
        # Single-shot embed must not be used for the variant loop.
        mock_svc.embedder.embed_query.assert_not_called()

    def test_batches_concept_expansion_separately(self, mock_svc):
        """Concept-graph variants embed through embed_batch too (separate call
        because they bypass guardrails and must come through after guardrails
        apply to LLM variants)."""
        old_concept = cfg.concept_graph
        cfg.concept_graph = True
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.expand_query.return_value = ["kubernetes", "scheduling"]
        mock_svc.provider.chat.return_value = _text_result("restate one\nrestate two")
        try:
            _expand_query(
                get_services().searcher, "kubernetes scheduling internals", self._QUESTION_VEC, []
            )
        finally:
            cfg.concept_graph = old_concept
        # Two sources (LLM + concepts) => exactly 2 batch calls.
        assert mock_svc.embedder.embed_query_batch.call_count == 2
        concept_batch = mock_svc.embedder.embed_query_batch.call_args_list[1].args[0]
        assert concept_batch == ["kubernetes", "scheduling"]


class TestFormattingHelpers:
    def test_cited_subset_maps_markers_in_order(self):
        sources = [_make_result(source="a.pdf"), _make_result(source="b.pdf")]
        assert [s.source for s in cited_subset("see [2], then [2] again", sources)] == ["b.pdf"]

    def test_cited_subset_empty_when_no_markers(self):
        assert cited_subset("no markers here", [_make_result()]) == []

    def test_cited_subset_ignores_out_of_range_markers(self):
        assert cited_subset("[5] does not exist", [_make_result()]) == []


class TestStreamingCitationFilter:
    """The streamed answer must never surface a model-generated Sources block,
    since lilbee appends its own authoritative one right after."""

    @staticmethod
    def _run(chunks: list[str]) -> tuple[str, StreamingCitationFilter]:
        f = StreamingCitationFilter()
        shown = "".join(f.feed(c) for c in chunks) + f.flush()
        return shown, f

    def test_passes_answer_without_a_citation_block_through_verbatim(self):
        shown, f = self._run(["The answer ", "is 42.\n\nMore ", "detail here."])
        assert shown == "The answer is 42.\n\nMore detail here."
        assert f.answer == "The answer is 42.\n\nMore detail here."

    def test_drops_a_trailing_sources_block(self):
        shown, f = self._run(["Grounded answer [1].", "\n\nSources:\n- made-up.pdf"])
        assert "made-up.pdf" not in shown
        assert "Sources:" not in shown
        assert shown.startswith("Grounded answer [1].")
        assert "made-up.pdf" not in f.answer

    def test_never_leaks_a_heading_split_across_chunks(self):
        # "References:" arrives one letter at a time, then its list.
        chunks = ["Body text.", "\n\nRef", "erences", ":", "\n- x.pdf", "\n- y.pdf"]
        shown, _ = self._run(chunks)
        assert "References" not in shown
        assert "x.pdf" not in shown
        assert shown.startswith("Body text.")

    def test_prose_after_a_heading_line_streams_through(self):
        # A heading the answer legitimately discusses is not a citation block:
        # no list follows, so the heading and its prose both reach the reader.
        chunks = ["The paper is structured simply.", "\n\nReferences:", "\nIt lists 40 works."]
        shown, f = self._run(chunks)
        assert "References:" in shown
        assert "It lists 40 works." in shown
        assert f.answer.endswith("It lists 40 works.")

    def test_dangling_heading_at_stream_end_is_dropped(self):
        # The model emitted a citation heading and stopped; showing it would put
        # a stray "Sources:" right above lilbee's authoritative block.
        shown, f = self._run(["Grounded answer [1].", "\n\nSources:\n"])
        assert "Sources" not in shown
        assert shown == "Grounded answer [1]."
        assert f.answer == "Grounded answer [1]."

    def test_drops_a_bold_sources_block(self):
        shown, f = self._run(["Grounded answer [1].", "\n\n**Sources:**\n- made-up.pdf"])
        assert "made-up.pdf" not in shown
        assert "Sources" not in shown
        assert shown.startswith("Grounded answer [1].")
        assert "made-up.pdf" not in f.answer

    def test_drops_a_dangling_bold_heading_at_stream_end(self):
        # The model emitted a bold citation heading and stopped; left in place it
        # would sit directly above lilbee's authoritative block as a second header.
        shown, f = self._run(["Grounded answer [1].", "\n\n**Sources:**\n"])
        assert "Sources" not in shown
        assert shown == "Grounded answer [1]."
        assert f.answer == "Grounded answer [1]."

    def test_drops_a_dangling_italic_heading_at_stream_end(self):
        shown, _f = self._run(["Grounded answer [1].", "\n\n*References:*"])
        assert "References" not in shown
        assert shown == "Grounded answer [1]."

    def test_drops_a_heading_with_colon_outside_the_emphasis(self):
        shown, _ = self._run(["Grounded answer [1].", "\n\n**Sources**:\n- made-up.pdf"])
        assert "made-up.pdf" not in shown
        assert "Sources" not in shown

    def test_bold_heading_split_across_chunks_never_leaks(self):
        chunks = ["Body text.", "\n\n**Sou", "rces:**", "\n- x.pdf"]
        shown, _ = self._run(chunks)
        assert "Sources" not in shown
        assert "x.pdf" not in shown
        assert shown.startswith("Body text.")

    def test_prose_after_a_bold_heading_line_streams_through(self):
        # A bold heading the answer legitimately discusses is not a citation
        # block: no list follows, so heading and prose both reach the reader.
        chunks = ["The paper is structured simply.", "\n\n**References:**", "\nIt lists 40 works."]
        shown, f = self._run(chunks)
        assert "**References:**" in shown
        assert "It lists 40 works." in shown
        assert f.answer.endswith("It lists 40 works.")

    def test_heading_is_held_not_shown_while_ambiguous(self):
        # Mid-stream, a bare heading must not be emitted until the next line
        # decides list (drop) versus prose (show).
        f = StreamingCitationFilter()
        assert f.feed("Answer.\n\nSources:\n") == "Answer."
        assert f.feed("- fake.pdf\n- other.pdf") == ""
        assert f.flush() == ""

    def test_holds_only_the_trailing_partial_line(self):
        # A completed line is released promptly (its newline waits with the next
        # line so a citation heading right after it can never leak); only the
        # final line is held until flush.
        f = StreamingCitationFilter()
        assert f.feed("first line\n") == "first line"
        assert f.feed("second line") == ""
        assert f.flush() == "\nsecond line"


class TestCitedSources:
    """bb-ky3: ask_raw exposes the answer's cited subset so JSON consumers get
    the same citation truth the string method computes."""

    def test_ask_raw_cited_sources_is_the_cited_subset(self, mock_svc):
        mock_svc.store.search.return_value = [
            _make_result(source="a.pdf", chunk="alpha", distance=0.1),
            _make_result(source="b.pdf", chunk="beta", distance=0.2),
        ]
        mock_svc.provider.chat.return_value = _text_result("As shown in [2].")
        result = get_services().searcher.ask_raw("q")
        assert len(result.sources) == 2
        assert [s.source for s in result.cited_sources] == ["b.pdf"]

    def test_ask_raw_cited_sources_empty_when_uncited(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result(chunk="alpha")]
        mock_svc.provider.chat.return_value = _text_result("No markers in this answer.")
        result = get_services().searcher.ask_raw("q")
        assert result.sources
        assert result.cited_sources == []

    def test_ask_stream_labels_a_crawled_page_with_its_stored_title(self, mock_svc):
        page = "_web/forum.example/how-to-grow~0123456789abcdef.md"
        mock_svc.store.search.return_value = [_make_result(source=page, chunk="alpha")]
        mock_svc.store.web_titles.return_value = {page: "How to grow tomatoes indoors"}
        _answer_stream(mock_svc, iter(["From ", "[1]."]))
        tokens = list(get_services().searcher.ask_stream("q"))
        combined = _shown(tokens)
        assert "1. [forum.example · How to grow tomatoes indoors](file://" in combined


class TestContextBudget:
    """bb-6kt: RAG sources are trimmed to fit num_ctx instead of overflow-erroring."""

    @pytest.fixture(autouse=True)
    def _restore_ctx(self):
        old = (cfg.num_ctx, cfg.chat_n_ctx_target)
        yield
        cfg.num_ctx, cfg.chat_n_ctx_target = old

    def test_trims_lowest_ranked_sources_to_fit(self, mock_svc):
        cfg.num_ctx = 1400
        results = [_make_result(source=f"{i}.pdf", chunk="x" * 300) for i in range(5)]
        kept = _fit(results)
        assert 0 < len(kept) < len(results)
        assert kept == results[: len(kept)]  # keeps the top-ranked prefix

    def test_fitted_context_survives_the_provider_that_enforces_the_window(self, mock_svc):
        """bb-e0np: retrieval must fit inside what the engine will actually accept.

        The fleet rejects a prompt above ``prompt_token_budget``; retrieval used
        to fit to a ceiling one margin higher, so a grounded turn assembled a
        prompt the engine refused with a 400 nothing downstream could fix.
        """
        from lilbee.providers.base import prompt_token_budget

        ctx = 2560
        cfg.num_ctx = ctx
        system, question = "sys " * 40, "q " * 20
        results = [_make_result(source=f"{i}.pdf", chunk="x" * 900) for i in range(5)]

        kept = _fit(results, system, question)

        assembled = (
            estimate_tokens(system)
            + estimate_tokens(question)
            + sum(estimate_tokens(r.chunk) for r in kept)
        )
        assert kept, "the top-ranked source is always kept"
        assert assembled <= prompt_token_budget(ctx), (
            f"assembled {assembled} tokens exceeds the provider ceiling "
            f"{prompt_token_budget(ctx)}; the engine would reject this turn"
        )

    def test_keeps_all_when_budget_ample(self, mock_svc):
        cfg.num_ctx = 100_000
        results = [_make_result(source=f"{i}.pdf", chunk="short") for i in range(5)]
        assert _fit(results) == results

    def test_keeps_top_source_even_if_alone_over_budget(self, mock_svc):
        cfg.num_ctx = 1
        results = [_make_result(source="big.pdf", chunk="x" * 9000), _make_result(source="b.pdf")]
        kept = _fit(results)
        assert len(kept) == 1

    def test_history_counts_against_the_budget(self, mock_svc):
        # Sized so both cases have room to differ: the budget now excludes the
        # provider's margin as well as its generation reserve, so a 1400-token
        # window leaves too little for anything but the always-kept top source.
        cfg.num_ctx = 3000
        results = [_make_result(source=f"{i}.pdf", chunk="x" * 1200) for i in range(5)]
        history = [{"role": "user", "content": "h" * 3000}]
        no_hist = _fit(results)
        with_hist = _fit(results, history=history)
        assert len(with_hist) < len(no_hist)

    def test_logs_when_trimming(self, mock_svc, caplog):
        cfg.num_ctx = 1400
        results = [_make_result(source=f"{i}.pdf", chunk="x" * 300) for i in range(5)]
        with caplog.at_level("INFO"):
            _fit(results)
        assert "to fit the model context window" in caplog.text

    def test_fit_skips_an_over_budget_chunk_for_a_later_fittable_one(self, mock_svc):
        """A small chunk ranked below a large one still fills the budget; the
        skipped chunk is reported as dropped, not silently lost."""
        searcher = get_services().searcher
        small, huge = "x" * 100, "x" * 9000
        results = [
            _make_result(source="a.pdf", chunk=small),
            _make_result(source="b.pdf", chunk=huge),
            _make_result(source="c.pdf", chunk=small),
        ]
        one = estimate_tokens(small) + _PER_SOURCE_TOKENS
        kept, used, dropped = searcher._fit_to_budget(results, one * 2)
        assert [r.source for r in kept] == ["a.pdf", "c.pdf"]
        assert [r.source for r in dropped] == ["b.pdf"]
        assert used == one * 2

    def test_finalize_reports_dropped_sources_on_the_context(self, mock_svc):
        """The shed chunks land on the context with their identities, so a
        caller can say what went in and what was trimmed."""
        cfg.num_ctx = 1400
        searcher = get_services().searcher
        results = [_make_result(source=f"{i}.pdf", chunk="x" * 300) for i in range(5)]
        rag = searcher._finalize_context(results, "q", None)
        kept = {r.source for r in rag.results}
        dropped = {r.source for r in rag.dropped or []}
        assert dropped, "a tight budget must shed sources and say so"
        assert kept.isdisjoint(dropped)
        assert kept | dropped == {f"{i}.pdf" for i in range(5)}


class TestNeighborExpansion:
    """Selected chunks widen with adjacent same-source chunks at answer time."""

    def test_off_by_default_never_touches_neighbors(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result(chunk="core text")]
        mock_svc.provider.chat.return_value = _text_result("answer")
        result = get_services().searcher.ask_raw("q")
        assert result.sources[0].chunk == "core text"
        mock_svc.store.get_chunks_by_indices.assert_not_called()

    def test_widens_the_passage_and_the_prompt(self, mock_svc):
        cfg.neighbor_expansion = 1
        center = "core overlap padding text closing overlap padding"
        mock_svc.store.search.return_value = [_make_result(chunk=center, chunk_index=2)]
        mock_svc.store.get_chunks_by_indices.return_value = [
            _make_result(chunk="before core overlap padding", chunk_index=1),
            _make_result(chunk="closing overlap padding after", chunk_index=3),
        ]
        mock_svc.provider.chat.return_value = _text_result("answer")
        result = get_services().searcher.ask_raw("q")
        widened = "before core overlap padding text closing overlap padding after"
        assert result.sources[0].chunk == widened
        assert result.sources[0].chunk_index == 2
        prompt = mock_svc.provider.chat.call_args[0][0][-1]["content"]
        assert widened in prompt

    def test_tight_budget_sheds_expansion_never_the_original(self, mock_svc):
        cfg.neighbor_expansion = 1
        cfg.num_ctx = 1200
        mock_svc.store.search.return_value = [_make_result(chunk="x" * 300, chunk_index=2)]
        mock_svc.store.get_chunks_by_indices.return_value = [
            _make_result(chunk="y" * 300, chunk_index=1),
            _make_result(chunk="z" * 300, chunk_index=3),
        ]
        mock_svc.provider.chat.return_value = _text_result("answer")
        result = get_services().searcher.ask_raw("q")
        assert result.sources[0].chunk == "x" * 300

    def test_overflow_retry_sheds_expansion_not_an_original(self, mock_svc):
        """On the context-overflow retry the tighter refit must start from the
        pre-widen originals, so it sheds a chunk's neighbor filler before it
        drops a whole lower-ranked original chunk."""
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        cfg.neighbor_expansion = 1
        cfg.num_ctx = 4096
        mock_svc.provider.served_chat_ctx.return_value = None
        a = _make_result(source="a.pdf", chunk="a" * 300, chunk_index=2, distance=0.1)
        b = _make_result(source="b.pdf", chunk="b" * 300, chunk_index=0, distance=0.2)
        mock_svc.store.search.return_value = [a, b]

        def neighbors(source, source_type, indices):
            if source == "a.pdf":
                return [
                    _make_result(source="a.pdf", chunk="n" * 3000, chunk_index=1),
                    _make_result(source="a.pdf", chunk="m" * 3000, chunk_index=3),
                ]
            return []

        mock_svc.store.get_chunks_by_indices.side_effect = neighbors
        _answer_stream(
            mock_svc,
            ProviderError("overflow", kind=ProviderErrorKind.CONTEXT_OVERFLOW),
            _text_result("fits now"),
        )
        result = get_services().searcher.ask_raw("q")
        assert len(_calls_beyond_intent(mock_svc)) == 2
        # The lower-ranked original b.pdf must survive; only a.pdf's expansion sheds.
        assert {r.source for r in result.sources} == {"a.pdf", "b.pdf"}

    def test_widened_prompt_still_fits_the_provider_ceiling(self, mock_svc):
        """Widening runs after the budget fit, so it must budget against the same
        provider ceiling: the assembled widened prompt must not exceed
        prompt_token_budget, and expansion must actually happen (non-vacuous)."""
        from lilbee.providers.base import prompt_token_budget

        ctx = 4096
        cfg.neighbor_expansion = 1
        cfg.num_ctx = ctx
        mock_svc.provider.served_chat_ctx.return_value = None
        mock_svc.store.get_chunks_by_indices.return_value = [
            _make_result(chunk="b" * 3000, chunk_index=1, page_start=2, page_end=2),
            _make_result(chunk="a" * 3000, chunk_index=3, page_start=4, page_end=4),
        ]
        system, question = "sys " * 40, "q " * 20
        base = [_make_result(chunk="c" * 1500, chunk_index=2, page_start=3, page_end=3)]

        searcher = get_services().searcher
        budget = searcher._context_budget(system, question, None, 1.0)
        fitted, used, _ = searcher._fit_to_budget(base, budget)
        widened = searcher._widen_with_neighbors(fitted, max(0, budget - used))

        # Non-vacuous: at least one neighbor was actually merged in.
        assert widened[0].chunk != "c" * 1500
        assembled = (
            estimate_tokens(system)
            + estimate_tokens(question)
            + sum(estimate_tokens(r.chunk) + _PER_SOURCE_TOKENS for r in widened)
            + _CONTEXT_TEMPLATE_TOKENS
        )
        assert assembled <= prompt_token_budget(ctx), (
            f"widened prompt {assembled} tokens exceeds provider ceiling {prompt_token_budget(ctx)}"
        )


class TestAskRaw:
    def test_returns_structured_result(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result(chunk="oil is 5 quarts")]
        mock_svc.provider.chat.return_value = _text_result("5 quarts.")
        result = get_services().searcher.ask_raw("oil capacity?")
        assert result.answer == "5 quarts."
        assert len(result.sources) == 1
        assert result.sources[0].source == "test.pdf"

    def test_ask_raw_reports_dropped_sources(self, mock_svc):
        """A tight budget sheds sources; the answer names what it dropped."""
        cfg.num_ctx = 1400
        # Distinct text per source: identical chunks collapse in near-identical
        # dedup before the budget fit ever sees them.
        mock_svc.store.search.return_value = [
            _make_result(source=f"{i}.pdf", chunk=chr(ord("a") + i) * 300) for i in range(5)
        ]
        mock_svc.provider.chat.return_value = _text_result("answer")
        result = get_services().searcher.ask_raw("q")
        kept = {r.source for r in result.sources}
        dropped = {r.source for r in result.dropped_sources}
        assert dropped, "a tight budget must shed sources and say so"
        assert kept.isdisjoint(dropped)
        assert kept | dropped == {f"{i}.pdf" for i in range(5)}

    def test_a_source_only_named_in_the_models_own_block_is_not_cited(self, mock_svc):
        """cited_sources is the grounding signal JSON callers read, so it must
        reflect what the answer used, not what the model echoed back. A model
        that ends with its own Sources list naming every retrieved file would
        otherwise mark all of them cited."""
        mock_svc.store.search.return_value = [
            _make_result(source="used.pdf", chunk="oil is 5 quarts"),
            _make_result(source="never-used.pdf", chunk="unrelated"),
        ]
        mock_svc.provider.chat.return_value = _text_result(
            "The engine holds 5 quarts, see used.pdf.\n\nSources:\n- used.pdf\n- never-used.pdf"
        )
        result = get_services().searcher.ask_raw("oil capacity?")
        assert [s.source for s in result.cited_sources] == ["used.pdf"]

    def test_no_results_returns_grounded_refusal(self, mock_svc):
        """Zero RAG hits in RAG mode return a grounded refusal instead of
        free-wheeling on the model's parametric knowledge (bb-0i0). No answer call
        is made, and sources stay empty."""
        mock_svc.store.search.return_value = []
        result = get_services().searcher.ask_raw("anything")
        assert result.answer == GROUNDED_REFUSAL
        assert result.sources == []
        assert result.cited_sources == []
        assert _calls_beyond_intent(mock_svc) == []

    def test_empty_library_returns_add_content_guidance(self, mock_svc):
        """With nothing indexed, ask_raw points the user at adding content
        instead of the grounded refusal (which implies a search happened). The
        store is never searched and the model is never called."""
        mock_svc.store.has_chunks.return_value = False
        result = get_services().searcher.ask_raw("say hello")
        assert result.answer == EMPTY_LIBRARY
        assert result.sources == []
        mock_svc.store.search.assert_not_called()
        mock_svc.provider.chat.assert_not_called()

    @pytest.mark.parametrize(
        ("names", "answer"),
        [
            (
                ["bees.md"],
                "Nothing is indexed: 1 document failed to ingest. "
                "Run `lilbee status` to see why, then ask again.",
            ),
            (
                ["bees.md", "ants.md", "wasps.md"],
                "Nothing is indexed: 3 documents failed to ingest. "
                "Run `lilbee status` to see why, then ask again.",
            ),
        ],
    )
    def test_empty_library_after_failed_ingests_names_the_failures(self, mock_svc, names, answer):
        """Documents held out as failed are counted in the answer, which points at the
        command that lists each reason; the store is not searched and the model is not called."""
        mock_svc.store.has_chunks.return_value = False
        mock_svc.store.held_records.return_value = {
            name: HeldRecord(HeldOut.FAILED, "h", "dimension mismatch") for name in names
        }
        result = get_services().searcher.ask_raw("what do bees eat?")
        assert result.answer == answer
        assert result.sources == []
        mock_svc.store.search.assert_not_called()
        mock_svc.provider.chat.assert_not_called()

    def test_empty_library_counts_only_failed_holds(self, mock_svc):
        """A path the user removed is not a failed ingest: the guidance stays when the only
        held records are removals, and the failed one alone is counted."""
        mock_svc.store.has_chunks.return_value = False
        mock_svc.store.held_records.return_value = {
            "gone.md": HeldRecord(HeldOut.REMOVED, "h", "removed"),
        }
        assert get_services().searcher.ask_raw("hi").answer == EMPTY_LIBRARY
        mock_svc.store.held_records.return_value = {
            "gone.md": HeldRecord(HeldOut.REMOVED, "h", "removed"),
            "bees.md": HeldRecord(HeldOut.FAILED, "h", "dimension mismatch"),
        }
        assert "1 document failed" in get_services().searcher.ask_raw("hi").answer

    def test_real_store_with_failed_holds_answers_with_the_failure_count(self):
        """Holds written by the sync's own writer reach the answer through the real store."""
        from tests._held import hold_failed
        from tests.conftest import make_mock_services

        set_services(make_mock_services(store=Store(cfg)))
        hold_failed({"bees.md": "h1", "ants.md": "h2"}, reason="dimension mismatch")
        answer = get_services().searcher.pre_retrieval_answer("what do bees eat?")
        assert answer is not None
        assert "2 documents failed to ingest" in answer

    @pytest.mark.parametrize(
        ("held", "answer"),
        [
            pytest.param(
                {
                    "b.txt": HeldRecord(HeldOut.RETRY, "h", "the engine is down"),
                    "a.txt": HeldRecord(HeldOut.RETRY, "h", "the engine timed out"),
                },
                "Nothing is indexed: 2 documents failed to ingest. "
                "The error was: the engine timed out. Run `lilbee sync` to try again.",
                id="retries-name-the-first-cause",
            ),
            pytest.param(
                {
                    "a.md": HeldRecord(HeldOut.FAILED, "h", "dimension mismatch"),
                    "b.txt": HeldRecord(HeldOut.RETRY, "h", "the engine is down"),
                    "gone.md": HeldRecord(HeldOut.REMOVED, "h", "removed"),
                },
                "Nothing is indexed: 2 documents failed to ingest. "
                "The error was: the engine is down. Run `lilbee sync` to try again. "
                "Run `lilbee status` to see why the others failed.",
                id="counted-with-the-held-failures-and-pointing-at-status",
            ),
        ],
    )
    def test_retried_files_are_counted_and_their_cause_named(self, mock_svc, held, answer):
        """A retry adds its file to the count and names its cause; a held failure keeps status."""
        mock_svc.store.has_chunks.return_value = False
        mock_svc.store.held_records.return_value = held
        assert (
            full_text(get_services().searcher.pre_retrieval_answer("what do bees eat?")) == answer
        )

    def test_retried_files_do_not_hide_an_indexed_library(self, mock_svc):
        mock_svc.store.has_chunks.return_value = True
        mock_svc.store.held_records.return_value = {
            "a.txt": HeldRecord(HeldOut.RETRY, "h", "the engine is down")
        }
        assert get_services().searcher.pre_retrieval_answer("what do bees eat?") is None

    def test_failed_ingests_do_not_hide_an_indexed_library(self, mock_svc):
        """A failed file beside indexed content leaves the question to retrieval."""
        mock_svc.store.has_chunks.return_value = True
        mock_svc.store.held_records.return_value = {
            "bees.md": HeldRecord(HeldOut.FAILED, "h", "dimension mismatch"),
        }
        assert get_services().searcher.pre_retrieval_answer("what do bees eat?") is None

    def test_ask_raw_with_history(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.return_value = _text_result("answer")
        history = [{"role": "user", "content": "prev"}]
        get_services().searcher.ask_raw("new q", history=history)
        messages = mock_svc.provider.chat.call_args[0][0]
        assert len(messages) == 3  # system + history + user

    def test_ask_raw_leaves_the_reasoning_out_of_the_answer(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.return_value = _text_result("The answer is 42.", "reasoning")
        result = get_services().searcher.ask_raw("question")
        assert "reasoning" not in result.answer
        assert result.answer == "The answer is 42."

    def test_ask_raw_shows_the_reasoning_as_plain_text_when_show_reasoning(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.return_value = _text_result("The answer is 42.", "reasoning")
        old = cfg.show_reasoning
        cfg.show_reasoning = True
        try:
            result = get_services().searcher.ask_raw("question")
            assert result.answer.startswith("reasoning")
            assert "The answer is 42." in result.answer
            assert "<think>" not in result.answer
        finally:
            cfg.show_reasoning = old


def _shown(events, *, reasoning: bool = True) -> str:
    """The text a reader of an ``ask_stream`` sees: each token, then the Sources block
    the ``AnswerSources`` event renders under the answer, as the CLI and TUI show it."""
    from lilbee.retrieval.reasoning import RetrievalNotice

    shown = answer = ""
    for event in events:
        if isinstance(event, RetrievalNotice):
            continue
        if isinstance(event, AnswerSources):
            shown += event.block(answer)
        elif event.is_reasoning:
            shown += event.content if reasoning else ""
        else:
            answer += event.content
            shown += event.content
    return shown


class TestAskStream:
    def test_yields_tokens_then_citations(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        _answer_stream(mock_svc, iter(["Hello", " world"]))
        stream_tokens = list(get_services().searcher.ask_stream("test"))
        combined = _shown(stream_tokens)
        assert "Hello world" in combined
        assert "Sources:" in combined

    def test_the_sources_come_last_as_one_typed_event_never_as_text(self, mock_svc):
        """The answer's Sources list is data the reader renders, so it can be saved
        apart from the answer text: no token carries it."""
        from lilbee.retrieval.query.searcher import StreamToken

        r1 = _make_result(source="a.pdf", chunk="oil", chunk_index=0)
        r2 = _make_result(source="b.pdf", chunk="gas", chunk_index=1)
        mock_svc.store.search.return_value = [r1, r2]
        mock_svc.store.web_titles.return_value = {}
        _answer_stream(mock_svc, iter(["Oil [2]."]))
        events = list(get_services().searcher.ask_stream("q"))
        assert isinstance(events[-1], AnswerSources)
        assert all(isinstance(e, StreamToken) for e in events[:-1])
        assert not any("Sources:" in e.content for e in events[:-1])
        assert events[-1].refs() == [
            SourceRef("a.pdf", "a.pdf", 1, "page 1", SourceType.DOCUMENT),
            SourceRef("b.pdf", "b.pdf", 2, "page 1", SourceType.DOCUMENT),
        ]

    def test_a_context_without_results_streams_the_answer_and_no_sources(self, mock_svc):
        from lilbee.retrieval.query.searcher import RagContext

        searcher = get_services().searcher
        _answer_stream(mock_svc, iter(["Plain answer."]))
        empty = RagContext([], [{"role": "user", "content": "q"}])
        with mock.patch.object(searcher, "build_rag_context", return_value=empty):
            events = list(searcher.ask_stream("q"))
        assert _shown(events) == "Plain answer."
        assert not any(isinstance(e, AnswerSources) for e in events)

    def test_an_answer_with_no_sources_has_no_sources_block(self):
        assert AnswerSources([], {}).block("Oil.") == ""

    def test_model_sources_block_is_suppressed_leaving_one_authoritative_list(self, mock_svc):
        """A model that appends its own Sources block must not double up with
        lilbee's: the streamed output carries exactly one Sources block and none
        of the model's invented source lines."""
        mock_svc.store.search.return_value = [_make_result(source="real.pdf", chunk="alpha")]
        _answer_stream(mock_svc, iter(["Grounded answer [1].", "\n\nSources:\n- invented.pdf"]))
        combined = _shown(get_services().searcher.ask_stream("test"))
        assert combined.count("Sources:") == 1
        assert "invented.pdf" not in combined
        assert "real.pdf" in combined
        assert "Grounded answer [1]." in combined

    def test_empty_results_streams_grounded_refusal(self, mock_svc):
        """Zero RAG hits stream a single grounded-refusal token, no Sources block,
        and make no answer call (bb-0i0)."""
        mock_svc.store.search.return_value = []
        stream_tokens = list(get_services().searcher.ask_stream("anything"))
        combined = "".join(st.content for st in stream_tokens)
        assert combined == GROUNDED_REFUSAL
        assert "Sources:" not in combined
        assert _calls_beyond_intent(mock_svc) == []

    def test_empty_library_streams_add_content_guidance(self, mock_svc):
        """With nothing indexed, the stream yields the empty-library guidance as a
        single token, no Sources block, and never calls the model."""
        mock_svc.store.has_chunks.return_value = False
        stream_tokens = list(get_services().searcher.ask_stream("say hello"))
        combined = "".join(st.content for st in stream_tokens)
        assert combined == EMPTY_LIBRARY
        assert "Sources:" not in combined
        mock_svc.provider.chat.assert_not_called()

    def test_ask_stream_with_history(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        _answer_stream(mock_svc, iter(["response"]))
        history = [
            {"role": "user", "content": "previous question"},
            {"role": "assistant", "content": "previous answer"},
        ]
        list(get_services().searcher.ask_stream("new question", history=history))
        messages = mock_svc.provider.chat.call_args[0][0]
        assert len(messages) == 4
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == "previous question"

    @pytest.mark.parametrize(
        ("chunks", "before_sources"),
        [
            (["Try:\n\n```python\n", "x = 1"], "```python\nx = 1\n```\n\nSources:\n"),
            (["```\nx\n```\n", "done"], "```\nx\n```\ndone\n\nSources:\n"),
            (["Look\n\n```\nSources"], "Look\n\n```\n```\n\nSources:\n"),
        ],
        ids=["cut-off", "balanced", "held-back-tail"],
    )
    def test_the_sources_list_starts_outside_any_code_block(self, mock_svc, chunks, before_sources):
        mock_svc.store.search.return_value = [_make_result()]
        _answer_stream(mock_svc, iter(chunks))
        tokens = get_services().searcher.ask_stream("test")
        combined = _shown(tokens, reasoning=False)
        assert before_sources in combined
        assert combined.count("```") == 2

    def test_skips_empty_tokens(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        _answer_stream(mock_svc, iter(["", "data"]))
        stream_tokens = list(get_services().searcher.ask_stream("test"))
        non_source = [st for st in stream_tokens if not isinstance(st, AnswerSources)]
        assert non_source
        assert all(st.content != "" for st in non_source)

    def test_reasoning_stripped_by_default(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        _answer_stream(mock_svc, iter([ReasoningDelta("reasoning"), "answer"]))
        stream_tokens = list(get_services().searcher.ask_stream("test"))
        # Only inspect the model-answer tokens; the trailing Sources event names
        # absolute paths that may coincidentally contain the test name.
        body_tokens = [
            st.content
            for st in stream_tokens
            if not isinstance(st, AnswerSources) and not st.is_reasoning
        ]
        combined = "".join(body_tokens)
        assert "reasoning" not in combined
        assert "answer" in combined


class TestGenerationOptions:
    def test_ask_raw_passes_options(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.return_value = _text_result("answer")
        opts = {"temperature": 0.3, "seed": 42}
        get_services().searcher.ask_raw("q", options=opts)
        assert mock_svc.provider.chat.call_args[1]["options"] == opts

    def test_ask_raw_defaults_to_cfg_options(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.return_value = _text_result("answer")
        cfg.temperature = 0.7
        cfg.seed = None
        cfg.top_p = None
        cfg.top_k_sampling = None
        cfg.repeat_penalty = None
        cfg.num_ctx = None
        cfg.max_tokens = None
        try:
            get_services().searcher.ask_raw("q")
            assert mock_svc.provider.chat.call_args[1]["options"] == {"temperature": 0.7}
        finally:
            cfg.temperature = None
            cfg.max_tokens = None

    def test_ask_raw_sends_no_answer_cap_by_default(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.return_value = _text_result("answer")
        cfg.temperature = 0.7
        try:
            get_services().searcher.ask_raw("q")
            assert mock_svc.provider.chat.call_args[1]["options"] == {"temperature": 0.7}
        finally:
            cfg.temperature = None

    def test_ask_raw_sends_the_user_answer_cap(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.return_value = _text_result("answer")
        cfg.max_tokens = 2048
        try:
            get_services().searcher.ask_raw("q")
            assert mock_svc.provider.chat.call_args[1]["options"]["num_predict"] == 2048
        finally:
            cfg.max_tokens = None

    def test_ask_stream_passes_options(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        _answer_stream(mock_svc, iter(["token"]))
        opts = {"temperature": 0.1}
        list(get_services().searcher.ask_stream("q", options=opts))
        assert mock_svc.provider.chat.call_args[1]["options"] == opts

    def test_ask_raw_empty_options_passes_none(self, mock_svc):
        """When cfg has no generation options set, passes None to provider."""
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.return_value = _text_result("answer")
        cfg.temperature = None
        cfg.top_p = None
        cfg.top_k_sampling = None
        cfg.repeat_penalty = None
        cfg.num_ctx = None
        cfg.seed = None
        cfg.max_tokens = None
        get_services().searcher.ask_raw("q")
        assert mock_svc.provider.chat.call_args[1]["options"] is None


class TestAskStreamReasoning:
    def test_shown_reasoning_passes_the_citation_filter(self, mock_svc, monkeypatch):
        monkeypatch.setattr(cfg, "show_reasoning", True)
        mock_svc.store.search.return_value = [_make_result()]
        _answer_stream(mock_svc, iter([ReasoningDelta("Sources:"), "answer"]))
        events = list(get_services().searcher.ask_stream("test"))
        assert [e.content for e in events if getattr(e, "is_reasoning", False)] == ["Sources:"]


class TestAskStreamError:
    def test_stream_handles_disconnect(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]

        def failing_stream():
            yield "partial"
            raise ConnectionError("lost connection")

        _answer_stream(mock_svc, failing_stream())
        stream_tokens = list(get_services().searcher.ask_stream("test"))
        combined = _shown(stream_tokens)
        assert "partial" in combined
        assert "Connection lost" in combined

    def test_every_answer_token_is_marked_as_no_reasoning(self, mock_svc):
        from lilbee.retrieval.query.searcher import StreamToken

        mock_svc.store.search.return_value = [_make_result()]

        def failing_stream():
            yield "line one\nline two"
            raise ConnectionError("lost connection")

        _answer_stream(mock_svc, failing_stream())
        tokens = [
            event
            for event in get_services().searcher.ask_stream("test")
            if isinstance(event, StreamToken)
        ]
        # The shown line, the lost-connection notice and the released tail.
        assert [("line one" in t.content, "Connection lost" in t.content) for t in tokens][:2] == [
            (True, False),
            (False, True),
        ]
        assert "line two" in tokens[-1].content
        assert len(tokens) == 3
        assert all(t.is_reasoning is False for t in tokens)


@pytest.fixture
def _disable_pre_chat_llm_calls():
    """Pin ``query_expansion_count`` and ``hyde`` so RAG setup doesn't burn provider.chat calls."""
    snapshot_expand = cfg.query_expansion_count
    snapshot_hyde = cfg.hyde
    cfg.query_expansion_count = 0
    cfg.hyde = False
    yield
    cfg.query_expansion_count = snapshot_expand
    cfg.hyde = snapshot_hyde


class TestProviderError:
    """ProviderError from the provider should propagate."""

    def test_ask_raw_provider_error(self, mock_svc):
        from lilbee.providers.base import ProviderError

        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.side_effect = ProviderError("model 'bad' not found")
        with pytest.raises(ProviderError, match="not found"):
            get_services().searcher.ask_raw("hello")

    def test_ask_stream_provider_error(self, mock_svc):
        from lilbee.providers.base import ProviderError

        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.side_effect = ProviderError("model 'bad' not found")
        with pytest.raises(ProviderError, match="not found"):
            list(get_services().searcher.ask_stream("hello"))

    def test_ask_stream_provider_error_mid_stream(self, mock_svc):
        """ProviderError raised during iteration should propagate."""
        from lilbee.providers.base import ProviderError

        mock_svc.store.search.return_value = [_make_result()]

        def failing_mid_stream():
            yield "partial"
            raise ProviderError("model 'bad' not found")

        _answer_stream(mock_svc, failing_mid_stream())
        with pytest.raises(ProviderError, match="not found"):
            list(get_services().searcher.ask_stream("hello"))


class TestApplyGuardrails:
    def test_rejects_orthogonal_variant(self, mock_svc):
        question_vec = [1.0, 0.0, 0.0]
        variants = [("related rephrase", [0.9, 0.1, 0.0]), ("drifted", [0.0, 1.0, 0.0])]
        result = get_services().searcher._apply_guardrails(variants, question_vec)
        texts = [text for text, _ in result]
        assert "drifted" not in texts
        assert "related rephrase" in texts

    def test_keeps_near_duplicate(self, mock_svc):
        question_vec = [1.0, 0.0, 0.0]
        variants = [("same topic", [0.95, 0.05, 0.0])]
        result = get_services().searcher._apply_guardrails(variants, question_vec)
        assert len(result) == 1

    def test_returns_all_when_disabled(self, mock_svc):
        cfg.expansion_guardrails = False
        try:
            variants = [("drifted", [0.0, 1.0, 0.0])]
            result = get_services().searcher._apply_guardrails(variants, [1.0, 0.0, 0.0])
            assert result == variants
        finally:
            cfg.expansion_guardrails = True

    def test_respects_configurable_threshold(self, mock_svc):
        # Cosine = 0.6; passes at default 0.5 but not at 0.8.
        question_vec = [1.0, 0.0]
        variants = [("borderline", [0.6, 0.8])]
        searcher = get_services().searcher
        cfg.expansion_similarity_threshold = 0.5
        assert len(searcher._apply_guardrails(variants, question_vec)) == 1
        cfg.expansion_similarity_threshold = 0.8
        assert searcher._apply_guardrails(variants, question_vec) == []

    def test_empty_variants(self, mock_svc):
        assert get_services().searcher._apply_guardrails([], [1.0, 0.0, 0.0]) == []


class TestGreedyCover:
    def test_picks_by_idf_gain_without_relevance_weights(self):
        from lilbee.retrieval.query.dedup import _greedy_cover

        chunk_tokens = [{"alpha"}, {"beta"}]
        picked = _greedy_cover(chunk_tokens, {"alpha", "beta"}, {"alpha": 1.0, "beta": 2.0}, 1)
        assert picked == [1]

    def test_budget_above_chunk_count_returns_every_chunk_in_retrieval_order(self):
        from lilbee.retrieval.query.dedup import _greedy_cover

        chunk_tokens = [{"alpha"}, {"unrelated"}, {"other"}]
        picked = _greedy_cover(chunk_tokens, {"alpha"}, {"alpha": 1.0}, 10, [1.0, 1.0, 1.0])
        assert picked == [0, 1, 2]


class TestSelectContext:
    @pytest.mark.parametrize(
        ("question", "texts", "subject"),
        [
            (
                "東京の人口は何人ですか",
                [
                    "図書館は朝九時に開館します",
                    "委員会は予算を確認しました",
                    "大阪の天気は晴れでした",
                    "料理の温度を変えます",
                    "東京の人口は約1400万人です",
                ],
                "東京",
            ),
            (
                "北京的人口是多少",
                [
                    "图书馆早上九点开门",
                    "委员会审查了预算",
                    "上海的天气很好",
                    "烤箱温度需要调整",
                    "北京的人口约为2189万人",
                ],
                "北京",
            ),
        ],
    )
    def test_prefers_the_chunk_naming_a_cjk_subject(self, mock_svc, question, texts, subject):
        chunks = [_make_result(chunk=text, source=f"{i}.md") for i, text in enumerate(texts)]
        result = get_services().searcher.select_context(chunks, question, max_sources=2)
        assert any(subject in r.chunk for r in result)

    def test_selects_covering_chunks(self, mock_svc):
        chunks = [
            _make_result(chunk="kubernetes deployment guide", source="a.md"),
            _make_result(chunk="kubernetes networking setup", source="b.md"),
            _make_result(chunk="deployment automation tools", source="c.md"),
        ]
        result = get_services().searcher.select_context(
            chunks, "kubernetes deployment networking", max_sources=2
        )
        assert len(result) == 2
        texts = " ".join(r.chunk for r in result)
        assert "networking" in texts  # distinctive term must be covered

    def test_passes_through_when_under_max(self, mock_svc):
        chunks = [_make_result(chunk="only one")]
        result = get_services().searcher.select_context(chunks, "anything", max_sources=5)
        assert len(result) == 1

    def test_empty_query_returns_top_n(self, mock_svc):
        chunks = [_make_result(chunk=f"chunk {i}") for i in range(10)]
        result = get_services().searcher.select_context(chunks, "", max_sources=3)
        assert len(result) == 3

    def test_all_zero_weight_falls_back_to_top_n(self, mock_svc):
        # Every chunk contains both question terms → IDF is zero for both →
        # no term adds any weight → fall back to top-N by retrieval order.
        chunks = [
            _make_result(chunk="alpha beta gamma delta", source="a.md"),
            _make_result(chunk="alpha beta gamma delta", source="b.md"),
            _make_result(chunk="alpha beta gamma delta", source="c.md"),
            _make_result(chunk="alpha beta gamma delta", source="d.md"),
            _make_result(chunk="alpha beta gamma delta", source="e.md"),
        ]
        result = get_services().searcher.select_context(
            chunks, "alpha beta gamma delta", max_sources=3
        )
        assert len(result) == 3

    def test_fills_budget_with_retrieval_order(self, mock_svc):
        # The distinctive term pulls b.md first; the remaining slot is
        # filled from the top of the retrieval order (a.md), not another
        # duplicate. Final ordering is retrieval-stable.
        chunks = [
            _make_result(chunk="kafka rebalance broker", source="a.md"),
            _make_result(chunk="kafka streams consumer group rebalance", source="b.md"),
            _make_result(chunk="kafka broker replication", source="c.md"),
        ]
        result = get_services().searcher.select_context(
            chunks, "kafka consumer group", max_sources=2
        )
        assert len(result) == 2
        sources = [r.source for r in result]
        assert "b.md" in sources  # cover pick
        assert sources == sorted(sources)

    def test_rerank_scores_make_reranked_order_authoritative(self, mock_svc):
        # The top reranked chunk shares no query terms; set cover would drop it.
        chunks = [
            _make_result(chunk="grounding upgrade big three", source="fix.md", rerank_score=0.9),
            _make_result(chunk="radio resets at idle", source="radio.md", rerank_score=0.5),
            _make_result(chunk="headlights dim at idle", source="lights.md", rerank_score=0.4),
            _make_result(chunk="battery health log", source="battery.md", rerank_score=0.2),
        ]
        result = get_services().searcher.select_context(
            chunks, "radio resets headlights dim", max_sources=2
        )
        assert [r.source for r in result] == ["fix.md", "radio.md"]

    def test_partially_scored_results_keep_reranked_order(self, mock_svc):
        # Remainder chunks beyond the rerank candidate cap carry no score.
        chunks = [
            _make_result(chunk="alpha", source="a.md", rerank_score=0.9),
            _make_result(chunk="beta", source="b.md", rerank_score=0.8),
            _make_result(chunk="gamma", source="c.md"),
        ]
        result = get_services().searcher.select_context(chunks, "alpha beta gamma", max_sources=2)
        assert [r.source for r in result] == ["a.md", "b.md"]

    def test_hyphenated_phrase_splits_into_tokens(self, mock_svc):
        # Regression: the old tokenizer would strip the hyphens and
        # collapse "state-of-the-art" into one meaningless 14-char
        # token that matched nothing. The new regex-split tokenizer
        # treats every run of non-alnum characters as a boundary.
        chunks = [
            _make_result(chunk="state of the art benchmarks", source="a.md"),
            _make_result(chunk="unrelated monitoring setup", source="b.md"),
        ]
        result = get_services().searcher.select_context(
            chunks, "state-of-the-art benchmarks", max_sources=1
        )
        assert len(result) == 1
        assert result[0].source == "a.md"

    def test_single_character_subject_selects_naming_chunk(self, mock_svc):
        chunks = [
            _make_result(chunk="Python programming tutorial", source="a.md"),
            _make_result(chunk="R programming guide", source="b.md"),
            _make_result(chunk="unrelated filler words here", source="c.md"),
        ]
        result = get_services().searcher.select_context(
            chunks, "What about R programming?", max_sources=1
        )
        assert [r.source for r in result] == ["b.md"]

    def test_hyphenated_identifier_selects_naming_chunk(self, mock_svc):
        chunks = [
            _make_result(chunk="the reimbursement was issued yesterday", source="a.md"),
            _make_result(chunk="the W-2 was issued in January", source="b.md"),
            _make_result(chunk="unrelated filler words here", source="c.md"),
        ]
        result = get_services().searcher.select_context(
            chunks, "When was the W-2 issued?", max_sources=1
        )
        assert [r.source for r in result] == ["b.md"]

    def test_capped_fragment_loses_to_distinctive_term(self, mock_svc):
        # The contraction splinter "s" is exactly as rare as "deploy", so its
        # raw IDF ties; only the single-character cap breaks the tie. The
        # noise chunk ranks first so a tie would select it.
        chunks = [
            _make_result(chunk="model's readme guide", source="noise.md"),
            _make_result(chunk="deploy checklist notes", source="deploy.md"),
            _make_result(chunk="alpha beta gamma delta", source="f1.md"),
            _make_result(chunk="kappa lambda mu nu", source="f2.md"),
            _make_result(chunk="oak pine birch cedar", source="f3.md"),
            _make_result(chunk="ember quartz flint shale", source="f4.md"),
        ]
        result = get_services().searcher.select_context(
            chunks, "What's the deploy status", max_sources=1
        )
        assert [r.source for r in result] == ["deploy.md"]


class TestShouldSkipExpansion:
    """bm25_probe rows carry a raw, unbounded BM25 score in ``bm25_score``
    (LanceDB FTS _score); the probe values here use those realistic
    magnitudes. Confidence is the saturating s/(s+5) (0.8 = raw 20), and the
    gap condition is the RELATIVE raw gap (top - second) / top >= 0.15: a
    sigmoid squash compressed any two strong scores to within 0.01, so the
    old gap test could never fire when the lexical arm was most certain."""

    def test_skips_when_confident(self, mock_svc):
        # confidence(30) = 30/35 = 0.857 >= 0.8; relative gap (30-10)/30 = 0.67.
        mock_svc.store.bm25_probe.return_value = [
            _make_result(bm25_score=30.0),
            _make_result(bm25_score=10.0),
        ]
        assert get_services().searcher._should_skip_expansion("test query") is True

    def test_skips_on_strong_scores_with_real_gap(self, mock_svc):
        """The saturation regression case: two strong raw scores with a real
        relative gap must skip; the sigmoid made this branch unreachable."""
        mock_svc.store.bm25_probe.return_value = [
            _make_result(bm25_score=40.0),
            _make_result(bm25_score=25.0),
        ]
        assert get_services().searcher._should_skip_expansion("test query") is True

    def test_does_not_skip_when_low_score(self, mock_svc):
        # confidence(2) = 2/7 = 0.29 < 0.8: a weak top BM25 hit still expands.
        mock_svc.store.bm25_probe.return_value = [
            _make_result(bm25_score=2.0),
            _make_result(bm25_score=1.0),
        ]
        assert get_services().searcher._should_skip_expansion("test query") is False

    def test_does_not_skip_when_close_gap(self, mock_svc):
        # Strong but undifferentiated: relative gap (30-28)/30 = 0.07 < 0.15.
        mock_svc.store.bm25_probe.return_value = [
            _make_result(bm25_score=30.0),
            _make_result(bm25_score=28.0),
        ]
        assert get_services().searcher._should_skip_expansion("test query") is False

    def test_skips_with_single_confident_result(self, mock_svc):
        mock_svc.store.bm25_probe.return_value = [_make_result(bm25_score=30.0)]
        assert get_services().searcher._should_skip_expansion("test") is True

    def test_does_not_skip_when_empty(self, mock_svc):
        mock_svc.store.bm25_probe.return_value = []
        assert get_services().searcher._should_skip_expansion("test") is False

    def test_disabled_when_threshold_zero(self, mock_svc):
        old = cfg.expansion_skip_threshold
        cfg.expansion_skip_threshold = 0
        try:
            assert get_services().searcher._should_skip_expansion("test") is False
        finally:
            cfg.expansion_skip_threshold = old

    def test_forwards_scope_to_probe(self, mock_svc):
        """A scoped search must probe the same pool it searches, not the mixed pool."""
        mock_svc.store.bm25_probe.return_value = []
        get_services().searcher._should_skip_expansion("q", ChunkType.WIKI)
        assert mock_svc.store.bm25_probe.call_args.kwargs["chunk_type"] == ChunkType.WIKI

    def test_does_not_skip_when_score_missing(self, mock_svc):
        """A probe row with no FTS score reads as zero confidence, never skipping."""
        mock_svc.store.bm25_probe.return_value = [_make_result(bm25_score=None)]
        assert get_services().searcher._should_skip_expansion("test") is False


class TestSearchAppliesConceptBoostOnExpansionSkip:
    def test_concept_boost_runs_even_when_expansion_skipped(self, mock_svc, monkeypatch):
        """Skipping query expansion must not also skip the concept-graph re-rank."""
        searcher = get_services().searcher
        mock_svc.store.search.return_value = [_make_result()]
        monkeypatch.setattr(searcher, "_should_skip_expansion", lambda *a, **k: True)
        called: list[bool] = []

        def _boost(results, question, degraded):
            called.append(True)
            return results

        monkeypatch.setattr(searcher, "_apply_concept_boost", _boost)
        searcher.search("test query")
        assert called == [True]
        # Expansion was skipped: no variant searches ran.
        mock_svc.store.search.assert_called_once()


class TestBm25Confidence:
    def test_squashes_and_floors(self):
        from lilbee.retrieval.query.searcher import _bm25_confidence

        # Absent or non-positive scores floor to zero confidence.
        assert _bm25_confidence(None) == 0.0
        assert _bm25_confidence(0.0) == 0.0
        assert _bm25_confidence(-2.0) == 0.0
        # Positive raw BM25 scores squash monotonically into (0, 1) without
        # saturating: strong scores stay distinguishable from each other.
        assert 0.0 < _bm25_confidence(1.0) < 1.0
        assert _bm25_confidence(5.0) > _bm25_confidence(1.0)
        assert _bm25_confidence(40.0) - _bm25_confidence(20.0) > 0.05


class TestParseStructuredQuery:
    def test_term_prefix(self, mock_svc):
        mode, query = get_services().searcher._parse_structured_query("term: kubernetes pods")
        assert mode == "term"
        assert query == "kubernetes pods"

    def test_vec_prefix(self, mock_svc):
        mode, query = get_services().searcher._parse_structured_query("vec: how does auth work")
        assert mode == "vec"
        assert "auth" in query

    def test_hyde_prefix(self, mock_svc):
        mode, _query = get_services().searcher._parse_structured_query("hyde: explain caching")
        assert mode == "hyde"

    def test_no_prefix(self, mock_svc):
        mode, query = get_services().searcher._parse_structured_query("normal question")
        assert mode is None
        assert query == "normal question"

    def test_case_insensitive(self, mock_svc):
        mode, _ = get_services().searcher._parse_structured_query("TERM: test")
        assert mode == "term"


def _engine_changed_error() -> EmbeddingEngineChangedError:
    return EmbeddingEngineChangedError(
        model="orgA/repoA/built.gguf", dim=768, distance=0.2, verified=True
    )


def _expand_query(searcher, question, question_vec, degraded):
    llm = searcher._llm_query_variants(question, question_vec, degraded)
    return [*llm, *searcher._concept_query_expansion(question, degraded)]


def _merge_hyde(searcher, question, results, seen, top_k, chunk_type, degraded):
    hits = searcher._hyde_rows(question, top_k, chunk_type, degraded)
    searcher._append_unseen(hits, results, seen, cfg.hyde_weight)


class TestHydeSearch:
    def test_returns_results(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("hypothetical document about X")
        mock_svc.store.search.return_value = [_make_result()]
        results = get_services().searcher._hyde_search("explain X", top_k=5)
        assert len(results) >= 1

    def test_passage_is_embedded_as_a_query(self, mock_svc):
        """Deliberate choice: the hypothetical passage stands in for the query.

        It is embedded with embed_query (query instruction), not the document
        prefix, so HyDE vectors share the space of every other query against
        the doc-prefixed index. Flipping this is an embedding-bench experiment.
        """
        mock_svc.provider.chat.return_value = _text_result("hypothetical passage")
        mock_svc.store.search.return_value = []
        get_services().searcher._hyde_search("explain X", top_k=5)
        mock_svc.embedder.embed_query.assert_called_once_with("hypothetical passage")

    def test_seeds_the_passage_with_the_search_seed(self, mock_svc):
        from lilbee.retrieval.query.expansion import SEARCH_SEED

        mock_svc.provider.chat.return_value = _text_result("hypothetical passage")
        mock_svc.store.search.return_value = []
        get_services().searcher._hyde_search("explain X", top_k=5)
        assert mock_svc.provider.chat.call_args.kwargs["options"]["seed"] == SEARCH_SEED

    def test_the_passage_skips_the_prompt_cache_of_the_engine(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("hypothetical passage")
        mock_svc.store.search.return_value = []
        get_services().searcher._hyde_search("explain X", top_k=5)
        assert mock_svc.provider.chat.call_args.kwargs["options"]["cache_prompt"] is False

    def test_spends_its_own_token_budget(self, mock_svc):
        """A generated answer passage and a list of query variants are not the
        same length of output, so they must not share one cap: retuning either
        one through a shared constant silently retunes the other."""
        from lilbee.retrieval.query.expansion import HYDE_MAX_TOKENS

        mock_svc.provider.chat.return_value = _text_result("hypothetical passage")
        mock_svc.store.search.return_value = []
        get_services().searcher._hyde_search("explain X", top_k=5)
        assert mock_svc.provider.chat.call_args.kwargs["options"]["num_predict"] == HYDE_MAX_TOKENS

    def test_turns_thinking_off(self, mock_svc):
        """The passage is the whole point of the call; a reasoning model given
        this cap spends it deliberating and hands back nothing to embed."""
        mock_svc.provider.chat.return_value = _text_result("hypothetical passage")
        mock_svc.store.search.return_value = []
        get_services().searcher._hyde_search("explain X", top_k=5)
        assert mock_svc.provider.chat.call_args.kwargs["options"]["think"] is False

    def test_chat_failure_reaches_the_caller(self, mock_svc):
        mock_svc.provider.chat.side_effect = ProviderError(
            "chat engine is down", kind=ProviderErrorKind.CONNECTION
        )
        with pytest.raises(ProviderError, match="chat engine is down"):
            get_services().searcher._hyde_search("test", top_k=5)

    def test_embed_failure_reaches_the_caller(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("a passage")
        mock_svc.embedder.embed_query.side_effect = ProviderError("embedder refused the passage")
        with pytest.raises(ProviderError, match="embedder refused the passage"):
            get_services().searcher._hyde_search("test", top_k=5)

    def test_store_failure_reaches_the_caller(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("a passage")
        mock_svc.store.search.side_effect = _engine_changed_error()
        with pytest.raises(EmbeddingEngineChangedError, match="rebuild"):
            get_services().searcher._hyde_search("test", top_k=5)

    def test_blank_passage_names_the_chat_model(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("   ")
        with (
            mock.patch.object(cfg, "chat_model", "org/chat/quiet.gguf"),
            pytest.raises(ProviderError, match=r"org/chat/quiet\.gguf"),
        ):
            get_services().searcher._hyde_search("test", top_k=5)
        mock_svc.embedder.embed_query.assert_not_called()

    def test_blank_passage_error_text_names_the_fix(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("   ")
        with (
            mock.patch.object(cfg, "chat_model", "org/chat/quiet.gguf"),
            pytest.raises(ProviderError) as caught,
        ):
            get_services().searcher._hyde_search("test", top_k=5)
        assert str(caught.value) == (
            "The chat model org/chat/quiet.gguf returned no passage for the hyde search. "
            "Pick another chat model or search without 'hyde:'."
        )

    def test_asks_the_chat_model_for_a_non_streamed_passage_about_the_question(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("a passage")
        mock_svc.store.search.return_value = []
        get_services().searcher._hyde_search("explain X", top_k=5)
        call = mock_svc.provider.chat.call_args
        assert call.args == (
            [{"role": "user", "content": cfg.hyde_prompt.format(question="explain X")}],
        )
        assert call.kwargs["stream"] is False

    def test_searches_the_store_with_the_passage_vector_only(self, mock_svc):
        passage_vec = [0.25, 0.75]
        mock_svc.provider.chat.return_value = _text_result("a passage")
        mock_svc.embedder.embed_query.return_value = passage_vec
        mock_svc.store.search.return_value = []
        get_services().searcher._hyde_search("explain X", top_k=7, chunk_type=ChunkType.RAW)
        mock_svc.store.search.assert_called_once_with(
            passage_vec, top_k=7, query_text=None, chunk_type=ChunkType.RAW
        )

    def test_blend_skip_logs_the_failure_at_warning_and_the_trace_at_debug(self, mock_svc, caplog):
        mock_svc.provider.chat.side_effect = ProviderError("chat engine is down")
        with caplog.at_level("DEBUG", logger="lilbee.retrieval.query.searcher"):
            _merge_hyde(get_services().searcher, "vague question", [], set(), 5, None, [])
        warning = next(r for r in caplog.records if r.levelname == "WARNING")
        assert warning.getMessage() == ("HyDE widening disabled for this call: chat engine is down")
        trace = next(r for r in caplog.records if r.levelname == "DEBUG")
        assert trace.getMessage() == "HyDE widening exception"
        assert trace.exc_info
        assert trace.exc_info[1] is not None

    def test_blend_asks_for_the_question_with_the_caller_depth(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("a passage")
        mock_svc.store.search.return_value = []
        _merge_hyde(get_services().searcher, "vague question", [], set(), 9, None, [])
        content = mock_svc.provider.chat.call_args.args[0][0]["content"]
        assert content == cfg.hyde_prompt.format(question="vague question")
        assert mock_svc.store.search.call_args.kwargs["top_k"] == 9

    def test_blend_adds_each_unseen_hit_once_and_skips_seen_ones(self, mock_svc):
        direct = _make_result(source="direct.md", chunk_index=0)
        mock_svc.provider.chat.return_value = _text_result("a passage")
        mock_svc.store.search.return_value = [
            _make_result(source="direct.md", chunk_index=0),
            _make_result(source="new.md", chunk_index=1),
            _make_result(source="new.md", chunk_index=1),
            _make_result(source="other.md", chunk_index=2),
        ]
        results = [direct]
        seen = {("direct.md", 0)}
        _merge_hyde(get_services().searcher, "vague question", results, seen, 5, None, [])
        assert [(r.source, r.chunk_index) for r in results] == [
            ("direct.md", 0),
            ("new.md", 1),
            ("other.md", 2),
        ]
        assert seen == {("direct.md", 0), ("new.md", 1), ("other.md", 2)}

    def test_strips_reasoning_before_embedding(self, mock_svc):
        """A reasoning model's deliberation must not be embedded as the
        hypothetical passage."""
        mock_svc.provider.chat.return_value = _text_result(
            "the actual passage", "what would a real document say here"
        )
        mock_svc.store.search.return_value = []
        get_services().searcher._hyde_search("explain X", top_k=5)
        mock_svc.embedder.embed_query.assert_called_once_with("the actual passage")

    def test_output_that_is_all_reasoning_is_a_blank_passage(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("", "only deliberation")
        with pytest.raises(ProviderError, match="no passage"):
            get_services().searcher._hyde_search("test", top_k=5)

    def test_hyde_prefix_search_raises_the_chat_failure(self, mock_svc):
        mock_svc.provider.chat.side_effect = ProviderError("chat engine is down")
        with pytest.raises(ProviderError, match="chat engine is down"):
            get_services().searcher.search("hyde: explain caching")

    def test_hyde_prefix_search_raises_the_embed_failure(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("a passage")
        mock_svc.embedder.embed_query.side_effect = ProviderError("embedder refused the passage")
        with pytest.raises(ProviderError, match="embedder refused the passage"):
            get_services().searcher.search("hyde: explain caching")

    def test_hyde_prefix_search_raises_the_store_failure(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("a passage")
        mock_svc.store.search.side_effect = _engine_changed_error()
        with pytest.raises(EmbeddingEngineChangedError, match="rebuild"):
            get_services().searcher.search("hyde: explain caching")

    def test_cli_search_prints_the_chat_failure_and_exits_nonzero(self, mock_svc):
        from typer.testing import CliRunner

        from lilbee.cli import app

        mock_svc.provider.chat.side_effect = ProviderError("chat engine is down")
        result = CliRunner().invoke(app, ["search", "hyde: explain caching"])
        assert result.exit_code == 1
        assert "chat engine is down" in result.output

    def test_blend_keeps_the_direct_results_when_the_passage_fails(self, mock_svc, caplog):
        """A failed HyDE widening on top of a real search is skipped with a warning."""
        mock_svc.store.search.return_value = [_make_result(source="direct.md")]
        mock_svc.provider.chat.side_effect = ProviderError("chat engine is down")
        with (
            mock.patch.object(cfg, "hyde", True),
            mock.patch.object(cfg, "query_expansion_count", 0),
            caplog.at_level("WARNING"),
        ):
            results = get_services().searcher.search("vague question")
        assert [r.source for r in results] == ["direct.md"]
        assert "chat engine is down" in caplog.text

    @pytest.mark.parametrize(
        ("layer", "error", "cause"),
        [
            ("chat", ProviderError("chat engine is down"), "chat engine is down"),
            ("chat", ConnectionError("socket closed by the engine"), "socket closed by the engine"),
            ("store", _engine_changed_error(), "rebuild"),
        ],
        ids=["provider-error", "raw-connection-error", "store-engine-changed"],
    )
    def test_blend_skips_any_widening_failure_with_one_warning(
        self, mock_svc, caplog, layer, error, cause
    ):
        direct = [_make_result(source="direct.md")]
        mock_svc.provider.chat.return_value = _text_result("a passage")
        if layer == "chat":
            mock_svc.provider.chat.side_effect = error
            mock_svc.store.search.return_value = direct
        else:

            def search(*args, query_text=None, **kwargs):
                if query_text is None:
                    raise error
                return direct

            mock_svc.store.search.side_effect = search
        with (
            mock.patch.object(cfg, "hyde", True),
            mock.patch.object(cfg, "query_expansion_count", 0),
            caplog.at_level("WARNING"),
        ):
            results = get_services().searcher.search("vague question")
        assert [r.source for r in results] == ["direct.md"]
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        assert cause in warnings[0].getMessage()


class TestTemporalFilter:
    """The date filter keeps what the chat model's range names and fails open."""

    @pytest.fixture(autouse=True)
    def _filter_on(self, monkeypatch, frozen_clock, process_zone):
        from datetime import UTC, datetime

        monkeypatch.setattr(cfg, "temporal_filtering", True)
        process_zone("UTC0")
        frozen_clock(datetime(2026, 3, 22, 15, 30, tzinfo=UTC))

    @staticmethod
    def _reply(start, end) -> str:
        return json.dumps({"kind": "topical", "start": start, "end": end})

    @staticmethod
    def _kept(mock_svc, reply, dates, question="what changed last week?", sources=None):
        mock_svc.provider.chat.return_value = _text_result(reply)
        mock_svc.store.dates_of.return_value = dates
        results = [_make_result(source=s) for s in (sources or list(dates))]
        filtered = get_services().searcher._apply_temporal_filter(results, question)
        return [r.source for r in filtered]

    def test_keeps_sources_dated_in_the_models_range(self, mock_svc):
        kept = self._kept(
            mock_svc,
            self._reply("2026-03-09", "2026-03-15"),
            {
                "old.md": ("", "2020-01-01T00:00:00+00:00"),
                "in.md": ("", "2026-03-12T10:00:00+00:00"),
                "after.md": ("", "2026-03-16T10:00:00+00:00"),
            },
        )
        assert kept == ["in.md"]

    def test_the_range_works_for_a_question_in_another_language(self, mock_svc):
        question = "Quels contrats ont ete signes la semaine derniere ?"
        kept = self._kept(
            mock_svc,
            self._reply("2026-03-09", "2026-03-15"),
            {"old.md": ("2020-01-01", ""), "in.md": ("2026-03-10", "")},
            question=question,
        )
        assert kept == ["in.md"]
        assert f"Question: {question}" in mock_svc.provider.chat.call_args.args[0][0]["content"]

    def test_the_prompt_states_today_and_the_weekday(self, mock_svc):
        self._kept(mock_svc, self._reply(None, None), {"a.md": ("", "")})
        prompt = mock_svc.provider.chat.call_args.args[0][0]["content"]
        assert "2026-03-22 (Sunday)" in prompt

    def test_filter_off_asks_no_model_and_keeps_everything(self, mock_svc, monkeypatch):
        monkeypatch.setattr(cfg, "temporal_filtering", False)
        kept = self._kept(
            mock_svc,
            self._reply("2026-03-09", "2026-03-15"),
            {"old.md": ("2020-01-01", ""), "in.md": ("2026-03-10", "")},
        )
        assert kept == ["old.md", "in.md"]
        mock_svc.provider.chat.assert_not_called()

    def test_a_trigger_word_without_a_range_keeps_everything(self, mock_svc):
        dates = {"old.md": ("2020-01-01", ""), "new.md": ("2026-03-20", "")}
        kept = self._kept(
            mock_svc, '{"kind": "topical"}', dates, question="what is the latest release?"
        )
        assert kept == ["old.md", "new.md"]

    @pytest.mark.parametrize(
        "reply",
        [
            "The range is last week.",
            '{"kind": "topical", "start": "yesterday", "end": "today"}',
            '{"kind": "topical", "start": "2026-03-15", "end": "2026-03-09"}',
            '{"kind": "topical", "start": null, "end": null}',
            '{"kind": "topical", "start": "", "end": ""}',
            '{"kind": "topical", "start": 20260309, "end": 20260315}',
            '{"kind": "topical", "start": ["2026-03-09"], "end": "2026-03-15"}',
            '{"kind": "topical", "start": "20260309", "end": "20260315"}',
            '{"kind": "topical", "start": "2026-W11", "end": "2026-W12"}',
            '{"kind": "topical", "start": "2026-03-09T00:00:00", "end": "2026-03-15"}',
            '{"kind": "topical", "start": "2026-03-09", "end": "soon"}',
            '{"kind": "topical", "start": "2026-02-30", "end": "2026-03-15"}',
            '{"kind": "topical", "start": "2999-01-01", "end": "2999-02-01"}',
        ],
    )
    def test_a_malformed_range_leaves_the_results_unchanged(self, mock_svc, reply):
        dates = {"old.md": ("2020-01-01", ""), "in.md": ("2026-03-10", "")}
        assert self._kept(mock_svc, reply, dates) == ["old.md", "in.md"]

    def test_a_provider_error_leaves_the_results_unchanged(self, mock_svc):
        mock_svc.provider.chat.side_effect = RuntimeError("model unavailable")
        mock_svc.store.dates_of.return_value = {"old.md": ("2020-01-01", "")}
        results = [_make_result(source="old.md")]
        filtered = get_services().searcher._apply_temporal_filter(results, "last week")
        assert filtered == results

    def test_a_source_absent_from_the_date_map_is_kept(self, mock_svc):
        kept = self._kept(
            mock_svc, self._reply("2026-03-09", "2026-03-15"), {}, sources=["mystery.md"]
        )
        assert kept == ["mystery.md"]

    def test_an_undated_source_is_kept_beside_dated_matches(self, mock_svc):
        kept = self._kept(
            mock_svc,
            self._reply("2026-03-09", "2026-03-15"),
            {
                "new.md": ("", "2026-03-12T10:00:00+00:00"),
                "old.md": ("", "2020-01-01T00:00:00+00:00"),
                "undated.md": ("", ""),
                "garbled.md": ("", "not-a-date"),
            },
        )
        assert kept == ["new.md", "undated.md", "garbled.md"]

    def test_falls_back_to_all_results_when_nothing_matches(self, mock_svc):
        dates = {"old.md": ("", "2020-01-01T00:00:00+00:00")}
        kept = self._kept(mock_svc, self._reply("2026-03-09", "2026-03-15"), dates)
        assert kept == ["old.md"]

    def test_created_at_beats_ingest_time(self, mock_svc):
        kept = self._kept(
            mock_svc,
            self._reply("2026-03-09", "2026-03-15"),
            {
                "fresh.md": ("2026-03-11", "2020-01-01T00:00:00+00:00"),
                "stale.md": ("2020-01-01", "2026-03-11T00:00:00+00:00"),
            },
        )
        assert kept == ["fresh.md"]

    def test_a_naive_created_at_is_compared_as_local_time(self, mock_svc):
        kept = self._kept(
            mock_svc,
            self._reply("2026-03-09", "2026-03-15"),
            {
                "new.md": ("2026-03-12T08:00:00", "2001-01-01T00:00:00+00:00"),
                "old.md": ("2026-02-12T08:00:00", "2026-03-12T08:00:00+00:00"),
            },
        )
        assert kept == ["new.md"]

    def test_both_days_are_inclusive_to_the_last_second(self, mock_svc):
        kept = self._kept(
            mock_svc,
            self._reply("2026-03-09", "2026-03-15"),
            {
                "before.md": ("2026-03-08T23:59:59+00:00", ""),
                "first.md": ("2026-03-09T00:00:00+00:00", ""),
                "last.md": ("2026-03-15T23:59:59+00:00", ""),
                "after.md": ("2026-03-16T00:00:00+00:00", ""),
            },
        )
        assert kept == ["first.md", "last.md"]

    @pytest.mark.parametrize(
        ("start", "end", "want"),
        [
            ("2026-03-10", None, ["first.md", "last.md", "ingest.md"]),
            ("2026-03-10", "", ["first.md", "last.md", "ingest.md"]),
            (None, "2026-03-10", ["before.md", "first.md"]),
        ],
    )
    def test_an_open_end_is_unbounded(self, mock_svc, start, end, want):
        kept = self._kept(
            mock_svc,
            self._reply(start, end),
            {
                "before.md": ("2026-03-09T23:59:59+00:00", ""),
                "first.md": ("2026-03-10T00:00:00+00:00", ""),
                "last.md": ("2026-03-21T09:00:00+00:00", ""),
                "ingest.md": ("", "2026-03-12T08:00:00+00:00"),
            },
        )
        assert kept == want

    def test_an_end_after_today_stops_at_now(self, mock_svc):
        kept = self._kept(
            mock_svc,
            self._reply("2026-03-20", "2999-01-01"),
            {
                "past.md": ("2026-03-22T15:00:00+00:00", ""),
                "later.md": ("2026-03-22T16:00:00+00:00", ""),
                "older.md": ("2026-03-01T00:00:00+00:00", ""),
            },
        )
        assert kept == ["past.md"]

    def test_a_range_start_the_platform_cannot_convert_is_no_filter(self, mock_svc, monkeypatch):
        from lilbee.runtime import temporal

        def refuse(day):
            raise OverflowError("out of range")

        monkeypatch.setattr(temporal, "_local_midnight", refuse)
        dates = {"old.md": ("2020-01-01", ""), "in.md": ("2026-03-10", "")}
        assert self._kept(mock_svc, self._reply("2026-03-09", "2026-03-15"), dates) == [
            "old.md",
            "in.md",
        ]

    @needs_tzset
    def test_the_days_follow_the_process_zone(self, mock_svc, process_zone):
        """In UTC+14 the day of 10 March starts at 10:00 UTC on 9 March."""
        process_zone("LINT-14")
        kept = self._kept(
            mock_svc,
            self._reply("2026-03-10", "2026-03-10"),
            {
                "utc-day.md": ("2026-03-10T05:00:00+00:00", ""),
                "local-day.md": ("2026-03-09T11:00:00+00:00", ""),
                "next-day.md": ("2026-03-10T11:00:00+00:00", ""),
            },
        )
        assert kept == ["utc-day.md", "local-day.md"]

    def test_a_repeated_question_in_a_later_search_asks_again_with_a_fresh_now(
        self, mock_svc, frozen_clock
    ):
        from datetime import UTC, datetime

        reply = self._reply("2026-03-22", "2026-03-22")
        dates = {
            "early.md": ("2026-03-22T08:00:00+00:00", ""),
            "later.md": ("2026-03-22T15:00:00+00:00", ""),
        }
        question = "what changed today?"
        frozen_clock(datetime(2026, 3, 22, 9, 0, tzinfo=UTC))
        morning = self._kept(mock_svc, reply, dates, question=question)
        frozen_clock(datetime(2026, 3, 22, 15, 30, tzinfo=UTC))
        afternoon = self._kept(mock_svc, reply, dates, question=question)
        assert morning == ["early.md"]
        assert afternoon == ["early.md", "later.md"]
        assert mock_svc.provider.chat.call_count == 2

    def test_a_failed_classification_is_asked_again_in_the_next_search(self, mock_svc):
        dates = {"old.md": ("2020-01-01", ""), "in.md": ("2026-03-10", "")}
        mock_svc.provider.chat.side_effect = [
            RuntimeError("model unavailable"),
            _text_result(self._reply("2026-03-09", "2026-03-15")),
        ]
        mock_svc.store.dates_of.return_value = dates
        searcher = get_services().searcher
        results = [_make_result(source=s) for s in dates]
        first = searcher._apply_temporal_filter(results, "what changed last week?")
        second = searcher._apply_temporal_filter(results, "what changed last week?")
        assert [r.source for r in first] == ["old.md", "in.md"]
        assert [r.source for r in second] == ["in.md"]
        assert mock_svc.provider.chat.call_count == 2

    def test_with_the_filter_off_routing_asks_the_model_every_time(self, mock_svc, monkeypatch):
        monkeypatch.setattr(cfg, "temporal_filtering", False)
        monkeypatch.setattr(cfg, "intent_routing", True)
        mock_svc.store.count_term_mentions.return_value = (12, 5)
        searcher = get_services().searcher
        question = "count the books that mention blood"
        mock_svc.provider.chat.return_value = _text_result('{"kind": "topical"}')
        first = searcher.route_direct_answer(question)
        mock_svc.provider.chat.return_value = _text_result(
            '{"kind": "term_mentions", "term": "blood"}'
        )
        second = searcher.route_direct_answer(question)
        assert first is None
        assert second is not None
        assert "5 documents" in second
        assert mock_svc.provider.chat.call_count == 2

    def test_routing_and_the_filter_ask_separately_when_no_classification_is_passed(
        self, mock_svc, monkeypatch
    ):
        monkeypatch.setattr(cfg, "intent_routing", True)
        searcher = get_services().searcher
        mock_svc.provider.chat.return_value = _text_result(self._reply("2026-03-09", "2026-03-15"))
        mock_svc.store.dates_of.return_value = {"old.md": ("2020-01-01", "")}
        question = "how many tomes mention blood?"
        searcher.route_direct_answer(question)
        searcher._apply_temporal_filter([_make_result(source="old.md")], question)
        assert mock_svc.provider.chat.call_count == 2

    def test_routing_and_the_filter_share_one_call_through_a_passed_classification(
        self, mock_svc, monkeypatch
    ):
        monkeypatch.setattr(cfg, "intent_routing", True)
        searcher = get_services().searcher
        mock_svc.provider.chat.return_value = _text_result(self._reply("2026-03-09", "2026-03-15"))
        mock_svc.store.dates_of.return_value = {"old.md": ("2020-01-01", ""), "in.md": ("", "")}
        question = "how many tomes mention blood?"
        intent = searcher.begin_intent(question)
        searcher.route_direct_answer(question, intent)
        results = [_make_result(source="old.md"), _make_result(source="in.md")]
        kept = searcher._apply_temporal_filter(results, question, intent)
        assert [r.source for r in kept] == ["in.md"]
        assert mock_svc.provider.chat.call_count == 1

    def test_the_date_prompt_replaces_the_plain_one_when_the_filter_turns_on(
        self, mock_svc, monkeypatch
    ):
        monkeypatch.setattr(cfg, "temporal_filtering", False)
        monkeypatch.setattr(cfg, "intent_routing", True)
        searcher = get_services().searcher
        mock_svc.provider.chat.return_value = _text_result(self._reply("2026-03-09", "2026-03-15"))
        mock_svc.store.dates_of.return_value = {"old.md": ("2020-01-01", "")}
        mock_svc.store.count_term_mentions.return_value = (0, 0)
        question = "count the books that mention blood"
        searcher.route_direct_answer(question)
        monkeypatch.setattr(cfg, "temporal_filtering", True)
        searcher._apply_temporal_filter([_make_result(source="old.md")], question)
        assert mock_svc.provider.chat.call_count == 2
        plain, dated = (c.args[0][0]["content"] for c in mock_svc.provider.chat.call_args_list)
        assert "YYYY-MM-DD" not in plain
        assert "YYYY-MM-DD" in dated

    def test_bare_search_applies_temporal_filter(self, mock_svc, monkeypatch):
        """The bare search() path runs the temporal filter, matching chat/ask."""
        searcher = get_services().searcher
        mock_svc.store.search.return_value = [_make_result()]
        monkeypatch.setattr(searcher, "_should_skip_expansion", lambda *a, **k: True)
        seen: list[str] = []

        def _temporal(results, question, intent):
            seen.append(question)
            return results

        monkeypatch.setattr(searcher, "_apply_temporal_filter", _temporal)
        searcher.search("recent changes")
        assert seen == ["recent changes"]

    def test_structured_query_still_applies_temporal_filter(self, mock_svc, monkeypatch):
        """A ``mode:`` prefix skips expansion/boost but the date filter still runs."""
        cfg.wiki = True
        try:
            searcher = get_services().searcher
            mock_svc.store.search.return_value = [_make_result()]
            seen: list[str] = []

            def _temporal(results, question, intent):
                seen.append(question)
                return results

            monkeypatch.setattr(searcher, "_apply_temporal_filter", _temporal)
            searcher.search("wiki: recent changes")
            assert seen == ["wiki: recent changes"]
        finally:
            cfg.wiki = False

    @pytest.mark.parametrize("question", ["notes from last week", "vec: notes from last week"])
    def test_the_typed_arm_applies_the_date_filter(self, mock_svc, question):
        """The typed question's own search, plain or with a mode prefix, drops old sources."""
        mock_svc.provider.chat.return_value = _text_result(self._reply("2026-03-09", "2026-03-15"))
        mock_svc.store.search.return_value = [
            _make_result(source="old.md"),
            _make_result(source="new.md"),
        ]
        mock_svc.store.dates_of.return_value = {
            "old.md": ("", "2020-01-01T00:00:00+00:00"),
            "new.md": ("", "2026-03-12T10:00:00+00:00"),
        }
        typed = get_services().searcher._search_typed_arm(question, 5, None)
        assert [r.source for r in typed] == ["new.md"]
        assert f"Question: {question}" in mock_svc.provider.chat.call_args.args[0][0]["content"]

    @pytest.mark.parametrize("question", ["notes from last week", "vec: notes from last week"])
    def test_search_drops_the_sources_outside_the_range(self, mock_svc, monkeypatch, question):
        """The bare search keeps only the dated sources in range, plain or with a mode prefix."""
        searcher = get_services().searcher
        monkeypatch.setattr(searcher, "_should_skip_expansion", lambda *a, **k: True)
        mock_svc.provider.chat.return_value = _text_result(self._reply("2026-03-09", "2026-03-15"))
        mock_svc.store.search.return_value = [
            _make_result(source="old.md"),
            _make_result(source="new.md"),
        ]
        mock_svc.store.dates_of.return_value = {
            "old.md": ("", "2020-01-01T00:00:00+00:00"),
            "new.md": ("", "2026-03-12T10:00:00+00:00"),
        }
        assert [r.source for r in searcher.search(question)] == ["new.md"]

    def test_a_start_of_today_filters_and_a_start_of_tomorrow_does_not(self, mock_svc):
        dates = {
            "yesterday.md": ("2026-03-21T23:59:59+00:00", ""),
            "today.md": ("2026-03-22T00:00:00+00:00", ""),
        }
        today = self._kept(mock_svc, self._reply("2026-03-22", None), dates)
        tomorrow = self._kept(mock_svc, self._reply("2026-03-23", None), dates)
        assert today == ["today.md"]
        assert tomorrow == ["yesterday.md", "today.md"]

    def test_filter_is_off_by_default(self):
        from lilbee.core.config import Config

        assert Config().temporal_filtering is False


def _memory_fact(text: str) -> MemoryRow:
    from lilbee.data.store import LOCAL_OWNER, MemoryKind, MemorySource

    return MemoryRow(
        id="m1",
        owner=LOCAL_OWNER,
        shared=False,
        kind=MemoryKind.FACT,
        source=MemorySource.MANUAL,
        text=text,
        vector=[0.0],
        created_at="t",
        updated_at="t",
    )


class TestMemoryGroundedFallback:
    """Memory is the user's own ground truth: when retrieval cannot serve
    (empty library, or nothing relevant) but fact recall hits, the turn
    answers from memory via the direct prompt instead of a canned message.
    Reported live: 'what's my name?' with the name in memory returned the
    empty-library guidance."""

    def _enable_memory(self, mock_svc, facts):
        cfg.memory_enabled = True
        mock_svc.store.get_memories.return_value = []
        mock_svc.store.search_memories.return_value = facts
        mock_svc.provider.chat.return_value = _text_result("Your name is Tobias.")

    def test_empty_library_with_fact_answers_from_memory(self, mock_svc):
        self._enable_memory(mock_svc, [_memory_fact("The user's name is Tobias.")])
        try:
            mock_svc.store.has_chunks.return_value = False
            mock_svc.store.search.return_value = []
            mock_svc.store.bm25_probe.return_value = []
            result = get_services().searcher.ask_raw("what's my name?")
            assert result.answer == "Your name is Tobias."
            assert [s.source for s in result.sources] == ["memory:m1"]
        finally:
            cfg.memory_enabled = False

    def test_empty_library_without_facts_keeps_guidance(self, mock_svc):
        self._enable_memory(mock_svc, [])
        try:
            mock_svc.store.has_chunks.return_value = False
            result = get_services().searcher.ask_raw("what's my name?")
            assert result.answer == EMPTY_LIBRARY
        finally:
            cfg.memory_enabled = False

    def test_preferences_alone_do_not_unlock_memory_answers(self, mock_svc):
        """Always-injected preferences say nothing about answerability; only
        distance-gated fact recall may bypass the empty-library guidance."""
        self._enable_memory(mock_svc, [])
        try:
            mock_svc.store.get_memories.return_value = [_memory_fact("terse answers")]
            mock_svc.store.has_chunks.return_value = False
            result = get_services().searcher.ask_raw("what's my name?")
            assert result.answer == EMPTY_LIBRARY
        finally:
            cfg.memory_enabled = False

    def test_empty_retrieval_with_fact_answers_from_memory(self, mock_svc):
        self._enable_memory(mock_svc, [_memory_fact("The user's name is Tobias.")])
        try:
            mock_svc.store.has_chunks.return_value = True
            mock_svc.store.search.return_value = []
            mock_svc.store.bm25_probe.return_value = []
            result = get_services().searcher.ask_raw("what's my name?")
            assert result.answer == "Your name is Tobias."
        finally:
            cfg.memory_enabled = False

    def test_recalled_facts_appear_as_memory_sources(self, mock_svc):
        self._enable_memory(mock_svc, [_memory_fact("The user's name is Tobias.")])
        try:
            mock_svc.store.has_chunks.return_value = True
            mock_svc.store.search.return_value = []
            mock_svc.store.bm25_probe.return_value = []
            result = get_services().searcher.ask_raw("what's my name?")
            assert [s.source for s in result.sources] == ["memory:m1"]
        finally:
            cfg.memory_enabled = False

    def test_grounded_turn_lists_memories_after_documents(self, mock_svc):
        self._enable_memory(mock_svc, [_memory_fact("The user prefers terse answers.")])
        try:
            mock_svc.store.search.return_value = [
                _make_result(source="a.pdf", chunk="alpha", distance=0.1)
            ]
            result = get_services().searcher.ask_raw("summarize a.pdf")
            assert [s.source for s in result.sources] == ["a.pdf", "memory:m1"]
            assert result.sources[1].memory_id == "m1"
            assert result.sources[0].memory_id is None
        finally:
            cfg.memory_enabled = False

    def test_empty_retrieval_without_facts_refuses(self, mock_svc):
        self._enable_memory(mock_svc, [])
        try:
            mock_svc.store.has_chunks.return_value = True
            mock_svc.store.search.return_value = []
            mock_svc.store.bm25_probe.return_value = []
            result = get_services().searcher.ask_raw("what's my name?")
            assert result.answer == GROUNDED_REFUSAL
        finally:
            cfg.memory_enabled = False


class TestIntentCall:
    """The one intent call: what it sends, and how every failure degrades to a search."""

    _TERM_REPLY: ClassVar[dict[str, str]] = {"kind": "term_mentions", "term": "blood"}

    def test_the_call_repeats_with_a_seed_and_no_prompt_cache(self, mock_svc):
        """An unseeded, cached classification can pick another route on a second run."""
        from lilbee.retrieval.query.expansion import SEARCH_SEED

        _intent_reply(mock_svc, **self._TERM_REPLY)
        mock_svc.store.count_term_mentions.return_value = (12, 5)
        get_services().searcher.route_direct_answer("combien de livres mentionnent le sang ?")
        options = mock_svc.provider.chat.call_args.kwargs["options"]
        assert options["seed"] == SEARCH_SEED
        assert options["cache_prompt"] is False
        assert "response_format" in options

    def test_the_call_is_internal_and_not_streamed(self, mock_svc):
        """The verdict is read whole and never shown as a chat turn."""
        _intent_reply(mock_svc, **self._TERM_REPLY)
        mock_svc.store.count_term_mentions.return_value = (12, 5)
        get_services().searcher.route_direct_answer("how many tomes mention blood?")
        kwargs = mock_svc.provider.chat.call_args.kwargs
        assert kwargs["stream"] is False
        assert kwargs["internal"] is True

    def test_the_search_surface_asks_about_the_question_it_was_given(self, mock_svc):
        _intent_reply(mock_svc, kind="topical")
        mock_svc.store.search.return_value = [_make_result()]
        question = "what did the keeper record in October?"
        get_services().searcher.search_report(question)
        prompts = [c.args[0][0]["content"] for c in mock_svc.provider.chat.call_args_list]
        assert any(question in p for p in prompts if p.startswith(_INTENT_PROMPT_HEAD))

    def test_the_call_turns_thinking_off(self, mock_svc):
        """One short JSON verdict on a small cap: a thinking template burns the
        cap before the JSON, and every question degrades to a search."""
        _intent_reply(mock_svc, **self._TERM_REPLY)
        mock_svc.store.count_term_mentions.return_value = (12, 5)
        get_services().searcher.route_direct_answer("how many tomes mention blood?")
        assert mock_svc.provider.chat.call_args.kwargs["options"]["think"] is False

    def test_the_prompt_carries_the_question_and_the_held_record_types(self, mock_svc):
        _hold_schema(mock_svc, _PART_SCHEMA)
        _intent_reply(mock_svc, kind="topical")
        get_services().searcher.route_direct_answer("Wie viele Teilenummern gibt es?")
        prompt = mock_svc.provider.chat.call_args.args[0][0]["content"]
        assert "Question: Wie viele Teilenummern gibt es?" in prompt
        assert "Record types of this collection: part_number, depot." in prompt

    def test_a_failed_call_degrades_to_retrieval(self, mock_svc):
        mock_svc.provider.chat.side_effect = RuntimeError("server busy")
        assert get_services().searcher.route_direct_answer("how many books mention blood?") is None

    def test_a_failed_call_loses_the_refusal_too(self, mock_svc):
        """With no reply the question is a topical one: the refusal needs the call."""
        _hold_schema(mock_svc, _PART_SCHEMA)
        mock_svc.provider.chat.side_effect = RuntimeError("server busy")
        assert get_services().searcher.route_direct_answer("how many part numbers?") is None

    @pytest.mark.parametrize("text", ["", "no idea", '{"kind": "banana"}', '{"kind": 3}'])
    def test_an_unusable_reply_degrades_to_retrieval(self, mock_svc, text):
        mock_svc.provider.chat.return_value = _text_result(text)
        assert get_services().searcher.route_direct_answer("how many books mention blood?") is None

    def test_a_reply_after_a_thinking_block_is_read(self, mock_svc):
        mock_svc.store.count_term_mentions.return_value = (12, 5)
        mock_svc.provider.chat.return_value = _text_result(
            '<think>a count question</think>{"kind": "term_mentions", "term": "blood"}'
        )
        answer = get_services().searcher.route_direct_answer("how many books mention blood?")
        assert answer is not None
        assert "5 documents" in answer


class TestWholeLibraryCountIsConfirmed:
    """A small model names the whole-library count for questions about the content."""

    @staticmethod
    def _script(mock_svc, *confirmations: str) -> None:
        replies = iter(confirmations)
        verdict = _text_result('{"kind": "total_sources"}')
        mock_svc.provider.chat.side_effect = lambda messages, **_: (
            _text_result(next(replies)) if _is_confirm(messages) else verdict
        )
        mock_svc.store.count_sources.return_value = 369
        mock_svc.store.count_chunks.return_value = 123456

    @pytest.mark.parametrize(
        "confirmations",
        [
            ("no", "yes"),
            ("yes", "no"),
            ("", "yes"),
            ("yesterday", "yes"),
            ("Answer: no", "yes"),
            ("The answer is yes", "yes"),
        ],
        ids=["first", "second", "empty", "another-word", "labelled-no", "a-sentence"],
    )
    @pytest.mark.parametrize(
        "question",
        ["How long does the sealant cure?", "Wer hat den Pachtvertrag unterschrieben?"],
    )
    def test_without_two_yes_replies_the_question_is_searched(
        self, mock_svc, confirmations, question
    ):
        self._script(mock_svc, *confirmations)
        assert get_services().searcher.route_direct_answer(question) is None

    @pytest.mark.parametrize(
        "reply", ["yes", "Yes.", " **YES**", "Answer: yes", "answer:yes", "**Answer:** Yes"]
    )
    def test_two_yes_replies_give_the_count(self, mock_svc, reply):
        self._script(mock_svc, reply, reply)
        answer = get_services().searcher.route_direct_answer("how many documents are there?")
        assert answer is not None
        assert "369" in answer

    def test_a_failed_confirm_call_leaves_the_question_searched(self, mock_svc):
        def _chat(messages, **_):
            if _is_confirm(messages):
                raise RuntimeError("server busy")
            return _text_result('{"kind": "total_sources"}')

        mock_svc.provider.chat.side_effect = _chat
        assert get_services().searcher.route_direct_answer("how many files?") is None

    def test_each_confirm_call_words_the_question_its_own_way(self, mock_svc):
        self._script(mock_svc, "yes", "yes")
        get_services().searcher.route_direct_answer("how many reels are stored?")
        heads = [
            c.args[0][0]["content"].split(" Answer yes or no.")[0]
            for c in mock_svc.provider.chat.call_args_list
            if _is_confirm(c.args[0])
        ]
        assert heads == [_CONFIRM_TURNS_QUESTION, _CONFIRM_MESSAGE_QUESTION]

    def test_the_confirm_calls_are_greedy_internal_and_carry_the_question(self, mock_svc):
        self._script(mock_svc, "yes", "yes")
        get_services().searcher.route_direct_answer("how many reels are stored?")
        calls = [c for c in mock_svc.provider.chat.call_args_list if _is_confirm(c.args[0])]
        assert len(calls) == 2
        from lilbee.retrieval.query.intent import INTENT_CLASSIFY_MAX_TOKENS

        for call in calls:
            assert "how many reels are stored?" in call.args[0][-1]["content"]
            assert call.kwargs["internal"] is True
            assert call.kwargs["stream"] is False
            options = call.kwargs["options"]
            assert options["temperature"] == 0.0
            assert options["num_predict"] == INTENT_CLASSIFY_MAX_TOKENS
            assert options["think"] is False
            assert options["cache_prompt"] is False

    def test_another_kind_of_count_takes_no_confirm_call(self, mock_svc):
        _intent_reply(mock_svc, kind="term_mentions", term="kerosene")
        mock_svc.store.count_term_mentions.return_value = (10, 3)
        get_services().searcher.route_direct_answer("how many logs mention kerosene?")
        assert not any(_is_confirm(c.args[0]) for c in mock_svc.provider.chat.call_args_list)


class TestSearchStructured:
    def test_term_mode(self, mock_svc):
        mock_svc.store.bm25_probe.return_value = [_make_result()]
        results = get_services().searcher._search_structured(QueryMode.TERM, "test query", 5)
        assert len(results) == 1
        # Unscoped under the default (wiki off) means document chunks.
        mock_svc.store.bm25_probe.assert_called_once_with(
            "test query", top_k=5, chunk_type=ChunkType.RAW
        )

    def test_vec_mode(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        results = get_services().searcher._search_structured(QueryMode.VEC, "semantic query", 5)
        assert len(results) == 1

    def test_hyde_mode(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("hypothetical doc")
        mock_svc.store.search.return_value = [_make_result()]
        results = get_services().searcher._search_structured(QueryMode.HYDE, "vague question", 5)
        assert len(results) == 1

    @pytest.mark.usefixtures("wiki_enabled")
    def test_term_mode_forwards_chunk_type(self, mock_svc):
        """A ``term:`` query under an explicit scope must keep the scope filter."""
        mock_svc.store.bm25_probe.return_value = [_make_result()]
        get_services().searcher._search_structured(
            QueryMode.TERM, "q", 5, chunk_type=ChunkType.WIKI
        )
        assert mock_svc.store.bm25_probe.call_args[1]["chunk_type"] == ChunkType.WIKI

    @pytest.mark.usefixtures("wiki_enabled")
    def test_vec_mode_forwards_chunk_type(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        get_services().searcher._search_structured(QueryMode.VEC, "q", 5, chunk_type=ChunkType.WIKI)
        assert mock_svc.store.search.call_args[1]["chunk_type"] == ChunkType.WIKI

    @pytest.mark.usefixtures("wiki_enabled")
    def test_hyde_mode_forwards_chunk_type(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("doc")
        mock_svc.store.search.return_value = [_make_result()]
        get_services().searcher._search_structured(
            QueryMode.HYDE, "q", 5, chunk_type=ChunkType.WIKI
        )
        assert mock_svc.store.search.call_args[1]["chunk_type"] == ChunkType.WIKI


class TestSearchContextIntegration:
    def test_structured_term_mode(self, mock_svc):
        mock_svc.store.bm25_probe.return_value = [_make_result()]
        results = get_services().searcher.search("term: kubernetes pods")
        mock_svc.store.bm25_probe.assert_called_once()
        assert len(results) >= 1

    def test_skips_expansion_when_confident(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        # Raw BM25 magnitudes: confidence(30) = 0.857 >= 0.8 with a wide
        # relative gap ((30-10)/30 = 0.67), so expansion is skipped.
        mock_svc.store.bm25_probe.return_value = [
            _make_result(bm25_score=30.0),
            _make_result(bm25_score=10.0),
        ]
        results = get_services().searcher.search("exact match query")
        # No expansion call: the intent call is the only one
        assert _calls_beyond_intent(mock_svc) == []
        assert len(results) >= 1

    def test_hyde_merges_results(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result(source="normal.md")]
        mock_svc.provider.chat.return_value = _text_result("hypothetical doc")
        old = cfg.hyde
        cfg.hyde = True
        try:
            results = get_services().searcher.search("vague question")
            sources = {r.source for r in results}
            assert "normal.md" in sources
        finally:
            cfg.hyde = old

    def test_scoped_search_threads_scope_through_hyde_merge(self, mock_svc):
        """A scoped non-structured search must scope its HyDE merge too, else
        out-of-scope chunks leak into a scoped result set."""
        mock_svc.store.search.return_value = []
        mock_svc.store.bm25_probe.return_value = []  # don't skip expansion
        captured: dict[str, object] = {}

        def fake_hyde(question, top_k, chunk_type=None, cancel=None):
            captured["chunk_type"] = chunk_type
            return []

        old_hyde, old_cg, old_qe = cfg.hyde, cfg.concept_graph, cfg.query_expansion_count
        cfg.hyde, cfg.concept_graph, cfg.query_expansion_count = True, False, 0
        try:
            searcher = get_services().searcher
            with mock.patch.object(searcher, "_hyde_search", side_effect=fake_hyde):
                searcher.search("question", chunk_type=ChunkType.RAW)
            assert captured["chunk_type"] == ChunkType.RAW
        finally:
            cfg.hyde, cfg.concept_graph, cfg.query_expansion_count = old_hyde, old_cg, old_qe

    def test_hyde_adds_unique_results_downweighted_in_score_space(self, mock_svc):
        """HyDE results not seen in normal search are added with their canonical
        score discounted by hyde_weight; distance provenance stays untouched."""
        normal_result = _make_result(source="normal.md", chunk_index=0)
        # Under cfg.max_distance (0.75): search() now applies the shared
        # relevance cutoff, and a far vector-only HyDE row is filtered like
        # any other unsupported far row.
        hyde_only_result = _make_result(source="hyde.md", chunk_index=0, distance=0.6)
        mock_svc.store.search.side_effect = lambda *args, query_text=None, **kwargs: (
            [normal_result] if query_text else [hyde_only_result]
        )
        mock_svc.provider.chat.return_value = _text_result("hypothetical document")
        # Disable query expansion so the HyDE path owns the second
        # store.search call.
        cfg.query_expansion_count = 0
        cfg.hyde = True
        cfg.hyde_weight = 0.5
        try:
            results = get_services().searcher.search("vague question")
            sources = {r.source for r in results}
            assert "normal.md" in sources
            assert "hyde.md" in sources
            hyde_r = next(r for r in results if r.source == "hyde.md")
            assert hyde_r.score == pytest.approx((1.0 - 0.6) * 0.5)
            assert hyde_r.distance == pytest.approx(0.6)
        finally:
            cfg.query_expansion_count = 3
            cfg.hyde = False
            cfg.hyde_weight = 0.7


class TestHydeMergeLegacyScore:
    def test_hit_without_a_score_is_appended_unchanged(self, mock_svc):
        """A pre-score row has nothing to discount, so it joins the pool as it is."""
        legacy = _make_result(source="legacy.md", score=None)
        results: list = []
        seen: set = set()
        searcher = get_services().searcher
        with mock.patch.object(searcher, "_hyde_search", return_value=[legacy]):
            _merge_hyde(searcher, "q", results, seen, 5, None, [])
        assert results == [legacy]
        assert results[0].score is None
        assert seen == {("legacy.md", 0)}


class TestKnownItemTitleRoute:
    """Human titles resolve like filenames (repro: 'summarize Frankenstein'
    on a corpus of '<Title>.txt' novels ran topical top-k and pulled a stray
    chunk from another book). A known-item shape plus a token-exact stem
    match routes; anything else stays topical."""

    def _source(self, filename, title=None):
        return {
            "filename": filename,
            "file_hash": "h",
            "ingested_at": "",
            "chunk_count": 2,
            "title": title,
        }

    def _index(self, mock_svc, filenames, titles=None):
        sources = [self._source(f, (titles or {}).get(f)) for f in filenames]

        def get_sources(search=None, limit=None, offset=0):
            if not search:
                return sources[:limit]
            return [
                s
                for s in sources
                if search.lower() in s["filename"].lower()
                or search.lower() in (s["title"] or "").lower()
            ][:limit]

        mock_svc.store.get_sources.side_effect = get_sources
        mock_svc.store.get_chunks_by_source.return_value = [
            _make_result(source=filenames[0], chunk="opening", chunk_index=0),
            _make_result(source=filenames[0], chunk="ending", chunk_index=1),
        ]

    @pytest.mark.parametrize(
        ("question", "title"),
        [
            ("summarize Frankenstein", "Frankenstein"),
            ("Résume Frankenstein.", "Frankenstein"),
            ("Fasse Frankenstein zusammen", "Frankenstein"),
            ("what is Frankenstein about?", "Frankenstein"),
            ("describe frankenstein", "frankenstein"),
        ],
    )
    def test_title_shapes_resolve_the_document(self, mock_svc, question, title):
        self._index(mock_svc, ["Frankenstein.txt", "The Prince.txt"])
        _intent_reply(mock_svc, kind="known_item", title=title)
        results = get_services().searcher.search(question)
        assert [r.chunk for r in results] == ["opening", "ending"]
        assert all(r.score == 1.0 for r in results)
        mock_svc.store.search.assert_not_called()

    @pytest.mark.parametrize(
        ("filenames", "title", "resolved"),
        [
            (["The Prince.txt", "Frankenstein.txt"], "prince", "The Prince.txt"),
            (["The Prince.txt", "Frankenstein.txt"], "the prince", "The Prince.txt"),
            (
                ["Plan de refroidissement.md", "Notes.md"],
                "le plan de refroidissement",
                "Plan de refroidissement.md",
            ),
            (
                ["Plan de refroidissement.md", "Notes.md"],
                "un nouveau plan de refroidissement",
                None,
            ),
            (
                ["Cooling Loop Redesign.md", "Notes.md"],
                "the cooling loop redesign",
                "Cooling Loop Redesign.md",
            ),
        ],
        ids=[
            "file-has-article",
            "both-have-article",
            "title-has-article-fr",
            "two-extra-words",
            "title-has-article",
        ],
    )
    def test_one_leading_word_may_differ_between_title_and_stem(
        self, mock_svc, filenames, title, resolved
    ):
        self._index(mock_svc, filenames)
        _intent_reply(mock_svc, kind="known_item", title=title)
        get_services().searcher.search("summarize it")
        if resolved:
            mock_svc.store.get_chunks_by_source.assert_called_once_with(
                resolved, SourceType.DOCUMENT
            )
        else:
            mock_svc.store.get_chunks_by_source.assert_not_called()

    def test_a_leading_word_title_searches_twice_with_the_candidate_limit(self, mock_svc):
        self._index(mock_svc, ["Prince.txt", "Frankenstein.txt"])
        _intent_reply(mock_svc, kind="known_item", title="the prince")
        get_services().searcher.search("summarize the prince")
        assert mock_svc.store.get_sources.call_args_list == [
            mock.call(search="the prince", limit=50),
            mock.call(search="prince", limit=50),
        ]
        mock_svc.store.get_chunks_by_source.assert_called_once_with(
            "Prince.txt", SourceType.DOCUMENT
        )

    def test_a_one_word_title_searches_once(self, mock_svc):
        self._index(mock_svc, ["Frankenstein.txt"])
        _intent_reply(mock_svc, kind="known_item", title="Frankenstein")
        get_services().searcher.search("summarize Frankenstein")
        assert mock_svc.store.get_sources.call_args_list == [
            mock.call(search="Frankenstein", limit=50)
        ]

    def test_decoys_that_share_the_last_words_do_not_hide_the_title(self, mock_svc):
        """The pre-filter drops exactly one leading word: a library past the
        candidate limit full of near titles must still yield the real one."""
        decoys = [f"Loop Redesign {i}.md" for i in range(60)]
        self._index(mock_svc, [*decoys, "Cooling Loop Redesign.md"])
        _intent_reply(mock_svc, kind="known_item", title="the cooling loop redesign")
        get_services().searcher.search("summarize it")
        mock_svc.store.get_chunks_by_source.assert_called_once_with(
            "Cooling Loop Redesign.md", SourceType.DOCUMENT
        )

    def test_a_topical_reply_naming_a_title_word_is_not_hijacked(self, mock_svc):
        """A reply that is not a known item never reaches title resolution, even
        when a document stem appears in the question."""
        self._index(mock_svc, ["Storms.txt"])
        _intent_reply(mock_svc, kind="topical", title="Storms")
        mock_svc.store.search.return_value = [_make_result(source="Storms.txt")]
        get_services().searcher.search("how do storms form near the coast?")
        mock_svc.store.get_chunks_by_source.assert_not_called()

    def test_a_known_item_reply_with_no_title_stays_topical(self, mock_svc):
        self._index(mock_svc, ["Storms.txt"])
        _intent_reply(mock_svc, kind="known_item", title="")
        mock_svc.store.search.return_value = [_make_result(source="Storms.txt")]
        get_services().searcher.search("summarize it")
        mock_svc.store.get_chunks_by_source.assert_not_called()

    def test_a_failed_call_stays_topical(self, mock_svc):
        self._index(mock_svc, ["Frankenstein.txt"])
        mock_svc.provider.chat.side_effect = RuntimeError("server busy")
        mock_svc.store.search.return_value = [_make_result(source="Frankenstein.txt")]
        get_services().searcher.search("summarize Frankenstein")
        mock_svc.store.get_chunks_by_source.assert_not_called()

    def test_a_follow_up_rewritten_into_a_known_item_question_routes_as_known_item(
        self, mock_svc, monkeypatch
    ):
        """The follow-up reads topical; the rewrite names the book, so the route comes
        from the rewrite's own classification."""
        monkeypatch.setattr(cfg, "history_rewrite", True)
        self._index(mock_svc, ["Frankenstein.txt", "The Prince.txt"])
        known = _text_result(json.dumps({"kind": "known_item", "title": "Frankenstein"}))
        topical = _text_result(json.dumps({"kind": "topical"}))

        def chat(messages, **kwargs):
            content = messages[0]["content"]
            if content.startswith(_INTENT_PROMPT_HEAD):
                return known if "summarize Frankenstein" in content else topical
            return _text_result("summarize Frankenstein")

        mock_svc.provider.chat.side_effect = chat
        history = [
            {"role": "user", "content": "what books are here"},
            {"role": "assistant", "content": "Frankenstein and The Prince."},
        ]
        rag = get_services().searcher.build_rag_context("and the first one?", history=history)
        assert rag.retrieval_query == "summarize Frankenstein"
        mock_svc.store.get_chunks_by_source.assert_called_once_with(
            "Frankenstein.txt", SourceType.DOCUMENT
        )
        mock_svc.store.search.assert_not_called()

    def test_a_filename_resolves_without_a_model_call(self, mock_svc):
        self._index(mock_svc, ["Frankenstein.txt"])
        get_services().searcher.search("summarize Frankenstein.txt")
        mock_svc.store.get_chunks_by_source.assert_called_once()
        mock_svc.provider.chat.assert_not_called()

    def test_partial_title_does_not_resolve(self, mock_svc):
        """'report' against 'Annual Report 2020.txt' is not a token-exact stem
        match; the turn stays topical."""
        self._index(mock_svc, ["Annual Report 2020.txt"])
        _intent_reply(mock_svc, kind="known_item", title="the report")
        mock_svc.store.search.return_value = [_make_result()]
        get_services().searcher.search("summarize the report")
        mock_svc.store.get_chunks_by_source.assert_not_called()

    def test_ambiguous_title_falls_back_to_topical(self, mock_svc):
        self._index(mock_svc, ["Notes.txt", "notes.md"])
        _intent_reply(mock_svc, kind="known_item", title="notes")
        mock_svc.store.search.return_value = [_make_result()]
        get_services().searcher.search("summarize notes")
        mock_svc.store.get_chunks_by_source.assert_not_called()

    def test_stored_title_resolves_when_filename_differs(self, mock_svc):
        """A note whose ingested H1 title differs from its filename routes by
        that title: the flagship summarize-by-title case."""
        self._index(
            mock_svc,
            ["notes-2024.md", "The Prince.txt"],
            titles={"notes-2024.md": "Frankenstein Analysis"},
        )
        _intent_reply(mock_svc, kind="known_item", title="Frankenstein Analysis")
        results = get_services().searcher.search("summarize Frankenstein Analysis")
        assert [r.chunk for r in results] == ["opening", "ending"]
        mock_svc.store.get_chunks_by_source.assert_called_once_with(
            "notes-2024.md", SourceType.DOCUMENT
        )

    def test_stored_title_shared_by_two_sources_stays_topical(self, mock_svc):
        self._index(
            mock_svc,
            ["a.md", "b.md"],
            titles={"a.md": "Weekly Sync", "b.md": "Weekly Sync"},
        )
        _intent_reply(mock_svc, kind="known_item", title="Weekly Sync")
        mock_svc.store.search.return_value = [_make_result()]
        get_services().searcher.search("summarize Weekly Sync")
        mock_svc.store.get_chunks_by_source.assert_not_called()

    def test_the_ask_path_resolves_the_title_from_the_original_question(self, mock_svc):
        self._index(mock_svc, ["Frankenstein.txt"])
        _intent_reply(mock_svc, kind="known_item", title="Frankenstein")
        rag = get_services().searcher.build_rag_context("Résume Frankenstein")
        assert [r.chunk for r in rag.results] == ["opening", "ending"]
        mock_svc.store.search.assert_not_called()


class TestKnownItemRoute:
    def _source(self, filename):
        return {"filename": filename, "file_hash": "h", "ingested_at": "", "chunk_count": 2}

    def test_bare_search_routes_named_document(self, mock_svc):
        """The route covers every retrieval surface: bare search() (HTTP
        /api/search, MCP) resolves a document-naming query to that document
        instead of similarity neighbors of its wording."""
        mock_svc.store.get_sources.return_value = [self._source("survey_report.pdf")]
        mock_svc.store.get_chunks_by_source.return_value = [
            _make_result(source="survey_report.pdf", chunk="second", chunk_index=1),
            _make_result(source="survey_report.pdf", chunk="first", chunk_index=0),
        ]
        results = get_services().searcher.search("summarize survey_report.pdf")
        assert [r.chunk for r in results] == ["first", "second"]
        assert all(r.score == 1.0 for r in results)
        mock_svc.store.search.assert_not_called()
        mock_svc.embedder.embed_query.assert_not_called()

    def test_known_item_route_resolves_a_joined_bare_filename(self, mock_svc):
        filename = "می‌خواهم.pdf"
        mock_svc.store.get_sources.return_value = [self._source(filename)]
        mock_svc.store.get_chunks_by_source.return_value = [
            _make_result(source=filename, chunk="first", chunk_index=0)
        ]
        results = get_services().searcher.search(f"درباره {filename} بگو")
        assert [r.source for r in results] == [filename]
        mock_svc.store.search.assert_not_called()

    def test_known_item_route_refuses_half_a_joined_word(self, mock_svc):
        filename = "می‌خواهم.txt"
        mock_svc.store.get_sources.return_value = [self._source(filename)]
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            get_services().searcher.search('درباره "می" بگو')
        finally:
            cfg.query_expansion_count = 3
        mock_svc.store.get_chunks_by_source.assert_not_called()

    def test_bare_search_route_caps_at_return_budget(self, mock_svc):
        """A huge named document fills top_k with its head, past the per-source cap."""
        cfg.diversity_max_per_source = 1
        mock_svc.store.get_sources.return_value = [self._source("survey_report.pdf")]
        mock_svc.store.get_chunks_by_source.return_value = [
            _make_result(source="survey_report.pdf", chunk=f"c{i}", chunk_index=i)
            for i in range(100)
        ]
        results = get_services().searcher.search("summarize survey_report.pdf", top_k=5)
        assert [r.chunk_index for r in results] == list(range(5))

    def test_bare_search_skips_route_when_intent_routing_off(self, mock_svc):
        mock_svc.store.get_sources.return_value = [self._source("survey_report.pdf")]
        mock_svc.store.search.return_value = [_make_result()]
        cfg.intent_routing = False
        cfg.query_expansion_count = 0
        try:
            get_services().searcher.search("summarize survey_report.pdf")
        finally:
            cfg.intent_routing = True
            cfg.query_expansion_count = 3
        mock_svc.store.get_chunks_by_source.assert_not_called()
        mock_svc.store.search.assert_called_once()

    def test_structured_mode_prefix_bypasses_route(self, mock_svc):
        """An explicit mode: prefix is the user forcing a strategy; the
        known-item route must not override it."""
        mock_svc.store.get_sources.return_value = [self._source("survey_report.pdf")]
        mock_svc.store.bm25_probe.return_value = []
        get_services().searcher.search("term: survey_report.pdf")
        mock_svc.store.get_chunks_by_source.assert_not_called()

    def test_wiki_scoped_known_item_does_not_resolve_a_raw_document(self, mock_svc):
        """A ``wiki:`` question names a wiki page, not a raw document. Without
        resolving the prefix, build_rag_context leaves ``wiki:`` in the query,
        the known-item route pulls the raw file out of it, and the ask path is
        answered from the opposite pool from what search() returns."""
        cfg.wiki = True
        mock_svc.store.get_sources.return_value = [self._source("survey_report.pdf")]
        mock_svc.store.search.return_value = [
            _make_result(source="wiki/topics/tigers.md", chunk_type="wiki")
        ]
        get_services().searcher.build_rag_context("wiki: survey_report.pdf")
        # The raw document is never resolved through known-item under a wiki scope.
        mock_svc.store.get_chunks_by_source.assert_not_called()
        # It falls through to a wiki-scoped search instead.
        assert mock_svc.store.search.call_args.kwargs["chunk_type"] == ChunkType.WIKI

    def test_wiki_scoped_context_off_does_not_resolve_a_raw_document(self, mock_svc):
        """With the wiki off, a wiki: question must not resolve the named
        document from the raw pool. Resolving the prefix scopes the known-item
        route to wiki, which never routes a raw document, and the wiki-scoped
        search then refuses -- so the turn yields no context rather than the
        wrong pool's chunks."""
        cfg.wiki = False
        try:
            mock_svc.store.get_sources.return_value = [self._source("survey_report.pdf")]
            mock_svc.store.search.return_value = []
            result = get_services().searcher.build_rag_context("wiki: survey_report.pdf")
        finally:
            cfg.wiki = True
        assert result.refused
        mock_svc.store.get_chunks_by_source.assert_not_called()

    def test_named_document_bypasses_similarity_search(self, mock_svc):
        """A question naming one resolvable document gets that document's
        chunks in document order, not a similarity ranking."""
        mock_svc.store.get_sources.return_value = [self._source("survey_report.pdf")]
        mock_svc.store.get_chunks_by_source.return_value = [
            _make_result(source="survey_report.pdf", chunk="second", chunk_index=1),
            _make_result(source="survey_report.pdf", chunk="first", chunk_index=0),
        ]
        rag = get_services().searcher.build_rag_context("summarize survey_report.pdf")
        assert rag is not None
        results = rag.results
        assert [r.chunk for r in results] == ["first", "second"]
        assert all(r.score == 1.0 for r in results)
        mock_svc.store.search.assert_not_called()

    def test_numeric_reference_resolves_against_zero_padded_ids(self, mock_svc):
        """The private-corpus failure shape: a bare number must resolve to the
        one zero-padded id that token-matches it, not fall back to topical
        because substring search also hit a longer number."""
        mock_svc.store.get_sources.return_value = [
            self._source("ARC-REC-00000482.pdf"),
            self._source("ARC-REC-00010482.pdf"),
        ]
        mock_svc.store.get_chunks_by_source.return_value = [
            _make_result(source="ARC-REC-00000482.pdf", chunk="body", chunk_index=0)
        ]
        rag = get_services().searcher.build_rag_context('summarize "482"')
        assert rag is not None
        mock_svc.store.get_chunks_by_source.assert_called_once_with(
            "ARC-REC-00000482.pdf", SourceType.DOCUMENT
        )
        mock_svc.store.search.assert_not_called()

    def test_quoted_title_resolves_via_unique_substring_match(self, mock_svc):
        """A quoted multi-word title never token-matches a hyphenated
        filename; when substring search finds exactly one source, that
        uniqueness still routes."""
        mock_svc.store.get_sources.return_value = [self._source("harbor-survey-2010.pdf")]
        mock_svc.store.get_chunks_by_source.return_value = [
            _make_result(source="harbor-survey-2010.pdf", chunk="body", chunk_index=0)
        ]
        rag = get_services().searcher.build_rag_context('summarize "harbor survey 2010"')
        assert rag is not None
        mock_svc.store.get_chunks_by_source.assert_called_once_with(
            "harbor-survey-2010.pdf", SourceType.DOCUMENT
        )

    def test_routed_document_fits_the_served_context_window(self, mock_svc):
        """The campaign's overflow failure: the route pulls a whole document,
        and the budget must trim to the engine's ACTUAL serving window, not
        the configured target, or /api/ask hard-fails with a 400."""
        mock_svc.store.get_sources.return_value = [self._source("survey_report.pdf")]
        # A document far larger than the serving window: 200 chunks x ~400 tokens.
        mock_svc.store.get_chunks_by_source.return_value = [
            _make_result(source="survey_report.pdf", chunk="word " * 400, chunk_index=i)
            for i in range(200)
        ]
        mock_svc.provider.served_chat_ctx.return_value = 8192
        cfg.num_ctx = None
        rag = get_services().searcher.build_rag_context("summarize survey_report.pdf")
        assert rag is not None
        results, messages = rag.results, rag.messages
        prompt_tokens = sum(len(m["content"]) // 4 for m in messages)
        assert prompt_tokens <= 8192
        # Document order preserved after trimming: the head survives.
        assert [r.chunk_index for r in results] == list(range(len(results)))

    # At the last four windows a budget that counts 16 tokens too few (the message
    # overhead or the template) fits one more chunk, and the prompt passes the limit.
    @pytest.mark.parametrize("window", [8192, 16384, 24576, 32768, 8256, 16440, 24624, 32808])
    def test_dense_text_budgets_conservatively(self, mock_svc, window):
        """A long document is trimmed so the prompt fills the window and no more.

        Each chunk is small against the slack, so a miscount of the system
        prompt, the message overhead, the template, the per-source cost, the
        reserve or the neighbor widening changes the kept set. The prompt is
        costed here with literals, not with the product's estimator: 3
        characters per token, 8 tokens per message, and a window less 1024 for
        the answer and 128 for the margin.
        ``test_overflow_from_provider_retries_once_with_tighter_fit`` covers the
        refit after an engine overflow, which this test does not.
        """
        # The long name makes each block's header cost what the budget reserves per source.
        name = "survey_report_regional_household_panel_wave_two_v123.pdf"
        mock_svc.store.get_sources.return_value = [self._source(name)]
        body = ("4471 0482 9001 " * 20).strip()[:295]
        given = 400
        # Each chunk has 299 characters and differs from its neighbors, so widening
        # cannot merge them.
        document = [
            _make_result(source=name, chunk=f"{i:03d} {body}", chunk_index=i) for i in range(given)
        ]
        chunk = document[0].chunk
        mock_svc.store.get_chunks_by_source.return_value = document
        mock_svc.store.get_chunks_by_indices.side_effect = lambda source, source_type, indices: [
            document[i] for i in indices if i < given
        ]
        cfg.neighbor_expansion = 1
        # The window is set here: without num_ctx the budget reads
        # chat_n_ctx_target, whose default scales with the host's RAM.
        cfg.num_ctx = window
        mock_svc.provider.served_chat_ctx.return_value = window
        rag = get_services().searcher.build_rag_context(f"summarize {name}")
        assert rag is not None
        assert 0 < len(rag.results) < given
        limit = window - 1024 - 128
        prompt = sum(-(-len(m["content"]) // 3) + 8 for m in rag.messages)
        # The budget may leave less than one chunk (and the 16-token template) unused.
        one_chunk = -(-len(chunk) // 3) + 24
        assert limit - one_chunk - 16 <= prompt <= limit, (prompt, limit, len(rag.results))

    def test_overflow_from_provider_retries_once_with_tighter_fit(self, mock_svc):
        """When the engine still reports overflow, ask refits and retries
        instead of surfacing a hard failure."""
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        mock_svc.store.get_sources.return_value = [self._source("survey_report.pdf")]
        mock_svc.store.get_chunks_by_source.return_value = [
            _make_result(source="survey_report.pdf", chunk="word " * 400, chunk_index=i)
            for i in range(40)
        ]
        mock_svc.provider.served_chat_ctx.return_value = 8192
        _answer_stream(
            mock_svc,
            ProviderError("overflow", kind=ProviderErrorKind.CONTEXT_OVERFLOW),
            _text_result("fits now [1]"),
        )
        result = get_services().searcher.ask_raw("summarize survey_report.pdf")
        assert result.answer.startswith("fits now")
        answer_calls = _calls_beyond_intent(mock_svc)
        assert len(answer_calls) == 2
        first = answer_calls[0].args[0][-1]["content"]
        second = answer_calls[1].args[0][-1]["content"]
        assert len(second) < len(first)

    def test_overflow_retry_reports_the_tighter_fits_drops(self, mock_svc):
        """After an overflow refit, kept and dropped partition the retrieved
        set: every chunk is either in the answer's context or named as shed."""
        from lilbee.providers.base import ProviderError, ProviderErrorKind

        mock_svc.store.get_sources.return_value = [self._source("survey_report.pdf")]
        mock_svc.store.get_chunks_by_source.return_value = [
            _make_result(source="survey_report.pdf", chunk="word " * 400, chunk_index=i)
            for i in range(40)
        ]
        mock_svc.provider.served_chat_ctx.return_value = 8192
        _answer_stream(
            mock_svc,
            ProviderError("overflow", kind=ProviderErrorKind.CONTEXT_OVERFLOW),
            _text_result("fits now [1]"),
        )
        result = get_services().searcher.ask_raw("summarize survey_report.pdf")
        kept = {r.chunk_index for r in result.sources}
        dropped = {r.chunk_index for r in result.dropped_sources}
        assert dropped, "the tighter refit must shed chunks and say so"
        assert kept.isdisjoint(dropped)
        assert kept | dropped == set(range(40))

    def test_budget_falls_back_to_config_when_served_ctx_unknown(self, mock_svc):
        mock_svc.store.get_sources.return_value = [self._source("survey_report.pdf")]
        mock_svc.store.get_chunks_by_source.return_value = [
            _make_result(source="survey_report.pdf", chunk="word " * 400, chunk_index=i)
            for i in range(200)
        ]
        mock_svc.provider.served_chat_ctx.return_value = None
        cfg.num_ctx = 4096
        try:
            rag = get_services().searcher.build_rag_context("summarize survey_report.pdf")
        finally:
            cfg.num_ctx = None
        assert rag is not None
        messages = rag.messages
        assert sum(len(m["content"]) // 4 for m in messages) <= 4096

    def test_docket_reference_resolves_by_content_concentration(self, mock_svc):
        """A reference that appears in a document's text but not its filename
        (a docket number) resolves when BM25 hits concentrate in one source."""
        mock_svc.store.get_sources.return_value = []
        mock_svc.store.bm25_probe.return_value = [
            _make_result(source="scan_aa17.pdf", chunk_index=i, bm25_score=20.0 - i)
            for i in range(6)
        ]
        mock_svc.store.get_chunks_by_source.return_value = [
            _make_result(source="scan_aa17.pdf", chunk="body", chunk_index=0)
        ]
        rag = get_services().searcher.build_rag_context('summarize "482"')
        assert rag is not None
        mock_svc.store.get_chunks_by_source.assert_called_once_with(
            "scan_aa17.pdf", SourceType.DOCUMENT
        )
        mock_svc.store.search.assert_not_called()

    def test_multiple_token_owners_stay_topical_without_probing(self, mock_svc):
        """Two files legitimately carrying the same reference token (a split
        document) are true ambiguity: no route, and no content probe either,
        since the filenames already prove the reference is shared."""
        mock_svc.store.get_sources.return_value = [
            self._source("ARC-482-part1.pdf"),
            self._source("ARC-482-part2.pdf"),
        ]
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            get_services().searcher.build_rag_context('summarize "482"')
        finally:
            cfg.query_expansion_count = 3
        mock_svc.store.get_chunks_by_source.assert_not_called()
        mock_svc.store.search.assert_called_once()

    def test_scattered_content_hits_stay_topical(self, mock_svc):
        """A reference mentioned across many documents (a number cited in
        related filings) must not route: concentration is the signal."""
        mock_svc.store.get_sources.return_value = []
        mock_svc.store.bm25_probe.return_value = [
            _make_result(source=f"scan_{i}.pdf", chunk_index=0, bm25_score=20.0 - i)
            for i in range(6)
        ]
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            get_services().searcher.build_rag_context('summarize "482"')
        finally:
            cfg.query_expansion_count = 3
        mock_svc.store.get_chunks_by_source.assert_not_called()
        mock_svc.store.search.assert_called_once()

    def test_numeric_ref_with_only_substring_hit_stays_topical(self, mock_svc):
        """ "12" inside "notes-2012" is a false match; a numeric reference that
        token-matches nothing must not route via the substring fallback."""
        mock_svc.store.get_sources.return_value = [self._source("notes-2012.pdf")]
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            get_services().searcher.build_rag_context('summarize "12"')
        finally:
            cfg.query_expansion_count = 3
        mock_svc.store.get_chunks_by_source.assert_not_called()
        mock_svc.store.search.assert_called_once()

    @pytest.mark.parametrize(
        ("question", "filename"),
        [
            pytest.param('summarize "we"', "notes/DSO Web Hosting.md", id="we"),
            pytest.param('summarize "port"', "Airport Signage.md", id="port"),
        ],
    )
    def test_reference_inside_a_word_stays_topical(self, mock_svc, question, filename):
        """A unique substring candidate routes only when the reference lands on
        whole tokens of the stem: "we" inside "Web" once replaced the whole
        retrieval context with that one note."""
        mock_svc.store.get_sources.return_value = [self._source(filename)]
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            get_services().searcher.build_rag_context(question)
        finally:
            cfg.query_expansion_count = 3
        mock_svc.store.get_chunks_by_source.assert_not_called()
        mock_svc.store.search.assert_called_once()

    def test_ambiguous_reference_falls_back_to_topical(self, mock_svc):
        mock_svc.store.get_sources.return_value = [
            self._source("report_12a.pdf"),
            self._source("report_12b.pdf"),
        ]
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            get_services().searcher.build_rag_context('summarize "12"')
        finally:
            cfg.query_expansion_count = 3
        mock_svc.store.search.assert_called_once()

    def test_disabled_by_config(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        cfg.intent_routing = False
        cfg.query_expansion_count = 0
        try:
            get_services().searcher.build_rag_context("summarize survey_report.pdf")
        finally:
            cfg.intent_routing = True
            cfg.query_expansion_count = 3
        mock_svc.store.get_sources.assert_not_called()
        mock_svc.store.search.assert_called_once()

    def test_resolved_source_with_no_chunks_falls_back(self, mock_svc):
        mock_svc.store.get_sources.return_value = [self._source("survey_report.pdf")]
        mock_svc.store.get_chunks_by_source.return_value = []
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            get_services().searcher.build_rag_context("summarize survey_report.pdf")
        finally:
            cfg.query_expansion_count = 3
        mock_svc.store.search.assert_called_once()


class TestAggregateRoute:
    """A count question gets an exact scan answer from the route the intent call names."""

    @pytest.mark.parametrize(
        ("question", "term"),
        [
            ("how many documents mention the observatory?", "observatory"),
            ("Combien de documents mentionnent l'observatoire ?", "observatoire"),
            ("観測所について書かれた文書はいくつありますか。", "観測所"),
        ],
        ids=["en", "fr", "ja"],
    )
    def test_term_count_answers_from_the_scan_in_any_language(self, mock_svc, question, term):
        _intent_reply(mock_svc, kind="term_mentions", term=term)
        mock_svc.store.count_term_mentions.return_value = (412, 57)
        result = get_services().searcher.ask_raw(question)
        assert "57 documents" in result.answer
        assert "412 passages" in result.answer
        assert f"{term!r}" in result.answer
        mock_svc.store.count_term_mentions.assert_called_once_with(term)
        mock_svc.provider.chat.assert_called_once()
        mock_svc.store.search.assert_not_called()

    @pytest.mark.parametrize(
        "question",
        [
            "how many documents are there?",
            "Wie viele Dokumente gibt es?",
            "文書は全部でいくつ\N{FULLWIDTH QUESTION MARK}",
        ],
        ids=["en", "de", "ja"],
    )
    def test_total_count_in_any_language(self, mock_svc, question):
        _intent_reply(mock_svc, kind="total_sources")
        mock_svc.store.count_sources.return_value = 369
        mock_svc.store.count_chunks.return_value = 123456
        result = get_services().searcher.ask_raw(question)
        assert "369" in result.answer
        assert "123456" in result.answer

    def test_stream_path_routes_aggregates_too(self, mock_svc):
        _intent_reply(mock_svc, kind="term_mentions", term="kerosene")
        mock_svc.store.count_term_mentions.return_value = (10, 3)
        tokens = list(
            get_services().searcher.ask_stream("¿cuántos documentos mencionan queroseno?")
        )
        text = "".join(t.content for t in tokens)
        assert "3 documents" in text
        mock_svc.provider.chat.assert_called_once()

    def test_a_topical_reply_is_searched(self, mock_svc, monkeypatch):
        monkeypatch.setattr(cfg, "query_expansion_count", 0)
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.side_effect = [
            _text_result('{"kind": "topical"}'),
            _text_result("an answer [1]"),
        ]
        result = get_services().searcher.ask_raw("what did the keeper record in October?")
        assert result.sources
        mock_svc.store.count_term_mentions.assert_not_called()

    def test_disabled_by_config_makes_no_call_and_goes_topical(self, mock_svc, monkeypatch):
        monkeypatch.setattr(cfg, "intent_routing", False)
        monkeypatch.setattr(cfg, "query_expansion_count", 0)
        monkeypatch.setattr(cfg, "temporal_filtering", False)
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.return_value = _text_result("an answer [1]")
        get_services().searcher.ask_raw("how many documents mention the observatory?")
        mock_svc.store.count_term_mentions.assert_not_called()
        mock_svc.store.search.assert_called_once()
        mock_svc.provider.chat.assert_called_once()


class TestTypedAggregates:
    @pytest.fixture()
    def part_schema(self, mock_svc):
        return _hold_schema(mock_svc, _PART_SCHEMA)

    def test_distinct_count_answers_exactly(self, mock_svc, part_schema):
        _intent_reply(mock_svc, kind="distinct_type", type="part_number")
        mock_svc.store.entity_value_counts.return_value = (57, 12)
        result = get_services().searcher.ask_raw("Combien de numéros de pièce distincts ?")
        assert "12 distinct part number values" in result.answer
        assert "57 mentions" in result.answer
        mock_svc.store.entity_value_counts.assert_called_once_with("part_number")

    def test_a_type_named_by_synonym_counts_that_type(self, mock_svc, part_schema):
        _intent_reply(mock_svc, kind="distinct_type", type="part")
        mock_svc.store.entity_value_counts.return_value = (57, 12)
        result = get_services().searcher.ask_raw("how many distinct parts are recorded?")
        assert "12 distinct part number values" in result.answer

    def test_association_answers_grouped_counts(self, mock_svc, part_schema):
        _intent_reply(mock_svc, kind="type_association", type="part_number", group_type="depot")
        mock_svc.store.entity_association_counts.return_value = {"fresno": 3, "reno": 1}
        result = get_services().searcher.ask_raw("Wie viele Teile hat jedes Depot?")
        assert "fresno: 3" in result.answer
        assert "reno: 1" in result.answer
        mock_svc.store.entity_association_counts.assert_called_once_with(
            "part_number", grouped_by="depot"
        )

    def test_a_type_the_library_does_not_hold_is_searched(self, mock_svc, part_schema, monkeypatch):
        monkeypatch.setattr(cfg, "query_expansion_count", 0)
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.side_effect = [
            _text_result('{"kind": "distinct_type", "type": "vessel"}'),
            _text_result("an answer [1]"),
        ]
        result = get_services().searcher.ask_raw("how many distinct vessels are recorded?")
        assert "Countable entity types" not in result.answer
        mock_svc.store.search.assert_called_once()

    def test_empty_extraction_says_so(self, mock_svc, part_schema):
        _intent_reply(mock_svc, kind="distinct_type", type="part_number")
        mock_svc.store.entity_value_counts.return_value = (0, 0)
        result = get_services().searcher.ask_raw("how many distinct part numbers are there?")
        assert "extracted yet" in result.answer

    def test_association_with_an_unheld_group_type_declines(self, mock_svc, part_schema):
        _intent_reply(mock_svc, kind="type_association", type="part_number", group_type="vessel")
        result = get_services().searcher.ask_raw("how many parts is each vessel associated with?")
        assert "Countable entity types" in result.answer

    def test_association_with_no_extracted_rows_says_so(self, mock_svc, part_schema):
        _intent_reply(mock_svc, kind="type_association", type="part_number", group_type="depot")
        mock_svc.store.entity_association_counts.return_value = {}
        result = get_services().searcher.ask_raw("how many parts is each depot associated with?")
        assert "extracted yet" in result.answer

    def test_without_a_schema_a_count_is_searched(self, mock_svc, monkeypatch):
        monkeypatch.setattr(cfg, "query_expansion_count", 0)
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.side_effect = [
            _text_result('{"kind": "distinct_type", "type": "part_number"}'),
            _text_result("an answer [1]"),
        ]
        result = get_services().searcher.ask_raw("how many distinct part numbers are there?")
        assert result.answer == "an answer [1]"
        mock_svc.store.search.assert_called_once()


class TestRecordCountRefusal:
    """A record count is refused when the type the call names is held; anything else is searched."""

    @pytest.fixture(autouse=True)
    def _searchable(self, mock_svc, monkeypatch):
        monkeypatch.setattr(cfg, "query_expansion_count", 0)
        mock_svc.store.search.return_value = [_make_result()]

    @pytest.mark.parametrize(
        ("schema", "question", "held"),
        [
            (
                _SCHOOL_SCHEMA,
                "how many admission references are filed in the library?",
                "admission_reference",
            ),
            (
                _SCHOOL_SCHEMA,
                "Combien de références d'admission sont classées ?",
                "admission_reference",
            ),
            (_PART_SCHEMA, "Wie viele Teilenummern sind abgelegt?", "part_number"),
            (_PART_SCHEMA, "部品番号はいくつ登録されていますか。", "part_number"),
        ],
        ids=["school-en", "school-fr", "parts-de", "parts-ja"],
    )
    def test_a_held_type_is_refused_in_any_language_and_domain(
        self, mock_svc, schema, question, held
    ):
        _hold_schema(mock_svc, schema)
        _intent_reply(mock_svc, kind="record_count", type=held)
        result = get_services().searcher.ask_raw(question)
        assert "Countable entity types" in result.answer
        mock_svc.store.search.assert_not_called()
        mock_svc.provider.chat.assert_called_once()

    def test_the_refusal_lists_every_held_type_and_the_other_counts(self, mock_svc):
        _hold_schema(mock_svc, _SCHOOL_SCHEMA)
        _intent_reply(mock_svc, kind="record_count", type="admission_reference")
        answer = get_services().searcher.route_direct_answer("how many admission references?")
        assert answer == (
            "That count isn't answerable from the extracted records. Countable "
            "entity types in this index: admission reference, year group. I can "
            "also count documents or passages that mention a specific term."
        )

    @pytest.mark.parametrize(
        ("schema", "type_name"),
        [(_SCHOOL_SCHEMA, "part_number"), (_PART_SCHEMA, "admission_reference")],
        ids=["school-asks-parts", "parts-asks-school"],
    )
    def test_a_type_the_library_does_not_hold_is_searched(self, mock_svc, schema, type_name):
        _hold_schema(mock_svc, schema)
        _intent_reply(mock_svc, kind="record_count", type=type_name)
        assert get_services().searcher.route_direct_answer("how many are filed here?") is None

    def test_a_fact_question_is_searched_whole(self, mock_svc):
        _hold_schema(mock_svc, _SCHOOL_SCHEMA)
        mock_svc.provider.chat.side_effect = [
            _text_result('{"kind": "topical"}'),
            _text_result("an answer [1]"),
        ]
        result = get_services().searcher.ask_raw("how many pupils go to the school?")
        assert result.answer == "an answer [1]"
        mock_svc.store.search.assert_called_once()

    def test_a_record_count_that_names_no_type_is_searched(self, mock_svc):
        _hold_schema(mock_svc, _SCHOOL_SCHEMA)
        _intent_reply(mock_svc, kind="record_count", type="")
        assert get_services().searcher.route_direct_answer("how many are filed here?") is None

    def test_a_hyphenated_or_spaced_type_name_still_resolves(self, mock_svc):
        _hold_schema(mock_svc, _SCHOOL_SCHEMA)
        _intent_reply(mock_svc, kind="record_count", type="Year-Group")
        answer = get_services().searcher.route_direct_answer("how many year groups?")
        assert answer is not None
        assert "Countable entity types" in answer

    @pytest.mark.parametrize(
        "reply",
        [
            {"kind": "record_count", "type": "admission_reference"},
            {"kind": "total_sources"},
            {"kind": "term_mentions", "term": "uniform"},
            {"kind": "distinct_type", "type": "admission_reference"},
            {"kind": "type_association", "type": "admission_reference", "group_type": "year_group"},
        ],
        ids=["records", "total", "term", "distinct", "association"],
    )
    def test_intent_routing_off_never_routes(self, mock_svc, monkeypatch, reply):
        _hold_schema(mock_svc, _SCHOOL_SCHEMA)
        _intent_reply(mock_svc, **reply)
        monkeypatch.setattr(cfg, "intent_routing", False)
        assert get_services().searcher.route_direct_answer("how many are filed here?") is None

    def test_only_an_answered_count_logs_the_aggregate_route(self, mock_svc, caplog):
        _hold_schema(mock_svc, _SCHOOL_SCHEMA)
        searcher = get_services().searcher
        with caplog.at_level("INFO", logger="lilbee.retrieval.query.searcher"):
            _intent_reply(mock_svc, kind="record_count", type="pupil")
            assert searcher.route_direct_answer("how many pupils go to the school?") is None
            assert "Aggregate route" not in caplog.text
            _intent_reply(mock_svc, kind="record_count", type="admission_reference")
            assert searcher.route_direct_answer("how many admission references are filed?")
            assert "Aggregate route: record_count" in caplog.text


class TestHistoryCondensation:
    _HISTORY: ClassVar[list[dict[str, str]]] = [
        {"role": "user", "content": "who kept the lighthouse journal at Split Rock"},
        {"role": "assistant", "content": "It was kept by E. Larsen [1]."},
    ]

    @pytest.fixture(autouse=True)
    def _rewrite_on(self, monkeypatch):
        monkeypatch.setattr(cfg, "history_rewrite", True)

    @pytest.mark.parametrize(
        "question",
        [
            "who designed the Split Rock lighthouse?",
            "Qui a conçu le phare de Split Rock ?",
            "スプリットロック灯台は誰が設計しましたか。",
        ],
        ids=["en", "fr", "ja"],
    )
    def test_a_question_the_model_hands_back_is_searched_as_typed(self, mock_svc, question):
        """Every turn with history asks the model; a question that already stands
        alone comes back unchanged, so retrieval sees it as typed and no rewrite
        is reported."""
        mock_svc.provider.chat.return_value = _text_result(question)
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            rag = get_services().searcher.build_rag_context(question, history=list(self._HISTORY))
        finally:
            cfg.query_expansion_count = 3
        assert rag.retrieval_query is None
        assert mock_svc.store.search.call_args[1]["query_text"] == question
        prompts = [c.args[0][0]["content"] for c in mock_svc.provider.chat.call_args_list]
        assert any(question in p and "who kept the lighthouse journal" in p for p in prompts)

    def test_follow_up_is_rewritten_for_retrieval(self, mock_svc):
        """Retrieval must see the standalone rewrite, not the pronouns; the
        answering prompt keeps the user's original wording."""
        rewritten = "when was the Split Rock lighthouse journal written"
        mock_svc.provider.chat.return_value = _text_result(rewritten)
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            rag = get_services().searcher.build_rag_context(
                "and when was it written?", history=list(self._HISTORY)
            )
        finally:
            cfg.query_expansion_count = 3
        assert rag is not None
        messages = rag.messages
        texts = [c[1]["query_text"] for c in mock_svc.store.search.call_args_list]
        assert texts == [rewritten, "and when was it written?"]
        assert "and when was it written?" in messages[-1]["content"]
        assert rewritten not in messages[-1]["content"]

    def test_no_history_means_no_rewrite_call(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            get_services().searcher.build_rag_context("standalone question")
        finally:
            cfg.query_expansion_count = 3
        [call] = mock_svc.provider.chat.call_args_list
        assert call.args[0][0]["content"].startswith("Classify this question")

    def test_falls_back_to_original_on_provider_error(self, mock_svc):
        mock_svc.provider.chat.side_effect = RuntimeError("no provider")
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            rag = get_services().searcher.build_rag_context(
                "and when was it written?", history=list(self._HISTORY)
            )
        finally:
            cfg.query_expansion_count = 3
        assert rag is not None
        assert mock_svc.store.search.call_args[1]["query_text"] == "and when was it written?"

    def test_disabled_by_config(self, mock_svc):
        cfg.history_rewrite = False
        cfg.query_expansion_count = 0
        mock_svc.store.search.return_value = [_make_result()]
        try:
            get_services().searcher.build_rag_context(
                "and when was it written?", history=list(self._HISTORY)
            )
        finally:
            cfg.query_expansion_count = 3
        [call] = mock_svc.provider.chat.call_args_list
        assert call.args[0][0]["content"].startswith("Classify this question")
        assert mock_svc.store.search.call_args[1]["query_text"] == "and when was it written?"

    def test_reasoning_stripped_from_rewrite(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result(
            "when was the Split Rock journal written", "the user means the journal"
        )
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            get_services().searcher.build_rag_context(
                "and when was it written?", history=list(self._HISTORY)
            )
        finally:
            cfg.query_expansion_count = 3
        expected = "when was the Split Rock journal written"
        texts = [c[1]["query_text"] for c in mock_svc.store.search.call_args_list]
        assert texts == [expected, "and when was it written?"]

    def test_context_carries_the_rewrite(self, mock_svc):
        """The query retrieval actually ran is on the context, so a client can
        show why an answer went off-topic."""
        rewritten = "when was the Split Rock lighthouse journal written"
        mock_svc.provider.chat.return_value = _text_result(rewritten)
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            rag = get_services().searcher.build_rag_context(
                "and when was it written?", history=list(self._HISTORY)
            )
        finally:
            cfg.query_expansion_count = 3
        assert rag is not None
        assert rag.retrieval_query == rewritten

    def test_context_carries_no_rewrite_when_the_question_stands(self, mock_svc):
        """No history means no rewrite, so nothing to surface."""
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            rag = get_services().searcher.build_rag_context("standalone question")
        finally:
            cfg.query_expansion_count = 3
        assert rag is not None
        assert rag.retrieval_query is None

    def test_memory_grounded_turn_carries_the_rewrite(self, mock_svc):
        """Retrieval found nothing and memory answers instead; the rewrite that
        was searched still reaches the caller."""
        rewritten = "when was the Split Rock lighthouse journal written"
        mock_svc.provider.chat.return_value = _text_result(rewritten)
        mock_svc.store.search.return_value = []
        mock_svc.store.bm25_probe.return_value = []
        mock_svc.store.get_memories.return_value = []
        mock_svc.store.search_memories.return_value = [_memory_fact("the journal is the user's")]
        cfg.memory_enabled = True
        cfg.query_expansion_count = 0
        try:
            rag = get_services().searcher.build_rag_context(
                "and when was it written?", history=list(self._HISTORY)
            )
        finally:
            cfg.memory_enabled = False
            cfg.query_expansion_count = 3
        assert rag is not None
        assert rag.retrieval_query == rewritten

    def test_ask_raw_carries_the_rewrite(self, mock_svc):
        rewritten = "when was the Split Rock lighthouse journal written"
        _answer_stream(mock_svc, _text_result(rewritten), _text_result("In 1910 [1]."))
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            result = get_services().searcher.ask_raw(
                "and when was it written?", history=list(self._HISTORY)
            )
        finally:
            cfg.query_expansion_count = 3
        assert result.retrieval_query == rewritten

    def test_ask_raw_carries_no_rewrite_without_history(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("In 1910 [1].")
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            result = get_services().searcher.ask_raw("standalone question")
        finally:
            cfg.query_expansion_count = 3
        assert result.retrieval_query is None

    def test_ask_stream_announces_the_rewrite_before_the_first_token(self, mock_svc):
        """The CLI and TUI stream path learns the rewrite the same way the SSE
        clients do: one notice ahead of the answer."""
        from lilbee.retrieval.reasoning import RetrievalNotice

        rewritten = "when was the Split Rock lighthouse journal written"
        _answer_stream(mock_svc, _text_result(rewritten), iter(["In 1910 [1]."]))
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            events = list(
                get_services().searcher.ask_stream(
                    "and when was it written?", history=list(self._HISTORY)
                )
            )
        finally:
            cfg.query_expansion_count = 3
        assert events[0] == RetrievalNotice(query=rewritten)
        assert not any(isinstance(e, RetrievalNotice) for e in events[1:])
        assert "In 1910 [1]." in _shown(events[1:])

    def test_ask_stream_announces_nothing_without_a_rewrite(self, mock_svc):
        from lilbee.retrieval.reasoning import RetrievalNotice

        mock_svc.provider.chat.side_effect = [
            _text_result('{"kind": "topical"}'),
            iter(["In 1910 [1]."]),
        ]
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            events = list(get_services().searcher.ask_stream("standalone question"))

        finally:
            cfg.query_expansion_count = 3
        assert not any(isinstance(e, RetrievalNotice) for e in events)

    def test_accepted_rewrite_logs_at_info(self, mock_svc, caplog):
        """The rewrite sits beside the other routing decisions in the log."""
        rewritten = "when was the Split Rock lighthouse journal written"
        mock_svc.provider.chat.return_value = _text_result(rewritten)
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            with caplog.at_level("INFO"):
                get_services().searcher.build_rag_context(
                    "and when was it written?", history=list(self._HISTORY)
                )
        finally:
            cfg.query_expansion_count = 3
        assert rewritten in caplog.text

    def test_turns_thinking_off(self, mock_svc):
        """A rewrite that comes back empty silently sends the pronouns to
        retrieval, which is the failure the rewrite exists to prevent."""
        mock_svc.provider.chat.return_value = _text_result("standalone question")
        rewritten = get_services().searcher._condense_question(
            "and when was it written?", list(self._HISTORY)
        )
        assert rewritten == "standalone question"
        assert mock_svc.provider.chat.call_args.kwargs["options"]["think"] is False

    def test_blank_rewrite_falls_back_to_the_raw_question(self, mock_svc):
        mock_svc.provider.chat.return_value = _text_result("  \n ")
        question = "and when was it written?"
        rewritten = get_services().searcher._condense_question(question, list(self._HISTORY))
        assert rewritten == question

    def test_repeats_the_rewrite_with_a_seed_and_no_prompt_cache(self, mock_svc):
        """An unseeded, cached rewrite gives other words, and so other rows, on a second run."""
        from lilbee.retrieval.query.expansion import SEARCH_SEED

        mock_svc.provider.chat.return_value = _text_result("standalone question")
        get_services().searcher._condense_question("and when was it written?", list(self._HISTORY))
        options = mock_svc.provider.chat.call_args.kwargs["options"]
        assert options["seed"] == SEARCH_SEED
        assert options["cache_prompt"] is False


class TestTypedRewriteFusion:
    """A rewrite that absorbed conversation context must not crowd out the
    typed question's own retrieval: the turn searches both and fuses."""

    _HISTORY: ClassVar[list[dict[str, str]]] = [
        {"role": "user", "content": "who kept the lighthouse journal at Split Rock"},
        {"role": "assistant", "content": "It was kept by E. Larsen [1]."},
    ]

    @pytest.fixture(autouse=True)
    def _rewrite_on(self, monkeypatch):
        monkeypatch.setattr(cfg, "history_rewrite", True)
        monkeypatch.setattr(cfg, "query_expansion_count", 0)

    def _build(self, mock_svc, question, rewritten, rewrite_rows, typed_rows, **kwargs):
        mock_svc.provider.chat.return_value = _text_result(rewritten)
        mock_svc.store.search.side_effect = [rewrite_rows, typed_rows]
        return get_services().searcher.build_rag_context(
            question, history=list(self._HISTORY), **kwargs
        )

    def test_both_rankings_reach_the_context(self, mock_svc):
        rewritten = "when was the Split Rock lighthouse journal written"
        rag = self._build(
            mock_svc,
            "and when was it written?",
            rewritten,
            [_make_result(source="rewrite.md", chunk="rewrite evidence")],
            [_make_result(source="typed.md", chunk="typed evidence")],
        )
        assert rag is not None
        assert {r.source for r in rag.results} == {"rewrite.md", "typed.md"}
        assert rag.retrieval_query == rewritten

    def test_typed_winner_survives_on_its_own_evidence(self, mock_svc):
        """The same chunk far from the rewrite but close to the typed
        question keeps the close distance through the fuse, so the relevance
        filter judges it on the evidence that found it."""
        rewritten = "when was the Split Rock lighthouse journal written"
        rag = self._build(
            mock_svc,
            "and when was it written?",
            rewritten,
            [_make_result(source="drift.md", chunk="drifted passage", distance=0.7)],
            [_make_result(source="drift.md", chunk="drifted passage", distance=0.2)],
        )
        assert rag is not None
        assert [r.source for r in rag.results] == ["drift.md"]
        assert rag.results[0].distance == pytest.approx(0.2)

    def test_typed_arm_makes_no_llm_call(self, mock_svc):
        """A rewritten turn asks the model for the condensed question and for that
        question's intent; the typed arm adds no call of its own."""
        self._build(
            mock_svc,
            "and when was it written?",
            "when was the Split Rock lighthouse journal written",
            [_make_result()],
            [_make_result(source="typed.md", chunk="typed evidence")],
        )
        assert len(_calls_beyond_intent(mock_svc)) == 1
        intent_calls = [c for c in mock_svc.provider.chat.call_args_list if _is_intent_call(c)]
        assert len(intent_calls) == 1
        assert (
            "when was the Split Rock lighthouse journal written"
            in intent_calls[0].args[0][0]["content"]
        )

    def test_silent_rewrite_arm_keeps_typed_results(self, mock_svc):
        """A rewrite that retrieves nothing no longer refuses the turn when
        the typed question matches."""
        rewritten = "when was the Split Rock lighthouse journal written"
        rag = self._build(
            mock_svc,
            "and when was it written?",
            rewritten,
            [],
            [_make_result(source="typed.md", chunk="typed evidence")],
        )
        assert rag is not None
        assert [r.source for r in rag.results] == ["typed.md"]
        assert rag.retrieval_query == rewritten

    def test_silent_typed_arm_keeps_rewrite_results(self, mock_svc):
        rewritten = "when was the Split Rock lighthouse journal written"
        rag = self._build(
            mock_svc,
            "and when was it written?",
            rewritten,
            [_make_result(source="rewrite.md", chunk="rewrite evidence")],
            [],
        )
        assert rag is not None
        assert [r.source for r in rag.results] == ["rewrite.md"]

    def test_no_rewrite_searches_once(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        rag = get_services().searcher.build_rag_context(
            "who designed the Split Rock lighthouse?", history=list(self._HISTORY)
        )
        assert rag is not None
        assert mock_svc.store.search.call_count == 1
        assert mock_svc.store.search.call_args[1]["query_text"] == (
            "who designed the Split Rock lighthouse?"
        )

    def test_structured_prefix_routes_the_typed_arm(self, mock_svc):
        """A mode prefix on the typed question reaches the typed arm's own
        search rather than polluting it as literal text."""
        term_row = _make_result(source="term.md", chunk="term evidence", bm25_score=9.0)
        mock_svc.store.bm25_probe.return_value = [term_row]
        rag = self._build(
            mock_svc,
            "term:it",
            "who kept the lighthouse journal",
            [_make_result(source="rewrite.md", chunk="rewrite evidence")],
            [],
        )
        assert rag is not None
        assert {r.source for r in rag.results} == {"rewrite.md", "term.md"}
        probed = [c[0][0] for c in mock_svc.store.bm25_probe.call_args_list]
        assert "it" in probed

    def test_typed_arm_drops_structural_chunk(self, mock_svc):
        """With the structural filter on, a TOC the typed arm surfaced is
        dropped like the rewrite arm's."""
        cfg.filter_structural_chunks = True
        toc = "A. Summary ......... 1\nB. Intro ......... 3\nC. Trends ......... 9\n"
        rag = self._build(
            mock_svc,
            "and when was it written?",
            "when was the Split Rock lighthouse journal written",
            [_make_result(source="rewrite.md", chunk="rewrite evidence")],
            [
                _make_result(source="typed.md", chunk="typed evidence"),
                _make_result(source="toc.md", chunk=toc),
            ],
        )
        assert rag is not None
        assert "toc.md" not in {r.source for r in rag.results}
        assert "typed.md" in {r.source for r in rag.results}

    def test_high_relevance_threshold_drops_single_query_rows(self, mock_svc):
        """Fused single-query rows score at most their query share (0.5 for
        two queries), so a threshold above that drops each query's winner
        and only a row both queries found survives."""
        cfg.min_relevance_score = 0.6
        rewritten = "when was the Split Rock lighthouse journal written"
        rag = self._build(
            mock_svc,
            "and when was it written?",
            rewritten,
            [_make_result(source="rewrite.md", chunk="rewrite evidence")],
            [_make_result(source="typed.md", chunk="typed evidence")],
        )
        assert rag.refused
        rag = self._build(
            mock_svc,
            "and when was it written?",
            rewritten,
            [_make_result(source="both.md", chunk="shared evidence")],
            [_make_result(source="both.md", chunk="shared evidence")],
        )
        assert rag is not None
        assert [r.source for r in rag.results] == ["both.md"]

    def test_wiki_scope_refuses_the_typed_arm(self, mock_svc):
        """A disabled wiki serves nothing on either arm: the typed arm honors
        the same scope guard as the main search."""
        mock_svc.provider.chat.return_value = _text_result(
            "when was the Split Rock lighthouse journal written"
        )
        rag = get_services().searcher.build_rag_context(
            "and when was it written?",
            history=list(self._HISTORY),
            chunk_type=ChunkType.WIKI,
        )
        assert rag.refused
        assert mock_svc.store.search.call_count == 0


class TestAskRawWithReranker:
    def test_reranker_called_when_configured(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.provider.chat.return_value = _text_result("answer")
        mock_svc.reranker.rerank.return_value = [_make_result()]
        old = cfg.reranker_model
        cfg.reranker_model = "gpustack/bge-reranker-v2-m3-GGUF/bge-Q4_K_M.gguf"
        try:
            result = get_services().searcher.ask_raw("question")
            mock_svc.reranker.rerank.assert_called_once()
            assert result.answer == "answer"
        finally:
            cfg.reranker_model = old


class TestRerankerPoolDepth:
    def test_reranker_configured_retrieves_candidate_depth(self, mock_svc):
        """With a cross-encoder re-scoring the pool, retrieval must fetch
        rerank_candidates deep so the reranker sees its configured count."""
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.reranker.rerank.return_value = [_make_result()]
        old = cfg.reranker_model
        cfg.reranker_model = "gpustack/bge-reranker-v2-m3-GGUF/bge-Q4_K_M.gguf"
        cfg.query_expansion_count = 0
        try:
            get_services().searcher.build_rag_context("harbor light logistics")
        finally:
            cfg.reranker_model = old
            cfg.query_expansion_count = 3
        assert mock_svc.store.search.call_args[1]["top_k"] == cfg.rerank_candidates

    def test_no_reranker_retrieves_exactly_top_k(self, mock_svc):
        """Without a reranker the fused order is final; the pool stays at
        top_k so deep rank fusion cannot bury single-arm certainty."""
        mock_svc.store.search.return_value = [_make_result()]
        cfg.query_expansion_count = 0
        try:
            get_services().searcher.build_rag_context("harbor light logistics")
        finally:
            cfg.query_expansion_count = 3
        assert mock_svc.store.search.call_args[1]["top_k"] == cfg.top_k

    def test_explicit_top_k_above_candidates_wins(self, mock_svc):
        """A caller asking for more rows than rerank_candidates keeps them."""
        mock_svc.store.search.return_value = [_make_result()]
        mock_svc.reranker.rerank.return_value = [_make_result()]
        old = cfg.reranker_model
        cfg.reranker_model = "gpustack/bge-reranker-v2-m3-GGUF/bge-Q4_K_M.gguf"
        cfg.query_expansion_count = 0
        try:
            get_services().searcher.build_rag_context(
                "harbor light logistics", top_k=cfg.rerank_candidates + 40
            )
        finally:
            cfg.reranker_model = old
            cfg.query_expansion_count = 3
        assert mock_svc.store.search.call_args[1]["top_k"] == cfg.rerank_candidates + 40


class TestAskStreamWithReranker:
    def test_reranker_called_when_configured(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        _answer_stream(mock_svc, iter(["token"]))
        mock_svc.reranker.rerank.return_value = [_make_result()]
        old = cfg.reranker_model
        cfg.reranker_model = "gpustack/bge-reranker-v2-m3-GGUF/bge-Q4_K_M.gguf"
        try:
            list(get_services().searcher.ask_stream("question"))
            mock_svc.reranker.rerank.assert_called_once()
        finally:
            cfg.reranker_model = old


class TestConceptFailuresAreReported:
    """The concept steps only widen a search that has rows: warn once, keep the rows."""

    @pytest.mark.parametrize(
        ("error", "cause"),
        [
            (ProviderError("graph provider is down"), "graph provider is down"),
            (ConnectionError("socket closed by the engine"), "socket closed by the engine"),
            (_engine_changed_error(), "rebuild"),
        ],
        ids=["provider-error", "raw-connection-error", "store-engine-changed"],
    )
    @pytest.mark.parametrize("path", ["boost", "expansion"])
    def test_failure_keeps_the_rows_and_warns_once(self, mock_svc, caplog, path, error, cause):
        mock_svc.store.search.return_value = [_make_result(source="direct.md")]
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.extract_concepts.return_value = ["python"]
        mock_svc.concepts.boost_results.side_effect = lambda rows, concepts: rows
        if path == "boost":
            mock_svc.concepts.boost_results.side_effect = error
        else:
            mock_svc.concepts.expand_query.side_effect = error
        with (
            mock.patch.object(cfg, "concept_graph", True),
            mock.patch.object(cfg, "query_expansion_count", 0),
            caplog.at_level("WARNING"),
        ):
            results = get_services().searcher.search("python question")
        assert [r.source for r in results] == ["direct.md"]
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        assert cause in warnings[0].getMessage()
        assert ("boost" if path == "boost" else "query expansion") in warnings[0].getMessage()

    @pytest.mark.parametrize(
        "error",
        [
            ProviderError("graph provider is down"),
            ConnectionError("socket closed by the engine"),
            _engine_changed_error(),
        ],
        ids=["provider-error", "raw-connection-error", "store-engine-changed"],
    )
    def test_failed_concept_expansion_keeps_the_model_variants(self, mock_svc, caplog, error):
        vec = [1.0, 0.0]
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.expand_query.side_effect = error
        mock_svc.provider.chat.return_value = _text_result("restate one\nrestate two")
        mock_svc.embedder.embed_query_batch.side_effect = lambda texts: [vec] * len(texts)
        with (
            mock.patch.object(cfg, "concept_graph", True),
            mock.patch.object(cfg, "expansion_short_query_tokens", 0),
            caplog.at_level("WARNING"),
        ):
            variants = _expand_query(get_services().searcher, "kubernetes scheduling", vec, [])
        assert [text for text, _ in variants] == ["restate one", "restate two"]
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        assert "Concept query expansion disabled" in warnings[0].getMessage()

    def test_cli_search_shows_the_rows_and_exits_zero_on_a_failed_boost(self, mock_svc, caplog):
        from typer.testing import CliRunner

        from lilbee.cli import app

        mock_svc.store.search.return_value = [_make_result(source="direct.md")]
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.extract_concepts.return_value = ["python"]
        mock_svc.concepts.boost_results.side_effect = ConnectionError("socket closed")
        with mock.patch.object(cfg, "concept_graph", True), caplog.at_level("WARNING"):
            result = CliRunner().invoke(app, ["search", "python question"])
        assert result.exit_code == 0
        assert "direct.md" in result.output
        assert "socket closed" in caplog.text


class TestConceptBoosting:
    def test_boost_applied_when_enabled(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result(distance=0.5)]
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.extract_concepts.return_value = ["python"]
        mock_svc.concepts.boost_results.return_value = [_make_result(distance=0.3)]
        old = cfg.concept_graph
        cfg.concept_graph = True
        cfg.query_expansion_count = 0
        try:
            # Rebuild searcher with updated config
            searcher = Searcher(
                cfg,
                mock_svc.provider,
                mock_svc.store,
                mock_svc.embedder,
                mock_svc.reranker,
                mock_svc.concepts,
            )
            results = searcher.search("python code")
            mock_svc.concepts.boost_results.assert_called_once()
            assert results[0].distance == 0.3
        finally:
            cfg.concept_graph = old
            cfg.query_expansion_count = 3

    def test_boost_resorts_by_boosted_score(self, mock_svc):
        """Boost mutates scores in place; the list must be re-sorted so callers that
        consume search() order directly (CLI search, MCP lilbee_search) see the
        boost change the ranking, not just the scores."""
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.extract_concepts.return_value = ["python"]
        weak = _make_result(source="weak.md", distance=0.4)
        strong = _make_result(source="strong.md", distance=0.1)
        mock_svc.concepts.boost_results.return_value = [weak, strong]
        old = cfg.concept_graph
        cfg.concept_graph = True
        try:
            out = get_services().searcher._apply_concept_boost(
                [weak, strong], "python question", []
            )
            assert [r.source for r in out] == ["strong.md", "weak.md"]
        finally:
            cfg.concept_graph = old

    def test_boost_resort_keeps_strong_hybrid_above_hyde(self, mock_svc):
        """The boosted list mixes RRF (hybrid) and distance (HyDE) rows; per-family
        normalization keeps a strong hybrid hit on top instead of letting a HyDE
        recall's larger 1-distance dominate the tiny RRF score."""
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.extract_concepts.return_value = ["python"]
        strong = _make_result(source="strong.md", distance=None, relevance_score=0.05)
        weak = _make_result(source="weak.md", distance=None, relevance_score=0.02)
        hyde = _make_result(source="hyde.md", distance=0.3, relevance_score=None)
        mock_svc.concepts.boost_results.return_value = [strong, weak, hyde]
        old = cfg.concept_graph
        cfg.concept_graph = True
        try:
            out = get_services().searcher._apply_concept_boost([strong, weak, hyde], "python q", [])
            assert out[0].source == "strong.md"
        finally:
            cfg.concept_graph = old

    def test_boost_skipped_when_disabled(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result(distance=0.5)]
        cfg.query_expansion_count = 0
        try:
            results = get_services().searcher.search("python code")
            mock_svc.concepts.boost_results.assert_not_called()
            assert results[0].distance == 0.5
        finally:
            cfg.query_expansion_count = 3

    def test_boost_skipped_when_extract_returns_empty(self, mock_svc):
        """extract_concepts returning no concepts short-circuits before boost_results."""
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.extract_concepts.return_value = []
        old = cfg.concept_graph
        cfg.concept_graph = True
        try:
            results = [_make_result(source="a.md", distance=0.5)]
            out = get_services().searcher._apply_concept_boost(results, "empty question", [])
            assert out == results
            mock_svc.concepts.boost_results.assert_not_called()
        finally:
            cfg.concept_graph = old

    def test_boost_failure_returns_original(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result(distance=0.5)]
        mock_svc.concepts.get_graph.side_effect = RuntimeError("broken")
        old = cfg.concept_graph
        cfg.concept_graph = True
        cfg.query_expansion_count = 0
        try:
            searcher = Searcher(
                cfg,
                mock_svc.provider,
                mock_svc.store,
                mock_svc.embedder,
                mock_svc.reranker,
                mock_svc.concepts,
            )
            results = searcher.search("python code")
            assert results[0].distance == 0.5
        finally:
            cfg.concept_graph = old
            cfg.query_expansion_count = 3

    def test_boost_graph_none_returns_original(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result(distance=0.5)]
        mock_svc.concepts.get_graph.return_value = False
        old = cfg.concept_graph
        cfg.concept_graph = True
        cfg.query_expansion_count = 0
        try:
            searcher = Searcher(
                cfg,
                mock_svc.provider,
                mock_svc.store,
                mock_svc.embedder,
                mock_svc.reranker,
                mock_svc.concepts,
            )
            results = searcher.search("python code")
            assert results[0].distance == 0.5
        finally:
            cfg.concept_graph = old
            cfg.query_expansion_count = 3


class TestConceptQueryExpansion:
    def test_expansion_includes_concept_terms(self, mock_svc):
        mock_svc.concepts.get_graph.return_value = True
        mock_svc.concepts.expand_query.return_value = ["python web frameworks"]
        mock_svc.provider.chat.return_value = _text_result("variant query about python")
        old = cfg.concept_graph
        cfg.concept_graph = True
        try:
            searcher = Searcher(
                cfg,
                mock_svc.provider,
                mock_svc.store,
                mock_svc.embedder,
                mock_svc.reranker,
                mock_svc.concepts,
            )
            variants = _expand_query(searcher, "python frameworks", [0.1] * 768, [])
            texts = [text for text, _ in variants]
            assert "python web frameworks" in texts
        finally:
            cfg.concept_graph = old

    def test_expansion_disabled_returns_empty(self, mock_svc):
        old = cfg.concept_graph
        cfg.concept_graph = False
        try:
            result = get_services().searcher._concept_query_expansion("test query", [])
            assert result == []
        finally:
            cfg.concept_graph = old

    def test_expansion_failure_returns_empty(self, mock_svc):
        mock_svc.concepts.get_graph.side_effect = RuntimeError("broken")
        old = cfg.concept_graph
        cfg.concept_graph = True
        try:
            searcher = Searcher(
                cfg,
                mock_svc.provider,
                mock_svc.store,
                mock_svc.embedder,
                mock_svc.reranker,
                mock_svc.concepts,
            )
            result = searcher._concept_query_expansion("test query", [])
            assert result == []
        finally:
            cfg.concept_graph = old

    def test_expansion_graph_none_returns_empty(self, mock_svc):
        mock_svc.concepts.get_graph.return_value = None
        old = cfg.concept_graph
        cfg.concept_graph = True
        try:
            searcher = Searcher(
                cfg,
                mock_svc.provider,
                mock_svc.store,
                mock_svc.embedder,
                mock_svc.reranker,
                mock_svc.concepts,
            )
            result = searcher._concept_query_expansion("test query", [])
            assert result == []
        finally:
            cfg.concept_graph = old


class TestSearchEdgeCases:
    def test_empty_query(self, mock_svc):
        results = get_services().searcher.search("")
        assert results == [] or isinstance(results, list)

    def test_whitespace_query(self, mock_svc):
        results = get_services().searcher.search("   ")
        assert isinstance(results, list)


@pytest.mark.usefixtures("wiki_enabled")
class TestChunkTypeScope:
    """build_rag_context and ask_stream forward ``chunk_type`` to the store search.

    Replaced the former implicit pool preference. Callers (CLI --scope,
    MCP scope, HTTP chunk_type, TUI toggle) always choose raw/wiki/both
    explicitly.
    """

    def test_build_rag_context_default_is_mixed_pool(self, mock_svc):
        """No ``chunk_type`` arg means no filter. Both sides survive."""
        wiki_chunk = _make_result(
            source="wiki/summaries/doc.md", chunk_type="wiki", chunk="wiki text"
        )
        raw_chunk = _make_result(source="doc.md", chunk_type="raw", chunk="raw text")
        mock_svc.store.search.return_value = [wiki_chunk, raw_chunk]
        result = get_services().searcher.build_rag_context("question")
        assert result is not None
        chunks = result.results
        assert len(chunks) == 2

    def test_build_rag_context_forwards_chunk_type_to_store(self, mock_svc):
        mock_svc.store.search.return_value = []
        get_services().searcher.build_rag_context("question", chunk_type="wiki")
        assert mock_svc.store.search.called
        kwargs = mock_svc.store.search.call_args.kwargs
        assert kwargs.get("chunk_type") == "wiki"

    def test_ask_raw_forwards_chunk_type(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result(source="doc.md", chunk_type="raw")]
        mock_svc.provider.chat.return_value = _text_result("answer")
        get_services().searcher.ask_raw("question", chunk_type="raw")
        kwargs = mock_svc.store.search.call_args.kwargs
        assert kwargs.get("chunk_type") == "raw"

    def test_ask_stream_forwards_chunk_type(self, mock_svc):
        mock_svc.store.search.return_value = [
            _make_result(source="wiki/summaries/doc.md", chunk_type="wiki")
        ]
        _answer_stream(mock_svc, iter(["answer"]))
        tokens = list(get_services().searcher.ask_stream("question", chunk_type="wiki"))
        assert tokens  # stream produced something
        kwargs = mock_svc.store.search.call_args.kwargs
        assert kwargs.get("chunk_type") == "wiki"


class TestWikiDisabledScope:
    """Turning the wiki off keeps pages generated earlier out of retrieval.

    Disabling the setting deletes no rows, so every retrieval path has to
    exclude them: an unscoped search narrows to document chunks, and a
    wiki-scoped one serves nothing rather than widening to the whole pool.
    """

    @pytest.fixture(autouse=True)
    def _wiki_off(self, monkeypatch):
        monkeypatch.setattr(cfg, "wiki", False)

    @pytest.mark.parametrize(
        ("question", "scope"), [("q", "wiki"), ("wiki: energy", None)], ids=["explicit", "prefix"]
    )
    def test_wiki_scope_serves_nothing(self, mock_svc, caplog, question, scope):
        """Both the explicit scope and the ``wiki:`` prefix return no results."""
        mock_svc.store.search.return_value = [_make_result(chunk_type="wiki")]
        assert get_services().searcher.search(question, chunk_type=scope) == []
        mock_svc.store.search.assert_not_called()
        assert any("wiki is disabled" in r.message for r in caplog.records)

    def test_unscoped_search_narrows_to_documents(self, mock_svc):
        """``raw`` covers table chunks, so the only rows dropped are wiki pages."""
        mock_svc.store.search.return_value = []
        get_services().searcher.search("q")
        assert mock_svc.store.search.call_args.kwargs.get("chunk_type") == ChunkType.RAW

    def test_raw_scope_unchanged(self, mock_svc):
        mock_svc.store.search.return_value = []
        get_services().searcher.search("q", chunk_type="raw")
        assert mock_svc.store.search.call_args.kwargs.get("chunk_type") == "raw"

    def test_term_prefix_narrows_to_documents(self, mock_svc):
        mock_svc.store.bm25_probe.return_value = []
        get_services().searcher.search("term: energy")
        assert mock_svc.store.bm25_probe.call_args.kwargs.get("chunk_type") == ChunkType.RAW

    def test_known_item_content_probe_narrows_to_documents(self, mock_svc):
        """The probe that resolves a reference from document text is scoped too,
        so a wiki page repeating the reference cannot route the query to itself."""
        mock_svc.store.get_sources.return_value = []
        mock_svc.store.bm25_probe.return_value = []
        mock_svc.store.search.return_value = []
        with mock.patch.object(cfg, "intent_routing", True):
            get_services().searcher.search("summarize survey_214.pdf")
        probes = mock_svc.store.bm25_probe.call_args_list
        assert probes, "expected the known-item content probe to run"
        assert all(c.kwargs.get("chunk_type") == ChunkType.RAW for c in probes)


class TestWikiScopeSkipsKnownItem:
    """A wiki-scoped search asks for generated pages, not a named document."""

    @pytest.mark.usefixtures("wiki_enabled")
    def test_named_document_does_not_route_under_wiki_scope(self, mock_svc):
        mock_svc.store.get_sources.return_value = [{"filename": "survey_214.pdf"}]
        mock_svc.store.get_chunks_by_source.return_value = [_make_result()]
        mock_svc.store.search.return_value = []
        with mock.patch.object(cfg, "intent_routing", True):
            get_services().searcher.search("summarize survey_214.pdf", chunk_type="wiki")
        mock_svc.store.get_chunks_by_source.assert_not_called()


class TestStructuredQueryScopeInteraction:
    """Explicit ``chunk_type`` beats the ``wiki:``/``raw:`` prefix shortcut."""

    def test_explicit_chunk_type_overrides_wiki_prefix(self, mock_svc):
        mock_svc.store.search.return_value = []
        get_services().searcher.search("wiki: energy", chunk_type="raw")
        kwargs = mock_svc.store.search.call_args.kwargs
        assert kwargs.get("chunk_type") == "raw"

    def test_wiki_prefix_alone_filters_to_wiki_when_enabled(self, mock_svc):
        cfg.wiki = True
        try:
            mock_svc.store.search.return_value = []
            get_services().searcher.search("wiki: energy")
            kwargs = mock_svc.store.search.call_args.kwargs
            assert kwargs.get("chunk_type") == "wiki"
        finally:
            cfg.wiki = False

    def test_explicit_raw_beats_wiki_prefix_while_wiki_disabled(self, mock_svc, monkeypatch):
        """The explicit scope still wins over the prefix once the guard runs,
        so ``raw:`` content is served rather than refused as a wiki request."""
        monkeypatch.setattr(cfg, "wiki", False)
        mock_svc.store.search.return_value = []
        get_services().searcher.search("wiki: energy", chunk_type="raw")
        assert mock_svc.store.search.call_args.kwargs.get("chunk_type") == "raw"


class TestStructuredQueryWikiRaw:
    def test_wiki_prefix(self, mock_svc):
        mode, query = get_services().searcher._parse_structured_query("wiki: python typing")
        assert mode == "wiki"
        assert query == "python typing"

    def test_raw_prefix(self, mock_svc):
        mode, query = get_services().searcher._parse_structured_query("raw: python typing")
        assert mode == "raw"
        assert query == "python typing"

    def test_wiki_mode_passes_chunk_type(self, mock_svc):
        cfg.wiki = True
        try:
            mock_svc.store.search.return_value = [_make_result()]
            get_services().searcher._search_structured(QueryMode.WIKI, "test", 5)
            mock_svc.store.search.assert_called_once()
            assert mock_svc.store.search.call_args[1]["chunk_type"] == "wiki"
        finally:
            cfg.wiki = False

    def test_raw_mode_passes_chunk_type(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result()]
        get_services().searcher._search_structured(QueryMode.RAW, "test", 5)
        mock_svc.store.search.assert_called_once()
        assert mock_svc.store.search.call_args[1]["chunk_type"] == "raw"


class TestDirectMessagesNoEmbed:
    def test_builds_system_history_user(self, mock_svc):
        """direct_messages builds [system, ...history, user] when no embedding."""
        searcher = get_services().searcher
        history = [
            {"role": "user", "content": "prev"},
            {"role": "assistant", "content": "prev answer"},
        ]
        msgs = searcher.direct_messages("new question", history=history)
        assert msgs[0]["role"] == "system"
        assert msgs[1]["content"] == "prev"
        assert msgs[2]["content"] == "prev answer"
        assert msgs[3]["content"] == "new question"

    def test_no_history(self, mock_svc):
        msgs = get_services().searcher.direct_messages("q")
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"


class TestAskRawNoEmbed:
    def test_search_mode_no_embedder_refuses(self, mock_svc):
        """Search mode (the default) with no embedder refuses cleanly instead of
        silently answering ungrounded -- the answer can't be grounded."""
        mock_svc.embedder.embedding_available.return_value = False

        searcher = Searcher(
            cfg,
            mock_svc.provider,
            mock_svc.store,
            mock_svc.embedder,
            mock_svc.reranker,
            mock_svc.concepts,
        )
        result = searcher.ask_raw("hello")
        assert result.answer == SEARCH_NEEDS_EMBEDDER
        assert result.sources == []
        mock_svc.provider.chat.assert_not_called()

    def test_chat_mode_no_embedder_answers_ungrounded(self, mock_svc):
        """Chat mode continues without an embedder: a direct, ungrounded answer
        under the general system prompt, without the reasoning parts."""
        old = cfg.chat_mode
        cfg.chat_mode = "chat"
        try:
            mock_svc.embedder.embedding_available.return_value = False
            mock_svc.provider.chat.return_value = _text_result("direct answer", "inner thought")
            searcher = Searcher(
                cfg,
                mock_svc.provider,
                mock_svc.store,
                mock_svc.embedder,
                mock_svc.reranker,
                mock_svc.concepts,
            )
            result = searcher.ask_raw("hello")
            assert "inner thought" not in result.answer
            assert "direct answer" in result.answer
            assert result.sources == []
            sent = mock_svc.provider.chat.call_args[0][0]
            assert sent[0]["content"] == cfg.general_system_prompt
        finally:
            cfg.chat_mode = old


class TestAskRawChatMode:
    """ask_raw consults cfg.chat_mode before consulting the embedder."""

    def test_chat_mode_skips_retrieval_even_when_embedding_ready(self, mock_svc):
        old = cfg.chat_mode
        cfg.chat_mode = "chat"
        try:
            mock_svc.embedder.embedding_available.return_value = True
            mock_svc.provider.chat.return_value = _text_result("no-search answer")
            result = get_services().searcher.ask_raw("any question")
            assert result.answer == "no-search answer"
            assert result.sources == []
            mock_svc.store.search.assert_not_called()
            sent = mock_svc.provider.chat.call_args[0][0]
            assert sent[0]["content"] == cfg.general_system_prompt
        finally:
            cfg.chat_mode = old

    def test_search_mode_with_results_runs_rag(self, mock_svc):
        old = cfg.chat_mode
        cfg.chat_mode = "search"
        try:
            mock_svc.store.search.return_value = [_make_result(chunk="grounded")]
            mock_svc.provider.chat.return_value = _text_result("grounded answer")
            result = get_services().searcher.ask_raw("question")
            assert result.answer == "grounded answer"
            assert len(result.sources) == 1
        finally:
            cfg.chat_mode = old

    def test_search_mode_empty_results_returns_grounded_refusal(self, mock_svc):
        """Search mode is a RAG path, so zero hits refuse rather than free-wheel (bb-0i0)."""
        old = cfg.chat_mode
        cfg.chat_mode = "search"
        try:
            mock_svc.store.search.return_value = []
            result = get_services().searcher.ask_raw("question")
            assert result.answer == GROUNDED_REFUSAL
            assert result.sources == []
            assert _calls_beyond_intent(mock_svc) == []
        finally:
            cfg.chat_mode = old

    def test_search_mode_without_embedding_refuses(self, mock_svc):
        """Search mode with no embedder can't ground, so it refuses cleanly rather
        than free-wheeling on the model's parametric knowledge."""
        old = cfg.chat_mode
        cfg.chat_mode = "search"
        try:
            mock_svc.embedder.embedding_available.return_value = False
            result = get_services().searcher.ask_raw("question")
            assert result.answer == SEARCH_NEEDS_EMBEDDER
            assert result.sources == []
            mock_svc.store.search.assert_not_called()
            mock_svc.provider.chat.assert_not_called()
        finally:
            cfg.chat_mode = old


class TestAskStreamNoEmbed:
    def test_search_mode_no_embedder_refuses(self, mock_svc):
        """ask_stream in search mode with no embedder yields a clean refusal token
        instead of hard-failing or streaming an ungrounded answer."""
        mock_svc.embedder.embedding_available.return_value = False

        searcher = Searcher(
            cfg,
            mock_svc.provider,
            mock_svc.store,
            mock_svc.embedder,
            mock_svc.reranker,
            mock_svc.concepts,
        )
        tokens = list(searcher.ask_stream("hello"))
        combined = "".join(st.content for st in tokens)
        assert combined == SEARCH_NEEDS_EMBEDDER
        mock_svc.provider.chat.assert_not_called()

    def test_chat_mode_stream_handles_connection_error(self, mock_svc):
        """Chat mode streams ungrounded without an embedder; a mid-stream
        ConnectionError is reported gracefully rather than propagating."""
        old = cfg.chat_mode
        cfg.chat_mode = "chat"
        try:
            mock_svc.embedder.embedding_available.return_value = False

            def failing():
                yield "partial"
                raise ConnectionError("lost")

            _answer_stream(mock_svc, failing())

            searcher = Searcher(
                cfg,
                mock_svc.provider,
                mock_svc.store,
                mock_svc.embedder,
                mock_svc.reranker,
                mock_svc.concepts,
            )
            tokens = list(searcher.ask_stream("hello"))
            combined = "".join(st.content for st in tokens)
            assert "Connection lost" in combined
        finally:
            cfg.chat_mode = old


class TestFilterResults:
    def test_drops_high_distance(self):
        results = [
            _make_result(source="close.pdf", distance=0.3),
            _make_result(source="far.pdf", distance=0.95, chunk_index=1),
        ]
        filtered = filter_results(results, max_distance=0.9)
        assert len(filtered) == 1
        assert filtered[0].source == "close.pdf"

    def test_drops_high_distance_legacy_rows(self):
        results = [
            _make_result(source="close.pdf", distance=0.3, score=None),
            _make_result(source="far.pdf", distance=0.95, score=None, chunk_index=1),
        ]
        filtered = filter_results(results, max_distance=0.9)
        assert [r.source for r in filtered] == ["close.pdf"]

    def test_drops_low_canonical_score(self):
        results = [
            _make_result(source="good.pdf", distance=None, score=0.8),
            _make_result(source="bad.pdf", distance=None, score=0.01, chunk_index=1),
        ]
        filtered = filter_results(results, max_distance=0.9, min_relevance_score=0.05)
        assert len(filtered) == 1
        assert filtered[0].source == "good.pdf"

    def test_passes_results_with_neither_score(self):
        r = _make_result(distance=None, relevance_score=None)
        filtered = filter_results([r], max_distance=0.9, min_relevance_score=0.1)
        assert len(filtered) == 1

    def test_disabled_when_zero(self):
        results = [_make_result(distance=2.0)]
        filtered = filter_results(results, max_distance=0, min_relevance_score=0)
        assert len(filtered) == 1

    def test_canonical_score_gates_on_min_relevance(self):
        """min_relevance_score is a real abstention threshold against the
        canonical [0,1] score; with every row below it, retrieval comes back
        empty and ask() can refuse instead of feeding noise as context."""
        results = [
            _make_result(source="noise1.pdf", score=0.04),
            _make_result(source="noise2.pdf", score=0.02, chunk_index=1),
        ]
        assert filter_results(results, max_distance=0.9, min_relevance_score=0.1) == []

    def test_lexically_supported_row_survives_far_distance(self):
        """A row the BM25 arm matched keeps its standing regardless of vector
        distance; only unsupported far rows are dropped."""
        results = [
            _make_result(source="identifier.pdf", distance=1.4, score=0.35, bm25_score=30.0),
            _make_result(source="drift.pdf", distance=1.4, score=0.1, chunk_index=1),
        ]
        filtered = filter_results(results, max_distance=0.9)
        assert [r.source for r in filtered] == ["identifier.pdf"]

    def test_keeps_results_at_threshold(self):
        r = _make_result(distance=0.9)
        filtered = filter_results([r], max_distance=0.9)
        assert len(filtered) == 1


class TestRelevanceWeight:
    def test_distance_based(self):
        r = _make_result(distance=0.3, relevance_score=None)
        assert _relevance_weight(r) == pytest.approx(0.7)

    def test_scoreless_row_returns_default(self):
        r = _make_result(distance=None, score=None)
        assert _relevance_weight(r) == pytest.approx(0.5)

    def test_canonical_score_is_authoritative(self):
        r = _make_result(distance=0.3, score=0.6)
        assert _relevance_weight(r) == pytest.approx(0.6)

    def test_scoreless_row_ignores_other_signals(self):
        """The pre-score per-arm arithmetic is gone: a row without the
        canonical score weighs neutrally even when legacy fields are set."""
        r = _make_result(distance=0.3, relevance_score=0.9, score=None)
        assert _relevance_weight(r) == pytest.approx(0.5)

    def test_clamps_high_score(self):
        r = _make_result(distance=None, score=1.5)
        assert _relevance_weight(r) == pytest.approx(1.0)

    def test_clamps_negative_distance(self):
        r = _make_result(distance=1.5, relevance_score=None)
        assert _relevance_weight(r) == pytest.approx(0.0)


class TestCitedSubsetByName:
    def test_name_mention_counts_as_citation(self):
        from lilbee.retrieval.query.formatting import cited_subset

        sources = [
            _make_result(source="ARC-REC-00000482.pdf", chunk_index=0),
            _make_result(source="survey_report.pdf", chunk_index=1),
        ]
        answer = "According to ARC-REC-00000482.pdf, the request was approved."
        assert [c.source for c in cited_subset(answer, sources)] == ["ARC-REC-00000482.pdf"]

    def test_stem_mention_counts_when_identifier_shaped(self):
        from lilbee.retrieval.query.formatting import cited_subset

        sources = [_make_result(source="ARC-REC-00000482.pdf", chunk_index=0)]
        answer = "The memo in ARC-REC-00000482 approves the request."
        assert len(cited_subset(answer, sources)) == 1

    def test_prose_word_stem_does_not_false_positive(self):
        from lilbee.retrieval.query.formatting import cited_subset

        sources = [_make_result(source="notes.md", chunk_index=0)]
        answer = "The witness notes that the repair happened in March."
        assert cited_subset(answer, sources) == []

    def test_stem_embedded_in_a_longer_identifier_is_not_cited(self):
        """Substring containment marks 'log-1' cited by an answer that only
        discusses 'catalog-10'. cited_sources is the grounding signal JSON
        consumers read, so a false positive inflates grounding."""
        from lilbee.retrieval.query.formatting import cited_subset

        sources = [_make_result(source="log-1.md", chunk_index=0)]
        answer = "The catalog-10.pdf entry lists the part."
        assert cited_subset(answer, sources) == []

    def test_name_embedded_in_a_longer_filename_is_not_cited(self):
        from lilbee.retrieval.query.formatting import cited_subset

        sources = [_make_result(source="notes.md", chunk_index=0)]
        answer = "See footnotes.md for the caveats."
        assert cited_subset(answer, sources) == []

    def test_name_mention_still_counts_next_to_punctuation(self):
        from lilbee.retrieval.query.formatting import cited_subset

        sources = [_make_result(source="log-1.md", chunk_index=0)]
        for answer in ("As log-1.md shows,", "(log-1.md)", "see log-1.md."):
            assert len(cited_subset(answer, sources)) == 1, answer

    def test_marker_and_name_citations_combine(self):
        from lilbee.retrieval.query.formatting import cited_subset

        sources = [
            _make_result(source="alpha_report.pdf", chunk_index=0),
            _make_result(source="beta_summary.pdf", chunk_index=1),
        ]
        answer = "Per [2], and as alpha_report.pdf notes, both agree."
        assert {c.source for c in cited_subset(answer, sources)} == {
            "alpha_report.pdf",
            "beta_summary.pdf",
        }

    def test_name_mention_after_a_cited_source_is_still_found(self):
        from lilbee.retrieval.query.formatting import cited_subset

        sources = [
            _make_result(source="a.pdf", chunk_index=0),
            _make_result(source="b.pdf", chunk_index=1),
        ]
        answer = "See [1], and also b.pdf says more."
        assert [c.source for c in cited_subset(answer, sources)] == ["a.pdf", "b.pdf"]


class TestStripLlmCitations:
    def test_removes_sources_block(self):
        text = "The answer is 42.\n\nSources:\n- test.pdf, page 5"
        assert strip_llm_citations(text) == "The answer is 42."

    def test_removes_key_sources_block(self):
        text = "The answer.\n\nKey Sources:\n- test.pdf"
        assert strip_llm_citations(text) == "The answer."

    def test_removes_key_sources_lowercase(self):
        text = "The answer.\n\nKey sources:\n- [1] test.pdf"
        assert strip_llm_citations(text) == "The answer."

    def test_removes_references_block(self):
        text = "The answer.\n\nReferences:\n1. test.pdf"
        assert strip_llm_citations(text) == "The answer."

    def test_removes_markdown_heading_sources(self):
        text = "The answer.\n\n### Sources\n- test.pdf"
        assert strip_llm_citations(text) == "The answer."

    def test_preserves_answer_without_block(self):
        text = "The answer is 42."
        assert strip_llm_citations(text) == text

    def test_preserves_inline_source_mention(self):
        text = "The sources indicate that oil capacity is 5 quarts."
        assert strip_llm_citations(text) == text

    def test_preserves_heading_followed_by_prose(self):
        # An answer discussing a document's References section is not a
        # citation block; only heading-plus-list gets stripped.
        text = "The paper has three parts.\n\nReferences:\nIt lists 40 works."
        assert strip_llm_citations(text) == text

    def test_removes_a_block_that_starts_the_answer(self):
        """An answer that is nothing but a fabricated citation block must not
        stream through: lilbee stacks its authoritative list underneath, which
        is the double-list shape the filter exists to prevent."""
        text = "Sources:\n- fake.pdf\n- other.pdf"
        assert strip_llm_citations(text) == ""

    def test_removes_a_bare_heading_that_starts_the_answer(self):
        assert strip_llm_citations("Sources:") == ""

    def test_keeps_prose_that_follows_a_mid_answer_block(self):
        """The block is removed, not everything after it: a model that emits a
        citation list and then keeps answering must not lose the continuation."""
        text = "Answer.\n\nSources:\n- a.pdf\n\nAdditionally, more prose here."
        assert strip_llm_citations(text) == "Answer.\n\nAdditionally, more prose here."

    def test_removes_dangling_heading(self):
        text = "The answer is 42.\n\nSources:\n"
        assert strip_llm_citations(text) == "The answer is 42."

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (
                "Sources:\n- made-up.pdf\n\n- also-fake.pdf\n\nThe engine holds 5 quarts.",
                "The engine holds 5 quarts.",
            ),
            (
                "Answer.\n\nSources:\n1. a.pdf\n\n2. b.pdf\n\nMore prose.",
                "Answer.\n\nMore prose.",
            ),
        ],
        ids=["bulleted", "numbered"],
    )
    def test_removes_a_block_whose_items_are_blank_line_separated(self, text, expected):
        """Markdown routinely spaces list items apart. Ending the block at the
        first blank line leaves the remaining fabricated names in the answer,
        with lilbee's own authoritative sources block stacked underneath."""
        assert strip_llm_citations(text).strip() == expected

    def test_removes_an_indented_block(self):
        """The heading may be indented even when the list items are not."""
        assert strip_llm_citations("Answer.\n   Sources:\n   - a.pdf") == "Answer."


class TestExtractCitedIndices:
    def test_extracts_multiple(self):
        assert _extract_cited_indices("See [1] and [3].") == {1, 3}

    def test_no_citations(self):
        assert _extract_cited_indices("The answer is yes.") == set()

    def test_deduplicates(self):
        assert _extract_cited_indices("[1] and [1] again.") == {1}


class TestAskStreamSourcesBlock:
    def test_stream_releases_held_back_final_line_before_sources(self, mock_svc):
        # The filter holds the last (possibly partial) line until the stream
        # ends; the flush tail must still reach the reader ahead of the block.
        mock_svc.store.search.return_value = [_make_result(source="a.pdf", chunk="oil")]
        _answer_stream(mock_svc, iter(["First line [1].\n", "Held final line."]))
        combined = _shown(get_services().searcher.ask_stream("q"))
        assert "First line [1].\nHeld final line." in combined
        assert combined.index("Held final line.") < combined.index("Sources:")

    def test_stream_numbers_all_sources_so_markers_resolve(self, mock_svc):
        r1 = _make_result(source="used.pdf", chunk="oil info", chunk_index=0)
        r2 = _make_result(source="unused.pdf", chunk="unrelated", chunk_index=1)
        mock_svc.store.search.return_value = [r1, r2]
        _answer_stream(mock_svc, iter(["Oil is 5 quarts ", "[1]."]))
        tokens = list(get_services().searcher.ask_stream("oil capacity?"))
        combined = _shown(tokens)
        assert "1. [used.pdf](file://" in combined
        assert "2. [unused.pdf](file://" in combined

    def test_stream_falls_back_when_no_refs(self, mock_svc):
        mock_svc.store.search.return_value = [_make_result(source="a.pdf", chunk="oil")]
        _answer_stream(mock_svc, iter(["Oil is 5 quarts."]))
        tokens = list(get_services().searcher.ask_stream("oil?"))
        combined = _shown(tokens)
        assert "a.pdf" in combined


class TestBuildRagContextFilters:
    def test_filters_high_distance_results(self, mock_svc):
        close = _make_result(source="close.pdf", distance=0.3, chunk="relevant")
        far = _make_result(source="far.pdf", distance=0.95, chunk="irrelevant", chunk_index=1)
        mock_svc.store.search.return_value = [close, far]
        result = get_services().searcher.build_rag_context("question")
        assert result is not None
        results = result.results
        sources = [r.source for r in results]
        assert "close.pdf" in sources
        assert "far.pdf" not in sources

    def test_refuses_when_all_filtered(self, mock_svc):
        far = _make_result(source="far.pdf", distance=0.95, chunk="irrelevant")
        mock_svc.store.search.return_value = [far]
        result = get_services().searcher.build_rag_context("question")
        assert result.refused
        assert result.messages == []
        assert result.results == []


class TestNearDuplicateSuppression:
    """prepare_results drops identical passages that the per-source cap misses."""

    def test_same_text_under_two_paths_keeps_the_better_copy(self):
        from lilbee.retrieval.query.dedup import prepare_results

        a = _make_result(source="notes/copy.md", chunk="the same boilerplate text", score=0.9)
        b = _make_result(source="archive/copy.md", chunk="the same  boilerplate\ntext", score=0.4)
        out = prepare_results([b, a])
        assert [r.source for r in out] == ["notes/copy.md"]

    def test_distinct_texts_are_kept(self):
        from lilbee.retrieval.query.dedup import prepare_results

        a = _make_result(source="a.md", chunk="first passage", score=0.9)
        b = _make_result(source="b.md", chunk="second passage", score=0.8)
        assert len(prepare_results([a, b])) == 2


def _four_turn_backlog() -> list[dict[str, str]]:
    """Four turns that one compaction call folds, as the summarize tests use."""
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " + "x" * 400}
        for i in range(4)
    ]


class TestCompactionSummaryText:
    """The compaction call's summary is its answer text, then its reasoning parts."""

    def test_the_summary_is_the_answer_text_and_not_the_reasoning(self, mock_svc, monkeypatch):
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 8192)
        mock_svc.provider.chat.return_value = _text_result("S", "scratch work")
        result = get_services().searcher.summarize_history(_four_turn_backlog(), "")
        assert result.summary == "S"
        assert result.condensed == 4
        assert result.stranded == 0

    def test_a_reply_with_no_answer_text_is_summarized_by_its_joined_reasoning(
        self, mock_svc, monkeypatch
    ):
        monkeypatch.setattr(cfg, "chat_n_ctx_target", 8192)
        mock_svc.provider.chat.return_value = _text_result("", "a", "b")
        result = get_services().searcher.summarize_history(_four_turn_backlog(), "")
        assert result.summary == "a\n\nb"
        assert result.condensed == 4
        assert result.stranded == 0


class TestDirectChatReasoning:
    """A chat-mode answer follows ``show_reasoning`` like every other answer."""

    def test_the_reasoning_comes_first_when_show_reasoning_is_on(self, mock_svc, monkeypatch):
        from lilbee.core.config.enums import ChatMode

        monkeypatch.setattr(cfg, "chat_mode", ChatMode.CHAT.value)
        monkeypatch.setattr(cfg, "show_reasoning", True)
        mock_svc.provider.chat.return_value = _text_result("The answer.", "first", "second")
        result = get_services().searcher.ask_raw("question")
        assert result.answer == "first\n\nsecond\n\nThe answer."

    def test_the_answer_alone_comes_back_when_show_reasoning_is_off(self, mock_svc, monkeypatch):
        from lilbee.core.config.enums import ChatMode

        monkeypatch.setattr(cfg, "chat_mode", ChatMode.CHAT.value)
        monkeypatch.setattr(cfg, "show_reasoning", False)
        mock_svc.provider.chat.return_value = _text_result("The answer.", "first", "second")
        result = get_services().searcher.ask_raw("question")
        assert result.answer == "The answer."
