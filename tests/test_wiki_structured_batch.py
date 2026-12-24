"""Tests for the structured batch call and the per-entity retry of lost sections."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lilbee.core.config import cfg
from lilbee.data.store import SearchChunk
from lilbee.providers.base import (
    ChatResult,
    FinishReason,
    ProviderError,
    ProviderErrorKind,
    StructuredOutputRefusedError,
)
from lilbee.wiki.citations import parse_wiki_citations
from lilbee.wiki.entity_extractor import ChunkRef, EntityKind, ExtractedEntity
from lilbee.wiki.grammar import CITATION_BLOCK_COMMENT, CITATION_BLOCK_SEP
from lilbee.wiki.page import request_wiki_text
from lilbee.wiki.shared import PENDING_MARKER_KEYWORD_PARSE, WikiSubdir
from lilbee.wiki.stats import BuildStats
from lilbee.wiki.synthesis import (
    _MAX_ENTITY_RETRIES,
    BatchFormat,
    SubjectLedger,
    _batch_response_format,
    _build_batch_prompt,
    _concept_instruction,
    _format_instruction,
    _recompose_structured,
    generate_source_batch,
)

SOURCE = "s.txt"
EXCERPT = "Henry Ford founded Ford Motor."
FIVE = ["Henry Ford", "Ford Motor", "Model T", "Assembly Line", "Edsel Ford"]


def _slug(label: str) -> str:
    return label.lower().replace(" ", "-")


def _entity(label: str) -> ExtractedEntity:
    return ExtractedEntity(
        slug=_slug(label),
        kind=EntityKind.ENTITY,
        label=label,
        type_hint="PERSON",
        chunk_refs=(ChunkRef(source=SOURCE, chunk_index=0),),
    )


def _chunk() -> SearchChunk:
    return SearchChunk(
        source=SOURCE, content_type="text/plain", chunk_type="raw", page_start=0, page_end=0,
        line_start=0, line_end=0, chunk=EXCERPT, chunk_index=0, vector=[0.1] * cfg.embedding_dim,
    )  # fmt: skip


def _markdown(labels: list[str]) -> str:
    body = "".join(f"## {n}\n\n> {EXCERPT}[^src1]\n\n" for n in labels)
    block = (
        "---\n<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
        f'[^src1]: {SOURCE}, excerpt: "{EXCERPT}"\n'
    )
    return body + block


def _json(labels: list[str], concepts: list[str] | None = None) -> str:
    payload: dict[str, object] = {
        "sections": [{"heading": n, "body": f"> {EXCERPT}[^src1]"} for n in labels],
        "citations": [{"key": "src1", "excerpt": EXCERPT}],
    }
    if concepts is not None:
        payload["concepts"] = concepts
    return json.dumps(payload)


def _result(text: str, finish: FinishReason = FinishReason.STOP) -> ChatResult:
    return ChatResult(text=text, tool_calls=(), finish_reason=finish)


def _plain_markdown(labels, options):
    return _result(_markdown(labels))


class FakeProvider:
    """Answers a batch prompt through *batch* and a one-entity prompt through *single*."""

    def __init__(self, batch, single=_plain_markdown):
        self.calls: list[dict] = []
        self.batch = batch
        self.single = single

    def get_capabilities(self, *_a, **_kw):
        return []

    def chat(self, messages, *, stream=False, options=None, **_kw):
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        match = re.search(r"NER ENTITIES: ([^\n]+)", prompt)
        assert match is not None
        labels = match.group(1).split(", ")
        options = options or {}
        self.calls.append({"labels": labels, "options": options, "prompt": prompt})
        answer = self.single if len(labels) == 1 else self.batch
        if isinstance(answer, Exception):
            raise answer
        return answer(labels, options)


@pytest.fixture(autouse=True)
def isolated(wiki_isolated_env: Path, monkeypatch):
    cfg.wiki = True
    cfg.wiki_batch_min_chunks = 1
    svc = MagicMock()
    svc.embedder.embed_batch.side_effect = lambda texts, **kw: [
        [0.1] * cfg.embedding_dim for _ in texts
    ]
    monkeypatch.setattr("lilbee.wiki.page.get_services", lambda: svc)
    monkeypatch.setattr("lilbee.wiki.quality.get_services", lambda: svc)
    yield wiki_isolated_env


def _run(provider, labels, *, concepts=False, stats=None):
    stats = stats or BuildStats()
    store = MagicMock()
    store.source_ids.return_value = {}
    pages = generate_source_batch(
        source=SOURCE,
        entities=[_entity(n) for n in labels],
        chunks=[_chunk()],
        provider=provider,
        store=store,
        config=cfg,
        extract_concepts=concepts,
        written_concept_slugs={},
        subjects=SubjectLedger(MagicMock(), cfg, []),
        stats=stats,
    )
    return pages, stats


def _markers(labels: list[str]) -> list[str]:
    drafts = cfg.data_root / cfg.wiki_dir / WikiSubdir.DRAFTS
    return [
        n
        for n in labels
        if (drafts / f"{_slug(n)}.md").exists()
        and PENDING_MARKER_KEYWORD_PARSE in (drafts / f"{_slug(n)}.md").read_text(encoding="utf-8")
    ]


def _structured_answer(labels, options):
    return _result(_json(labels) if "response_format" in options else _markdown(labels))


class TestStructuredBatchCall:
    def test_a_well_formed_json_batch_writes_every_page_in_one_call(self):
        provider = FakeProvider(_structured_answer)
        pages, _ = _run(provider, FIVE)
        assert len(pages) == 5
        assert len(provider.calls) == 1
        assert provider.calls[0]["options"]["response_format"]["type"] == "json_schema"
        assert "Reply with one JSON object" in provider.calls[0]["prompt"]
        assert "## Name" not in provider.calls[0]["prompt"]

    def test_a_declared_concept_in_json_becomes_a_concept_page(self):
        def answer(labels, options):
            return _result(_json([*labels, "Mass Production"], concepts=["Mass Production"]))

        provider = FakeProvider(answer)
        pages, _ = _run(provider, FIVE, concepts=True)
        assert len(pages) == 6
        assert "`concepts` array" in provider.calls[0]["prompt"]
        assert "CONCEPTS: first" not in provider.calls[0]["prompt"]
        schema = provider.calls[0]["options"]["response_format"]["json_schema"]["schema"]
        assert "concepts" in schema["required"]

    def test_a_json_answer_cut_at_the_output_cap_falls_back_per_entity(self):
        cut = _json(FIVE)[:-40]

        def answer(labels, options):
            return _result(cut, FinishReason.LENGTH)

        provider = FakeProvider(answer)
        pages, stats = _run(provider, FIVE)
        assert len(pages) == 5
        assert "response_format" not in provider.calls[1]["options"]
        assert [c["labels"] for c in provider.calls[2:]] == [[n] for n in FIVE]
        assert stats.model_calls == 7
        assert _markers(FIVE) == []

    def test_a_template_override_without_the_placeholder_asks_for_markdown(self):
        cfg.wiki_entity_batch_prompt = (
            "NER ENTITIES: {entity_list}\n{concept_instruction}{chunks_text}{source}"
        )
        provider = FakeProvider(_plain_markdown)
        pages, _ = _run(provider, FIVE)
        assert len(pages) == 5
        assert "response_format" not in provider.calls[0]["options"]


class TestAnswerThatIgnoresTheSchema:
    """A backend that drops response_format answers the JSON call with markdown."""

    def _ignoring(self):
        return FakeProvider(lambda labels, options: _result(_markdown(labels)))

    def test_a_markdown_answer_to_the_json_call_is_resent_as_markdown(self):
        provider = self._ignoring()
        pages, _ = _run(provider, FIVE)
        assert len(pages) == 5
        assert len(provider.calls) == 2
        assert "response_format" in provider.calls[0]["options"]
        assert "response_format" not in provider.calls[1]["options"]
        assert _markers(FIVE) == []

    def test_a_json_answer_with_no_sections_is_resent_as_markdown(self):
        empty = '{"sections": [], "citations": []}'
        provider = FakeProvider(
            lambda labels, options: _result(
                empty if "response_format" in options else _markdown(labels)
            )
        )
        pages, _ = _run(provider, FIVE)
        assert len(pages) == 5
        assert len(provider.calls) == 2

    def test_a_failed_resend_leaves_the_pending_markers(self):
        def answer(labels, options):
            if "response_format" in options:
                return _result("not json")
            raise ProviderError("down", kind=ProviderErrorKind.SERVER)

        provider = FakeProvider(answer)
        pages, _ = _run(provider, FIVE)
        assert pages == []
        assert len(provider.calls) == 2
        assert _markers(FIVE) == FIVE


class TestRefusedStructuredOutput:
    def _refusing(self):
        refusal = StructuredOutputRefusedError("no schema")

        def answer(labels, options):
            if "response_format" in options:
                raise refusal
            return _result(_markdown(labels))

        return FakeProvider(answer)

    def test_a_refusal_resends_the_markdown_prompt_once(self):
        provider = self._refusing()
        pages, stats = _run(provider, FIVE)
        assert len(pages) == 5
        assert len(provider.calls) == 2
        assert "response_format" not in provider.calls[1]["options"]
        assert "## Name" in provider.calls[1]["prompt"]
        assert stats.structured_output_refused

    def test_later_sources_of_the_build_skip_the_structured_attempt(self):
        provider = self._refusing()
        stats = BuildStats()
        _run(provider, FIVE, stats=stats)
        provider.calls.clear()
        _run(provider, FIVE, stats=stats)
        assert len(provider.calls) == 1
        assert "response_format" not in provider.calls[0]["options"]

    def test_another_provider_error_is_not_resent(self):
        provider = FakeProvider(ProviderError("down", kind=ProviderErrorKind.SERVER))
        pages, stats = _run(provider, FIVE)
        assert pages == []
        assert len(provider.calls) == 1
        assert not stats.structured_output_refused
        assert _markers(FIVE) == FIVE

    def test_request_wiki_text_names_the_refusal(self):
        provider = MagicMock()
        provider.get_capabilities.return_value = []
        provider.chat.side_effect = StructuredOutputRefusedError("no")
        stats = BuildStats()
        with pytest.raises(StructuredOutputRefusedError, match="no"):
            request_wiki_text("s", "p", provider, cfg, stats, {"type": "json_schema"})
        assert stats.model_calls_failed == 1

    @pytest.mark.parametrize(
        "reason",
        [
            "engine launch refused: not enough memory",
            "model is on a device other than the one the role was placed on",
            "content policy refused the request",
            "the call named a model this server does not serve",
        ],
    )
    def test_a_bad_request_that_is_not_a_schema_refusal_is_not_resent(self, reason):
        provider = FakeProvider(ProviderError(reason, kind=ProviderErrorKind.BAD_REQUEST))
        pages, stats = _run(provider, FIVE)
        assert pages == []
        assert len(provider.calls) == 1
        assert not stats.structured_output_refused
        assert _markers(FIVE) == FIVE

    def test_a_bad_request_without_a_format_is_a_failed_call(self):
        provider = MagicMock()
        provider.get_capabilities.return_value = []
        provider.chat.side_effect = ProviderError("no", kind=ProviderErrorKind.BAD_REQUEST)
        assert request_wiki_text("s", "p", provider, cfg, BuildStats()) is None


class TestPerEntityRetry:
    def test_only_the_lost_entities_are_retried(self):
        def answer(labels, options):
            return _result(_json(labels[:3]))

        provider = FakeProvider(answer)
        pages, _ = _run(provider, FIVE)
        assert len(pages) == 5
        assert [c["labels"] for c in provider.calls[1:]] == [[n] for n in FIVE[3:]]

    def test_retries_are_capped_and_the_rest_keep_their_markers(self, caplog):
        labels = [f"Entity {chr(65 + i)}" for i in range(12)]
        provider = FakeProvider(
            lambda labels, options: _result("{"), single=lambda labels, options: _result("x")
        )
        with caplog.at_level(logging.WARNING, logger="lilbee.wiki.synthesis"):
            pages, _ = _run(provider, labels)
        assert pages == []
        assert len(provider.calls) == 2 + _MAX_ENTITY_RETRIES
        assert _markers(labels) == labels
        assert "Left 4 entities" in caplog.text

    def test_entities_exactly_at_the_cap_are_all_retried_with_no_warning(self, caplog):
        labels = [f"Entity {chr(65 + i)}" for i in range(_MAX_ENTITY_RETRIES)]
        provider = FakeProvider(
            lambda labels, options: _result("{"), single=lambda labels, options: _result("x")
        )
        with caplog.at_level(logging.WARNING, logger="lilbee.wiki.synthesis"):
            _run(provider, labels)
        assert len(provider.calls) == 2 + _MAX_ENTITY_RETRIES
        assert "Left" not in caplog.text

    def test_one_entity_over_the_cap_is_left_with_a_warning_that_counts_it(self, caplog):
        labels = [f"Entity {chr(65 + i)}" for i in range(_MAX_ENTITY_RETRIES + 1)]
        provider = FakeProvider(
            lambda labels, options: _result("{"), single=lambda labels, options: _result("x")
        )
        with caplog.at_level(logging.WARNING, logger="lilbee.wiki.synthesis"):
            _run(provider, labels)
        assert len(provider.calls) == 2 + _MAX_ENTITY_RETRIES
        assert "Left 1 entities" in caplog.text

    def test_a_failed_retry_call_stops_the_retries(self):
        provider = FakeProvider(
            lambda labels, options: _result("{"), single=RuntimeError("engine went away")
        )
        pages, stats = _run(provider, FIVE)
        assert pages == []
        assert len(provider.calls) == 3
        assert stats.model_calls_failed == 1
        assert _markers(FIVE) == FIVE

    def test_a_retry_asks_for_one_entity_as_markdown_without_concepts(self):
        provider = FakeProvider(lambda labels, options: _result("{"))
        pages, _ = _run(provider, FIVE, concepts=True)
        assert len(pages) == 5
        for call in provider.calls[2:]:
            assert len(call["labels"]) == 1
            assert "response_format" not in call["options"]
            assert "CONCEPTS" not in call["prompt"]
            assert "## Name" in call["prompt"]


class TestRecomposeStructured:
    def test_json_becomes_the_markdown_the_section_parser_reads(self):
        text = json.dumps(
            {
                "concepts": ["Mass Production", "Fordism"],
                "sections": [{"heading": "Henry Ford", "body": "Text[^src1]"}],
                "citations": [{"key": "src1", "excerpt": "quoted"}],
            }
        )
        assert _recompose_structured(text, "s.txt") == (
            "CONCEPTS: Mass Production; Fordism\n\n"
            "## Henry Ford\n\nText[^src1]\n\n"
            "---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            '[^src1]: s.txt, excerpt: "quoted"'
        )

    def test_a_multi_line_excerpt_stays_one_footnote_line(self):
        text = json.dumps(
            {
                "sections": [{"heading": "Henry Ford", "body": "Text[^src1]"}],
                "citations": [{"key": "src1", "excerpt": "Henry Ford founded\n  Ford Motor."}],
            }
        )
        recomposed = _recompose_structured(text, "s.txt")
        assert recomposed is not None
        (citation,) = parse_wiki_citations(recomposed)
        assert citation.source_ref == 's.txt, excerpt: "Henry Ford founded Ford Motor."'

    def test_empty_lists_recompose_to_empty_text(self):
        assert _recompose_structured('{"sections": [], "citations": []}', "s.txt") == ""

    @pytest.mark.parametrize(
        "text",
        [
            "not json",
            '{"sections": [{"heading": "A", "body": "tru',
            "[1, 2]",
            '{"citations": []}',
            '{"sections": "x", "citations": []}',
            '{"sections": [{"heading": 1, "body": "b"}], "citations": []}',
            '{"sections": [], "citations": [{"key": "src1"}]}',
            '{"sections": [], "citations": [], "concepts": "x"}',
            '{"sections": [], "citations": [], "concepts": [1]}',
        ],
    )
    def test_malformed_json_is_none(self, text):
        assert _recompose_structured(text, "s.txt") is None


class TestFormatPieces:
    def test_the_markdown_instruction_carries_the_citation_block_format(self):
        text = _format_instruction(BatchFormat.MARKDOWN)
        assert "## Name" in text
        assert '[^src1]: {source_name}, excerpt: "exact quoted text"' in text

    def test_the_schema_lists_concepts_only_when_asked(self):
        with_concepts = _batch_response_format(True, False)["json_schema"]["schema"]
        without = _batch_response_format(False, False)["json_schema"]["schema"]
        assert sorted(with_concepts["required"]) == ["citations", "concepts", "sections"]
        assert sorted(without["required"]) == ["citations", "sections"]
        assert without["additionalProperties"] is False

    def test_the_schema_lists_entities_only_when_subjects_are_asked_for(self):
        with_subjects = _batch_response_format(True, True)["json_schema"]["schema"]
        without = _batch_response_format(True, False)["json_schema"]["schema"]
        assert sorted(with_subjects["required"]) == [
            "citations",
            "concepts",
            "entities",
            "sections",
        ]
        assert with_subjects["properties"]["entities"] == {
            "type": "array",
            "items": {"type": "string"},
        }
        assert "entities" not in without["properties"]

    def test_the_json_concept_instruction_does_not_ask_for_the_declaration_line(self):
        assert "CONCEPTS: first" in _concept_instruction([], BatchFormat.MARKDOWN)
        assert "CONCEPTS: first" not in _concept_instruction([], BatchFormat.JSON)


def _schema_of(extract_concepts: bool) -> dict:
    return _batch_response_format(extract_concepts, False)["json_schema"]["schema"]


class TestBatchResponseFormatValues:
    def test_the_response_format_is_a_strict_json_schema_named_wiki_batch(self):
        fmt = _batch_response_format(False, False)
        assert fmt["type"] == "json_schema"
        assert fmt["json_schema"]["name"] == "wiki_batch"
        assert fmt["json_schema"]["strict"] is True

    def test_a_section_requires_a_heading_and_a_body_and_no_more(self):
        section = _schema_of(False)["properties"]["sections"]["items"]
        assert section["required"] == ["heading", "body"]
        assert section["additionalProperties"] is False
        assert section["properties"] == {"heading": {"type": "string"}, "body": {"type": "string"}}

    def test_a_citation_requires_a_key_and_an_excerpt_and_no_more(self):
        citation = _schema_of(False)["properties"]["citations"]["items"]
        assert citation["required"] == ["key", "excerpt"]
        assert citation["additionalProperties"] is False
        assert citation["properties"] == {"key": {"type": "string"}, "excerpt": {"type": "string"}}

    def test_the_concepts_property_is_an_array_of_strings(self):
        assert _schema_of(True)["properties"]["concepts"] == {
            "type": "array",
            "items": {"type": "string"},
        }


class TestFormatInstructionText:
    def test_the_json_instruction_names_every_property_of_the_schema(self):
        properties = _schema_of(True)["properties"]
        assert sorted(properties) == ["citations", "concepts", "sections"]
        text = _format_instruction(BatchFormat.JSON) + _concept_instruction([], BatchFormat.JSON)
        for name in properties:
            assert f"`{name}` array" in text

    def test_the_markdown_instruction_carries_the_citation_block_separator_and_comment(self):
        text = _format_instruction(BatchFormat.MARKDOWN)
        assert f"\n\n{CITATION_BLOCK_SEP}\n{CITATION_BLOCK_COMMENT}\n[^src1]" in text

    def test_the_markdown_instruction_asks_to_end_with_a_citation_block(self):
        text = _format_instruction(BatchFormat.MARKDOWN)
        assert "End the response with a citation block in this format:\n\n" in text


class TestRecomposeDetails:
    def test_a_footnote_carries_the_key_of_its_citation(self):
        text = json.dumps(
            {
                "sections": [{"heading": "Henry Ford", "body": "Text[^src2]"}],
                "citations": [{"key": "src2", "excerpt": "quoted"}],
            }
        )
        recomposed = _recompose_structured(text, "s.txt")
        assert recomposed is not None
        assert recomposed.endswith('[^src2]: s.txt, excerpt: "quoted"')

    @pytest.mark.parametrize(
        "text",
        [
            '{"sections": ["a heading"], "citations": []}',
            '{"sections": [], "citations": ["src1"]}',
        ],
        ids=["section is not an object", "citation is not an object"],
    )
    def test_a_list_item_that_is_not_an_object_is_malformed(self, text):
        assert _recompose_structured(text, "s.txt") is None

    def test_a_json_answer_with_a_non_object_section_is_resent_as_markdown(self):
        bad = '{"sections": ["Henry Ford"], "citations": []}'
        provider = FakeProvider(
            lambda labels, options: _result(
                bad if "response_format" in options else _markdown(labels)
            )
        )
        pages, _ = _run(provider, FIVE)
        assert len(pages) == 5
        assert len(provider.calls) == 2
        assert "response_format" not in provider.calls[1]["options"]


class TestPromptBudget:
    """The chunk budget reserves room for the longest prompt that the call can send."""

    def _budgeted_prompt(self, monkeypatch, *, concepts: bool) -> str:
        seen: list[str | None] = []

        def record(chunks, config, prompt=None):
            seen.append(prompt)
            return chunks

        monkeypatch.setattr("lilbee.wiki.synthesis.truncate_chunks_to_budget", record)
        _run(FakeProvider(_plain_markdown), FIVE, concepts=concepts)
        assert len(seen) == 1
        assert seen[0] is not None
        return seen[0]

    def _rendered(self, fmt: BatchFormat, *, concepts: bool) -> str:
        instruction = _concept_instruction([], fmt) if concepts else ""
        return _build_batch_prompt(SOURCE, [_entity(n) for n in FIVE], "", instruction, cfg, fmt)

    @pytest.mark.parametrize(
        ("json_text", "markdown_text", "longer"),
        [("J" * 400, "M" * 10, BatchFormat.JSON), ("J" * 10, "M" * 400, BatchFormat.MARKDOWN)],
        ids=["json is longer", "markdown is longer"],
    )
    def test_the_budget_uses_the_longer_format_prompt(
        self, monkeypatch, json_text, markdown_text, longer
    ):
        texts = {BatchFormat.JSON: json_text, BatchFormat.MARKDOWN: markdown_text}
        monkeypatch.setattr("lilbee.wiki.synthesis._format_instruction", lambda fmt: texts[fmt])
        shorter = BatchFormat.MARKDOWN if longer is BatchFormat.JSON else BatchFormat.JSON
        longer_prompt = self._rendered(longer, concepts=False)
        assert len(longer_prompt) > len(self._rendered(shorter, concepts=False))
        assert self._budgeted_prompt(monkeypatch, concepts=False) == longer_prompt

    def test_the_budget_uses_the_costlier_prompt_not_the_longer_one(self, monkeypatch):
        texts = {BatchFormat.JSON: "J" * 400, BatchFormat.MARKDOWN: "東" * 150}
        monkeypatch.setattr("lilbee.wiki.synthesis._format_instruction", lambda fmt: texts[fmt])
        markdown_prompt = self._rendered(BatchFormat.MARKDOWN, concepts=False)
        assert len(markdown_prompt) < len(self._rendered(BatchFormat.JSON, concepts=False))
        assert self._budgeted_prompt(monkeypatch, concepts=False) == markdown_prompt

    def test_the_budget_counts_the_concept_instruction_of_a_concept_run(self, monkeypatch):
        budgeted = self._budgeted_prompt(monkeypatch, concepts=True)
        longest_with = max((self._rendered(fmt, concepts=True) for fmt in BatchFormat), key=len)
        longest_without = max((self._rendered(fmt, concepts=False) for fmt in BatchFormat), key=len)
        assert budgeted == longest_with
        assert len(budgeted) > len(longest_without)


class TestRetryScope:
    def test_a_retry_answer_writes_only_the_retried_entity(self):
        def single(labels, options):
            if labels == ["Assembly Line"]:
                return _result(_markdown(["Assembly Line", "Edsel Ford"]))
            raise ProviderError("down", kind=ProviderErrorKind.SERVER)

        provider = FakeProvider(lambda labels, options: _result(_json(FIVE[:3])), single=single)
        pages, _ = _run(provider, FIVE)
        assert len(pages) == 4
        assert _markers(FIVE) == ["Edsel Ford"]


class TestDeclaredConcepts:
    def test_a_concepts_line_is_ignored_when_concepts_were_not_asked_for(self):
        def answer(labels, options):
            return _result(_json([*labels, "Mass Production"], concepts=["Mass Production"]))

        pages, _ = _run(FakeProvider(answer), FIVE, concepts=False)
        assert len(pages) == 5
