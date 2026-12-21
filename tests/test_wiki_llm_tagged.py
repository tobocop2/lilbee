"""Tests for the subjects an ``llm_tagged`` build takes from the per-source wiki call."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from lilbee.core.config import WikiEntityMode, cfg
from lilbee.core.text import SLUG_MAX_BYTES, make_slug
from lilbee.data.store import SearchChunk
from lilbee.providers.base import ChatResult, FinishReason
from lilbee.wiki.entity_extractor import ChunkRef, EntityKind, ExtractedEntity
from lilbee.wiki.entity_extractor.llm_tagged import (
    LLM_SUBJECT_TYPE,
    LlmTaggedExtractor,
    ground_subjects,
)
from lilbee.wiki.generation import preview_build_entities, run_full_build
from lilbee.wiki.ingest import incremental_update
from lilbee.wiki.page import prompt_overhead_tokens, truncate_chunks_to_budget
from lilbee.wiki.shared import WikiSubdir
from lilbee.wiki.stats import BuildStats
from lilbee.wiki.synthesis import (
    _ENTITY_DECLARATION_RE,
    BatchFormat,
    _grounded_subjects,
    _parse_declaration,
    _recompose_structured,
    _record_subjects,
    _split_batched_output,
    _subject_instruction,
    generate_source_batch,
)

CHAT_MODEL_REF = "test/Test-Model-GGUF/test-Q4_K_M.gguf"
SOURCE = "doc.txt"
OTHER_SOURCE = "other.txt"

JAPANESE_PERSON = "豊田章男"
JAPANESE_PLACE = "東京"
JAPANESE_SENTENCE = f"{JAPANESE_PERSON}は{JAPANESE_PLACE}で会社を設立した。"
JAPANESE_EXCERPT = "会社を設立した"
MADE_UP_SUBJECT = "Zxqv Nonexistent"

ENGLISH_PERSON = "Ada Lovelace"
ENGLISH_ORG = "Analytical Society"
ENGLISH_SENTENCE = f"{ENGLISH_PERSON} joined the {ENGLISH_ORG} in London."
ENGLISH_EXCERPT = "joined the"

SPLIT_NUM_CTX = 4096

GERMAN_PLACE = "München"
GERMAN_SENTENCE = f"Das Werk steht in {GERMAN_PLACE}."


def _chunk(text: str, index: int = 0, source: str = SOURCE) -> SearchChunk:
    return SearchChunk(
        source=source, content_type="text/plain", chunk_type="raw", page_start=0, page_end=0,
        line_start=0, line_end=0, chunk=text, chunk_index=index, vector=[0.1] * cfg.embedding_dim,
    )  # fmt: skip


def _subject(label: str, refs: tuple[ChunkRef, ...]) -> ExtractedEntity:
    return ExtractedEntity(
        slug=make_slug(label),
        kind=EntityKind.ENTITY,
        label=label,
        type_hint=LLM_SUBJECT_TYPE,
        chunk_refs=refs,
    )


class TestGroundSubjects:
    def test_a_label_the_text_contains_is_kept_with_the_chunks_that_name_it(self) -> None:
        chunks = [
            _chunk(ENGLISH_SENTENCE, 0),
            _chunk("Nothing here.", 1),
            _chunk(ENGLISH_SENTENCE, 2),
        ]
        (subject,) = ground_subjects([ENGLISH_PERSON], chunks)
        assert subject.label == ENGLISH_PERSON
        assert subject.slug == make_slug(ENGLISH_PERSON)
        assert subject.kind is EntityKind.ENTITY
        assert subject.type_hint == LLM_SUBJECT_TYPE
        assert subject.chunk_refs == (ChunkRef(SOURCE, 0), ChunkRef(SOURCE, 2))

    def test_a_label_the_text_lacks_is_dropped(self) -> None:
        assert ground_subjects([MADE_UP_SUBJECT], [_chunk(ENGLISH_SENTENCE)]) == []

    def test_case_does_not_matter(self) -> None:
        (subject,) = ground_subjects([ENGLISH_PERSON.upper()], [_chunk(ENGLISH_SENTENCE)])
        assert subject.label == ENGLISH_PERSON.upper()

    def test_composed_and_decomposed_forms_are_the_same_text(self) -> None:
        decomposed = unicodedata.normalize("NFD", GERMAN_SENTENCE)
        assert ground_subjects([GERMAN_PLACE], [_chunk(decomposed)])

    def test_a_label_in_a_script_with_no_spaces_is_found(self) -> None:
        labels = [JAPANESE_PERSON, JAPANESE_PLACE]
        subjects = ground_subjects(labels, [_chunk(JAPANESE_SENTENCE)])
        assert [s.label for s in subjects] == labels

    def test_the_whitespace_of_a_label_is_collapsed_before_it_is_looked_up(self) -> None:
        spaced = f"  {ENGLISH_PERSON.replace(' ', '  ')} "
        (subject,) = ground_subjects([spaced], [_chunk(ENGLISH_SENTENCE)])
        assert subject.label == ENGLISH_PERSON

    @pytest.mark.parametrize("label", ["", "ab", "| | Body", "?!?"])
    def test_a_label_that_is_noise_is_dropped_even_when_the_text_has_it(self, label: str) -> None:
        assert ground_subjects([label], [_chunk(f"x {label} y")]) == []

    def test_a_second_label_with_the_same_slug_is_dropped(self) -> None:
        subjects = ground_subjects(
            [ENGLISH_PERSON, ENGLISH_PERSON.upper()], [_chunk(ENGLISH_SENTENCE)]
        )
        assert [s.label for s in subjects] == [ENGLISH_PERSON]

    def test_a_dropped_label_does_not_end_the_labels_after_it(self) -> None:
        labels = ["ab", ENGLISH_PERSON, ENGLISH_PERSON.upper(), ENGLISH_ORG]
        subjects = ground_subjects(labels, [_chunk(ENGLISH_SENTENCE)])
        assert [s.label for s in subjects] == [ENGLISH_PERSON, ENGLISH_ORG]

    @pytest.mark.parametrize(
        "filler", ["\u3164", "\u115f", "\uffa0"], ids=["u3164", "u115f", "uffa0"]
    )
    def test_a_declared_label_of_default_ignorable_letters_names_no_subject(
        self, filler: str
    ) -> None:
        label = filler * 3
        assert ground_subjects([label], [_chunk(f"x {label} y")]) == []

    def test_a_long_label_in_a_three_byte_script_has_a_slug_that_fits_a_file_name(self) -> None:
        label = JAPANESE_PERSON * 23
        (subject,) = ground_subjects([label], [_chunk(label)])
        assert len(label) == 92
        assert len(subject.slug.encode("utf-8")) <= SLUG_MAX_BYTES


def _extractor(
    rows: list[dict[str, Any]],
    floor: int = 1,
) -> tuple[LlmTaggedExtractor, MagicMock]:
    store = MagicMock()
    store.wiki_mention_rows.return_value = rows
    config = cfg.model_copy(update={"wiki_entity_min_mentions": floor})
    return LlmTaggedExtractor(config, store), store


def _row(label: str, source: str = SOURCE) -> dict[str, Any]:
    return {"label": label, "source": source}


class TestLlmTaggedExtract:
    def test_it_reports_available_and_names_no_chunks_for_an_empty_corpus(self) -> None:
        extractor, store = _extractor([])
        assert extractor.available() is True
        assert extractor.extract([]) == []
        store.wiki_mention_rows.assert_not_called()

    def test_a_kept_subject_is_returned_with_its_refs_in_the_given_chunks(self) -> None:
        extractor, _ = _extractor([_row(ENGLISH_PERSON)])
        (entity,) = extractor.extract([_chunk(ENGLISH_SENTENCE, 4), _chunk("none", 5)])
        assert entity.label == ENGLISH_PERSON
        assert entity.type_hint == LLM_SUBJECT_TYPE
        assert entity.chunk_refs == (ChunkRef(SOURCE, 4),)

    def test_a_subject_the_chunks_no_longer_name_is_dropped(self) -> None:
        extractor, _ = _extractor([_row(ENGLISH_PERSON)])
        assert extractor.extract([_chunk("The text changed.")]) == []

    def test_a_subject_kept_for_another_source_is_not_read_into_this_one(self) -> None:
        extractor, _ = _extractor([_row(ENGLISH_PERSON, OTHER_SOURCE)])
        assert extractor.extract([_chunk(ENGLISH_SENTENCE, source=SOURCE)]) == []

    def test_a_subject_named_in_two_sources_is_one_entity_with_both_sources_refs(self) -> None:
        rows = [_row(ENGLISH_PERSON, SOURCE), _row(ENGLISH_PERSON.upper(), OTHER_SOURCE)]
        extractor, _ = _extractor(rows)
        chunks = [_chunk(ENGLISH_SENTENCE, 0), _chunk(ENGLISH_SENTENCE, 0, OTHER_SOURCE)]
        (entity,) = extractor.extract(chunks)
        assert entity.label == ENGLISH_PERSON
        assert entity.chunk_refs == (ChunkRef(SOURCE, 0), ChunkRef(OTHER_SOURCE, 0))

    def test_the_mention_floor_applies_to_the_refs_over_every_source(self) -> None:
        rows = [_row(ENGLISH_PERSON, SOURCE), _row(ENGLISH_PERSON, OTHER_SOURCE)]
        chunks = [_chunk(ENGLISH_SENTENCE, 0), _chunk(ENGLISH_SENTENCE, 0, OTHER_SOURCE)]
        below, _ = _extractor(rows, floor=3)
        assert below.extract(chunks) == []
        at_floor, _ = _extractor(rows, floor=2)
        assert len(at_floor.extract(chunks)) == 1

    def test_entities_come_back_in_slug_order(self) -> None:
        extractor, _ = _extractor([_row(ENGLISH_PERSON), _row(ENGLISH_ORG)])
        slugs = [e.slug for e in extractor.extract([_chunk(ENGLISH_SENTENCE)])]
        assert slugs == sorted(slugs)
        assert len(slugs) == 2


class TestGroundedSubjectsOfAResponse:
    def test_only_declared_and_grounded_labels_survive(self) -> None:
        text = f"ENTITIES: {ENGLISH_PERSON}; {MADE_UP_SUBJECT}\n\n## {ENGLISH_PERSON}\nbody"
        config = cfg.model_copy(update={"wiki_entity_min_mentions": 1})
        subjects = _grounded_subjects(text, [], [_chunk(ENGLISH_SENTENCE)], config)
        assert [s.label for s in subjects] == [ENGLISH_PERSON]

    def test_a_subject_an_extracted_entity_already_covers_is_left_to_it(self) -> None:
        text = f"ENTITIES: {ENGLISH_PERSON}"
        chunks = [_chunk(ENGLISH_SENTENCE)]
        covered = _subject(ENGLISH_PERSON, (ChunkRef(SOURCE, 0),))
        config = cfg.model_copy(update={"wiki_entity_min_mentions": 1})
        assert _grounded_subjects(text, [covered], chunks, config) == []

    def test_a_subject_below_the_mention_floor_is_dropped(self) -> None:
        text = f"ENTITIES: {ENGLISH_PERSON}"
        chunks = [_chunk(ENGLISH_SENTENCE)]
        config = cfg.model_copy(update={"wiki_entity_min_mentions": 2})
        assert _grounded_subjects(text, [], chunks, config) == []

    def test_a_response_with_no_declaration_names_no_subject(self) -> None:
        config = cfg.model_copy(update={"wiki_entity_min_mentions": 1})
        assert _grounded_subjects("## Heading\nbody", [], [_chunk(ENGLISH_SENTENCE)], config) == []


class TestEntitiesDeclaration:
    def test_a_declared_subject_binds_a_section_as_an_entity(self) -> None:
        subject = _subject(ENGLISH_PERSON, (ChunkRef(SOURCE, 0),))
        text = f"ENTITIES: {ENGLISH_PERSON}\n\n## {ENGLISH_PERSON}\nbody text"
        parsed = _split_batched_output(text, {subject.label})
        assert parsed[ENGLISH_PERSON][0] is EntityKind.ENTITY
        assert "ENTITIES:" not in parsed[ENGLISH_PERSON][1]

    def test_the_declaration_line_is_not_read_as_a_section_header(self) -> None:
        text = f"## ENTITIES: {ENGLISH_PERSON}\n\n## {ENGLISH_PERSON}\nbody text"
        parsed = _split_batched_output(text, {ENGLISH_PERSON})
        assert list(parsed) == [ENGLISH_PERSON]

    @pytest.mark.parametrize(
        "line",
        [
            f"**ENTITIES:** {ENGLISH_PERSON}; {ENGLISH_ORG}",
            f"**ENTITIES: {ENGLISH_PERSON}; {ENGLISH_ORG}**",
            f"`ENTITIES: {ENGLISH_PERSON}; {ENGLISH_ORG}`",
            f"## ENTITIES: {ENGLISH_PERSON}; {ENGLISH_ORG}",
            f"> ENTITIES:  {ENGLISH_PERSON} ; {ENGLISH_ORG} ",
        ],
        ids=["bold-label", "bold-line", "code", "heading", "blockquote"],
    )
    def test_a_decorated_declaration_line_still_names_its_subjects(self, line: str) -> None:
        assert _parse_declaration(line, _ENTITY_DECLARATION_RE) == {ENGLISH_PERSON, ENGLISH_ORG}

    @pytest.mark.parametrize("label", ["entities", "Entities", "eNtItIeS"])
    def test_the_declaration_label_ignores_case(self, label: str) -> None:
        text = f"{label}: {ENGLISH_PERSON}"
        assert _parse_declaration(text, _ENTITY_DECLARATION_RE) == {ENGLISH_PERSON}

    def test_a_declaration_rendered_as_a_header_is_removed_from_the_sections(self) -> None:
        text = (
            f"## ENTITIES: {ENGLISH_PERSON}\n\nIntro prose about the society.\n\n"
            f"## {ENGLISH_PERSON}\nbody text"
        )
        parsed = _split_batched_output(text, {ENGLISH_PERSON})
        assert parsed[ENGLISH_PERSON][1] == f"# {ENGLISH_PERSON}\n\nbody text"

    def test_a_header_declaring_nothing_does_not_end_the_preamble(self) -> None:
        text = f"## CONCEPTS: \nENTITIES: {ENGLISH_PERSON}\n\n## {ENGLISH_PERSON}\nbody text"
        assert _parse_declaration(text, _ENTITY_DECLARATION_RE) == {ENGLISH_PERSON}

    def test_json_entities_become_the_declaration_line(self) -> None:
        text = json.dumps(
            {
                "concepts": ["Computing"],
                "entities": [ENGLISH_PERSON, ENGLISH_ORG],
                "sections": [{"heading": ENGLISH_PERSON, "body": "b"}],
                "citations": [],
            }
        )
        recomposed = _recompose_structured(text, SOURCE)
        assert recomposed is not None
        assert recomposed.startswith(
            f"CONCEPTS: Computing\n\nENTITIES: {ENGLISH_PERSON}; {ENGLISH_ORG}\n\n## "
        )

    def test_a_json_answer_with_no_entities_key_recomposes_without_the_line(self) -> None:
        text = json.dumps({"sections": [{"heading": "H", "body": "b"}], "citations": []})
        assert _recompose_structured(text, SOURCE) == "## H\n\nb"

    @pytest.mark.parametrize("entities", ["Ada", [1, 2], {"a": "b"}])
    def test_json_entities_that_are_not_a_list_of_strings_are_malformed(
        self, entities: object
    ) -> None:
        text = json.dumps({"sections": [], "citations": [], "entities": entities})
        assert _recompose_structured(text, SOURCE) is None

    def test_the_markdown_instruction_asks_for_the_declaration_line(self) -> None:
        text = _subject_instruction(BatchFormat.MARKDOWN)
        assert "`ENTITIES: first; second`" in text
        assert "own language" in text

    def test_the_json_instruction_asks_for_the_array(self) -> None:
        text = _subject_instruction(BatchFormat.JSON)
        assert "`entities` array" in text
        assert "ENTITIES:" not in text


def _json_answer(
    sections: list[str], subjects: list[str], excerpt: str, concepts: list[str] | None = None
) -> str:
    payload: dict[str, object] = {
        "sections": [{"heading": s, "body": f"> {s}: {excerpt}[^src1]"} for s in sections],
        "citations": [{"key": "src1", "excerpt": excerpt}],
        "entities": subjects,
    }
    if concepts is not None:
        payload["concepts"] = concepts
    return json.dumps(payload)


class _Provider:
    """Answers every call with one fixed text and keeps what it was asked."""

    def __init__(self, answer: Callable[[dict[str, Any]], str]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._answer = answer

    def get_capabilities(self, *_a: Any, **_kw: Any) -> list[str]:
        return []

    def chat(
        self, messages: list[dict[str, str]], *, stream: bool = False,
        options: dict[str, Any] | None = None, **_kw: Any,
    ) -> ChatResult:  # fmt: skip
        call = {"prompt": "\n".join(m["content"] for m in messages), "options": options or {}}
        self.calls.append(call)
        return ChatResult(text=self._answer(call), tool_calls=(), finish_reason=FinishReason.STOP)


@pytest.fixture(autouse=True)
def isolated(wiki_isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cfg.wiki = True
    cfg.wiki_batch_min_chunks = 1
    cfg.wiki_entity_min_mentions = 1
    cfg.wiki_entity_mode = WikiEntityMode.LLM_TAGGED
    services = MagicMock()
    services.embedder.embed_batch.side_effect = lambda texts, **kw: [
        [0.1] * cfg.embedding_dim for _ in texts
    ]
    monkeypatch.setattr("lilbee.wiki.page.get_services", lambda: services)
    monkeypatch.setattr("lilbee.wiki.quality.get_services", lambda: services)
    return wiki_isolated_env


def _run(
    provider: _Provider,
    text: str | list[str],
    *,
    concepts: bool = True,
    entities: list[ExtractedEntity] | None = None,
) -> tuple[list[Path], MagicMock]:
    store = MagicMock()
    store.source_ids.return_value = {}
    texts = [text] if isinstance(text, str) else text  # a str is one chunk, a list is several
    pages = generate_source_batch(
        source=SOURCE,
        entities=entities or [],
        chunks=[_chunk(t, index) for index, t in enumerate(texts)],
        provider=provider,  # type: ignore[arg-type]
        store=store,
        config=cfg,
        extract_concepts=concepts,
        written_concept_slugs={},
        stats=BuildStats(),
    )
    return pages, store


def _schema_properties(call: dict[str, Any]) -> dict[str, Any]:
    return call["options"]["response_format"]["json_schema"]["schema"]["properties"]


def _entity_pages() -> set[str]:
    directory = cfg.data_root / cfg.wiki_dir / WikiSubdir.ENTITIES
    return {p.stem for p in directory.glob("*.md")} if directory.is_dir() else set()


class TestLlmTaggedBuild:
    def test_a_subject_in_any_script_gets_an_entity_page_in_one_call(self) -> None:
        sections = [JAPANESE_PERSON, JAPANESE_PLACE, MADE_UP_SUBJECT]
        declared = [JAPANESE_PERSON, JAPANESE_PLACE, MADE_UP_SUBJECT]
        provider = _Provider(lambda _c: _json_answer(sections, declared, JAPANESE_EXCERPT))
        pages, _ = _run(provider, JAPANESE_SENTENCE)
        assert len(provider.calls) == 1
        assert _entity_pages() == {make_slug(JAPANESE_PERSON), make_slug(JAPANESE_PLACE)}
        assert len(pages) == 2

    def test_the_call_asks_for_the_entities_array_and_requires_it(self) -> None:
        provider = _Provider(lambda _c: _json_answer([], [], JAPANESE_EXCERPT))
        _run(provider, JAPANESE_SENTENCE)
        (call,) = provider.calls
        assert "`entities` array" in call["prompt"]
        schema = call["options"]["response_format"]["json_schema"]["schema"]
        assert "entities" in schema["required"]

    def test_a_markdown_answer_declares_its_subjects_on_one_line(self) -> None:
        cfg.wiki_entity_batch_prompt = (
            "NER ENTITIES: {entity_list}\n{concept_instruction}{chunks_text}{source}"
        )
        person_body = f"> {ENGLISH_PERSON}: {ENGLISH_EXCERPT}[^src1]"
        org_body = f"> {ENGLISH_ORG}: {ENGLISH_EXCERPT}[^src1]"
        answer = (
            f"ENTITIES: {ENGLISH_PERSON}; {ENGLISH_ORG}\n\n"
            f"## {ENGLISH_PERSON}\n\n{person_body}\n\n## {ENGLISH_ORG}\n\n{org_body}\n\n---\n"
            "<!-- citations (auto-generated from _citations table -- do not edit) -->\n"
            f'[^src1]: {SOURCE}, excerpt: "{ENGLISH_EXCERPT}"\n'
        )
        provider = _Provider(lambda _c: answer)
        _run(provider, ENGLISH_SENTENCE)
        assert "`ENTITIES: first; second`" in provider.calls[0]["prompt"]
        assert _entity_pages() == {make_slug(ENGLISH_PERSON), make_slug(ENGLISH_ORG)}

    def test_the_grounded_subjects_are_kept_for_the_source(self) -> None:
        declared = [JAPANESE_PERSON, MADE_UP_SUBJECT]
        answer = _json_answer([JAPANESE_PERSON], declared, JAPANESE_EXCERPT)
        provider = _Provider(lambda _c: answer)
        _, store = _run(provider, JAPANESE_SENTENCE)
        store.replace_wiki_mentions_for_source.assert_called_once_with(
            SOURCE,
            [
                {
                    "slug": make_slug(JAPANESE_PERSON),
                    "label": JAPANESE_PERSON,
                    "kind": EntityKind.ENTITY.value,
                    "type_hint": LLM_SUBJECT_TYPE,
                    "source": SOURCE,
                    "mention_count": 1,
                    "chunk_indices": [0],
                }
            ],
        )

    def test_a_response_with_no_grounded_subject_keeps_nothing(self) -> None:
        provider = _Provider(lambda _c: _json_answer([], [MADE_UP_SUBJECT], JAPANESE_EXCERPT))
        _, store = _run(provider, JAPANESE_SENTENCE)
        store.replace_wiki_mentions_for_source.assert_not_called()
        assert _entity_pages() == set()

    def test_a_pass_that_curates_no_concepts_asks_for_no_subjects(self) -> None:
        provider = _Provider(lambda _c: _json_answer([], [], JAPANESE_EXCERPT))
        _, store = _run(provider, JAPANESE_SENTENCE, concepts=False)
        (call,) = provider.calls
        assert "SUBJECTS" not in call["prompt"]
        assert "entities" not in _schema_properties(call)
        store.replace_wiki_mentions_for_source.assert_not_called()

    def test_ner_entities_mode_asks_for_no_subjects(self) -> None:
        cfg.wiki_entity_mode = WikiEntityMode.NER_ENTITIES
        provider = _Provider(lambda _c: _json_answer([], [], JAPANESE_EXCERPT))
        _, store = _run(provider, JAPANESE_SENTENCE)
        (call,) = provider.calls
        assert "SUBJECTS" not in call["prompt"]
        assert "entities" not in _schema_properties(call)
        store.replace_wiki_mentions_for_source.assert_not_called()

    def test_with_no_chat_model_the_mode_asks_for_no_subjects(self) -> None:
        cfg.chat_model = ""
        provider = _Provider(lambda _c: _json_answer([], [], JAPANESE_EXCERPT))
        _, store = _run(provider, JAPANESE_SENTENCE)
        assert "SUBJECTS" not in provider.calls[0]["prompt"]
        store.replace_wiki_mentions_for_source.assert_not_called()


def _scoring_chunk_texts(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    scored: list[list[str]] = []

    def record(chunks: list[SearchChunk], *_a: Any, **_kw: Any) -> float:
        scored.append([c.chunk for c in chunks])
        return 1.0

    monkeypatch.setattr("lilbee.wiki.batch.check_faithfulness", record)
    return scored


def _overhead_prompts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    prompts: list[str] = []

    def spy(chunks: list[SearchChunk], config: Any, prompt: str | None = None) -> Any:
        assert prompt is not None
        prompts.append(prompt)
        return truncate_chunks_to_budget(chunks, config, prompt)

    monkeypatch.setattr("lilbee.wiki.synthesis.truncate_chunks_to_budget", spy)
    return prompts


class TestSubjectCallSites:
    def test_a_subject_is_scored_against_the_chunks_that_name_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        scored = _scoring_chunk_texts(monkeypatch)
        answer = _json_answer([JAPANESE_PERSON], [JAPANESE_PERSON], JAPANESE_EXCERPT)
        _run(_Provider(lambda _c: answer), ["関係のない文。", JAPANESE_SENTENCE])
        assert scored == [[JAPANESE_SENTENCE]]

    def test_the_prompt_budget_counts_the_subject_instruction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        prompts = _overhead_prompts(monkeypatch)
        answer = _json_answer([], [], JAPANESE_EXCERPT)
        _run(_Provider(lambda _c: answer), JAPANESE_SENTENCE)
        cfg.wiki_entity_mode = WikiEntityMode.NER_ENTITIES
        _run(_Provider(lambda _c: answer), JAPANESE_SENTENCE)
        with_subjects, without_subjects = prompts
        least = min(
            prompt_overhead_tokens(cfg, without_subjects + _subject_instruction(fmt))
            for fmt in BatchFormat
        )
        assert prompt_overhead_tokens(cfg, with_subjects) >= least

    def test_a_prompt_that_asks_for_subjects_still_asks_for_concepts(self) -> None:
        provider = _Provider(lambda _c: _json_answer([], [], JAPANESE_EXCERPT))
        _run(provider, JAPANESE_SENTENCE)
        prompt = provider.calls[0]["prompt"]
        assert "SUBJECTS" in prompt
        assert "3-5 CONCEPTS" in prompt

    def test_the_retry_of_a_missing_entity_does_not_ask_for_subjects(self) -> None:
        missing = _subject(ENGLISH_PERSON, (ChunkRef(SOURCE, 0),))
        provider = _Provider(lambda _c: _json_answer([], [], ENGLISH_EXCERPT))
        _run(provider, ENGLISH_SENTENCE, entities=[missing])
        batch_call, retry_call = provider.calls[:2]
        assert "SUBJECTS" in batch_call["prompt"]
        assert "SUBJECTS" not in retry_call["prompt"]

    def test_a_source_split_over_calls_asks_once_and_keeps_every_entity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg.num_ctx = SPLIT_NUM_CTX
        services = MagicMock()
        services.embedder.embed_batch.side_effect = lambda texts, **kw: [
            [0.1] * cfg.embedding_dim for _ in texts
        ]
        monkeypatch.setattr("lilbee.wiki.synthesis.get_services", lambda: services)
        extracted = _subject(ENGLISH_ORG, (ChunkRef(SOURCE, 0),))
        filler = [f"Entry {i} notes the routine tally of the day. " * 8 for i in range(1, 60)]
        provider = _Provider(lambda _c: _json_answer([], [ENGLISH_PERSON], ENGLISH_EXCERPT))
        _, store = _run(provider, [ENGLISH_SENTENCE, *filler], entities=[extracted])
        asking = [call for call in provider.calls if "SUBJECTS" in call["prompt"]]
        assert len(provider.calls) > 1
        assert len(asking) == 1
        ((_, rows),) = [call.args for call in store.replace_wiki_mentions_for_source.mock_calls]
        assert {row["label"] for row in rows} == {ENGLISH_ORG, ENGLISH_PERSON}

    def test_a_declaration_in_a_mode_that_did_not_ask_for_subjects_is_not_read(self) -> None:
        cfg.wiki_entity_mode = WikiEntityMode.NER_ENTITIES
        answer = _json_answer([JAPANESE_PERSON], [JAPANESE_PERSON], JAPANESE_EXCERPT)
        _, store = _run(_Provider(lambda _c: answer), JAPANESE_SENTENCE)
        assert _entity_pages() == set()
        store.replace_wiki_mentions_for_source.assert_not_called()


class TestRecordSubjects:
    def test_the_chunk_indices_of_a_row_are_capped_and_the_count_is_not(self) -> None:
        refs = tuple(ChunkRef(SOURCE, index) for index in range(3))
        store = MagicMock()
        config = cfg.model_copy(update={"wiki_stub_max_chunk_refs": 2})
        _record_subjects(store, SOURCE, [_subject(ENGLISH_PERSON, refs)], config)
        ((_, rows),) = [call.args for call in store.replace_wiki_mentions_for_source.mock_calls]
        assert [(r["mention_count"], r["chunk_indices"]) for r in rows] == [(3, [0, 1])]

    def test_a_source_none_of_the_named_subjects_mention_keeps_an_empty_list(self) -> None:
        elsewhere = _subject(ENGLISH_PERSON, (ChunkRef(OTHER_SOURCE, 0),))
        store = MagicMock()
        _record_subjects(store, SOURCE, [elsewhere], cfg)
        store.replace_wiki_mentions_for_source.assert_called_once_with(SOURCE, [])


def _services_holding(rows: list[dict[str, Any]], text: str) -> MagicMock:
    services = MagicMock()
    services.store.get_sources.return_value = [{"filename": SOURCE}]
    services.store.get_chunks_by_source.return_value = [_chunk(text)]
    services.store.wiki_mention_rows.return_value = rows
    return services


class TestRealExtractorAtTheCallSites:
    """The factory hands the real ``llm_tagged`` extractor the store that keeps the subjects."""

    def test_a_full_build_names_the_kept_subjects_to_the_page_builder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        services = _services_holding([_row(ENGLISH_PERSON)], ENGLISH_SENTENCE)
        monkeypatch.setattr("lilbee.wiki.generation.get_services", lambda: services)
        monkeypatch.setattr("lilbee.wiki.generation.update_wiki_index", MagicMock())
        monkeypatch.setattr("lilbee.wiki.generation.append_wiki_log", MagicMock())
        build = MagicMock(return_value=[Path("x.md")])
        monkeypatch.setattr("lilbee.wiki.generation.build_wiki", build)
        run_full_build(cfg)
        entities, _provider, store = build.call_args.args[:3]
        assert [(e.label, e.type_hint) for e in entities] == [(ENGLISH_PERSON, LLM_SUBJECT_TYPE)]
        assert store is services.store

    @pytest.mark.asyncio
    async def test_an_incremental_update_names_the_kept_subjects_to_the_page_builder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        services = _services_holding([_row(ENGLISH_PERSON)], ENGLISH_SENTENCE)
        monkeypatch.setattr("lilbee.wiki.ingest.get_services", lambda: services)
        monkeypatch.setattr("lilbee.wiki.update_wiki_index", MagicMock())
        monkeypatch.setattr("lilbee.wiki.append_wiki_log", MagicMock())
        build = MagicMock(return_value=[])
        monkeypatch.setattr("lilbee.wiki.build_wiki", build)
        await incremental_update({SOURCE})
        entities, _provider, store = build.call_args.args[:3]
        assert [(e.label, e.type_hint) for e in entities] == [(ENGLISH_PERSON, LLM_SUBJECT_TYPE)]
        assert store is services.store

    def test_a_dry_run_lists_the_kept_subjects(self, monkeypatch: pytest.MonkeyPatch) -> None:
        services = _services_holding([_row(ENGLISH_PERSON)], ENGLISH_SENTENCE)
        monkeypatch.setattr("lilbee.wiki.generation.get_services", lambda: services)
        candidates = preview_build_entities(cfg)
        assert [(c["label"], c["type_hint"]) for c in candidates] == [
            (ENGLISH_PERSON, LLM_SUBJECT_TYPE)
        ]
