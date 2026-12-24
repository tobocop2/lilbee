"""Per-section chunk selection when a source does not fit the wiki prompt."""

from __future__ import annotations

import math
import re
import zlib
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lilbee.core.config import Config, cfg
from lilbee.core.text import make_slug
from lilbee.data.store import SearchChunk
from lilbee.providers.base import ChatResult, FinishReason
from lilbee.wiki.entity_extractor import ChunkRef, EntityKind, ExtractedEntity
from lilbee.wiki.grammar import CITATION_BLOCK_COMMENT, CITATION_BLOCK_SEP
from lilbee.wiki.shared import WikiSubdir
from lilbee.wiki.synthesis import SubjectLedger, generate_source_batch

NUM_CTX = 4096
OUT_TOKENS = 512
LONG_CHUNKS = 60
SHORT_CHUNKS = 6
CONCEPT_MARKER = "identify 3-5 CONCEPTS"
LABEL_LINE = re.compile(r"NER ENTITIES: (.*)\n")
CHUNK_MARKER = re.compile(r"\[Chunk \d+\]")
SOURCE = "notes.txt"

# Two unrelated domains. The last label of each has no extraction refs, so only the vector
# ranking can bring its chunk into a call.
DOMAINS = {
    "orchard": ["Quillfeather Orchard", "Marrowdene Vale", "Tamsin Ridge", "Brindlecombe Cellar"],
    "ledger": ["Harrowgate Fund", "Pellmoor Levy", "Dunstable Reserve", "Wexcombe Audit"],
}
FACT_CHUNKS = [5, 30, 55, 45]


def _bow(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        vec[zlib.crc32(token.encode()) % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _code(label: str) -> str:
    return label.split()[0][:5].upper()


def _fact(label: str, ranked_by_vector: bool) -> str:
    """The planted sentence; the ref-less label repeats its name so its chunk ranks first."""
    sentence = f"The {label} carries registry code {_code(label)}-4711 in the survey rolls."
    return f"{label} {label} {label} {sentence}" if ranked_by_vector else sentence


def _fact_sentence(label: str) -> str:
    return f"The {label} carries registry code {_code(label)}-4711 in the survey rolls."


def _chunks(labels: list[str], count: int) -> list[SearchChunk]:
    texts = [
        " ".join(f"Entry {i} line {k} notes the routine tally." for k in range(8))
        for i in range(count)
    ]
    for position, label in enumerate(labels):
        chunk = FACT_CHUNKS[position] if count == LONG_CHUNKS else position * 2 + 1
        texts[chunk] += " " + _fact(label, ranked_by_vector=position == len(labels) - 1)
    return [
        SearchChunk(
            source=SOURCE,
            content_type="text/plain",
            chunk_type="raw",
            page_start=0,
            page_end=0,
            line_start=0,
            line_end=0,
            chunk=text,
            chunk_index=i,
            vector=_bow(text, cfg.embedding_dim),
        )
        for i, text in enumerate(texts)
    ]


def _entities(labels: list[str], count: int) -> list[ExtractedEntity]:
    entities = []
    for position, label in enumerate(labels):
        chunk = FACT_CHUNKS[position] if count == LONG_CHUNKS else position * 2 + 1
        is_last = position == len(labels) - 1
        refs = () if is_last and count == LONG_CHUNKS else (ChunkRef(SOURCE, chunk),)
        entities.append(
            ExtractedEntity(
                slug=make_slug(label),
                kind=EntityKind.ENTITY,
                label=label,
                type_hint="MISC",
                chunk_refs=refs,
            )
        )
    return entities


class ScriptedProvider:
    """A chat stand-in that writes a section from the facts present in its prompt."""

    def __init__(self, omit_first: set[str] | None = None) -> None:
        self.prompts: list[str] = []
        self.omit = set(omit_first or ())

    def get_capabilities(self, model: str) -> list[str]:
        return []

    def chat(self, messages, stream=False, options=None, internal=False) -> ChatResult:
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        labels = [x.strip() for x in LABEL_LINE.search(prompt).group(1).split(",")]
        sections: list[tuple[str, str]] = []
        if CONCEPT_MARKER in prompt:
            first = re.search(r"\[Chunk 1\][^\n]*:\n([^.\n]*\.)", prompt).group(1)
            sections.append(("Registry Practice", first))
        for label in labels:
            if label in self.omit:
                self.omit.discard(label)
                continue
            code = re.escape(_code(label))
            hit = re.search(rf"([^.\n]*registry code {code}-\d+[^.\n]*\.)", prompt)
            if hit:
                sections.append((label, hit.group(1).strip()))
        parts = [f"## {h}\n\n> {s}[^src{i}]" for i, (h, s) in enumerate(sections, 1)]
        if CONCEPT_MARKER in prompt:
            parts.insert(0, "CONCEPTS: Registry Practice")
        lines = [CITATION_BLOCK_SEP, CITATION_BLOCK_COMMENT]
        lines += [f'[^src{i}]: {SOURCE}, excerpt: "{s}"' for i, (_, s) in enumerate(sections, 1)]
        text = "\n\n".join(parts) + "\n\n" + "\n".join(lines)
        return ChatResult(text=text, tool_calls=(), finish_reason=FinishReason.STOP)


@pytest.fixture(autouse=True)
def wiki_env(wiki_isolated_env: Path, monkeypatch):
    cfg.num_ctx = NUM_CTX
    cfg.wiki_summary_max_tokens = OUT_TOKENS
    cfg.wiki_embedding_faithfulness_threshold = 0.0
    default = Config.model_fields["wiki_entity_batch_prompt"].default
    cfg.wiki_entity_batch_prompt = default.replace("{format_instruction}", "")
    services = MagicMock()
    services.embedder.embed_batch.side_effect = lambda texts, **kw: [
        _bow(t, cfg.embedding_dim) for t in texts
    ]
    for module in ("page", "quality", "synthesis"):
        monkeypatch.setattr(f"lilbee.wiki.{module}.get_services", lambda: services)
    yield services


def _run(labels: list[str], count: int, provider: ScriptedProvider, *, concepts: bool = False):
    chunks = _chunks(labels, count)
    store = MagicMock()
    store.source_ids.return_value = {}
    generate_source_batch(
        SOURCE,
        _entities(labels, count),
        chunks,
        provider,
        store,
        cfg,
        extract_concepts=concepts,
        written_concept_slugs={},
        subjects=SubjectLedger(MagicMock(), cfg, []),
    )


def _page(label: str) -> str | None:
    path = cfg.data_root / cfg.wiki_dir / WikiSubdir.ENTITIES / f"{make_slug(label)}.md"
    return path.read_text(encoding="utf-8") if path.exists() else None


def _footnote_carries_fact(label: str) -> bool:
    text = _page(label)
    if text is None:
        return False
    return any(
        line.startswith("[^") and _fact_sentence(label) in line for line in text.splitlines()
    )


@pytest.mark.parametrize("domain", sorted(DOMAINS))
class TestLongSource:
    def test_every_section_reaches_its_deep_fact(self, domain: str) -> None:
        labels = DOMAINS[domain]
        _run(labels, LONG_CHUNKS, ScriptedProvider())
        assert {label: _footnote_carries_fact(label) for label in labels} == dict.fromkeys(
            labels, True
        )

    def test_each_call_carries_part_of_the_source_within_the_window(self, domain: str) -> None:
        provider = ScriptedProvider()
        _run(DOMAINS[domain], LONG_CHUNKS, provider)
        chunk_counts = [len(CHUNK_MARKER.findall(p)) for p in provider.prompts]
        assert provider.prompts
        assert max(chunk_counts) < LONG_CHUNKS
        assert max(len(p) for p in provider.prompts) <= (NUM_CTX - OUT_TOKENS) * 4

    def test_a_section_the_group_call_omits_is_retried_with_its_chunks(self, domain: str) -> None:
        labels = DOMAINS[domain]
        _run(labels, LONG_CHUNKS, ScriptedProvider(omit_first={labels[2]}))
        assert _footnote_carries_fact(labels[2])

    def test_concepts_get_one_call_over_the_leading_chunks(self, domain: str) -> None:
        labels = DOMAINS[domain]
        provider = ScriptedProvider()
        _run(labels, LONG_CHUNKS, provider, concepts=True)
        concept_calls = [p for p in provider.prompts if CONCEPT_MARKER in p]
        assert len(concept_calls) == 1
        assert provider.prompts[0] == concept_calls[0]
        assert "[Chunk 1]" in concept_calls[0]
        assert _fact_sentence(labels[2]) not in concept_calls[0]
        concept_page = cfg.data_root / cfg.wiki_dir / WikiSubdir.CONCEPTS / "registry-practice.md"
        assert concept_page.exists()
        assert all(_footnote_carries_fact(label) for label in labels)

    def test_an_embedder_that_returns_too_few_vectors_writes_no_section(
        self, domain: str, wiki_env: MagicMock
    ) -> None:
        labels = DOMAINS[domain]
        wiki_env.embedder.embed_batch.side_effect = lambda texts, **kw: [
            _bow(t, cfg.embedding_dim) for t in texts[:-1]
        ]
        provider = ScriptedProvider()
        with pytest.raises(ValueError, match="shorter than"):
            _run(labels, LONG_CHUNKS, provider)
        assert provider.prompts == []
        assert [_page(label) for label in labels] == [None] * len(labels)

    def test_a_source_with_no_sections_keeps_one_call(self, domain: str) -> None:
        provider = ScriptedProvider()
        store = MagicMock()
        store.source_ids.return_value = {}
        generate_source_batch(
            SOURCE,
            [],
            _chunks(DOMAINS[domain], LONG_CHUNKS),
            provider,
            store,
            cfg,
            extract_concepts=True,
            written_concept_slugs={},
            subjects=SubjectLedger(MagicMock(), cfg, []),
        )
        assert len(provider.prompts) == 1
        assert len(CHUNK_MARKER.findall(provider.prompts[0])) < LONG_CHUNKS


@pytest.mark.parametrize("domain", sorted(DOMAINS))
class TestShortSource:
    def test_a_source_that_fits_is_one_call_with_every_chunk(
        self, domain: str, wiki_env: MagicMock
    ) -> None:
        provider = ScriptedProvider()
        _run(DOMAINS[domain][:3], SHORT_CHUNKS, provider)
        assert len(provider.prompts) == 1
        assert len(CHUNK_MARKER.findall(provider.prompts[0])) == SHORT_CHUNKS
        embedded_labels = [
            call for call in wiki_env.embedder.embed_batch.call_args_list if len(call.args[0]) == 3
        ]
        assert embedded_labels == []
