"""Each wiki call budgets its chunks against the prompt as it renders.

The window is sized so that exactly three chunks fit once the rendered prompt
(its per-call source list or entity list included) is charged. A call that
charges another text, or none, keeps a different number of chunks.
"""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lilbee.core.config import cfg
from lilbee.core.text import clean_label_for_display
from lilbee.data.store import SearchChunk
from lilbee.wiki import lazy as wiki_lazy
from lilbee.wiki.entity_extractor import ChunkRef, EntityKind, ExtractedEntity
from lilbee.wiki.lazy import generate_stub_page
from lilbee.providers.tokens import fallback_tokens
from lilbee.wiki.page import prompt_overhead_text
from lilbee.wiki.synthesis import generate_source_batch, generate_synthesis_page

pytestmark = pytest.mark.usefixtures("counting_provider")

_KEPT = 3
# "[Chunk N]:\n" + "abcde" + "\n\n" is 18 bytes: six tokens under the byte rule.
_BLOCK_TOKENS = 6
_CHUNK_TEXT = "abcde"
_CHUNKS = 6
_LONG_NAME = "n" * 200


@pytest.fixture(autouse=True)
def _isolated(wiki_isolated_env: Path):
    yield wiki_isolated_env


def _chunk(source: str, index: int) -> SearchChunk:
    return SearchChunk(
        source=source,
        content_type="text",
        chunk_type="raw",
        page_start=0,
        page_end=0,
        line_start=0,
        line_end=0,
        chunk=_CHUNK_TEXT,
        chunk_index=index,
        vector=[0.1] * cfg.embedding_dim,
    )


def _size_window_for(rendered_prompt: str) -> None:
    """Set the window so that the rendered prompt leaves room for exactly _KEPT chunks."""
    cfg.num_ctx = (
        fallback_tokens(prompt_overhead_text(cfg, rendered_prompt))
        + cfg.wiki_summary_max_tokens
        + _KEPT * _BLOCK_TOKENS
    )


def _chunks_in(prompt: str) -> int:
    return len(re.findall(r"\[Chunk \d+\]:\n", prompt))


def _failing_provider() -> MagicMock:
    provider = MagicMock()
    provider.chat.side_effect = RuntimeError("down")
    provider.get_capabilities.return_value = []
    return provider


@pytest.mark.parametrize("pad", [0, 1, 2])
def test_a_synthesis_page_charges_its_source_list(pad: int) -> None:
    names = [f"{_LONG_NAME}{pad}.md", "b.md"]
    source_list = "\n".join(f"- {name}" for name in sorted(names))
    rendered = cfg.wiki_synthesis_prompt.format(
        topic=clean_label_for_display("topic"), source_list=source_list, chunks_text=""
    )
    _size_window_for(rendered)
    chunks = {"a.md": [_chunk("a.md", i) for i in range(_CHUNKS)]}
    provider = _failing_provider()
    generate_synthesis_page("topic", names, chunks, provider, MagicMock(), cfg)
    sent = provider.chat.call_args.args[0][0]["content"]
    assert _chunks_in(sent) == _KEPT


@pytest.mark.parametrize("pad", [0, 1, 2])
def test_a_source_batch_charges_its_entity_list(pad: int) -> None:
    label = f"{_LONG_NAME}{pad}"
    entity = ExtractedEntity(
        slug="long",
        kind=EntityKind.ENTITY,
        label=label,
        type_hint="PERSON",
        chunk_refs=(ChunkRef(source="s.txt", chunk_index=0),),
    )
    rendered = cfg.wiki_entity_batch_prompt.format(
        source="s.txt",
        entity_list=clean_label_for_display(label),
        chunks_text="",
        concept_instruction="",
    )
    _size_window_for(rendered)
    provider = _failing_provider()
    generate_source_batch(
        source="s.txt",
        entities=[entity],
        chunks=[_chunk("s.txt", i) for i in range(_CHUNKS)],
        provider=provider,
        store=MagicMock(),
        config=cfg,
        extract_concepts=False,
        written_concept_slugs={},
    )
    sent = provider.chat.call_args.args[0][0]["content"]
    assert _chunks_in(sent) == _KEPT


@pytest.mark.parametrize("pad", [0, 1, 2])
def test_a_stub_page_charges_its_source_list(pad: int, monkeypatch: pytest.MonkeyPatch) -> None:
    name = f"{_LONG_NAME}{pad}.md"
    stub = MagicMock(label="Plan", subdir="concepts", slug="plan")
    rendered = cfg.wiki_entity_page_prompt.format(
        topic=clean_label_for_display("Plan"), source_list=f"- {name}", chunks_text=""
    )
    _size_window_for(rendered)
    sent: list[str] = []
    monkeypatch.setattr(wiki_lazy, "load_stub_index", lambda config: {})
    monkeypatch.setattr(wiki_lazy, "_resolve", lambda slug, stubs: stub)
    monkeypatch.setattr(
        wiki_lazy,
        "_chunks_for_stub",
        lambda s, store: ({name: [_chunk(name, i) for i in range(_CHUNKS)]}, 0),
    )
    monkeypatch.setattr(wiki_lazy, "hash_existing_sources", lambda names: {})
    monkeypatch.setattr(wiki_lazy, "generate_page", lambda **kwargs: sent.append(kwargs["prompt"]))
    generate_stub_page("plan", MagicMock())
    assert [_chunks_in(prompt) for prompt in sent] == [_KEPT]
