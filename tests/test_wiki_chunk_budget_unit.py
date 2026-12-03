"""The wiki chunk budget charges the prompt and the chunks in the chat engine's one unit."""

from __future__ import annotations

import math

import pytest

from lilbee.core.config import cfg
from lilbee.data.store import SearchChunk
from lilbee.providers.tokens import fallback_tokens
from lilbee.wiki.page import _NO_THINK_DIRECTIVE, truncate_chunks_to_budget


def _chunk(text: str, index: int) -> SearchChunk:
    return SearchChunk(
        source="doc.md",
        content_type="text",
        chunk_type="raw",
        page_start=0,
        page_end=0,
        line_start=0,
        line_end=0,
        chunk=text,
        chunk_index=index,
        vector=[0.1] * cfg.embedding_dim,
    )


@pytest.mark.parametrize("ratio", [0.6, 1.6])
def test_the_prompt_overhead_is_charged_in_the_chunks_unit(counting_engine, ratio):
    """Chunks fill what the engine leaves beside the prompt: a fallback-priced overhead
    keeps too few at 0.6 and too many at 1.6."""
    cfg.num_ctx = 4096
    cfg.wiki_summary_max_tokens = 512
    prompt = "p" * 6000
    chunks = [_chunk("w" * 600, i) for i in range(30)]
    counting_engine.count_chat_text_tokens.side_effect = lambda text: math.ceil(
        fallback_tokens(text) * ratio
    )
    kept = len(truncate_chunks_to_budget(chunks, cfg, prompt))
    # The model receives the rendered prompt behind the no-think directive.
    overhead = prompt + _NO_THINK_DIRECTIVE
    blocks = [f"[Chunk {i + 1}]:\n{'w' * 600}\n\n" for i in range(30)]
    room = cfg.num_ctx - cfg.wiki_summary_max_tokens

    def fits(count: int, pad: int) -> bool:
        charged = [overhead, *blocks[:count]]
        return sum(math.ceil(fallback_tokens(t) * ratio) + pad for t in charged) <= room

    assert fits(kept, 0), "the kept chunks and the prompt overflow the engine's window"
    assert not fits(kept + 1, 1), "a chunk that fits beside the prompt was dropped"


@pytest.mark.parametrize(("left", "kept"), [(0, 4), (1, 1)])
def test_the_quarter_window_floor_applies_only_when_the_prompt_leaves_nothing(
    counting_engine, caplog, left, kept
):
    """A prompt that leaves no room falls back to a quarter of the window; one token is a budget."""
    cfg.num_ctx = 4096
    cfg.wiki_summary_max_tokens = 512
    room = cfg.num_ctx - cfg.wiki_summary_max_tokens
    # The overhead costs exactly room - left tokens at three bytes to the token.
    prompt = "p" * (3 * (room - left) - len(_NO_THINK_DIRECTIVE.encode()))
    chunks = [_chunk("w" * 600, i) for i in range(4)]
    counting_engine.count_chat_text_tokens.side_effect = fallback_tokens
    with caplog.at_level("WARNING", logger="lilbee.wiki.page"):
        assert len(truncate_chunks_to_budget(chunks, cfg, prompt)) == kept
    # Only a cut is worth a warning: all four kept logs nothing.
    assert ("Truncated chunks" in caplog.text) is (kept < len(chunks))
