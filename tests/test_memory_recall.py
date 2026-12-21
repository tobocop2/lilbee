"""Tests for memory recall: the block formatter and searcher system-prompt injection."""

from unittest.mock import MagicMock

import numpy as np

from lilbee.core.config import cfg
from lilbee.core.tokens import PROSE_CHARS_PER_TOKEN, estimate_tokens
from lilbee.data.store import LOCAL_OWNER, MemoryKind, MemoryRow, MemorySource
from lilbee.retrieval.query import Searcher
from lilbee.retrieval.query.memory import (
    MEMORY_BLOCK_FOOTER,
    MEMORY_BLOCK_HEADER,
    format_memory_block,
    memory_to_chunk,
)


def _mem(text: str, kind: MemoryKind = MemoryKind.FACT) -> MemoryRow:
    return MemoryRow(
        id="i",
        owner=LOCAL_OWNER,
        shared=False,
        kind=kind,
        source=MemorySource.MANUAL,
        text=text,
        vector=[0.0],
        created_at="t",
        updated_at="t",
    )


def _searcher(store: MagicMock, embedder: MagicMock) -> Searcher:
    return Searcher(cfg, MagicMock(), store, embedder, MagicMock(), MagicMock())


def estimate_text_tokens(text: str) -> int:
    return estimate_tokens(text, PROSE_CHARS_PER_TOKEN)


class TestFormatMemoryBlock:
    def test_empty_when_nothing(self):
        assert format_memory_block([], [], 512) == ""

    def test_preferences_before_facts_with_framing(self):
        block = format_memory_block(
            [_mem("be terse", MemoryKind.PREFERENCE)], [_mem("uses rust")], 512
        )
        assert MEMORY_BLOCK_HEADER in block
        assert MEMORY_BLOCK_FOOTER in block
        assert block.index("be terse") < block.index("uses rust")

    def test_budget_drops_overflow_facts(self):
        prefs = [_mem("p" * 80, MemoryKind.PREFERENCE)]
        facts = [_mem("f" * 80)]
        # Budget fits exactly the framing + the preference line, so the fact overflows.
        budget = (
            estimate_text_tokens(MEMORY_BLOCK_HEADER)
            + estimate_text_tokens(MEMORY_BLOCK_FOOTER)
            + estimate_text_tokens("- " + "p" * 80)
        )
        block = format_memory_block(prefs, facts, budget)
        assert "p" * 80 in block
        assert "f" * 80 not in block

    def test_a_japanese_line_costs_its_utf8_bytes(self):
        line = "猫" * 40
        framing = estimate_text_tokens(MEMORY_BLOCK_HEADER) + estimate_text_tokens(
            MEMORY_BLOCK_FOOTER
        )
        line_cost = 120  # 40 characters of three bytes; the two ASCII characters round down
        assert line_cost == estimate_text_tokens("- " + line)
        assert line in format_memory_block([_mem(line)], [], framing + line_cost)
        assert format_memory_block([_mem(line)], [], framing + line_cost - 1) == ""

    def test_tiny_budget_returns_empty(self):
        assert format_memory_block([_mem("anything")], [], 1) == ""

    def test_rendered_block_stays_within_the_budget(self):
        """The footer is appended unconditionally, so it has to be budgeted:
        otherwise the rendered block overruns the budget it was given."""
        prefs = [_mem("p" * 80, MemoryKind.PREFERENCE)]
        budget = estimate_text_tokens(MEMORY_BLOCK_HEADER) + estimate_text_tokens("- " + "p" * 80)
        block = format_memory_block(prefs, [], budget)
        assert estimate_text_tokens(block) <= budget

    def test_one_oversized_preference_does_not_block_every_fact(self):
        """'Preferences claim the budget first; facts fill the remainder' --
        a single preference too large to fit must be skipped, not end the
        fill and strand every fact behind it."""
        prefs = [_mem("p" * 4000, MemoryKind.PREFERENCE)]
        facts = [_mem("uses rust")]
        budget = estimate_text_tokens(MEMORY_BLOCK_HEADER) + 200
        block = format_memory_block(prefs, facts, budget)
        assert "uses rust" in block


class TestSearcherMemoryBlock:
    def test_disabled_returns_empty_and_no_store_calls(self):
        cfg.memory_enabled = False
        store, embedder = MagicMock(), MagicMock()
        assert _searcher(store, embedder)._memory_block("q") == ""
        store.get_memories.assert_not_called()

    def test_preferences_injected_without_embedding(self):
        cfg.memory_enabled = True
        store = MagicMock()
        store.get_memories.return_value = [_mem("be terse", MemoryKind.PREFERENCE)]
        embedder = MagicMock()
        embedder.embedding_available.return_value = False
        block = _searcher(store, embedder)._memory_block("q")
        assert "be terse" in block
        embedder.embed_query.assert_not_called()
        store.search_memories.assert_not_called()

    def test_facts_recalled_when_embedding_available(self):
        cfg.memory_enabled = True
        cfg.memory_top_k = 5
        store = MagicMock()
        store.get_memories.return_value = []
        store.search_memories.return_value = [_mem("uses rust")]
        embedder = MagicMock()
        embedder.embedding_available.return_value = True
        embedder.embed_query.return_value = np.asarray([0.1, 0.2], dtype=np.float32)
        block = _searcher(store, embedder)._memory_block("q")
        assert "uses rust" in block
        embedder.embed_query.assert_called_once_with("q")

    def test_recall_scope_includes_agent_shared_memories(self):
        # The chat-answer memory block must use the human-recall predicate so a
        # memory an agent shared reaches the human's answers (not owner='local' only).
        from lilbee.data.store import human_recall_predicate

        cfg.memory_enabled = True
        cfg.memory_top_k = 5
        store = MagicMock()
        store.get_memories.return_value = []
        store.search_memories.return_value = []
        embedder = MagicMock()
        embedder.embedding_available.return_value = True
        embedder.embed_query.return_value = np.asarray([0.1, 0.2], dtype=np.float32)
        _searcher(store, embedder)._memory_block("q")
        assert store.get_memories.call_args.kwargs["owner_predicate"] == human_recall_predicate()
        assert store.search_memories.call_args.kwargs["owner_predicate"] == human_recall_predicate()

    def test_top_k_zero_skips_fact_recall(self):
        cfg.memory_enabled = True
        cfg.memory_top_k = 0
        store = MagicMock()
        store.get_memories.return_value = []
        embedder = MagicMock()
        embedder.embedding_available.return_value = True
        _searcher(store, embedder)._memory_block("q")
        store.search_memories.assert_not_called()
        embedder.embed_query.assert_not_called()


class TestSystemWithMemory:
    def test_appends_block_when_present(self):
        cfg.memory_enabled = True
        store = MagicMock()
        store.get_memories.return_value = [_mem("be terse", MemoryKind.PREFERENCE)]
        embedder = MagicMock()
        embedder.embedding_available.return_value = False
        result = _searcher(store, embedder)._system_with_memory("BASE", "q")
        assert result.startswith("BASE\n\n")
        assert "be terse" in result

    def test_returns_base_when_empty(self):
        cfg.memory_enabled = False
        result = _searcher(MagicMock(), MagicMock())._system_with_memory("BASE", "q")
        assert result == "BASE"


class TestMemoryToChunk:
    def test_projects_fact_onto_a_marked_row(self):
        memory = _mem("uses rust")
        memory.id = "m9"
        memory.vector = [0.1, 0.2]
        chunk = memory_to_chunk(memory)
        assert chunk.source == "memory:m9"
        assert chunk.content_type == "memory"
        assert chunk.chunk == "uses rust"
        assert chunk.memory_id == "m9"
        assert chunk.vector == [0.1, 0.2]
        assert (chunk.page_start, chunk.page_end, chunk.line_start, chunk.line_end) == (0, 0, 0, 0)
        assert chunk.chunk_index == 0


class TestMemorySources:
    def _recall_setup(self, facts):
        cfg.memory_enabled = True
        cfg.memory_top_k = 5
        store = MagicMock()
        store.search_memories.return_value = facts
        embedder = MagicMock()
        embedder.embedding_available.return_value = True
        embedder.embed_query.return_value = np.asarray([0.1, 0.2], dtype=np.float32)
        return store, embedder

    def test_lists_recalled_facts_as_marked_chunks(self):
        store, embedder = self._recall_setup([_mem("uses rust")])
        chunks = _searcher(store, embedder)._memory_sources("q")
        assert [c.source for c in chunks] == ["memory:i"]
        assert [c.memory_id for c in chunks] == ["i"]

    def test_empty_when_disabled(self):
        cfg.memory_enabled = False
        store, embedder = MagicMock(), MagicMock()
        assert _searcher(store, embedder)._memory_sources("q") == []
        store.search_memories.assert_not_called()

    def test_empty_when_budget_zero_skips_recall(self):
        cfg.memory_enabled = True
        cfg.memory_token_budget = 0
        store = MagicMock()
        embedder = MagicMock()
        assert _searcher(store, embedder)._memory_sources("q") == []
        store.search_memories.assert_not_called()
        embedder.embed_query.assert_not_called()
