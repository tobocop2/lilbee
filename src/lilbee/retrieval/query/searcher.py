"""RAG search pipeline -- embed, search, expand, rerank, generate."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Generator
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
from enum import StrEnum
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from lilbee.core.client_text import (
    UNEXPECTED_FAILURE_MESSAGE,
    TwoSided,
    for_client,
    full_text,
    joined,
    split_text,
)
from lilbee.core.config import Config
from lilbee.core.config.enums import ChatMode
from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.core.llm_json import json_reply_format
from lilbee.core.remedy import Step, remedy
from lilbee.core.structural import is_structural_chunk
from lilbee.core.tokens import BUDGET_CHARS_PER_TOKEN, PROSE_CHARS_PER_TOKEN, estimate_tokens
from lilbee.core.vectors import Vector
from lilbee.data.store import (
    INGEST_FAILURES,
    ChunkType,
    HeldOut,
    MemoryKind,
    MemoryRow,
    SearchChunk,
    SourceType,
    Store,
    answer_owner,
    cosine_sim,
    recall_predicate,
)
from lilbee.data.store.fusion import fuse_ranked_lists
from lilbee.data.store.types import SourceRecord
from lilbee.data.types import held_reason
from lilbee.modelhub.model_availability import embedder_step
from lilbee.providers.base import (
    CHAT_MESSAGE_OVERHEAD_TOKENS,
    LLMProvider,
    ProviderError,
    ProviderErrorKind,
    aux_options,
    prompt_token_budget,
)
from lilbee.providers.fleet import first_use
from lilbee.providers.truncation import truncation_scope
from lilbee.retrieval.embedder import Embedder
from lilbee.retrieval.query.compaction import (
    COMPACT_PROMPT,
    CompactionResult,
    merge_notes,
    plan_compaction,
    summary_cap,
    summary_word_budget,
)
from lilbee.retrieval.query.dedup import (
    _greedy_cover,
    _relevance_weight,
    diversify_sources,
    filter_results,
    order_by_fusion,
    prepare_results,
)
from lilbee.retrieval.query.expansion import (
    CONDENSE_HISTORY_TURNS,
    CONDENSE_MAX_TOKENS,
    CONDENSE_PROMPT,
    EXPANSION_MAX_TOKENS,
    EXPANSION_PROMPT,
    HYDE_MAX_TOKENS,
    SEARCH_SEED,
)
from lilbee.retrieval.query.formatting import (
    CONTEXT_TEMPLATE,
    AnswerSources,
    StreamingCitationFilter,
    build_context,
    cited_subset,
    strip_llm_citations,
)
from lilbee.retrieval.query.intent import (
    INTENT_CLASSIFY_DATE_MAX_TOKENS,
    INTENT_CLASSIFY_MAX_TOKENS,
    AggregateQuery,
    IntentKind,
    QueryIntent,
    RequestIntent,
    confirms,
    contains_reference,
    document_references,
    intent_prompt,
    matches_reference,
    matches_stored_title,
    matches_title,
    parse_llm_intent,
    total_sources_checks,
)
from lilbee.retrieval.query.memory import format_memory_block, memory_to_chunk
from lilbee.retrieval.query.neighbors import NeighborCache, expand_neighbors
from lilbee.retrieval.query.tokenize import _idf_weights, _tokenize
from lilbee.retrieval.reasoning import (
    RetrievalNotice,
    StreamToken,
    answer_text,
    stream_chat_tokens,
)
from lilbee.retrieval.rerank_failure import rerank_failure
from lilbee.runtime.cancellation import CancelSignal, TaskCancelledError
from lilbee.runtime.daemon_call import call_unless_stopped
from lilbee.runtime.temporal import document_instant, local_now

if TYPE_CHECKING:
    from datetime import datetime

    from lilbee.retrieval.concepts import ConceptGraph
    from lilbee.retrieval.reranker import Reranker

log = logging.getLogger(__name__)

# The threads that a stopped turn leaves behind while their request ends.
_QUERY_EMBED_THREAD = "lilbee-query-embed"
_RERANK_THREAD = "lilbee-rerank"

# BM25 probe needs at least this many hits to compare top vs. runner-up
# scores for the expansion-skip heuristic.
_MIN_BM25_PROBE_RESULTS = 2

# Substring candidates fetched per document reference before token-exact
# disambiguation picks the unique winner.
_KNOWN_ITEM_CANDIDATES = 50

# Content-based known-item resolution: BM25 hits probed for a reference, and
# the fraction of them one source must own to count as that document. A
# docket-style number lives in a document's text, not its filename, so
# filename matching alone can never resolve it; concentration keeps the
# fallback conservative, since a number cited across many filings spreads.
_KNOWN_ITEM_PROBE_K = 6
_KNOWN_ITEM_PROBE_MAJORITY = 0.75


# Structured-query mode names (the ``mode:`` prefix shortcut). Single source for
# both the prefix parser and the dispatch in ``_search_structured``. "term"/"vec"/
# "hyde" pick a retrieval strategy; "wiki"/"raw" are ChunkType scope shortcuts.
class QueryMode(StrEnum):
    """Structured-query prefixes: ``term:``, ``vec:``, ``hyde:``, ``wiki:``, ``raw:``."""

    TERM = "term"
    VEC = "vec"
    HYDE = "hyde"
    WIKI = ChunkType.WIKI.value
    RAW = ChunkType.RAW.value


# Leading list markers models prepend to expansion output despite the prompt:
# "1.", "2)", "-", "*", "•".
_LIST_MARKER_RE = re.compile(r"^\s*(?:\d+[.)]\s*|[-*•]\s+)")


def _strip_list_marker(line: str) -> str:
    """Drop a leading list marker from an expansion variant line."""
    return _LIST_MARKER_RE.sub("", line).strip()


# Half-saturation constant for BM25 confidence: a raw score of 5 reads as 0.5,
# 20 as 0.8, 45 as 0.9. A plain sigmoid saturated at ~0.99 for any raw score
# above 5, which made the top-vs-runner-up gap condition unsatisfiable exactly
# when BM25 was most certain, so the skip never fired.
_BM25_HALF_SATURATION = 5.0


def _bm25_confidence(score: float | None) -> float:
    """Squash a raw, unbounded BM25 score into (0, 1) without saturating.

    ``s / (s + k)`` keeps strong scores distinguishable (unlike a sigmoid,
    which flattens everything past ~5 to within 0.01 of 1.0). Absent or
    non-positive scores read as 0, so a missing FTS signal never trips the
    expansion skip.
    """
    if score is None or score <= 0.0:
        return 0.0
    return score / (score + _BM25_HALF_SATURATION)


# RAG mode answer when retrieval finds no usable sources: a grounded refusal
# instead of free-wheeling on the model's parametric knowledge. Users who want
# off-corpus answers can switch to chat mode.
GROUNDED_REFUSAL = "I couldn't find anything in the indexed documents that answers that."

# The step at the end of a cause; the answer names its own next step.
_LOG_STEP = re.compile(r" Check the server logs( for details)?\.?$")

# Ask/search answer when the library holds nothing yet. Distinct from the
# grounded refusal, which implies a search ran and came up empty: here there is
# nothing to search, so point the user at adding content. Shared across TUI,
# CLI, HTTP, and MCP, so the phrasing stays surface-neutral (no slash commands).
EMPTY_LIBRARY = "Your library is empty, so there's nothing to search yet. " + remedy(
    Step.ADD_DOCUMENTS, "Add documents to your library first, then ask again."
)


def _cause_for_client(cause: str) -> str:
    """The sentence for *cause* without a next step of its own; empty when it names no cause."""
    said = _LOG_STEP.sub("", str(cause)).rstrip(".")
    nothing = _LOG_STEP.sub("", UNEXPECTED_FAILURE_MESSAGE).rstrip(".")
    return "" if said == nothing else f" The error was: {said}."


def ingest_failed_message(held: int, cause: str | None = None, retried: int = 0) -> str:
    """The answer when *held* documents failed and *retried* hit the engine error *cause*."""
    count = held + retried
    noun = "document" if count == 1 else "documents"
    head = f"Nothing is indexed: {count} {noun} failed to ingest."
    status = remedy(Step.STATUS, "`lilbee status`")
    if cause is None:
        return f"{head} Run " + status + " to see why, then ask again."
    full = joined(" The error was: ", full_text(cause).rstrip("."), ".")
    said = split_text(full, _cause_for_client(cause))
    sync = remedy(Step.SYNC, "`lilbee sync`")
    retry = joined(head, said, " Run ", sync, " to try again.")
    return joined(retry, " Run ", status, " to see why the others failed.") if held else retry


# Ask/search needs an embedder to ground an answer. When none is loaded, refuse
# with an actionable message rather than hard-failing or silently answering
# ungrounded; chat mode stays available for an off-corpus reply.
SEARCH_NEEDS_EMBEDDER = (
    "Search needs an embedding model to ground answers in your documents. "
    "Add one, or switch to chat mode for an ungrounded reply."
)


def search_needs_embedder(ref: str) -> str:
    """The refusal of a search with no usable embedder; it names *ref* when one is set."""
    if not ref:
        return SEARCH_NEEDS_EMBEDDER
    return (
        f"Search needs its embedding model, and '{ref}' is not available. "
        + embedder_step(ref)
        + " You can also switch to chat mode for an ungrounded reply."
    )


# Association answers list at most this many groups before summarizing.
_ASSOCIATION_LINES = 15
# One retry after a provider context-overflow, refitting to this fraction of
# the budget. The estimator is a heuristic; overflow must degrade, not fail.
_OVERFLOW_RETRY_SCALE = 0.6
# Measurements of the assembled prompt with a scaled estimate before the fit
# falls back to a binary search over the kept count.
_MAX_SCALED_MEASUREMENTS = 3
# Share of the source budget a refit after an overflow leaves free. A fit packs
# to the brim, and the ratio is an average over the whole prompt, so a refit
# by the ratio alone can overflow again on a mixed list.
_REFIT_MARGIN = 0.05
# Approximate token cost of the Context/Question template wrapper.
_CONTEXT_TEMPLATE_TOKENS = 16
# Approximate per-source overhead: the "[i] " marker, the provenance header
# (source path plus page/line span), and the blank-line separator.
_PER_SOURCE_TOKENS = 24

_STATUS_COMMAND = remedy(Step.STATUS, "lilbee status")
_HYDE_REMEDY = (
    "Search again, or turn off the hyde setting. Check the chat model with " + _STATUS_COMMAND + "."
)
_EXPANSION_REMEDY = (
    "Search again, or set query_expansion_count to 0. Check the chat model with "
    + _STATUS_COMMAND
    + "."
)
_BOOST_REMEDY = (
    "Search again, or turn off the concept_graph setting. Run " + _STATUS_COMMAND + " to check it."
)
_CONCEPT_EXPANSION_REMEDY = (
    "Search again, or turn off the concept_graph setting. Check the embedding model with "
    + _STATUS_COMMAND
    + "."
)


class _DegradedStep(NamedTuple):
    """How a failed search step is logged and what the user is told."""

    label: str
    warning: HealthWarning


_DEGRADED_STEPS: dict[WarningCode, _DegradedStep] = {
    WarningCode.HYDE_BLEND_FAILED: _DegradedStep(
        "HyDE widening",
        HealthWarning(
            code=WarningCode.HYDE_BLEND_FAILED,
            message="HyDE search failed: results do not include its hypothetical-answer matches.",
            remedy=_HYDE_REMEDY,
        ),
    ),
    WarningCode.QUERY_EXPANSION_FAILED: _DegradedStep(
        "Query expansion",
        HealthWarning(
            code=WarningCode.QUERY_EXPANSION_FAILED,
            message="Query expansion failed: results do not include reworded queries.",
            remedy=_EXPANSION_REMEDY,
        ),
    ),
    WarningCode.CONCEPT_BOOST_FAILED: _DegradedStep(
        "Concept boost",
        HealthWarning(
            code=WarningCode.CONCEPT_BOOST_FAILED,
            message="Concept boost failed: results are not re-ranked by concept.",
            remedy=_BOOST_REMEDY,
        ),
    ),
    WarningCode.CONCEPT_EXPANSION_FAILED: _DegradedStep(
        "Concept query expansion",
        HealthWarning(
            code=WarningCode.CONCEPT_EXPANSION_FAILED,
            message="Concept expansion failed: results do not include related-concept queries.",
            remedy=_CONCEPT_EXPANSION_REMEDY,
        ),
    ),
}


class ChatMessage(TypedDict):
    """A single chat message with role and content."""

    role: str
    content: str


class AskResult(BaseModel):
    """Structured result from ask_raw: answer text, retrieved sources, and the cited subset.

    ``sources`` is the full retrieved/reranked set; ``cited_sources`` is the subset the
    answer actually referenced via [n] markers (empty when it cited nothing), so a JSON
    consumer can tell whether the answer was grounded without re-parsing the text.
    ``retrieval_query`` carries the follow-up rewrite retrieval ran on, or ``None``
    when the question as typed was searched.
    ``dropped_sources`` names the chunks the budget fit shed, so a caller can say
    what went in and what was trimmed.
    ``degraded`` names the search steps that failed (a widening step or the
    rerank), so a caller can say the search ran without them.

    """

    answer: TwoSided
    sources: list[SearchChunk]
    cited_sources: list[SearchChunk] = Field(default_factory=list)
    retrieval_query: str | None = None
    dropped_sources: list[SearchChunk] = Field(default_factory=list)
    degraded: list[HealthWarning] = Field(default_factory=list)


class StructuredQuery(NamedTuple):
    """A mode-prefixed query split from its mode (see ``QueryMode``)."""

    mode: QueryMode | None
    query: str


class RagContext(NamedTuple):
    """Grounded context for one turn: the chunks and the prompt built on them.

    ``base_results`` is the pre-widen selected set. An overflow retry refits from
    it, not from ``results`` (whose neighbor text is baked in and can no longer
    be shed), so a tighter fit drops expansion before it drops an original chunk.

    ``retrieval_query`` is the standalone rewrite retrieval ran on, set only when
    it replaced the question as typed.

    ``dropped`` names the chunks the budget fit shed, so a caller can say what
    went in and what was trimmed. ``None`` when no fit ran.

    ``degraded`` names the search steps (widening or rerank) that failed during retrieval.
    ``refused`` is set when retrieval found nothing to ground an answer on.
    """

    results: list[SearchChunk]
    messages: list[ChatMessage]
    base_results: list[SearchChunk] | None = None
    retrieval_query: str | None = None
    dropped: list[SearchChunk] | None = None
    degraded: tuple[HealthWarning, ...] = ()
    refused: bool = False


class _Assembly(NamedTuple):
    """One assembled prompt: the sources it sends, its messages and what it shed.

    ``fitted`` is the kept set before neighbor widening, so a search over the
    kept count can drop sources without carrying their neighbor text.
    """

    results: list[SearchChunk]
    messages: list[ChatMessage]
    dropped: list[SearchChunk]
    fitted: list[SearchChunk]


class _Measurement(NamedTuple):
    """The engine's token count of a prompt and its ratio to the character rule."""

    tokens: int
    ratio: float


def _scaled_cost(ratio: float) -> Callable[[str], int]:
    """The token estimate scaled by *ratio*, never below one token per three characters."""
    return lambda text: max(
        -(-len(text) // BUDGET_CHARS_PER_TOKEN), 1, math.ceil(estimate_tokens(text) * ratio)
    )


def _more_sources(kept: _Assembly | None, assembly: _Assembly) -> _Assembly:
    """Whichever of two measured fits keeps more sources; the earlier one on a tie."""
    if kept is None or len(assembly.fitted) > len(kept.fitted):
        return assembly
    return kept


def _rag_messages(
    system: str, question: str, history: list[ChatMessage] | None, results: list[SearchChunk]
) -> list[ChatMessage]:
    """The chat messages that send *results* as the context for *question*."""
    prompt = CONTEXT_TEMPLATE.format(context=build_context(results), question=question)
    messages: list[ChatMessage] = [{"role": "system", "content": system}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": prompt})
    return messages


class SearchReport(NamedTuple):
    """The rows of one search and the search steps that failed while finding them."""

    rows: list[SearchChunk]
    degraded: tuple[HealthWarning, ...] = ()


def _record_degraded(
    degraded: list[HealthWarning], label: str, warning: HealthWarning, exc: Exception
) -> None:
    """Log a failed search step with its cause and record its warning once for the user."""
    log.warning("%s disabled for this call: %s", label, exc)
    log.debug("%s exception", label, exc_info=True)
    if warning not in degraded:
        degraded.append(warning)


def _degrade(degraded: list[HealthWarning], code: WarningCode, exc: Exception) -> None:
    """Record a failed widening step: the step names its own warning."""
    step = _DEGRADED_STEPS[code]
    _record_degraded(degraded, step.label, step.warning, exc)


def _degrade_rerank(degraded: list[HealthWarning], exc: Exception) -> None:
    """Record a failed rerank: the warning names the kind of failure, never the error text."""
    _record_degraded(degraded, "Reranking", rerank_failure(exc), exc)


def _note_install_warnings(degraded: list[HealthWarning]) -> None:
    """Add the warnings an engine install raised during this call, once each."""
    degraded.extend(w for w in first_use.take_install_warnings() if w not in degraded)


class Searcher:
    """RAG search pipeline -- embed, search, expand, rerank, generate.
    All search and answer operations go through this class.
    Constructed with injected dependencies via the Services container.
    """

    def __init__(
        self,
        config: Config,
        provider: LLMProvider,
        store: Store,
        embedder: Embedder,
        reranker: Reranker,
        concepts: ConceptGraph,
    ) -> None:
        self._config = config
        self._provider = provider
        self._store = store
        self._embedder = embedder
        self._reranker = reranker
        self._concepts = concepts

    def _embed_query(self, text: str, cancel: CancelSignal | None = None) -> Vector:
        """Embed *text* for a search, once the index is known to answer cfg's embedder."""

        def embed() -> Vector:
            self._store.ensure_servable()
            return self._embedder.embed_query(text)

        return call_unless_stopped(embed, cancel, name=_QUERY_EMBED_THREAD)

    def _embed_text(self, text: str, cancel: CancelSignal | None) -> Vector:
        """The query vector of *text*; a set *cancel* leaves the embedding to end by itself."""
        return call_unless_stopped(
            lambda: self._embedder.embed_query(text), cancel, name=_QUERY_EMBED_THREAD
        )

    def _apply_temporal_filter(
        self, results: list[SearchChunk], question: str, intent: RequestIntent | None = None
    ) -> list[SearchChunk]:
        if not self._config.temporal_filtering:
            return results
        date_range = (intent or self.begin_intent(question)).get().date_range
        if date_range is None:
            return results
        source_dates = self._store.dates_of({r.source for r in results})
        filtered: list[SearchChunk] = []
        for r in results:
            instant = document_instant(*source_dates.get(r.source, ("", "")))
            if instant is None or date_range.contains(instant):
                filtered.append(r)
        return filtered if filtered else results

    def _drop_structural(self, results: list[SearchChunk]) -> list[SearchChunk]:
        """Drop structural chunks the lexical arms did not support."""
        if not self._config.filter_structural_chunks:
            return results
        return [
            r
            for i, r in enumerate(results)
            if r.bm25_score is not None or i == 0 or not is_structural_chunk(r.chunk, r.title)
        ]

    def _apply_guardrails(
        self,
        variants: list[tuple[str, Vector]],
        question_vec: Vector,
    ) -> list[tuple[str, Vector]]:
        """Drop expansion variants whose embedding drifts too far from the question."""
        if not self._config.expansion_guardrails:
            return variants
        threshold = self._config.expansion_similarity_threshold
        return [(text, vec) for text, vec in variants if cosine_sim(question_vec, vec) >= threshold]

    def _concept_query_expansion(
        self, question: str, degraded: list[HealthWarning]
    ) -> list[tuple[str, Vector]]:
        """Concept-graph ``(variant, vector)`` pairs; a failed graph skips them and is recorded."""
        if not self._config.concept_graph:
            return []
        try:
            if not self._concepts.get_graph():
                return []
            texts = list(self._concepts.expand_query(question))
            if not texts:
                return []
            return list(zip(texts, self._embedder.embed_query_batch(texts), strict=True))
        except Exception as exc:
            _degrade(degraded, WarningCode.CONCEPT_EXPANSION_FAILED, exc)
            return []

    def _repeatable_options(self, num_predict: int, **extra: Any) -> dict[str, Any]:
        """Options for an LLM step of a search, so a repeated search samples alike.

        A seed alone does not repeat a reply on a local engine: a cached prompt
        leaves the logits to the state of the slot that served it, and that state
        follows from the requests before it. So the step does not use the cache.
        """
        seed = self._config.seed
        return aux_options(
            num_predict, seed=SEARCH_SEED if seed is None else seed, cache_prompt=False, **extra
        )

    def _llm_expand(
        self, question: str, count: int, cancel: CancelSignal | None = None
    ) -> list[str]:
        """Call the LLM to produce ``count`` alternative phrasings.

        Reasoning is stripped before the line split: a reasoning chat model
        otherwise contributes its deliberation as "variants" that get embedded
        and searched. List numbering is stripped per line since models add it
        despite the prompt, and "1." pollutes the BM25 arm of every variant
        search.
        """
        prompt = EXPANSION_PROMPT.format(count=count, question=question)
        messages = [{"role": "user", "content": prompt}]
        response = self._provider.chat(
            messages,
            stream=False,
            options=self._repeatable_options(EXPANSION_MAX_TOKENS),
            internal=True,
            cancel=cancel,
        )
        text = response.text.strip()
        variants = [_strip_list_marker(line.strip()) for line in text.split("\n") if line.strip()]
        kept = [v for v in variants if v][:count]
        log.info("Query expansion produced %d variants", len(kept))
        return kept

    def _llm_query_variants(
        self,
        question: str,
        question_vec: Vector,
        degraded: list[HealthWarning],
        cancel: CancelSignal | None = None,
    ) -> list[tuple[str, Vector]]:
        """Guardrailed ``(variant, vector)`` pairs from the chat model; a failure is recorded."""
        count = self._config.query_expansion_count
        # Short queries skip LLM expansion: BM25/vector signal is already strong
        # and the LLM round-trip dominates latency on small local models.
        short_threshold = self._config.expansion_short_query_tokens
        if count <= 0 or (short_threshold > 0 and len(_tokenize(question)) <= short_threshold):
            return []
        try:
            texts = list(self._llm_expand(question, count, cancel))
            if not texts:
                return []
            vectors = call_unless_stopped(
                lambda: self._embedder.embed_query_batch(texts), cancel, name=_QUERY_EMBED_THREAD
            )
            pairs = list(zip(texts, vectors, strict=True))
            return self._apply_guardrails(pairs, question_vec)
        except TaskCancelledError:
            raise
        except Exception as exc:
            _degrade(degraded, WarningCode.QUERY_EXPANSION_FAILED, exc)
            return []

    def _should_skip_expansion(self, question: str, chunk_type: ChunkType | None = None) -> bool:
        if self._config.expansion_skip_threshold <= 0:
            return False
        # Probe the same pool the scoped search returns, else a confident hit in
        # the wrong sub-pool could skip expansion the scoped result actually needs.
        results = self._store.bm25_probe(
            question, top_k=_MIN_BM25_PROBE_RESULTS, chunk_type=chunk_type
        )
        if not results:
            return False
        top_raw = results[0].bm25_score or 0.0
        if _bm25_confidence(top_raw) < self._config.expansion_skip_threshold:
            return False
        if len(results) < _MIN_BM25_PROBE_RESULTS:
            return True
        # Relative gap in raw score space: any squash compresses the spread
        # between two strong scores toward zero, so a squashed-space gap test
        # can never fire exactly when the lexical arm is most certain.
        second_raw = results[1].bm25_score or 0.0
        relative_gap = (top_raw - second_raw) / top_raw if top_raw > 0 else 0.0
        skip = relative_gap >= self._config.expansion_skip_gap
        if skip:
            log.info(
                "Query expansion skipped: BM25 confident (raw %.1f, gap %.0f%%)",
                top_raw,
                relative_gap * 100,
            )
        return skip

    def _apply_concept_boost(
        self, results: list[SearchChunk], question: str, degraded: list[HealthWarning]
    ) -> list[SearchChunk]:
        """Re-rank by concept overlap; a failed graph keeps the rows and is recorded."""
        if not self._config.concept_graph or not results:
            return results
        try:
            if not self._concepts.get_graph():
                return results
            query_concepts = self._concepts.extract_concepts(question)
            if not query_concepts:
                return results
            boosted = self._concepts.boost_results(results, query_concepts)
            # boost_results returns copies with the canonical score raised, in
            # input order; re-sort so the boost actually re-ranks for callers
            # that consume search() order directly (CLI search, MCP search).
            return order_by_fusion(boosted)
        except Exception as exc:
            _degrade(degraded, WarningCode.CONCEPT_BOOST_FAILED, exc)
            return results

    def _hyde_search(
        self,
        question: str,
        top_k: int,
        chunk_type: ChunkType | None = None,
        cancel: CancelSignal | None = None,
    ) -> list[SearchChunk]:
        """Hypothetical Document Embedding search.
        Gao et al. 2022, "Precise Zero-Shot Dense Retrieval without
        Relevance Labels" -- generates a hypothetical answer passage,
        embeds it, and uses the embedding to search for real documents.

        The passage is deliberately embedded with ``embed_query`` (the query
        instruction), not the document prefix: it stands in for the user's
        query against the doc-prefixed index, staying in the same vector
        space as every other query this searcher issues. Changing that is a
        retrieval-quality experiment for the embedding bench, not a refactor.
        """
        response = self._provider.chat(
            [{"role": "user", "content": self._config.hyde_prompt.format(question=question)}],
            stream=False,
            options=self._repeatable_options(HYDE_MAX_TOKENS),
            internal=True,
            cancel=cancel,
        )
        # Reasoning models front-load deliberation; embedding it instead
        # of the passage would search for the model's thought process.
        text = response.text.strip()
        if not text:
            raise for_client(
                ProviderError(
                    f"The chat model {self._config.chat_model} returned no passage for the "
                    "hyde search. Pick another chat model or search without 'hyde:'."
                )
            )
        hyde_vec = self._embed_text(text, cancel)
        return self._store.search(hyde_vec, top_k=top_k, query_text=None, chunk_type=chunk_type)

    def _refuse_wiki_scope(self, chunk_type: ChunkType | None) -> bool:
        """Whether a wiki-scoped search must serve nothing because wiki is off.

        Turning the setting off deletes no rows, so the pages a library was
        wikified with are still there. Serving them would contradict the
        setting and widening to the whole pool would answer a question the
        caller did not ask, so the scope resolves to no results.
        """
        if chunk_type != ChunkType.WIKI or self._config.wiki:
            return False
        log.warning("wiki scope requested but the wiki is disabled; returning no results")
        return True

    def _retrieval_scope(self, chunk_type: ChunkType | None) -> ChunkType | None:
        """The chunk filter to apply, keeping wiki rows out while wiki is off.

        An unscoped search narrows to ``RAW``, which covers table chunks, so
        the only rows it drops are generated wiki pages.
        """
        if chunk_type is None and not self._config.wiki:
            return ChunkType.RAW
        return chunk_type

    def _parse_structured_query(self, question: str) -> StructuredQuery:
        stripped = question.strip()
        for mode in QueryMode:
            prefix = f"{mode.value}:"
            if stripped.lower().startswith(prefix):
                return StructuredQuery(mode, stripped[len(prefix) :].strip())
        return StructuredQuery(None, question)

    def _search_structured(
        self,
        mode: QueryMode,
        query: str,
        top_k: int,
        chunk_type: ChunkType | None = None,
        cancel: CancelSignal | None = None,
    ) -> list[SearchChunk]:
        # QueryMode.WIKI / QueryMode.RAW are a chunk-type scope shortcut, and an
        # explicit ``chunk_type`` arg beats the prefix. Resolving the scope up
        # front routes every mode through the same wiki-disabled guard, so
        # ``wiki:`` cannot bypass it.
        requested = chunk_type
        if requested is None and mode in (QueryMode.WIKI, QueryMode.RAW):
            requested = ChunkType(mode.value)
        if self._refuse_wiki_scope(requested):
            return []
        scope = self._retrieval_scope(requested)
        if mode is QueryMode.TERM:
            return self._store.bm25_probe(query, top_k=top_k, chunk_type=scope)
        if mode is QueryMode.VEC:
            query_vec = self._embed_query(query, cancel)
            return self._store.search(query_vec, top_k=top_k, query_text=None, chunk_type=scope)
        if mode is QueryMode.HYDE:
            call_unless_stopped(self._store.ensure_servable, cancel, name=_QUERY_EMBED_THREAD)
            return self._hyde_search(query, top_k, chunk_type=scope, cancel=cancel)
        query_vec = self._embed_query(query, cancel)
        return self._store.search(query_vec, top_k=top_k, query_text=query, chunk_type=scope)

    def select_context(
        self, results: list[SearchChunk], question: str, max_sources: int | None = None
    ) -> list[SearchChunk]:
        """Pick ``max_sources`` chunks.

        Results carrying ``rerank_score`` keep the cross-encoder order (top
        ``max_sources``); otherwise greedy IDF-weighted set cover.
        """
        if max_sources is None:
            max_sources = self._config.max_context_sources
        if len(results) <= max_sources:
            return results
        if any(r.rerank_score is not None for r in results):
            return results[:max_sources]

        question_terms = set(_tokenize(question))
        if not question_terms:
            return results[:max_sources]

        chunk_tokens = [set(_tokenize(r.chunk)) for r in results]
        term_weights = _idf_weights(question_terms, chunk_tokens)
        if not any(term_weights.values()):
            return results[:max_sources]

        weights = [_relevance_weight(r) for r in results]
        selected = _greedy_cover(chunk_tokens, question_terms, term_weights, max_sources, weights)
        selected.sort()
        return [results[i] for i in selected]

    def _append_unseen(
        self,
        found: list[SearchChunk],
        results: list[SearchChunk],
        seen: set[tuple[str, int]],
        weight: float | None = None,
    ) -> None:
        """Append the hits not in ``seen`` to ``results`` (in place), scores times ``weight``."""
        for r in found:
            key = (r.source, r.chunk_index)
            if key in seen:
                continue
            if weight is not None and r.score is not None:
                r = r.model_copy(update={"score": r.score * weight})
            results.append(r)
            seen.add(key)

    def _hyde_rows(
        self,
        question: str,
        top_k: int,
        chunk_type: ChunkType | None,
        degraded: list[HealthWarning],
        cancel: CancelSignal | None = None,
    ) -> list[SearchChunk]:
        """HyDE hits; a failed HyDE search yields none and is recorded."""
        try:
            return self._hyde_search(question, top_k, chunk_type=chunk_type, cancel=cancel)
        except TaskCancelledError:
            raise
        except Exception as exc:
            _degrade(degraded, WarningCode.HYDE_BLEND_FAILED, exc)
            return []

    def _submit_search(
        self,
        pool: ThreadPoolExecutor,
        variant: str,
        variant_vec: Vector,
        top_k: int,
        chunk_type: ChunkType | None,
    ) -> Future[list[SearchChunk]]:
        """Start one variant search on *pool*, in a copy of this thread's context."""
        return pool.submit(
            copy_context().run,
            self._store.search,
            variant_vec,
            top_k=top_k,
            query_text=variant,
            chunk_type=chunk_type,
        )

    def _start_variant_steps(
        self,
        pool: ThreadPoolExecutor,
        question: str,
        query_vec: Vector,
        cancel: CancelSignal | None = None,
    ) -> list[tuple[Future[list[tuple[str, Vector]]], list[HealthWarning]]]:
        """Start the chat-model and concept-graph variant steps, each with its own warnings."""
        llm_degraded: list[HealthWarning] = []
        concept_degraded: list[HealthWarning] = []
        llm = pool.submit(
            copy_context().run, self._llm_query_variants, question, query_vec, llm_degraded, cancel
        )
        concept = pool.submit(
            copy_context().run, self._concept_query_expansion, question, concept_degraded
        )
        return [(llm, llm_degraded), (concept, concept_degraded)]

    def _search_widened(
        self,
        direct_search: Callable[[], list[SearchChunk]],
        question: str,
        query_vec: Vector,
        top_k: int,
        chunk_type: ChunkType | None,
        degraded: list[HealthWarning],
        cancel: CancelSignal | None = None,
    ) -> list[SearchChunk]:
        """The direct hits plus the variant and HyDE hits, searching at the same time.

        The variant steps and HyDE start before the direct search ends, and each variant
        search starts when its step ends. Every task runs in a copy of this thread's
        context. Hits merge, and failed steps are recorded in ``degraded``, in the order
        of a serial run. An error, a Ctrl+C included, leaves at once: queued tasks are
        cancelled and a running call ends in the background.
        """
        hyde_degraded: list[HealthWarning] = []
        pool = ThreadPoolExecutor()
        try:
            hyde = None
            if self._config.hyde:
                hyde = pool.submit(
                    copy_context().run,
                    self._hyde_rows,
                    question,
                    top_k,
                    chunk_type,
                    hyde_degraded,
                    cancel,
                )
            steps = self._start_variant_steps(pool, question, query_vec, cancel)
            results = direct_search()
            seen = {(r.source, r.chunk_index) for r in results}
            searches = []
            for step, step_degraded in steps:
                variants = step.result()
                degraded.extend(step_degraded)
                searches += [
                    self._submit_search(pool, variant, vec, top_k, chunk_type)
                    for variant, vec in variants
                ]
            for search in searches:
                self._append_unseen(search.result(), results, seen)
            if hyde is not None:
                self._append_unseen(hyde.result(), results, seen, self._config.hyde_weight)
                degraded.extend(hyde_degraded)
            return results
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def search(
        self,
        question: str,
        top_k: int = 0,
        *,
        chunk_type: ChunkType | None = None,
    ) -> list[SearchChunk]:
        """The rows of ``search_report``."""
        return self.search_report(question, top_k, chunk_type=chunk_type).rows

    def search_report(
        self,
        question: str,
        top_k: int = 0,
        *,
        chunk_type: ChunkType | None = None,
        cancel: CancelSignal | None = None,
    ) -> SearchReport:
        """The search result every surface shows: at most ``top_k`` rows, and the failed steps.

        The relevance floor, the per-source cap and ``top_k`` apply last, after
        every step that adds rows. A query that names one document returns that
        document's head: the name is the relevance, and the per-source cap would
        cut the document the caller asked for. A set *cancel* ends the waits.
        """
        if top_k == 0:
            top_k = self._config.top_k
        with truncation_scope():
            intent = self.begin_intent(question, cancel)
            if self._config.intent_routing and self._parse_structured_query(question).mode is None:
                known_item = self._known_item_results(
                    question, intent, self._retrieval_scope(chunk_type)
                )
                if known_item:
                    return SearchReport(known_item[:top_k])
            degraded: list[HealthWarning] = []
            candidates = self._candidates(question, top_k, chunk_type, degraded, intent, cancel)
            _note_install_warnings(degraded)
            kept = filter_results(
                candidates, self._config.max_distance, self._config.min_relevance_score
            )
            rows = diversify_sources(kept, self._config.diversity_max_per_source)[:top_k]
            return SearchReport(rows, tuple(degraded))

    def _candidates(
        self,
        question: str,
        top_k: int,
        chunk_type: ChunkType | None,
        degraded: list[HealthWarning],
        intent: RequestIntent | None = None,
        cancel: CancelSignal | None = None,
    ) -> list[SearchChunk]:
        """Embed question and search with expansion, HyDE, and concept boost.
        Returns up to top_k*2 candidates for the caller to filter and cut.

        When *chunk_type* is set (``"raw"`` or ``"wiki"``), only chunks of
        that type are returned. An explicit ``chunk_type`` always wins
        over the ``wiki:``/``raw:`` prefix shortcut in *question* so the
        user-facing scope choice has the final say.

        While wiki generation is disabled, pages generated before it was
        turned off stay out of every result: an unscoped search narrows to
        document chunks, and a ``"wiki"`` scope returns nothing rather than
        widening to the pool the caller did not ask for.

        A ``mode:`` prefix (``term:``/``vec:``/``hyde:``/``wiki:``/``raw:``)
        forces a single explicit retrieval strategy and so skips expansion and
        concept boost, but the temporal date-range filter still applies -- it is
        a filter, not a re-ranking, and a dated query must be honored in any
        mode.
        """
        mode, clean_query = self._parse_structured_query(question)
        if mode is not None:
            structured = self._search_structured(
                mode, clean_query, top_k, chunk_type=chunk_type, cancel=cancel
            )
            return self._apply_temporal_filter(structured, question, intent)
        if self._refuse_wiki_scope(chunk_type):
            return []
        chunk_type = self._retrieval_scope(chunk_type)
        query_vec = self._embed_query(question, cancel)
        # Retrieve the reranker's candidate depth when one is loaded, else top_k.
        retrieve_k = (
            max(top_k, self._config.rerank_candidates) if self._config.reranker_model else top_k
        )
        direct_search = partial(
            self._store.search,
            query_vec,
            top_k=retrieve_k,
            query_text=question,
            chunk_type=chunk_type,
        )
        # Query expansion (variant + HyDE searches) is skipped for short/term
        # queries, but concept boost is a separate graph re-rank that should still
        # apply -- the early return used to drop it on the skip path.
        if self._should_skip_expansion(question, chunk_type):
            results = direct_search()
        else:
            results = self._search_widened(
                direct_search, question, query_vec, top_k, chunk_type, degraded, cancel
            )
        # Merged variant/HyDE hits arrive appended, not ranked; every consumer
        # of this method (bare search surfaces included) gets one global order
        # over the canonical score rather than insertion order.
        results = order_by_fusion(results)
        # Apply the date-range filter here so the bare search() path (e.g. /api/search)
        # honors a dated query, matching the chat/ask path.
        results = self._apply_temporal_filter(results, question, intent)
        # One relevance cutoff for every surface. The rule lives here (with
        # the lexical-support exemption) rather than per surface: the CLI,
        # HTTP, and MCP copies of a bare distance cutoff dropped both-arm
        # rows the fusion layer deliberately keeps past max_distance.
        results = filter_results(results, self._config.max_distance)
        # Runs before the concept boost so a boost cannot promote a
        # structural chunk into the rank-0 exemption.
        results = self._drop_structural(results)
        results = self._apply_concept_boost(results, question, degraded)
        results = order_by_fusion(results)
        # Rerank when a cross-encoder is loaded so every search surface (HTTP,
        # MCP, CLI, ask) gets reranked order, not just the ask/chat path. A
        # mode: prefix returned earlier and stays unreranked by design.
        if self._config.reranker_model:
            try:
                results = call_unless_stopped(
                    partial(self._reranker.rerank, question, results),
                    cancel,
                    name=_RERANK_THREAD,
                )
            except TaskCancelledError:
                raise
            except Exception as exc:
                _degrade_rerank(degraded, exc)
        return results[: top_k * 2]

    def _condense_question(
        self, question: str, history: list[ChatMessage], cancel: CancelSignal | None = None
    ) -> str:
        """Rewrite a follow-up into a standalone retrieval query.

        Retrieval sees only the query text; without this, "what about his
        brother?" is embedded and BM25-matched with its pronouns. The
        rewritten form drives retrieval only; the user's original wording
        still reaches the answering prompt. Falls back to the original
        question on any failure or empty rewrite.
        """
        recent = history[-CONDENSE_HISTORY_TURNS:]
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in recent)
        prompt = CONDENSE_PROMPT.format(history=transcript, question=question)
        try:
            response = self._provider.chat(
                [{"role": "user", "content": prompt}],
                stream=False,
                options=self._repeatable_options(CONDENSE_MAX_TOKENS),
                internal=True,
                cancel=cancel,
            )
            rewritten = response.text.strip().splitlines()
            first_line = rewritten[0].strip() if rewritten else ""
            if first_line:
                log.info("Condensed follow-up %r -> %r", question, first_line)
                return first_line
        except TaskCancelledError:
            raise
        except Exception:
            log.debug("History condensation failed; using the raw question", exc_info=True)
        return question

    def summarize_history(
        self,
        messages: list[ChatMessage],
        previous_summary: str = "",
        on_batch: Callable[[int, int], None] | None = None,
        cancel: CancelSignal | None = None,
    ) -> CompactionResult:
        """Condense turns being dropped from the prompt into carry-forward notes.

        Chat calls this when a conversation outgrows its token budget: without it
        the oldest turns are dropped outright and the model silently loses a
        conversation the user can still scroll. *previous_summary* is folded in
        so summaries compound instead of each one forgetting the last.

        Each batch is summarized ONCE, independently, and the notes are merged.
        Feeding each batch the running summary instead would re-summarize the
        summary once per batch: at a 2k window a long backlog is ~16 batches, so
        the earliest turns would be a summary of a summary sixteen deep, which a
        small model degrades into drift long before the budget runs out. Depth
        stays at one, plus one merge-compression when the notes outgrow the cap.

        Returns the notes and how many turns they cover; ``stranded`` counts turns
        dropped without notes, which the caller must surface rather than hide.
        ``on_batch`` hears ``(batch, total)`` before each model call, for progress UI.
        A set ``cancel`` raises ``TaskCancelledError``, so no turn is dropped.
        """
        ctx_target = self._config.chat_n_ctx_target
        plan = plan_compaction(messages, ctx_target=ctx_target)
        notes: list[str] = []
        condensed = 0
        stranded = plan.stranded
        for index, batch in enumerate(plan.batches):
            if on_batch is not None:
                on_batch(index + 1, len(plan.batches))
            note = self._summarize_batch(batch, cancel)
            if note:
                notes.append(note)
                condensed += len(batch)
            else:
                # Count what landed, not what was planned: these turns are gone
                # with nothing standing in for them.
                stranded += len(batch)
        merged = merge_notes(previous_summary, notes)
        cap = summary_cap(ctx_target)
        if estimate_tokens(merged, PROSE_CHARS_PER_TOKEN) > cap:
            merged = self._summarize_batch([{"role": "user", "content": merged}], cancel) or merged
        return CompactionResult(
            summary=merged or previous_summary, condensed=condensed, stranded=stranded
        )

    def _summarize_batch(self, batch: list[ChatMessage], cancel: CancelSignal | None = None) -> str:
        """Fold one batch of dropped turns into notes.

        Each batch is summarized on its own, with no carried-forward notes in
        the prompt: summarize_history merges the per-batch notes instead, which
        keeps summary depth at one rather than re-summarizing the summary once
        per batch.

        An overflowing batch splits in half and each half folds on its own:
        batch sizing is estimate-based, and the cost of an estimate miss here
        is stranded turns, not a slow call. Depth is log2 of the batch.

        Returns "" on any other failure, so the caller counts the batch as
        stranded rather than reporting turns it has no notes for.
        """
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in batch)
        prompt = COMPACT_PROMPT.format(
            words=summary_word_budget(self._config.chat_n_ctx_target),
            transcript=transcript,
        )
        try:
            response = self._provider.chat(
                [{"role": "user", "content": prompt}],
                stream=False,
                options=aux_options(
                    summary_cap(self._config.chat_n_ctx_target),
                    # Deterministic: the same conversation folds the same way.
                    temperature=0,
                ),
                internal=True,
                cancel=cancel,
            )
            summary = response.text.strip()
            if summary:
                return summary
            # A caller's own provider can return only reasoning with thinking off.
            reasoning = "\n\n".join(response.reasoning).strip()
            if reasoning:
                return reasoning
            log.warning("History compaction returned nothing for this batch")
        except ProviderError as exc:
            # A single message too big for the window cannot split; it falls
            # through to the warning below.
            if exc.kind is ProviderErrorKind.CONTEXT_OVERFLOW and len(batch) > 1:
                mid = len(batch) // 2
                first = self._summarize_batch(batch[:mid], cancel)
                second = self._summarize_batch(batch[mid:], cancel)
                merged = "\n".join(part for part in (first, second) if part.strip())
                if merged.strip():
                    return merged
            log.warning("History compaction failed for this batch", exc_info=True)
        except TaskCancelledError:
            raise
        except Exception:
            # warning, not debug: the user is told turns were dropped, so the
            # reason must be in the log by default.
            log.warning("History compaction failed for this batch", exc_info=True)
        return ""

    def _known_item_results(
        self, question: str, intent: RequestIntent, chunk_type: ChunkType | None = None
    ) -> list[SearchChunk]:
        """Resolve a document named in *question* to its own chunks.

        A question that names a document wants that document, not a ranking:
        similarity search retrieves neighbors of the question's wording,
        which for "summarize survey_214.pdf" is mostly noise. Resolution is
        conservative: only a reference matching exactly one source routes;
        anything ambiguous falls back to topical retrieval. Chunks come back
        in document order with full canonical confidence, since their
        relevance is established by the name match, not by similarity.

        ``chunk_type`` scopes the content probe that resolves a reference
        living in a document's text, so a scoped search cannot resolve
        through rows it excludes. A wiki scope never routes here at all:
        it asks for generated pages, not for a named document's own text.
        """
        if chunk_type == ChunkType.WIKI:
            return []
        for ref in document_references(question):
            filename = self._resolve_reference_filename(ref, chunk_type)
            chunks = self._document_chunks(filename)
            if chunks:
                log.info("Known-item route: %r resolved to %s", ref, filename)
                return chunks
        # No explicit reference: the intent call may name the document by its
        # human title ("summarize Frankenstein" against Frankenstein.txt),
        # which has no filename or quote cue.
        title = intent.get().title
        if title:
            filename = self._resolve_title_filename(title)
            chunks = self._document_chunks(filename)
            if chunks:
                log.info("Known-item title route: %r resolved to %s", title, filename)
                return chunks
        return []

    def _document_chunks(self, filename: str | None) -> list[SearchChunk]:
        """A resolved document's chunks in document order at full confidence,
        or empty for no resolution. Relevance is established by the name
        match, not similarity, hence the canonical 1.0."""
        if filename is None:
            return []
        chunks = self._store.get_chunks_by_source(filename, SourceType.DOCUMENT)
        chunks.sort(key=lambda c: c.chunk_index)
        return [c.model_copy(update={"score": 1.0}) for c in chunks]

    def _resolve_title_filename(self, title: str) -> str | None:
        """The one source whose stem or stored title *title* names, or ``None``.

        The title, and the title without its first word, pre-filter candidates
        by substring (over filename and stored title), then the token-exact
        comparison decides; only a unique winner routes, so shared titles fall
        back to topical retrieval.
        """
        words = title.split()
        searches = [title.strip(), *([" ".join(words[1:])] if len(words) > 1 else [])]
        candidates: dict[str, SourceRecord] = {}
        for search in searches:
            for source in self._store.get_sources(search=search, limit=_KNOWN_ITEM_CANDIDATES):
                candidates.setdefault(str(source["filename"]), source)
        matches = [
            s
            for s in candidates.values()
            if matches_title(title, s["filename"]) or matches_stored_title(title, s.get("title"))
        ]
        if len(matches) == 1:
            return str(matches[0]["filename"])
        return None

    def _resolve_reference_filename(
        self, ref: str, chunk_type: ChunkType | None = None
    ) -> str | None:
        """The one source *ref* names, or ``None`` when nothing resolves uniquely.

        Filename resolution first: substring search over-matches (a bare
        "482" hits every zero-padded id containing it), so token-exact
        matching disambiguates and only a unique winner routes. A unique
        candidate still routes when it carries the reference as whole tokens
        (quoted titles never token-match hyphenated filenames), which is what
        rejects "12" inside "notes-2012" and "we" inside "DSO Web Hosting".

        When no filename knows the reference, it may be a docket-style number
        living in the document's own text; a BM25 probe resolves it when the
        hits concentrate in a single source.
        """
        candidates = self._store.get_sources(search=ref, limit=_KNOWN_ITEM_CANDIDATES)
        matches = [s for s in candidates if matches_reference(ref, s["filename"])]
        if len(matches) == 1:
            return str(matches[0]["filename"])
        if not matches and len(candidates) == 1:
            unique = str(candidates[0]["filename"])
            if contains_reference(ref, unique):
                return unique
        if matches:
            return None  # several sources genuinely carry the reference
        return self._resolve_reference_by_content(ref, chunk_type)

    def _resolve_reference_by_content(
        self, ref: str, chunk_type: ChunkType | None = None
    ) -> str | None:
        """Resolve *ref* to the single source whose text owns it, if any."""
        hits = self._store.bm25_probe(ref, top_k=_KNOWN_ITEM_PROBE_K, chunk_type=chunk_type)
        if len(hits) < _KNOWN_ITEM_PROBE_K:
            return None
        counts: dict[str, int] = {}
        for hit in hits:
            counts[hit.source] = counts.get(hit.source, 0) + 1
        top_source, owned = max(counts.items(), key=lambda kv: kv[1])
        if owned / len(hits) >= _KNOWN_ITEM_PROBE_MAJORITY:
            return top_source
        return None

    def _search_typed_arm(
        self,
        question: str,
        top_k: int,
        chunk_type: ChunkType | None,
        intent: RequestIntent | None = None,
        cancel: CancelSignal | None = None,
    ) -> list[SearchChunk]:
        """Direct retrieval for the typed question.

        Applies the temporal and structural filters; skips expansion,
        intent routing, concept boost, and rerank.
        """
        mode, clean_query = self._parse_structured_query(question)
        if mode is not None:
            typed = self._search_structured(
                mode, clean_query, top_k, chunk_type=chunk_type, cancel=cancel
            )
            return self._apply_temporal_filter(typed, question, intent)
        if self._refuse_wiki_scope(chunk_type):
            return []
        typed = self._store.search(
            self._embed_query(question, cancel),
            top_k=top_k,
            query_text=question,
            chunk_type=self._retrieval_scope(chunk_type),
        )
        return self._drop_structural(self._apply_temporal_filter(typed, question, intent))

    def build_rag_context(
        self,
        question: str,
        top_k: int = 0,
        history: list[ChatMessage] | None = None,
        *,
        chunk_type: ChunkType | None = None,
        intent: RequestIntent | None = None,
        cancel: CancelSignal | None = None,
    ) -> RagContext:
        """Build RAG context from search results; a context with no messages is a refusal.

        ``intent`` is the classification the route already asked for in this
        request; without it the context build classifies once for itself.

        ``chunk_type`` restricts the pool to ``"raw"`` (which covers table
        chunks too) or ``"wiki"`` rows; ``None`` (default) searches the
        mixed pool, or document chunks alone while the wiki is disabled.

        A set ``cancel`` ends the build with ``TaskCancelledError``.
        """
        intent = intent or self.begin_intent(question, cancel)
        retrieval_query = question
        if history and self._config.history_rewrite:
            retrieval_query = self._condense_question(question, history, cancel)
        rewrite = retrieval_query if retrieval_query != question else None
        # Resolve a wiki:/raw: scope prefix the way search() does, so the scope
        # it names reaches the known-item route and the wiki-disabled guard. Left
        # in the query, the prefix sits in front of a document name and
        # document_references resolves that name from the opposite pool; the
        # search() call below re-parses the prefix for strategy routing.
        mode, clean_query = self._parse_structured_query(retrieval_query)
        requested = chunk_type
        if requested is None and mode in (QueryMode.WIKI, QueryMode.RAW):
            requested = ChunkType(mode.value)
        scope = self._retrieval_scope(requested)
        # A follow-up the condense step rewrote names its document in the rewrite
        # ("and who wrote it?" becomes "who wrote The Prince?"), so the title is
        # read from the rewrite's own classification, not the follow-up's.
        titled = self.begin_intent(clean_query, cancel) if rewrite is not None else intent
        known_item = (
            self._known_item_results(clean_query, titled, scope)
            if self._config.intent_routing
            else []
        )
        degraded: list[HealthWarning] = []
        if known_item:
            # The named document IS the context; ranking and reranking would
            # only reorder or drop parts of it. The budget fit below still
            # trims to the context window, keeping the document's head.
            results = known_item
        else:
            # _candidates() reranks internally, so the ask path does not rerank
            # again. It still requests the reranker's candidate depth so context
            # assembly (prepare_results, select_context) works from a deep
            # reranked pool rather than only top_k*2.
            retrieve_k = top_k or self._config.top_k
            if self._config.reranker_model:
                retrieve_k = max(retrieve_k, self._config.rerank_candidates)
            results = self._candidates(
                retrieval_query, retrieve_k, chunk_type, degraded, intent, cancel
            )
            _note_install_warnings(degraded)
            if rewrite is not None:
                typed_results = self._search_typed_arm(
                    question, retrieve_k, chunk_type, intent, cancel
                )
                results = fuse_ranked_lists([results, typed_results])
            results = filter_results(
                results, self._config.max_distance, self._config.min_relevance_score
            )
            if not results:
                # No relevant documents, but the user's stored memories may
                # still ground the turn ("what's my name?"): facts recalled
                # for this question answer via the memory-injected direct
                # prompt instead of a refusal. Facts only -- always-injected
                # preferences say nothing about answerability.
                memory_chunks = self._memory_sources(question, cancel)
                if memory_chunks:
                    return RagContext(
                        memory_chunks,
                        self.direct_messages(question, history, cancel),
                        retrieval_query=rewrite,
                        degraded=tuple(degraded),
                    )
                return RagContext([], [], degraded=tuple(degraded), refused=True)
            results = prepare_results(results, self._config.diversity_max_per_source)
            # Temporal filtering already ran inside search(); no need to repeat it here.
            results = self.select_context(results, retrieval_query)
        context = self._finalize_context(
            results, question, history, retrieval_query=rewrite, cancel=cancel
        )
        return context._replace(degraded=tuple(degraded))

    def _finalize_context(
        self,
        results: list[SearchChunk],
        question: str,
        history: list[ChatMessage] | None,
        scale: float = 1.0,
        *,
        retrieval_query: str | None = None,
        cancel: CancelSignal | None = None,
    ) -> RagContext:
        """Fit *results* to the context budget and assemble the prompt.

        Split from build_rag_context so an overflow retry can refit the same
        retrieved set tighter without re-running retrieval or condensation.
        Recalled memory facts join the returned sources after the fit, so they
        are visible without consuming the document budget or the prompt context.
        """
        system = self._system_with_memory(self._config.rag_system_prompt, question, cancel)
        fitted = self._fit_measured(results, system, question, history, scale, cancel)
        return RagContext(
            [*fitted.results, *self._memory_sources(question, cancel)],
            fitted.messages,
            list(results),
            retrieval_query,
            fitted.dropped,
        )

    def _fit_measured(
        self,
        results: list[SearchChunk],
        system: str,
        question: str,
        history: list[ChatMessage] | None,
        scale: float,
        cancel: CancelSignal | None = None,
    ) -> _Assembly:
        """Fit *results* by estimate, then measure the assembled prompt and refit by the count.

        Each measurement is one tokenize request for the prompt as it is sent, so
        its cost is bounded by the window, not by the candidate count. An
        overflow scales the estimate by the measured ratio, keeps
        _REFIT_MARGIN of the source budget free, and fits again. A fit whose
        measured ratio is below both the current ratio and 1 fits again at that
        ratio, and the measured fit with the most sources is sent. After
        _MAX_SCALED_MEASUREMENTS measurements, or when a refit repeats a prompt
        already measured, the best measured fit is sent, else a binary
        search over the kept count finds the most sources that a measurement
        says fit. A failed measurement sends the best measured fit, else the
        assembly, which the estimate bounds.
        """
        target = prompt_token_budget(self._chat_window())
        ratio, fill = 1.0, scale
        best: _Assembly | None = None
        measured_prompts: list[list[ChatMessage]] = []
        # Each refit widens the same passages again; the rows and seams stay the same.
        neighbors = NeighborCache()
        for _ in range(_MAX_SCALED_MEASUREMENTS):
            assembly = self._assemble_by_estimate(
                results, system, question, history, fill, ratio, neighbors=neighbors
            )
            if assembly.messages in measured_prompts:
                break
            measured_prompts.append(assembly.messages)
            measured = self._measure(assembly.messages, cancel)
            if measured is None:
                return best or assembly
            if measured.tokens > target:
                ratio, fill = max(ratio, measured.ratio), scale * (1 - _REFIT_MARGIN)
                continue
            best = _more_sources(best, assembly)
            if measured.ratio >= min(ratio, 1.0):
                return best
            ratio = measured.ratio
        return best or self._search_kept_count(assembly, system, question, history, target, cancel)

    def _assemble_by_estimate(
        self,
        results: list[SearchChunk],
        system: str,
        question: str,
        history: list[ChatMessage] | None,
        scale: float,
        ratio: float,
        *,
        neighbors: NeighborCache,
    ) -> _Assembly:
        """Fit and widen *results* with the character rule scaled by *ratio*."""
        cost = _scaled_cost(ratio)
        budget = self._context_budget(system, question, history, scale, cost)
        kept, used, dropped = self._fit_to_budget(results, budget, cost)
        widened = self._widen_with_neighbors(kept, max(0, budget - used), cost, neighbors)
        messages = _rag_messages(system, question, history, widened)
        return _Assembly(widened, messages, dropped, kept)

    def _search_kept_count(
        self,
        overflowed: _Assembly,
        system: str,
        question: str,
        history: list[ChatMessage] | None,
        target: int,
        cancel: CancelSignal | None = None,
    ) -> _Assembly:
        """The longest rank-order prefix of the fitted sources that a measurement fits.

        A prefix carries no neighbor text, so the search sheds expansion before
        it drops a source. The top source always stays, as in the estimate fit.
        """

        def prefix(count: int) -> _Assembly:
            kept = overflowed.fitted[:count]
            dropped = [*overflowed.dropped, *overflowed.fitted[count:]]
            return _Assembly(kept, _rag_messages(system, question, history, kept), dropped, kept)

        best: _Assembly | None = None
        # Without neighbor text, the whole fitted set is the assembly that overflowed.
        widened = overflowed.results != overflowed.fitted
        low, high = 1, len(overflowed.fitted) - (not widened)
        while low <= high:
            middle = (low + high) // 2
            probe = prefix(middle)
            measured = self._measure(probe.messages, cancel)
            if measured is None:
                return best or probe
            if measured.tokens <= target:
                best, low = probe, middle + 1
            else:
                high = middle - 1
        if best is None:
            log.warning("The top source alone overflows the context window; it is sent anyway.")
            return prefix(1)
        return best

    def _measure(
        self, messages: list[ChatMessage], cancel: CancelSignal | None = None
    ) -> _Measurement | None:
        """The chat engine's token count of *messages*, or None to keep the estimate.

        One request for the joined contents, plus the per-message overhead that
        the budget charges.
        """
        joined = "\n".join(m["content"] for m in messages)
        try:
            tokens = self._provider.count_chat_text_tokens(joined, cancel)
        except ProviderError:
            log.debug("Chat engine tokenize failed; budgeting with the character rule.")
            return None
        if not tokens:
            return None
        overhead = CHAT_MESSAGE_OVERHEAD_TOKENS * len(messages)
        return _Measurement(tokens + overhead, tokens / estimate_tokens(joined))

    def _chat_window(self) -> int:
        """The chat window the prompt must fit: the served one when it is smaller."""
        configured = self._config.num_ctx or self._config.chat_n_ctx_target
        served = self._provider.served_chat_ctx()
        return min(configured, served) if served else configured

    def _context_budget(
        self,
        system: str,
        question: str,
        history: list[ChatMessage] | None,
        scale: float = 1.0,
        cost: Callable[[str], int] = estimate_tokens,
    ) -> int:
        """Token budget left for source passages after the fixed prompt parts.

        The ceiling is the engine's ACTUAL per-slot window when known: the
        configured value is a target the dynamic picker aims for, and the
        server can come up smaller (the fleet divides context across slots).
        Budgeting against the target let a routed whole document overflow
        the real window and hard-fail the request with an HTTP 400.
        """
        # Fit inside what the provider will actually accept: prompt_token_budget
        # already removes the generation reserve and the engine's margin, so the
        # sources get what is left after the rest of the prompt. The per-message
        # overhead is what the provider's windowing charges per message.
        non_source = (
            cost(system)
            + cost(question)
            + sum(cost(m["content"]) for m in history or [])
            + _CONTEXT_TEMPLATE_TOKENS
            + CHAT_MESSAGE_OVERHEAD_TOKENS * (len(history or []) + 2)
        )
        return int((prompt_token_budget(self._chat_window()) - non_source) * scale)

    def _fit_to_budget(
        self,
        results: list[SearchChunk],
        budget: int,
        cost: Callable[[str], int] = estimate_tokens,
    ) -> tuple[list[SearchChunk], int, list[SearchChunk]]:
        """Fit *results* into *budget*: kept sources, tokens spent, dropped sources.

        ``max_context_sources`` caps by count; this caps by tokens so a
        retrieval-heavy query degrades gracefully instead of erroring with
        CONTEXT_OVERFLOW. The top-ranked source is always kept. A chunk that
        does not fit is skipped rather than terminal, so later smaller chunks
        still fill the remaining budget in rank order.

        Returning the spent total lets the caller derive the leftover for
        neighbor expansion instead of re-deriving the same per-chunk cost, so
        the two stages cannot drift apart on the accounting.
        """
        kept: list[SearchChunk] = []
        dropped: list[SearchChunk] = []
        used = 0
        for r in results:
            spend = cost(r.chunk) + _PER_SOURCE_TOKENS
            if kept and used + spend > budget:
                dropped.append(r)
                continue
            kept.append(r)
            used += spend
        if dropped:
            log.info(
                "Kept %d of %d sources to fit the model context window.",
                len(kept),
                len(results),
            )
        return kept, used, dropped

    def _widen_with_neighbors(
        self,
        results: list[SearchChunk],
        leftover: int,
        cost: Callable[[str], int] = estimate_tokens,
        neighbors: NeighborCache | None = None,
    ) -> list[SearchChunk]:
        """Widen each fitted passage with adjacent same-source chunks.

        Spends only *leftover*, the budget the fit did not use, so a tight
        window sheds expansion first and never drops an original chunk for a
        neighbor. Widening keeps each passage's citation number and identity;
        its text and page/line span do change, so the sources block shows the
        widened range.
        """
        radius = self._config.neighbor_expansion
        if radius <= 0 or leftover <= 0:
            return results
        # With the structural filter on, expansion must not re-import the TOC
        # and cover text the filter dropped from the results.
        exclude = is_structural_chunk if self._config.filter_structural_chunks else None
        return expand_neighbors(
            results, self._store, radius, leftover, cost, exclude=exclude, cache=neighbors
        )

    def _system_with_memory(
        self, base_prompt: str, question: str, cancel: CancelSignal | None = None
    ) -> str:
        """Append the memory block of the answer's owner to *base_prompt*."""
        block = self._memory_block(question, cancel)
        return f"{base_prompt}\n\n{block}" if block else base_prompt

    def _memory_block(self, question: str, cancel: CancelSignal | None = None) -> str:
        """Recall the preferences and relevant facts of the answer's owner as a system block.

        Preferences are always included; facts are recalled by similarity. Empty
        when memory is disabled or nothing matches. The owner is the person, or the
        agent that an ``answering_for`` caller names.
        """
        if not self._config.memory_enabled:
            return ""
        preferences = self._store.get_memories(
            owner_predicate=recall_predicate(answer_owner()),
            kind=MemoryKind.PREFERENCE,
        )
        facts = self._memory_facts(question, cancel)
        return format_memory_block(preferences, facts, self._config.memory_token_budget)

    def _memory_facts(self, question: str, cancel: CancelSignal | None = None) -> list[MemoryRow]:
        """Similarity-recalled facts for *question*, or empty.

        A non-empty result means memory can ground this turn on its own:
        facts are distance-gated against the question, unlike preferences,
        which are always injected and say nothing about answerability.
        """
        if not self._config.memory_enabled:
            return []
        if self._config.memory_top_k <= 0 or not self._embedder.embedding_available():
            return []
        vector = self._embed_query(question, cancel)
        return self._store.search_memories(
            vector,
            owner_predicate=recall_predicate(answer_owner()),
            top_k=self._config.memory_top_k,
            max_distance=self._config.memory_max_distance,
        )

    def _memory_sources(
        self, question: str, cancel: CancelSignal | None = None
    ) -> list[SearchChunk]:
        """Recalled facts for *question* as marked source rows, or empty."""
        if self._config.memory_token_budget <= 0:
            return []
        return [memory_to_chunk(memory) for memory in self._memory_facts(question, cancel)]

    def _answer_aggregate(self, aggregate: AggregateQuery) -> str | None:
        """Answer a count-shaped question with an exact full-corpus scan.

        Top-k retrieval sees a handful of chunks out of the whole corpus, so
        it structurally cannot count; the faithful-but-useless outcome is a
        model hedging that "the context does not provide precise counts".
        Counting is a scan, and a scan needs no language model: the numbers
        below are exact, not generated. ``None`` means the question counts
        something the library holds no records of, so it is searched.
        """
        if aggregate.kind is IntentKind.TOTAL_SOURCES:
            sources = self._store.count_sources()
            chunks = self._store.count_chunks()
            return f"The index holds {sources} documents split into {chunks} searchable passages."
        if aggregate.kind is IntentKind.TERM_MENTIONS:
            chunk_hits, source_hits = self._store.count_term_mentions(aggregate.term)
            return (
                f"Exact scan of the whole index: {source_hits} documents mention "
                f"{aggregate.term!r}, across {chunk_hits} passages. This counts literal "
                f"mentions of the phrase, not paraphrases."
            )
        if aggregate.kind in (IntentKind.DISTINCT_TYPE, IntentKind.TYPE_ASSOCIATION):
            typed = self._answer_typed_aggregate(aggregate)
            if typed is not None:
                return typed
        return self._decline_aggregate(aggregate)

    def _decline_aggregate(self, aggregate: AggregateQuery) -> str | None:
        """The refusal naming the countable types, or ``None`` when no such type is held."""
        from lilbee.retrieval.entities import load_schema

        schema = load_schema(self._store)
        if schema is None or schema.type_named(aggregate.noun) is None:
            return None
        countable = ", ".join(sorted(t.name.replace("_", " ") for t in schema.types))
        return (
            "That count isn't answerable from the extracted records. Countable "
            f"entity types in this index: {countable}. I can also count documents "
            "or passages that mention a specific term."
        )

    def _answer_typed_aggregate(self, aggregate: AggregateQuery) -> str | None:
        """Exact answers over extracted entities, or None when the question's
        nouns don't resolve against the extraction schema."""
        from lilbee.retrieval.entities import load_schema

        schema = load_schema(self._store)
        counted = schema.type_named(aggregate.noun) if schema else None
        if schema is None or counted is None:
            return None
        if aggregate.kind is IntentKind.DISTINCT_TYPE:
            return self._answer_distinct_count(counted.name)
        grouped = schema.type_named(aggregate.group_noun)
        if grouped is None:
            return None
        return self._answer_association_count(counted.name, grouped.name)

    def _answer_distinct_count(self, type_name: str) -> str:
        pretty = type_name.replace("_", " ")
        mentions, distinct = self._store.entity_value_counts(type_name)
        if mentions == 0:
            return (
                f"No {pretty} entities are extracted yet; "
                "run a sync with entity extraction enabled first."
            )
        return (
            f"Exact scan of the extracted records: {distinct} distinct "
            f"{pretty} values, across {mentions} mentions."
        )

    def _answer_association_count(self, counted: str, grouped: str) -> str:
        counted_pretty = counted.replace("_", " ")
        grouped_pretty = grouped.replace("_", " ")
        counts = self._store.entity_association_counts(counted, grouped_by=grouped)
        if not counts:
            return (
                f"No co-occurring {counted_pretty} and {grouped_pretty} entities are "
                "extracted yet; run a sync with entity extraction enabled first."
            )
        shown = list(counts.items())[:_ASSOCIATION_LINES]
        lines = "\n".join(f"  {value}: {n}" for value, n in shown)
        more = len(counts) - len(shown)
        suffix = f"\n  ... and {more} more" if more > 0 else ""
        return (
            f"Exact counts from the extracted records ({counted_pretty} "
            f"per {grouped_pretty}, by shared passage):\n{lines}{suffix}"
        )

    def route_direct_answer(self, question: str, intent: RequestIntent | None = None) -> str | None:
        """The exact-scan answer for a count-shaped question, else ``None``.

        Every retrieval entry point must consult this before building RAG
        context: ask_raw/ask_stream do (covering CLI and TUI), and the HTTP
        handlers call it themselves because they assemble their own prompts
        from build_rag_context. An entry point that skips it hedges at the
        count questions every other surface answers exactly.
        """
        if not self._config.intent_routing:
            return None
        aggregate = (intent or self.begin_intent(question)).get().aggregate
        if aggregate is None:
            return None
        answer = self._answer_aggregate(aggregate)
        if answer is not None:
            log.info("Aggregate route: %s for %r", aggregate.kind.value, question)
        return answer

    def begin_intent(self, question: str, cancel: CancelSignal | None = None) -> RequestIntent:
        """A classification of *question* for one request; it asks when first used."""
        return RequestIntent(lambda: self._intent(question, cancel))

    def _intent(self, question: str, cancel: CancelSignal | None = None) -> QueryIntent:
        """A fresh classification of *question*; it asks for dates when the filter is on."""
        now = local_now() if self._config.temporal_filtering else None
        return self._classify_intent(question, now, cancel)

    def _classify_intent(
        self, question: str, now: datetime | None, cancel: CancelSignal | None = None
    ) -> QueryIntent:
        """One short classification call, mapped conservatively to a route and a date range.

        Any provider failure or malformed reply means no route and no range, so the
        question is searched as a topical one.
        """
        from lilbee.retrieval.entities import load_schema

        schema = load_schema(self._store)
        type_names = [t.name for t in schema.types] if schema else []
        dated = now is not None
        max_tokens = INTENT_CLASSIFY_DATE_MAX_TOKENS if dated else INTENT_CLASSIFY_MAX_TOKENS
        try:
            response = self._provider.chat(
                [{"role": "user", "content": intent_prompt(question, now, type_names)}],
                stream=False,
                options=self._repeatable_options(max_tokens, response_format=json_reply_format()),
                internal=True,
                cancel=cancel,
            )
        except TaskCancelledError:
            raise
        except Exception:
            log.debug("Intent classification failed; searching as topical", exc_info=True)
            return QueryIntent()
        parsed = parse_llm_intent(response.text, now)
        aggregate = parsed.aggregate
        if (
            aggregate is not None
            and aggregate.kind is IntentKind.TOTAL_SOURCES
            and not self._confirms_total_sources(question, cancel)
        ):
            return replace(parsed, aggregate=None)
        if aggregate is not None:
            log.info("LLM intent route: %s for %r", aggregate.kind.value, question)
        return parsed

    def retrieval_embeds(self, question: str) -> bool:
        """Whether retrieval for *question* asks the embedding model. ``term:`` does not."""
        return self._parse_structured_query(question).mode is not QueryMode.TERM

    def _confirms_total_sources(self, question: str, cancel: CancelSignal | None = None) -> bool:
        """Whether both yes/no calls confirm a whole-library count; a failed call does not."""
        # A model that reasons anyway needs the classification's room to reach its answer.
        options = self._repeatable_options(INTENT_CLASSIFY_MAX_TOKENS, temperature=0.0)
        try:
            return all(
                confirms(
                    self._provider.chat(
                        messages, stream=False, options=options, internal=True, cancel=cancel
                    ).text
                )
                for messages in total_sources_checks(question)
            )
        except TaskCancelledError:
            raise
        except Exception:
            log.debug("Count confirmation failed; searching as topical", exc_info=True)
            return False

    def skip_retrieval(self) -> bool:
        """Whether this turn should bypass RAG: chat-only mode or no embedder."""
        return (
            self._config.chat_mode == ChatMode.CHAT.value
            or not self._embedder.embedding_available()
        )

    def search_unavailable(self) -> bool:
        """Search mode is active but retrieval can't run because no embedder is loaded.

        Ask refuses cleanly in this state (best UX: tell the user search needs an
        embedder) rather than silently answering ungrounded. Chat mode is exempt --
        it intentionally answers off-corpus, so it falls back instead of refusing.
        """
        return (
            self._config.chat_mode != ChatMode.CHAT.value
            and not self._embedder.embedding_available()
        )

    def library_empty(self) -> bool:
        """Whether the store holds no indexed content yet (nothing to search)."""
        return not self._store.has_chunks()

    def direct_messages(
        self,
        question: str,
        history: list[ChatMessage] | None = None,
        cancel: CancelSignal | None = None,
    ) -> list[ChatMessage]:
        """Build messages for direct LLM chat (no RAG context)."""
        messages: list[ChatMessage] = [
            {
                "role": "system",
                "content": self._system_with_memory(
                    self._config.general_system_prompt, question, cancel
                ),
            }
        ]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": question})
        return messages

    def _messages_for_provider(self, messages: list[ChatMessage]) -> list[dict[str, str]]:
        """Convert ChatMessage list to provider-expected format."""
        return [{"role": m["role"], "content": m["content"]} for m in messages]

    def _direct_chat(
        self,
        question: str,
        history: list[ChatMessage] | None,
        options: dict[str, Any] | None,
        cancel: CancelSignal | None = None,
    ) -> str:
        """Run a no-RAG chat turn and return the cleaned response."""
        messages = self.direct_messages(question, history, cancel)
        provider_messages = self._messages_for_provider(messages)
        opts = options if options is not None else self._config.generation_options()
        result = self._provider.chat(provider_messages, options=opts or None, cancel=cancel)
        return answer_text(result, show_reasoning=self._config.show_reasoning)

    def pre_retrieval_answer(
        self,
        question: str,
        intent: RequestIntent | None = None,
        cancel: CancelSignal | None = None,
    ) -> str | None:
        """The canned answer a grounded turn gives before retrieval runs:
        the empty-library guidance, or a count question's exact scan.
        ``None`` means retrieval should proceed. One ladder shared by every
        surface (ask, stream, HTTP) so they cannot drift.

        An empty library with recalled memory facts falls through: memory is
        the user's own ground truth, so build_rag_context answers from it
        instead of this method telling the user to add documents.
        """
        if self.library_empty() and not self._memory_facts(question, cancel):
            return self._empty_library_answer()
        return self.route_direct_answer(question, intent)

    def _empty_library_answer(self) -> str:
        """The empty-library guidance, or the count of failed ingests and an engine cause."""
        held = self._store.held_records()
        failed = sorted(name for name, record in held.items() if record.kind in INGEST_FAILURES)
        if not failed:
            return EMPTY_LIBRARY
        causes = [held_reason(held[name]) for name in failed if held[name].kind is HeldOut.RETRY]
        first_cause = next(iter(causes), None)
        return ingest_failed_message(len(failed) - len(causes), first_cause, len(causes))

    def ask_raw(
        self,
        question: str,
        top_k: int = 0,
        history: list[ChatMessage] | None = None,
        options: dict[str, Any] | None = None,
        *,
        chunk_type: ChunkType | None = None,
        cancel: CancelSignal | None = None,
    ) -> AskResult:
        """Ask a question. Refuses cleanly without an embedder (search can't
        ground); falls back to direct chat only when chat_mode is 'chat'.
        A set *cancel* ends this request alone, with ``TaskCancelledError``."""
        if self.search_unavailable():
            return AskResult(answer=search_needs_embedder(self._config.embedding_model), sources=[])
        if self.skip_retrieval():
            return AskResult(
                answer=self._direct_chat(question, history, options, cancel), sources=[]
            )
        intent = self.begin_intent(question, cancel)
        pre_answer = self.pre_retrieval_answer(question, intent, cancel)
        if pre_answer is not None:
            return AskResult(answer=pre_answer, sources=[])
        rag = self.build_rag_context(
            question,
            top_k=top_k,
            history=history,
            chunk_type=chunk_type,
            intent=intent,
            cancel=cancel,
        )
        if rag.refused:
            return AskResult(answer=GROUNDED_REFUSAL, sources=[], degraded=list(rag.degraded))
        results, messages = rag.results, rag.messages
        dropped = rag.dropped or []
        opts = options if options is not None else self._config.generation_options()
        try:
            result = self._provider.chat(
                self._messages_for_provider(messages), options=opts or None, cancel=cancel
            )
        except ProviderError as exc:
            if exc.kind is not ProviderErrorKind.CONTEXT_OVERFLOW or not results:
                raise
            # The budget estimator is a heuristic; when the engine still reports
            # overflow, refit tighter and retry once. Refit from the pre-widen
            # set so the tighter budget sheds neighbor expansion before it drops
            # an original chunk, not the reverse.
            log.warning("Context overflow despite budgeting; retrying with a tighter fit")
            retry = self._finalize_context(
                rag.base_results if rag.base_results is not None else results,
                question,
                history,
                scale=_OVERFLOW_RETRY_SCALE,
                cancel=cancel,
            )
            results, messages = retry.results, retry.messages
            dropped = retry.dropped or []
            result = self._provider.chat(
                self._messages_for_provider(messages), options=opts or None, cancel=cancel
            )
        clean = answer_text(result, show_reasoning=self._config.show_reasoning)
        # Citations are read off the prose only: a model that echoes its own
        # Sources list would otherwise mark every retrieved file cited.
        return AskResult(
            answer=clean,
            sources=results,
            cited_sources=cited_subset(strip_llm_citations(clean), results),
            retrieval_query=rag.retrieval_query,
            dropped_sources=dropped,
            degraded=list(rag.degraded),
        )

    def _stream_direct(
        self,
        question: str,
        history: list[ChatMessage] | None,
        options: dict[str, Any] | None,
        cancel: CancelSignal | None = None,
    ) -> Generator[StreamToken, None, None]:
        """Streaming branch with the general system prompt (no RAG context)."""
        messages = self.direct_messages(question, history, cancel)
        provider_messages = self._messages_for_provider(messages)
        opts = options if options is not None else self._config.generation_options()
        events = stream_chat_tokens(
            self._provider,
            cast("list[dict[str, Any]]", provider_messages),
            options=opts,
            show_reasoning=self._config.show_reasoning,
            cancel=cancel,
        )
        try:
            yield from events
        except (ConnectionError, OSError) as exc:
            yield StreamToken(content=f"\n\n[Connection lost: {exc}]", is_reasoning=False)

    def ask_stream(
        self,
        question: str,
        top_k: int = 0,
        history: list[ChatMessage] | None = None,
        options: dict[str, Any] | None = None,
        *,
        chunk_type: ChunkType | None = None,
        cancel: CancelSignal | None = None,
    ) -> Generator[StreamToken | RetrievalNotice | AnswerSources, None, None]:
        """Stream answer tokens, then the sources they cite as one ``AnswerSources``.

        When retrieval ran on a rewrite of the question or a widening step
        failed, a ``RetrievalNotice`` carrying both precedes the first token. A set
        *cancel* ends this request alone, with ``TaskCancelledError``.
        """
        if self.search_unavailable():
            yield StreamToken(
                content=search_needs_embedder(self._config.embedding_model),
                is_reasoning=False,
            )
            return
        if self.skip_retrieval():
            yield from self._stream_direct(question, history, options, cancel)
            return
        intent = self.begin_intent(question, cancel)
        pre_answer = self.pre_retrieval_answer(question, intent, cancel)
        if pre_answer is not None:
            yield StreamToken(content=pre_answer, is_reasoning=False)
            return

        rag = self.build_rag_context(
            question,
            top_k=top_k,
            history=history,
            chunk_type=chunk_type,
            intent=intent,
            cancel=cancel,
        )
        if rag.retrieval_query or rag.degraded:
            yield RetrievalNotice(query=rag.retrieval_query, degraded=rag.degraded)
        if rag.refused:
            yield StreamToken(content=GROUNDED_REFUSAL, is_reasoning=False)
            return
        results, messages = rag.results, rag.messages
        # No overflow retry here: a stream cannot be rebuilt once tokens have
        # been yielded, so the conservative budget the context fit already
        # applied is the streaming path's protection.
        provider_messages = self._messages_for_provider(messages)
        opts = options if options is not None else self._config.generation_options()
        events = stream_chat_tokens(
            self._provider,
            cast("list[dict[str, Any]]", provider_messages),
            options=opts,
            show_reasoning=self._config.show_reasoning,
            cancel=cancel,
        )
        yield from self._filtered_answer_tokens(events)
        # A model that emits its own trailing Sources block has had it dropped by
        # the filter above; this authoritative list is numbered to match the
        # ``[n]`` markers the model used, so every citation resolves to a line.
        if results:
            yield AnswerSources(results, self._store.web_titles(r.source for r in results))

    def _filtered_answer_tokens(
        self, events: Generator[Any, None, None]
    ) -> Generator[StreamToken, None, None]:
        """Pump model events through the streaming citation filter.

        Reasoning tokens pass through untouched; answer tokens are withheld
        while they could still be the start of a model-authored Sources
        block, and any held-back tail is released when the stream ends.
        """
        cite_filter = StreamingCitationFilter()
        try:
            for token in events:
                if token.is_reasoning:
                    yield token
                    continue
                shown = cite_filter.feed(token.content)
                if shown:
                    yield StreamToken(content=shown, is_reasoning=False)
        except (ConnectionError, OSError) as exc:
            yield StreamToken(content=f"\n\n[Connection lost: {exc}]", is_reasoning=False)
        tail = cite_filter.flush()
        if tail:
            yield StreamToken(content=tail, is_reasoning=False)
