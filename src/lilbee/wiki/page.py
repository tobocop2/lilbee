"""Single-page generation pipeline for wiki summary and synthesis pages.

Given a label, prompt, and grounding chunks, drives the LLM call,
parses + verifies citations, scores faithfulness, builds the
frontmatter / body / citation block, and lands the page on disk via
:mod:`lilbee.wiki.persistence`. Also owns ``index_wiki_page``: the
post-write step that chunks, embeds, and stores the wiki body itself
so wiki content participates in retrieval.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lilbee.app.services import get_services
from lilbee.core.client_text import recorded
from lilbee.core.config import DEFAULT_NUM_CTX, Config
from lilbee.core.config.context import one_config_scope
from lilbee.core.tokens import PROSE_CHARS_PER_TOKEN, TextWeight, measure_text
from lilbee.data.extract.chunk import chunk_text
from lilbee.data.store import (
    ChunkType,
    CitationRecord,
    SearchChunk,
    Store,
)
from lilbee.data.store.draft_keying import with_source_ids
from lilbee.providers.base import ChosenSeed, LLMProvider, StructuredOutputRefusedError
from lilbee.wiki.citations import (
    ParsedCitation,
    extract_body,
    parse_wiki_citations,
    render_citation_block,
    render_provenance,
    scrub_unverified_markers,
    strip_citation_block,
    verify_citations,
)
from lilbee.wiki.persistence import (
    IdsHeld,
    delete_drift_draft_if_present,
    divert_concept_collision,
    divert_to_drafts,
    draft_held_by_other_sources,
    origin_marker,
    persist_and_finalize,
    subdir_from_wiki_source,
)
from lilbee.wiki.quality import check_faithfulness, content_change_ratio, diff_summary
from lilbee.wiki.shared import (
    WIKI_CONTENT_SUBDIRS,
    PageTarget,
    WikiSubdir,
    write_wiki_file,
)
from lilbee.wiki.stats import EMPTY_RESPONSE, BuildStats

log = logging.getLogger(__name__)

WikiProgressCallback = Callable[[str, dict[str, object]], None]
"""Callback for wiki generation progress: (stage, data) -> None."""

# Floor on the chunk budget as a fraction of the context window, applied when
# the output cap plus the template reserve already exceed ``num_ctx``.
_MIN_CONTEXT_BUDGET_FRACTION = 0.25

# Separator ``chunks_to_text`` puts between formatted chunk blocks.
_CHUNK_SEPARATOR = "\n\n"

# Seed used for wiki generation when the user set none, so an unchanged
# corpus regenerates identically at the low wiki sampling temperature.
WIKI_DEFAULT_SEED = ChosenSeed(1)

# Directive recognized by chat templates that support a reasoning mode
# (Qwen3, DeepSeek-R1, etc.). Wiki generation is a summarization task
# where chain-of-thought adds wall-clock cost without improving output,
# so we suppress it whenever the provider reports the capability.
_NO_THINK_DIRECTIVE = "/no_think"

# Capability string a provider's get_capabilities reports for reasoning
# models (Qwen3, DeepSeek-R1).
_CAPABILITY_THINKING = "thinking"


def build_wiki_messages(prompt: str, provider: LLMProvider, config: Config) -> list[dict[str, str]]:
    """Build the chat messages list for a wiki-gen call.

    When the provider reports the ``thinking`` capability for the active
    chat model, prepends ``/no_think`` so the chat template disables the
    reasoning mode. Otherwise the prompt passes through unchanged.
    """
    capabilities = provider.get_capabilities(config.chat_model)
    if _CAPABILITY_THINKING in capabilities:
        prompt = f"{_NO_THINK_DIRECTIVE}\n\n{prompt}"
    return [{"role": "user", "content": prompt}]


def wiki_generation_options(config: Config) -> dict[str, Any]:
    """Sampling options for a wiki LLM call: wiki temperature, output cap, fixed seed."""
    return config.generation_options(
        temperature=config.wiki_temperature,
        max_tokens=config.wiki_summary_max_tokens,
        seed=WIKI_DEFAULT_SEED if config.seed is None else config.seed,
    )


def prompt_overhead_tokens(config: Config, prompt: str | None = None) -> int:
    """Token cost of the non-chunk prompt text plus the ``/no_think`` prefix.

    ``prompt`` is the rendered text of everything the prompt carries besides the
    chunks, so per-call substitutions (concept instruction, entity list, source
    list) are charged against the budget. Without it the costlier raw template
    stands in, measured rather than assumed so overriding a prompt from settings
    moves the chunk budget with it.
    """
    if prompt is None:
        prompt = max(
            (config.wiki_synthesis_prompt, config.wiki_entity_batch_prompt),
            key=_prompt_tokens,
        )
    return _prompt_tokens(prompt + _NO_THINK_DIRECTIVE)


def _prompt_tokens(text: str) -> int:
    """Token cost of *text*, ASCII at 4 characters per token rounded up."""
    return measure_text(text).tokens(PROSE_CHARS_PER_TOKEN)


def chunk_budget_tokens(config: Config, prompt: str | None = None) -> int:
    """Tokens of chunk text one prompt can carry within the context window."""
    context_window = config.num_ctx or DEFAULT_NUM_CTX
    overhead = prompt_overhead_tokens(config, prompt)
    available = context_window - config.wiki_summary_max_tokens - overhead
    return available if available > 0 else int(context_window * _MIN_CONTEXT_BUDGET_FRACTION)


def chunk_prompt_weight(chunk: SearchChunk, position: int) -> TextWeight:
    """The weight one chunk adds to the prompt at *position*, separator included."""
    return measure_text(_format_chunk(chunk, position) + _CHUNK_SEPARATOR)


def chunks_fit_budget(chunks: list[SearchChunk], budget_tokens: int) -> bool:
    """Whether :func:`truncate_chunks_to_budget` would keep every chunk for *budget_tokens*."""
    total = sum(
        (chunk_prompt_weight(chunk, position) for position, chunk in enumerate(chunks)),
        TextWeight(),
    )
    return len(chunks) <= 1 or total.tokens(PROSE_CHARS_PER_TOKEN) <= budget_tokens


def truncate_chunks_to_budget(
    chunks: list[SearchChunk],
    config: Config,
    prompt: str | None = None,
) -> list[SearchChunk]:
    """Drop trailing chunks so the prompt plus its generation fits the context window.

    The budget is ``num_ctx`` less the output cap (``wiki_summary_max_tokens``)
    less the prompt overhead. The quarter-window floor applies only when that
    leaves nothing: a positive budget is used as-is, so the floor can never
    raise the budget past what the window actually has room for. Chunks are
    measured as :func:`chunks_to_text` formats them, numbering and separators
    included.
    """
    context_window = config.num_ctx or DEFAULT_NUM_CTX
    budget_tokens = chunk_budget_tokens(config, prompt)

    spent = TextWeight()
    kept: list[SearchChunk] = []
    for index, chunk in enumerate(chunks):
        weight = chunk_prompt_weight(chunk, index)
        if (spent + weight).tokens(PROSE_CHARS_PER_TOKEN) > budget_tokens and kept:
            break
        kept.append(chunk)
        spent += weight

    if len(kept) < len(chunks):
        log.warning(
            "Truncated chunks from %d to %d to fit context window (%d tokens)",
            len(chunks),
            len(kept),
            context_window,
        )
    return kept


def _format_chunk(chunk: SearchChunk, index: int) -> str:
    """Render one chunk as the numbered block the prompt embeds."""
    location = ""
    if chunk.page_start:
        location = f" (page {chunk.page_start})"
    elif chunk.line_start:
        location = f" (lines {chunk.line_start}-{chunk.line_end})"
    return f"[Chunk {index + 1}]{location}:\n{chunk.chunk}"


def chunks_to_text(chunks: list[SearchChunk]) -> str:
    """Format chunks as numbered text blocks for the LLM prompt."""
    return _CHUNK_SEPARATOR.join(_format_chunk(chunk, i) for i, chunk in enumerate(chunks))


def build_frontmatter(
    config: Config,
    source_names: list[str],
    score: float,
    chunks: list[SearchChunk] | None = None,
) -> str:
    """Build YAML frontmatter for a wiki page.

    When ``chunks`` is provided the frontmatter carries a ``provenance``
    block naming the source/chunk-index pairs that fed the generator and
    the extraction method from config, so a bad page is auditable
    without re-running the pipeline.
    """
    # A JSON array is valid YAML flow syntax and escapes quotes/backslashes/
    # unicode, so a filename like ``a"b\c.txt`` cannot corrupt the frontmatter.
    sources_yaml = json.dumps(sorted(source_names))
    provenance_block = render_provenance(config, chunks) if chunks is not None else ""
    return (
        f"---\n"
        f"generated_by: {config.chat_model}\n"
        f"generated_at: {datetime.now(UTC).isoformat()}\n"
        f"sources: {sources_yaml}\n"
        f"faithfulness_score: {score:.2f}\n"
        f"{provenance_block}"
        f"---\n\n"
    )


def write_page(
    wiki_root: Path,
    subdir: str,
    slug: str,
    full_content: str,
    drift_threshold: float,
    source_names: list[str],
    page_type: str,
    *,
    source_ids: Mapping[str, str],
    live_ids: IdsHeld | None,
) -> Path:
    """Write page to disk with drift detection. Returns path written to.

    ``slug`` may contain forward slashes (e.g. ``cv-manual/page-0042``);
    any intermediate directories are created before writing. Publishing
    retires this page's own drift draft: that proposal predates this body
    and accepting it would undo the regen. Another source's draft under the
    same slug is kept. A ``drafts/`` target skips drift entirely and routes
    through :func:`_write_draft_page`; ``page_type`` is the subdir the page
    would have published to, which a diverted page carries in its marker. A
    draft records ``source_ids``, the id of each of *source_names*. *live_ids*
    asks the store which ids it still holds: a draft whose ids are all gone
    (a rebuild) matches by source names.
    """
    page_path = wiki_root / subdir / f"{slug}.md"
    drafts_dir = wiki_root / WikiSubdir.DRAFTS
    if subdir == WikiSubdir.DRAFTS:
        return _write_draft_page(
            page_path, drafts_dir, slug, full_content, source_names, page_type, source_ids, live_ids
        )

    if page_path.exists():
        old_content = page_path.read_text(encoding="utf-8")
        # Frontmatter carries a fresh timestamp and score on every regen, so the
        # ratio is taken over body prose only.
        ratio = content_change_ratio(extract_body(old_content), extract_body(full_content))
        if ratio > drift_threshold:
            diff_text = diff_summary(old_content, full_content)
            return divert_to_drafts(
                full_content,
                drafts_dir,
                slug,
                ratio,
                diff_text,
                subdir,
                source_names,
                source_ids=source_ids,
                live_ids=live_ids,
            )

    write_wiki_file(page_path, full_content)
    delete_drift_draft_if_present(
        drafts_dir, slug, source_names, source_ids=source_ids, live_ids=live_ids
    )
    return page_path


def _write_draft_page(
    draft_path: Path,
    drafts_dir: Path,
    slug: str,
    full_content: str,
    source_names: list[str],
    page_type: str,
    source_ids: Mapping[str, str],
    live_ids: IdsHeld | None,
) -> Path:
    """Land a below-threshold page in ``drafts/``, keeping another source's draft.

    A newer proposal from the same sources supersedes the draft in place; one
    from different sources lands at a collision draft rather than overwriting a
    page awaiting review. No drift ratio is computed: a drafts target is a
    proposal, not a published body it could be drifting from.
    """
    if draft_held_by_other_sources(draft_path, source_names, source_ids, live_ids):
        return divert_concept_collision(
            slug=slug,
            source=", ".join(sorted(source_names)),
            source_names=source_names,
            first_source=f"{WikiSubdir.DRAFTS}/{slug}.md",
            content=full_content,
            drafts_dir=drafts_dir,
            origin_subdir=page_type,
            source_ids=source_ids,
        )
    recorded = with_source_ids(full_content, source_ids)
    write_wiki_file(draft_path, f"{origin_marker(page_type)}\n\n{recorded}")
    return draft_path


def assemble_content(
    frontmatter: str,
    wiki_text: str,
    citation_block: str,
) -> str:
    """Combine frontmatter, body, and citations into the full page content."""
    full = frontmatter + wiki_text
    if citation_block:
        full += "\n\n" + citation_block
    return full


def indexable_chunks(content: str) -> list[str]:
    """The chunks a page's body would index as; empty means nothing to index.

    One definition of "indexable" for the indexer and for the accept-time
    refusal, because a non-empty body can still chunk to nothing ("#", "---")
    and the two must not disagree about that.
    """
    body = extract_body(content).strip()
    return chunk_text(body, mime_type="text/markdown", use_semantic=True) if body else []


@one_config_scope()
def index_wiki_page(
    content: str,
    wiki_source: str,
    store: Store,
    config: Config,
    chunks: list[str] | None = None,
) -> int:
    """Chunk a wiki page body, embed it, and write rows with ``chunk_type="wiki"``.

    Swaps the page's rows in one locked replace, so an embedder failure leaves
    the previous rows searchable. Returns the row count, or 0 for a page that
    :func:`wiki_page_rows` does not index.
    """
    records = wiki_page_rows(content, wiki_source, config, chunks)
    if records is None:
        return 0
    return store.replace_chunks(wiki_source, ChunkType.WIKI, records)


def wiki_page_rows(
    content: str,
    wiki_source: str,
    config: Config,
    chunks: list[str] | None = None,
) -> list[dict] | None:
    """Chunk and embed a wiki page body into its index rows; None for no index.

    ``wiki_source`` must follow the ``<config.wiki_dir>/<subdir>/<slug>.md``
    shape (see :attr:`PageTarget.wiki_source`). Three branches:

    - subdir in :data:`WIKI_CONTENT_SUBDIRS`: the rows of the body.
    - subdir is ``drafts/`` or ``archive/``: None.
    - malformed ``wiki_source`` (no subdir component): log.warning and
      return None. Does not raise because the caller set is narrow (only
      internal wiki paths reach here) and surfacing the bad input in
      the log is sufficient triage.

    Record shape matches the markdown-ingest convention in
    ``lilbee.data.ingest``: ``content_type="text"``, all four page/line
    positions ``0`` (wiki pages are not paginated).

    ``chunks`` lets a caller that already chunked this content pass the result
    in rather than paying for a second semantic pass under the build lock.
    """
    subdir = subdir_from_wiki_source(wiki_source, config.wiki_dir)
    if subdir is None:
        log.warning("wiki index: malformed wiki_source %r (no subdir)", wiki_source)
        return None
    if subdir not in WIKI_CONTENT_SUBDIRS:
        return None

    if chunks is None:
        chunks = indexable_chunks(content)
    if not chunks:
        return []

    vectors = get_services().embedder.embed_batch(chunks)
    return [
        {
            "source": wiki_source,
            "content_type": "text",
            "chunk_type": ChunkType.WIKI,
            "page_start": 0,
            "page_end": 0,
            "line_start": 0,
            "line_end": 0,
            "chunk": text,
            "chunk_index": idx,
            "vector": vector,
        }
        for idx, (text, vector) in enumerate(zip(chunks, vectors, strict=True))
    ]


def request_wiki_text(
    label: str,
    prompt: str,
    provider: LLMProvider,
    config: Config,
    stats: BuildStats,
    response_format: dict[str, Any] | None = None,
) -> str | None:
    """Issue one wiki model call; None when it raised or came back empty.

    The single place a wiki run calls the model. Each outcome is counted in
    *stats*, so a run can tell a build that wrote nothing because every call
    failed from one that had nothing to write. Raises
    :class:`StructuredOutputRefusedError` when the engine refused the
    *response_format* it was sent.
    """
    messages = build_wiki_messages(prompt, provider, config)
    options = wiki_generation_options(config)
    if response_format is not None:
        options["response_format"] = response_format
    try:
        response = provider.chat(messages, stream=False, options=options, internal=True)
    except StructuredOutputRefusedError as exc:
        log.info("Structured output refused for %s: %s", label, exc)
        stats.record_model_call(recorded(exc), error_type=type(exc).__name__)
        raise
    except Exception as exc:
        log.warning("Model call failed for %s: %s", label, exc)
        stats.record_model_call(recorded(exc), error_type=type(exc).__name__)
        return None
    text = response.text.strip()
    if not text:
        log.warning("Model call returned an empty response for %s", label)
        stats.record_model_call(EMPTY_RESPONSE)
        return None
    stats.record_model_call(None)
    return text


def generate_page(
    label: str,
    prompt: str,
    chunks: list[SearchChunk],
    citation_resolver: Callable[[list[ParsedCitation]], list[CitationRecord]],
    page_type: str,
    slug: str,
    source_names: list[str],
    provider: LLMProvider,
    store: Store,
    config: Config,
    on_progress: WikiProgressCallback | None = None,
    stats: BuildStats | None = None,
    supersedes_sources: bool = True,
) -> Path | None:
    """Core generation pipeline shared by summary and synthesis pages.

    ``supersedes_sources`` is False when the sources merely mention the
    subject rather than being replaced by the page, so ``wiki_prune_raw``
    does not delete them.
    """
    stats = BuildStats.ensure(stats)

    def _emit(stage: str, **data: object) -> None:
        if on_progress is not None:
            on_progress(stage, data)

    _emit("preparing", chunks=len(chunks), source=label)

    _emit("generating", source=label)
    wiki_text = request_wiki_text(label, prompt, provider, config, stats)
    if wiki_text is None:
        stats.record_failed_pages(1)
        _emit("failed", error=stats.last_model_failure)
        return None

    parsed_citations = parse_wiki_citations(wiki_text)
    resolved = citation_resolver(parsed_citations)
    verified = verify_citations(resolved, chunks, label)
    stats.record_citations(
        len(verified),
        len(parsed_citations) - len(verified),
    )
    if not verified:
        log.warning("No valid citations for %s, skipping", label)
        _emit("failed", error="No valid citations found")
        return None

    _emit("faithfulness_check")
    score = check_faithfulness(chunks, wiki_text, label, config)
    threshold = config.wiki_embedding_faithfulness_threshold
    subdir = page_type if score >= threshold else WikiSubdir.DRAFTS
    if subdir == WikiSubdir.DRAFTS:
        log.info("Wiki page %s scored %.2f (< %.2f), sending to drafts", label, score, threshold)

    wiki_text = scrub_unverified_markers(strip_citation_block(wiki_text), verified)
    frontmatter = build_frontmatter(config, source_names, score, chunks=chunks)
    citation_block = render_citation_block(verified)
    full_content = assemble_content(frontmatter, wiki_text, citation_block)

    wiki_root = config.data_root / config.wiki_dir
    target = PageTarget(
        wiki_root=wiki_root,
        subdir=subdir,
        slug=slug,
        wiki_source=f"{config.wiki_dir}/{subdir}/{slug}.md",
        page_type=page_type,
        label=label,
        supersedes_sources=supersedes_sources,
    )
    page_path = persist_and_finalize(
        full_content, target, verified, source_names, store, config, stats=stats
    )

    log.info(
        "Generated wiki page for %s -> %s (score=%.2f, citations=%d)",
        label,
        target.subdir,
        score,
        len(verified),
    )
    return page_path
