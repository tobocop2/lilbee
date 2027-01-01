"""Search, ask, chat, and topics commands."""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

import typer
from rich.style import Style
from rich.table import Table
from rich.text import Text

from lilbee.app.search import clean_results
from lilbee.app.services import get_services
from lilbee.cli import theme
from lilbee.cli.app import (
    apply_overrides,
    chat_model_overridden,
    console,
    data_dir_option,
    global_option,
    model_option,
    num_ctx_option,
    repeat_penalty_option,
    seed_option,
    temperature_option,
    top_k_sampling_option,
    top_p_option,
)
from lilbee.cli.commands._shared import CHUNK_PREVIEW_LEN, REBUILD_HINT, fail_json_or_raise
from lilbee.cli.commands.ingest_sync import default_progress, run_sync_with_signal_cancel
from lilbee.cli.helpers import (
    GRAPH_NOT_BUILT_MESSAGE,
    NO_DOCUMENTS_MESSAGE,
    announce_cold_start,
    announce_degraded,
    announce_ready,
    announce_retrieval_query,
    auto_sync,
    is_interactive_terminal,
    json_output,
    notice_while_embed_engine_loads,
    print_prefixed,
)
from lilbee.cli.log_routing import route_diagnostics_to_log_file
from lilbee.core.client_text import FULL_SIDE, full_text
from lilbee.core.config import cfg
from lilbee.core.config.enums import SettingCaller
from lilbee.core.health_warnings import warnings_payload
from lilbee.core.text import strip_control_characters
from lilbee.data.store import (
    ChunkType,
    EmbeddingEngineChangedError,
    EmbeddingModelMismatchError,
    SearchScope,
    scope_to_chunk_type,
)
from lilbee.providers.base import ProviderError
from lilbee.providers.roles import WorkerRole
from lilbee.retrieval.query.formatting import FILE_LINK_RE, terminal_sources_text
from lilbee.retrieval.query.searcher import search_needs_embedder
from lilbee.runtime.console import PlainConsole, styled

# How many top concepts to show inline before truncating with a ``+N more`` tail.
_TOPIC_PREVIEW_LIMIT = 5
# Upper bound on retrieved results, matching the REST search route's le=100 cap.
_MAX_TOP_K = 100

_EMBED_MISMATCH_ADOPT_HINT = (
    "Run `lilbee use-embedder {model}` to search this index with its embedder."
)
_EMBED_MISMATCH_REBUILD_HINT = "This index needs a {dim}-dim embedder."


def _exit_embedding_mismatch(exc: EmbeddingModelMismatchError) -> NoReturn:
    """Print a surface-appropriate mismatch error and exit non-zero.

    Headless: never switches embedder silently. Names the index's embedder and,
    when adoptable (same dim), the one command that makes it searchable. An
    engine change carries its fix in the message.
    """
    if isinstance(exc, EmbeddingEngineChangedError):
        if cfg.json_mode:
            json_output({"error": str(exc)})
            raise SystemExit(1)
        print_prefixed(console, "Error: ", exc, style=theme.ERROR)
        raise SystemExit(1)
    hint = (
        _EMBED_MISMATCH_ADOPT_HINT.format(model=exc.persisted_model)
        if exc.dims_match
        else _EMBED_MISMATCH_REBUILD_HINT.format(dim=exc.persisted_dim)
    )
    if cfg.json_mode:
        json_output({"error": str(exc), "hint": hint, "persisted_model": exc.persisted_model})
        raise SystemExit(1)
    print_prefixed(console, "Error: ", exc, style=theme.ERROR)
    console.print(Text(hint), soft_wrap=True)
    raise SystemExit(1)


_scope_option = typer.Option(
    SearchScope.BOTH,
    "--scope",
    "-s",
    help="Restrict the pool to raw chunks, wiki pages, or both (default).",
    case_sensitive=False,
)


def _swap_stale_models_to_installed(chat_overridden: bool = False) -> None:
    """Swap a stale chat/embedding ref to an installed model for this run only.

    Durable swaps belong to the TUI's interactive startup canonicalization. The
    notice prints to stderr in every mode: stdout stays answer-only and JSON
    stays parseable.
    """
    from lilbee.app.settings import use_installed_models_for_this_run

    err = PlainConsole(stderr=True)
    for notice in use_installed_models_for_this_run(chat_overridden=chat_overridden):
        err.print(notice, style=theme.WARNING, soft_wrap=True)


def _announce_notice(notice: Any) -> None:
    """Print the rewritten query, when there is one, and every failed search step."""
    if notice.query is not None:
        announce_retrieval_query(notice.query)
    announce_degraded(notice.degraded)


def _print_answer_stream(stream: Any, on_first_token: Callable[[], None]) -> None:
    """Stream an answer to stdout verbatim, then render its Sources block.

    Tokens print with markup off: model text is data, and Rich markup would eat
    the ``[label]`` of every markdown source link (and let the model restyle the
    terminal). On a terminal the Sources block's ``[label](file://...)`` links
    become OSC 8 hyperlinks, clickable even when the path wraps; piped output
    and legacy Windows consoles keep the raw markdown so the URL survives (Rich
    emits no OSC 8 on the legacy path, which would drop it). The marker can span
    tokens, so a marker-sized tail is held back until it can be classified.
    """
    from lilbee.retrieval.query.formatting import SOURCES_BLOCK_MARKER, AnswerSources
    from lilbee.retrieval.reasoning import RetrievalNotice

    buf = ""
    answer = ""
    hold = len(SOURCES_BLOCK_MARKER)
    in_sources = False
    flushed = False
    try:
        for token in stream:
            if isinstance(token, RetrievalNotice):
                _announce_notice(token)
                continue
            if isinstance(token, AnswerSources):
                text = token.block(answer)
            elif token.is_reasoning:
                # Reasoning is not filtered by StreamingCitationFilter, so a
                # thinking trace drafting a Sources: list must never trip the
                # marker scan; it prints live and bypasses the buffer.
                on_first_token()
                console.print(token.content, end="")
                continue
            else:
                on_first_token()
                text = full_text(token.content)
                answer += text
            buf += text
            if in_sources:
                continue
            if SOURCES_BLOCK_MARKER in buf:
                head, _, buf = buf.partition(SOURCES_BLOCK_MARKER)
                console.print(head, end="")
                in_sources = True
            elif len(buf) > hold:
                console.print(buf[:-hold], end="")
                buf = buf[-hold:]
        flushed = True
    finally:
        if not flushed and buf and not in_sources:
            # An exception escaped the stream mid-answer: the held tail is
            # real answer text; print it before the error surfaces.
            console.print(buf)
    if not in_sources:
        console.print(buf)
        return
    console.print(SOURCES_BLOCK_MARKER, end="")
    _print_sources_block(buf)


def _print_sources_block(block: str) -> None:
    """Render the Sources block, turning ``[label](file://...)`` into terminal links."""
    block = terminal_sources_text(block)
    if not console.is_terminal or console.legacy_windows:
        console.print(block, highlight=False)
        return
    rendered = Text()
    last = 0
    for m in FILE_LINK_RE.finditer(block):
        rendered.append(block[last : m.start()])
        rendered.append(m["label"], Style(link=m["url"]))
        last = m.end()
    rendered.append(block[last:])
    console.print(rendered)


def _reject_if_empty(value: str, label: str) -> None:
    """Exit with a uniform error if *value* is empty/whitespace (matches REST)."""
    if value and value.strip():
        return
    msg = f"{label} must not be empty"
    if cfg.json_mode:
        json_output({"error": msg})
        raise SystemExit(1)
    print_prefixed(console, "Error: ", msg, style=theme.ERROR)
    raise SystemExit(1)


def _display_score(result: dict[str, Any]) -> float:
    """Relevance score, else distance, else 0.0. Explicit None checks keep a
    legitimate 0.0 from falling through a truthy ``or`` chain."""
    score = result.get("relevance_score")
    if score is None:
        score = result.get("distance")
    return 0.0 if score is None else score


def search(
    ctx: typer.Context,
    query: str = typer.Argument(..., help="Search query"),
    top_k: int = typer.Option(None, "--top-k", "-k", min=1, help="Number of results"),
    scope: SearchScope = _scope_option,
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Search the knowledge base for relevant chunks."""
    apply_overrides(data_dir=data_dir, use_global=use_global)
    route_diagnostics_to_log_file(ctx)

    _reject_if_empty(query, "query")

    err = announce_cold_start(WorkerRole.EMBED, str(cfg.embedding_model))
    try:
        services = get_services()
        uses_embedder = services.embedder.embedding_available() and (
            services.searcher.retrieval_embeds(query)
        )
        with notice_while_embed_engine_loads(uses_embedder=uses_embedder):
            report = get_services().searcher.search_report(
                query,
                top_k=min(top_k or cfg.top_k, _MAX_TOP_K),
                chunk_type=scope_to_chunk_type(scope),
            )
        announce_ready(err, WorkerRole.EMBED)
    except EmbeddingModelMismatchError as exc:
        _exit_embedding_mismatch(exc)
    except Exception as exc:
        if cfg.json_mode:
            json_output({"error": str(exc)})
            raise SystemExit(1) from None
        print_prefixed(console, "Error: ", exc, style=theme.ERROR)
        raise SystemExit(1) from None
    cleaned = clean_results(report.rows)

    if cfg.json_mode:
        json_output(
            {
                "command": "search",
                "query": query,
                "results": cleaned,
                "warnings": warnings_payload(report.degraded, FULL_SIDE),
            }
        )
        return

    announce_degraded(report.degraded)
    if not cleaned:
        console.print("No results found.")
        return

    has_relevance = any("relevance_score" in r for r in cleaned)
    table = Table(title="Search Results")
    table.add_column("Source", style=theme.ACCENT)
    table.add_column("Chunk", max_width=80)
    score_label = "Score" if has_relevance else "Distance"
    table.add_column(score_label, justify="right", style=theme.MUTED)

    for r in cleaned:
        chunk_text = strip_control_characters(r["chunk"], keep_lines=True)
        preview = chunk_text[:CHUNK_PREVIEW_LEN]
        if len(chunk_text) > CHUNK_PREVIEW_LEN:
            preview += "..."
        table.add_row(
            Text(strip_control_characters(r["source"])),
            Text(preview),
            f"{_display_score(r):.4f}",
        )
    console.print(table)


def _prepare_ask(*, no_sync: bool) -> None:
    """Make sure ask has a chat model, a valid embedder and a synced index, or raise."""
    from lilbee.app.download_label import describe_download
    from lilbee.app.settings import apply_settings_update
    from lilbee.modelhub.models import ensure_chat_model

    # The settings update below reports the no-engine notice; the pull stays silent on it.
    pulled = ensure_chat_model(
        hf_client=get_services().hf_client, describe=describe_download, report_no_engine=False
    )
    if pulled is not None:
        result = apply_settings_update({"chat_model": pulled}, caller=SettingCaller.HOST)
        # stderr keeps the JSON document on stdout whole.
        for warning in result.warnings:
            print_prefixed(PlainConsole(stderr=True), "Warning: ", warning, style=theme.WARNING)
    _swap_stale_models_to_installed(chat_overridden=chat_model_overridden())
    get_services().embedder.validate_model()
    if cfg.auto_sync and not no_sync:
        # stdout carries the answer alone, so the sync's progress and summary go to stderr.
        err = PlainConsole(stderr=True)
        run_sync = functools.partial(
            run_sync_with_signal_cancel,
            started_by="lilbee ask",
            on_progress=default_progress(err),
        )
        auto_sync(PlainConsole(quiet=True) if cfg.json_mode else err, run_sync)
    if get_services().searcher.search_unavailable():
        raise RuntimeError(search_needs_embedder(cfg.embedding_model))


def _answer(
    question: str, chunk_type: ChunkType | None, answer_started: Callable[[], None]
) -> None:
    """Ask *question* and print the answer, as JSON or as a stream."""
    if cfg.json_mode:
        result = get_services().searcher.ask_raw(question, chunk_type=chunk_type)
        json_output(
            {
                "command": "ask",
                "question": question,
                "answer": result.answer,
                "sources": clean_results(result.sources, result.sources),
                "cited_sources": clean_results(result.cited_sources, result.sources),
                "retrieval_query": result.retrieval_query,
                "dropped_sources": clean_results(result.dropped_sources, result.sources),
                "warnings": warnings_payload(result.degraded, FULL_SIDE),
            }
        )
        return

    err = announce_cold_start(WorkerRole.CHAT, str(cfg.chat_model))
    stream = get_services().searcher.ask_stream(question, chunk_type=chunk_type)
    first = True

    def _on_first_token() -> None:
        nonlocal first
        if first:
            answer_started()
            announce_ready(err, WorkerRole.CHAT)
            first = False

    _print_answer_stream(stream, on_first_token=_on_first_token)


def ask(
    ctx: typer.Context,
    question: str = typer.Argument(..., help="Question to ask"),
    scope: SearchScope = _scope_option,
    data_dir: Path | None = data_dir_option,
    model: str | None = model_option,
    use_global: bool = global_option,
    temperature: float | None = temperature_option,
    top_p: float | None = top_p_option,
    top_k_sampling: int | None = top_k_sampling_option,
    repeat_penalty: float | None = repeat_penalty_option,
    num_ctx: int | None = num_ctx_option,
    seed: int | None = seed_option,
    no_sync: bool = typer.Option(
        False, "--no-sync", help="Skip the pre-answer auto-sync (useful on large static corpora)."
    ),
) -> None:
    """Ask a one-shot question."""
    apply_overrides(
        data_dir=data_dir,
        model=model,
        use_global=use_global,
        temperature=temperature,
        top_p=top_p,
        top_k_sampling=top_k_sampling,
        repeat_penalty=repeat_penalty,
        num_ctx=num_ctx,
        seed=seed,
    )
    route_diagnostics_to_log_file(ctx)
    _reject_if_empty(question, "question")

    try:
        _prepare_ask(no_sync=no_sync)
        chunk_type = scope_to_chunk_type(scope)
        searcher = get_services().searcher
        uses_embedder = not searcher.skip_retrieval() and searcher.retrieval_embeds(question)
        with notice_while_embed_engine_loads(uses_embedder=uses_embedder) as answer_started:
            _answer(question, chunk_type, answer_started)
    except EmbeddingModelMismatchError as exc:
        _exit_embedding_mismatch(exc)
    except (RuntimeError, ProviderError) as exc:
        if cfg.json_mode:
            json_output({"error": str(exc)})
            raise SystemExit(1) from None
        print_prefixed(console, "Error: ", exc, style=theme.ERROR)
        raise SystemExit(1) from None
    except (ValueError, OSError) as exc:
        fail_json_or_raise(exc)


def use_embedder(
    ref: str = typer.Argument(
        ..., help="Embedding model ref to adopt (copy it from a downloaded index's error)."
    ),
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Switch to embedder REF, downloading it if needed, without rebuilding the index."""
    apply_overrides(data_dir=data_dir, use_global=use_global)

    from lilbee.app.models import adopt_embedder
    from lilbee.catalog.compat import UnsupportedArchError
    from lilbee.providers.fleet.engines.choice import NoEngineError

    try:
        result = adopt_embedder(ref)
    except (RuntimeError, ValueError, OSError, UnsupportedArchError, NoEngineError) as exc:
        if cfg.json_mode:
            json_output({"error": str(exc)})
            raise SystemExit(1) from None
        print_prefixed(console, "Error: ", exc, style=theme.ERROR)
        raise SystemExit(1) from None

    if cfg.json_mode:
        json_output(
            {
                "command": "use-embedder",
                "model": result.model,
                "status": result.status.value,
                "reindex_required": result.reindex_required,
                "warning": result.warning,
            }
        )
        return
    console.print(
        Text.assemble("Now embedding with ", (result.model, theme.ACCENT), "."), soft_wrap=True
    )
    if result.warning is not None:
        print_prefixed(console, "Warning: ", result.warning, style=theme.WARNING)
    if result.reindex_required:
        console.print(Text(REBUILD_HINT, style=theme.WARNING), soft_wrap=True)


def chat(
    data_dir: Path | None = data_dir_option,
    model: str | None = model_option,
    use_global: bool = global_option,
    temperature: float | None = temperature_option,
    top_p: float | None = top_p_option,
    top_k_sampling: int | None = top_k_sampling_option,
    repeat_penalty: float | None = repeat_penalty_option,
    num_ctx: int | None = num_ctx_option,
    seed: int | None = seed_option,
) -> None:
    """Interactive chat loop. Press S in the TUI to sync pending documents."""
    apply_overrides(
        data_dir=data_dir,
        model=model,
        use_global=use_global,
        temperature=temperature,
        top_p=top_p,
        top_k_sampling=top_k_sampling,
        repeat_penalty=repeat_penalty,
        num_ctx=num_ctx,
        seed=seed,
    )
    # No diagnostics routing here: chat hands off to the TUI, which owns its
    # logging (tui.log). Routing first would latch captureWarnings and leave a
    # NOTSET cli.log handler running under the TUI.

    if cfg.json_mode:
        json_output({"error": "Chat requires a terminal, not --json"})
        raise SystemExit(1)
    if not is_interactive_terminal():
        console.print(styled(("Error:", theme.ERROR), " Chat requires a terminal."))
        raise SystemExit(1)
    from lilbee.cli.tui import run_tui

    run_tui()


def topics(
    query: str = typer.Argument(None, help="Optional query to find related concepts."),
    top_k: int = typer.Option(10, "--top-k", "-k", help="Number of results."),
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Show top concept communities or concepts related to a query."""
    apply_overrides(data_dir=data_dir, use_global=use_global)

    from lilbee.retrieval.concepts import concepts_available

    if not concepts_available():
        msg = "Concept graph requires: pip install 'lilbee[graph]'"
        if cfg.json_mode:
            json_output({"error": msg})
            raise SystemExit(1)
        console.print(msg, style=theme.ERROR, soft_wrap=True)
        raise SystemExit(1)

    if not cfg.concept_graph:
        if cfg.json_mode:
            json_output({"error": "Concept graph is disabled (LILBEE_CONCEPT_GRAPH=false)"})
            raise SystemExit(1)
        console.print(
            styled(
                ("Concept graph is disabled.", theme.ERROR),
                " Enable with LILBEE_CONCEPT_GRAPH=true",
            )
        )
        raise SystemExit(1)

    if not get_services().concepts.get_graph():
        empty = get_services().store.source_summary(0).document_count == 0
        message = NO_DOCUMENTS_MESSAGE if empty else GRAPH_NOT_BUILT_MESSAGE
        if cfg.json_mode:
            json_output({"error": message})
            raise SystemExit(1)
        console.print(styled((message, theme.ERROR)))
        raise SystemExit(1)

    if query:
        _topics_for_query(query)
    else:
        _topics_overview(top_k)


def _topics_for_query(query: str) -> None:
    """Show concepts related to a query."""
    cg = get_services().concepts
    concepts = cg.extract_concepts(query)
    related = cg.expand_query(query)
    all_concepts = concepts + [r for r in related if r not in concepts]

    if cfg.json_mode:
        json_output({"command": "topics", "query": query, "concepts": all_concepts})
        return
    if not all_concepts:
        console.print("No concepts found for this query.")
        return
    console.print(Text.assemble("Concepts related to ", (query, theme.ACCENT), ":"), soft_wrap=True)
    for c in all_concepts:
        console.print(Text.assemble("  ", c), soft_wrap=True)


def _topics_overview(top_k: int) -> None:
    """Show top concept communities."""
    from dataclasses import asdict

    communities = get_services().concepts.top_communities(k=top_k)
    if cfg.json_mode:
        json_output({"command": "topics", "communities": [asdict(c) for c in communities]})
        return
    if not communities:
        console.print("No concept communities found. Try syncing some documents first.")
        return
    table = Table(title="Concept Communities")
    table.add_column("Cluster", justify="right", style=theme.MUTED)
    table.add_column("Size", justify="right")
    table.add_column("Top Concepts", style=theme.ACCENT)
    for comm in communities:
        preview = ", ".join(comm.concepts[:_TOPIC_PREVIEW_LIMIT])
        if len(comm.concepts) > _TOPIC_PREVIEW_LIMIT:
            preview += f" (+{len(comm.concepts) - _TOPIC_PREVIEW_LIMIT} more)"
        table.add_row(str(comm.cluster_id), str(comm.size), Text(strip_control_characters(preview)))
    console.print(table)
