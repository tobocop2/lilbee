"""CLI-specific helpers: JSON formatter, Rich rendering, and CLI workflows."""

from __future__ import annotations

import contextlib
import json
import logging
import sys
import threading
from collections.abc import Callable, Generator, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import RenderableType
from rich.table import Table
from rich.text import Text

from lilbee.app.ingest import RegisterResult, register_sources
from lilbee.app.settings import SCANNED_PAGES_LABEL
from lilbee.app.status import IndexStatus, StatusResult, chat_ctx_display
from lilbee.cli import theme
from lilbee.core.client_text import FULL_SIDE, full_text, full_texts
from lilbee.core.config import cfg
from lilbee.core.health_warnings import HealthWarning
from lilbee.core.text import strip_control_characters
from lilbee.data.types import (
    PARTLY_READ_FILE_COLUMN,
    PARTLY_READ_PAGES_COLUMN,
    PARTLY_READ_TITLE,
    failed_page_messages,
    rebuild_advice,
)
from lilbee.providers.fleet.redact import redact_output
from lilbee.runtime.asyncio_loop import run_main
from lilbee.runtime.console import PlainConsole, styled
from lilbee.runtime.lock import LibraryUnlockableError
from lilbee.runtime.progress import (
    ANY_ENGINE_LOAD_MESSAGE,
    CHAT_LOAD_MESSAGE,
    ENGINE_LOAD_NOTICE_S,
)

if TYPE_CHECKING:
    from lilbee.cli.sync import SyncStatus
    from lilbee.providers.fleet.placement import LowFreeMemory

log = logging.getLogger(__name__)


def is_stderr_terminal() -> bool:
    """True when stderr is a terminal; a closed stream is not one."""
    try:
        return sys.stderr.isatty()
    except (OSError, ValueError):
        return False


def is_interactive_terminal() -> bool:
    """True when stdin and stdout are both terminals; a closed stream is not one."""
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (OSError, ValueError):
        return False


_SYNC_SKIPPED = "Skipped the sync before the answer. %s"


def json_output(data: dict) -> None:
    """Print a JSON object to stdout, with the text of an ``error`` field redacted."""
    data = full_texts(data)
    error = data.get("error")
    if isinstance(error, str):
        data = {**data, "error": redact_output(error)}
    print(json.dumps(data))


def announce_cold_start(role: object, model: str) -> PlainConsole | None:
    """Print a "Starting <role> engine (loading <model>)..." stderr line if cold.

    Returns a stderr console to print the matching "ready" line through when the
    blocking call returns, or ``None`` when the role's server is already warm (no
    status needed) or output is JSON (machine-readable, no chatter). The role
    parameter is a ``WorkerRole``; typed as ``object`` to keep this CLI helper
    free of a provider-layer import at module top.
    """
    from lilbee.app.services import get_services
    from lilbee.providers.roles import WorkerRole

    if cfg.json_mode or not isinstance(role, WorkerRole):
        return None
    err = PlainConsole(stderr=True)
    if get_services().provider.role_ready(role):
        _follow_low_memory(err)
        return None
    err.print(
        Text.assemble(
            (f"Starting {role.value} engine (loading ", theme.MUTED),
            model,
            (")...", theme.MUTED),
        ),
        soft_wrap=True,
    )
    _follow_low_memory(err)
    return err


def _follow_low_memory(err: PlainConsole) -> None:
    """Print each start past the free memory before it loads, unless the log does."""
    from lilbee.app.placement import low_memory_notice, low_memory_roles
    from lilbee.app.services import get_services
    from lilbee.cli.log_routing import warnings_reach_terminal
    from lilbee.providers.roles import WorkerRole

    if warnings_reach_terminal():
        return

    def say(notice: str) -> None:
        err.print(notice, style=theme.WARNING, soft_wrap=True)

    def on_short(role: WorkerRole, short: LowFreeMemory) -> None:
        say(low_memory_notice(role, short))

    for running in low_memory_roles():
        say(running.notice)
    get_services().provider.add_low_memory_listener(on_short)


@contextlib.contextmanager
def notice_while_embed_engine_loads(*, uses_embedder: bool) -> Iterator[Callable[[], None]]:
    """Say on stderr when the query inside runs long and the embedding engine is not ready.

    The caller calls the yielded function when output starts, so no notice follows it.
    """
    from lilbee.app.services import get_services
    from lilbee.providers.roles import WorkerRole
    from lilbee.providers.warm_progress import is_active_warm

    provider = get_services().provider
    if not uses_embedder or provider.role_ready(WorkerRole.EMBED):
        yield lambda: None
        return

    def say() -> None:
        if provider.role_ready(WorkerRole.EMBED):
            return
        chat_loads = is_active_warm(provider.warm_progress())
        message = CHAT_LOAD_MESSAGE if chat_loads else ANY_ENGINE_LOAD_MESSAGE
        PlainConsole(stderr=True).print(message, style=theme.MUTED, soft_wrap=True)

    notice = threading.Timer(ENGINE_LOAD_NOTICE_S, say)
    notice.daemon = True
    notice.start()

    def stop() -> None:
        notice.cancel()
        notice.join()

    try:
        yield stop
    finally:
        stop()


def announce_ready(err: PlainConsole | None, role: object) -> None:
    """Print the matching "<role> engine ready." stderr line, if cold-start announced.

    A token arriving is not evidence the chat model came up: in RAG mode a grounded
    refusal streams without it. When warm-up recorded a load failure, that reason is
    printed instead of a readiness line. A model of unknown size is logged and named
    after it, unless the log already prints on the terminal.
    """
    from lilbee.app.placement import size_unknown_notices
    from lilbee.cli.log_routing import warnings_reach_terminal
    from lilbee.providers.roles import WorkerRole

    if err is None or not isinstance(role, WorkerRole):
        return
    failure = _chat_warm_error(role)
    if failure is not None:
        err.print(failure, style=theme.ERROR, soft_wrap=True)
        return
    err.print(f"{role.value} engine ready.", style=theme.MUTED)
    notices = size_unknown_notices(role)
    if warnings_reach_terminal():
        return  # the log already printed the sentences
    for notice in notices:
        err.print(notice, style=theme.WARNING, soft_wrap=True)


def announce_retrieval_query(query: str) -> None:
    """Print the "Searching for: <query>" stderr line for a rewritten follow-up."""
    line = SEARCHING_FOR.format(query=query)
    PlainConsole(stderr=True).print(line, style=theme.MUTED, soft_wrap=True)


def announce_degraded(warnings: Iterable[HealthWarning]) -> None:
    """Print one stderr line per failed search step."""
    err = PlainConsole(stderr=True)
    for warning in warnings:
        err.print(warning.line, style=theme.WARNING, soft_wrap=True)


def _chat_warm_error(role: object) -> str | None:
    """The chat warm-up's recorded failure, or None when it did not fail.

    Read from the warm tracker rather than re-probing readiness: llama-swap can
    report a freshly loaded model as not-yet-running, which would turn a healthy
    engine into a spurious failure line.
    """
    from lilbee.app.services import get_services
    from lilbee.providers.roles import WorkerRole
    from lilbee.providers.warm_progress import WarmPhase

    if role is not WorkerRole.CHAT:
        return None
    snapshot = get_services().provider.warm_progress()
    if snapshot is None or snapshot.phase is not WarmPhase.ERROR:
        return None
    return snapshot.error or "The chat model did not finish loading."


_LABEL_WIDTH = len("Chat model:")


def _label_line(label: str, value: object) -> Text:
    """An aligned ``Label: value`` line with *value* as literal text."""
    gap = " " * max(1, _LABEL_WIDTH - len(label))
    return Text.assemble((f"{label}:", theme.LABEL), gap, str(value))


def _index_lines(index: IndexStatus) -> Iterator[Text]:
    """The lines that describe the persisted index: its embedder, and any drift from cfg."""
    yield _label_line("Index built with", f"{index.embedding_model} ({index.embedding_dim} dims)")
    if index.engine_mismatch is not None:
        yield _label_line("Index mismatch", index.engine_mismatch)
    if index.chunk_drift:
        yield _label_line("Rebuild advised", rebuild_advice(index.chunk_drift))


def render_status_result(status: StatusResult) -> Generator[RenderableType, None, None]:
    """Yield Rich renderables for a :class:`StatusResult`."""
    yield _label_line("Documents", status.config.documents_dir)
    yield _label_line("Database", status.config.data_dir)
    yield _label_line("Chat model", status.config.chat_model)
    yield _label_line("Embeddings", status.config.embedding_model)
    yield from (_label_line("Warning", full_text(w.line)) for w in status.warnings)
    yield _label_line("Chunk size", f"{status.config.chunk_size} tokens")
    if status.index is not None:
        yield from _index_lines(status.index)
    vision = status.config.vision_model or "(disabled)"
    reranker = status.config.reranker_model or "(disabled)"
    yield _label_line("Vision", vision)
    yield _label_line("Reranker", reranker)
    for served in status.serving:
        yield _label_line(
            f"{served.role.value.capitalize()} engine",
            full_text(served.notice or f"{served.engine} {served.version}"),
        )
    if status.chat_ctx is not None:
        yield _label_line(
            "Chat context", chat_ctx_display(status.chat_ctx, status.chat_ctx_steps or [])
        )
    yield _label_line(SCANNED_PAGES_LABEL, status.ocr_note)
    if status.entities is not None:
        names = ", ".join(status.entities.types) or "schema pending (induced on next sync)"
        yield _label_line("Entities", f"{status.entities.rows} entities extracted ({names})")
    yield ""

    if status.skipped:
        held = Table(title="Held out of the index")
        held.add_column("File", style=theme.ACCENT)
        held.add_column("Reason", style=theme.MUTED)
        for skipped in status.skipped:
            name = strip_control_characters(skipped.filename)
            held.add_row(Text(name), Text(full_text(skipped.reason)))
        yield held
        hidden = status.skipped_total - len(status.skipped)
        more = f" ({hidden} more not shown)" if hidden > 0 else ""
        yield styled(
            (str(status.skipped_total), theme.LABEL),
            f" held out{more}; 'lilbee sync --retry-skipped' retries failed files",
        )
        yield ""

    yield from _render_partly_read(status)

    if not status.document_count:
        yield NO_DOCUMENTS_MESSAGE
        return

    table = Table(title="Newest Documents")
    table.add_column("File", style=theme.ACCENT)
    table.add_column("Hash", style=theme.MUTED, max_width=12)
    table.add_column("Chunks", justify="right")
    table.add_column("Ingested", style=theme.MUTED)
    for s in status.sources:
        table.add_row(
            Text(strip_control_characters(s.filename)),
            s.file_hash,
            str(s.chunk_count),
            s.ingested_at,
        )
    yield table
    yield styled(
        "\n",
        (str(status.document_count), theme.LABEL),
        " documents, ",
        (str(status.total_chunks), theme.LABEL),
        " chunks",
    )
    if status.source_kinds:
        kinds = ", ".join(f"{kind} {count}" for kind, count in sorted(status.source_kinds.items()))
        yield _label_line("Kinds", kinds)
    yield styled(
        f"Showing the newest {len(status.sources)}. ",
        "Run 'lilbee status --list-sources' to list every document.",
    )


def print_source_listing() -> None:
    """Print every indexed document, one line each, holding one batch in memory at most."""
    from lilbee.app.services import get_services

    for head in get_services().store.iter_source_heads():
        print(json.dumps(head) if cfg.json_mode else strip_control_characters(head["filename"]))


def _render_partly_read(status: StatusResult) -> Generator[RenderableType, None, None]:
    """Yield the table of indexed sources with pages whose OCR failed, when there are any."""
    if not status.partly_read:
        return
    table = Table(title=PARTLY_READ_TITLE)
    table.add_column(PARTLY_READ_FILE_COLUMN, style=theme.ACCENT)
    table.add_column(PARTLY_READ_PAGES_COLUMN, style=theme.MUTED)
    for source in status.partly_read:
        table.add_row(
            Text(strip_control_characters(source.name)),
            Text("\n".join(failed_page_messages(source.pages))),
        )
    yield table
    shown = len(status.partly_read)
    more = f" ({shown} of {status.partial_total} shown)" if status.partial_total > shown else ""
    yield styled((str(status.partial_total), theme.LABEL), PARTLY_READ_RETRY_HINT.format(more=more))
    yield ""


def render_status(con: PlainConsole) -> None:
    """Print status info (documents, paths, chunk counts)."""
    from lilbee.app.status import gather_status

    for renderable in render_status_result(gather_status()):
        con.print(renderable)


NAME_TAKEN_WARNING = "The name {name} is taken by another source (use --force to overwrite)."
"""Said when a label belongs to a different source, the one case --force fixes.

The TUI states the same thing in its own words (``messages.CMD_ADD_NAME_TAKEN``);
the two surfaces do not share a string because ``cli.tui.messages`` pulls the
fleet and wiki import chains that a plain CLI command has no reason to pay for.
"""
CONTAINS_SOURCE = "contains a source lilbee already indexes, not added: {names}"
"""Said of a directory that is the parent of a registered source; its other files stay out."""
NOW_INCLUDES = "{parent} now includes {children}"
"""Said of a new source that took in the registered sources inside it."""
SEARCHING_FOR = "Searching for: {query}"
"""The stderr line ``ask`` prints when retrieval ran on a rewritten follow-up."""
PARTLY_READ_RETRY_HINT = " partly read{more}; 'lilbee sync --retry-skipped' reads them again"
"""Follows the count under the partly read table of ``status``."""
NO_DOCUMENTS_MESSAGE = (
    "No documents indexed. Drop files into the documents directory and run 'lilbee sync'."
)
"""The line ``status`` and ``topics`` print when the store holds no documents."""
GRAPH_NOT_BUILT_MESSAGE = "Concept graph not built yet. Run 'lilbee sync' to build it."
"""The line ``topics`` prints when documents are indexed and the concept graph is missing."""


def _printed(detail: object) -> str:
    """The full text of *detail*, an error or a string, redacted for the terminal."""
    # A caller passes the error itself or its text.
    return redact_output(full_text(detail) if isinstance(detail, str) else str(detail))


def print_prefixed(con: PlainConsole, prefix: str, detail: object, *, style: str) -> None:
    """Print *prefix* in *style*, then *detail* as redacted literal text (never markup)."""
    con.print(Text.assemble((prefix, style), _printed(detail)), soft_wrap=True)


def print_error_text(con: PlainConsole, detail: object, *, style: str = theme.ERROR) -> None:
    """Print *detail* as redacted literal text in *style* (never markup)."""
    con.print(Text(_printed(detail), style=style), soft_wrap=True)


def register_paths(
    paths: list[Path],
    con: PlainConsole,
    *,
    force: bool = False,
) -> RegisterResult:
    """Register *paths* as source roots, reporting what happened to each."""
    result = register_sources(paths, force=force)
    for name in result.name_taken:
        warning = NAME_TAKEN_WARNING.format(name=name)
        print_prefixed(con, "Warning: ", warning, style=theme.WARNING)
    for reason in result.refused:
        print_prefixed(con, "Warning: ", reason, style=theme.WARNING)
    return result


def describe_registration(result: RegisterResult) -> str:
    """One line saying what ``add`` did with the paths it was given.

    A bare count reads as a failure when the answer is "already tracked, and
    the sync below covers it" -- which is what re-adding a source lilbee
    already knows about does.
    """
    parts = []
    if result.registered:
        parts.append(f"Registered {len(result.registered)} source(s)")
    if result.tracked:
        parts.append(f"already tracked: {', '.join(result.tracked)}")
    if result.overlapping_inside:
        parts.append(f"overlaps a registered source: {', '.join(result.overlapping_inside)}")
    if result.containing:
        parts.append(CONTAINS_SOURCE.format(names=", ".join(result.containing)))
    summary = ", ".join(parts) if parts else "Registered 0 source(s)"
    took_in = [
        NOW_INCLUDES.format(parent=parent, children=", ".join(children))
        for parent, children in result.absorbed_into.items()
    ]
    return "; ".join([summary, *took_in])


def add_paths(
    paths: list[Path],
    con: PlainConsole,
    *,
    force: bool = False,
    background: bool = False,
    chat_mode: bool = False,
    sync_status: SyncStatus | None = None,
    run_sync: Callable[[RegisterResult], object] | None = None,
    sync_anyway: bool = False,
) -> None:
    """Register *paths* as source roots and sync (human output).
    When *background* is True (chat ``/add``), sync runs in a background thread
    and this function returns immediately after registering. *run_sync*
    overrides the foreground sync call and receives the registration result
    (the CLI passes a Ctrl+C-cancellable runner); it defaults to a plain
    ``run_main(sync(started_by="lilbee add"))``. The sync runs when a path reached the corpus, or
    when *sync_anyway* says the caller has other new content to index.
    """
    registration = register_paths(paths, con, force=force)
    summary = describe_registration(registration)
    if chat_mode:
        print(summary)
    else:
        con.print(Text(summary, style=theme.MUTED), soft_wrap=True)
    if not (registration.reached_corpus or sync_anyway):
        return

    if background:
        from lilbee.cli.sync import run_sync_background

        run_sync_background(con, chat_mode=chat_mode, sync_status=sync_status)
        return

    result = run_sync(registration) if run_sync is not None else _run_foreground_sync()
    con.print(result)


def _run_foreground_sync() -> object:
    """Run a blocking sync with no cancellation hook (default for non-CLI callers)."""
    from lilbee.data.ingest import sync

    return run_main(sync(started_by="lilbee add"))


def sync_result_to_json(result: object) -> dict:
    """Convert a SyncResult to the JSON output envelope."""
    from lilbee.data.ingest import SyncResult

    if not isinstance(result, SyncResult):
        raise TypeError(f"Expected SyncResult, got {type(result).__name__}")
    return {"command": "sync", **result.model_dump(context=FULL_SIDE)}


def auto_sync(
    con: PlainConsole, run_sync: Callable[[], object], *, background: bool = False
) -> None:
    """Run document sync before queries.
    When *background* is True, sync runs in a background thread and this
    function returns immediately (for chat/REPL).  When False (default),
    *run_sync* (the CLI's Ctrl+C-cancellable runner) blocks until the sync
    completes (for ``lilbee ask``). A sync that cannot lock the library is
    skipped with one warning in the log and one notice on stderr, and the
    caller goes on to its query.
    """
    if background:
        from lilbee.cli.sync import run_sync_background

        run_sync_background(con)
        return

    from lilbee.cli.sync import _format_sync_summary
    from lilbee.data.ingest import SyncResult

    try:
        result = run_sync()
    except LibraryUnlockableError as exc:
        # The question only reads, so it is answered from the library as it is.
        log.warning(_SYNC_SKIPPED, exc)
        print_prefixed(
            PlainConsole(stderr=True), "Warning: ", _SYNC_SKIPPED % exc, style=theme.WARNING
        )
        return
    except RuntimeError as exc:
        if cfg.json_mode:
            json_output({"error": str(exc)})
        else:
            print_prefixed(con, "Error: ", exc, style=theme.ERROR)
        raise SystemExit(1) from None
    # The sync runner is typed to return object; narrow it before reading counts.
    if not isinstance(result, SyncResult):
        raise TypeError(f"Expected SyncResult, got {type(result).__name__}")
    summary = _format_sync_summary(
        len(result.added),
        len(result.updated),
        len(result.removed),
        len(result.failed),
        len(result.skipped),
    )
    if summary:
        con.print(f"Synced: {summary}", style=theme.MUTED)
