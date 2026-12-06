"""Sync, rebuild, add, chunks, and remove commands."""

from __future__ import annotations

import asyncio
import functools
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import typer
from rich.text import Text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    from lilbee.data.ingest import SyncResult
    from lilbee.data.store.types import RemoveResult
    from lilbee.runtime.console import PlainConsole
    from lilbee.runtime.progress import DetailedProgressCallback

from lilbee.app.ingest import (
    LIBRARY_REFUSALS,
    AddRollback,
    RegisterResult,
    expand_remove_targets,
    iter_removable_names,
    leave_as_cancel,
    register_sources,
    removable_among,
    remove_documents_durably,
)
from lilbee.app.search import clean_results
from lilbee.app.services import get_services
from lilbee.cli import theme
from lilbee.cli.app import (
    apply_overrides,
    console,
    data_dir_option,
    global_option,
)
from lilbee.cli.commands._shared import (
    CHUNK_PREVIEW_LEN,
    MAX_FAILURES_SHOWN,
    fail_json_or_raise,
)
from lilbee.cli.commands.analyze import print_tip_if_shown
from lilbee.cli.commands.crawl_login import crawl_login
from lilbee.cli.helpers import (
    add_paths,
    json_output,
    print_prefixed,
    sync_result_to_json,
)
from lilbee.core.config import cfg
from lilbee.core.config.defaults import MAX_CRAWL_DEPTH, MAX_CRAWL_PAGES
from lilbee.core.config.enums import OcrMode
from lilbee.core.text import strip_control_characters
from lilbee.crawler import is_url
from lilbee.crawler.models import NO_LOGIN, CrawlLogin
from lilbee.crawler.url_filter import without_userinfo
from lilbee.providers.base import ProviderError
from lilbee.runtime.asyncio_loop import run_interruptible
from lilbee.runtime.cancellation import (
    INTERRUPTED_EXIT_STATUS,
    CancelSignal,
    SignalFlag,
    sigint_cancel,
)

_SYNC_CANCELLED_MESSAGE = "Sync cancelled."

_ocr_option = typer.Option(
    None,
    "--ocr",
    help=(
        "Scanned pages for this run: auto reads each page without usable text and keeps "
        "the text of every other page; all reads every page of every file; off skips them. "
        "Leave it out to use the ocr setting."
    ),
)
_retry_skipped_option = typer.Option(
    False,
    "--retry-skipped",
    help=(
        "Retry files that failed on a previous sync, and read partly read files again "
        "(releases the records of failed files)."
    ),
)
_prune_ignored_option = typer.Option(
    False,
    "--prune-ignored",
    help="Also drop indexed documents a .lilbeeignore now excludes. Source files are kept.",
)
_ocr_timeout_option = typer.Option(
    None,
    "--ocr-timeout",
    help="Per-page timeout in seconds for vision OCR (default: 300, 0 = no limit).",
)


def _apply_ocr_overrides(ocr: OcrMode | None, ocr_timeout: float | None) -> None:
    """Apply --ocr and --ocr-timeout CLI overrides to config.

    The CLI is a single-shot, single-process invocation, so mutating the global
    cfg here is safe (it mirrors ``apply_overrides`` for the data dir). The
    daemon-shared per-request OCR override uses a ContextVar instead; see
    ``temporary_ocr_config``.
    """
    if ocr is not None:
        cfg.ocr = ocr
    if ocr_timeout is not None:
        cfg.ocr_timeout = ocr_timeout


_paths_argument = typer.Argument(
    ...,
    help="Files, directories, or URLs to add to the knowledge base.",
)

_force_option = typer.Option(False, "--force", "-f", help="Overwrite existing files.")
_max_cpus_option = typer.Option(
    None,
    "--max-cpus",
    min=1,
    help="Cap the workers used to discover and hash files. Unset = auto (all available cores).",
)
_processes_option = typer.Option(
    None,
    "--processes",
    min=0,
    help=(
        "Ingest worker processes, one GPU each: N explicit, 0 = auto (one per card),"
        " 1 = this process only."
    ),
)
_crawl_option = typer.Option(
    False,
    "--crawl",
    help="Recursively crawl URLs (whole site by default; see --depth and --max-pages).",
)
_depth_option = typer.Option(
    None,
    "--depth",
    min=0,
    max=MAX_CRAWL_DEPTH,
    help=(
        "Cap link-follow depth for --crawl. Unset = unbounded; 0 = single URL only; "
        f"at most {MAX_CRAWL_DEPTH}."
    ),
)
_max_pages_option = typer.Option(
    None,
    "--max-pages",
    min=0,
    max=MAX_CRAWL_PAGES,
    help=(
        "Cap pages for --crawl. Unset = protective default; 0 = unlimited; "
        f"N = hard cap, at most {MAX_CRAWL_PAGES}."
    ),
)
_include_subdomains_option = typer.Option(
    False,
    "--include-subdomains",
    help=(
        "Allow --crawl to follow links into sibling subdomains of the start "
        "host (e.g. en.wikipedia.org plus af.wikipedia.org). Default scopes "
        "the crawl to the exact start host only."
    ),
)

_authorization_option = typer.Option(
    "",
    "--authorization",
    help="Authorization header value sent to the one host of the URLs, e.g. 'Bearer <token>'.",
)
_username_option = typer.Option(
    "", "--username", help="Basic-auth username sent to the one host of the URLs."
)
_password_option = typer.Option("", "--password", help="Basic-auth password sent with --username.")
_cookie_option = typer.Option(
    "",
    "--cookie",
    help="Cookie header value sent to the one host of the URLs, e.g. 'session=<id>'.",
)


def _partition_inputs(inputs: list[str]) -> tuple[list[Path], list[str]]:
    """Split inputs into file paths and URLs."""
    paths: list[Path] = []
    urls: list[str] = []
    for inp in inputs:
        if is_url(inp):
            urls.append(inp)
        else:
            paths.append(Path(inp))
    return paths, urls


@dataclass(frozen=True)
class _FailedSource:
    """A requested URL that added nothing, and why."""

    url: str
    reason: str


@dataclass
class _CrawlOutcome:
    """The pages the crawls of one add saved, the URLs that failed, and the pages that failed."""

    saved: list[Path] = field(default_factory=list)
    failed: list[_FailedSource] = field(default_factory=list)
    page_failures: list[_FailedSource] = field(default_factory=list)

    def record(
        self,
        url: str,
        crawl_one: Callable[[], list[Path]],
        page_failures: list[_FailedSource],
        crawled: dict[str, int],
    ) -> list[Path]:
        """Crawl the seed shown as *url* with *crawl_one*; keep its pages, or its failure.

        *url* failed when its address is refused (ValueError), when its crawl cannot start
        (RuntimeError), or when it saved no page and every page its crawl counted failed.
        Any other failed page lands in ``page_failures``.
        """
        try:
            paths = crawl_one()
        except (ValueError, RuntimeError) as exc:
            self.failed.append(_FailedSource(url, f"{url}: {exc}"))
            return []
        self.saved.extend(paths)
        if page_failures and not paths and len(page_failures) >= crawled.get("n", 0):
            reason = "\n".join(f"{page.url}: {page.reason}" for page in page_failures)
            self.failed.append(_FailedSource(url, reason))
        else:
            self.page_failures.extend(page_failures)
        return paths


def _crawl_urls_blocking(
    urls: list[str],
    *,
    crawl: bool,
    depth: int | None,
    max_pages: int | None,
    cancel_event: SignalFlag,
    include_subdomains: bool = False,
    login: CrawlLogin = NO_LOGIN,
) -> _CrawlOutcome:
    """Crawl each URL in turn, sending *login* to the one host of *urls*; a set *cancel_event*
    raises a cancel.

    A URL whose address is refused, or whose crawl saved nothing and failed on every page,
    is a failed source; the next URL is still crawled.
    """
    from rich.progress import SpinnerColumn, TaskID

    from lilbee.crawler import crawl_and_save
    from lilbee.runtime.progress import (
        CrawlDoneEvent,
        CrawlPageEvent,
        CrawlPageFailedEvent,
        EventType,
        ProgressEvent,
    )
    from lilbee.runtime.progress.columns import literal_text_column

    effective_depth, effective_pages = (depth, max_pages) if crawl else (0, None)

    from lilbee.runtime.console import PlainConsole, live_progress

    err_console = PlainConsole(stderr=True)
    outcome = _CrawlOutcome()
    with live_progress(
        SpinnerColumn(),
        literal_text_column("{task.description}"),
        transient=True,
        console=err_console,
        disable=cfg.json_mode,
    ) as progress:
        for url in urls:
            shown = without_userinfo(url)
            ptask = progress.add_task(f"Crawling {shown}...", total=None)
            crawled: dict[str, int] = {}
            failures: list[_FailedSource] = []

            def _make_callback(
                _t: TaskID = ptask,
                _crawled: dict[str, int] = crawled,
                _failures: list[_FailedSource] = failures,
            ) -> DetailedProgressCallback:
                def on_progress(event_type: EventType, data: ProgressEvent) -> None:
                    if event_type == EventType.CRAWL_PAGE:
                        if not isinstance(data, CrawlPageEvent):
                            raise TypeError(f"Expected CrawlPageEvent, got {type(data).__name__}")
                        total_str = str(data.total) if data.total > 0 else "?"
                        progress.update(
                            _t,
                            description=f"Crawled {data.current}/{total_str}: {data.url}",
                        )
                    elif event_type == EventType.CRAWL_DONE and isinstance(data, CrawlDoneEvent):
                        _crawled["n"] = data.pages_crawled
                    elif event_type == EventType.CRAWL_PAGE_FAILED and isinstance(
                        data, CrawlPageFailedEvent
                    ):
                        _failures.append(_FailedSource(data.url, data.reason))

                return on_progress

            paths = outcome.record(
                shown,
                functools.partial(
                    _run_crawl_with_signal_cancel,
                    url,
                    depth=effective_depth,
                    max_pages=effective_pages,
                    on_progress=_make_callback(),
                    cancel_event=cancel_event,
                    crawl_and_save=crawl_and_save,
                    include_subdomains=include_subdomains,
                    login=login,
                ),
                failures,
                crawled,
            )
            progress.update(ptask, description=f"Done: {shown} ({len(paths)} pages)")
            # No explicit cap given and the crawl filled the protective default:
            # tell the user how to go unlimited without editing settings.
            default_cap = cfg.crawl_max_pages or cfg.crawl_safety_max_pages
            if crawl and max_pages is None and crawled.get("n", 0) >= default_cap:
                err_console.print(
                    f"Stopped at the default {default_cap}-page limit; "
                    f"pass --max-pages 0 to crawl unlimited (or --max-pages N for a higher cap).",
                )
    return outcome


def _run_crawl_with_signal_cancel(
    url: str,
    *,
    depth: int | None,
    max_pages: int | None,
    on_progress: DetailedProgressCallback,
    cancel_event: SignalFlag,
    crawl_and_save: Callable[..., Awaitable[list[Path]]],
    include_subdomains: bool = False,
    login: CrawlLogin = NO_LOGIN,
) -> list[Path]:
    """Crawl one URL on its own event loop; a crawl that ends under a set cancel raises it."""
    result: list[Path] = run_interruptible(
        crawl_and_save(
            url,
            depth=depth,
            max_pages=max_pages,
            on_progress=on_progress,
            cancel=cancel_event,
            include_subdomains=include_subdomains,
            login=login,
        ),
        cancel_event,
    )
    # A cancelled crawl returns the pages it saved; the command still stops here.
    if cancel_event.is_set():
        raise asyncio.CancelledError
    return result


def _cancellable_progress(
    cancel_event: CancelSignal, chain: DetailedProgressCallback
) -> DetailedProgressCallback:
    """Wrap *chain* so a set *cancel_event* aborts the in-flight file cooperatively.

    The ingest pipeline and the per-page vision OCR loop both call the progress
    callback between units of work; raising :class:`TaskCancelledError` there is
    the established cooperative-cancel signal, so a Ctrl+C stops a long OCR
    between pages instead of after the whole document.
    """
    from lilbee.runtime.cancellation import TaskCancelledError

    def _callback(event_type: object, data: object) -> None:
        if cancel_event.is_set():
            raise TaskCancelledError
        chain(event_type, data)  # type: ignore[arg-type]

    return _callback


def _exit_cancelled(
    rollback: AddRollback, nothing_dropped: str = _SYNC_CANCELLED_MESSAGE
) -> NoReturn:
    """Report a cancelled command and exit with the Ctrl+C status."""
    message = rollback.message(nothing_dropped)
    if cfg.json_mode:
        payload: dict[str, object] = {"error": message}
        if rollback.not_added:
            payload["not_added"] = rollback.not_added
        if rollback.absorbed_into:
            payload["copied"] = list(rollback.absorbed_into)
            payload["absorbed"] = [
                label for labels in rollback.absorbed_into.values() for label in labels
            ]
        json_output(payload)
    else:
        console.print(Text(message, style=theme.WARNING))
    raise SystemExit(INTERRUPTED_EXIT_STATUS) from None


@contextmanager
def _ctrl_c_stops(rollback: AddRollback) -> Iterator[SignalFlag]:
    """Run a command under Ctrl+C and yield the cancel it polls; a stop exits 130 after *rollback*.

    The first Ctrl+C sets the cancel; a second one force-quits a run that never polls it,
    after the rollback and its message.
    """
    with sigint_cancel() as cancel_event:
        try:
            # Only the user's Ctrl+C sets this cancel.
            with leave_as_cancel(rollback, cancel_event, lambda: True):
                yield cancel_event
        except asyncio.CancelledError:
            _exit_cancelled(rollback)


def run_sync_with_signal_cancel(
    *,
    force_rebuild: bool = False,
    retry_skipped: bool = False,
    prune_ignored: bool = False,
    on_progress: DetailedProgressCallback | None = None,
    started_by: str = "lilbee sync",
    analyze_tip: bool = False,
) -> SyncResult:
    """Run ``sync`` under Ctrl+C; a sync it stops ends the command with exit status 130.

    *analyze_tip* prints the analyze tip before the first file is ingested.
    """
    with _ctrl_c_stops(AddRollback()) as cancel_event:
        return _run_sync(
            cancel_event,
            force_rebuild=force_rebuild,
            retry_skipped=retry_skipped,
            prune_ignored=prune_ignored,
            on_progress=on_progress,
            started_by=started_by,
            analyze_tip=analyze_tip,
        )


def _wait_shown_on_stderr(chain: DetailedProgressCallback) -> DetailedProgressCallback:
    """Wrap *chain* so the notice of a sync that waits for another prints to stderr.

    stderr keeps stdout to the one JSON document in JSON mode.
    """
    from lilbee.runtime.console import PlainConsole
    from lilbee.runtime.progress import EventType, ProgressEvent, SyncWaitEvent

    err = PlainConsole(stderr=True)

    def _callback(event_type: EventType, data: ProgressEvent) -> None:
        if event_type == EventType.SYNC_WAIT and isinstance(data, SyncWaitEvent):
            err.print(data.message, style=theme.MUTED, soft_wrap=True)
        chain(event_type, data)

    return _callback


def _tip_before_first_file(chain: DetailedProgressCallback) -> DetailedProgressCallback:
    """Wrap *chain* so the analyze tip prints once, as the first file starts to ingest.

    The sync has scanned the library by then, so a sync with nothing to ingest
    never starts a file and prints no tip. A multi-GPU sync reports batch progress
    in place of per-file starts, so either event counts.
    """
    from lilbee.runtime.progress import EventType, ProgressEvent

    shown = False

    def _callback(event_type: EventType, data: ProgressEvent) -> None:
        nonlocal shown
        if event_type in (EventType.FILE_START, EventType.BATCH_PROGRESS) and not shown:
            shown = True
            print_tip_if_shown(cfg.data_root, above_live_display=True)
        chain(event_type, data)

    return _callback


def default_progress(con: PlainConsole) -> DetailedProgressCallback:
    """Print plain progress lines to *con* when the live bar cannot draw (piped output).

    A terminal has the live bar for files, and gets a line per backfill batch after it
    closes. JSON mode keeps stdout to the one document.
    """
    from lilbee.cli.sync import concept_progress_printer, piped_progress_printer
    from lilbee.runtime.progress import noop_callback

    if cfg.json_mode:
        return noop_callback
    if console.is_terminal:
        return concept_progress_printer(con)
    return piped_progress_printer(con)


def _run_sync(
    cancel_event: SignalFlag,
    *,
    force_rebuild: bool = False,
    retry_skipped: bool = False,
    prune_ignored: bool = False,
    on_progress: DetailedProgressCallback | None = None,
    before_sync: Callable[[], None] | None = None,
    started_by: str,
    analyze_tip: bool = False,
) -> SyncResult:
    """Run ``sync`` on its own event loop; it polls *cancel_event* between files and pages.

    *before_sync* runs once the eager warm is off, before the sync starts. *started_by*
    names the command for the notice of a sync that waits for this one. *analyze_tip*
    prints the analyze tip as the first file starts to ingest, and never for a sync
    with nothing to ingest.
    """
    from lilbee.data.ingest import sync

    # Batch ingest is a headless one-shot: skip the eager warm so services init
    # doesn't spawn every role. With lazy per-role spawn, the sync brings up only
    # the embed server (plus vision/chat if those steps actually run), instead of
    # holding an idle chat server's VRAM for the whole build.
    cfg.worker_pool_eager_start = False
    if before_sync is not None:
        before_sync()

    chain = on_progress or default_progress(console)
    if analyze_tip:
        chain = _tip_before_first_file(chain)
    callback = _cancellable_progress(cancel_event, _wait_shown_on_stderr(chain))
    return run_interruptible(
        sync(
            force_rebuild=force_rebuild,
            quiet=cfg.json_mode,
            on_progress=callback,
            cancel=cancel_event,
            retry_skipped=retry_skipped,
            prune_ignored=prune_ignored,
            started_by=started_by,
        ),
        cancel_event,
    )


def _exit_if_failed(result: object) -> None:
    """Exit 1 when a sync failed a file, held out failed files, or met another embedder's index.

    Call it after printing, so the result names the failed files or the rebuild advice.
    """
    from lilbee.data.ingest import SyncResult

    if isinstance(result, SyncResult) and (
        result.has_failures() or result.index_mismatch is not None
    ):
        raise SystemExit(1)


def sync_cmd(
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
    ocr: OcrMode | None = _ocr_option,
    ocr_timeout: float | None = _ocr_timeout_option,
    retry_skipped: bool = _retry_skipped_option,
    prune_ignored: bool = _prune_ignored_option,
    max_cpus: int | None = _max_cpus_option,
    processes: int | None = _processes_option,
) -> None:
    """Manually trigger document sync."""
    from lilbee.data.ingest import SyncResult

    apply_overrides(data_dir=data_dir, use_global=use_global)
    _apply_ocr_overrides(ocr, ocr_timeout)
    if max_cpus is not None:
        cfg.ingest_workers = max_cpus
    if processes is not None:
        cfg.ingest_processes = processes

    try:
        result = run_sync_with_signal_cancel(
            retry_skipped=retry_skipped,
            prune_ignored=prune_ignored,
            started_by="lilbee sync",
            analyze_tip=True,
        )
    except (RuntimeError, ProviderError) as exc:
        if cfg.json_mode:
            json_output({"error": str(exc)})
            raise SystemExit(1) from None
        print_prefixed(console, "Error: ", exc, style=theme.ERROR)
        raise SystemExit(1) from None
    except (ValueError, OSError) as exc:
        fail_json_or_raise(exc)
    if not isinstance(result, SyncResult):
        raise TypeError(f"Expected SyncResult, got {type(result).__name__}")
    if cfg.json_mode:
        json_output(sync_result_to_json(result))
    else:
        console.print(result)
    _exit_if_failed(result)


def rebuild_failure_message(failed: list[str]) -> str:
    """The failed-file report of a rebuild: how many, which, and what to do next."""
    shown = ", ".join(failed[:MAX_FAILURES_SHOWN])
    if len(failed) > MAX_FAILURES_SHOWN:
        shown += f" and {len(failed) - MAX_FAILURES_SHOWN} more"
    noun = "document" if len(failed) == 1 else "documents"
    return (
        f"{len(failed)} {noun} failed to ingest: {shown}. "
        "They keep their earlier chunks. Fix the cause, then run `lilbee rebuild` again."
    )


def rebuild_or_raise() -> SyncResult:
    """Re-ingest every document in place; raises RuntimeError on a refused rebuild."""
    from lilbee.data.ingest import SyncResult

    result = run_sync_with_signal_cancel(force_rebuild=True, started_by="lilbee rebuild")
    # untyped return: run_sync_with_signal_cancel returns object to avoid a heavy top-level import
    if not isinstance(result, SyncResult):
        raise TypeError(f"Expected SyncResult, got {type(result).__name__}")
    return result


def run_rebuild() -> SyncResult:
    """Re-ingest every document in place; a refused rebuild exits 1 with its reason."""
    try:
        return rebuild_or_raise()
    except (RuntimeError, ProviderError) as exc:
        if cfg.json_mode:
            json_output({"error": str(exc)})
            raise SystemExit(1) from None
        print_prefixed(console, "Error: ", exc, style=theme.ERROR)
        raise SystemExit(1) from None
    except (ValueError, OSError) as exc:
        fail_json_or_raise(exc)


def rebuild(
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
    ocr: OcrMode | None = _ocr_option,
    ocr_timeout: float | None = _ocr_timeout_option,
    max_cpus: int | None = _max_cpus_option,
    processes: int | None = _processes_option,
) -> None:
    """Re-ingest everything from documents/ over the index; a failed file exits 1."""
    apply_overrides(data_dir=data_dir, use_global=use_global)
    _apply_ocr_overrides(ocr, ocr_timeout)
    if max_cpus is not None:
        cfg.ingest_workers = max_cpus
    if processes is not None:
        cfg.ingest_processes = processes
    result = run_rebuild()
    if cfg.json_mode:
        payload: dict[str, Any] = {
            "command": "rebuild",
            "ingested": len(result.added),
            "failed": len(result.failed),
            **result.model_dump(include={"partial", "reasons"}),
        }
        if result.failed:
            payload["error"] = rebuild_failure_message(result.failed)
        json_output(payload)
    else:
        console.print(f"Rebuilt: {len(result.added)} documents ingested")
        if result.partial:
            console.print(result.partial_summary())
        if result.failed:
            print_prefixed(
                console, "Error: ", rebuild_failure_message(result.failed), style=theme.ERROR
            )
    _exit_if_failed(result)


def index(
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Build the search indexes now (vector ANN + full-text).

    Useful before publishing a large index so downloaders get fast search
    without waiting for it to build on first query. Forces the vector index
    even below the auto-build threshold.
    """
    apply_overrides(data_dir=data_dir, use_global=use_global)
    store = get_services().store
    store.ensure_fts_index(force=True)
    store.ensure_scalar_indexes()
    built = store.ensure_vector_index(force=True)
    if cfg.json_mode:
        json_output({"command": "index", "vector_index": built})
        return
    if built:
        console.print("Search indexes built (vector ANN + full-text).")
    else:
        console.print("Full-text index built; vector index needs more chunks.")


def _validate_file_paths(file_paths: list[Path]) -> None:
    """Exit on the first missing path; respects ``cfg.json_mode``."""
    for fp in file_paths:
        if fp.exists():
            continue
        if cfg.json_mode:
            json_output({"error": f"Path not found: {fp}"})
            raise SystemExit(1)
        print_prefixed(console, "Error: ", f"Path not found: {fp}", style=theme.ERROR)
        raise SystemExit(1)


def _crawl_urls_step(
    urls: list[str],
    *,
    crawl: bool,
    depth: int | None,
    max_pages: int | None,
    include_subdomains: bool,
    cancel_event: SignalFlag,
    typed_login: CrawlLogin,
) -> _CrawlOutcome:
    """Crawl URLs; without the crawler extra every URL fails with the install message."""
    if not urls:
        return _CrawlOutcome()
    from lilbee.crawler import crawler_available, crawler_unavailable_message

    if not crawler_available():
        message = crawler_unavailable_message()
        return _CrawlOutcome(failed=[_FailedSource(without_userinfo(url), message) for url in urls])
    try:
        login = crawl_login(urls, typed_login)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    outcome = _crawl_urls_blocking(
        urls,
        crawl=crawl,
        depth=depth,
        max_pages=max_pages,
        cancel_event=cancel_event,
        include_subdomains=include_subdomains,
        login=login,
    )
    if not cfg.json_mode:
        console.print(
            f"Crawled {len(outcome.saved)} page(s) from {len(urls)} URL(s)",
            style=theme.MUTED,
        )
        _print_page_failures(outcome.page_failures)
    return outcome


def _print_page_failures(page_failures: list[_FailedSource]) -> None:
    """List the pages a crawl did not save, one per line, after the saved-page count."""
    if not page_failures:
        return
    console.print(f"{len(page_failures)} page(s) were not saved:", style=theme.WARNING)
    for page in page_failures[:MAX_FAILURES_SHOWN]:
        console.print(f"  {page.url}: {page.reason}", style=theme.WARNING, soft_wrap=True)
    hidden = len(page_failures) - MAX_FAILURES_SHOWN
    if hidden > 0:
        console.print(f"  and {hidden} more; --json lists them all", style=theme.WARNING)


def _failed_reasons(failed: list[_FailedSource]) -> str:
    """The distinct failure reasons of *failed*, one per line."""
    return "\n".join(dict.fromkeys(source.reason for source in failed))


def _failed_json(failed: list[_FailedSource]) -> list[dict[str, str]]:
    return [{"url": s.url, "reason": s.reason} for s in failed]


def _report_failed_sources(
    payload: dict | None, failed: list[_FailedSource], page_failures: list[_FailedSource]
) -> None:
    """Print the add result with each failed source's reason; exit 1 when a source failed.

    The JSON result lists the pages that failed inside a crawl that still saved others.
    """
    if payload is not None:
        if page_failures:
            payload["failed_pages"] = _failed_json(page_failures)
        if failed:
            payload["error"] = _failed_reasons(failed)
            payload["failed"] = _failed_json(failed)
        json_output(payload)
    elif failed:
        console.print(_failed_reasons(failed), style=theme.ERROR, soft_wrap=True)
    if failed:
        raise SystemExit(1)


def _report_add_error(
    exc: Exception,
    failed: list[_FailedSource],
    page_failures: list[_FailedSource],
) -> NoReturn:
    """Report the failed sources, then the error that stopped the add; exit 1."""
    if cfg.json_mode:
        payload: dict = {"error": str(exc)}
        if page_failures:
            payload["failed_pages"] = _failed_json(page_failures)
        if failed:
            payload["failed"] = _failed_json(failed)
        json_output(payload)
        raise SystemExit(1) from None
    if failed:
        console.print(_failed_reasons(failed), style=theme.ERROR, soft_wrap=True)
    print_prefixed(console, "Error: ", exc, style=theme.ERROR)
    raise SystemExit(1) from None


def _add_json_mode(
    file_paths: list[Path],
    crawled_paths: list[Path],
    *,
    force: bool,
    run_sync: Callable[[RegisterResult], object],
) -> dict:
    """Run the JSON-mode finish: register roots, sync, return the one structured result."""
    reg_result = RegisterResult()
    if file_paths:
        reg_result = register_sources(file_paths, force=force)
    # A sync is a whole-vault pass; run it only when something named reached the corpus.
    result = run_sync(reg_result) if reg_result.reached_corpus or crawled_paths else None
    return {
        "command": "add",
        "copied": reg_result.registered,
        "name_taken": reg_result.name_taken,
        "overlapping": reg_result.overlapping,
        "absorbed": reg_result.absorbed,
        "tracked": reg_result.tracked,
        "refused": reg_result.refused,
        "crawled": len(crawled_paths),
        "sync": None if result is None else sync_result_to_json(result),
    }


def _register_and_sync(
    file_paths: list[Path],
    crawled_paths: list[Path],
    *,
    force: bool,
    cancel_event: SignalFlag,
    rollback: AddRollback,
    sync_results: list[object],
) -> dict | None:
    """Register the files and sync; returns the JSON result, or None after human output.

    Each sync result lands in *sync_results*, so the caller can set the exit code after output.
    """

    def _sync(registration: RegisterResult) -> object:
        rollback.absorbed_into = registration.absorbed_into
        result = _run_sync(
            cancel_event,
            before_sync=lambda: rollback.registered(registration, cancel_event),
            started_by="lilbee add",
            analyze_tip=True,
        )
        sync_results.append(result)
        return result

    if cfg.json_mode:
        return _add_json_mode(file_paths, crawled_paths, force=force, run_sync=_sync)
    if file_paths:
        # Crawled pages are new content even when no file reached the corpus.
        add_paths(
            file_paths,
            console,
            force=force,
            run_sync=_sync,
            sync_anyway=bool(crawled_paths),
        )
    elif crawled_paths:
        console.print(_sync(RegisterResult()))
    return None


def add(
    paths: list[str] = _paths_argument,
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
    force: bool = _force_option,
    ocr: OcrMode | None = _ocr_option,
    ocr_timeout: float | None = _ocr_timeout_option,
    crawl: bool = _crawl_option,
    depth: int | None = _depth_option,
    max_pages: int | None = _max_pages_option,
    include_subdomains: bool = _include_subdomains_option,
    authorization: str = _authorization_option,
    username: str = _username_option,
    password: str = _password_option,
    cookie: str = _cookie_option,
    max_cpus: int | None = _max_cpus_option,
    processes: int | None = _processes_option,
) -> None:
    """Link files or crawl URLs into the knowledge base and ingest them."""
    apply_overrides(data_dir=data_dir, use_global=use_global)
    # Registration reads the store before the sync starts. The first services
    # init must not warm a chat model that an add never uses.
    cfg.worker_pool_eager_start = False
    _apply_ocr_overrides(ocr, ocr_timeout)
    try:
        typed_login = CrawlLogin(authorization, username, password, cookie)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    if max_cpus is not None:
        cfg.ingest_workers = max_cpus
    if processes is not None:
        cfg.ingest_processes = processes

    file_paths, urls = _partition_inputs(paths)

    rollback = AddRollback(paths=file_paths, at_sync=False)
    outcome = _CrawlOutcome()
    sync_results: list[object] = []
    try:
        _validate_file_paths(file_paths)
        with _ctrl_c_stops(rollback) as cancel_event:
            outcome = _crawl_urls_step(
                urls,
                crawl=crawl,
                depth=depth,
                max_pages=max_pages,
                include_subdomains=include_subdomains,
                cancel_event=cancel_event,
                typed_login=typed_login,
            )
            payload = _register_and_sync(
                file_paths,
                outcome.saved,
                force=force,
                cancel_event=cancel_event,
                rollback=rollback,
                sync_results=sync_results,
            )
            # An add that ends before its sync under a Ctrl+C still stops; a sync
            # that returned has finished, and its result stands.
            if cancel_event.is_set() and not rollback.at_sync:
                raise asyncio.CancelledError
    except (RuntimeError, ProviderError) as exc:
        _report_add_error(exc, outcome.failed, outcome.page_failures)
    except (ValueError, OSError) as exc:
        if cfg.json_mode:
            _report_add_error(exc, outcome.failed, outcome.page_failures)
        raise
    _report_failed_sources(payload, outcome.failed, outcome.page_failures)
    for result in sync_results:
        _exit_if_failed(result)


_chunks_source_argument = typer.Argument(..., help="Source name to inspect chunks for.")


def chunks(
    source: str = _chunks_source_argument,
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Show chunks a document was split into (useful for debugging retrieval)."""
    apply_overrides(data_dir=data_dir, use_global=use_global)

    store = get_services().store
    known = {s["filename"] for s in store.get_sources()}
    if source not in known:
        if cfg.json_mode:
            json_output({"error": f"Source not found: {source}"})
            raise SystemExit(1)
        print_prefixed(console, "Source not found: ", source, style=theme.ERROR)
        raise SystemExit(1)

    raw_chunks = store.get_chunks_by_source(source)
    cleaned = sorted(
        clean_results(raw_chunks),
        key=lambda c: c.get("chunk_index", 0),
    )

    if cfg.json_mode:
        json_output({"command": "chunks", "source": source, "chunks": cleaned})
        return

    console.print(
        Text.assemble(
            (str(len(cleaned)), theme.LABEL),
            " chunks from ",
            (strip_control_characters(source), theme.ACCENT),
            "\n",
        ),
        soft_wrap=True,
    )
    for c in cleaned:
        idx = c.get("chunk_index", "?")
        chunk_text = strip_control_characters(c.get("chunk", ""), keep_lines=True)
        preview = chunk_text[:CHUNK_PREVIEW_LEN]
        if len(chunk_text) > CHUNK_PREVIEW_LEN:
            preview += "..."
        console.print(Text.assemble(f"  [{idx}] ", preview), soft_wrap=True)


_remove_names_argument = typer.Argument(
    ..., help="Source name(s), folder(s), or glob pattern(s) to remove from the knowledge base."
)

_remove_yes_option = typer.Option(
    False, "--yes", "-y", help="Skip the confirmation prompt when a name expands to many documents."
)


def _remove_or_exit(names: list[str], targets: list[str]) -> RemoveResult:
    """Remove *targets*; a library that refuses the removal exits 1, nothing removed."""
    try:
        return remove_documents_durably(names, targets=targets)
    except LIBRARY_REFUSALS as exc:
        if cfg.json_mode:
            json_output({"error": str(exc)})
        else:
            print_prefixed(console, "Error: ", exc, style=theme.ERROR)
        raise SystemExit(1) from None


def remove(
    names: list[str] = _remove_names_argument,
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
    yes: bool = _remove_yes_option,
) -> None:
    """Remove documents from the knowledge base by source name, folder, or glob pattern.

    A folder name removes every document indexed beneath it; a glob pattern
    (containing ``*``, ``?``, or ``[]``) removes every source it matches. A file
    held out because its ingestion failed can be named too; it stays out of later
    syncs. Source files on disk are never deleted.
    """
    apply_overrides(data_dir=data_dir, use_global=use_global)
    # Remove only touches the store, never the engine; skip the eager fleet warm.
    cfg.worker_pool_eager_start = False

    targets = expand_remove_targets(names, known=iter_removable_names())
    expanded = sorted(set(targets)) != sorted(set(names))
    if expanded and not yes and not cfg.json_mode:
        # Count only what actually exists; not-found names are kept in targets.
        removable = len(removable_among(targets))
        typer.confirm(f"Remove {removable} document(s)? Source files on disk are kept.", abort=True)

    result = _remove_or_exit(names, targets)

    if cfg.json_mode:
        payload: dict = {"command": "remove", "removed": result.removed}
        if result.not_found:
            payload["not_found"] = result.not_found
        json_output(payload)
        if not result.removed and result.not_found:
            raise SystemExit(1)
        return

    for name in result.removed:
        console.print(
            Text.assemble("Removed ", (strip_control_characters(name), theme.ACCENT)),
            soft_wrap=True,
        )
    for name in result.not_found:
        print_prefixed(console, "Not found: ", name, style=theme.ERROR)
    if not result.removed and result.not_found:
        raise SystemExit(1)
