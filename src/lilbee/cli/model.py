"""`lilbee model` sub-app: list/show/pull/rm/browse/use for installed models.

Thin Typer wrapper around the surface-agnostic use-cases in
:mod:`lilbee.app.models`. Bare result models live in ``app.models``;
the Rich renderers below adapt them for human-readable terminal output.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import typer
from rich.progress import BarColumn, TextColumn, TimeRemainingColumn
from rich.table import Table
from rich.text import Text

from lilbee.app.download_label import download_target, pull_wire_fields
from lilbee.app.model_description import ModelDescription
from lilbee.app.model_facts import ModelFacts
from lilbee.app.models import (
    ListModelsResult,
    PullEvent,
    PullProgressEvent,
    PullResult,
    PullStatus,
    ShowModelResult,
    list_models_data,
    pull_model_data,
    remove_model_data,
    show_model_data,
    with_role_adopted,
)
from lilbee.app.settings import config_write_failure_message, role_command, task_command
from lilbee.catalog.card_text import shown_name
from lilbee.catalog.types import DescriptionState, ModelSource
from lilbee.cli import theme
from lilbee.cli.app import (
    apply_overrides,
    console,
    data_dir_option,
    global_option,
)
from lilbee.cli.commands._shared import emit, run_or_fail
from lilbee.cli.helpers import (
    is_interactive_terminal,
    json_output,
    print_error_text,
    print_prefixed,
)
from lilbee.cli.tui.messages import CMD_REMOVE_KEPT_FILES, MODEL_PULL_CANCELLED
from lilbee.core.client_text import FULL_SIDE, full_text
from lilbee.core.config import cfg
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.asyncio_loop import run_main
from lilbee.runtime.console import PlainConsole, live_progress, styled
from lilbee.runtime.progress.columns import literal_text_column

if TYPE_CHECKING:
    from collections.abc import Callable

    from lilbee.catalog import DownloadProgress
    from lilbee.catalog.types import ModelTask
    from lilbee.server.models import SetModelResponse


def _render_list(data: ListModelsResult) -> Table:
    table = Table(title="Installed models")
    table.add_column("Name", style=theme.ACCENT)
    table.add_column("Source", style=theme.MUTED)
    table.add_column("Task")
    table.add_column("Size", justify="right")
    for entry in data.models:
        size = f"{entry.size_gb:.2f} GB" if entry.size_gb is not None else ""
        table.add_row(Text(entry.name), entry.source, entry.task or "", size)
    return table


def _fact_lines(facts: ModelFacts) -> list[str]:
    """One line for each fact that is known."""
    size = f"{facts.size_gb}" + (" (estimated)" if facts.size_estimated else "")
    shown: dict[str, object] = {
        "display_name": facts.name,
        "task": facts.task,
        "parameters": facts.parameters,
        "quantization": facts.quantization,
        "size_gb": size if facts.size_gb is not None else None,
        "min_ram_gb": facts.min_ram_gb,
        "downloads": facts.downloads,
        "file": shown_name(facts.file),
        "link": shown_name(facts.link),
        "engine": facts.engine.name if facts.engine else full_text(facts.engine_problem),
        "other_engines": ", ".join(o.name for o in facts.other_engines),
        "description": facts.summary,
    }
    return [f"  {label + ':':15}{value}" for label, value in shown.items() if value]


def _description_lines(description: ModelDescription) -> list[str]:
    if description.state is not DescriptionState.AVAILABLE:
        return [f"  no description: {description.state}"]
    heading = f"  description part {description.part} of {description.parts}, by the publisher:"
    return [heading, description.text]


def _render_show(data: ShowModelResult) -> Text:
    lines: list[str] = []
    if data.facts is not None:
        lines.extend(_fact_lines(data.facts))
    if data.catalog is not None:
        lines.append(f"  hf_repo:      {shown_name(data.catalog.hf_repo)}")
    installed = "unknown" if data.installed is None else data.installed
    lines.append(f"  installed:    {installed}")
    if data.source:
        lines.append(f"  source:       {data.source}")
    if data.path:
        lines.append(f"  path:         {shown_name(data.path)}")
    if data.manifest is not None:
        lines.append(f"  downloaded:   {shown_name(data.manifest.downloaded_at)}")
    if data.description is not None:
        lines.extend(_description_lines(data.description))
    return styled((shown_name(data.model), theme.ACCENT), *(f"\n{line}" for line in lines))


model_app = typer.Typer(
    name="model",
    help="Manage installed and available models (pull / list / show / rm / browse).",
    no_args_is_help=True,
)

_source_option = typer.Option(
    None,
    "--source",
    "-s",
    help="Filter by source: native, remote, ollama, lm_studio, or frontier (default: all).",
)
_task_option = typer.Option(
    None,
    "--task",
    "-t",
    help="Filter by task: 'chat', 'embedding', 'vision', or 'rerank'.",
)
_yes_option = typer.Option(
    False,
    "--yes",
    "-y",
    help="Skip confirmation prompt.",
)


def _parse_source_or_bad_param(value: str | None) -> ModelSource | None:
    """Parse a CLI --source value, raising typer.BadParameter on bad input."""

    try:
        return ModelSource.parse(value)
    except ValueError as exc:
        if cfg.json_mode:
            json_output({"error": str(exc)})
            raise SystemExit(1) from None
        raise typer.BadParameter(str(exc)) from exc


def _parse_task_or_bad_param(value: str | None) -> ModelTask | None:
    """Parse a CLI --task value, mirroring --source's JSON-envelope + friendly error.

    Without this, an invalid --task leaked Python's "'x' is not a valid ModelTask"
    and broke --json by emitting Typer usage text instead of the error envelope.
    """
    from lilbee.catalog.types import ModelTask

    if not value:
        return None
    try:
        return ModelTask(value)
    except ValueError:
        allowed = ", ".join(t.value for t in ModelTask)
        msg = f"invalid task {value!r}; expected one of: {allowed}"
        if cfg.json_mode:
            json_output({"error": msg})
            raise SystemExit(1) from None
        raise typer.BadParameter(msg) from None


def _apply_catalog_overrides(*, data_dir: Path | None, use_global: bool) -> None:
    """Apply CLI overrides for a catalog command, with the fleet left cold.

    Catalog commands list, read, download and delete model files; none of them
    runs inference, so none should pay for a fleet warm (or its alarming
    warm-up traceback on a slow host). Setting it here rather than at each
    command means a catalog command added later cannot silently eager-start.
    """
    apply_overrides(data_dir=data_dir, use_global=use_global)
    cfg.worker_pool_eager_start = False


@model_app.command("list")
def list_cmd(
    source: str | None = _source_option,
    task: str | None = _task_option,
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """List installed models across all sources."""
    _apply_catalog_overrides(data_dir=data_dir, use_global=use_global)
    parsed_task = _parse_task_or_bad_param(task)
    data = list_models_data(source=_parse_source_or_bad_param(source), task=parsed_task)
    if cfg.json_mode:
        json_output(data.model_dump(context=FULL_SIDE))
        return
    if not data.models:
        console.print("No models installed.")
        return
    console.print(_render_list(data))


@model_app.command("show")
def show_cmd(
    ref: str = typer.Argument(..., help="Model ref (e.g. 'Qwen/Qwen3-0.6B-GGUF')."),
    part: int | None = typer.Option(
        None,
        "--description-part",
        min=1,
        help="Also show this part of the publisher's description.",
    ),
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Show the facts, catalog and installed metadata of a model."""
    from lilbee.modelhub.model_manager import ModelNotFoundError

    _apply_catalog_overrides(data_dir=data_dir, use_global=use_global)
    try:
        data = show_model_data(ref, part)
    except ModelNotFoundError as exc:
        if cfg.json_mode:
            json_output({"error": str(exc)})
        else:
            print_error_text(console, exc)
        raise typer.Exit(1) from None
    if cfg.json_mode:
        json_output(data.model_dump(context=FULL_SIDE))
        return
    console.print(_render_show(data))


def _run_pull(
    ref: str,
    src: ModelSource,
    on_update: Callable[[DownloadProgress], None],
    *,
    on_retry: Callable[[str], None] | None = None,
    allow_unsupported: bool = False,
) -> PullResult:
    """Invoke ``pull_model_data`` and translate known errors to typer.Exit."""
    from lilbee.catalog.compat import UnsupportedArchError
    from lilbee.modelhub.model_manager import ReadOnlySourceError
    from lilbee.providers.fleet.engines.choice import NoEngineError

    try:
        return with_role_adopted(
            pull_model_data(
                ref,
                src,
                on_update=on_update,
                on_retry=on_retry,
                allow_unsupported=allow_unsupported,
                report_no_engine=False,
            )
        )
    except UnsupportedArchError as exc:
        msg = (
            f"No engine on this computer supports the architecture {exc.architecture!r}.\n"
            "Pass --allow-unsupported to try anyway."
        )
        if cfg.json_mode:
            json_output(
                {
                    "error": "unsupported_arch",
                    "arch": exc.architecture,
                    "ref": exc.ref,
                }
            )
        else:
            print_prefixed(console, "Error: ", msg, style=theme.ERROR)
        raise typer.Exit(1) from None
    except (RuntimeError, PermissionError, NoEngineError) as exc:
        if cfg.json_mode:
            json_output({"error": str(exc)})
        else:
            print_prefixed(console, "Error: ", exc, style=theme.ERROR)
        raise typer.Exit(1) from None
    except ReadOnlySourceError as exc:
        if cfg.json_mode:
            json_output({"error": str(exc)})
        else:
            print_error_text(console, exc)
        raise typer.Exit(1) from None


def _pull_json_stream(ref: str, src: ModelSource, *, allow_unsupported: bool) -> None:
    """Emit newline-delimited JSON progress events, then the final result."""
    wire = pull_wire_fields(ref, src)

    def on_update(p: DownloadProgress) -> None:
        event = PullProgressEvent(
            model=ref, percent=p.percent, detail=p.detail, cache_hit=p.is_cache_hit
        )
        json_output({**event.model_dump(context=FULL_SIDE), **wire})

    final = _run_pull(ref, src, on_update, allow_unsupported=allow_unsupported)
    json_output({**final.model_dump(context=FULL_SIDE), "event": PullEvent.DONE.value})


def _pull_interactive_progress(ref: str, src: ModelSource, *, allow_unsupported: bool) -> None:
    """Drive Rich's Live progress bar during a native HuggingFace download."""
    err_console = PlainConsole(stderr=True, force_terminal=True)
    try:
        with live_progress(
            literal_text_column("{task.description}", style="progress.description"),
            BarColumn(),
            TextColumn("{task.percentage:>3.0f}%"),
            literal_text_column("{task.fields[detail]}"),
            TimeRemainingColumn(),
            console=err_console,
            transient=False,
        ) as progress:
            line = f"Downloading {ref}"
            if src is ModelSource.NATIVE:
                line = download_target(ref).label(line)
            task_id = progress.add_task(line, total=100, detail="")

            def on_update(p: DownloadProgress) -> None:
                progress.update(task_id, completed=p.percent, detail=p.detail)

            def on_retry(text: str) -> None:
                # A line of its own: the bar cuts its columns to the console width.
                progress.console.print(Text(full_text(text)), soft_wrap=True)

            final = _run_pull(
                ref, src, on_update, on_retry=on_retry, allow_unsupported=allow_unsupported
            )
    except KeyboardInterrupt:
        console.print(Text(MODEL_PULL_CANCELLED.format(ref=ref)), soft_wrap=True)
        raise

    if final.status == PullStatus.ALREADY_INSTALLED:
        console.print(Text(f"{ref} is already installed."), soft_wrap=True)
    else:
        console.print(Text.assemble("Pulled ", (final.model, theme.ACCENT), "."), soft_wrap=True)
    if final.role_set is not None:
        role = final.role_set.removesuffix("_model")
        console.print(Text(f"Set as the {role} model."), soft_wrap=True)
    if final.warning is not None:
        print_prefixed(console, "Warning: ", final.warning, style=theme.WARNING)


@model_app.command("pull")
def pull_cmd(
    ref: str = typer.Argument(
        ...,
        help="Model ref to download: 'Qwen/Qwen3-0.6B-GGUF', or 'org/repo#safetensors'.",
    ),
    source: str = typer.Option(
        "native",
        "--source",
        "-s",
        help="Pull from 'native' (HuggingFace GGUF) or 'remote' (SDK-managed).",
    ),
    allow_unsupported: bool = typer.Option(
        False,
        "--allow-unsupported",
        help="Pull even if the architecture isn't in the supported set (load may still fail).",
    ),
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Download a model."""

    _apply_catalog_overrides(data_dir=data_dir, use_global=use_global)
    src = _parse_source_or_bad_param(source) or ModelSource.NATIVE
    if cfg.json_mode:
        _pull_json_stream(ref, src, allow_unsupported=allow_unsupported)
    else:
        _pull_interactive_progress(ref, src, allow_unsupported=allow_unsupported)


def _confirm_remove_or_exit(ref: str, yes: bool) -> None:
    if yes or cfg.json_mode:
        return
    if not typer.confirm(f"Remove {ref}?", default=False):
        console.print("Aborted.")
        raise typer.Exit(0)


@model_app.command("rm")
def rm_cmd(
    ref: str = typer.Argument(..., help="Model ref to remove."),
    source: str | None = _source_option,
    yes: bool = _yes_option,
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Remove an installed model and the files that lilbee downloaded for it.

    A file that lilbee downloaded goes even when another program uses it. A file
    with no download record, or that changed since, stays, and the command prints its
    path. Version 0.6.90 kept no record. Its models go from the default models folder of
    lilbee, except a copy in the shared blobs folder. From another folder, only the copy
    that lilbee made goes.
    """
    _apply_catalog_overrides(data_dir=data_dir, use_global=use_global)
    src = _parse_source_or_bad_param(source)
    _confirm_remove_or_exit(ref, yes)
    try:
        data = remove_model_data(ref, source=src)
    except ValueError as exc:
        if cfg.json_mode:
            json_output({"error": str(exc)})
        else:
            print_error_text(console, exc)
        raise typer.Exit(1) from None
    if cfg.json_mode:
        json_output(data.model_dump(context=FULL_SIDE))
        if not data.deleted:
            raise typer.Exit(1)
        return
    if not data.deleted:
        console.print(Text(f"Not found: {ref}", style=theme.WARNING), soft_wrap=True)
        raise typer.Exit(1)
    suffix = f" ({data.freed_gb:.2f} GB freed)" if data.freed_gb else ""
    removed = Text.assemble("Removed ", (data.model, theme.ACCENT), suffix, ".")
    console.print(removed, soft_wrap=True)
    if data.kept_files:
        notice = CMD_REMOVE_KEPT_FILES.format(paths="\n".join(data.kept_files))
        console.print(Text(notice, style=theme.WARNING), soft_wrap=True)


_EMBED_REFUSAL = f"embed is refused: use '{role_command(WorkerRole.EMBED)}'"
_role_argument = typer.Argument(..., help=f"Role to set: chat, rerank or vision; {_EMBED_REFUSAL}.")
_use_ref_argument = typer.Argument(
    ..., help="Installed model ref. An empty ref clears rerank or vision."
)


@model_app.command("use")
def use_cmd(
    role: WorkerRole = _role_argument,
    ref: str = _use_ref_argument,
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Set the model for a role, with the checks the HTTP routes apply."""
    from lilbee.modelhub.role_validator import TaskMismatchError
    from lilbee.server import handlers

    setters = {
        WorkerRole.CHAT: handlers.set_chat_model,
        WorkerRole.RERANK: handlers.set_reranker_model,
        WorkerRole.VISION: handlers.set_vision_model,
    }
    setter = setters.get(role)
    if setter is None:
        raise typer.BadParameter(f"{_EMBED_REFUSAL}.", param_hint="ROLE")
    _apply_catalog_overrides(data_dir=data_dir, use_global=use_global)

    def _set() -> SetModelResponse:
        try:
            return run_main(setter(ref))
        except TaskMismatchError as exc:
            raise ValueError(
                f"{exc} Set it with '{task_command(exc.entry_task)}' instead."
            ) from exc

    result = run_or_fail(_set, config_write_failure_message)

    def _render() -> None:
        shown = result.model or "off"
        console.print(
            Text.assemble(f"{role.value} model is now ", (shown, theme.ACCENT), "."),
            soft_wrap=True,
        )
        for warning in result.warnings:
            console.print(Text(full_text(warning), style=theme.WARNING), soft_wrap=True)

    emit(result, _render)


@model_app.command("browse")
def browse_cmd(
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Open the Textual TUI directly on the model catalog screen.

    Exit codes follow the project convention: 2 for invalid flag
    combinations (``--json`` with an interactive-only command), 1 for
    runtime environment failures (no TTY).
    """
    _apply_catalog_overrides(data_dir=data_dir, use_global=use_global)
    if cfg.json_mode:
        json_output({"error": "model browse is interactive, not available in --json mode"})
        raise typer.Exit(2)
    if not is_interactive_terminal():
        console.print(styled(("Error:", theme.ERROR), " model browse requires a terminal."))
        raise typer.Exit(1)

    from lilbee.cli.tui import run_tui
    from lilbee.cli.tui.messages import CATALOG_VIEW

    run_tui(initial_view=CATALOG_VIEW)
