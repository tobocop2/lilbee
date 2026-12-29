"""Export and import the per-page text dataset."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.text import Text

from lilbee.cli import theme
from lilbee.cli.app import apply_overrides, console, data_dir_option, global_option
from lilbee.cli.commands._shared import exit_interrupted, fail
from lilbee.cli.helpers import json_output
from lilbee.core.config import cfg
from lilbee.runtime.asyncio_loop import run_blocking_interruptible, run_main
from lilbee.runtime.cancellation import TaskCancelledError, sigint_cancel
from lilbee.runtime.console import styled

_export_output_argument = typer.Argument(
    Path("pages.parquet"),
    help="Output file (suffix sets the format unless --format is given).",
)
_import_dataset_argument = typer.Argument(
    ...,
    help="Dataset file to import (parquet or jsonl).",
)
_format_option = typer.Option(
    "",
    "--format",
    help="Dataset format: parquet or jsonl. Inferred from the file suffix when omitted.",
)
_export_source_option = typer.Option(
    None,
    "--source",
    help="Export only this source (default: every source).",
)


def export_cmd(
    output: Path = _export_output_argument,
    fmt: str = _format_option,
    source: str | None = _export_source_option,
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Write a per-page {source, page, text} dataset (drops vectors)."""
    apply_overrides(data_dir=data_dir, use_global=use_global)
    from lilbee.app.dataset import DatasetError, export_failure_text, export_to_path

    try:
        with sigint_cancel() as cancel:
            summary = run_blocking_interruptible(
                export_to_path, cancel, output, fmt, source, cancel=cancel
            )
    # Ctrl+C cancels the run's task as it sets the token, so either one ends the run.
    except (TaskCancelledError, asyncio.CancelledError):
        exit_interrupted("Export cancelled; the partial file was removed.")
    except (DatasetError, OSError) as exc:  # OSError: output path unwritable or library unreadable
        fail(export_failure_text(exc))

    if cfg.json_mode:
        json_output(summary.model_dump())
        return
    console.print(
        Text.assemble(
            "Wrote ",
            (str(summary.pages), theme.LABEL),
            " pages from ",
            (str(summary.sources), theme.LABEL),
            " source(s) to ",
            (str(output), theme.ACCENT),
        ),
        soft_wrap=True,
    )


def import_cmd(
    dataset: Path = _import_dataset_argument,
    fmt: str = _format_option,
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Import a per-page text dataset, re-embedding it with the current model."""
    apply_overrides(data_dir=data_dir, use_global=use_global)
    from lilbee.app.dataset import DatasetError, import_from_path
    from lilbee.app.ingest import LIBRARY_REFUSALS

    try:
        summary = run_main(import_from_path(dataset, fmt))
    except (DatasetError, *LIBRARY_REFUSALS) as exc:
        fail(str(exc))

    if cfg.json_mode:
        json_output(summary.model_dump())
        return
    console.print(
        styled(
            "Imported ",
            (str(len(summary.sources)), theme.LABEL),
            " source(s) (",
            (str(summary.pages), theme.LABEL),
            " pages, ",
            (str(summary.chunks), theme.LABEL),
            " chunks)",
        )
    )
