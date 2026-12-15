"""Merge the stores that several hosts built from slices of one corpus."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import typer

from lilbee.cli import theme
from lilbee.cli.app import apply_overrides, console, data_dir_option, global_option
from lilbee.cli.commands._shared import fail
from lilbee.cli.helpers import json_output
from lilbee.core.config import cfg
from lilbee.data.store.merge import MISSING_SHOWN, MergeError, Partition, merge_stores
from lilbee.runtime.console import styled

_stores_argument = typer.Argument(
    ...,
    help="Library folders (lancedb) the hosts built, one for each slice of the corpus.",
)
_corpus_option = typer.Option(
    None,
    "--corpus",
    help="Refuse when a file under this folder is in none of the stores.",
)


def merge_stores_cmd(
    stores: list[Path] = _stores_argument,
    corpus: Path | None = _corpus_option,
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Merge slice stores into this data folder's library; any conflict refuses the merge."""
    apply_overrides(data_dir=data_dir, use_global=use_global)
    partitions = [Partition(store=store, corpus_root=cfg.documents_dir) for store in stores]
    try:
        summary = merge_stores(
            partitions, cfg.lancedb_dir, corpus_root=cfg.documents_dir, corpus=corpus
        )
    except (MergeError, OSError) as exc:  # OSError: a store or the target is unreadable
        fail(str(exc))

    if cfg.json_mode:
        json_output({**dataclasses.asdict(summary), "target": str(cfg.lancedb_dir)})
        return
    console.print(
        styled(
            "Merged ",
            (str(summary.partitions), theme.LABEL),
            " store(s): ",
            (str(summary.sources), theme.LABEL),
            " source(s), ",
            (str(summary.chunks), theme.LABEL),
            " chunks into ",
            (str(cfg.lancedb_dir), theme.ACCENT),
        )
    )
    if summary.absent:
        shown = ", ".join(summary.absent[:MISSING_SHOWN])
        console.print(
            f"{len(summary.absent)} source file(s) are not under {cfg.documents_dir}, "
            f"so were not checked, first: {shown}"
        )
