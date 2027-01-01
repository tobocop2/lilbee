"""Local memory commands: add, list, recall, remove."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.table import Table
from rich.text import Text

from lilbee.app.memory import (
    MEMORY_DISABLED_HINT,
    forget,
    list_memories,
    listed_memory,
    memory_enabled,
    recall,
    remember,
)
from lilbee.cli.app import (
    apply_overrides,
    console,
    data_dir_option,
    global_option,
)
from lilbee.cli.commands._shared import fail
from lilbee.cli.helpers import json_output
from lilbee.cli.tui.messages import MEMORIES_REMOVED_AGENT_NOTE, memory_stored_by
from lilbee.core.config import cfg
from lilbee.data.store import LOCAL_OWNER, MemoryKind

memory_app = typer.Typer(help="Manage your local long-term memory (off unless enabled).")


@memory_app.command(name="add")
def memory_add(
    text: str,
    preference: bool = typer.Option(
        False, "--preference", "-p", help="Store as an always-recalled preference."
    ),
    shared: bool = typer.Option(False, "--shared", help="Also expose this memory to agents."),
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Remember a fact (or preference) in your local memory."""
    apply_overrides(data_dir=data_dir, use_global=use_global)
    if not memory_enabled():
        fail(MEMORY_DISABLED_HINT)
    kind = MemoryKind.PREFERENCE if preference else MemoryKind.FACT
    memory_id = remember(text, kind=kind, shared=shared)
    if cfg.json_mode:
        json_output({"id": memory_id, "kind": kind.value})
        return
    console.print(f"Remembered ({kind.value}).")


@memory_app.command(name="list")
def memory_list_cmd(
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """List your memories and the ones agents share with you."""
    apply_overrides(data_dir=data_dir, use_global=use_global)
    # Listing memories is a pure store read; don't warm the inference fleet.
    cfg.worker_pool_eager_start = False
    if not memory_enabled():
        fail(MEMORY_DISABLED_HINT)
    memories = list_memories()
    if cfg.json_mode:
        json_output(
            {
                "memories": [
                    {
                        "id": m.id,
                        "owner": m.owner,
                        "kind": m.kind.value,
                        "shared": m.shared,
                        "text": m.text,
                    }
                    for m in memories
                ]
            }
        )
        return
    if not memories:
        console.print("No memories stored.")
        return
    table = Table()
    # The whole id on one line: `memory remove` takes nothing shorter.
    table.add_column("id", no_wrap=True)
    for column in ("kind", "shared", "from", "text"):
        table.add_column(column, overflow="fold")
    for m in memories:
        table.add_row(
            m.id,
            m.kind.value,
            "yes" if m.shared else "no",
            Text(memory_stored_by(m.owner)),
            Text(m.text),
        )
    console.print(table)


@memory_app.command(name="recall")
def memory_recall_cmd(
    query: str,
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Recall facts relevant to a query."""
    apply_overrides(data_dir=data_dir, use_global=use_global)
    if not memory_enabled():
        fail(MEMORY_DISABLED_HINT)
    memories = recall(query)
    if cfg.json_mode:
        json_output({"memories": [{"id": m.id, "text": m.text} for m in memories]})
        return
    if not memories:
        console.print("No relevant memories.")
        return
    for m in memories:
        console.print(Text.assemble("- ", m.text), soft_wrap=True)


@memory_app.command(name="remove")
def memory_remove(
    memory_id: str,
    data_dir: Path | None = data_dir_option,
    use_global: bool = global_option,
) -> None:
    """Delete a memory by id. If an agent stored it, the agent loses it too."""
    apply_overrides(data_dir=data_dir, use_global=use_global)
    if not memory_enabled():
        fail(MEMORY_DISABLED_HINT)
    row = listed_memory(memory_id)
    deleted = forget(memory_id)
    agent = row.owner if deleted and row is not None and row.owner != LOCAL_OWNER else None
    if cfg.json_mode:
        json_output({"id": memory_id, "deleted": deleted} | ({"owner": agent} if agent else {}))
        if not deleted:
            raise typer.Exit(1)
        return
    line = f"Removed {memory_id}." if deleted else f"No memory {memory_id} found."
    if agent:
        line = f"{line} {MEMORIES_REMOVED_AGENT_NOTE}"
    console.print(Text(line), soft_wrap=True)
    # Exit non-zero on not-found, matching `model remove` / `remove`.
    if not deleted:
        raise typer.Exit(1)
