"""Row-grouping helpers and the GridSection container for CatalogScreen."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from lilbee.app import engine_service
from lilbee.catalog.types import ModelCompat, ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.catalog_fit import RowKey, is_refused, key_of
from lilbee.cli.tui.screens.catalog_utils import (
    CatalogRow,
    CatalogRowKind,
    FrontierCatalogRow,
    LocalCatalogRow,
)
from lilbee.cli.tui.widgets.model_list import ModelListSection
from lilbee.core.config import cfg
from lilbee.providers.fleet.engines.base import EngineName


@dataclass
class GridSection:
    """A named group of rows; *note* holds the lines shown under the heading."""

    heading: str
    rows: list[CatalogRow]
    note: str = ""


TASK_BUCKET_ORDER = (ModelTask.CHAT, ModelTask.EMBEDDING, ModelTask.VISION, ModelTask.RERANK)
PICKS_SECTION_HEADING = "★ Picks"


def listed_sections(
    rows: list[LocalCatalogRow], sources: dict[EngineName, engine_service.ModelListSource]
) -> list[GridSection]:
    """One section for each engine whose model list names rows of *rows*, in row order."""
    by_engine: dict[EngineName, list[CatalogRow]] = {}
    for row in rows:
        if row.listed_by is not None:
            by_engine.setdefault(row.listed_by, []).append(row)
    sections: list[GridSection] = []
    for engine, listed in by_engine.items():
        source = sources.get(engine, engine_service.ModelListSource())
        note = [
            msg.CATALOG_LIST_COUNT.format(count=len(listed)),
            source.requirement,
            source.install_step,
        ]
        heading = msg.CATALOG_NPU_HEADING.format(engine=engine_service.list_label(engine))
        worded = "\n".join(map(msg.in_app, filter(None, note)))
        sections.append(GridSection(heading, listed, worded))
    return sections


def row_cache_signature(row: CatalogRow) -> tuple[str, bool]:
    """Pair (name, installed-flag) for the per-tab cache key.

    Frontier rows don't carry an ``installed`` field; they're keyed as
    if installed=False since each frontier entry is provider-managed
    rather than on-disk.
    """
    if row.kind == CatalogRowKind.FRONTIER:
        return (row.name, False)
    return (row.name, row.installed)


def _installed_sort_key(row: LocalCatalogRow) -> tuple[str, str]:
    return (row.name.casefold(), row.ref)


def sort_installed(rows: list[LocalCatalogRow]) -> list[LocalCatalogRow]:
    """Order the installed rows by name, then ref, in the positions installed rows hold."""
    ordered = iter(sorted((r for r in rows if r.installed), key=_installed_sort_key))
    return [next(ordered) if r.installed else r for r in rows]


def _is_pick(row: LocalCatalogRow) -> bool:
    """Whether the row is a recommendation: supported, and either clean or opted in."""
    return row.compat is ModelCompat.SUPPORTED and (
        cfg.include_uncensored or not row.safety_stripped
    )


def _for_you_key(row: LocalCatalogRow) -> tuple[bool, float, str]:
    """Rank the candidates of a role: the picks by size, then the most downloaded others."""
    rank = row.sort_size if row.featured else -row.sort_downloads
    return (not row.featured, rank, row.name.lower())


def for_you_candidates(rows: list[LocalCatalogRow]) -> list[list[LocalCatalogRow]]:
    """The rows that may stand in For You, best first, for each role that has any."""
    picks = sorted(filter(_is_pick, rows), key=_for_you_key)
    by_role = [[r for r in picks if r.task == task] for task in TASK_BUCKET_ORDER]
    return [candidates for candidates in by_role if candidates]


def for_you_by_role(
    rows: list[LocalCatalogRow], hidden: Collection[RowKey] = frozenset()
) -> list[LocalCatalogRow]:
    """The best row of each role: chat, embedding, vision, rerank, without the *hidden* rows.

    A role whose picks are all hidden shows its most downloaded other row, and a role
    with nothing left shows none.
    """
    left = [r for r in rows if key_of(r) not in hidden]
    return [candidates[0] for candidates in for_you_candidates(left)]


def none_runs_note(rows: list[LocalCatalogRow], checked: bool) -> str:
    """The line that says that no model of *rows* is known to run here, else an empty one.

    *checked* is True once the first check of the tab is over.
    """
    refused = [is_refused(r) for r in rows]
    if refused and all(refused):
        return msg.CATALOG_NONE_RUNS
    none_yet = checked and any(refused) and all(is_refused(r) or r.unchecked for r in rows)
    return msg.CATALOG_NONE_RUNS_YET if none_yet else ""


def group_frontier_rows(
    frontier_rows: list[FrontierCatalogRow],
) -> list[ModelListSection]:
    """Group frontier rows into provider-headed sections.

    Section order follows :data:`PROVIDER_KEYS` (the canonical display
    order); providers absent from PROVIDER_KEYS land at the tail in
    alphabetical order. Rows within each section are alphabetical.
    """
    if not frontier_rows:
        return []
    from lilbee.providers.sdk_backend import PROVIDER_KEYS

    per_provider: dict[str, list[FrontierCatalogRow]] = {}
    for row in frontier_rows:
        per_provider.setdefault(row.provider, []).append(row)
    canonical_order = [label for _, _, _, label in PROVIDER_KEYS]
    ordered = [p for p in canonical_order if p in per_provider]
    extras = sorted(set(per_provider) - set(canonical_order))
    sections: list[ModelListSection] = []
    for provider in [*ordered, *extras]:
        rows = sorted(per_provider[provider], key=lambda r: r.name.lower())
        sections.append(ModelListSection(heading=provider, rows=list(rows)))
    return sections


def group_task_rows_with_picks(
    task_rows: list[LocalCatalogRow], task_label: str, checked: bool
) -> list[GridSection]:
    """Per-tab grouping: ★ Picks pinned, then Installed, then the rest.

    Lifts featured rows out of their task bucket into a dedicated pinned
    section at the top of the tab. Today's behavior interleaved them at
    the top of the task bucket; the redesign treats curation as its own
    layer so the eye lands on Picks first instead of having to scan past
    them to find non-featured rows.

    Pre-condition: caller has already filtered ``task_rows`` to a single
    task (the active per-task tab). *checked* is True once its first check is over.
    """
    picks: list[LocalCatalogRow] = []
    installed: list[CatalogRow] = []
    others: list[CatalogRow] = []
    for row in task_rows:
        if row.featured:
            picks.append(row)
        elif row.installed:
            installed.append(row)
        else:
            others.append(row)
    return [
        GridSection(PICKS_SECTION_HEADING, [*picks], none_runs_note(picks, checked)),
        GridSection(msg.HEADING_INSTALLED, installed),
        GridSection(task_label, others),
    ]


def flatten_sections(sections: list[GridSection], heading: str) -> list[GridSection]:
    """Collapse *sections* into a single section, preserving row order.

    Used while a search filter is active: every mounted section costs a heading
    plus a whole card row even when it holds one match.
    """
    rows = [row for section in sections for row in section.rows]
    if not rows:
        return []
    return [GridSection(heading, rows)]
