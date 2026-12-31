"""The fit answers of one open catalog: which rows were judged, and which go last in a section."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from itertools import takewhile

from textual.timer import Timer

from lilbee.catalog.header_standin import ByteBudget
from lilbee.catalog.models import CatalogModel, ModelFamily, ModelVariant, estimate_min_ram_gb
from lilbee.catalog.runnable import TASK_ROLE
from lilbee.cli.tui.screens.catalog_utils import LocalCatalogRow
from lilbee.modelhub.fit_judge import KeptFits
from lilbee.modelhub.pick_check import AUTOMATIC_HEADER_BYTES, Walk, runs
from lilbee.runtime.hardware import FitChip

RowKey = tuple[str, str]
"""The ref and the task of a row."""

Section = tuple[str, str]
"""The tab and the heading of a group of rows."""

Rails = dict[str, list[LocalCatalogRow]]
"""The rows of each rail of Discover, by its name."""

InstalledRef = Callable[[LocalCatalogRow], str | None]
"""Names the installed file of a row; None for a row that is not installed."""

_MB_PER_GB = 1024

# The order of the rows in a section.
_RUNS, _NO_ANSWER, _REFUSED = range(3)


def variant_model(variant: ModelVariant, family: ModelFamily) -> CatalogModel:
    """The catalog entry of one size of a pick."""
    size_gb = variant.size_mb / _MB_PER_GB
    return CatalogModel(
        hf_repo=variant.hf_repo,
        gguf_filename=variant.filename,
        size_gb=size_gb,
        min_ram_gb=estimate_min_ram_gb(size_gb),
        description=family.description,
        featured=True,
        downloads=0,
        task=family.task,
    )


def row_model(row: LocalCatalogRow) -> CatalogModel | None:
    """The catalog entry that an install of *row* pulls; None for a model of another server."""
    if row.catalog_model is not None:
        return row.catalog_model
    if row.variant is not None and row.family is not None:
        return variant_model(row.variant, row.family)
    return None


def key_of(row: LocalCatalogRow) -> RowKey:
    """The identity of *row* among the answers."""
    return row.ref, str(row.task)


def is_refused(row: LocalCatalogRow) -> bool:
    """True for a row whose chip says that it does not run here."""
    return row.fit is not None and not runs(row.fit)


def refused_keys(rows: Iterable[LocalCatalogRow]) -> frozenset[RowKey]:
    """The keys of the *rows* that do not run here."""
    return frozenset(key_of(r) for r in rows if is_refused(r))


@dataclass(frozen=True)
class FitWork:
    """What one run judges: installed files first, then models to download."""

    installed: tuple[tuple[RowKey, str], ...] = ()
    walks: tuple[Walk, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.installed or self.walks)


def work_for(
    front: Sequence[LocalCatalogRow],
    sections: Iterable[Sequence[LocalCatalogRow]],
    installed_ref: InstalledRef,
) -> FitWork:
    """Judge every row of *front*, then each of *sections* up to its first row that runs."""
    installed = tuple((key_of(r), ref) for r in front if (ref := installed_ref(r)) is not None)
    walks = [_walk(front, installed_ref, len(front))]
    walks += [_walk(rows, installed_ref, 1) for rows in sections]
    return FitWork(installed, tuple(walk for walk in walks if walk.models))


def _walk(rows: Sequence[LocalCatalogRow], installed_ref: InstalledRef, wanted: int) -> Walk:
    models = [row_model(r) for r in rows if installed_ref(r) is None]
    return Walk(tuple(m for m in models if m is not None), wanted)


class FitBoard:
    """The answers of one catalog and the places of its rows.

    A worker records the answers. The screen stamps its rows with them, and asks for the order of
    each section when it paints. An answer changes the order of a section once in each opening of
    its tab. No paint moves a row that the cursor or the pointer is on.
    """

    def __init__(self) -> None:
        self.running = False
        self.budget = ByteBudget(AUTOMATIC_HEADER_BYTES)
        self.shown: set[RowKey] = set()
        self.chosen: set[RowKey] = set()
        # Rows without an answer for a reason that can pass, and rows to ask again.
        self.failed: set[RowKey] = set()
        self._reopened: set[RowKey] = set()
        # The waits used up before failed rows are asked again, and the wait that runs.
        self.retries = 0
        self.retry_timer: Timer | None = None
        # The tabs whose first rows were all judged.
        self.finished: set[str] = set()
        self._quiet = False
        # None after a release, so the next settle counts as a change.
        self._held: Collection[RowKey] | None = frozenset()
        # The rows that Discover leaves out.
        self._hidden: frozenset[RowKey] = frozenset()
        self._kept: KeptFits | None = None
        self._answers: dict[RowKey, FitChip | None] = {}
        self._places: dict[Section, dict[RowKey, int]] = {}
        self._settled: set[Section] = set()
        self._late: set[Section] = set()
        # What the next paint that moves no held row takes: sections to order, rows to leave out.
        self._due: set[Section] = set()
        self._next_hidden: frozenset[RowKey] | None = None

    def renew(self, kept: KeptFits) -> bool:
        """Take the kept answers of now; True when the memory, engine or settings changed since."""
        changed = self._kept is not None and self._kept.facts != kept.facts
        self._kept = kept
        if changed:
            self._due, self._next_hidden = set(self._places), frozenset()
            for held in (self._answers, self._settled, self._late):
                held.clear()
            for asked in (self.shown, self.chosen, self.finished):
                asked.clear()
            self.failed.clear()
            self._reopened.clear()
        return changed

    def start(self) -> None:
        """Note that a run goes on; no section changes its order before :meth:`settle`."""
        self.running, self._quiet = True, False

    def record(self, key: RowKey, chip: FitChip | None, *, retry: bool = False) -> None:
        """Hold the answer for one row, which counts as asked; *retry* marks a passing failure."""
        self._answers[key] = chip
        self.shown.add(key)
        self._reopened.discard(key)
        if retry:
            self.failed.add(key)
        else:
            self.failed.discard(key)

    def reopen(self) -> bool:
        """Count each failed row as not asked; True when there is one."""
        if not self.failed:
            return False
        self.shown -= self.failed
        self.chosen -= self.failed
        self._reopened |= self.failed
        self.failed.clear()
        return True

    def stamp(self, rows: Iterable[LocalCatalogRow], installed_ref: InstalledRef) -> None:
        """Set the chip of each row; a row that was not judged gets none, or "not checked"."""
        for row in rows:
            row.fit = self.chip(row, installed_ref)
            row.unchecked = (
                row_model(row) is not None and row.fit is None and (row.featured or row.installed)
            )

    def chip(self, row: LocalCatalogRow, installed_ref: InstalledRef) -> FitChip | None:
        """The answer for *row* there is now; the chip on the row itself can be an old one."""
        model = row_model(row)
        if model is None:
            return None
        answer = self._answers.get(key_of(row))
        if answer is not None or self._kept is None:
            return answer
        ref = installed_ref(row)
        if ref is not None:
            return self._kept.of_installed(ref, TASK_ROLE[model.task])
        return self._kept.of_model(model)

    def answered(self, row: LocalCatalogRow) -> bool:
        """True once a run of this catalog got an answer for *row*."""
        return self._answers.get(key_of(row)) is not None

    def release(self) -> None:
        """Note that a cursor or the pointer left a grid."""
        self._held = None

    def lead_rows(
        self, rows: Iterable[LocalCatalogRow], installed_ref: InstalledRef
    ) -> list[LocalCatalogRow]:
        """The rows to ask before the first of *rows* that runs; none when all have a chip."""
        ahead = takewhile(lambda r: not runs(self.chip(r, installed_ref)), rows)
        # A row that was asked without an answer is in the answers too: no section asks twice.
        answered = self._answers.keys() - self._reopened
        open_rows = [r for r in ahead if key_of(r) not in answered and not installed_ref(r)]
        unjudged = (row_model(r) and self.chip(r, installed_ref) is None for r in open_rows)
        return open_rows if any(unjudged) else []

    def open_tab(self, tab: str, rows: Sequence[LocalCatalogRow]) -> bool:
        """Start an opening of *tab*; True when a section of it is due for a new order.

        *rows* are the rows of every tab: an answer can land while another tab is open.
        """
        self._next_hidden = refused_keys(rows)
        self._settled = {s for s in self._settled if s[0] != tab}
        ranks = {key_of(r): self._rank(r) for r in rows}
        late = {s for s in self._late if s[0] == tab}
        for section, places in self._places.items():
            marks = [ranks.get(key, _RUNS) for key in sorted(places, key=places.__getitem__)]
            if section[0] == tab and marks != sorted(marks):
                late.add(section)
        self._due |= late
        self._late -= late
        return bool(late)

    def settle(self, tab: str, held: Collection[RowKey]) -> bool:
        """Note that nothing is left to judge; True when *tab* must be painted again.

        *held* names the rows under the cursor and the pointer.
        """
        changed = not self._quiet or held != self._held
        first = tab not in self.finished
        self._quiet, self._held = True, held
        self.finished.add(tab)
        late = any(section[0] == tab for section in self._late - self._settled)
        return first or (changed and late)

    def _rank(self, row: LocalCatalogRow) -> int:
        """The place of *row* in a section: a row that was asked without an answer may not run."""
        if is_refused(row):
            return _REFUSED
        return _NO_ANSWER if row.fit is None and key_of(row) in self._answers else _RUNS

    def arrange(
        self, section: Section, rows: Sequence[LocalCatalogRow], held: Collection[RowKey]
    ) -> list[LocalCatalogRow]:
        """*rows* in the order to paint: each at its place, and new ones after them.

        *held* names the rows under the cursor and the pointer.
        """
        places = self._places.get(section, {})
        if section in self._due and not any(key in held for key in places):
            self._due.discard(section)
            places = {}
        known = sorted((r for r in rows if key_of(r) in places), key=lambda r: places[key_of(r)])
        order = known + sorted((r for r in rows if key_of(r) not in places), key=self._rank)
        if self._quiet and section not in self._settled:
            settled = ranked(order, self._rank, held)
            if settled != order:
                self._settled.add(section)
                order = settled
        self._places[section] = {key_of(r): place for place, r in enumerate(order)}
        if order == sorted(rows, key=self._rank):
            self._due.discard(section)
        self._late.discard(section)
        if section in self._due or order != sorted(order, key=self._rank):
            self._late.add(section)
        return order

    def arrange_rails(
        self,
        tab: str,
        painted: Rails,
        refused: frozenset[RowKey],
        rows_without: Callable[[frozenset[RowKey]], Rails],
        held: Collection[RowKey],
    ) -> Rails:
        """The rows of each rail of *tab*, without the refused ones.

        A refused row that is *painted* stays until its rail may change. *rows_without* gives the
        rails without the rows that it gets.
        """
        shown = {name: refused & {key_of(r) for r in rows} for name, rows in painted.items()}
        unseen = refused - frozenset().union(*shown.values())
        self._hidden |= unseen
        hidden = self._hidden if self._next_hidden is None else self._next_hidden | unseen
        late = {(tab, name) for name, keys in shown.items() if keys - hidden}
        free = late - self._settled if self._quiet else set()
        wanted_hidden = hidden.union(*(shown[name] for _, name in free))
        wanted = rows_without(wanted_hidden)
        self._late = {s for s in self._late if s[0] != tab}
        if _keeps_places(painted, wanted, held):
            self._hidden, self._next_hidden = wanted_hidden, None
            self._settled |= free
            late -= free
        else:
            if self._next_hidden is not None:
                late = {(tab, name) for name in shown}
            wanted = rows_without(self._hidden)
        self._late |= late
        return wanted


def ranked(
    rows: list[LocalCatalogRow],
    rank: Callable[[LocalCatalogRow], int],
    held: Collection[RowKey],
) -> list[LocalCatalogRow]:
    """*rows* sorted by *rank*; a row of *held* keeps its index.

    The order stays as it is when a held row must itself go behind a later one.
    """
    pinned = {index: r for index, r in enumerate(rows) if key_of(r) in held}
    if any(rank(later) < rank(r) for i, r in pinned.items() for later in rows[i:]):
        return rows
    order = sorted((r for r in rows if key_of(r) not in held), key=rank)
    for index, row in pinned.items():
        order.insert(index, row)
    return order


def _keeps_places(painted: Rails, wanted: Rails, held: Collection[RowKey]) -> bool:
    """True when every row of *held* has the same place in *wanted* as in *painted*."""
    return all(
        [key_of(r) for r in wanted[name][place : place + 1]] == [key_of(row)]
        for name, rows in painted.items()
        for place, row in enumerate(rows)
        if key_of(row) in held
    )
