"""Virtualized model list backed by Textual's OptionList.

OptionList renders only on-screen rows, so frontier-tab populations of
hundreds of cloud models stay smooth. ``set_rows`` rebuilds the list
from a flat sequence of ``ModelListSection``; ``Selected`` is posted
when the user activates a non-heading row.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, NamedTuple

from textual import on
from textual.content import Content
from textual.message import Message
from textual.widgets import OptionList
from textual.widgets.option_list import Option

from lilbee.app import engine_service
from lilbee.catalog.types import ModelCompat
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.engine_mark import engine_pill
from lilbee.cli.tui.screens.catalog_utils import (
    NATIVE_BACKEND,
    CatalogRow,
    CatalogRowKind,
    FrontierCatalogRow,
    LocalCatalogRow,
    row_key,
)
from lilbee.cli.tui.widgets.catalog_card_shared import (
    _FIT_LEVEL_BACKGROUND,
    _FIT_LEVEL_LABEL_COMPACT,
    KEY_STATUS_COLOR,
    KEY_STATUS_LABEL,
    _compat_label,
    _spec_strip,
)
from lilbee.cli.tui.widgets.catalog_theme import MIDDLE_DOT, TASK_COLORS
from lilbee.cli.tui.widgets.clamped_option_list import ClampedOptionList
from lilbee.modelhub.models import FEATURED_STAR
from lilbee.runtime.hardware import FitChip

_CSS_FILE = Path(__file__).parent / "model_list.tcss"


class ModelListSection(NamedTuple):
    """One contiguous block of rows under an optional heading."""

    heading: str | None
    rows: list[CatalogRow]
    note: str = ""


class ModelList(ClampedOptionList):
    """OptionList specialized for catalog rows, posting Selected on activate."""

    DEFAULT_CSS: ClassVar[str] = _CSS_FILE.read_text(encoding="utf-8")

    @dataclass
    class Selected(Message):
        """Posted when a non-heading row is activated."""

        row: CatalogRow

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._row_by_option_id: dict[str, CatalogRow] = {}

    def set_rows(self, sections: list[ModelListSection]) -> None:
        """Replace the contents from *sections*; a cursor on a row stays on that row."""
        previous = self.highlighted_row()
        self._row_by_option_id.clear()
        self.clear_options()
        options = self._build_options(sections, start_idx=0)
        if options:
            self.add_options(options)
        if previous is not None:
            self._highlight_key(row_key(previous))

    def _highlight_key(self, key: tuple[CatalogRowKind, str]) -> None:
        """Highlight the row with identity *key*, else the first selectable row."""
        for index, option in enumerate(self.options):
            row = self.row_at(option.id) if option.id is not None else None
            if row is not None and row_key(row) == key:
                self.highlighted = index
                return
        self.action_first()

    def selectable_index(self, index: int, delta: int = 0) -> int | None:
        """Option index *delta* rows from *index*, skipping headings and stopping at the ends."""
        selectable = [i for i, option in enumerate(self.options) if not option.disabled]
        if not selectable:
            return None
        position = bisect_left(selectable, index) + delta
        return selectable[max(0, min(position, len(selectable) - 1))]

    def append_rows(self, rows: list[CatalogRow]) -> None:
        """Append rows under the existing sections without rebuilding."""
        if not rows:
            return
        start = len(self._row_by_option_id)
        section = ModelListSection(heading=None, rows=rows)
        options = self._build_options([section], start_idx=start)
        if options:
            self.add_options(options)

    @property
    def row_count(self) -> int:
        """Number of selectable rows currently mounted (excludes section headings)."""
        return len(self._row_by_option_id)

    def row_at(self, option_id: str) -> CatalogRow | None:
        """Return the CatalogRow for the given option id, or None when unknown."""
        return self._row_by_option_id.get(option_id)

    def highlighted_row(self) -> CatalogRow | None:
        """Return the CatalogRow under the highlight cursor, or None."""
        idx = self.highlighted
        if idx is None:
            return None
        try:
            opt = self.get_option_at_index(idx)
        except IndexError:
            return None
        if opt.id is None:
            return None
        return self.row_at(opt.id)

    def _build_options(self, sections: list[ModelListSection], *, start_idx: int) -> list[Option]:
        options: list[Option] = []
        idx = start_idx
        for section_n, section in enumerate(sections):
            if section.heading:
                heading = section_title(section.heading, section.note)
                options.append(_heading_option(heading, start_idx + section_n))
            for row in section.rows:
                option_id = f"row-{idx}"
                self._row_by_option_id[option_id] = row
                options.append(Option(_render_row(row), id=option_id))
                idx += 1
        return options

    @on(OptionList.OptionSelected)
    def _on_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id is None:
            return
        row = self._row_by_option_id.get(event.option.id)
        if row is None:
            return
        event.stop()
        self.post_message(self.Selected(row))


def section_title(heading: str, note: str) -> Content:
    """The heading of a section, with its note lines below in plain muted text."""
    if not note:
        return Content(heading)
    return Content.assemble(heading, "\n", Content.styled(note, "not bold $text-muted"))


def _heading_option(title: Content, n: int) -> Option:
    return Option(title.stylize_before("bold $accent"), id=f"heading-{n}", disabled=True)


def _render_row(row: CatalogRow) -> Content:
    if row.kind == CatalogRowKind.FRONTIER:
        return _render_frontier(row)
    return _render_local(row)


def _render_frontier(row: FrontierCatalogRow) -> Content:
    # Two-line row mirroring the local layout: name + key-status tag on top,
    # provider strip below. Plain text styling, no colored pills.
    line1: list[Content] = [Content("  "), Content.styled(row.name, "bold")]
    line1.append(
        Content.styled(
            f"    {KEY_STATUS_LABEL[row.key_status]}",
            f"{KEY_STATUS_COLOR[row.key_status]} italic",
        )
    )
    line2: list[Content] = [Content("   "), Content.styled(row.provider, "dim $text-muted")]
    return Content.assemble(*line1, Content("\n"), *line2, Content("\n"))


def _render_local(row: LocalCatalogRow) -> Content:
    line1 = _render_local_headline(row)
    line2 = _render_local_meta(row)
    return Content.assemble(*line1, Content("\n"), *line2, Content("\n"))


def _render_local_headline(row: LocalCatalogRow) -> list[Content]:
    parts: list[Content] = [
        Content.styled(f"{FEATURED_STAR} ", "$warning") if row.featured else Content("  "),
        Content.styled(row.name, "bold"),
    ]
    if row.installed:
        parts.append(Content.styled("    installed", "$success italic"))
    parts.extend(_fit_tag(row.fit))
    parts.extend(_compat_tag(row.compat))
    parts.extend(_engine_tag(row))
    return parts


def _engine_tag(row: LocalCatalogRow) -> list[Content]:
    """The labelled engine of a picker row: ``engine: ■ llama.cpp (auto)``; empty off the picker."""
    if row.engine is None:
        return []
    label = Content.styled(f"    {msg.MODEL_PICKER_ENGINE_LABEL} ", "$text-muted")
    if not row.engine:
        reason = (
            msg.MODEL_PICKER_ENGINE_UNCHOSEN
            if row.engine_choosable
            else msg.MODEL_PICKER_ENGINE_NONE
        )
        return [label, Content.styled(reason, "$text-muted")]
    parts = [label, engine_pill(row.engine)]
    if row.engine_auto:
        parts.append(Content.styled(f" {msg.MODEL_PICKER_ENGINE_AUTO}", "$text-muted"))
    return parts


def _fit_tag(fit: FitChip | None) -> list[Content]:
    """List-style fit indicator (italic colored text), matching the grid card chip set."""
    if fit is None:
        return []
    label = _FIT_LEVEL_LABEL_COMPACT[fit.level]
    return [Content.styled(f"    {label}", f"{_FIT_LEVEL_BACKGROUND[fit.level]} italic")]


def _compat_tag(compat: ModelCompat) -> list[Content]:
    """List-style compat indicator. Empty for SUPPORTED to keep the row visually quiet."""
    label = _compat_label(compat)
    if label is None:
        return []
    color = "$warning" if compat is ModelCompat.UNSUPPORTED else "$text-muted"
    return [Content.styled(f"    {label}", f"{color} italic")]


def _render_local_meta(row: LocalCatalogRow) -> list[Content]:
    parts: list[Content] = [Content("   ")]
    if row.task:
        task_color = TASK_COLORS.get(row.task, "$text-muted")
        parts.append(Content.styled(row.task, f"{task_color} italic"))
        parts.append(Content.styled(f" {MIDDLE_DOT} ", "dim $text-muted"))
    rest = [s for s in _local_meta_strip(row) if s]
    if rest:
        parts.append(Content.styled(f" {MIDDLE_DOT} ".join(rest), "dim $text-muted"))
    return parts


def _local_meta_strip(row: LocalCatalogRow) -> list[str]:
    rest: list[str] = []
    if row.listed_by is not None:
        label = engine_service.list_label(row.listed_by)
        rest.append(msg.CATALOG_LISTED_ROW.format(engine=label))
    if row.backend and row.backend != NATIVE_BACKEND:
        rest.append(row.backend)
    if row.formats:
        rest.append(", ".join(row.formats))
    specs = _spec_strip(row.params, row.quant, row.size)
    if specs:
        rest.append(specs)
    if row.downloads and row.downloads != "--":
        rest.append(f"↓ {row.downloads}")
    return rest
