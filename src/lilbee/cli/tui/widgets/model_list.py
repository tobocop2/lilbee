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

from rich.cells import cell_len
from rich.segment import Segment
from rich.style import Style
from textual import events, on
from textual.content import Content
from textual.geometry import Offset
from textual.message import Message
from textual.strip import Strip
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
    EngineTag,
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

# Set on a list whose local rows show the info mark; the tcss keeps room for it.
_INFO_CLASS = "-info-mark"
# Columns of the right padding that take the mark and its click.
_INFO_MARK_HIT = 3
# The hint starts at the indent of a row's second line, inside the left padding.
_HINT_COLUMN = 4
_HINT_STYLE = Style(dim=True, italic=True)
_ENGINE_TAG_TEXT = {
    EngineTag.DEFAULT: msg.MODEL_PICKER_ENGINE_DEFAULT,
    EngineTag.PICK: msg.MODEL_PICKER_ENGINE_PICK,
}


class ModelListSection(NamedTuple):
    """One contiguous block of rows under an optional heading."""

    heading: str | None
    rows: list[CatalogRow]
    note: str = ""


class _RowOption(Option):
    """The option of one catalog row."""

    def __init__(self, row: CatalogRow, option_id: str) -> None:
        super().__init__(_render_row(row), id=option_id)
        self.row = row


class ModelList(ClampedOptionList):
    """OptionList specialized for catalog rows, posting Selected on activate."""

    DEFAULT_CSS: ClassVar[str] = _CSS_FILE.read_text(encoding="utf-8")

    @dataclass
    class Selected(Message):
        """Posted when a non-heading row is activated."""

        row: CatalogRow

    @dataclass
    class InfoRequested(Message):
        """Posted when the info mark of a row is clicked."""

        row: CatalogRow

    @dataclass
    class Resized(Message):
        """Posted when the list gets a new size, so other rows can show."""

    def __init__(self, *, id: str | None = None, info_mark: bool = False) -> None:
        super().__init__(id=id, classes=_INFO_CLASS if info_mark else None)
        self._row_by_option_id: dict[str, CatalogRow] = {}
        self._info_mark = info_mark
        self._hovered: int | None = None

    def set_rows(self, sections: list[ModelListSection]) -> None:
        """Replace the contents from *sections*; a cursor on a row stays on that row.

        The same rows under the same headings are painted in their places, so the list does
        not scroll.
        """
        previous = self.highlighted_row()
        before = self.rows
        self._row_by_option_id.clear()
        options = self._build_options(sections, start_idx=0)
        same_rows = [row_key(r) for r in self.rows] == [row_key(r) for r in before]
        if same_rows and [o.id for o in options] == [o.id for o in self.options]:
            self._repaint(options)
            return
        self._hovered = None
        self.clear_options()
        if options:
            self.add_options(options)
        if previous is not None:
            self._highlight_key(row_key(previous))

    def _repaint(self, options: list[Option]) -> None:
        """Put the prompts and rows of *options* into the current ones."""
        for index, (old, new) in enumerate(zip(self.options, options, strict=True)):
            # isinstance: a heading is a plain option
            if isinstance(old, _RowOption) and isinstance(new, _RowOption):
                old.row = new.row
            self.replace_option_prompt_at_index(index, new.prompt)

    @property
    def rows(self) -> list[CatalogRow]:
        """The rows of the list, in order."""
        return list(self._row_by_option_id.values())

    def rows_on_screen(self) -> list[CatalogRow]:
        """The rows with a line that shows on the screen now."""
        height = self.scrollable_content_region.height
        self._update_lines()
        top = self.scroll_offset.y
        indexes = dict.fromkeys(index for index, _line in self._lines[top : top + height])
        ids = (self.options[index].id for index in indexes)
        return [row for i in ids if i is not None and (row := self.row_at(i)) is not None]

    def on_resize(self) -> None:
        self.post_message(self.Resized())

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
                options.append(_RowOption(row, option_id))
                idx += 1
        return options

    def _info_row(self, index: int) -> LocalCatalogRow | None:
        """The row at option *index* that has details to show, or None."""
        option_id = self.get_option_at_index(index).id
        row = self.row_at(option_id) if option_id is not None else None
        if row is None or row.kind != CatalogRowKind.LOCAL or not self._info_mark:
            return None
        return row

    def _option_line(self, offset: Offset) -> tuple[int, int] | None:
        """The option index and the line within it at *offset* of the content region."""
        line = self.scroll_offset.y + offset.y
        # OptionList draws from this table, so the pointer maps to what is on screen.
        return self._lines[line] if 0 <= line < len(self._lines) else None

    def _on_info_mark(self, offset: Offset, line: int) -> bool:
        width = self.scrollable_content_region.width
        return line == 0 and offset.x >= width - _INFO_MARK_HIT

    def _set_hovered(self, index: int | None) -> None:
        if index != self._hovered:
            self._hovered = index
            self.refresh()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        offset = event.get_content_offset(self)
        found = None if offset is None else self._option_line(offset)
        self._set_hovered(None if found is None else found[0])
        on_mark = (
            offset is not None
            and found is not None
            and self._info_row(found[0]) is not None
            and self._on_info_mark(offset, found[1])
        )
        self.tooltip = msg.CATALOG_INFO_TOOLTIP if on_mark else None

    def on_leave(self) -> None:
        self._set_hovered(None)

    def on_mouse_scroll_down(self) -> None:
        # The row under a still pointer changes, and no mouse move says which.
        self._set_hovered(None)

    def on_mouse_scroll_up(self) -> None:
        self._set_hovered(None)

    def on_click(self, event: events.Click) -> None:
        """A click on the info mark asks for the details and activates nothing."""
        offset = event.get_content_offset(self)
        found = None if offset is None else self._option_line(offset)
        if offset is None or found is None or not self._on_info_mark(offset, found[1]):
            return
        row = self._info_row(found[0])
        if row is None:
            return
        event.prevent_default()
        self.highlighted = found[0]
        self.post_message(self.InfoRequested(row))

    def render_line(self, y: int) -> Strip:
        strip = super().render_line(y)
        found = self._option_line(Offset(0, y))
        if found is None:
            return strip
        index, line = found
        if index not in (self.highlighted, self._hovered):
            return strip
        row = self._info_row(index)
        if row is None:
            return strip
        if line == 0:
            return _overlay(strip, strip.cell_length - 2, msg.CATALOG_INFO_MARK, Style())
        # The blank last line of the row takes the hint.
        if line == self._heights[index] - 1:
            hint = msg.CATALOG_INSTALLED_INFO_HINT if row.installed else msg.CATALOG_INFO_HINT
            return _overlay(strip, _HINT_COLUMN, hint, _HINT_STYLE)
        return strip

    @on(OptionList.OptionSelected)
    def _on_option_selected(self, event: OptionList.OptionSelected) -> None:
        # Textual types the option as Option. Its row is the one the user picked: a rebuild
        # before this message lands gives the id to another row.
        if not isinstance(event.option, _RowOption):
            return
        event.stop()
        self.post_message(self.Selected(event.option.row))


def _overlay(strip: Strip, x: int, text: str, style: Style) -> Strip:
    """*strip* with *text* written over it from column *x*, in the colors already there."""
    end = x + cell_len(text)
    if x < 0 or end > strip.cell_length:
        return strip
    under = next(iter(strip.crop(x, x + 1)), Segment(" "))
    written = Strip([Segment(text, (under.style or Style()) + style)])
    return Strip.join([strip.crop(0, x), written, strip.crop(end)])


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
    if row.unchecked:
        parts.append(Content.styled(f"    {msg.CATALOG_NOT_CHECKED}", "$text-muted"))
    else:
        parts.extend(_fit_tag(row.fit))
    parts.extend(_compat_tag(row.compat))
    parts.extend(_engine_tag(row))
    return parts


def _engine_tag(row: LocalCatalogRow) -> list[Content]:
    """The labelled engine of a picker row: ``engine: ■ llama.cpp (default)``; empty off it."""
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
    if row.engine_tag is not None:
        parts.append(Content.styled(f" {_ENGINE_TAG_TEXT[row.engine_tag]}", "$text-muted"))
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
