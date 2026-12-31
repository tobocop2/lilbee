"""ModelGrid: single-render-surface grid of catalog cards.

Single render surface via ``render_line(y)``; one strip painted per
visible row keeps fast scrolls cheap. Decoration uses theme-token
strings (``"on $panel"`` / ``"$primary"``) so themes own their contrast.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from textual import events
from textual.binding import Binding, BindingType
from textual.content import Content
from textual.errors import NoWidget
from textual.geometry import Region, Size
from textual.message import Message
from textual.reactive import reactive
from textual.strip import Strip
from textual.widget import Widget

from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.pill import pill
from lilbee.cli.tui.screens.catalog_utils import (
    CatalogRow,
    CatalogRowKind,
    FrontierCatalogRow,
    LocalCatalogRow,
    row_key,
)
from lilbee.cli.tui.widgets.catalog_card_shared import (
    INFO_MARK_WIDTH,
    _key_status_pill,
    _local_card_lines,
    _truncate_name,
)

_CSS_FILE = Path(__file__).parent / "model_grid.tcss"

_CARD_BODY_HEIGHT = 6
"""Body lines per card: name / primary pills / secondary pills / specs / status / hint."""

_BORDER_RESERVED_LINES = 2
"""Top + bottom border slots; reserved on every card so layout stays stable."""

_CARD_HEIGHT = _CARD_BODY_HEIGHT + _BORDER_RESERVED_LINES

_ROW_GUTTER = 0
_ROW_HEIGHT = _CARD_HEIGHT + _ROW_GUTTER
_DEFAULT_COLUMNS = 4
_CARD_MIN_WIDTH = 32
_CARD_GUTTER = 1

# Body width of the narrowest grid column (a column of 30, less the gutter and
# the two side borders). Used when a caller renders card lines without a
# concrete column width.
_DEFAULT_BODY_WIDTH = 27

_BORDER_TOP_LEFT = "╭"
_BORDER_TOP_RIGHT = "╮"
_BORDER_BOTTOM_LEFT = "╰"
_BORDER_BOTTOM_RIGHT = "╯"
_BORDER_HORIZONTAL = "─"
_BORDER_VERTICAL = "│"

_DOUBLE_CLICK_CHAIN = 2
"""events.Click.chain value for the second click of a double-click."""

# Theme-token style strings; resolved at render time on the active theme.
_CARD_BODY_STYLE = "on $panel"
# Every card draws a border at all times so the grid reads as discrete tiles.
# The default tone is dim; the selected card gets a brighter color depending
# on whether the grid has focus.
_DEFAULT_BORDER_STYLE = "$border-blurred on $panel"
_FOCUSED_BORDER_STYLE = "$primary on $panel"
_BLURRED_BORDER_STYLE = "$border-blurred on $panel"
# Inter-card gutter and empty slot fill: match the screen's surface so gaps
# read as theme background, not raw terminal black.
_GAP_STYLE = "on $background"


@dataclass
class _CardLines:
    """Pre-rendered content lines for one card. Each entry is one terminal row."""

    lines: list[Content]


class ModelGrid(Widget, can_focus=True):
    """Single-render-surface grid of ``CatalogRow`` cards."""

    DEFAULT_CSS: ClassVar[str] = _CSS_FILE.read_text(encoding="utf-8")

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "cursor_up", "Up", show=False),
        Binding("down", "cursor_down", "Down", show=False),
        Binding("left", "cursor_left", "Left", show=False),
        Binding("right", "cursor_right", "Right", show=False),
        Binding("h", "cursor_left", "Left", show=False),
        Binding("l", "cursor_right", "Right", show=False),
        Binding("enter", "select", "Select", show=False),
    ]

    highlighted: reactive[int | None] = reactive(None)

    @dataclass
    class Selected(Message):
        """Posted when a card is activated. ``row`` is the underlying CatalogRow."""

        grid: ModelGrid
        row: CatalogRow

        @property
        def control(self) -> ModelGrid:
            return self.grid

    @dataclass
    class InfoRequested(Message):
        """Posted when the info mark of a card is clicked."""

        grid: ModelGrid
        row: CatalogRow

    @dataclass
    class LeaveUp(Message):
        grid: ModelGrid

    @dataclass
    class LeaveDown(Message):
        grid: ModelGrid

    @dataclass
    class Released(Message):
        """Posted when the cursor or the pointer leaves the grid."""

        grid: ModelGrid

    @dataclass
    class Highlighted(Message):
        """Posted on every cursor move so the catalog can run keyboard-driven
        prefetch (mouse wheel triggers via the scroll watcher; cell-by-cell
        keyboard scrolling never crosses the 85 % threshold by itself).
        """

        grid: ModelGrid
        index: int

    def __init__(
        self,
        rows: list[CatalogRow] | None = None,
        *,
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(name=name, id=id, classes=classes)
        self._rows: list[CatalogRow] = list(rows or [])
        # A highlight assigned before layout (restore-after-remount, initial
        # focus) can't scroll into view yet; on_resize completes it.
        self._reveal_pending: bool = False
        self._hovered: int | None = None
        # render_line is called once per terminal row, so each card is asked for
        # _CARD_HEIGHT times per repaint; cache the built lines so a card renders
        # once. col_width is part of the key, so a new width is served fresh; the
        # flushes on set_rows, highlight changes and resizes bound its size.
        self._card_cache: dict[tuple[int, int, bool, bool, str], _CardLines] = {}

    @property
    def rows(self) -> list[CatalogRow]:
        """The dataset backing this grid (defensive copy)."""
        return list(self._rows)

    @property
    def columns_per_row(self) -> int:
        """The column count for the current width; a frame can come before ``on_resize``."""
        return self._columns_for_width(self.size.width)

    def rows_on_screen(self) -> list[CatalogRow]:
        """The rows with a card that shows on the screen now."""
        try:
            geometry = self.screen.find_widget(self)
        except NoWidget:
            return []
        shown = geometry.visible_region
        if not shown:
            return []
        top = shown.y - geometry.region.y
        cols = self.columns_per_row
        first, last = top // _ROW_HEIGHT, (top + shown.height - 1) // _ROW_HEIGHT
        return self._rows[first * cols : (last + 1) * cols]

    def held_rows(self) -> list[CatalogRow]:
        """The row under the cursor of a focused grid, and the row under the pointer."""
        cursor = self.highlighted if self.has_focus else None
        held = {i for i in (cursor, self._hovered) if i is not None and i < len(self._rows)}
        return [self._rows[i] for i in sorted(held)]

    def set_rows(self, rows: list[CatalogRow]) -> None:
        """Replace the dataset, keeping the cursor on the same row when it survives.

        Background refreshes land through here constantly (HF pages arrive a
        few rows at a time), so the highlight follows the row's identity into
        the new dataset; resetting it would strand the cursor mid-navigation.
        """
        previous_index = self.highlighted
        previous_key = self.highlighted_key
        before, hovered = self._rows, self._hovered
        self._rows = list(rows)
        # The pointer did not move, so it is still on the row that kept its place.
        if hovered is not None and (
            hovered >= min(len(before), len(rows))
            or row_key(before[hovered]) != row_key(rows[hovered])
        ):
            self._hovered = None
        self._card_cache.clear()
        self.restore_highlight(previous_index, previous_key)
        self.refresh(layout=True)

    @property
    def highlighted_key(self) -> tuple[CatalogRowKind, str] | None:
        """Identity of the row under the cursor, or None without one."""
        index = self.highlighted
        if index is None or not 0 <= index < len(self._rows):
            return None
        return row_key(self._rows[index])

    def restore_highlight(self, index: int | None, key: tuple[CatalogRowKind, str] | None) -> None:
        """Put the cursor on the row with identity *key*, else at *index* within the rows."""
        if not self._rows:
            self.highlighted = None
            return
        if key is not None:
            for position, row in enumerate(self._rows):
                if row_key(row) == key:
                    self.highlighted = position
                    return
        if index is not None:
            self.highlighted = min(index, len(self._rows) - 1)
            return
        # A focused grid always shows a cursor; an unfocused one stays bare.
        self.highlighted = 0 if self.has_focus else None

    def on_resize(self) -> None:
        self._card_cache.clear()
        if self._reveal_pending:
            self._reveal_highlight()

    def on_show(self) -> None:
        if self._reveal_pending:
            self._reveal_highlight()

    @staticmethod
    def _columns_for_width(width: int) -> int:
        if width <= 0:
            return _DEFAULT_COLUMNS
        return max(1, width // (_CARD_MIN_WIDTH + _CARD_GUTTER))

    def _total_rows(self) -> int:
        cols = self.columns_per_row
        return (len(self._rows) + cols - 1) // cols

    def get_content_width(self, container: Size, viewport: Size) -> int:
        return container.width

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        if not self._rows:
            return 0
        cols = self._columns_for_width(width)
        rows = (len(self._rows) + cols - 1) // cols
        return rows * _ROW_HEIGHT

    def watch_highlighted(self, _old: int | None, new: int | None) -> None:
        """Repaint, post Highlighted, scroll the cell into view.

        The Highlighted message lets the catalog screen run keyboard-driven
        prefetch and drawer updates on every cursor move; it is posted even
        before layout so listeners never miss a move, while the scroll part
        waits for a real size (``_reveal_pending`` + ``on_resize``).
        """
        # The two cards whose selected state flipped must re-render; clearing
        # also bounds the cache to one repaint's worth of cards.
        self._card_cache.clear()
        self.refresh()
        if new is None:
            self._reveal_pending = False
            return
        self.post_message(self.Highlighted(self, new))
        self._reveal_highlight(new)

    def _reveal_highlight(self, index: int | None = None) -> None:
        """Scroll the highlighted cell into view, deferring until layout exists."""
        if index is None:
            index = self.highlighted
        if index is None:
            self._reveal_pending = False
            return
        if self.size.width <= 0:
            self._reveal_pending = True
            return
        self._reveal_pending = False
        cols = self.columns_per_row
        col_width = max(1, self.size.width // cols)
        row, col = divmod(index, cols)
        cell = Region(col * col_width, row * _ROW_HEIGHT, col_width, _CARD_HEIGHT)
        self._scroll_region_into_view(cell)

    def _scroll_region_into_view(self, cell: Region) -> None:
        """Reveal *cell* (grid-local coords) by scrolling every ancestor that can.

        ModelGrid paints cards as strips, so there is no child widget to hand
        to ``Screen.scroll_to_widget``; this mirrors its ancestor walk for a
        region instead of assuming any particular ancestor is the scrollable.
        """
        region = cell.translate(self.virtual_region.offset)
        widget: Widget = self
        while isinstance(widget.parent, Widget):
            container = widget.parent
            scroll_offset = container.scroll_to_region(region, animate=False)
            widget = container
            if not region or not isinstance(widget.parent, Widget):
                break
            region = (
                region.translate(-scroll_offset)
                .translate(container.styles.margin.top_left)
                .translate(container.styles.border.spacing.top_left)
                .translate(container.virtual_region_with_margin.offset)
            )

    def on_focus(self) -> None:
        """Auto-highlight first card on focus so Tab navigation has visible feedback."""
        if self._rows and self.highlighted is None:
            self.highlighted = 0

    def on_blur(self) -> None:
        # When the user crosses into a sibling grid, this grid's cursor goes
        # away entirely instead of lingering as a blurred ghost. Otherwise
        # stacked catalog sections show two cursors and the user can't tell
        # which grid owns focus.
        self.highlighted = None
        self.post_message(self.Released(self))

    def action_cursor_up(self) -> None:
        if self.highlighted is None:
            self.highlighted = 0
            return
        cols = self.columns_per_row
        if self.highlighted < cols:
            self.post_message(self.LeaveUp(self))
            return
        self.highlighted = max(0, self.highlighted - cols)

    def action_cursor_down(self) -> None:
        if self.highlighted is None:
            self.highlighted = 0
            return
        next_index = self.highlighted + self.columns_per_row
        if next_index >= len(self._rows):
            self.post_message(self.LeaveDown(self))
            return
        self.highlighted = next_index

    def action_cursor_left(self) -> None:
        if self.highlighted is None:
            self.highlighted = 0
            return
        self.highlighted = max(0, self.highlighted - 1)

    def action_cursor_right(self) -> None:
        if self.highlighted is None:
            self.highlighted = 0
            return
        self.highlighted = min(len(self._rows) - 1, self.highlighted + 1)

    def action_select(self) -> None:
        """Activate the highlighted card (post Selected with its row)."""
        if self.highlighted is None or not self._rows:
            return
        if 0 <= self.highlighted < len(self._rows):
            self.post_message(self.Selected(self, self._rows[self.highlighted]))

    def highlight_first(self) -> None:
        """Move highlight to the first card."""
        if self._rows:
            self.highlighted = 0

    def highlight_last(self) -> None:
        """Move highlight to the last card."""
        if self._rows:
            self.highlighted = len(self._rows) - 1

    def _cell_at(self, x: int, y: int) -> int | None:
        """Return the dataset index at terminal-local ``(x, y)`` or None."""
        if not self._rows:
            return None
        if y < 0:
            return None
        row = y // _ROW_HEIGHT
        within_row = y - row * _ROW_HEIGHT
        if within_row >= _CARD_HEIGHT:
            return None
        cols = self.columns_per_row
        col_width = max(1, self.size.width // cols)
        col = min(cols - 1, x // col_width)
        index = row * cols + col
        if index >= len(self._rows):
            return None
        return index

    def _on_info_mark(self, x: int, y: int, index: int) -> bool:
        """Whether ``(x, y)`` is on the info mark of the card at *index*."""
        if self._rows[index].kind != CatalogRowKind.LOCAL:
            return False
        cols = self.columns_per_row
        col_width = max(1, self.size.width // cols)
        body_width = max(3, col_width - _CARD_GUTTER) - 2
        # The mark ends the first body line, one row and one column inside the border.
        column = x - (index % cols) * col_width
        return y % _ROW_HEIGHT == 1 and body_width - 1 <= column <= body_width

    def _set_hovered(self, index: int | None) -> None:
        if index != self._hovered:
            self._hovered = index
            self.refresh()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        index = self._cell_at(event.x, event.y)
        self._set_hovered(index)
        on_mark = index is not None and self._on_info_mark(event.x, event.y, index)
        self.tooltip = msg.CATALOG_INFO_TOOLTIP if on_mark else None

    def on_leave(self) -> None:
        if self._hovered is not None:
            self._set_hovered(None)
            self.post_message(self.Released(self))

    def on_mouse_scroll_down(self) -> None:
        # The card under a still pointer changes, and no mouse move says which.
        self._set_hovered(None)

    def on_mouse_scroll_up(self) -> None:
        self._set_hovered(None)

    def focus_on_click(self) -> bool:
        """Decline focus on mouse-down; on_click focuses without scrolling."""
        return False

    def on_click(self, event: events.Click) -> None:
        """Single click only highlights; a double-click on the same card installs.

        A single click must never install (auto-highlight-on-focus made that
        a one-mis-tap hazard). ``event.chain`` carries the click multiplicity,
        so the double-click window follows the user's terminal settings. A click
        on the info mark asks for the details and installs nothing.
        """
        index = self._cell_at(event.x, event.y)
        if index is None:
            self.focus(scroll_visible=False)
            return
        if self._on_info_mark(event.x, event.y, index):
            self.highlighted = index
            self.focus(scroll_visible=False)
            self.post_message(self.InfoRequested(self, self._rows[index]))
            return
        if event.chain >= _DOUBLE_CLICK_CHAIN and index == self.highlighted:
            self.post_message(self.Selected(self, self._rows[index]))
            return
        self.highlighted = index
        self.focus(scroll_visible=False)

    def _card_lines(
        self, index: int, col_width: int, selected: bool, border_style: str
    ) -> _CardLines:
        """Build (and cache for this repaint) the card lines for one cell."""
        hovered = index == self._hovered
        key = (index, col_width, selected, hovered, border_style)
        cached = self._card_cache.get(key)
        if cached is None:
            cached = _render_card_strip(
                self._rows[index],
                selected=selected,
                hovered=hovered,
                width=col_width,
                border_style=border_style,
            )
            self._card_cache[key] = cached
        return cached

    def render_line(self, y: int) -> Strip:
        """Compose one terminal line by stitching the per-column card slices."""
        blank_style = self.visual_style.rich_style
        if y < 0:
            return Strip.blank(self.size.width, blank_style)
        grid_row, line_within = divmod(y, _ROW_HEIGHT)
        if grid_row >= self._total_rows() or line_within >= _CARD_HEIGHT:
            return Strip.blank(self.size.width, blank_style)
        cols = self.columns_per_row
        col_width = max(1, self.size.width // cols)
        border_style = _FOCUSED_BORDER_STYLE if self.has_focus else _BLURRED_BORDER_STYLE
        segments: list[Content] = []
        for col in range(cols):
            index = grid_row * cols + col
            if index >= len(self._rows):
                # Empty slot in a partial last row -> match screen surface.
                segments.append(Content.styled(" " * col_width, _GAP_STYLE))
                continue
            selected = index == self.highlighted
            card = self._card_lines(index, col_width, selected, border_style)
            segments.append(card.lines[line_within])
        joined = Content("").join(segments)
        return Strip(joined.render_segments(self.visual_style)).simplify()


def _render_card_strip(
    row: CatalogRow, *, selected: bool, width: int, border_style: str, hovered: bool = False
) -> _CardLines:
    """Return the ``_CARD_HEIGHT`` content lines that make up one card slot.

    Every card paints a ``$panel`` body fill plus a round box border in
    ``_DEFAULT_BORDER_STYLE``; the selected card swaps the border color for
    ``border_style`` (the focused / blurred token picked by ``render_line``).
    The body is always panel-tinted so cards read as discrete tiles even on
    dark themes.
    """
    inner_width = max(3, width - _CARD_GUTTER)
    body_width = inner_width - 2  # subtract the two side-border columns
    body = (
        _frontier_lines(row)
        if row.kind == CatalogRowKind.FRONTIER
        else _local_lines(row, selected=selected or hovered, body_width=body_width)
    )
    # Gap between cards on the same row; theme-tinted so it reads as a card
    # separator, not as raw black.
    gap = Content.styled(" " * _CARD_GUTTER, _GAP_STYLE) if _CARD_GUTTER else Content("")

    body_padded = [_pad_line(line, body_width) for line in body[:_CARD_BODY_HEIGHT]]
    while len(body_padded) < _CARD_BODY_HEIGHT:
        body_padded.append(Content(" " * body_width))

    border_color = border_style if selected else _DEFAULT_BORDER_STYLE
    top = Content.styled(
        _BORDER_TOP_LEFT + _BORDER_HORIZONTAL * body_width + _BORDER_TOP_RIGHT,
        border_color,
    )
    bottom = Content.styled(
        _BORDER_BOTTOM_LEFT + _BORDER_HORIZONTAL * body_width + _BORDER_BOTTOM_RIGHT,
        border_color,
    )
    side = Content.styled(_BORDER_VERTICAL, border_color)

    framed = [top]
    for line in body_padded:
        # Wrap each padded body line in side bars, then layer the panel
        # background across the whole inner_width so the body reads as a
        # single tile (the bg covers any unstyled padding inside `_pad_line`).
        wrapped = Content.assemble(side, line, side)
        framed.append(wrapped.stylize_before(_CARD_BODY_STYLE))
    framed.append(bottom)

    return _CardLines(lines=[Content.assemble(line, gap) for line in framed])


def _pad_line(content: Content, width: int) -> Content:
    """Fit *content* to exactly *width* columns, padding or truncating.

    Truncating here rather than trusting each line builder keeps the card
    frame intact by construction: one over-wide line otherwise pushes its
    right border out and misaligns every card beside it in the row.
    """
    rendered_width = content.cell_length
    if rendered_width > width:
        return content.truncate(width, ellipsis=True)
    if rendered_width == width:
        return content
    return Content.assemble(content, Content(" " * (width - rendered_width)))


def _local_lines(
    row: LocalCatalogRow, *, selected: bool, body_width: int = _DEFAULT_BODY_WIDTH
) -> list[Content]:
    """Grid presentation of the shared card slots: every slot paints a line."""
    slots = _local_card_lines(row, selected=selected, body_width=body_width)
    lines = [line if line is not None else Content("") for line in slots]
    if selected:
        mark = Content.styled(f" {msg.CATALOG_INFO_MARK}", "$primary")
        name = _pad_line(lines[0], body_width - INFO_MARK_WIDTH)
        lines[0] = Content.assemble(name, mark)
    return lines


def _frontier_lines(row: FrontierCatalogRow) -> list[Content]:
    name = Content.styled(_truncate_name(row.name), "bold")
    pill_line = Content(" ").join(
        [pill(row.provider, "$accent", "$text"), _key_status_pill(row.key_status)]
    )
    info = Content.styled(f"Cloud via {row.provider} API", "$text-muted")
    # Frontier cards have no secondary pill line, but pad to _CARD_BODY_HEIGHT
    # so they align with local cards in the same grid row.
    return [name, pill_line, Content(""), info, Content(""), Content("")]


# _local_card_lines / _key_status_pill / _truncate_name and the fit / compat
# chips live in catalog_card_shared.
