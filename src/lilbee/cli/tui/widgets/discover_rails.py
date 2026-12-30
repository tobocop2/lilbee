"""Discover-tab rails: For You / Your Collection / Fresh.

Each rail is a small ModelGrid bound to a curated row slice the catalog
screen passes in via ``set_rails``. The widget owns layout (heading +
ModelGrid stack) and nothing else; row construction stays in the
catalog screen so the rails inherit every cache, fit-stamp, and routing
behavior the per-task tabs already have.

Rail headings are focusable so Tab cycles through them as named
landmarks; pressing Enter on a focused heading jumps focus down to
that rail's grid.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, cast

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll
from textual.widgets import Static

from lilbee.cli.tui.screens.catalog_utils import CatalogRow, LocalCatalogRow
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from lilbee.cli.tui.widgets.model_list import section_title

_CSS_FILE = Path(__file__).parent / "discover_rails.tcss"


class _RailHeading(Static, can_focus=True):
    """Focusable Static used as a rail heading.

    Tab cycles through these so keyboard users have a quick way to land
    on a category instead of arrow-walking through every card. Enter
    drops focus into the rail's grid so the user can immediately move
    the card cursor.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "focus_grid", "Open", show=False),
        Binding("space", "focus_grid", "Open", show=False),
    ]

    def __init__(self, label: str, *, rail_id: str, **kwargs: object) -> None:
        super().__init__(label, classes="discover-rail-heading", id=f"heading-{rail_id}", **kwargs)  # type: ignore[arg-type]
        self._rail_id = rail_id

    def action_focus_grid(self) -> None:
        parent = self.parent
        if parent is None:
            return
        try:
            grid = parent.query_one(f"#discover-grid-{self._rail_id}", ModelGrid)
        except Exception:
            return
        grid.focus()


class DiscoverRails(VerticalScroll):
    """Stack of three named rails. Each rail is a small ModelGrid.

    A scroll container, not a plain Vertical: the rails can exceed the pane
    height, and the card cursor's reveal path needs a scrollable ancestor to
    follow the highlight.
    """

    DEFAULT_CSS: ClassVar[str] = _CSS_FILE.read_text(encoding="utf-8") if _CSS_FILE.exists() else ""

    _RAIL_FOR_YOU = "For You"
    _RAIL_COLLECTION = "Your Collection"
    _RAIL_FRESH = "Fresh on the Hub"

    def compose(self) -> ComposeResult:
        for rail_id, label in (
            ("for-you", self._RAIL_FOR_YOU),
            ("collection", self._RAIL_COLLECTION),
            ("fresh", self._RAIL_FRESH),
        ):
            yield _RailHeading(label, rail_id=rail_id)
            yield ModelGrid(id=f"discover-grid-{rail_id}", classes="discover-rail-grid")

    def set_rails(
        self,
        *,
        for_you: list[LocalCatalogRow],
        collection: list[LocalCatalogRow],
        fresh: list[LocalCatalogRow],
        for_you_note: str = "",
    ) -> None:
        """Push three row slices into their respective rail grids.

        Empty lists render an empty grid (zero height); we don't omit
        the heading because a steady three-rail layout reads better than
        a layout that shifts when one rail has data and another doesn't.
        *for_you_note* is a line under the first heading.
        """
        heading = section_title(self._RAIL_FOR_YOU, for_you_note)
        self.query_one("#heading-for-you", _RailHeading).update(heading)
        self._set_rail("for-you", for_you)
        self._set_rail("collection", collection)
        self._set_rail("fresh", fresh)

    def shown_rows(self) -> dict[str, list[LocalCatalogRow]]:
        """The rows that the two rails with offers show now, by their ``set_rails`` names."""
        grids = {"for_you": "#discover-grid-for-you", "fresh": "#discover-grid-fresh"}
        return {
            name: cast(list[LocalCatalogRow], self.query_one(grid, ModelGrid).rows)
            for name, grid in grids.items()
        }

    def _set_rail(self, rail_id: str, rows: list[LocalCatalogRow]) -> None:
        try:
            grid = self.query_one(f"#discover-grid-{rail_id}", ModelGrid)
        except Exception:
            return
        # ModelGrid.set_rows takes the CatalogRow union; LocalCatalogRow is
        # a member but list invariance needs an explicit cast (mypy hint
        # references stable/common_issues#variance).
        grid.set_rows(cast(list[CatalogRow], rows))
