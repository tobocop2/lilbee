"""The catalog click census does not read the host and clicks inside the clip."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar

import pytest

from lilbee.catalog.types import ModelTask
from lilbee.cli.tui.screens import catalog as catalog_module
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from lilbee.core.config import cfg
from lilbee.modelhub.model_manager import RemoteModel
from tests._async_wait import laid_out, wait_until
from tests._tui_census import SurfaceApp, is_reached, open_surface, settle

NINE = [f"model{i}:{i}b" for i in range(9)]
SIZES = {"80x24": (80, 24), "120x40": (120, 40)}


class _Tags(BaseHTTPRequestHandler):
    names: ClassVar[list[str]] = []

    def do_GET(self) -> None:
        body = json.dumps(
            {
                "models": [
                    {"name": n, "details": {"family": "llama", "parameter_size": "4B"}}
                    for n in self.names
                ]
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        return


@pytest.fixture
def host_ollama(monkeypatch):
    """Serve a stand-in Ollama with nine models and point the configured address at it."""
    handler = type("Tags", (_Tags,), {"names": NINE})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(cfg, "ollama_base_url", f"http://127.0.0.1:{server.server_port}")
    yield
    server.shutdown()
    server.server_close()


def _installed_grids(screen: Any) -> list[ModelGrid]:
    return [g for g in screen.query(ModelGrid) if g.name == "Installed"]


def _inject(monkeypatch) -> None:
    models = [RemoteModel(n, ModelTask.CHAT, "llama", "4B", "ollama") for n in NINE]
    monkeypatch.setattr(catalog_module, "classify_all_remote_models", lambda **_: models)


def _visible_points(screen: Any, widget: Any) -> list[tuple[int, int]]:
    """Every screen cell of the widget that is on screen, found by asking the compositor."""
    clip = screen.find_widget(widget).clip
    shown = widget.region.intersection(clip)
    points = []
    for y in range(shown.y, shown.bottom):
        for x in range(shown.x, shown.right):
            hit = screen.get_widget_at(x, y)[0]
            if hit is widget or widget in hit.ancestors:
                points.append((x, y))
    return points


async def _tall_grid(pilot: Any, app: SurfaceApp) -> tuple[Any, ModelGrid]:
    screen = await open_surface(pilot, app)
    await wait_until(pilot, lambda: bool(_installed_grids(screen)), max_pauses=60)
    await settle(pilot)
    grid = await laid_out(pilot, _installed_grids(screen)[0])
    assert len(grid.rows) == len(NINE)
    return screen, grid


async def _clicked_indexes(pilot: Any, screen: Any, grid: ModelGrid) -> set[int]:
    """Click the top and the bottom visible row, left and right column; read each clip afresh."""
    found: set[int] = set()
    for where in ("top", "bottom"):
        shown = grid.region.intersection(screen.find_widget(grid).clip)
        y = shown.y + 1 if where == "top" else shown.bottom - 2
        for x in (grid.region.x + 2, grid.region.right - 3):
            grid.highlighted = None
            await pilot.click(offset=(x, y))
            await pilot.pause()
            if grid.highlighted is not None:
                found.add(grid.highlighted)
            if pilot.app.screen is not screen:
                # The click landed on the info mark and opened the details.
                await pilot.press("escape")
                await pilot.pause()
    return found


@pytest.mark.asyncio
@pytest.mark.parametrize("size_id", list(SIZES))
async def test_a_host_ollama_does_not_change_the_catalog_census(host_ollama, size_id: str) -> None:
    app = SurfaceApp(CatalogScreen)
    missed: list[str] = []
    async with app.run_test(size=SIZES[size_id]) as pilot:
        screen = await open_surface(pilot, app)
        await settle(pilot)
        assert not _installed_grids(screen), "a test run listed a model from the host"
        assert screen.focus_chain, "the census found nothing to click"
        for widget in screen.focus_chain:
            widget.scroll_visible(animate=False)
            await pilot.pause()
            if not is_reached(screen, widget):
                missed.append(f"{widget!r} region={widget.region}")
    assert not missed, f"a click does not reach: {missed}"


@pytest.mark.asyncio
@pytest.mark.parametrize("size_id", list(SIZES))
async def test_is_reached_agrees_with_a_scan_of_the_visible_cells(
    monkeypatch, size_id: str
) -> None:
    _inject(monkeypatch)
    app = SurfaceApp(CatalogScreen)
    wrong: list[str] = []
    async with app.run_test(size=SIZES[size_id]) as pilot:
        screen, _ = await _tall_grid(pilot, app)
        assert screen.focus_chain, "the census found nothing to click"
        for widget in screen.focus_chain:
            widget.scroll_visible(animate=False)
            await pilot.pause()
            truth = bool(_visible_points(screen, widget))
            if is_reached(screen, widget) != truth:
                wrong.append(f"{widget!r} region={widget.region} reachable={truth}")
    assert not wrong, f"is_reached disagrees with the compositor: {wrong}"


@pytest.mark.asyncio
async def test_the_cards_in_the_top_band_of_a_tall_grid_take_a_click(monkeypatch) -> None:
    _inject(monkeypatch)
    app = SurfaceApp(CatalogScreen)
    async with app.run_test(size=SIZES["80x24"]) as pilot:
        screen, grid = await _tall_grid(pilot, app)
        grid.scroll_visible(animate=False)
        await pilot.pause()
        found = await _clicked_indexes(pilot, screen, grid)
    assert 0 in found
    assert len(found) >= 2


@pytest.mark.asyncio
async def test_the_last_card_of_a_focused_tall_grid_takes_a_click_at_the_end(monkeypatch) -> None:
    _inject(monkeypatch)
    app = SurfaceApp(CatalogScreen)
    async with app.run_test(size=SIZES["80x24"]) as pilot:
        screen, grid = await _tall_grid(pilot, app)
        grid.focus()
        await pilot.pause()
        pane = next(a for a in list(grid.ancestors)[:-1] if a.max_scroll_y > 0)
        pane.scroll_end(animate=False)
        await pilot.pause()
        found = await _clicked_indexes(pilot, screen, grid)
    assert len(NINE) - 1 in found
