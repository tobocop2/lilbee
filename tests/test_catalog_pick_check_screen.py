"""The open catalog judges the rows in front, and moves none of them under the cursor."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from unittest.mock import MagicMock

import pytest
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.errors import NoWidget
from textual.pilot import Pilot
from textual.screen import Screen
from textual.widgets import Static, TabbedContent
from textual.worker import get_current_worker

from conftest import make_test_catalog_model
from lilbee.app.services import get_services
from lilbee.catalog import picks as picks_mod
from lilbee.catalog.header_standin import ByteBudget
from lilbee.catalog.models import CatalogModel, CatalogResult, HfPage, ModelFamily, ModelVariant
from lilbee.catalog.query import pipeline_to_task
from lilbee.catalog.types import LoadAnswer, ModelCompat, ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens import catalog as screen_mod
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_fit import FitBoard, key_of
from lilbee.cli.tui.screens.catalog_utils import LocalCatalogRow
from lilbee.cli.tui.widgets import catalog_card_shared, model_list
from lilbee.cli.tui.widgets.catalog_detail import CatalogDetailDrawer
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.cli.tui.widgets.discover_rails import DiscoverRails
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from lilbee.modelhub import fit_judge
from lilbee.modelhub.fit_judge import (
    NO_ANSWER,
    NO_ANSWER_YET,
    FileAnswer,
    KeptFits,
)
from lilbee.modelhub.pick_check import ModelNotLoadableError
from lilbee.providers.fleet.load_check import LoadVerdict
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.hardware import FitChip, FitLevel
from tests._async_wait import comes, laid_out, wait_until
from tests._lilbee_app_test_host import LilbeeAppHost, settle_workers

_FITS = FileAnswer(LoadVerdict(LoadAnswer.ACCEPTED), FitChip(FitLevel.FITS))
_TOO_BIG = FileAnswer(LoadVerdict(LoadAnswer.ACCEPTED), FitChip(FitLevel.WONT_RUN, "No room."))
_BROKEN = FileAnswer(LoadVerdict(LoadAnswer.REFUSED, "bad"), FitChip(FitLevel.WONT_RUN, "Broken."))
_FIRST_PICK = pytest.mark.parametrize(
    "first", [_FITS, _TOO_BIG, NO_ANSWER], ids=["runs", "does-not-run", "no-answer"]
)


@dataclass
class _Judge:
    """The answers by repo; a repo in *late* is answered only once *release* is set."""

    answers: dict[str, FileAnswer] = field(default_factory=dict)
    late: set[str] = field(default_factory=set)
    release: threading.Event = field(default_factory=threading.Event)
    asked: list[str] = field(default_factory=list)
    unlimited: list[str] = field(default_factory=list)
    threads: set[int] = field(default_factory=set)
    facts: str = "now"

    def check(
        self, _judge: object, model: CatalogModel, budget: ByteBudget | None = None
    ) -> FileAnswer:
        self.asked.append(model.hf_repo)
        if budget is None:
            self.unlimited.append(model.hf_repo)
        self.threads.add(threading.get_ident())
        if model.hf_repo in self.late:
            self.release.wait(timeout=30)
        return self.answers.get(model.hf_repo, _FITS)

    def kept(self, _judge: object) -> KeptFits:
        return KeptFits(dict.fromkeys(WorkerRole, self.facts), {}, None)


@pytest.fixture
def judge(monkeypatch: pytest.MonkeyPatch) -> _Judge:
    judge = _Judge()
    monkeypatch.setattr(
        fit_judge.FitJudge, "check", lambda self, model, **kw: judge.check(self, model, **kw)
    )
    monkeypatch.setattr(fit_judge.FitJudge, "kept", lambda self: judge.kept(self))
    empty = CatalogResult(total=0, limit=0, offset=0, models=[], has_more=False)
    monkeypatch.setattr(screen_mod, "get_catalog", lambda *a, **k: empty)
    monkeypatch.setattr(screen_mod, "classify_all_remote_models", lambda: [])
    monkeypatch.setattr("lilbee.modelhub.model_manager.discover_api_model_groups", lambda: [])
    return judge


def _family(name: str, size_mb: int, task: ModelTask = ModelTask.CHAT) -> ModelFamily:
    variant = ModelVariant(
        hf_repo=f"org/{name}",
        filename=f"{name}.gguf",
        param_count="",
        quant="Q4_K_M",
        size_mb=size_mb,
        compat=ModelCompat.SUPPORTED,
    )
    return ModelFamily(slug=name, name=name, task=task, description="x", variants=(variant,))


@pytest.fixture
def families(monkeypatch: pytest.MonkeyPatch, judge: _Judge) -> list[ModelFamily]:
    """Four chat picks, small to large."""
    families = [_family(name, 1024 * (n + 1)) for n, name in enumerate("abcd")]
    monkeypatch.setattr(screen_mod, "get_families", lambda **_kw: list(families))
    return families


class _App(LilbeeAppHost):
    landing: str | None = None

    def on_mount(self) -> None:
        self.push_screen(CatalogScreen(focus_task=self.landing))


class _DiscoverApp(_App):
    """Opens on Discover, so that no check of the Chat tab starts first."""

    landing = "discover"


@asynccontextmanager
async def _catalog(tab: str = "chat") -> AsyncIterator[tuple[Pilot, CatalogScreen]]:
    """The catalog with *tab* in front and its picks on the screen."""
    app = _DiscoverApp() if tab == "discover" else _App()
    async with app.run_test(size=(120, 40)) as pilot:
        assert await wait_until(pilot, lambda: isinstance(pilot.app.screen, CatalogScreen))
        screen = pilot.app.screen
        assert await wait_until(pilot, lambda: screen._activation_settled, timeout=30.0)
        await _open(pilot, screen, tab)
        yield pilot, screen


async def _open(pilot: Pilot, screen: CatalogScreen, tab: str) -> None:
    screen.query_one("#catalog-tabs", TabbedContent).active = tab
    assert await wait_until(pilot, lambda: screen._active_tab_id() == tab, timeout=30.0)
    assert await wait_until(pilot, lambda: bool(_names(screen)) or bool(_picks_of_discover(screen)))
    await pilot.pause()


def _grid(screen: CatalogScreen) -> ModelGrid | None:
    return next(iter(screen._active_grids()), None)


async def _hold(pilot: Pilot, grid: ModelGrid, index: int) -> None:
    """Put the cursor on row *index*; a row is held only once its grid has the focus."""
    grid.focus()
    assert await wait_until(pilot, lambda: grid.has_focus, timeout=30.0)
    grid.highlighted = index
    assert grid.held_rows() == [grid.rows[index]]


def _names(screen: CatalogScreen) -> str:
    grid = _grid(screen)
    return "" if grid is None else " ".join(r.name for r in grid.rows)


def _headings(screen: CatalogScreen) -> str:
    _grids, headings = screen_mod._shown_sections(screen._grid_container)
    return "\n".join(str(h.render()) for h in headings)


def _picks_of_discover(screen: CatalogScreen) -> list[str]:
    grid = screen.query_one("#discover-grid-for-you", ModelGrid)
    return [r.name for r in grid.rows]


def _fits(screen: CatalogScreen) -> dict[str, FitLevel | None]:
    grid = _grid(screen)
    assert grid is not None
    return {r.name: None if r.fit is None else r.fit.level for r in grid.rows}


async def _judged(pilot: Pilot, screen: CatalogScreen) -> None:
    """Wait until the tab in front has nothing left to judge."""
    tab = screen._active_tab_id()
    assert await wait_until(
        pilot, lambda: not screen._fit.running and tab in screen._fit.finished, timeout=30.0
    )
    await settle_workers(pilot)


async def test_each_pick_says_what_the_planner_answered(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    judge.answers = {"org/b": _TOO_BIG, "org/c": NO_ANSWER}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)

        assert _fits(screen) == {
            "a": FitLevel.FITS,
            "b": FitLevel.WONT_RUN,
            "c": None,
            "d": FitLevel.FITS,
        }
        grid = _grid(screen)
        assert grid is not None
        assert [r.name for r in grid.rows if r.unchecked] == ["c"]
        assert threading.get_ident() not in judge.threads


async def test_a_refused_pick_goes_behind_the_ones_that_run(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    judge.answers = {"org/b": _TOO_BIG}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        assert await wait_until(pilot, lambda: _names(screen) == "a c d b")


async def test_a_refused_first_row_is_behind_the_others_at_the_next_opening(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    judge.answers = {"org/a": _TOO_BIG}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        await _open(pilot, screen, "discover")
        await _judged(pilot, screen)
        await _open(pilot, screen, "chat")

        assert await wait_until(pilot, lambda: _names(screen) == "b c d a")


async def test_a_row_the_cursor_held_goes_back_at_the_next_opening(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    """Nothing was judged in between, so only the opening itself paints the new order."""
    judge.answers, judge.late = {"org/b": _TOO_BIG}, {"org/b"}
    chat = list(families)
    families[:] = [_family("e", 100, ModelTask.EMBEDDING)]
    async with _catalog("embed") as (pilot, screen):
        await _judged(pilot, screen)
        # The chat picks come only now: the catalog opens on their tab and would ask for "b" there.
        families.extend(chat)
        screen._families = list(families)
        screen._restamp_fit()
        await _open(pilot, screen, "chat")
        grid = _grid(screen)
        assert grid is not None
        await _hold(pilot, grid, 1)
        judge.release.set()
        assert await wait_until(pilot, lambda: _fits(screen)["b"] is FitLevel.WONT_RUN)
        await _judged(pilot, screen)
        assert _names(screen) == "a b c d"

        await _open(pilot, screen, "embed")
        await _open(pilot, screen, "chat")

        assert _names(screen) == "a c d b"


async def test_discover_keeps_a_refused_row_under_the_cursor(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    judge.answers, judge.late = {"org/a": _TOO_BIG}, {"org/a"}
    async with _catalog("discover") as (pilot, screen):
        grid = screen.query_one("#discover-grid-for-you", ModelGrid)
        await _hold(pilot, grid, 0)
        judge.release.set()
        await _judged(pilot, screen)
        assert _picks_of_discover(screen) == ["a"]

        screen.set_focus(None)
        assert await wait_until(pilot, lambda: _picks_of_discover(screen) == ["b"])


async def test_a_late_answer_does_not_move_the_row_under_the_cursor(
    judge: _Judge, families: list[ModelFamily], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enter acts on the row that the user looked at, also when it was refused meanwhile."""
    judge.answers, judge.late = {"org/b": _TOO_BIG}, {"org/b"}
    selected: list[str] = []
    monkeypatch.setattr(CatalogScreen, "_select_row", lambda self, row: selected.append(row.name))
    async with _catalog() as (pilot, screen):
        grid = _grid(screen)
        assert grid is not None
        await _hold(pilot, grid, 1)
        assert _names(screen) == "a b c d"

        judge.release.set()
        await _judged(pilot, screen)
        assert _fits(screen)["b"] is FitLevel.WONT_RUN
        assert _names(screen) == "a b c d"
        await pilot.press("enter")
        assert selected == ["b"]

        await pilot.press("left")
        assert await wait_until(pilot, lambda: _names(screen) == "a c d b")
        assert grid.highlighted == 0


async def test_a_late_answer_does_not_move_the_row_under_the_pointer(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    judge.answers, judge.late = {"org/a": _TOO_BIG}, {"org/a"}
    async with _catalog() as (pilot, screen):
        grid = _grid(screen)
        assert grid is not None
        screen.set_focus(None)
        await laid_out(pilot, grid)
        await pilot.hover(grid, offset=(grid.size.width - 5, 1))
        [pointed] = [r.name for r in grid.held_rows()]

        judge.release.set()
        await _judged(pilot, screen)

        assert [r.name for r in grid.held_rows()] == [pointed]
        assert _names(screen).split().index(pointed) == "abcd".index(pointed)


async def _activate_again(
    pilot: Pilot, screen: CatalogScreen, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Handle one more activation of the tab in front, as when its event comes late."""
    opened: list[str] = []
    real = FitBoard.open_tab

    def open_tab(board: FitBoard, tab: str, rows: list[LocalCatalogRow]) -> bool:
        opened.append(tab)
        return real(board, tab, rows)

    monkeypatch.setattr(FitBoard, "open_tab", open_tab)
    tabs = screen.query_one("#catalog-tabs", TabbedContent)
    tabs.post_message(TabbedContent.TabActivated(tabs, tabs.get_tab(tabs.active)))
    assert await wait_until(pilot, lambda: opened == [tabs.active], timeout=30.0)
    await pilot.pause()


async def _asked(pilot: Pilot, judge: _Judge, name: str) -> None:
    """Wait until the run asks for *name*: it holds the answer of each pick before that one."""
    assert await wait_until(pilot, lambda: judge.asked[-1:] == [f"org/{name}"], timeout=30.0)


async def _hold_by(
    pilot: Pilot, screen: CatalogScreen, grid: ModelGrid, index: int, held_by: str
) -> None:
    """Put the cursor or the pointer, and not the other, on row *index* of the first line."""
    if held_by == "cursor":
        await _hold(pilot, grid, index)
        return
    screen.set_focus(None)
    await laid_out(pilot, grid)
    width = grid.size.width // grid.columns_per_row
    await pilot.hover(grid, offset=(width * index + 5, 1))
    assert grid.held_rows() == [grid.rows[index]]


_HELD_BY = pytest.mark.parametrize("held_by", ["cursor", "pointer"])


@_HELD_BY
@pytest.mark.parametrize("answer", [NO_ANSWER, _TOO_BIG], ids=["no-answer", "does-not-run"])
@pytest.mark.parametrize("answered", range(1, 5))
async def test_a_late_activation_of_the_open_tab_moves_no_held_row(
    judge: _Judge,
    families: list[ModelFamily],
    monkeypatch: pytest.MonkeyPatch,
    answered: int,
    answer: FileAnswer,
    held_by: str,
) -> None:
    families.append(_family("e", 5 * 1024))
    judge.answers = {f"org/{name}": answer for name in "abcde"}
    judge.late = {f"org/{'abcde'[answered]}"}
    async with _catalog() as (pilot, screen):
        await _asked(pilot, judge, "abcde"[answered])
        grid = _grid(screen)
        assert grid is not None
        await _hold_by(pilot, screen, grid, 0, held_by)

        await _activate_again(pilot, screen, monkeypatch)

        assert _names(screen) == "a b c d e"
        assert [r.name for r in grid.held_rows()] == ["a"]
        assert grid.highlighted == 0
        judge.release.set()
        await _judged(pilot, screen)


async def test_a_section_kept_by_a_late_activation_gets_its_order_at_the_end(
    judge: _Judge, families: list[ModelFamily], monkeypatch: pytest.MonkeyPatch
) -> None:
    judge.answers, judge.late = {"org/a": _TOO_BIG}, {"org/b"}
    async with _catalog() as (pilot, screen):
        await _asked(pilot, judge, "b")
        grid = _grid(screen)
        assert grid is not None
        await _hold(pilot, grid, 2)
        await _activate_again(pilot, screen, monkeypatch)
        assert _names(screen) == "a b c d"

        judge.release.set()
        await _judged(pilot, screen)

        assert await wait_until(pilot, lambda: _names(screen) == "b d c a")
        assert grid.highlighted == 2


async def test_a_late_activation_orders_a_section_without_a_held_row(
    judge: _Judge, families: list[ModelFamily], monkeypatch: pytest.MonkeyPatch
) -> None:
    judge.answers, judge.late = {"org/a": _TOO_BIG}, {"org/b"}
    async with _catalog() as (pilot, screen):
        await _asked(pilot, judge, "b")
        screen.set_focus(None)
        # The grid holds its row until it handles its own blur.
        assert await wait_until(pilot, lambda: not screen._held_rows())
        await _activate_again(pilot, screen, monkeypatch)

        assert _names(screen) == "b c d a"
        judge.release.set()
        await _judged(pilot, screen)


@_HELD_BY
async def test_a_late_activation_of_discover_keeps_the_held_pick(
    judge: _Judge, families: list[ModelFamily], monkeypatch: pytest.MonkeyPatch, held_by: str
) -> None:
    """Enter acts on the model that the user looked at."""
    judge.answers, judge.late = {"org/a": _TOO_BIG}, {"org/a"}
    selected: list[str] = []
    monkeypatch.setattr(CatalogScreen, "_select_row", lambda self, row: selected.append(row.name))
    async with _catalog("discover") as (pilot, screen):
        await _asked(pilot, judge, "a")
        grid = screen.query_one("#discover-grid-for-you", ModelGrid)
        await _hold_by(pilot, screen, grid, 0, held_by)
        judge.release.set()
        await _judged(pilot, screen)
        assert _picks_of_discover(screen) == ["a"]
        await _activate_again(pilot, screen, monkeypatch)
        assert [r.name for r in grid.held_rows()] == ["a"]
        if held_by == "cursor":
            await pilot.press("enter")
            assert selected == ["a"]

        await _let_go(pilot, screen)
        assert await wait_until(pilot, lambda: _picks_of_discover(screen) == ["b"])


async def _let_go(pilot: Pilot, screen: CatalogScreen) -> None:
    """Take the cursor and the pointer off every row."""
    screen.set_focus(None)
    await pilot.hover("#catalog-tabs", offset=(1, 0))
    await pilot.pause()
    assert not screen._held_rows()


async def _change_facts(pilot: Pilot, judge: _Judge, screen: CatalogScreen, last: str) -> None:
    """The settings changed when the catalog resumes; *last* is the last pick that it asks for."""
    judge.asked.clear()
    judge.facts = "later"
    screen._resume_fits()
    assert await wait_until(pilot, lambda: f"org/{last}" in judge.asked, timeout=30.0)
    await _judged(pilot, screen)


@_HELD_BY
async def test_changed_facts_move_no_held_row(
    judge: _Judge, families: list[ModelFamily], held_by: str
) -> None:
    judge.answers = {"org/b": _TOO_BIG}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        assert await wait_until(pilot, lambda: _names(screen) == "a c d b")
        grid = _grid(screen)
        assert grid is not None
        await _hold_by(pilot, screen, grid, 1, held_by)
        judge.answers = {}

        await _change_facts(pilot, judge, screen, "d")

        assert _names(screen) == "a c d b"
        assert [r.name for r in grid.held_rows()] == ["c"]
        await _let_go(pilot, screen)
        assert await wait_until(pilot, lambda: _names(screen) == "a b c d")


@_HELD_BY
async def test_changed_facts_keep_the_held_pick_of_discover(
    judge: _Judge, families: list[ModelFamily], monkeypatch: pytest.MonkeyPatch, held_by: str
) -> None:
    judge.answers = {"org/a": _TOO_BIG}
    selected: list[str] = []
    monkeypatch.setattr(CatalogScreen, "_select_row", lambda self, row: selected.append(row.name))
    async with _catalog("discover") as (pilot, screen):
        screen.set_focus(None)
        await _judged(pilot, screen)
        assert await wait_until(pilot, lambda: _picks_of_discover(screen) == ["b"])
        grid = screen.query_one("#discover-grid-for-you", ModelGrid)
        await _hold_by(pilot, screen, grid, 0, held_by)
        judge.answers = {}

        await _change_facts(pilot, judge, screen, "a")

        assert [r.name for r in grid.held_rows()] == ["b"]
        if held_by == "cursor":
            await pilot.press("enter")
            assert selected == ["b"]
        await _let_go(pilot, screen)
        assert await wait_until(pilot, lambda: _picks_of_discover(screen) == ["a"])


async def test_an_answer_that_lands_after_the_tab_closed_leaves_that_tab_as_it_was(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    judge.answers, judge.late = {"org/a": _TOO_BIG}, {"org/a"}
    async with _catalog() as (pilot, screen):
        families.append(_family("e", 100, ModelTask.EMBEDDING))
        screen._families = list(families)
        screen._restamp_fit()
        await _open(pilot, screen, "embed")
        assert await wait_until(pilot, lambda: _names(screen) == "e")

        judge.release.set()
        await _judged(pilot, screen)

        assert _names(screen) == "e"


async def test_an_answer_that_lands_after_the_catalog_closed_changes_nothing(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    judge.answers, judge.late = {"org/a": _TOO_BIG}, {"org/a"}
    async with _catalog() as (pilot, screen):
        assert await wait_until(pilot, lambda: judge.asked == ["org/a"], timeout=30.0)
        await pilot.app.pop_screen()
        judge.release.set()
        assert await wait_until(pilot, lambda: not screen._fit.running, timeout=30.0)
        await settle_workers(pilot)

        assert judge.asked == ["org/a"]


async def test_the_highlighted_row_is_judged_past_the_header_limit_and_once(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        families.append(_family("e", 9000))
        screen._fit.budget.remaining = 0
        screen._families = list(families)
        screen._restamp_fit()
        await _judged(pilot, screen)
        assert "org/e" not in judge.asked

        grid = _grid(screen)
        assert grid is not None
        grid.focus()
        grid.highlighted = 4
        assert await wait_until(pilot, lambda: _fits(screen)["e"] is FitLevel.FITS)
        grid.highlighted = 3
        await _judged(pilot, screen)
        grid.highlighted = 4
        await _judged(pilot, screen)

        assert judge.asked.count("org/e") == 1


async def test_the_first_look_at_a_tab_keeps_to_the_header_limit_under_the_cursor(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        screen._fit.running = True
        screen._fit.finished.clear()
        families.append(_family("e", 9000))
        screen._families = list(families)
        screen._restamp_fit()
        assert await wait_until(pilot, lambda: "e" in _names(screen).split())
        grid = _grid(screen)
        assert grid is not None
        grid.focus()
        grid.highlighted = 4
        assert await wait_until(
            pilot, lambda: [r.name for r in screen._highlighted_rows()] == ["e"]
        )
        judge.unlimited.clear()

        screen._fit.running = False
        screen._start_fit_check()
        assert await wait_until(pilot, lambda: _fits(screen)["e"] is FitLevel.FITS)

        assert judge.asked.count("org/e") == 1
        assert judge.unlimited == []


async def test_a_row_without_an_answer_is_asked_once_more_and_no_more(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    judge.answers = {"org/c": NO_ANSWER}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        grid = _grid(screen)
        assert grid is not None
        grid.focus()
        for name in ("c", "a", "c", "a", "c"):
            grid.highlighted = _names(screen).split().index(name)
            await pilot.pause()
            await _judged(pilot, screen)

        assert judge.asked.count("org/c") == 2


async def test_a_tab_opened_past_the_header_limit_comes_to_rest_unjudged(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    """Only the row that gets the cursor is judged there."""
    families += [_family(name, size, ModelTask.EMBEDDING) for name, size in (("e", 1), ("f", 2))]
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        screen._fit.budget.remaining = 0
        await _open(pilot, screen, "embed")
        await _judged(pilot, screen)

        assert await wait_until(pilot, lambda: _fits(screen) == {"e": FitLevel.FITS, "f": None})
        assert judge.unlimited == ["org/e"]
        assert "org/f" not in judge.asked


async def test_the_cursor_row_is_judged_when_the_header_limit_ends_on_its_tab(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    """The cursor was there before the limit ended, so no move of it asks again."""
    families += [_family("e", 1, ModelTask.EMBEDDING)]
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        screen._fit.running = True
        await _open(pilot, screen, "embed")
        grid = _grid(screen)
        assert grid is not None
        await _hold(pilot, grid, 0)
        judge.unlimited.clear()

        screen._fit.budget.remaining = 0
        screen._fit.running = False
        screen._start_fit_check()

        assert await wait_until(pilot, lambda: _fits(screen) == {"e": FitLevel.FITS})
        assert judge.unlimited == ["org/e"]


async def test_the_drawer_takes_a_late_answer(judge: _Judge, families: list[ModelFamily]) -> None:
    judge.answers, judge.late = {"org/b": _TOO_BIG}, {"org/b"}
    async with _catalog() as (pilot, screen):
        grid = _grid(screen)
        assert grid is not None
        await _hold(pilot, grid, 1)

        def drawer() -> str:
            fit = screen.query_one(CatalogDetailDrawer).query_one("#catalog-detail-fit", Static)
            return str(fit.render())

        assert await wait_until(pilot, lambda: drawer() == msg.CATALOG_NOT_CHECKED)
        judge.release.set()
        await _judged(pilot, screen)

        assert await wait_until(pilot, lambda: "No room." in drawer())


async def test_the_list_judges_the_row_under_its_cursor(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        families.append(_family("e", 9000))
        screen._fit.budget.remaining = 0
        screen._families = list(families)
        screen._restamp_fit()
        await pilot.press("v")
        await _judged(pilot, screen)

        await pilot.press("G")

        assert await wait_until(pilot, lambda: "org/e" in judge.asked)


@pytest.fixture
def many_picks(judge: _Judge, families: list[ModelFamily]) -> list[ModelFamily]:
    """More chat picks than the screen shows, "a" and "b" first, and one embedding pick."""
    families[2:] = [_family(f"p{n}", 3000 + n) for n in range(32)]
    families.append(_family("e", 1, ModelTask.EMBEDDING))
    return families


async def _list_during_the_check(
    pilot: Pilot, judge: _Judge, screen: CatalogScreen, held: str = "a"
) -> None:
    """Open the list, until no card shows, while the pick *held* waits for its answer."""
    await _asked(pilot, judge, held)
    await pilot.press("v")
    grid = _grid(screen)
    assert grid is not None
    assert await wait_until(pilot, lambda: not screen._grid_view and not grid.rows_on_screen())


async def _check_ends(pilot: Pilot, judge: _Judge, screen: CatalogScreen) -> None:
    """The check ends, and asks again only for a pick that got no answer: once."""

    def asked_too_often() -> list[str]:
        allowed = {repo: 1 + (answer is NO_ANSWER) for repo, answer in judge.answers.items()}
        return [r for r, n in Counter(judge.asked).items() if n > allowed.get(r, 1)]

    await _judged(pilot, screen)
    assert not await comes(pilot, lambda: bool(asked_too_often()))


async def _go_to(pilot: Pilot, screen: CatalogScreen, tab: str) -> None:
    screen.query_one("#catalog-tabs", TabbedContent).active = tab
    assert await wait_until(pilot, lambda: screen._active_tab_id() == tab, timeout=30.0)


@_FIRST_PICK
@pytest.mark.parametrize("held", ["a", "b"])
@pytest.mark.parametrize("step", ["stay", "sort", "tab-and-back"])
async def test_the_check_ends_in_the_list(
    judge: _Judge, many_picks: list[ModelFamily], first: FileAnswer, held: str, step: str
) -> None:
    """The hidden grid keeps its old rows, so they say nothing about what was asked."""
    judge.answers, judge.late = {"org/a": first}, {f"org/{held}"}
    async with _catalog() as (pilot, screen):
        await _list_during_the_check(pilot, judge, screen, held)
        if step == "sort":
            await pilot.press("s")
        elif step == "tab-and-back":
            await _go_to(pilot, screen, "embed")
            await _go_to(pilot, screen, "chat")
        judge.release.set()

        await _check_ends(pilot, judge, screen)


@_FIRST_PICK
@pytest.mark.parametrize("back", ["during-the-check", "after-the-check"])
async def test_the_check_goes_on_when_the_grid_comes_back(
    judge: _Judge, many_picks: list[ModelFamily], first: FileAnswer, back: str
) -> None:
    judge.answers, judge.late = {"org/a": first}, {"org/a"}
    async with _catalog() as (pilot, screen):
        await _list_during_the_check(pilot, judge, screen)
        if back == "after-the-check":
            judge.release.set()
            await _judged(pilot, screen)
        await pilot.press("v")
        grid = _grid(screen)
        assert grid is not None
        judge.release.set()

        def shown() -> set[str]:
            return {r.ref for r in grid.rows_on_screen()}

        assert await wait_until(
            pilot, lambda: len(shown()) > 2 and shown() <= set(judge.asked), timeout=30.0
        )
        await _check_ends(pilot, judge, screen)


@_FIRST_PICK
async def test_the_check_of_a_second_catalog_ends(
    judge: _Judge, many_picks: list[ModelFamily], first: FileAnswer
) -> None:
    judge.answers, judge.late = {"org/a": first}, {"org/a"}
    async with _catalog() as (pilot, screen):
        await _list_during_the_check(pilot, judge, screen)
        await pilot.app.pop_screen()
        judge.release.set()
        await settle_workers(pilot)
        judge.asked.clear()

        second = CatalogScreen()
        await pilot.app.push_screen(second)
        assert await wait_until(pilot, lambda: second._activation_settled, timeout=30.0)
        await _open(pilot, second, "chat")

        await _check_ends(pilot, judge, second)
        assert "org/a" in judge.asked


async def test_a_pick_without_an_answer_gets_a_second_chance_in_the_list(
    judge: _Judge, many_picks: list[ModelFamily]
) -> None:
    judge.answers, judge.late = {"org/a": NO_ANSWER}, {"org/a"}
    async with _catalog() as (pilot, screen):
        await _list_during_the_check(pilot, judge, screen)
        judge.release.set()
        await _judged(pilot, screen)

        for key in ("G", "g"):
            await pilot.press(key)
            await _judged(pilot, screen)

        assert await wait_until(pilot, lambda: judge.asked.count("org/a") == 2, timeout=30.0)


async def _change_setting(pilot: Pilot, judge: _Judge, answers: dict[str, FileAnswer]) -> None:
    """Change a setting on another screen, then come back to the catalog."""
    judge.answers, judge.facts = answers, "later"
    judge.asked.clear()
    await pilot.app.push_screen(ConfirmDialog("t", "b"))
    await pilot.app.pop_screen()


async def test_the_check_ends_in_the_list_when_a_setting_makes_the_first_pick_run(
    judge: _Judge, many_picks: list[ModelFamily]
) -> None:
    judge.answers = {f.variants[0].hf_repo: NO_ANSWER for f in many_picks}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        await pilot.press("v")
        await _judged(pilot, screen)

        await _change_setting(pilot, judge, {})

        assert await wait_until(pilot, lambda: "org/a" in judge.asked, timeout=30.0)
        await _check_ends(pilot, judge, screen)


async def test_a_changed_setting_asks_for_each_shown_pick_of_the_grid_once(
    judge: _Judge, many_picks: list[ModelFamily]
) -> None:
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        shown = set(judge.asked)
        assert len(shown) > 2

        await _change_setting(pilot, judge, {})

        assert await wait_until(pilot, lambda: shown <= set(judge.asked), timeout=30.0)
        await _check_ends(pilot, judge, screen)


async def test_a_changed_setting_judges_the_list_again(
    judge: _Judge, many_picks: list[ModelFamily]
) -> None:
    judge.late = {"org/a"}
    async with _catalog() as (pilot, screen):
        await _list_during_the_check(pilot, judge, screen)
        judge.release.set()
        await _judged(pilot, screen)

        await _change_setting(pilot, judge, {"org/a": _TOO_BIG})

        def chip() -> FitLevel | None:
            row = next(r for r in screen._rows if r.name == "a")
            return row.fit and row.fit.level

        assert await wait_until(pilot, lambda: chip() is FitLevel.WONT_RUN, timeout=30.0)
        await _check_ends(pilot, judge, screen)


async def test_the_picks_show_when_the_kept_answers_cannot_be_read(
    judge: _Judge, families: list[ModelFamily], monkeypatch: pytest.MonkeyPatch
) -> None:
    checks: list[str] = []

    def unread(_self: object) -> KeptFits:
        checks.append(get_current_worker().name)
        raise OSError("no such folder")

    monkeypatch.setattr(fit_judge.FitJudge, "kept", unread)
    async with _catalog() as (pilot, screen):
        # The check ends with the error of the read, so a wait for its worker raises it.
        assert await wait_until(
            pilot,
            lambda: screen_mod._WORKER_CHECK_FITS in checks and not screen._fit.running,
            timeout=30.0,
        )

        assert _names(screen) == "a b c d"


async def test_a_changed_setting_judges_the_rows_again(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        before = judge.asked.count("org/b")
        judge.answers, judge.facts = {"org/b": _TOO_BIG}, "later"

        await pilot.app.push_screen(ConfirmDialog("t", "b"))
        await pilot.app.pop_screen()

        assert await wait_until(pilot, lambda: _fits(screen)["b"] is FitLevel.WONT_RUN)
        assert judge.asked.count("org/b") == before + 1


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch, families: list[ModelFamily]) -> list[str]:
    """The names of the rows built from a Hub or an installed model; the Hub offers "Hub"."""
    hub = make_test_catalog_model(hf_repo="other/Hub-GGUF")
    names: list[str] = []
    build = screen_mod.catalog_to_row

    def get_catalog(*_args: object, task: ModelTask, **_kw: object) -> CatalogResult:
        found = [hub] if task == ModelTask.CHAT else []
        return CatalogResult(total=1, limit=24, offset=0, models=found, has_more=False)

    def catalog_to_row(model: CatalogModel, *args: object) -> LocalCatalogRow:
        names.append(model.display_name)
        return build(model, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(screen_mod, "get_catalog", get_catalog)
    monkeypatch.setattr(screen_mod, "catalog_to_row", catalog_to_row)
    return names


def _drawn(screen: CatalogScreen, view: str) -> str:
    """The text that *view* draws for its rows."""
    if view == "list":
        return "\n".join(str(option.prompt) for option in screen._list_widget.options)
    grids = screen._active_grids()
    return "\n".join(grid.render_line(y).text for grid in grids for y in range(grid.size.height))


@pytest.mark.parametrize("view", ["grid", "list", "discover"])
async def test_an_answer_draws_its_chip_and_builds_no_row_again(
    judge: _Judge, built: list[str], view: str
) -> None:
    judge.answers = {"other/Hub-GGUF": NO_ANSWER}
    async with _catalog("discover" if view == "discover" else "chat") as (pilot, screen):
        if view == "list":
            await pilot.press("v")
        assert await wait_until(pilot, lambda: "Hub" in _drawn(screen, view), timeout=30.0)
        await _judged(pilot, screen)
        tight = msg.FORMAT_FIT_TIGHT
        assert tight not in _drawn(screen, view)
        built.clear()

        [hub] = screen._all_hf_rows()
        screen._fit.record(key_of(hub), FitChip(FitLevel.TIGHT))
        screen._restamp_fit()

        assert await wait_until(pilot, lambda: tight in _drawn(screen, view), timeout=30.0)
        assert built == []


@pytest.mark.parametrize("change", ["settings", "installed"])
async def test_a_change_that_a_row_shows_builds_the_rows_again(
    judge: _Judge, built: list[str], change: str
) -> None:
    async with _catalog() as (pilot, screen):
        assert await wait_until(pilot, lambda: "Hub" in _drawn(screen, "grid"), timeout=30.0)
        await _judged(pilot, screen)
        built.clear()

        if change == "settings":
            await _change_facts(pilot, judge, screen, "d")
        else:
            screen._fetch_installed_names()
            screen._refresh_view()

        assert "Hub" in built


async def test_discover_offers_the_next_pick_of_the_role(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    judge.answers = {"org/a": _TOO_BIG, "org/b": _TOO_BIG}
    async with _catalog("discover") as (pilot, screen):
        screen.set_focus(None)
        await _judged(pilot, screen)

        assert await wait_until(pilot, lambda: _picks_of_discover(screen) == ["c"])
        assert "org/d" not in judge.asked


async def test_a_computer_where_no_pick_runs_says_so(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    judge.answers, judge.late = {f"org/{name}": _TOO_BIG for name in "abcd"}, {"org/a"}
    async with _catalog("discover") as (pilot, screen):
        screen.set_focus(None)
        judge.release.set()
        await _judged(pilot, screen)
        assert await wait_until(pilot, lambda: _picks_of_discover(screen) == [])
        heading = screen.query_one(DiscoverRails).query_one("#heading-for-you")
        assert msg.CATALOG_NONE_RUNS in str(heading.render())

        screen.query_one("#catalog-tabs", TabbedContent).active = "chat"
        assert await wait_until(pilot, lambda: _names(screen) == "a b c d")
        assert await wait_until(pilot, lambda: msg.CATALOG_NONE_RUNS in _headings(screen))


async def test_a_tab_says_when_no_pick_is_known_to_run(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    judge.answers = {f"org/{name}": _TOO_BIG for name in "abd"} | {"org/c": NO_ANSWER}
    judge.late = {"org/a"}
    async with _catalog() as (pilot, screen):
        screen.set_focus(None)
        assert msg.CATALOG_NONE_RUNS_YET not in _headings(screen)
        judge.release.set()
        await _judged(pilot, screen)

        assert await wait_until(pilot, lambda: _names(screen) == "c a b d")
        assert await wait_until(pilot, lambda: msg.CATALOG_NONE_RUNS_YET in _headings(screen))


async def test_a_refusal_that_lands_on_another_tab_counts_at_the_return(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    judge.answers, judge.late = {"org/a": _TOO_BIG}, {"org/a"}
    async with _catalog() as (pilot, screen):
        assert _names(screen) == "a b c d"
        screen.query_one("#catalog-tabs", TabbedContent).active = "discover"
        await pilot.pause()
        judge.release.set()
        await _judged(pilot, screen)

        await _open(pilot, screen, "chat")

        assert _names(screen) == "b c d a"


@pytest.mark.live_picks
async def test_a_pick_the_engine_refuses_is_replaced_by_the_next_candidate(
    monkeypatch: pytest.MonkeyPatch, judge: _Judge
) -> None:
    models = [
        replace(
            make_test_catalog_model(
                hf_repo=f"e/embed-{n}-GGUF",
                gguf_filename=f"embed-{n}-Q4_K_M.gguf",
                task=ModelTask.EMBEDDING,
            ),
            architecture="nomic-bert",
        )
        for n in "abcdefghij"
    ]

    def fetch(**kw: object) -> HfPage:
        task = pipeline_to_task(str(kw.get("pipeline_tag", "")))
        return HfPage(models=list(models) if task == "embedding" else [])

    picks_mod.reset_picks()
    monkeypatch.setattr(get_services().hf_client, "fetch_models", fetch)
    judge.answers = {"e/embed-b-GGUF": _BROKEN}
    notices: list[str] = []
    monkeypatch.setattr(CatalogScreen, "notify", lambda self, text, **_: notices.append(str(text)))

    def refs(screen: CatalogScreen) -> set[str]:
        grid = _grid(screen)
        return set() if grid is None else {r.ref for r in grid.rows if r.kind == "local"}

    async with _catalog("embed") as (pilot, screen):
        assert await wait_until(pilot, lambda: "e/embed-i-GGUF" in refs(screen), timeout=30.0)
        await _judged(pilot, screen)

        assert refs(screen) == {f"e/embed-{n}-GGUF" for n in "acdefghi"}
        assert "e/embed-i-GGUF" in judge.asked
        assert len([n for n in notices if "engine cannot load" in n]) == 1
    picks_mod.reset_picks()


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The models that the catalog hands to the download queue."""
    queued: list[str] = []
    monkeypatch.setattr(screen_mod, "_pull_refusal", lambda model: None)
    monkeypatch.setattr(CatalogScreen, "_offer_or_save_engine", lambda *a: False)
    monkeypatch.setattr(
        CatalogScreen, "_enqueue_unless_pending", lambda self, model: queued.append(model.hf_repo)
    )
    return queued


@pytest.mark.parametrize(("key", "queued"), [("y", ["org/b"]), ("n", [])])
async def test_a_download_of_a_model_that_does_not_run_is_asked_first(
    judge: _Judge, families: list[ModelFamily], downloads: list[str], key: str, queued: list[str]
) -> None:
    judge.answers = {"org/b": _TOO_BIG}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        screen._install_variant(families[1].variants[0], families[1])
        assert await wait_until(pilot, lambda: isinstance(pilot.app.screen, ConfirmDialog))
        assert downloads == []

        await pilot.press(key)
        await settle_workers(pilot)

        assert downloads == queued
        assert pilot.app.screen is screen


async def test_a_refused_model_that_is_no_pick_is_asked_about_with_the_reason(
    judge: _Judge, families: list[ModelFamily], downloads: list[str]
) -> None:
    judge.answers = {"org/b": _BROKEN}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        screen._install_variant(families[1].variants[0], families[1])
        assert await wait_until(pilot, lambda: isinstance(pilot.app.screen, ConfirmDialog))

        shown = " ".join(str(part.render()) for part in pilot.app.screen.query(Static))
        assert "B does not run on this computer. Broken." in shown
        assert downloads == []


@pytest.mark.parametrize(
    ("answer", "is_pick"), [(_FITS, False), (NO_ANSWER, False), (_BROKEN, True)]
)
async def test_a_download_is_not_asked_about_otherwise(
    judge: _Judge,
    families: list[ModelFamily],
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
    answer: FileAnswer,
    is_pick: bool,
) -> None:
    """A pick that the engine refuses is refused by the download itself."""
    judge.answers = {"org/b": answer}
    if is_pick:
        pick = make_test_catalog_model(hf_repo="org/b")
        monkeypatch.setattr(picks_mod, "_resolve_picks", lambda **_: (pick,))
        picks_mod.reset_picks()
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        screen._install_variant(families[1].variants[0], families[1])
        assert await wait_until(pilot, lambda: bool(downloads))

        assert downloads == ["org/b"]
        assert pilot.app.screen is screen


def test_a_model_of_an_architecture_no_engine_loads_is_left_to_the_download(
    judge: _Judge,
) -> None:
    model = make_test_catalog_model(compat=ModelCompat.UNSUPPORTED)

    assert screen_mod._unfit_reason(model) is None
    assert judge.asked == []


def _local_row(name: str, **fields: object) -> LocalCatalogRow:
    values: dict[str, object] = {
        "name": name,
        "task": "chat",
        "params": "8B",
        "size": "4 GB",
        "quant": "Q4_K_M",
        "downloads": "1",
        "featured": True,
        "installed": False,
        "sort_downloads": 1,
        "sort_size": 4.0,
        "ref": name,
    }
    return LocalCatalogRow(**{**values, **fields})  # type: ignore[arg-type]


def test_an_unchecked_row_reads_not_checked_in_the_card_and_the_list() -> None:
    row = _local_row("a/b", unchecked=True)

    lines = catalog_card_shared._local_card_lines(row, selected=False, body_width=60)
    card = "\n".join(str(line) for line in lines if line is not None)
    headline = "".join(str(part) for part in model_list._render_local_headline(row))

    for text in (card, headline):
        assert msg.CATALOG_NOT_CHECKED in text
        assert "fits" not in text


class _GridApp(App[None]):
    CSS = "VerticalScroll { height: 12; }"

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield ModelGrid([_local_row(f"a/model-{n}") for n in range(40)])


async def test_the_grid_names_only_the_rows_that_show() -> None:
    async with _GridApp().run_test(size=(60, 20)) as pilot:
        grid = pilot.app.query_one(ModelGrid)
        at_top = [row.name for row in grid.rows_on_screen()]
        pilot.app.query_one(VerticalScroll).scroll_end(animate=False)
        assert await wait_until(
            pilot, lambda: "a/model-39" in [row.name for row in grid.rows_on_screen()]
        )
        at_end = [row.name for row in grid.rows_on_screen()]
        grid.display = False

        assert at_top[0] == "a/model-0" and "a/model-39" not in at_top
        assert at_end[-1] == "a/model-39" and "a/model-0" not in at_end
        assert await wait_until(pilot, lambda: grid.rows_on_screen() == [])


async def test_a_grid_that_is_not_on_a_screen_names_no_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _GridApp().run_test(size=(60, 20)) as pilot:
        grid = pilot.app.query_one(ModelGrid)
        monkeypatch.setattr(pilot.app.screen, "find_widget", MagicMock(side_effect=NoWidget))

        assert grid.rows_on_screen() == []


async def test_the_pointer_stays_on_a_row_that_kept_its_place() -> None:
    async with _GridApp().run_test(size=(60, 20)) as pilot:
        grid = pilot.app.query_one(ModelGrid)
        rows: list = list(grid.rows)
        await pilot.hover(grid, offset=(2, 1))

        def pointed() -> list[str]:
            return [r.name for r in grid.held_rows()]

        assert pointed() == ["a/model-0"]

        grid.set_rows([rows[0], *reversed(rows[1:])])
        assert pointed() == ["a/model-0"]
        assert [key_of(r) for r in grid.held_rows()] == [("a/model-0", "chat")]

        grid.set_rows(list(reversed(rows)))
        assert pointed() == []

        grid.set_rows([])
        assert grid.held_rows() == []


def _list_text(screen: CatalogScreen) -> str:
    """What the list shows now, line by line."""
    listed = screen._list_widget
    return "\n".join(listed.render_line(y).text for y in range(listed.size.height))


def _shows_all_asked(judge: _Judge, screen: CatalogScreen, names: list[str]) -> bool:
    """True when five or more of *names* show and each of them was asked."""
    text = _list_text(screen)
    shown = [n for n in names if n in text]
    return len(shown) >= 5 and all(f"org/{n}" in judge.asked for n in shown)


_EMBED_NAMES = [f"embed{n:02d}" for n in range(40)]
_CHAT_NAMES = [f"chat{n:02d}" for n in range(40)]


async def test_a_tab_first_opened_in_the_list_checks_the_rows_that_show(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    families[1:] = [_family(n, 100 + i, ModelTask.EMBEDDING) for i, n in enumerate(_EMBED_NAMES)]
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        await pilot.press("v")
        await _judged(pilot, screen)

        await _go_to(pilot, screen, "embed")

        assert await wait_until(
            pilot, lambda: _shows_all_asked(judge, screen, _EMBED_NAMES), timeout=30.0
        )
        await _judged(pilot, screen)
        assert f"org/{_EMBED_NAMES[-1]}" not in judge.asked


async def test_a_changed_setting_in_the_list_checks_the_rows_that_show(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    families[:] = [_family(n, 100 + i) for i, n in enumerate(_CHAT_NAMES)]
    judge.answers = {f"org/{n}": NO_ANSWER for n in _CHAT_NAMES}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        await pilot.press("v")
        await _judged(pilot, screen)

        await _change_setting(pilot, judge, {})

        assert await wait_until(
            pilot, lambda: _shows_all_asked(judge, screen, _CHAT_NAMES), timeout=30.0
        )


async def test_rows_scrolled_into_the_list_are_checked_and_the_view_stays(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    families[:] = [_family(n, 100 + i) for i, n in enumerate(_CHAT_NAMES)]
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        await pilot.press("v")
        await _judged(pilot, screen)
        listed = screen._list_widget
        assert f"org/{_CHAT_NAMES[-1]}" not in judge.asked

        listed.scroll_end(animate=False)

        assert await wait_until(
            pilot, lambda: f"org/{_CHAT_NAMES[-1]}" in judge.asked, timeout=30.0
        )
        await _judged(pilot, screen)
        assert listed.scroll_offset.y == listed.max_scroll_y > 0
        assert _CHAT_NAMES[-1] in _list_text(screen)
        assert listed.highlighted_row() is not None
        assert listed.highlighted_row().name == _CHAT_NAMES[0]


async def test_a_taller_list_checks_the_rows_that_now_show(
    judge: _Judge, families: list[ModelFamily]
) -> None:
    families[:] = [_family(n, 100 + i) for i, n in enumerate(_CHAT_NAMES)]
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        await pilot.press("v")
        await _judged(pilot, screen)
        before = len(set(judge.asked))

        await pilot.resize_terminal(120, 90)

        assert await wait_until(
            pilot,
            lambda: len(set(judge.asked)) > before and _shows_all_asked(judge, screen, _CHAT_NAMES),
            timeout=30.0,
        )


async def test_a_page_loaded_in_the_list_has_its_rows_checked(
    judge: _Judge, families: list[ModelFamily], monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = [make_test_catalog_model(hf_repo=f"other/{n}-GGUF") for n in ("First", "Next")]

    # The grid can load a page by itself, so the second page is empty until the list is up.
    offered: list[CatalogModel] = []

    def get_catalog(*_args: object, task: ModelTask, offset: int, **_kw: object) -> CatalogResult:
        found = offered if offset else pages[:1]
        found = found if task == ModelTask.CHAT else []
        more = not (offset and offered)
        return CatalogResult(total=2, limit=1, offset=offset, models=found, has_more=more)

    monkeypatch.setattr(screen_mod, "get_catalog", get_catalog)
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        await pilot.press("v")
        await _judged(pilot, screen)
        offered.append(pages[1])

        await pilot.press("n")

        assert await wait_until(pilot, lambda: "other/Next-GGUF" in judge.asked, timeout=30.0)
        assert "Next" in _list_text(screen)


_WAITS = 3


@pytest.fixture
def quick_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(screen_mod, "_RETRY_DELAYS_S", (1.0,) * _WAITS, raising=False)


@pytest.fixture
def slow_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(screen_mod, "_RETRY_DELAYS_S", (600.0,), raising=False)


async def test_a_check_that_failed_for_now_is_asked_again_and_shows_its_answer(
    judge: _Judge, families: list[ModelFamily], quick_retry: None
) -> None:
    judge.answers = {"org/b": NO_ANSWER_YET}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        judge.answers = {}

        assert await wait_until(pilot, lambda: _fits(screen)["b"] is FitLevel.FITS, timeout=30.0)


async def test_a_check_that_keeps_failing_is_asked_a_limited_number_of_times(
    judge: _Judge, families: list[ModelFamily], quick_retry: None
) -> None:
    judge.answers = {f"org/{name}": NO_ANSWER_YET for name in "abcd"}
    async with _catalog() as (pilot, screen):
        screen.set_focus(None)

        assert await wait_until(pilot, lambda: screen._fit.retries == _WAITS, timeout=30.0)
        await _judged(pilot, screen)
        asked = judge.asked.count("org/b")

        # One ask at the opening, then one after each wait.
        assert asked == 1 + _WAITS
        assert not await comes(pilot, lambda: judge.asked.count("org/b") > asked)


async def test_a_wait_that_ends_during_a_check_is_not_used_up(
    judge: _Judge, families: list[ModelFamily], slow_retry: None
) -> None:
    judge.answers = {"org/b": NO_ANSWER_YET}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        asked = judge.asked.count("org/b")
        screen._fit.running = True

        screen._ask_failed_again()

        screen._fit.running = False
        assert screen._fit.retries == 0
        assert judge.asked.count("org/b") == asked


async def test_no_event_asks_a_failed_check_again_before_its_wait_ends(
    judge: _Judge, families: list[ModelFamily], slow_retry: None
) -> None:
    judge.answers = {f"org/{name}": NO_ANSWER_YET for name in "abcd"}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        grid = _grid(screen)
        assert grid is not None
        await _hold(pilot, grid, 0)

        async def move_around() -> Counter[str]:
            for key in ("right", "right", "left", "left", "right", "left"):
                await pilot.press(key)
                await _judged(pilot, screen)
            return Counter(judge.asked)

        first = await move_around()

        assert await move_around() == first


async def test_a_check_without_an_answer_for_good_is_not_asked_again(
    judge: _Judge, families: list[ModelFamily], quick_retry: None
) -> None:
    judge.answers = {"org/b": NO_ANSWER}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)

        assert not await comes(pilot, lambda: judge.asked.count("org/b") > 1)


async def _cover(pilot: Pilot, over: Screen) -> None:
    """Put *over* over the catalog and take it away again."""
    await pilot.app.push_screen(over)
    await pilot.pause()
    await pilot.app.pop_screen()
    await pilot.pause()


async def test_closing_a_dialog_asks_no_failed_check_and_keeps_the_count(
    judge: _Judge, families: list[ModelFamily], quick_retry: None
) -> None:
    judge.answers = {"org/b": NO_ANSWER_YET}
    async with _catalog() as (pilot, screen):
        assert await wait_until(pilot, lambda: screen._fit.retries == _WAITS, timeout=30.0)
        await _judged(pilot, screen)
        asked = judge.asked.count("org/b")

        for _ in range(3):
            await _cover(pilot, ConfirmDialog("t", "b"))

        assert not await comes(pilot, lambda: judge.asked.count("org/b") > asked)
        assert screen._fit.retries == _WAITS


async def test_a_return_to_the_catalog_asks_no_failed_check_at_once(
    judge: _Judge, families: list[ModelFamily], slow_retry: None
) -> None:
    judge.answers = {"org/b": NO_ANSWER_YET}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        asked = judge.asked.count("org/b")

        await _cover(pilot, Screen())

        assert not await comes(pilot, lambda: judge.asked.count("org/b") > asked)


async def test_a_return_to_the_catalog_starts_the_waits_again(
    judge: _Judge, families: list[ModelFamily], quick_retry: None
) -> None:
    judge.answers = {"org/b": NO_ANSWER_YET}
    async with _catalog() as (pilot, screen):
        assert await wait_until(pilot, lambda: screen._fit.retries == _WAITS, timeout=30.0)
        await _judged(pilot, screen)
        asked = judge.asked.count("org/b")

        await _cover(pilot, Screen())

        again = asked + _WAITS
        assert await wait_until(pilot, lambda: judge.asked.count("org/b") == again, timeout=30.0)
        assert not await comes(pilot, lambda: judge.asked.count("org/b") > again)


@pytest.mark.parametrize("runs_before", [0, 1], ids=["first_run", "retry_run"])
async def test_a_run_that_ends_under_a_dialog_plans_the_next_wait(
    judge: _Judge, families: list[ModelFamily], quick_retry: None, runs_before: int
) -> None:
    # The last row of the walk: a run that ends under the dialog has no other row to ask.
    judge.answers = {"org/d": NO_ANSWER_YET}
    if not runs_before:
        judge.late = {"org/d"}
    async with _catalog() as (pilot, screen):
        if runs_before:
            await _judged(pilot, screen)
            judge.late = {"org/d"}
        held = runs_before + 1
        assert await wait_until(pilot, lambda: judge.asked.count("org/d") == held, timeout=30.0)
        await pilot.app.push_screen(ConfirmDialog("t", "b"))
        judge.release.set()
        assert await wait_until(pilot, lambda: not screen._fit.running, timeout=30.0)
        await pilot.app.pop_screen()

        all_tries = 1 + _WAITS
        assert await wait_until(
            pilot, lambda: judge.asked.count("org/d") >= all_tries, timeout=30.0
        )


async def test_a_run_that_ends_behind_another_screen_plans_no_wait(
    judge: _Judge, families: list[ModelFamily], slow_retry: None
) -> None:
    judge.answers, judge.late = {"org/d": NO_ANSWER_YET}, {"org/d"}
    async with _catalog() as (pilot, screen):
        assert await wait_until(pilot, lambda: judge.asked.count("org/d") == 1, timeout=30.0)
        await pilot.app.push_screen(Screen())
        judge.release.set()
        assert await wait_until(pilot, lambda: not screen._fit.running, timeout=30.0)
        assert not await comes(pilot, lambda: screen._fit.retry_timer is not None)

        await pilot.app.pop_screen()
        assert await wait_until(pilot, lambda: screen._fit.retry_timer is not None)
        assert not await comes(pilot, lambda: judge.asked.count("org/d") > 1)


async def test_a_wait_that_runs_at_a_return_still_ends(
    judge: _Judge, families: list[ModelFamily], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(screen_mod, "_RETRY_DELAYS_S", (5.0,), raising=False)
    judge.answers = {"org/b": NO_ANSWER_YET}
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        assert await wait_until(pilot, lambda: screen._fit.retry_timer is not None)
        asked = judge.asked.count("org/b")

        await _cover(pilot, Screen())

        assert await wait_until(pilot, lambda: judge.asked.count("org/b") > asked, timeout=30.0)


async def test_an_older_read_of_the_picks_cannot_bring_a_refused_one_back(
    judge: _Judge, families: list[ModelFamily], monkeypatch: pytest.MonkeyPatch
) -> None:
    releases = [threading.Event(), threading.Event()]
    reads: list[int] = []

    def held_read(**_kw: object) -> list[ModelFamily]:
        picks, turn = list(families), len(reads)
        reads.append(turn)
        releases[turn].wait(30.0)
        return picks

    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)
        monkeypatch.setattr(screen_mod, "get_families", held_read)
        try:
            for turn in (1, 2):
                del families[0]
                pilot.app.pick_refused_signal.publish(None)
                assert await wait_until(pilot, lambda n=turn: len(reads) == n, timeout=30.0)
            await pilot.pause()
            assert screen._families_in_flight

            releases[1].set()
            assert await wait_until(pilot, lambda: _names(screen) == "c d", timeout=30.0)
            releases[0].set()

            assert not await comes(pilot, lambda: _names(screen) != "c d")
        finally:
            for release in releases:
                release.set()


async def test_a_list_row_repainted_in_place_is_the_one_that_gets_selected(
    judge: _Judge, families: list[ModelFamily], monkeypatch: pytest.MonkeyPatch
) -> None:
    selected: list[object] = []
    monkeypatch.setattr(CatalogScreen, "_select_row", lambda _self, row: selected.append(row))
    async with _catalog() as (pilot, screen):
        await pilot.press("v")
        await _judged(pilot, screen)
        listed = screen._list_widget
        listed.focus()
        before = listed.highlighted_row()
        assert before is not None

        # Unchanged picks read again: new row objects in the same places.
        pilot.app.pick_refused_signal.publish(None)
        assert await wait_until(pilot, lambda: listed.highlighted_row() is not before, timeout=30.0)
        await _judged(pilot, screen)
        await pilot.press("enter")

        assert await wait_until(pilot, lambda: bool(selected))
        assert selected[0] is listed.highlighted_row()


async def test_the_next_failure_after_a_recovery_gets_every_wait_again(
    judge: _Judge, families: list[ModelFamily], quick_retry: None
) -> None:
    judge.answers = {"org/b": NO_ANSWER_YET}
    async with _catalog() as (pilot, screen):
        assert await wait_until(pilot, lambda: screen._fit.retries >= 1, timeout=30.0)
        judge.answers = {}
        assert await wait_until(pilot, lambda: screen._fit.retries == 0, timeout=30.0)


async def test_a_pick_refused_by_a_download_leaves_the_open_catalog(
    judge: _Judge, families: list[ModelFamily], monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _catalog() as (pilot, screen):
        await _judged(pilot, screen)

        def pull(*_args: object, **_kwargs: object) -> None:
            # As the pick list does it: a refused pick loses its place.
            del families[0]
            raise ModelNotLoadableError("The engine cannot load this file.")

        monkeypatch.setattr("lilbee.app.models.pull_model_data", pull)

        pilot.app.task_bar.start_download(make_test_catalog_model(hf_repo="org/a"))

        assert await wait_until(pilot, lambda: _names(screen) == "b c d", timeout=30.0)


async def test_a_hidden_grid_that_kept_the_focus_holds_no_row_at_the_return(
    judge: _Judge, families: list[ModelFamily], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A layout that comes late leaves the focus on the grid of the tab that was left."""
    monkeypatch.setattr(ModelGrid, "_on_hide", lambda self, event: event.prevent_default(), False)
    judge.answers, judge.late = {"org/a": _TOO_BIG}, {"org/a"}
    async with _catalog() as (pilot, screen):
        grid = _grid(screen)
        assert grid is not None
        await _hold(pilot, grid, 0)
        await _go_to(pilot, screen, "discover")
        judge.release.set()
        await _judged(pilot, screen)

        await _open(pilot, screen, "chat")

        assert await wait_until(pilot, lambda: _names(screen) == "b c d a", timeout=30.0)
