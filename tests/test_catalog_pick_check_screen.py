"""The catalog asks the engine about the picks in front and labels the others."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.errors import NoWidget

from lilbee.catalog.types import LoadAnswer, ModelFormat
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.format_rows import FormatRow
from lilbee.cli.tui.screens import catalog as screen_mod
from lilbee.cli.tui.screens.catalog_utils import LocalCatalogRow
from lilbee.cli.tui.widgets import catalog_card_shared, catalog_detail, model_list
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from lilbee.providers.fleet.load_check import LoadVerdict
from lilbee.runtime.hardware import FitChip, FitLevel
from tests._lilbee_app_test_host import LilbeeAppHost

_FITS = FitChip(FitLevel.FITS, 5.0)


def _row(ref: str, **fields: object) -> LocalCatalogRow:
    values: dict[str, object] = {
        "name": ref,
        "task": "chat",
        "params": "8B",
        "size": "4 GB",
        "quant": "Q4_K_M",
        "downloads": "1",
        "featured": True,
        "installed": False,
        "sort_downloads": 1,
        "sort_size": 4.0,
        "ref": ref,
        "fit": _FITS,
    }
    values.update(fields)
    return LocalCatalogRow(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("fields", "answer", "unchecked"),
    [
        ({}, None, True),
        ({}, LoadAnswer.NO_ANSWER, True),
        ({}, LoadAnswer.ACCEPTED, False),
        ({"featured": False}, None, False),
        ({"installed": True}, None, False),
        ({"fit": None}, None, False),
        ({"fit": FitChip(FitLevel.WONT_RUN, -1.0)}, None, False),
    ],
)
def test_only_a_pick_the_engine_accepted_says_that_it_fits(
    monkeypatch: pytest.MonkeyPatch, fields: dict, answer: LoadAnswer | None, unchecked: bool
) -> None:
    monkeypatch.setattr(screen_mod, "load_answer", lambda ref: answer)

    assert screen_mod._is_unchecked(_row("a/b", **fields)) is unchecked


def test_an_unchecked_row_reads_not_checked_in_the_card_and_the_list() -> None:
    row = _row("a/b", unchecked=True)

    lines = catalog_card_shared._local_card_lines(row, selected=False, body_width=60)
    card = "\n".join(str(line) for line in lines if line is not None)
    headline = "".join(str(part) for part in model_list._render_local_headline(row))

    for text in (card, headline):
        assert msg.CATALOG_NOT_CHECKED in text
        assert "fits" not in text
    assert msg.CATALOG_NOT_CHECKED in str(catalog_card_shared._unchecked_pill())


class _GridApp(App[None]):
    CSS = "VerticalScroll { height: 12; }"

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield ModelGrid([_row(f"a/model-{n}") for n in range(40)])


async def test_the_grid_names_only_the_rows_that_show() -> None:
    async with _GridApp().run_test(size=(60, 20)) as pilot:
        grid = pilot.app.query_one(ModelGrid)
        at_top = [row.ref for row in grid.rows_on_screen()]
        pilot.app.query_one(VerticalScroll).scroll_end(animate=False)
        await pilot.pause()
        at_end = [row.ref for row in grid.rows_on_screen()]
        grid.display = False
        await pilot.pause()

        assert at_top[0] == "a/model-0" and "a/model-39" not in at_top
        assert at_end[-1] == "a/model-39" and "a/model-0" not in at_end
        assert grid.rows_on_screen() == []


async def test_a_grid_that_is_not_on_a_screen_names_no_rows(monkeypatch) -> None:
    async with _GridApp().run_test(size=(60, 20)) as pilot:
        grid = pilot.app.query_one(ModelGrid)
        monkeypatch.setattr(pilot.app.screen, "find_widget", MagicMock(side_effect=NoWidget))

        assert grid.rows_on_screen() == []


class _App(LilbeeAppHost):
    pass


async def test_the_catalog_asks_about_the_highlighted_and_the_shown_picks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refs = ["a/first", "a/second", "a/third"]
    runs: list[tuple[list[str], bool]] = []

    def check(repos, engine_of, on_answer, *, budget=None, stopped):
        runs.append((list(repos), budget is not None))
        for repo in repos:
            verdict = LoadAnswer.REFUSED if repo == "a/second" else LoadAnswer.ACCEPTED
            on_answer(MagicMock(hf_repo=repo, display_name=repo), LoadVerdict(verdict))

    monkeypatch.setattr(screen_mod, "check_picks", check)
    monkeypatch.setattr(screen_mod, "unchecked_picks", lambda: [MagicMock(hf_repo=r) for r in refs])
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = screen_mod.CatalogScreen()
        notices: list[str] = []
        monkeypatch.setattr(screen, "_highlighted_refs", lambda: ["a/third"])
        monkeypatch.setattr(screen, "_refs_on_screen", lambda: ["a/first", "a/third", "a/second"])
        monkeypatch.setattr(screen, "notify", lambda text, **_: notices.append(str(text)))
        restamps: list[str] = []
        monkeypatch.setattr(screen, "_restamp_fit", lambda: restamps.append("fit"))
        monkeypatch.setattr(screen, "_fetch_families", lambda: restamps.append("families"))
        await pilot.app.push_screen(screen)
        await pilot.pause()
        screen._start_pick_check()
        await screen.workers.wait_for_complete()
        await pilot.pause()

        # The first run is all inside the limit; the refusal starts one more run.
        assert runs[:2] == [([], False), (["a/first", "a/third", "a/second"], True)]
        assert notices == [msg.CATALOG_PICK_REFUSED.format(name="a/second")]
        assert restamps.count("families") == 1 and restamps.count("fit") >= 2
        # A pick the limit left out is read when it is highlighted, and only once.
        assert runs[2:] == [(["a/third"], False), ([], True)]
        screen._start_pick_check()
        await screen.workers.wait_for_complete()
        assert len(runs) == 4

        screen._picks.budget.remaining = 0
        screen._picks.shown.discard("a/first")
        screen._start_pick_check()
        await screen.workers.wait_for_complete()
        assert len(runs) == 4


@pytest.mark.parametrize(
    ("featured", "answer", "claims"),
    [(True, None, False), (True, LoadAnswer.ACCEPTED, True), (False, None, True)],
)
async def test_the_format_picker_claims_no_fit_for_a_pick_not_accepted(
    monkeypatch: pytest.MonkeyPatch, featured: bool, answer: LoadAnswer | None, claims: bool
) -> None:
    rows = [
        FormatRow(ModelFormat.GGUF, True, "llama", 10, FitLevel.FITS, None),
        FormatRow(ModelFormat.MLX, False, "mlx", 10, FitLevel.WONT_RUN, None),
    ]
    monkeypatch.setattr(screen_mod, "unchecked_picks", tuple)
    monkeypatch.setattr(screen_mod, "format_rows", lambda *a: rows)
    monkeypatch.setattr(screen_mod, "load_answer", lambda ref: answer)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = screen_mod.CatalogScreen()
        await pilot.app.push_screen(screen)
        await pilot.pause()
        picked: list[list[FormatRow]] = []
        monkeypatch.setattr(screen, "_pick_format", lambda model, shown: picked.append(shown))

        model = MagicMock(featured=featured, hf_repo="a/b")
        await asyncio.to_thread(screen._offer_formats, model)
        await pilot.pause()

        assert [row.fit for row in picked[0]] == [
            FitLevel.FITS if claims else None,
            FitLevel.WONT_RUN,
        ]


async def test_the_catalog_reads_its_rows_from_the_tab_in_front(monkeypatch) -> None:
    monkeypatch.setattr(screen_mod, "unchecked_picks", tuple)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = screen_mod.CatalogScreen()
        await pilot.app.push_screen(screen)
        await pilot.pause()
        grid = MagicMock(has_focus=True, highlighted=1, rows=[_row("a/one"), _row("a/two")])
        grid.rows_on_screen.return_value = [_row("a/two")]
        monkeypatch.setattr(screen, "_active_grids", lambda: [grid])

        assert screen._highlighted_refs() == ["a/two"]
        assert screen._refs_on_screen() == ["a/one", "a/two"]


def test_the_drawer_shows_no_chip_glyph_for_a_size_of_an_unchecked_row() -> None:
    variant = MagicMock(label="Q4", size_gb=1.0, fit=_FITS)

    assert catalog_detail._render_sizes_block([variant], chips=False) == "Sizes\n  Q4  1.0 GB"
