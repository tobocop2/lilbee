"""The catalog screen shows hidden rows and lets the user pick a weight format."""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path

import pytest
from textual.app import ComposeResult
from textual.widgets import OptionList, Static

from _async_wait import wait_for_pull_check, wait_until
from conftest import stub_hf_listing
from lilbee.app.engine_service import EngineOption
from lilbee.catalog import query as _query
from lilbee.catalog.models import CatalogModel, CatalogResult
from lilbee.catalog.pull_fit import PullFit
from lilbee.catalog.runnable import EngineOffer, EngineState
from lilbee.catalog.types import ModelFormat, ModelTask
from lilbee.cli.tui.screens import catalog as catalog_screen
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_utils import LocalCatalogRow
from lilbee.cli.tui.widgets.catalog_detail import CatalogDetailDrawer
from lilbee.cli.tui.widgets.format_picker import FormatPicker
from lilbee.providers.fleet.engines import LLAMA, choice
from lilbee.providers.fleet.engines.base import EngineName
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.conformance.fake_adapter import BundledFakeAdapter


class _App(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield Static("host")


class _SafetensorsEngine(BundledFakeAdapter):
    name = "llama.cpp"
    formats = frozenset({"gguf", "safetensors"})
    architectures = frozenset({"gguf_arch"})


@pytest.fixture(autouse=True)
def _no_hub_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """The picker sizes a safetensors row from the Hub; keep these tests off the network."""
    monkeypatch.setattr(
        "lilbee.catalog.pull_fit.chat_pull_fit",
        lambda *_a, **_kw: PullFit(device_bytes=1, ctx=1, size_known=True, upper_bound=False),
    )


@pytest.fixture
def safetensors_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install an engine that loads safetensors, so a pull of that format has an engine."""
    monkeypatch.setitem(choice.ADAPTERS, EngineName.LLAMA, _SafetensorsEngine())  # type: ignore[arg-type]


def _llama_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offer llama.cpp alone, so a row of another format has no engine."""
    monkeypatch.setattr(
        _query, "default_offers", lambda: [EngineOffer(LLAMA, EngineState.INSTALLED)]
    )


def _row(repo: str, formats: frozenset[ModelFormat]) -> CatalogModel:
    return CatalogModel(
        hf_repo=repo,
        gguf_filename="*.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=10,
        task=ModelTask.CHAT,
        formats=formats,
    )


def _screen_text(screen: CatalogScreen) -> str:
    return "\n".join(str(w.render()) for w in screen.query(Static))


def _hidden_listing(monkeypatch: pytest.MonkeyPatch) -> None:
    _llama_only(monkeypatch)
    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    stub_hf_listing(
        monkeypatch,
        {
            "text-generation": [
                _row("a/both", frozenset({ModelFormat.GGUF})),
                _row("b/mlx-only", frozenset({ModelFormat.MLX})),
            ]
        },
    )


async def test_grid_scroll_hint_does_not_count_the_hidden_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _hidden_listing(monkeypatch)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        shown = await wait_until(pilot, lambda: "All 1 models loaded" in _screen_text(screen))
        assert shown, _screen_text(screen)
        assert screen._hidden_matches()
        assert "hidden" not in _screen_text(screen)
        assert "b/mlx-only" not in _screen_text(screen)


async def test_list_view_count_line_does_not_count_the_hidden_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _hidden_listing(monkeypatch)
    async with _App().run_test(size=(160, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await wait_until(pilot, lambda: bool(screen._hidden_matches()))
        await pilot.press("v")
        shown = await wait_until(pilot, lambda: "models  |  Press v" in _screen_text(screen))
        assert shown, _screen_text(screen)
        assert "hidden" not in _screen_text(screen)


async def test_a_repeated_hidden_row_counts_once_on_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two pages that both hide the same repo keep one hidden row."""
    _hidden_listing(monkeypatch)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await wait_until(pilot, lambda: bool(screen._hidden_matches()))
        screen._fetch_more_hf_for_task(ModelTask.CHAT, 0)
        await pilot.pause()
        assert list(screen._hidden_matches()) == ["b/mlx-only"]


async def test_a_next_page_asked_for_during_the_first_fetch_waits_for_the_first_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first page holds the most downloaded models, so its rows come first."""
    _hidden_listing(monkeypatch)
    release = threading.Event()
    offsets: list[int] = []
    size = catalog_screen._HF_PAGE_SIZE

    def held_listed_models(*_: object, **__: object) -> list[CatalogModel]:
        assert release.wait(30)
        return []

    def page(*, offset: int, limit: int, **_: object) -> CatalogResult:
        offsets.append(offset)
        # A full page: a cursor near the end of a short one asks for the next page by itself.
        gguf = frozenset({ModelFormat.GGUF})
        rows = [_row(f"org/repo-{n}", gguf) for n in range(offset, offset + size)]
        return CatalogResult(total=None, limit=limit, offset=offset, models=rows, has_more=True)

    monkeypatch.setattr(catalog_screen, "listed_models", held_listed_models)
    monkeypatch.setattr(catalog_screen, "get_catalog", page)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        try:
            assert await wait_until(pilot, lambda: ModelTask.CHAT in screen._hf_fetched_tasks)
            await pilot.press("2", "n")
            assert not screen._loading_more
        finally:
            release.set()
        assert await wait_until(pilot, lambda: bool(screen._hf_models), timeout=10)
        assert offsets == [0]
        await pilot.press("n")
        assert await wait_until(pilot, lambda: len(screen._hf_models) > size, timeout=10)
        assert offsets == [0, size]
        assert [m.hf_repo for m in screen._hf_models] == [f"org/repo-{n}" for n in range(2 * size)]


def _record_downloads(pilot_app: LilbeeAppHost) -> list[CatalogModel]:
    started: list[CatalogModel] = []

    def _record(model: CatalogModel, **_kw: object) -> str:
        started.append(model)
        return "task-id"

    pilot_app.task_bar.start_download = _record  # type: ignore[method-assign]
    return started


def _quiet(monkeypatch: pytest.MonkeyPatch, screen: CatalogScreen) -> None:
    monkeypatch.setattr(screen, "notify", lambda message, **_kw: None)
    monkeypatch.setattr("lilbee.cli.tui.screens.catalog.disk_shortfall", lambda *_a, **_kw: None)


async def test_install_of_a_two_format_row_offers_the_formats_and_pulls_the_chosen_one(
    monkeypatch: pytest.MonkeyPatch, safetensors_engine: None
) -> None:
    model = _row("acme/two", frozenset({ModelFormat.GGUF, ModelFormat.SAFETENSORS}))
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await pilot.pause()
        started = _record_downloads(pilot.app)
        _quiet(monkeypatch, screen)

        screen._install_model(model)
        await wait_for_pull_check(screen.app)
        assert await wait_until(
            pilot,
            lambda: (
                isinstance(pilot.app.screen, FormatPicker)
                and bool(pilot.app.screen.query(OptionList))
            ),
        )
        picker = pilot.app.screen
        assert [
            str(picker.query_one(OptionList).get_option_at_index(i).prompt).split()[0]
            for i in range(2)
        ] == [
            "gguf",
            "safetensors",
        ]
        assert started == []
        await pilot.press("down", "enter")
        assert await wait_until(pilot, lambda: bool(started))
        assert [(m.format, m.pull_ref) for m in started] == [
            (ModelFormat.SAFETENSORS, "acme/two#safetensors")
        ]


async def test_install_of_a_format_no_engine_loads_downloads_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a gguf engine is installed; the safetensors pick still downloads."""
    monkeypatch.setattr(
        "lilbee.cli.tui.format_rows.engine_service.engine_options",
        lambda _ref, _reads=None, declared=None: [EngineOption(choice.AUTO)],
    )
    model = _row("acme/two", frozenset({ModelFormat.GGUF, ModelFormat.SAFETENSORS}))
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await pilot.pause()
        started = _record_downloads(pilot.app)
        _quiet(monkeypatch, screen)
        notices: list[str] = []
        monkeypatch.setattr(screen, "notify", lambda message, **_kw: notices.append(str(message)))

        screen._install_model(model)
        await wait_for_pull_check(screen.app)
        assert await wait_until(pilot, lambda: isinstance(pilot.app.screen, FormatPicker))
        await pilot.press("down", "enter")
        assert await wait_until(pilot, lambda: bool(started))
        assert [(m.format, m.pull_ref) for m in started] == [
            (ModelFormat.SAFETENSORS, "acme/two#safetensors")
        ]
        assert not any("No installed engine" in n for n in notices)


async def test_escape_in_the_format_picker_installs_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _row("acme/two", frozenset({ModelFormat.GGUF, ModelFormat.SAFETENSORS}))
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await pilot.pause()
        started = _record_downloads(pilot.app)
        _quiet(monkeypatch, screen)

        screen._install_model(model)
        await wait_for_pull_check(screen.app)
        assert await wait_until(pilot, lambda: isinstance(pilot.app.screen, FormatPicker))
        await pilot.press("escape")
        assert await wait_until(pilot, lambda: pilot.app.screen is screen)
        assert started == []


def _plan_resolves(monkeypatch: pytest.MonkeyPatch, filename: str) -> None:
    """The pull plan picks *filename*, one byte on the Hub, and the repo lists no projector."""
    from lilbee.catalog import download

    monkeypatch.setattr(download, "resolve_filename", lambda *_a, **_kw: filename)
    monkeypatch.setattr(download, "fetch_remote_file", lambda *_a: download.RemoteFile(1, None))
    monkeypatch.setattr(download, "_resolve_mmproj_filename", lambda *_a: None)


async def test_install_of_a_one_format_row_asks_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _row("acme/one", frozenset({ModelFormat.GGUF}))
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await pilot.pause()
        started = _record_downloads(pilot.app)
        _quiet(monkeypatch, screen)
        _plan_resolves(monkeypatch, "x.gguf")

        screen._install_model(model)
        await wait_for_pull_check(screen.app)
        assert await wait_until(pilot, lambda: bool(started))
        assert pilot.app.screen is screen
        assert [m.pull_ref for m in started] == ["acme/one"]


def _detail_row(formats: frozenset[ModelFormat]) -> LocalCatalogRow:
    return LocalCatalogRow(
        name="Two",
        task=ModelTask.CHAT,
        params="8B",
        size="4.6 GB",
        quant="Q4_K_M",
        downloads="--",
        featured=False,
        installed=False,
        sort_downloads=0,
        sort_size=4.6,
        ref="acme/two",
        backend="native",
        catalog_model=_row("acme/two", formats),
    )


@pytest.mark.parametrize(
    ("formats", "shown"),
    [
        (frozenset({ModelFormat.GGUF, ModelFormat.SAFETENSORS}), True),
        (frozenset({ModelFormat.GGUF}), False),
    ],
    ids=["two-formats", "one-format"],
)
async def test_detail_pane_lists_formats_only_when_there_is_a_choice(
    formats: frozenset[ModelFormat], shown: bool
) -> None:
    class _Drawer(LilbeeAppHost):
        def compose(self) -> ComposeResult:
            yield CatalogDetailDrawer(id="catalog-detail-drawer")

    async with _Drawer().run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        drawer = pilot.app.query_one(CatalogDetailDrawer)
        drawer.update_for_row(_detail_row(formats))
        section = drawer.query_one("#catalog-detail-formats", Static)
        compat = drawer.query_one("#catalog-detail-compat", Static)
        await wait_until(pilot, lambda: bool(str(compat.render()).strip()))
        assert ("gguf" in str(section.render()) and "safetensors" in str(section.render())) is shown


async def test_a_search_result_adds_no_hidden_count(monkeypatch: pytest.MonkeyPatch) -> None:
    _llama_only(monkeypatch)
    from lilbee.app.services import get_services
    from lilbee.catalog.models import HfPage

    monkeypatch.setattr(_query, "get_picks", lambda **_: [])

    def _fetch(**kwargs: object) -> HfPage:
        if kwargs.get("search"):
            return HfPage(models=[_row("s/mlx-found", frozenset({ModelFormat.MLX}))])
        return HfPage(models=[_row("a/ok", frozenset({ModelFormat.GGUF}))])

    monkeypatch.setattr(get_services().hf_client, "fetch_models", _fetch)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await wait_until(pilot, lambda: "All 1 models loaded" in _screen_text(screen))
        assert "hidden" not in _screen_text(screen)
        screen._trigger_remote_search("found")
        assert await wait_until(pilot, lambda: "s/mlx-found" in screen._hidden_matches())
        await pilot.pause()
        assert "hidden" not in _screen_text(screen)


async def test_cut_short_hint_counts_no_hidden_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """A scan that stops at its bound with only hidden rows says so."""
    from lilbee.app.services import get_services
    from lilbee.catalog.models import HfPage

    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    seen: list[str] = []

    def _fetch(**kwargs: object) -> HfPage:
        repo = f"m/mlx-{len(seen)}"
        seen.append(repo)
        return HfPage(models=[_row(repo, frozenset({ModelFormat.MLX}))], next_cursor=str(len(seen)))

    monkeypatch.setattr(get_services().hf_client, "fetch_models", _fetch)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        assert await wait_until(pilot, lambda: ModelTask.CHAT in screen._hf_first_fetches)
        # The fetch marks the listing as cut short before it notes the hidden rows.
        await screen._hf_first_fetches[ModelTask.CHAT].wait()
        await pilot.pause()
        shown = await wait_until(
            pilot,
            lambda: "the listing stops here" in _screen_text(screen),
        )
        assert shown, _screen_text(screen)
        assert screen._hidden_matches()
        assert "hidden" not in _screen_text(screen)


async def test_install_of_a_file_already_on_disk_uses_it_and_pulls_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from lilbee.core.config import cfg

    (tmp_path / "x.gguf").write_bytes(b"x")
    monkeypatch.setattr(cfg, "models_dir", tmp_path)
    _plan_resolves(monkeypatch, "x.gguf")
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await pilot.pause()
        started = _record_downloads(pilot.app)
        picks: list[str] = []
        monkeypatch.setattr(
            "lilbee.cli.tui.screens.catalog.apply_model_pick",
            lambda _host, *, ref, **_kw: picks.append(ref),
        )
        row = _row("acme/one", frozenset({ModelFormat.GGUF}))

        screen._install_model(row)
        await wait_for_pull_check(screen.app)

        assert started == []
        assert picks == [row.pull_ref]


def test_the_download_task_pulls_by_the_format_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    from lilbee.app.models import PullResult, PullStatus
    from lilbee.cli.tui.widgets.task_bar_controller import _download_target

    pulled: list[str] = []

    def _pull(ref: str, *_a: object, **_kw: object) -> PullResult:
        pulled.append(ref)
        return PullResult(model=ref, source="native", status=PullStatus.OK)

    monkeypatch.setattr("lilbee.app.models.pull_model_data", _pull)
    model = _row("acme/two", frozenset({ModelFormat.GGUF, ModelFormat.MLX}))
    _download_target(object(), replace(model, format=ModelFormat.MLX))  # type: ignore[arg-type]
    _download_target(object(), model)  # type: ignore[arg-type]
    assert pulled == ["acme/two#mlx", "acme/two"]
