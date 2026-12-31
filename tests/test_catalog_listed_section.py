"""The rows of an engine's model list sit in their own catalog section, under the engine name."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from textual.app import ComposeResult
from textual.pilot import Pilot
from textual.widgets import Static

from _async_wait import wait_until
from conftest import stub_hf_listing
from lilbee.app import engine_service
from lilbee.app.services import get_services
from lilbee.catalog import query as _query
from lilbee.catalog import runnable
from lilbee.catalog.formatting import enrich_catalog
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.query import get_catalog, listed_models
from lilbee.catalog.types import KeyStatus, ModelCompat, ModelFormat, ModelTask
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.messages import in_app
from lilbee.cli.tui.screens import catalog as catalog_screen
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.catalog_grouping import PICKS_SECTION_HEADING, listed_sections
from lilbee.cli.tui.screens.catalog_utils import CatalogRowKind, catalog_to_row
from lilbee.cli.tui.widgets.catalog_card_shared import _local_card_lines
from lilbee.cli.tui.widgets.catalog_detail import _description_text
from lilbee.cli.tui.widgets.model_grid import ModelGrid
from lilbee.cli.tui.widgets.model_list import _local_meta_strip, section_title
from lilbee.mcp_server import catalog_browse
from lilbee.modelhub import model_manager
from lilbee.modelhub.model_manager.types import RemoteModel
from lilbee.providers.fleet import host_caps
from lilbee.providers.fleet.engines import lemonade
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.lemonade import LEMONADE
from lilbee.providers.fleet.engines.lemonade_models import parse_models
from lilbee.server.handlers.models import models_catalog
from tests._lilbee_app_test_host import LilbeeAppHost

PINNED = json.loads(
    (Path(__file__).parent / "fixtures" / "engine_model_lists" / "lemonade-pinned.json").read_text(
        encoding="utf-8"
    )
)
ROWS = parse_models(PINNED)
CHAT_REFS = [m.pull_ref for m in ROWS if m.task is ModelTask.CHAT]
XDNA2 = host_caps.collect(
    system="Linux", machine="x86_64", cpu_info={}, nvidia=None, accel_devices=[("0x1022", "0x17f0")]
)
UNREAD_NPU = host_caps.collect(
    system="Windows", machine="AMD64", cpu_info={}, nvidia=None, accel_devices=None
)
HEADING = "NPU models (Lemonade)"
INSTALL_MARK = "/engine install lemonade"
HUB_ROWS = 30
WORD = CHAT_REFS[0].split(":")[0]


def _hub_row(n: int, name: str = "model") -> CatalogModel:
    return CatalogModel(
        hf_repo=f"hub/{name}-{n}",
        gguf_filename="*.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=HUB_ROWS - n,
        task=ModelTask.CHAT,
    )


def _browse(
    monkeypatch: pytest.MonkeyPatch,
    host: host_caps.HostCaps = XDNA2,
    *,
    installed: bool = False,
    name: str = "model",
) -> None:
    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(lemonade.shutil, "which", lambda tool: "/bin/lemond" if installed else None)
    stub_hf_listing(monkeypatch, {"text-generation": [_hub_row(n, name) for n in range(HUB_ROWS)]})
    monkeypatch.setattr(get_services().hf_client, "fetch_engine_models", lambda engine: ROWS)


def _listed_row() -> CatalogModel:
    return dataclasses.replace(ROWS[0], listed_by=EngineName.LEMONADE)


def test_the_listed_rows_come_whole_and_the_catalog_can_leave_them_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _browse(monkeypatch)
    client = get_services().hf_client
    only = listed_models(ModelTask.CHAT, hf_client=client)
    assert [m.pull_ref for m in only] == CHAT_REFS
    assert {m.listed_by for m in only} == {EngineName.LEMONADE}
    rest = get_catalog(task=ModelTask.CHAT, listed=False, limit=10, hf_client=client)
    assert {m.listed_by for m in rest.models} == {None}
    assert len(rest.models) == 10
    both = get_catalog(task=ModelTask.CHAT, limit=100, hf_client=client)
    assert [m.pull_ref for m in both.models if m.listed_by] == CHAT_REFS


def test_a_listed_row_that_no_engine_runs_here_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _browse(monkeypatch)
    foreign = dataclasses.replace(ROWS[0], formats=frozenset({ModelFormat.MLX}))
    client = get_services().hf_client
    monkeypatch.setattr(client, "fetch_engine_models", lambda engine: [foreign, *ROWS])
    rows = listed_models(ModelTask.CHAT, hf_client=client)
    assert [m.pull_ref for m in rows] == CHAT_REFS


def test_an_installed_listed_row_stays_when_no_engine_lists_its_architecture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _browse(monkeypatch)
    monkeypatch.setattr(
        runnable,
        "judged",
        lambda model, engines, host: dataclasses.replace(model, compat=ModelCompat.UNSUPPORTED),
    )
    client = get_services().hf_client
    manager = SimpleNamespace(list_installed=lambda: [CHAT_REFS[0]])
    kept = listed_models(ModelTask.CHAT, hf_client=client, model_manager=manager)
    assert [m.pull_ref for m in kept] == CHAT_REFS[:1]
    assert listed_models(ModelTask.CHAT, hf_client=client) == []


def test_a_listing_without_the_listed_rows_leaves_the_installed_ones_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _browse(monkeypatch)
    client = get_services().hf_client
    local = dataclasses.replace(_hub_row(0), hf_repo="acme/local")
    manager = SimpleNamespace(
        list_installed=lambda: ["acme/local/m.gguf"], installed_entries=lambda: [local, ROWS[0]]
    )
    monkeypatch.setattr(client, "fetch_model", lambda repo, fmt: None)
    refs = {}
    for listed in (True, False):
        page = get_catalog(
            task=ModelTask.CHAT, listed=listed, limit=100, hf_client=client, model_manager=manager
        )
        refs[listed] = [m.pull_ref for m in page.models]
    hub = [f"hub/model-{n}" for n in range(HUB_ROWS)]
    assert sorted(refs[True]) == sorted(["acme/local", *CHAT_REFS, *hub])
    assert refs[False] == hub


def test_an_enriched_row_keeps_the_engine_name() -> None:
    page = _query.CatalogResult(total=1, limit=1, offset=0, models=[_listed_row()])
    assert [e.listed_by for e in enrich_catalog(page, set())] == [EngineName.LEMONADE]


async def test_the_rest_rows_say_which_engine_lists_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _browse(monkeypatch)
    page = await models_catalog(task="chat", limit=100)
    named = [m.listed_by for m in page.models]
    assert named.count(EngineName.LEMONADE) == len(CHAT_REFS)
    assert named.count(None) == len(named) - len(CHAT_REFS) > 0


def test_the_mcp_rows_say_which_engine_lists_them(monkeypatch: pytest.MonkeyPatch) -> None:
    _browse(monkeypatch)
    named = [m["listed_by"] for m in catalog_browse(task="chat", limit=100)["models"]]
    assert named.count(EngineName.LEMONADE) == len(CHAT_REFS)
    assert named.count(None) == len(named) - len(CHAT_REFS) > 0


@pytest.mark.parametrize(
    ("host", "installed", "requirement", "step"),
    [
        (XDNA2, True, "", ""),
        (XDNA2, False, "", INSTALL_MARK),
        (UNREAD_NPU, True, "These models need an AMD XDNA2 NPU.", ""),
    ],
    ids=["installed", "not-installed", "npu-unread"],
)
def test_the_notes_of_a_model_list(
    monkeypatch: pytest.MonkeyPatch,
    host: host_caps.HostCaps,
    installed: bool,
    requirement: str,
    step: str,
) -> None:
    _browse(monkeypatch, host, installed=installed)
    source = engine_service.read_engines().list_sources[EngineName.LEMONADE]
    assert source.requirement == requirement
    assert step in in_app(source.install_step)
    assert bool(source.install_step) is bool(step)


def test_the_install_step_names_the_install_command_of_a_published_pack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = dict(LEMONADE.pin_record(), sha256="0" * 64)
    monkeypatch.setattr(type(LEMONADE), "pin_record", lambda self: record)
    monkeypatch.setattr(runnable, "session_host", lambda: XDNA2)
    assert "lilbee engine install lemonade" in LEMONADE.install_step()


def test_one_section_per_engine_counts_its_rows_and_states_the_notes() -> None:
    rows = [catalog_to_row(_listed_row(), False), catalog_to_row(_hub_row(1), False)]
    sources = {EngineName.LEMONADE: engine_service.ModelListSource("Needs a part.", "Install it.")}
    (section,) = listed_sections(rows, sources)
    assert section.heading == HEADING
    assert section.rows == rows[:1]
    assert section.note.split("\n") == ["1 models", "Needs a part.", "Install it."]
    (bare,) = listed_sections(rows, {})
    assert bare.note == "1 models"
    assert str(section_title(HEADING, section.note)) == f"{HEADING}\n{section.note}"
    assert str(section_title(HEADING, "")) == HEADING


def test_a_listed_row_says_who_lists_it_and_when_it_downloads() -> None:
    note = msg.CATALOG_LISTED_ROW.format(engine="Lemonade")
    row = catalog_to_row(_listed_row(), False)
    assert note in _local_meta_strip(row)
    assert _description_text(row) == note
    absent = "\n".join(str(line) for line in _local_card_lines(row, selected=False) if line)
    assert "Lemonade" in absent and msg.CATALOG_LISTED_CARD in absent
    assert "installed" not in absent
    present = dataclasses.replace(row, installed=True)
    card = "\n".join(str(line) for line in _local_card_lines(present, selected=False) if line)
    assert "installed" in card and msg.CATALOG_LISTED_CARD in card


class _App(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield Static("host")


def _headings(screen: CatalogScreen) -> list[str]:
    return [str(w.render()) for w in screen._grid_container.query(".section-heading")]


def _texts(screen: CatalogScreen) -> str:
    return "\n".join(str(w.render()) for w in screen.query(Static))


def _listed_options(screen: CatalogScreen) -> list[str]:
    options = screen._list_widget
    return [str(options.get_option_at_index(i).prompt) for i in range(options.option_count)]


def _other_options(screen: CatalogScreen) -> list[str]:
    """The selectable list rows that no model list names."""
    options = screen._list_widget
    rows = [options.get_option_at_index(i) for i in range(options.option_count)]
    return [str(o.prompt) for o in rows if not o.disabled and "first use" not in str(o.prompt)]


async def _chat_tab(pilot: Pilot[None]) -> CatalogScreen:
    screen = CatalogScreen()
    await pilot.app.push_screen(screen)
    await pilot.press("2")
    await pilot.app.workers.wait_for_complete()
    shown = await wait_until(
        pilot, lambda: any(h.startswith(HEADING) for h in _headings(screen)), timeout=5.0
    )
    assert shown, _headings(screen)
    return screen


async def test_a_tab_key_pressed_as_the_screen_opens_still_fetches_that_tab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _browse(monkeypatch)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = CatalogScreen()
        await pilot.app.push_screen(screen)
        await pilot.press("3")
        shown = await wait_until(
            pilot, lambda: any(h.startswith(HEADING) for h in _headings(screen)), timeout=5.0
        )
        assert shown, _headings(screen)


async def test_the_screen_keeps_an_installed_listed_row_of_an_unlisted_architecture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _browse(monkeypatch)

    def judged(model: CatalogModel, engines: object, host: object) -> CatalogModel:
        if model.listed_by is None:
            return model
        return dataclasses.replace(model, compat=ModelCompat.UNSUPPORTED)

    monkeypatch.setattr(runnable, "judged", judged)
    monkeypatch.setattr(get_services().model_manager, "list_installed", lambda: [CHAT_REFS[0]])
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _chat_tab(pilot)
        assert _headings(screen)[-1].split("\n")[:2] == [HEADING, "1 models"]


async def test_an_installed_listed_model_has_one_row_in_its_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _browse(monkeypatch)
    held = ROWS[0]
    manager = get_services().model_manager
    monkeypatch.setattr(manager, "list_native_identities", lambda: frozenset({held.hf_repo}))
    monkeypatch.setattr(manager, "installed_entries", lambda: [held])
    monkeypatch.setattr(get_services().hf_client, "fetch_model", lambda repo, fmt: None)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _chat_tab(pilot)
        grids = screen._grid_container.query(ModelGrid)
        named = [(g.name, r) for g in grids for r in g.rows if r.ref == held.ref]
        assert [(name, r.listed_by, r.installed) for name, r in named] == [
            (HEADING, EngineName.LEMONADE, True)
        ]
        assert _headings(screen)[-1].split("\n")[1] == f"{len(CHAT_REFS)} models"
        rows = screen._all_installed_rows() + screen._all_hf_rows()
        assert [r.ref for r in rows if r.installed] == [held.ref]
        await pilot.press("1")
        collection = screen.query_one("#discover-grid-collection", ModelGrid)
        assert await wait_until(pilot, lambda: [r.ref for r in collection.rows] == [held.ref])


async def test_the_grid_keeps_the_other_rows_above_the_whole_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _browse(monkeypatch)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _chat_tab(pilot)
        last = _headings(screen)[-1]
        assert last.split("\n")[:2] == [HEADING, f"{len(CHAT_REFS)} models"]
        assert INSTALL_MARK in last
        names = [h.split("\n")[0] for h in _headings(screen)]
        assert names == [PICKS_SECTION_HEADING, "Chat", HEADING]
        picks, others, listed = screen._grid_container.query(ModelGrid)
        assert listed.name == HEADING
        assert {r.listed_by for g in (picks, others) for r in g.rows} == {None}
        assert len(others.rows) == catalog_screen._HF_PAGE_SIZE
        assert {r.listed_by for r in listed.rows} == {EngineName.LEMONADE}
        await pilot.press("n")
        # The count of the other rows leaves the listed rows out.
        all_loaded = msg.CATALOG_GRID_ALL_LOADED.format(count=HUB_ROWS)
        painted = await wait_until(pilot, lambda: all_loaded in _texts(screen), timeout=5.0)
        assert painted, _texts(screen)
        assert _headings(screen)[-1] == last


async def test_the_list_keeps_the_section_last_when_more_rows_arrive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _browse(monkeypatch, installed=True)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _chat_tab(pilot)
        await pilot.press("v")
        await wait_until(pilot, lambda: screen._list_widget.option_count > HUB_ROWS // 2)

        def section_at() -> int:
            prompts = _listed_options(screen)
            found = [i for i, p in enumerate(prompts) if p.startswith(HEADING)]
            return found[0] if found else -1

        await wait_until(pilot, lambda: section_at() >= 0, timeout=5.0)
        before = section_at()
        prompts = _listed_options(screen)
        assert INSTALL_MARK not in prompts[before]
        await pilot.press("n")
        await pilot.app.workers.wait_for_complete()
        await wait_until(pilot, lambda: section_at() > before, timeout=5.0)
        after = _listed_options(screen)
        assert len(after) - section_at() == len(prompts) - before
        label = str(screen.query_one("#sort-label", Static).render())
        others = len(screen._rows) - len(CHAT_REFS)
        assert f"|  {msg.CATALOG_LIST_COUNT.format(count=others)}" in label, label


def _options_by_heading(screen: CatalogScreen) -> list[tuple[str, str]]:
    """Each model row of the list view as ``(heading above it, ref)``."""
    options = screen._list_widget
    heading = ""
    shown: list[tuple[str, str]] = []
    for option in options.options:
        row = options.row_at(option.id)
        if row is None:
            heading = str(option.prompt).split("\n")[0]
        else:
            shown.append((heading, row.ref))
    return shown


async def test_the_list_shows_each_listed_row_once_and_only_in_its_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _browse(monkeypatch)
    listed = [m.ref for m in ROWS if m.task is ModelTask.CHAT]
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _chat_tab(pilot)
        await pilot.press("v")
        filled = await wait_until(
            pilot,
            lambda: HEADING in {h for h, _ in _options_by_heading(screen)},
            timeout=5.0,
        )
        assert filled, _listed_options(screen)
        shown = _options_by_heading(screen)
        assert len(shown) > len(listed), shown
        assert sorted((h, ref) for h, ref in shown if ref in listed) == sorted(
            (HEADING, ref) for ref in listed
        )


async def _search(pilot: Pilot[None], screen: CatalogScreen) -> None:
    await pilot.press("slash")
    await wait_until(pilot, lambda: screen._search_focused, timeout=5.0)
    await pilot.press(*WORD)
    await pilot.app.workers.wait_for_complete()


NOTES = [(XDNA2, INSTALL_MARK), (UNREAD_NPU, "These models need an AMD XDNA2 NPU.")]
NOTE_IDS = ["not-installed", "npu-unread"]


@pytest.mark.parametrize(("host", "note"), NOTES, ids=NOTE_IDS)
async def test_a_grid_search_keeps_the_section_and_its_notes(
    monkeypatch: pytest.MonkeyPatch, host: host_caps.HostCaps, note: str
) -> None:
    _browse(monkeypatch, host, name=WORD)
    # One search page holds every Hub match, so a listed row on it would push a Hub row off.
    monkeypatch.setattr(catalog_screen, "_HF_SEARCH_LIMIT", HUB_ROWS)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _chat_tab(pilot)
        await _search(pilot, screen)
        every_hub_row = msg.CATALOG_GRID_ALL_LOADED.format(count=HUB_ROWS)
        found = await wait_until(pilot, lambda: every_hub_row in _texts(screen), timeout=5.0)
        assert found, _texts(screen)
        headings = _headings(screen)
        assert [h.split("\n")[0] for h in headings] == [msg.HEADING_MATCHES, HEADING]
        others, listed = screen._grid_container.query(ModelGrid)
        assert {r.listed_by for r in others.rows} == {None}
        assert {r.listed_by for r in listed.rows} == {EngineName.LEMONADE}
        assert headings[1].split("\n")[1] == f"{len(listed.rows)} models"
        assert note in headings[1]


@pytest.mark.parametrize(("host", "note"), NOTES, ids=NOTE_IDS)
async def test_a_list_search_keeps_the_section_and_its_notes(
    monkeypatch: pytest.MonkeyPatch, host: host_caps.HostCaps, note: str
) -> None:
    _browse(monkeypatch, host, name=WORD)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _chat_tab(pilot)
        await pilot.press("v")
        await _search(pilot, screen)
        # The list's cache key ends in the search term that its rows were painted for.
        tab = screen._active_tab_id()
        painted = await wait_until(
            pilot, lambda: screen._list_cache_keys[tab][-1] == WORD, timeout=5.0
        )
        assert painted, _listed_options(screen)
        options = screen._list_widget
        prompts = _listed_options(screen)
        at = next(i for i, p in enumerate(prompts) if p.startswith(HEADING))
        end = at + 1
        while options.get_option_at_index(end).disabled:
            end += 1
        notes = "\n".join(prompts[at:end])
        rows = prompts[end:]
        assert rows and all("Lemonade" in row for row in rows), rows
        assert f"{len(rows)} models" in notes, notes
        assert note in notes, notes


async def test_the_list_filters_before_any_hub_search(monkeypatch: pytest.MonkeyPatch) -> None:
    _browse(monkeypatch)
    # A landed Hub search repaints the list, so none may start here.
    monkeypatch.setattr(CatalogScreen, "_REMOTE_SEARCH_DEBOUNCE_SECONDS", 3600.0)
    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _chat_tab(pilot)
        await pilot.press("v")
        painted = await wait_until(pilot, lambda: bool(_other_options(screen)), timeout=5.0)
        assert painted, _listed_options(screen)
        await _search(pilot, screen)
        filtered = await wait_until(pilot, lambda: not _other_options(screen), timeout=5.0)
        assert filtered, _listed_options(screen)
        prompts = _listed_options(screen)
        assert any(p.startswith(HEADING) for p in prompts), prompts


async def test_cloud_rows_follow_the_section_and_join_the_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _browse(monkeypatch)
    name = f"{WORD}-cloud"
    cloud = RemoteModel(
        name=name, task=ModelTask.CHAT, family="", parameter_size="", provider="OpenAI"
    )
    group = SimpleNamespace(provider="openai", key_status=KeyStatus.READY, models=[cloud])
    monkeypatch.setattr(model_manager, "discover_api_model_groups", lambda: [group])

    def names(screen: CatalogScreen) -> list[str]:
        return [h.split("\n")[0] for h in _headings(screen)]

    async with _App().run_test(size=(120, 40)) as pilot:
        screen = await _chat_tab(pilot)
        await pilot.press("o")
        await pilot.press("o")
        shown = await wait_until(
            pilot,
            lambda: names(screen) == [PICKS_SECTION_HEADING, "Chat", HEADING, "Cloud"],
            timeout=5.0,
        )
        assert shown, names(screen)
        await _search(pilot, screen)
        searched = await wait_until(
            pilot, lambda: names(screen) == [msg.HEADING_MATCHES, HEADING], timeout=5.0
        )
        assert searched, names(screen)
        matches = next(iter(screen._grid_container.query(ModelGrid)))
        assert [r.name for r in matches.rows if r.kind == CatalogRowKind.FRONTIER] == [name]
