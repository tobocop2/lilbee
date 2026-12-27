"""The main, Settings and catalog tab strips: the open tab, its number key and the task count."""

from __future__ import annotations

from typing import Any

import pytest
from rich.color import Color
from textual import events
from textual._xterm_parser import XTermParser
from textual.geometry import Region
from textual.widget import Widget
from textual.widgets import Footer, Input, Tab

from lilbee.app.themes import DARK_THEMES
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.screens.catalog import CatalogScreen
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.cli.tui.screens.settings import SettingsScreen
from lilbee.cli.tui.task_queue import TaskType
from lilbee.cli.tui.widgets.status_bar import ViewTab, ViewTabs
from lilbee.core.config import cfg
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import ready_services
from tests._tui_census import SurfaceApp, open_surface, settle

MINIMUM_CONTRAST = 3.0
TALL = (120, 40)
SHORT = (120, 24)
# The surface each strip is on, and the selector of its tabs.
STRIPS: tuple[tuple[type, str], ...] = (
    (ChatScreen, ".view-tab"),
    (SettingsScreen, "#settings-tabs Tab"),
    (CatalogScreen, "#catalog-tabs Tab"),
)


@pytest.fixture(autouse=True)
def _no_services_or_network(monkeypatch: pytest.MonkeyPatch):
    for name in (
        "_fetch_installed_names",
        "_fetch_families",
        "_fetch_remote_models",
        "_fetch_frontier_models",
        "_ensure_task_initial_fetch",
    ):
        monkeypatch.setattr(CatalogScreen, name, lambda *a, **k: None)
    monkeypatch.setattr("lilbee.cli.tui.app.draws_block_glyphs", lambda *a: True)
    snapshot = cfg.model_copy()
    with ready_services():
        yield
    for field_name in type(snapshot).model_fields:
        setattr(cfg, field_name, getattr(snapshot, field_name))


def _luminance(color: Color) -> float:
    def channel(value: int) -> float:
        scaled = value / 255
        return scaled / 12.92 if scaled <= 0.03928 else ((scaled + 0.055) / 1.055) ** 2.4

    red, green, blue = color.get_truecolor()
    return 0.2126 * channel(red) + 0.7152 * channel(green) + 0.0722 * channel(blue)


def _contrast(one: Color, other: Color) -> float:
    high, low = sorted((_luminance(one), _luminance(other)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _rows(widget: Widget) -> list[str]:
    size = widget.region.size
    return [strip.text for strip in widget.render_lines(Region(0, 0, size.width, size.height))]


def _tabs(screen: Any, selector: str) -> list[Widget]:
    return [tab for tab in screen.query(selector) if tab.display]


def _pair(screen: Any, selector: str) -> tuple[Widget, Widget]:
    """The open tab of the strip and one that is not open."""
    tabs = _tabs(screen, selector)
    active = [tab for tab in tabs if tab.has_class("-active")]
    assert len(active) == 1, [tab.id for tab in tabs]
    inactive = next(tab for tab in tabs if tab is not active[0])
    return active[0], inactive


@pytest.mark.parametrize(("surface", "selector"), STRIPS)
@pytest.mark.parametrize("size", [TALL, SHORT])
async def test_the_open_tab_stands_out_from_its_strip_in_every_theme(
    surface: type, selector: str, size: tuple[int, int]
) -> None:
    app = SurfaceApp(surface)
    async with app.run_test(size=size) as pilot:
        screen: Any = await open_surface(pilot, app)
        assert DARK_THEMES
        failures: list[str] = []
        for theme in DARK_THEMES:
            app.theme = theme
            await settle(pilot)
            active, inactive = _pair(screen, selector)
            label_row = active.region.bottom - 1
            stripe = screen.get_style_at(active.region.x, label_row)
            strip = screen.get_style_at(inactive.region.right - 1, label_row).bgcolor
            label = screen.get_style_at(active.region.x + 3, label_row)
            page = screen.get_style_at(active.region.x + 1, label_row).bgcolor
            checks = {
                "stripe": _contrast(stripe.color, strip),
                "label": _contrast(label.color, page),
            }
            if size == TALL:
                edge = screen.get_style_at(active.region.x + 1, active.region.y)
                checks["edge"] = _contrast(edge.color, strip)
            failures += [
                f"{theme} {name} {ratio:.2f}"
                for name, ratio in checks.items()
                if ratio < MINIMUM_CONTRAST
            ]
            assert page != strip, theme
        assert not failures, failures


@pytest.mark.parametrize(("surface", "selector"), STRIPS)
async def test_the_open_tab_has_a_stripe_and_a_raised_edge(surface: type, selector: str) -> None:
    app = SurfaceApp(surface)
    async with app.run_test(size=TALL) as pilot:
        screen: Any = await open_surface(pilot, app)
        active, inactive = _pair(screen, selector)
        edge, labels = _rows(active)
        assert set(edge) == {"▄"}
        assert labels.startswith("▎")
        other_edge, other_labels = _rows(inactive)
        assert set(other_edge) == {" "}
        assert other_labels.startswith("▏")


@pytest.mark.parametrize(("surface", "selector"), STRIPS)
async def test_a_short_terminal_drops_the_raised_edge(surface: type, selector: str) -> None:
    app = SurfaceApp(surface)
    async with app.run_test(size=SHORT) as pilot:
        screen: Any = await open_surface(pilot, app)
        active, _ = _pair(screen, selector)
        assert active.region.height == 1
        assert _rows(active)[0].startswith("▎")
        await pilot.resize_terminal(*TALL)
        assert await wait_until(pilot, lambda: active.region.height == 2)


@pytest.mark.parametrize(("surface", "selector"), STRIPS)
async def test_a_terminal_without_block_glyphs_draws_box_rails(
    monkeypatch: pytest.MonkeyPatch, surface: type, selector: str
) -> None:
    monkeypatch.setattr("lilbee.cli.tui.app.draws_block_glyphs", lambda *a: False)
    app = SurfaceApp(surface)
    async with app.run_test(size=TALL) as pilot:
        screen: Any = await open_surface(pilot, app)
        active, inactive = _pair(screen, selector)
        edge, labels = _rows(active)
        assert "─" in edge and "▄" not in edge
        assert labels.startswith("│")
        assert _rows(inactive)[1].startswith("│")


async def test_each_main_tab_shows_its_number() -> None:
    cfg.wiki = False
    app = SurfaceApp(ChatScreen)
    async with app.run_test(size=TALL) as pilot:
        screen: Any = await open_surface(pilot, app)
        shown = [str(tab.render()) for tab in _tabs(screen, ".view-tab")]
        assert shown == [f"{i} {name}" for i, name in enumerate(msg.get_nav_views(), start=1)]
        cfg.wiki = True
        app.settings_changed_signal.publish(("wiki", True))
        assert await wait_until(
            pilot,
            lambda: (
                [str(t.render()) for t in _tabs(screen, ".view-tab")]
                == [f"{i} {name}" for i, name in enumerate(msg.get_nav_views(), start=1)]
            ),
        )
        assert str(screen.query_one("#view-tab-fleet", ViewTab).render()) == "7 Fleet"


async def test_the_footer_shows_the_key_form_of_the_numbers() -> None:
    app = SurfaceApp(ChatScreen)
    async with app.run_test(size=(200, 40)) as pilot:
        screen: Any = await open_surface(pilot, app)
        footer = screen.query_one(Footer)
        text = " ".join(row for child in footer.query("FooterKey") for row in _rows(child))
        assert "alt+number" in text, text


async def test_the_number_key_opens_the_tab() -> None:
    cfg.wiki = False
    app = SurfaceApp(SettingsScreen)
    async with app.run_test(size=TALL) as pilot:
        await open_surface(pilot, app)
        for number, view in ((2, msg.CATALOG_VIEW), (1, msg.DEFAULT_VIEW), (4, "Settings")):
            await pilot.press(f"alt+{number}")
            assert await wait_until(pilot, lambda view=view: app.active_view == view)
            await settle(pilot)


async def test_a_number_past_the_last_tab_does_nothing() -> None:
    cfg.wiki = False
    app = SurfaceApp(ChatScreen)
    async with app.run_test(size=TALL) as pilot:
        await open_surface(pilot, app)
        await pilot.press("alt+8")
        await settle(pilot)
        assert app.active_view == msg.DEFAULT_VIEW


def _terminal_keys(sequence: str) -> list[events.Key]:
    """The key events the terminal reader makes of *sequence*."""
    return [e for e in XTermParser().feed(sequence) if isinstance(e, events.Key)]


# alt+4 as the kitty keyboard protocol sends it.
_KITTY_ALT_4 = "\x1b[52;3u"


def test_the_terminal_reader_gives_alt_and_a_number_in_both_forms() -> None:
    (kitty,) = _terminal_keys(_KITTY_ALT_4)
    assert kitty.key == "alt+4"
    for number, character in enumerate("¡™£¢∞§¶•", start=1):
        (legacy,) = _terminal_keys(f"\x1b{number}")
        assert legacy.character == character


@pytest.mark.parametrize("sequence", [_KITTY_ALT_4, "\x1b4"])
async def test_the_number_key_opens_the_tab_from_the_terminal_bytes(sequence: str) -> None:
    cfg.wiki = False
    app = SurfaceApp(SettingsScreen)
    async with app.run_test(size=TALL) as pilot:
        await open_surface(pilot, app)
        await pilot.press("alt+1")
        assert await wait_until(pilot, lambda: app.active_view == msg.DEFAULT_VIEW)
        await settle(pilot)
        await pilot.press("escape")
        await settle(pilot)
        app.post_message(_terminal_keys(sequence)[0])
        assert await wait_until(pilot, lambda: app.active_view == "Settings")


@pytest.mark.parametrize(("sequence", "typed"), [(_KITTY_ALT_4, ""), ("\x1b4", "¢")])
async def test_the_number_key_writes_no_number_into_a_text_field(sequence: str, typed: str) -> None:
    cfg.wiki = False
    app = SurfaceApp(CatalogScreen)
    async with app.run_test(size=TALL) as pilot:
        screen: Any = await open_surface(pilot, app)
        await pilot.press("slash")
        search = screen.query_one("#catalog-search", Input)
        assert await wait_until(pilot, lambda: app.focused is search)
        app.post_message(_terminal_keys(sequence)[0])
        await settle(pilot)
        assert search.value == typed
        # Only the alt key leaves the field; the character is text there.
        assert app.active_view == ("Settings" if not typed else msg.DEFAULT_VIEW)


async def test_the_number_key_writes_nothing_over_a_dialog() -> None:
    from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog

    app = SurfaceApp(SettingsScreen)
    async with app.run_test(size=TALL) as pilot:
        await open_surface(pilot, app)
        await app.push_screen(ConfirmDialog("title", "message"))
        await settle(pilot)
        await pilot.press("alt+2")
        await settle(pilot)
        assert isinstance(app.screen, ConfirmDialog)


async def test_plain_numbers_still_pick_the_catalog_tab() -> None:
    app = SurfaceApp(CatalogScreen)
    async with app.run_test(size=TALL) as pilot:
        screen: Any = await open_surface(pilot, app)
        await pilot.press("3")
        embed = screen.query("#catalog-tabs Tab")[2]
        assert await wait_until(pilot, lambda: embed.has_class("-active"))
        assert app.active_view == msg.DEFAULT_VIEW


async def test_tasks_shows_how_many_tasks_run() -> None:
    app = SurfaceApp(ChatScreen)
    async with app.run_test(size=TALL) as pilot:
        screen: Any = await open_surface(pilot, app)
        tab = screen.query_one("#view-tab-tasks", ViewTab)
        queue = app.task_bar.queue
        number = msg.get_nav_views().index(msg.TASKS_VIEW) + 1
        plain = f"{number} {msg.TASKS_VIEW}"
        first = queue.enqueue(lambda: None, "one", TaskType.SYNC)
        queue.enqueue(lambda: None, "two", TaskType.CRAWL)
        queue.advance(TaskType.SYNC)
        queue.advance(TaskType.CRAWL)
        assert await wait_until(pilot, lambda: str(tab.render()) == f"{plain} (2)")
        queue.complete_task(first)
        assert await wait_until(pilot, lambda: str(tab.render()) == f"{plain} (1)")
        for task in queue.active_tasks:
            queue.complete_task(task.task_id)
        assert await wait_until(pilot, lambda: str(tab.render()) == plain)


@pytest.mark.parametrize("size", [(80, 24), (80, 40)])
async def test_every_main_tab_fits_in_80_columns(size: tuple[int, int]) -> None:
    cfg.wiki = True
    app = SurfaceApp(ChatScreen)
    async with app.run_test(size=size) as pilot:
        screen: Any = await open_surface(pilot, app)
        queue = app.task_bar.queue
        queue.enqueue(lambda: None, "one", TaskType.SYNC)
        queue.advance(TaskType.SYNC)
        tab = screen.query_one("#view-tab-tasks", ViewTab)
        assert await wait_until(pilot, lambda: "(1)" in str(tab.render()))
        tabs = _tabs(screen, ".view-tab")
        assert len(tabs) == len(msg.ALL_NAV_VIEWS)
        assert max(t.region.right for t in tabs) <= 80


async def test_the_open_tab_stays_on_screen_when_the_strip_is_too_narrow() -> None:
    cfg.wiki = True
    app = SurfaceApp(ChatScreen)
    async with app.run_test(size=(80, 40)) as pilot:
        screen: Any = await open_surface(pilot, app)
        await pilot.resize_terminal(40, 40)
        tabs = screen.query_one(ViewTabs)
        tabs.active_view = msg.SESSIONS_VIEW
        last = screen.query_one("#view-tab-sessions", ViewTab)
        row = screen.query_one("#view-tabs-row")
        assert await wait_until(
            pilot, lambda: row.region.x <= last.region.x and last.region.right <= row.region.right
        )


async def test_a_narrower_terminal_keeps_the_open_tab_on_screen() -> None:
    cfg.wiki = True
    app = SurfaceApp(ChatScreen)
    async with app.run_test(size=(120, 40)) as pilot:
        screen: Any = await open_surface(pilot, app)
        screen.query_one(ViewTabs).active_view = msg.SESSIONS_VIEW
        await settle(pilot)
        await pilot.resize_terminal(40, 40)
        last = screen.query_one("#view-tab-sessions", ViewTab)
        row = screen.query_one("#view-tabs-row")
        assert await wait_until(
            pilot, lambda: row.region.x <= last.region.x and last.region.right <= row.region.right
        )


async def test_a_removed_strip_leaves_the_task_queue() -> None:
    app = SurfaceApp(ChatScreen)
    async with app.run_test(size=TALL) as pilot:
        screen: Any = await open_surface(pilot, app)
        bar = screen.query_one(ViewTabs)
        listeners = app.task_bar.queue._on_change
        assert bar._on_queue_change in listeners
        await bar.remove()
        assert bar._on_queue_change not in listeners


@pytest.mark.parametrize(("surface", "selector"), STRIPS[1:])
async def test_a_click_opens_a_sub_tab(surface: type, selector: str) -> None:
    app = SurfaceApp(surface)
    async with app.run_test(size=TALL) as pilot:
        screen: Any = await open_surface(pilot, app)
        _, inactive = _pair(screen, selector)
        assert isinstance(inactive, Tab)
        await pilot.click(f"#{inactive.id}")
        assert await wait_until(pilot, lambda: inactive.has_class("-active"))


@pytest.mark.parametrize("width", [80, 120])
async def test_the_key_panel_lists_the_tab_numbers_once(width: int) -> None:
    app = SurfaceApp(ChatScreen)
    async with app.run_test(size=(width, 40)) as pilot:
        screen: Any = await open_surface(pilot, app)
        listed = [
            key
            for key, active in screen.active_bindings.items()
            if active.binding.action.startswith("jump_view") and not active.binding.system
        ]
        assert listed == ["alt+1"]


async def test_the_number_key_does_nothing_at_the_startup_gate(monkeypatch) -> None:
    from lilbee.cli.tui.screens.startup_gate import StartupGate

    monkeypatch.setattr(StartupGate, "start_boot", lambda self: None)
    app = LilbeeApp()
    async with app.run_test(size=TALL) as pilot:
        assert await wait_until(pilot, lambda: isinstance(app.screen, StartupGate), timeout=10.0)
        gate = app.screen
        assert "alt+1" not in gate.active_bindings
        await pilot.press("alt+2")
        await settle(pilot)
        assert app.screen is gate


@pytest.mark.parametrize(("wiki", "key"), [(True, "alt+8"), (False, "alt+7")])
async def test_the_last_tab_number_opens_the_last_tab(wiki: bool, key: str) -> None:
    cfg.wiki = wiki
    app = SurfaceApp(ChatScreen)
    async with app.run_test(size=TALL) as pilot:
        await open_surface(pilot, app)
        await pilot.press(key)
        assert await wait_until(pilot, lambda: app.active_view == msg.SESSIONS_VIEW)


@pytest.mark.parametrize("running", [False, True])
@pytest.mark.parametrize("width", [80, 100, 119, 120])
async def test_the_tabs_the_mode_and_the_engine_stay_whole_with_the_wiki_tab(
    monkeypatch: pytest.MonkeyPatch, width: int, running: bool
) -> None:
    from lilbee.app import engine_service
    from lilbee.providers.roles import WorkerRole

    roles = [
        engine_service.RoleView(
            role=role,
            model="m",
            format="gguf",
            engine="llama.cpp" if role is WorkerRole.CHAT else None,
            notice=None,
        )
        for role in WorkerRole
    ]
    monkeypatch.setattr(engine_service, "roles", lambda *a, **k: roles)
    cfg.wiki = True
    cfg.chat_model = "vendor/some-model-GGUF/some-model-Q4_K_M.gguf"
    app = SurfaceApp(ChatScreen)
    async with app.run_test(size=(width, 24)) as pilot:
        screen: Any = await open_surface(pilot, app)
        tabs = screen.query_one(ViewTabs)
        if running:
            queue = app.task_bar.queue
            queue.enqueue(lambda: None, "one", TaskType.SYNC)
            queue.advance(TaskType.SYNC)

        trailing = screen.query_one("#view-tabs-trailing")

        def row() -> str:
            return "".join(_rows(trailing))

        def whole(label: str) -> bool:
            names = _tabs(screen, ".view-tab")
            fits = all(tab.region.width > 0 and tab.region.right <= width for tab in names)
            tasks = screen.query_one("#view-tab-tasks", ViewTab)
            count = not running or "(1)" in "".join(_rows(tasks))
            fits = fits and trailing.region.right <= width
            return fits and len(names) == len(msg.ALL_NAV_VIEWS) and count and label in row()

        assert await wait_until(pilot, lambda: whole(msg.MODE_INSERT)), row()
        tabs.active_view = "Status"
        assert await wait_until(pilot, lambda: whole("llama.cpp")), row()


@pytest.mark.parametrize("surface", [ChatScreen, SettingsScreen, CatalogScreen])
@pytest.mark.parametrize("width", [80, 100, 119, 120])
async def test_the_footer_shows_the_whole_number_key_hint_or_none(
    surface: type, width: int
) -> None:
    app = SurfaceApp(surface)
    async with app.run_test(size=(width, 40)) as pilot:
        screen: Any = await open_surface(pilot, app)
        footer = screen.query_one(Footer)

        def hints() -> list[Widget]:
            return [key for key in footer.query("FooterKey") if key.key == "alt+1"]

        if width < 120:
            assert not hints()
            return
        assert await wait_until(pilot, lambda: len(hints()) == 1)
        cell = hints()[0]
        assert await wait_until(
            pilot, lambda: cell.region.width > 0 and cell.region.right <= footer.region.right
        )
        assert f"{msg.NAV_JUMP_KEYS} {msg.NAV_JUMP_DESCRIPTION}" in " ".join(_rows(cell))


async def test_a_narrower_terminal_drops_the_number_key_hint() -> None:
    app = SurfaceApp(ChatScreen)
    async with app.run_test(size=(120, 40)) as pilot:
        screen: Any = await open_surface(pilot, app)

        def shown() -> bool:
            return any(key.key == "alt+1" for key in screen.query("FooterKey"))

        assert await wait_until(pilot, shown)
        await pilot.resize_terminal(80, 40)
        assert await wait_until(pilot, lambda: not shown())
        await pilot.press("alt+3")
        assert await wait_until(pilot, lambda: app.active_view == "Status")


@pytest.mark.parametrize("width", [100, 119, 120])
async def test_the_number_key_hint_cuts_no_other_hint_off_settings(width: int) -> None:
    app = SurfaceApp(SettingsScreen)
    async with app.run_test(size=(width, 40)) as pilot:
        screen: Any = await open_surface(pilot, app)
        footer = screen.query_one(Footer)

        def cut() -> list[str]:
            cells = list(footer.query("FooterKey, FooterLabel"))
            palette = [c for c in cells if c.has_class("-command-palette")]
            end = palette[0].region.x if palette else footer.region.right
            return [
                str(cell.render())
                for cell in cells
                if cell not in palette
                and cell.display
                and not (cell.region.width > 0 and cell.region.right <= end)
            ]

        await settle(pilot)
        assert footer.query("FooterKey")
        assert await wait_until(pilot, lambda: not cut()), cut()


async def test_a_resize_across_100_columns_relabels_the_tabs() -> None:
    app = SurfaceApp(ChatScreen)
    async with app.run_test(size=(80, 24)) as pilot:
        screen: Any = await open_surface(pilot, app)
        tab = screen.query_one("#view-tab-chat", ViewTab)

        def label() -> str:
            return str(tab.render())

        narrow = msg.TAB_LABEL_NARROW.format(number=1, name=msg.DEFAULT_VIEW)
        wide = msg.TAB_LABEL.format(number=1, name=msg.DEFAULT_VIEW)
        assert await wait_until(pilot, lambda: label() == narrow), label()
        await pilot.resize_terminal(120, 24)
        assert await wait_until(pilot, lambda: label() == wide), label()
        await pilot.resize_terminal(80, 24)
        assert await wait_until(pilot, lambda: label() == narrow), label()
