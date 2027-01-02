"""ViewTabs model pill, theme persistence."""

from __future__ import annotations

import threading
from unittest import mock

import pytest

from conftest import TEST_EMBED_REF, TEST_LOCAL_REF
from lilbee.app import engine_service
from lilbee.app.engine_service import RoleView
from lilbee.catalog import display_label_for_ref
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.cli.tui.widgets import status_bar
from lilbee.cli.tui.widgets.status_bar import ViewTabs
from lilbee.core.config import cfg
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import await_chat
from tests._toasts import posted_toasts

_ALT_CHAT_REF = "Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"
_TEST_LOCAL_LABEL = display_label_for_ref(TEST_LOCAL_REF)
_ALT_CHAT_LABEL = display_label_for_ref(_ALT_CHAT_REF)


@pytest.fixture(autouse=True)
def _isolated_cfg(tmp_path):
    snapshot = cfg.model_copy()
    cfg.data_dir = tmp_path / "data"
    cfg.data_root = tmp_path
    cfg.documents_dir = tmp_path / "documents"
    cfg.models_dir = tmp_path / "models"
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    cfg.chat_model = TEST_LOCAL_REF
    cfg.embedding_model = TEST_EMBED_REF
    cfg.wiki = False
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.documents_dir.mkdir(parents=True, exist_ok=True)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    cfg.lancedb_dir.mkdir(parents=True, exist_ok=True)
    yield
    for field_name in type(snapshot).model_fields:
        setattr(cfg, field_name, getattr(snapshot, field_name))


@pytest.fixture(autouse=True)
def _mock_services():
    from lilbee.app.services import set_services

    mock_svc = mock.MagicMock()
    mock_svc.provider.list_models.return_value = []
    mock_svc.provider.embed_train_window.return_value = None
    mock_svc.searcher._embedder.embedding_available.return_value = True
    set_services(mock_svc)
    try:
        yield mock_svc
    finally:
        set_services(None)


@pytest.fixture()
def _patch_chat_setup():
    with (
        mock.patch(
            "lilbee.cli.tui.app.chat_ready",
            return_value=True,
        ),
        mock.patch(
            "lilbee.cli.tui.app.embedding_ready",
            return_value=True,
        ),
        mock.patch(
            "lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready",
            return_value=True,
        ),
    ):
        yield


# ---------------------------------------------------------------------------
# Bug 2: ViewTabs model pill
# ---------------------------------------------------------------------------


def _rendered_tab_text(tabs: ViewTabs) -> str:
    """Render the visible tab strip text: per-tab Labels + trailing Static."""
    from textual.widgets import Static

    from lilbee.cli.tui.widgets.status_bar import ViewTab

    parts = [str(tab.render()) for tab in tabs.query(ViewTab)]
    parts.append(str(tabs.query_one("#view-tabs-trailing", Static).render()))
    return " ".join(parts)


async def test_a_long_project_label_ends_in_an_ellipsis_instead_of_the_screen_edge(
    _patch_chat_setup,
) -> None:
    from textual.widgets import Static

    label = "/home/detox27_gmail_com/projects/a-long-project-folder-name"
    app = LilbeeApp()
    async with app.run_test(size=(120, 36)) as pilot:
        await await_chat(app, pilot)
        tabs = app.screen.query_one(ViewTabs)
        tabs.mode_text = "NORMAL"
        trailing = tabs.query_one("#view-tabs-trailing", Static)
        with mock.patch("lilbee.app.status.lilbee_label", return_value=label):
            tabs._resolve_lilbee_label()
            assert await wait_until(pilot, lambda: label in str(trailing.render()))
        await pilot.pause()
        assert trailing.region.right <= tabs.region.right
        assert trailing.region.width < len(label), "the label fits, so the test shows nothing"
        row = "".join(strip.text for strip in trailing.render_lines(trailing.size.region)).rstrip()
        assert row.endswith("…"), row


@pytest.mark.parametrize("width", [80, 100, 119, 120])
async def test_the_engine_pill_stays_whole_and_the_lilbee_path_gives_way(
    _patch_chat_setup, monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    from textual.widgets import Static

    from lilbee.app import engine_service
    from lilbee.cli.tui.widgets.status_bar import ViewTab
    from lilbee.providers.roles import WorkerRole

    views = [
        engine_service.RoleView(
            role=role,
            model="m",
            format="gguf",
            engine="llama.cpp" if role is WorkerRole.CHAT else None,
            notice=None,
        )
        for role in WorkerRole
    ]
    monkeypatch.setattr(engine_service, "roles", lambda *a, **k: views)
    label = "/home/someone/projects/a-long-project-folder"
    app = LilbeeApp()
    async with app.run_test(size=(width, 24)) as pilot:
        await await_chat(app, pilot)
        tabs = app.screen.query_one(ViewTabs)
        trailing = tabs.query_one("#view-tabs-trailing", Static)
        tabs.active_view = "Status"
        with mock.patch("lilbee.app.status.lilbee_label", return_value=label):
            tabs._resolve_lilbee_label()
            assert await wait_until(pilot, lambda: label in str(trailing.render()))
        assert await wait_until(pilot, lambda: "llama.cpp" in str(trailing.render()))
        await pilot.pause()
        row = "".join(strip.text for strip in trailing.render_lines(trailing.size.region))
        assert "■ llama.cpp" in row, row
        assert label not in row, row
        assert row.rstrip().endswith("…"), row
        assert max(tab.region.right for tab in tabs.query(ViewTab) if tab.display) <= (
            trailing.region.x
        )
        assert trailing.region.right <= tabs.region.right <= width


async def test_a_tab_label_keeps_one_space_each_side_when_the_screen_is_narrow(
    _patch_chat_setup,
) -> None:
    from lilbee.cli.tui.widgets.status_bar import ViewTab

    app = LilbeeApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await await_chat(app, pilot)
        tabs = [tab for tab in app.screen.query_one(ViewTabs).query(ViewTab) if tab.display]
        assert tabs
        # A rail, the label and, on the open tab, one space after it.

        def expected() -> list[int]:
            return [len(str(tab.render())) + (2 if tab.has_class("-active") else 1) for tab in tabs]

        assert await wait_until(pilot, lambda: [tab.region.width for tab in tabs] == expected())
        await pilot.resize_terminal(140, 24)
        assert await wait_until(
            pilot, lambda: all(tab.region.width == len(str(tab.render())) + 3 for tab in tabs)
        )


@pytest.mark.parametrize(
    ("width", "pad", "open_pad"), [(100, 1, 2), (119, 1, 2), (120, 3, 3), (140, 3, 3)]
)
async def test_a_tab_is_its_label_plus_the_padding_of_its_width_band(
    _patch_chat_setup, width: int, pad: int, open_pad: int
) -> None:
    from lilbee.cli.tui.widgets.status_bar import ViewTab

    app = LilbeeApp()
    async with app.run_test(size=(width, 24)) as pilot:
        await await_chat(app, pilot)
        tabs = [tab for tab in app.screen.query_one(ViewTabs).query(ViewTab) if tab.display]
        assert tabs

        def expected() -> list[int]:
            return [
                len(str(tab.render())) + (open_pad if tab.has_class("-active") else pad)
                for tab in tabs
            ]

        assert await wait_until(pilot, lambda: [tab.region.width for tab in tabs] == expected())


def _chat_role_views(engine: str | None) -> list[RoleView]:
    from lilbee.providers.roles import WorkerRole

    return [
        RoleView(
            role=role,
            model="m",
            format="gguf",
            engine=engine if role is WorkerRole.CHAT else None,
            notice=None,
        )
        for role in WorkerRole
    ]


async def test_the_strip_shows_the_model_when_the_chat_model_has_no_engine(
    _patch_chat_setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.widgets import Static

    from lilbee.app import engine_service

    monkeypatch.setattr(engine_service, "roles", lambda *a, **k: _chat_role_views(None))
    app = LilbeeApp()
    async with app.run_test(size=(120, 24)) as pilot:
        await await_chat(app, pilot)
        tabs = app.screen.query_one(ViewTabs)
        trailing = tabs.query_one("#view-tabs-trailing", Static)
        tabs.active_view = "Status"
        assert await wait_until(pilot, lambda: _TEST_LOCAL_LABEL in str(trailing.render()))
        assert "■" not in str(trailing.render())


async def test_one_blank_column_separates_the_engine_pill_and_the_model_pill(
    _patch_chat_setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    import re

    from textual.widgets import Static

    from lilbee.app import engine_service

    monkeypatch.setattr(engine_service, "roles", lambda *a, **k: _chat_role_views("mlx"))
    app = LilbeeApp()
    async with app.run_test(size=(120, 24)) as pilot:
        await await_chat(app, pilot)
        tabs = app.screen.query_one(ViewTabs)
        trailing = tabs.query_one("#view-tabs-trailing", Static)
        tabs.active_view = "Status"
        assert await wait_until(pilot, lambda: "mlx" in str(trailing.render()))
        # Each pill holds one space of its own fill at both ends, so one blank column between
        # the pills reads as three spaces between the engine name and the model label.
        gap = re.compile(rf"■ mlx {{3}}{re.escape(_TEST_LOCAL_LABEL)}")
        assert gap.search(str(trailing.render())), str(trailing.render())


async def test_the_lilbee_pill_resolves_its_path_off_the_ui_thread(_patch_chat_setup) -> None:
    from lilbee.app import status

    loop_thread = threading.get_ident()
    threads: list[int] = []
    real = status.lilbee_label

    def spy() -> str:
        threads.append(threading.get_ident())
        return real()

    app = LilbeeApp()
    with mock.patch("lilbee.app.status.lilbee_label", spy):
        async with app.run_test(size=(120, 36)) as pilot:
            await await_chat(app, pilot)
            assert await wait_until(pilot, lambda: len(threads) >= 1)
            seen = len(threads)
            app.set_setting("show_lilbee_path", not cfg.show_lilbee_path)
            assert await wait_until(pilot, lambda: len(threads) > seen)
    assert loop_thread not in threads


async def test_the_lilbee_pill_follows_the_path_toggle(_patch_chat_setup) -> None:
    from textual.widgets import Static

    cfg.lilbee_name = "my-bee"
    app = LilbeeApp()
    async with app.run_test(size=(120, 36)) as pilot:
        await await_chat(app, pilot)
        tabs = app.screen.query_one(ViewTabs)
        trailing = tabs.query_one("#view-tabs-trailing", Static)
        assert await wait_until(pilot, lambda: "my-bee" in str(trailing.render()))
        app.set_setting("lilbee_name", "", ask_rebuild=False)
        assert await wait_until(pilot, lambda: "my-bee" not in str(trailing.render()))
        assert tabs._lilbee_text is not None
        assert tabs._lilbee_text in str(trailing.render())


async def test_the_lilbee_pill_drops_a_cancelled_or_unchanged_label(_patch_chat_setup) -> None:
    cfg.lilbee_name = "my-bee"
    app = LilbeeApp()
    async with app.run_test(size=(120, 36)) as pilot:
        await await_chat(app, pilot)
        tabs = app.screen.query_one(ViewTabs)
        assert await wait_until(pilot, lambda: tabs._lilbee_text == "my-bee")
        painted: list[None] = []
        with mock.patch.object(tabs, "_refresh", lambda: painted.append(None)):

            class Worker:
                is_cancelled = False

            tabs._take_lilbee_label(Worker(), "my-bee")  # type: ignore[arg-type]
            Worker.is_cancelled = True
            tabs._take_lilbee_label(Worker(), "other")  # type: ignore[arg-type]
        assert tabs._lilbee_text == "my-bee"
        assert painted == []


async def test_view_tabs_hides_model_pill_on_chat(_patch_chat_setup) -> None:
    """ModelBar already shows the active chat model on chat, so the ViewTabs
    pill would just duplicate it; it must hide there."""
    cfg.chat_model = TEST_LOCAL_REF
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await await_chat(app, pilot)
        await pilot.pause()
        assert isinstance(app.screen, ChatScreen)
        tabs = app.screen.query_one(ViewTabs)
        text = _rendered_tab_text(tabs)
        assert _TEST_LOCAL_LABEL not in text


async def test_view_tabs_renders_active_chat_model_on_settings(_patch_chat_setup) -> None:
    """The model pill follows the user to non-chat screens; the bug 2 fix."""
    cfg.chat_model = TEST_LOCAL_REF
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await await_chat(app, pilot)
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        app.switch_view("Settings")
        await pilot.pause()
        await pilot.pause()
        await pilot.pause()

        tabs = app.screen.query_one(ViewTabs)
        text = _rendered_tab_text(tabs)
        assert _TEST_LOCAL_LABEL in text


async def test_view_tabs_refreshes_model_pill_on_settings_change(_patch_chat_setup) -> None:
    """When chat_model is updated and the signal fires, the ViewTabs pill
    on a non-chat screen re-renders to the new value."""
    cfg.chat_model = TEST_LOCAL_REF
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await await_chat(app, pilot)
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        app.switch_view("Settings")
        await pilot.pause()
        await pilot.pause()

        tabs = app.screen.query_one(ViewTabs)
        assert _TEST_LOCAL_LABEL in _rendered_tab_text(tabs)

        cfg.chat_model = _ALT_CHAT_REF
        app.settings_changed_signal.publish(("chat_model", _ALT_CHAT_REF))
        assert await wait_until(pilot, lambda: _ALT_CHAT_LABEL in _rendered_tab_text(tabs))
        assert _TEST_LOCAL_LABEL not in _rendered_tab_text(tabs)


async def test_view_tabs_ignores_non_model_settings_changes(
    _patch_chat_setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sampling-param signal payloads do not cause spurious refreshes.

    Asserted on a non-chat screen so the pill actually renders; on chat
    the pill is hidden regardless, so a regression would slip through.
    """
    monkeypatch.setattr(engine_service, "roles", lambda *a, **k: _chat_role_views("llama.cpp"))
    release = threading.Event()
    deliver = status_bar.call_from_thread

    def held_delivery(*args: object) -> object:
        release.wait(timeout=10)
        return deliver(*args)

    cfg.chat_model = TEST_LOCAL_REF
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await await_chat(app, pilot)
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        monkeypatch.setattr(status_bar, "call_from_thread", held_delivery)
        app.switch_view("Settings")
        await pilot.pause()
        await pilot.pause()

        tabs = app.screen.query_one(ViewTabs)

        def no_tab_worker_runs() -> bool:
            return not any(worker.node is tabs for worker in app.workers)

        # A thread resolves the engine pill, then repaints with the model that cfg holds.
        release.set()
        assert await wait_until(pilot, lambda: "llama.cpp" in _rendered_tab_text(tabs), timeout=30)
        assert await wait_until(pilot, no_tab_worker_runs, timeout=30)
        # The strip asks for its first paint at mount, and that paint reads cfg. Textual runs
        # these calls in order, so the paint has landed when this one runs.
        painted = threading.Event()
        tabs.call_after_refresh(painted.set)
        assert await wait_until(pilot, painted.is_set, timeout=30)
        before = _rendered_tab_text(tabs)

        # Change cfg out of band but only publish an unrelated key; pill must not flip.
        cfg.chat_model = _ALT_CHAT_REF
        app.settings_changed_signal.publish(("temperature", 0.5))
        assert await wait_until(pilot, no_tab_worker_runs, timeout=10)
        await pilot.pause()

        # The unrelated payload must NOT trigger a refresh; the pill stays stale on
        # purpose (only the model signal or a pill of the strip repaints it).
        assert _rendered_tab_text(tabs) == before


# ---------------------------------------------------------------------------
# Theme persistence + visible keybinding
# ---------------------------------------------------------------------------


def test_theme_keybinding_stays_discoverable_off_the_footer() -> None:
    """ctrl+t must stay discoverable, now via F1 rather than a footer cell.

    The original guarantee was "surfaces in the Footer so users can discover
    theme cycling" (#186). The footer is now the keys that move between views
    plus each screen's own verb, so theme cycling moved to the F1 key panel.
    The discoverability requirement is unchanged and asserted here on its new
    surface: the panel lists every non-system binding regardless of ``show``.
    """
    bindings = [b for b in LilbeeApp.BINDINGS if getattr(b, "key", None) == "ctrl+t"]
    assert len(bindings) == 1
    assert bindings[0].action == "cycle_theme"
    assert bindings[0].show is False, "the footer row is for navigation"
    assert bindings[0].system is False, "system bindings are hidden from the F1 panel too"


async def test_cycle_theme_persists_to_config(_patch_chat_setup) -> None:
    """Pressing the cycle binding writes the new theme name to config.toml."""
    from lilbee.core import settings

    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await await_chat(app, pilot)
        await pilot.pause()
        before = app.theme

        app.action_cycle_theme()
        await pilot.pause()

        assert app.theme != before
        assert cfg.theme == app.theme
        # Round-trip through the on-disk store
        assert settings.load(cfg.data_root).get("theme") == app.theme


async def test_set_theme_persists_to_config(_patch_chat_setup) -> None:
    """The /theme command path also persists across sessions."""
    from lilbee.core import settings

    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await await_chat(app, pilot)
        await pilot.pause()

        app.set_theme("dracula")
        await pilot.pause()

        assert app.theme == "dracula"
        assert cfg.theme == "dracula"
        assert settings.load(cfg.data_root).get("theme") == "dracula"


async def test_app_restores_persisted_theme_on_startup(_patch_chat_setup) -> None:
    """A theme written to cfg before mount is the one the app opens with."""
    cfg.theme = "nord"

    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await await_chat(app, pilot)
        await pilot.pause()
        assert app.theme == "nord"


async def test_app_falls_back_when_persisted_theme_invalid(_patch_chat_setup) -> None:
    """Garbage in cfg.theme doesn't brick the TUI; fall back to the default."""
    cfg.theme = "not-a-real-theme"

    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await await_chat(app, pilot)
        await pilot.pause()
        # Falls back to the module-level default, not the bad value.
        from lilbee.cli.tui.app import _DEFAULT_THEME

        assert app.theme == _DEFAULT_THEME


_OCR_LOAD_WARNING = "config.toml: ocr = 'bogus' is not one of auto, all, off; ocr uses its default"
_TOP_K_LOAD_WARNING = "config.toml: top_k = 'many' is not a whole number; top_k uses its default"


@pytest.mark.parametrize(
    "warnings", [(), (_OCR_LOAD_WARNING,), (_OCR_LOAD_WARNING, _TOP_K_LOAD_WARNING)]
)
async def test_startup_toasts_exactly_the_load_warnings(
    _patch_chat_setup, monkeypatch, warnings
) -> None:
    """The toasts at startup are the load warnings and nothing else; a clean load shows none."""
    monkeypatch.setattr("lilbee.cli.tui.app.load_warnings", warnings)
    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await await_chat(app, pilot)
        # Toasts arrive in order, so the probe arriving means every earlier one has.
        app.notify("probe")
        assert await wait_until(pilot, lambda: any(n.message == "probe" for n in posted_toasts()))
        assert [(n.message, n.severity) for n in posted_toasts()] == [
            *((warning, "warning") for warning in warnings),
            ("probe", "information"),
        ]


async def test_sync_theme_index_handles_non_dark_theme(_patch_chat_setup) -> None:
    """A theme set outside DARK_THEMES must not raise; the cycle index falls
    back to 0 instead of propagating the ValueError from list.index."""
    from lilbee.app.themes import DARK_THEMES

    app = LilbeeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await await_chat(app, pilot)
        await pilot.pause()
        # Pick any Textual theme that is intentionally NOT in DARK_THEMES.
        non_dark = next(
            (t for t in app.available_themes if t not in DARK_THEMES),
            None,
        )
        assert non_dark is not None, "Textual must ship at least one non-DARK theme"
        app.theme = non_dark
        app._sync_theme_index_to_current()
        assert app._theme_index == 0


@pytest.mark.parametrize(("engine", "shown"), [("mlx", True), (None, False)])
async def test_the_view_tabs_pill_names_the_chat_engine(
    _patch_chat_setup, monkeypatch: pytest.MonkeyPatch, engine: str | None, shown: bool
) -> None:
    from textual.widgets import Static

    from lilbee.app import engine_service
    from lilbee.providers.roles import WorkerRole

    views = [
        engine_service.RoleView(
            role=role,
            model="m",
            format="gguf",
            engine=engine if role is WorkerRole.CHAT else None,
            notice=None,
        )
        for role in WorkerRole
    ]
    monkeypatch.setattr(engine_service, "roles", lambda *a, **k: views)
    app = LilbeeApp()
    async with app.run_test(size=(120, 36)) as pilot:
        await await_chat(app, pilot)
        tabs = app.screen.query_one(ViewTabs)
        trailing = tabs.query_one("#view-tabs-trailing", Static)
        tabs.active_view = "Status"
        assert await wait_until(pilot, lambda: ("mlx" in str(trailing.render())) is shown)


@pytest.mark.parametrize("key", ["engine_choices", "preferred_engine"])
async def test_a_change_of_engine_settings_refreshes_the_chat_pill(
    _patch_chat_setup, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    from textual.widgets import Static

    from lilbee.app import engine_service
    from lilbee.providers.roles import WorkerRole

    def _views(engine: str | None) -> list[engine_service.RoleView]:
        return [
            engine_service.RoleView(
                role=role,
                model="m",
                format="gguf",
                engine=engine if role is WorkerRole.CHAT else None,
                notice=None,
            )
            for role in WorkerRole
        ]

    current = [_views(None)]
    monkeypatch.setattr(engine_service, "roles", lambda *a, **k: current[0])
    app = LilbeeApp()
    async with app.run_test(size=(120, 36)) as pilot:
        await await_chat(app, pilot)
        tabs = app.screen.query_one(ViewTabs)
        trailing = tabs.query_one("#view-tabs-trailing", Static)
        tabs.active_view = "Status"
        await pilot.pause()
        assert "mlx" not in str(trailing.render())
        current[0] = _views("mlx")
        app.settings_changed_signal.publish((key, None))
        assert await wait_until(pilot, lambda: "mlx" in str(trailing.render()))
