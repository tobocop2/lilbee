"""Opening and closing Settings leaves config.toml unchanged."""

from __future__ import annotations

from collections.abc import Iterator
from unittest.mock import patch

import pytest
from textual.app import App, ComposeResult
from textual.screen import Screen
from textual.widgets import Collapsible, Select, TabbedContent

from lilbee.app import engine_service
from lilbee.app.presets import add_preset
from lilbee.app.settings_map import SETTINGS_MAP, SettingDef, SettingGroup
from lilbee.cli.tui.mount_guard import GuardedSelect
from lilbee.cli.tui.screens.settings import PROFILE_PANE_ID, SettingsScreen
from lilbee.cli.tui.screens.settings_engines import ENGINES_PANE_ID, PREFERRED_ID
from lilbee.cli.tui.screens.settings_presets import PRESETS_PANE_ID
from lilbee.core import settings as persistent_settings
from lilbee.core.config import CONFIG_FILE_NAME, cfg
from lilbee.core.config.resolve import builtin_value
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost, settle_workers
from tests._settings_test_app import LazySettingsTestApp
from tests._tui_screen_fixtures import (  # noqa: F401
    _isolated_cfg,
    _patch_chat_setup,
    _settings_gates_open,
    mock_svc,
)

_PANES = [
    PROFILE_PANE_ID,
    ENGINES_PANE_ID,
    PRESETS_PANE_ID,
    *(f"settings-tab-{group.lower().replace('-', '_')}" for group in SettingGroup),
]
_MAX_TABS_IN_A_PANE = 250
# Settings whose validator takes none of the generic values of its type.
_SPECIFIC_VALUES: dict[str, object] = {
    "num_ctx_max": 4096,
    "gpu_devices": "0",
    "ocr_language": ["deu"],
    "force_ocr_pages": [2],
}


def _candidates(key: str, defn: SettingDef) -> Iterator[object]:
    """Values that may be stored for *key*, most telling first."""
    if key in _SPECIFIC_VALUES:
        yield _SPECIFIC_VALUES[key]
    elif defn.choices:
        yield from defn.choices
    elif defn.type is bool:
        yield from (True, False)
    elif defn.type is int:
        default = builtin_value(key)
        yield from ((default or 0) + 1, (default or 0) - 1, 1, 2, 100)
    elif defn.type is float:
        default = builtin_value(key)
        yield from ((default or 0) + 0.1, (default or 0) - 0.1, 0.5, 1.5)
    elif defn.type is list:
        yield [f"stored-{key}"]
    else:
        # Padded text: a field that trims on focus loss would save the trimmed value.
        yield from (f"  stored {key}  ", "http://stored:1234", "org/stored/stored.gguf", "stored")


def _store_non_defaults() -> None:
    """Put a value that is not the default for each setting in cfg and in config.toml."""
    stored: dict[str, object] = {}
    keys = [key for key, defn in SETTINGS_MAP.items() if defn.writable and defn.type is not dict]
    refused = []
    for key in keys:
        default = builtin_value(key)
        for value in _candidates(key, SETTINGS_MAP[key]):
            try:
                setattr(cfg, key, value)
            except ValueError:
                continue
            if getattr(cfg, key) != default:
                stored[key] = getattr(cfg, key)
                break
        else:
            refused.append(key)
    assert keys
    assert not refused, f"no stored value for {refused}"
    cfg.preferred_engine = "tei"
    stored["preferred_engine"] = "tei"
    persistent_settings.save(cfg.data_root, stored)
    add_preset("mine", "http://localhost:9999/v1", roles=["chat"])


class _SettingsOverChat(LazySettingsTestApp):
    """Settings with a stand-in chat screen, the view that leaving Settings goes to."""

    def on_mount(self) -> None:
        self.install_screen(Screen(), name="chat")


async def _go_to_pane(app: App[None], pilot, pane_id: str) -> TabbedContent:
    tabs = app.screen.query_one("#settings-tabs", TabbedContent)
    for _ in range(len(_PANES)):
        if tabs.active == pane_id:
            return tabs
        before = tabs.active
        await pilot.press("greater_than_sign")
        assert await wait_until(pilot, lambda left=before: tabs.active != left)
        await settle_workers(pilot)
    raise AssertionError(f"no tab reached {pane_id}")


@pytest.mark.timeout(180)  # a page with many fields takes a long time on a loaded host
@pytest.mark.parametrize("pane_id", _PANES)
async def test_visiting_a_page_of_settings_leaves_the_config_file_unchanged(pane_id):
    _store_non_defaults()
    config = cfg.data_root / CONFIG_FILE_NAME
    before = config.read_bytes()
    app = _SettingsOverChat()
    async with app.run_test(size=(120, 40)) as pilot:
        await settle_workers(pilot)
        screen = app.screen
        assert isinstance(screen, SettingsScreen)
        tabs = await _go_to_pane(app, pilot, pane_id)
        # Tab through every field of the page, opening the closed sections, until it rolls over.
        for _ in range(_MAX_TABS_IN_A_PANE):
            await pilot.press("tab")
            if tabs.active != pane_id:
                break
            # The focused widget's parent is a Collapsible only on a section's title.
            section = None if app.focused is None else app.focused.parent
            if isinstance(section, Collapsible) and section.collapsed:
                await pilot.press("enter")
        else:
            raise AssertionError(f"Tab never left {pane_id}")
        await pilot.press("escape")
        await pilot.press("escape")
        assert await wait_until(pilot, lambda: app.screen is not screen)
        await settle_workers(pilot)
    assert config.read_bytes() == before


async def test_the_engine_dropdown_shows_the_stored_value_when_the_engine_list_fails():
    cfg.preferred_engine = "tei"
    app = _SettingsOverChat()
    with patch.object(engine_service, "engine_list", side_effect=OSError("unreadable")):
        async with app.run_test(size=(120, 40)) as pilot:
            await _go_to_pane(app, pilot, ENGINES_PANE_ID)
            await settle_workers(pilot)
            assert app.screen.query_one(f"#{PREFERRED_ID}", Select).value == "tei"


class _SelectApp(LilbeeAppHost):
    def __init__(self) -> None:
        super().__init__()
        self.changes: list[object] = []

    def compose(self) -> ComposeResult:
        yield GuardedSelect([("a", "a"), ("b", "b")], value="b", allow_blank=False, id="pick")

    def on_select_changed(self, event: Select.Changed) -> None:
        self.changes.append(event.value)


async def test_a_dropdown_reports_no_change_for_the_value_it_opens_with():
    app = _SelectApp()
    async with app.run_test() as pilot:
        await settle_workers(pilot)
        assert app.changes == []
        app.query_one("#pick", Select).value = "a"
        await settle_workers(pilot)
        assert app.changes == ["a"]
