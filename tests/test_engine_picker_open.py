"""The engine picker opens only when two engines can be chosen, at every place that opens it."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from textual.app import ComposeResult
from textual.widgets import Static

from lilbee.app import engine_service
from lilbee.app.engine_service import EngineOption, InstallRoute
from lilbee.app.placement import GpuInfo, PlacementView, RolePlacementView
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.engine_picker import EnginePickerModal, open_engine_picker
from lilbee.cli.tui.screens.model_info import ModelInfoModal
from lilbee.cli.tui.screens.model_picker import ModelPickerModal, _option_to_row
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.cli.tui.widgets.model_bar import ModelBar, ModelOption
from lilbee.cli.tui.widgets.model_list import ModelList
from lilbee.core import settings
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting
from lilbee.providers.roles import WorkerRole
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests._toasts import posted_toasts

GGUF_REF = "org/repo/file.gguf"
GIB = 1024**3

AUTO_ROW = EngineOption("auto", auto_now="llama.cpp")
LLAMA = EngineOption("llama.cpp", bundled=True, backend="cpu")
OPENVINO = EngineOption("openvino", backend="cpu")
OPENVINO_DOWNLOAD = EngineOption("openvino", installed=False, download_bytes=GIB)
LEMONADE_BY_HAND = EngineOption("lemonade", installed=False, route=InstallRoute.BY_HAND)
MLX_NO_PACK = EngineOption("mlx", installed=False, route=InstallRoute.NO_PACK)


@pytest.fixture(autouse=True)
def _world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    snapshot = cfg.model_copy()
    monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
    cfg.data_root = tmp_path
    cfg.chat_model = GGUF_REF
    cfg.embedding_model = ""
    cfg.vision_model = ""
    cfg.reranker_model = ""
    cfg.preferred_engine = EngineSetting.AUTO
    cfg.engine_choices = None
    cfg.choose_engine_on_pick = True
    yield
    for field in type(snapshot).model_fields:
        setattr(cfg, field, getattr(snapshot, field))


def _toasts() -> list[str]:
    return [n.message for n in posted_toasts()]


def _severities() -> list[str]:
    return [n.severity for n in posted_toasts()]


def _stored() -> dict[str, str]:
    return json.loads(settings.load(cfg.data_root).get("engine_choices") or "{}")


def _picker_count(app: LilbeeAppHost) -> int:
    return sum(isinstance(screen, EnginePickerModal) for screen in app.screen_stack)


def _rows(*engines: EngineOption) -> list[EngineOption]:
    return [AUTO_ROW, *engines]


# --- the opener ---------------------------------------------------------------------------------


async def _open(
    app: LilbeeAppHost, rows: list[EngineOption], notice: str | None
) -> tuple[bool, list[Any]]:
    picked: list[Any] = []
    opened = open_engine_picker(
        app,
        title="Engine",
        subtitle="model",
        model=GGUF_REF,
        current=None,
        options=rows,
        picked=picked.append,
        notice=notice,
    )
    return opened, picked


async def test_the_opener_opens_the_modal_for_two_engines_that_can_be_chosen() -> None:
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        opened, picked = await _open(app, _rows(LLAMA, OPENVINO, LEMONADE_BY_HAND), "none")
        assert await wait_until(pilot, lambda: _picker_count(app) == 1)
        assert opened is True
        assert picked == []
        assert _toasts() == []


async def test_a_download_row_counts_as_a_choice() -> None:
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        opened, _ = await _open(app, _rows(LLAMA, OPENVINO_DOWNLOAD), "none")
        assert await wait_until(pilot, lambda: _picker_count(app) == 1)
        assert opened is True


async def test_the_opener_hands_the_only_choice_to_the_caller_and_opens_no_modal() -> None:
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        opened, picked = await _open(app, _rows(LLAMA, LEMONADE_BY_HAND, MLX_NO_PACK), "none")
        await pilot.pause()
        assert opened is False
        assert picked == [LLAMA]
        assert _picker_count(app) == 0
        assert _toasts() == []


async def test_the_opener_names_each_engine_that_cannot_be_chosen_and_why() -> None:
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        opened, picked = await _open(app, _rows(LEMONADE_BY_HAND, MLX_NO_PACK), "none")
        await pilot.pause()
        assert opened is False
        assert picked == []
        assert _picker_count(app) == 0
        assert _toasts() == [
            msg.ENGINE_PICKER_NONE_SELECTABLE.format(
                reasons=f"lemonade ({msg.ENGINE_STATE_BY_HAND}), "
                f"mlx ({msg.ENGINE_STATE_NO_DOWNLOAD})"
            )
        ]
        assert _severities() == ["warning"]


async def test_the_opener_shows_the_notice_when_the_model_has_no_engine_row() -> None:
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        opened, picked = await _open(app, _rows(), "No engine here.")
        await pilot.pause()
        assert opened is False
        assert picked == []
        assert _toasts() == ["No engine here."]
        assert _severities() == ["warning"]


@pytest.mark.parametrize(
    "rows",
    [_rows(), _rows(LEMONADE_BY_HAND), _rows(LLAMA), _rows(LLAMA, LEMONADE_BY_HAND)],
    ids=["no-engine", "none-live", "one-live", "one-live-one-disabled"],
)
async def test_a_pick_that_is_not_an_engine_request_stays_silent_below_two_choices(
    rows: list[EngineOption],
) -> None:
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        opened, picked = await _open(app, rows, None)
        await pilot.pause()
        assert opened is False
        assert picked == []
        assert _picker_count(app) == 0
        assert _toasts() == []


async def test_a_second_request_while_the_picker_is_open_opens_no_second_one() -> None:
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await _open(app, _rows(LLAMA, OPENVINO), "none")
        assert await wait_until(pilot, lambda: _picker_count(app) == 1)
        opened, picked = await _open(app, _rows(LLAMA, OPENVINO), "none")
        await pilot.pause()
        assert opened is True
        assert picked == []
        assert _picker_count(app) == 1


# --- the places that open it --------------------------------------------------------------------


class _PickerApp(LilbeeAppHost):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[str | None] = []

    def on_mount(self) -> None:
        self.push_screen(
            ModelPickerModal(
                scope="chat",
                options=[ModelOption("Gemma", GGUF_REF)],
                pick_later=lambda _ref: None,
            ),
            self.results.append,
        )


class _InfoApp(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield Static("")

    def on_mount(self) -> None:
        row = _option_to_row(ModelOption("Gemma", GGUF_REF), "Gemma", None, False)
        self.push_screen(ModelInfoModal(replace(row, task="chat")))


class _BarApp(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield ModelBar()


class _FleetApp(LilbeeAppHost):
    def on_mount(self) -> None:
        from lilbee.cli.tui.screens.fleet import FleetScreen

        self.push_screen(FleetScreen())


def _fleet_view() -> PlacementView:
    return PlacementView(
        gpus=(GpuInfo(0, "CUDA", "CUDA0", "NVIDIA A40", 44 * GIB, 44 * GIB),),
        roles=(RolePlacementView(WorkerRole.CHAT, GGUF_REF, (0,), None, 1, "llama.cpp"),),
        unplaceable=(),
        manual=False,
        spec_json=None,
    )


async def _picker_e(app: Any, pilot: Any) -> None:
    ml = app.screen.query_one("#picker-list", ModelList)
    assert await wait_until(pilot, lambda: ml.row_count > 0)
    ml.highlighted = 0
    await pilot.pause()
    app.screen.action_change_engine()


async def _info_e(app: Any, pilot: Any) -> None:
    await pilot.pause()
    app.screen.action_pick_engine()


async def _bar_pick(app: Any, pilot: Any) -> None:
    await pilot.pause()
    app.query_one(ModelBar).pick_engine(WorkerRole.CHAT)


async def _fleet_pick(app: Any, pilot: Any) -> None:
    from lilbee.cli.tui.widgets.fleet_body import FleetBody

    assert await wait_until(pilot, lambda: bool(app.screen.query(FleetBody)))
    assert await wait_until(pilot, lambda: bool(app.screen.query("#eng-chat")))
    app.screen.query_one(FleetBody).pick_engine(WorkerRole.CHAT)


EXPLICIT_SITES: list[tuple[str, type[LilbeeAppHost], Callable[[Any, Any], Awaitable[None]]]] = [
    ("picker-e", _PickerApp, _picker_e),
    ("info-e", _InfoApp, _info_e),
    ("bar-pick", _BarApp, _bar_pick),
    ("fleet-pick", _FleetApp, _fleet_pick),
]
SITE_IDS = [site[0] for site in EXPLICIT_SITES]


async def _drive(
    app: LilbeeAppHost,
    trigger: Callable[[Any, Any], Awaitable[None]],
    rows: list[EngineOption],
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    from lilbee.cli.tui.widgets import fleet_body, gpu_fleet_panel

    monkeypatch.setattr(
        engine_service,
        "engine_options",
        lambda _model, reads=None, role=None, declared=None: list(rows),
    )
    monkeypatch.setattr(fleet_body, "get_placement", _fleet_view)
    monkeypatch.setattr(gpu_fleet_panel, "probe_gpu_stats", lambda devices: {})
    return app.run_test(size=(120, 40))


@pytest.mark.parametrize(("name", "app_cls", "trigger"), EXPLICIT_SITES, ids=SITE_IDS)
async def test_each_opener_asks_only_for_engines_that_serve_the_role(
    name: str,
    app_cls: type[LilbeeAppHost],
    trigger: Callable[[Any, Any], Awaitable[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = app_cls()
    asked: list[WorkerRole | None] = []

    def _options(
        _model: str,
        reads: object = None,
        role: WorkerRole | None = None,
        declared: object = None,
    ):
        asked.append(role)
        return _rows(LLAMA, LEMONADE_BY_HAND)

    async with await _drive(app, trigger, [], monkeypatch) as pilot:
        monkeypatch.setattr(engine_service, "engine_options", _options)
        await pilot.pause()
        await trigger(app, pilot)
        assert await wait_until(pilot, lambda: bool(asked))
        assert set(asked) == {WorkerRole.CHAT}


@pytest.mark.parametrize(("name", "app_cls", "trigger"), EXPLICIT_SITES, ids=SITE_IDS)
async def test_one_choice_is_saved_without_a_picker(
    name: str,
    app_cls: type[LilbeeAppHost],
    trigger: Callable[[Any, Any], Awaitable[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = app_cls()
    rows = _rows(LLAMA, LEMONADE_BY_HAND)
    async with await _drive(app, trigger, rows, monkeypatch) as pilot:
        await pilot.pause()
        await trigger(app, pilot)
        assert await wait_until(pilot, lambda: _stored() == {GGUF_REF: "llama.cpp"})
        assert await wait_until(
            pilot, lambda: any("uses engine llama.cpp." in t for t in _toasts())
        )
        assert _picker_count(app) == 0


@pytest.mark.parametrize(("name", "app_cls", "trigger"), EXPLICIT_SITES, ids=SITE_IDS)
async def test_one_choice_that_is_already_saved_still_tells_the_user(
    name: str,
    app_cls: type[LilbeeAppHost],
    trigger: Callable[[Any, Any], Awaitable[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg.engine_choices = json.dumps({GGUF_REF: "llama.cpp"})
    app = app_cls()
    rows = _rows(LLAMA, LEMONADE_BY_HAND)
    async with await _drive(app, trigger, rows, monkeypatch) as pilot:
        await pilot.pause()
        await trigger(app, pilot)
        assert await wait_until(
            pilot, lambda: any("uses engine llama.cpp." in t for t in _toasts())
        )
        assert _picker_count(app) == 0


@pytest.mark.parametrize(("name", "app_cls", "trigger"), EXPLICIT_SITES, ids=SITE_IDS)
async def test_one_downloadable_choice_asks_to_download_without_a_picker(
    name: str,
    app_cls: type[LilbeeAppHost],
    trigger: Callable[[Any, Any], Awaitable[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = app_cls()
    rows = _rows(OPENVINO_DOWNLOAD, LEMONADE_BY_HAND)
    async with await _drive(app, trigger, rows, monkeypatch) as pilot:
        await pilot.pause()
        await trigger(app, pilot)
        assert await wait_until(
            pilot, lambda: any(isinstance(s, ConfirmDialog) for s in app.screen_stack)
        )
        assert _picker_count(app) == 0
        assert _stored() == {}


@pytest.mark.parametrize(("name", "app_cls", "trigger"), EXPLICIT_SITES, ids=SITE_IDS)
async def test_no_choice_names_each_engine_and_its_reason_without_a_picker(
    name: str,
    app_cls: type[LilbeeAppHost],
    trigger: Callable[[Any, Any], Awaitable[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = app_cls()
    rows = _rows(LEMONADE_BY_HAND, MLX_NO_PACK)
    async with await _drive(app, trigger, rows, monkeypatch) as pilot:
        await pilot.pause()
        await trigger(app, pilot)
        assert await wait_until(pilot, lambda: len(_toasts()) == 1)
        assert "lemonade" in _toasts()[0] and msg.ENGINE_STATE_BY_HAND in _toasts()[0]
        assert "mlx" in _toasts()[0] and msg.ENGINE_STATE_NO_DOWNLOAD in _toasts()[0]
        assert _severities() == ["warning"]
        assert _picker_count(app) == 0
        assert _stored() == {}


@pytest.mark.parametrize(("name", "app_cls", "trigger"), EXPLICIT_SITES, ids=SITE_IDS)
async def test_a_model_with_no_engine_row_says_so_without_a_picker(
    name: str,
    app_cls: type[LilbeeAppHost],
    trigger: Callable[[Any, Any], Awaitable[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = app_cls()
    async with await _drive(app, trigger, _rows(), monkeypatch) as pilot:
        await pilot.pause()
        await trigger(app, pilot)
        assert await wait_until(pilot, lambda: len(_toasts()) == 1)
        assert _severities() == ["warning"]
        assert _picker_count(app) == 0
        assert _stored() == {}


@pytest.mark.parametrize(
    ("name", "app_cls", "trigger"),
    [site for site in EXPLICIT_SITES if site[0] in ("bar-pick", "fleet-pick")],
    ids=["bar-pick", "fleet-pick"],
)
async def test_the_no_engine_notice_of_a_role_names_its_model(
    name: str,
    app_cls: type[LilbeeAppHost],
    trigger: Callable[[Any, Any], Awaitable[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = app_cls()
    async with await _drive(app, trigger, _rows(), monkeypatch) as pilot:
        await pilot.pause()
        await trigger(app, pilot)
        assert await wait_until(pilot, lambda: len(_toasts()) == 1)
        assert _toasts() == [msg.ENGINE_PICKER_NO_ENGINE.format(model=GGUF_REF)]


ROLE_SITES = [site for site in EXPLICIT_SITES if site[0] in ("bar-pick", "fleet-pick")]


@pytest.mark.parametrize(
    ("name", "app_cls", "trigger"),
    ROLE_SITES,
    ids=["bar-pick", "fleet-pick"],
)
async def test_the_picker_of_a_role_is_titled_with_its_model_and_format(
    name: str,
    app_cls: type[LilbeeAppHost],
    trigger: Callable[[Any, Any], Awaitable[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = app_cls()
    async with await _drive(app, trigger, _rows(LLAMA, OPENVINO), monkeypatch) as pilot:
        await pilot.pause()
        await trigger(app, pilot)
        assert await wait_until(pilot, lambda: _picker_count(app) == 1)
        view = next(v for v in engine_service.roles() if v.role is WorkerRole.CHAT)
        assert view.format
        assert await wait_until(pilot, lambda: bool(app.screen.query("#engine-picker-model")))
        subtitle = app.screen.query_one("#engine-picker-model", Static)
        assert str(subtitle.content) == msg.ENGINE_PICKER_SUBTITLE.format(
            model=GGUF_REF, format=view.format
        )


async def test_a_role_with_no_model_warns_before_any_picker_opens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg.chat_model = ""
    app = _BarApp()
    async with await _drive(app, _bar_pick, _rows(LLAMA, OPENVINO), monkeypatch) as pilot:
        await pilot.pause()
        await _bar_pick(app, pilot)
        assert await wait_until(pilot, lambda: len(_toasts()) == 1)
        assert _toasts() == [msg.ENGINE_NO_MODEL.format(role=WorkerRole.CHAT)]
        assert _severities() == ["warning"]
        assert _picker_count(app) == 0


@pytest.mark.parametrize(("name", "app_cls", "trigger"), EXPLICIT_SITES, ids=SITE_IDS)
async def test_two_choices_open_the_picker(
    name: str,
    app_cls: type[LilbeeAppHost],
    trigger: Callable[[Any, Any], Awaitable[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = app_cls()
    rows = _rows(LLAMA, OPENVINO, LEMONADE_BY_HAND)
    async with await _drive(app, trigger, rows, monkeypatch) as pilot:
        await pilot.pause()
        await trigger(app, pilot)
        assert await wait_until(pilot, lambda: _picker_count(app) == 1)
        assert _toasts() == []


async def test_enter_on_a_model_with_one_choice_returns_the_model_and_pins_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _PickerApp()
    rows = _rows(LLAMA, LEMONADE_BY_HAND)
    async with await _drive(app, _picker_e, rows, monkeypatch) as pilot:
        ml = app.screen.query_one("#picker-list", ModelList)
        assert await wait_until(pilot, lambda: ml.row_count > 0)
        ml.focus()
        ml.highlighted = 0
        await pilot.pause()
        await pilot.press("enter")
        assert await wait_until(pilot, lambda: app.results == [GGUF_REF])
        assert _picker_count(app) == 0
        assert _stored() == {}
        assert _toasts() == []


async def test_enter_on_a_model_with_two_choices_opens_the_picker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _PickerApp()
    async with await _drive(app, _picker_e, _rows(LLAMA, OPENVINO), monkeypatch) as pilot:
        ml = app.screen.query_one("#picker-list", ModelList)
        assert await wait_until(pilot, lambda: ml.row_count > 0)
        ml.focus()
        ml.highlighted = 0
        await pilot.pause()
        await pilot.press("enter")
        assert await wait_until(pilot, lambda: _picker_count(app) == 1)
        assert app.results == []


async def test_a_hosted_model_says_no_engine_can_change_on_the_e_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _PickerApp()
    with mock.patch(
        "lilbee.cli.tui.screens.model_picker.routes_to_native_model", return_value=False
    ):
        async with await _drive(app, _picker_e, _rows(LLAMA, OPENVINO), monkeypatch) as pilot:
            await pilot.pause()
            await _picker_e(app, pilot)
            assert await wait_until(pilot, lambda: _toasts() == [msg.MODEL_INFO_NO_ENGINE_CHOICE])
            assert _picker_count(app) == 0
