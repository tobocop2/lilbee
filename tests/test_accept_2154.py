"""Acceptance for tobocop2/lilbee#2154: the engine picker opens only when two engines can be chosen.

Run on the build host as tests/test_accept_2154.py in a clone of the base, with -s so the CELL
lines print. Every cell drives one place that opens the picker, with fabricated engine rows, and
compares what the screen shows with what the rule says. The inputs come from a generator over
the state of three engines. The oracle is the rule (selectable = installed, or has a download),
plus a control run: what the picker stores and shows today when the user picks the same row.
"""

from __future__ import annotations

import itertools
import json
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from textual.app import ComposeResult
from textual.widgets import OptionList, Static

from lilbee.app import engine_service
from lilbee.app.engine_service import EngineOption, InstallRoute
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.screens.engine_picker import EnginePickerModal
from lilbee.cli.tui.screens.model_picker import ModelPickerModal
from lilbee.cli.tui.widgets.confirm_dialog import ConfirmDialog
from lilbee.cli.tui.widgets.model_bar import ModelBar, ModelOption, ModelPickerButton
from lilbee.cli.tui.widgets.model_list import ModelList
from lilbee.core import settings
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting
from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import AUTO
from lilbee.providers.roles import WorkerRole
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests._toasts import posted_toasts
from tests.conformance.fake_adapter import BundledFakeAdapter

GGUF_REF = "org/repo/file.gguf"
REMOTE_REF = "openai/gpt-4o"
GIB = 1024**3


class _Gguf(BundledFakeAdapter):
    name = "llama.cpp"
    formats = frozenset({"gguf"})
    architectures = frozenset({"gguf_arch"})
    served_roles = frozenset(WorkerRole)


class _Openvino(BundledFakeAdapter):
    name = "openvino"
    formats = frozenset({"gguf"})
    architectures = frozenset({"gguf_arch"})


@pytest.fixture(autouse=True)
def _world(monkeypatch: pytest.MonkeyPatch):
    snapshot = cfg.model_copy()
    cfg.chat_model = GGUF_REF
    cfg.embedding_model = ""
    cfg.vision_model = ""
    cfg.reranker_model = ""
    cfg.preferred_engine = EngineSetting.AUTO
    cfg.engine_choices = None
    cfg.choose_engine_on_pick = True
    fakes = ((EngineName.LLAMA, _Gguf()), (EngineName.OPENVINO, _Openvino()))
    for name in set(choice.ADAPTERS) - {name for name, _ in fakes}:
        monkeypatch.delitem(choice.ADAPTERS, name)  # type: ignore[attr-defined]
    for name, adapter in fakes:
        monkeypatch.setitem(choice.ADAPTERS, name, adapter)  # type: ignore[arg-type]
    monkeypatch.setattr(engine_service, "pack_backend", lambda _host: "metal")
    yield
    for field in type(snapshot).model_fields:
        setattr(cfg, field, getattr(snapshot, field))


# --- the input generator: the state of three engines -------------------------------------------

ENGINES = {
    "llama.cpp": ("absent", "installed", "download", "no_pack"),
    "openvino": ("absent", "installed", "download", "no_pack"),
    "lemonade": ("absent", "no_pack", "by_hand"),
}


def make_row(name: str, state: str) -> EngineOption:
    if state == "installed":
        return EngineOption(name, bundled=name == "llama.cpp", backend="cpu")
    if state == "download":
        return EngineOption(
            name, installed=False, route=InstallRoute.DOWNLOAD, backend="cpu", download_bytes=GIB
        )
    if state == "no_pack":
        return EngineOption(name, installed=False, route=InstallRoute.NO_PACK)
    return EngineOption(
        name, installed=False, route=InstallRoute.BY_HAND, docs_url="https://example.org/docs"
    )


def selectable(row: EngineOption) -> bool:
    """The rule of the issue: a row can be chosen when installed, or when it has a download."""
    return row.name != AUTO and (row.installed or row.route is InstallRoute.DOWNLOAD)


def with_auto(engine_rows: list[EngineOption]) -> list[EngineOption]:
    first = next((r.name for r in engine_rows if r.installed), None)
    return [EngineOption(AUTO, auto_now=first), *engine_rows]


@dataclass(frozen=True)
class RowSet:
    label: str
    rows: tuple[EngineOption, ...]

    @property
    def total(self) -> int:
        return len(self.rows)

    @property
    def live(self) -> list[EngineOption]:
        return [r for r in self.rows if selectable(r)]


def generate_rowsets() -> list[RowSet]:
    """Every state combination, kept as two representatives of each (total, live, sole kind)."""
    groups: dict[tuple[int, int, str], list[RowSet]] = {}
    for states in itertools.product(*ENGINES.values()):
        rows = tuple(
            make_row(name, state)
            for name, state in zip(ENGINES, states, strict=True)
            if state != "absent"
        )
        label = ",".join(f"{n.split('.')[0]}={s}" for n, s in zip(ENGINES, states, strict=True))
        rs = RowSet(label, rows)
        live = rs.live
        sole = ("installed" if live[0].installed else "download") if len(live) == 1 else "-"
        groups.setdefault((rs.total, min(len(live), 2), sole), []).append(rs)
    picked: list[RowSet] = []
    for key in sorted(groups):
        members = groups[key]
        picked.extend(members if len(members) <= 2 else [members[0], members[-1]])
    return picked


ROWSETS = generate_rowsets()


# --- the places that open the picker -----------------------------------------------------------


class PickerApp(LilbeeAppHost):
    model = GGUF_REF

    def __init__(self) -> None:
        super().__init__()
        self.results: list[str | None] = []
        self.later: list[str] = []

    def on_mount(self) -> None:
        self.push_screen(
            ModelPickerModal(
                scope="chat",
                options=[ModelOption("Gemma", self.model)],
                pick_later=self.later.append,
            ),
            self.results.append,
        )


class InfoApp(LilbeeAppHost):
    results: list[Any]

    def compose(self) -> ComposeResult:
        yield Static("")

    def on_mount(self) -> None:
        from lilbee.cli.tui.screens.model_info import ModelInfoModal
        from lilbee.cli.tui.screens.model_picker import _option_to_row

        self.results = []
        row = _option_to_row(ModelOption("Gemma", GGUF_REF), "Gemma", None, False)
        self.push_screen(ModelInfoModal(row), self.results.append)


class BarApp(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield ModelBar()


class FleetApp(LilbeeAppHost):
    def on_mount(self) -> None:
        from lilbee.cli.tui.screens.fleet import FleetScreen

        self.push_screen(FleetScreen())


def _fleet_view() -> Any:
    from lilbee.app.placement import GpuInfo, PlacementView, RolePlacementView

    return PlacementView(
        gpus=tuple(
            GpuInfo(i, "CUDA", f"CUDA{i}", "NVIDIA A40", 44 * GIB, 44 * GIB) for i in range(2)
        ),
        roles=(
            RolePlacementView(WorkerRole.EMBED, "org/embed.gguf", (0,), None, 1, "llama.cpp"),
            RolePlacementView(WorkerRole.CHAT, GGUF_REF, (1,), None, 1, "llama.cpp"),
        ),
        unplaceable=(),
        manual=False,
        spec_json=None,
    )


Trigger = Callable[[Any, Any], Awaitable[None]]


async def _picker_enter(app: Any, pilot: Any) -> None:
    ml = app.screen.query_one("#picker-list", ModelList)
    assert await wait_until(pilot, lambda: ml.row_count > 0)
    ml.focus()
    ml.highlighted = 0
    await pilot.pause()
    await pilot.press("enter")


async def _picker_e_key(app: Any, pilot: Any) -> None:
    ml = app.screen.query_one("#picker-list", ModelList)
    assert await wait_until(pilot, lambda: ml.row_count > 0)
    ml.focus()
    ml.highlighted = 0
    await pilot.pause()
    app.screen.action_change_engine()


async def _info_e_key(app: Any, pilot: Any) -> None:
    await pilot.pause()
    app.screen.action_pick_engine()


async def _bar_e_key(app: Any, pilot: Any) -> None:
    await pilot.pause()
    app.query_one("#model-pick-chat", ModelPickerButton).focus()
    await pilot.press("e")


async def _bar_engine_line(app: Any, pilot: Any) -> None:
    await pilot.pause()
    app.query_one(ModelBar).pick_engine(WorkerRole.CHAT)


async def _fleet_pill(app: Any, pilot: Any) -> Any:
    from lilbee.cli.tui.widgets.fleet_body import FleetPill

    screen = app.screen
    assert await wait_until(pilot, lambda: bool(screen.query("#eng-chat")))
    return screen.query_one("#eng-chat", FleetPill)


async def _fleet_e_key(app: Any, pilot: Any) -> None:
    (await _fleet_pill(app, pilot)).focus()
    await pilot.pause()
    await pilot.press("e")


async def _fleet_pill_press(app: Any, pilot: Any) -> None:
    (await _fleet_pill(app, pilot)).press()


SITES: dict[str, tuple[type[LilbeeAppHost], Trigger]] = {
    "picker-enter": (PickerApp, _picker_enter),
    "picker-e-key": (PickerApp, _picker_e_key),
    "info-e-key": (InfoApp, _info_e_key),
    "bar-e-key": (BarApp, _bar_e_key),
    "bar-engine-line": (BarApp, _bar_engine_line),
    "fleet-e-key": (FleetApp, _fleet_e_key),
    "fleet-pill-press": (FleetApp, _fleet_pill_press),
}
ROLE_SITES = ["bar-e-key", "bar-engine-line", "fleet-e-key", "fleet-pill-press"]
EXPLICIT_SITES = [s for s in SITES if s != "picker-enter"]


# --- what the screen shows ---------------------------------------------------------------------


@dataclass
class Obs:
    modal: int
    confirm: bool
    saved: dict[str, str]
    toasts: list[str]
    result: list[Any]
    disabled: list[bool] | None


def _saved() -> dict[str, str]:
    raw = settings.load(cfg.data_root).get("engine_choices")
    return json.loads(str(raw)) if raw else {}


def observe(app: Any, start: int) -> Obs:
    stack = list(app.screen_stack)
    pickers = [s for s in stack if isinstance(s, EnginePickerModal)]
    disabled = None
    lists = pickers[-1].query(OptionList) if pickers else []
    if lists:
        ol = lists.first()
        disabled = [ol.get_option_at_index(i).disabled for i in range(ol.option_count)]
    return Obs(
        modal=len(pickers),
        confirm=any(isinstance(s, ConfirmDialog) for s in stack),
        saved=_saved(),
        toasts=[n.message for n in posted_toasts()[start:]],
        result=list(getattr(app, "results", [])),
        disabled=disabled,
    )


@dataclass
class Expect:
    modal: int
    confirm: bool
    saved: dict[str, str]
    toasts: Callable[[list[str]], bool]
    toasts_text: str
    result: list[Any] | None = None
    disabled: list[bool] | None = None


def mismatches(obs: Obs, exp: Expect) -> list[str]:
    bad = []
    if obs.modal != exp.modal:
        bad.append(f"picker_open={obs.modal} want {exp.modal}")
    if obs.confirm != exp.confirm:
        bad.append(f"confirm={obs.confirm} want {exp.confirm}")
    if obs.saved != exp.saved:
        bad.append(f"saved={obs.saved} want {exp.saved}")
    if not exp.toasts(obs.toasts):
        bad.append(f"toasts={obs.toasts} want {exp.toasts_text}")
    if exp.result is not None and obs.result != exp.result:
        bad.append(f"result={obs.result} want {exp.result}")
    if exp.disabled is not None and obs.disabled != exp.disabled:
        bad.append(f"disabled={obs.disabled} want {exp.disabled}")
    return bad


def no_toast(toasts: list[str]) -> bool:
    return toasts == []


def toast_equals(want: list[str]) -> Callable[[list[str]], bool]:
    return lambda toasts: toasts == want


def one_toast_with(parts: list[str]) -> Callable[[list[str]], bool]:
    return lambda toasts: len(toasts) == 1 and all(p in toasts[0] for p in parts)


def one_toast(toasts: list[str]) -> bool:
    return len(toasts) == 1 and bool(toasts[0].strip())


# --- the driver --------------------------------------------------------------------------------


async def drive(
    site: str,
    engine_rows: tuple[EngineOption, ...],
    monkeypatch: pytest.MonkeyPatch,
    *,
    expect: Expect | None = None,
    until: Callable[[Obs], bool] | None = None,
    after_open: Callable[[Any, Any], Awaitable[None]] | None = None,
    model: str = GGUF_REF,
    choose_on_pick: bool = True,
    chat_model: str = GGUF_REF,
    escape: bool = False,
) -> Obs:
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets import gpu_fleet_panel as gfp

    rows = with_auto(list(engine_rows))
    with tempfile.TemporaryDirectory() as data:
        cfg.data_root = Path(data)
        monkeypatch.setenv("LILBEE_DATA", data)
        cfg.engine_choices = None
        cfg.chat_model = chat_model
        cfg.choose_engine_on_pick = choose_on_pick
        monkeypatch.setattr(engine_service, "engine_options", lambda _model, reads=None: list(rows))
        monkeypatch.setattr(fbm, "get_placement", lambda: _fleet_view())
        monkeypatch.setattr(fbm, "set_placement", lambda spec: _fleet_view())
        monkeypatch.setattr(gfp, "probe_gpu_stats", lambda devices: {})
        app_cls, trigger = SITES[site]
        app = app_cls()
        app.model = model  # type: ignore[attr-defined]
        start = len(posted_toasts())
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await trigger(app, pilot)
            if after_open is not None:
                await after_open(app, pilot)
            if escape:
                await wait_until(pilot, lambda: observe(app, start).modal == 1)
                await pilot.press("escape")
            if expect is not None:
                await wait_until(
                    pilot, lambda: not mismatches(observe(app, start), expect), max_pauses=60
                )
            elif until is not None:
                await wait_until(pilot, lambda: until(observe(app, start)), max_pauses=60)
            for _ in range(6):
                await pilot.pause()
            return observe(app, start)


def pick_row(name: str) -> Callable[[Any, Any], Awaitable[None]]:
    async def inner(app: Any, pilot: Any) -> None:
        assert await wait_until(pilot, lambda: isinstance(app.screen, EnginePickerModal))
        modal = app.screen
        assert await wait_until(
            pilot, lambda: bool(modal.query(OptionList)) and modal.query_one(OptionList).option_count > 0
        )
        ol = modal.query_one(OptionList)
        ids = [ol.get_option_at_index(i).id for i in range(ol.option_count)]
        ol.highlighted = ids.index(name)
        await pilot.press("enter")

    return inner


_TODAY: dict[tuple[str, str, str], Obs] = {}


async def today(
    site: str, name: str, kind: str, monkeypatch: pytest.MonkeyPatch
) -> Obs:
    """What the picker stores and shows when the user picks the row *name* in state *kind*.

    The control uses a second installed engine, so the picker has two live rows and opens at the
    base and at the head alike.
    """
    key = (site, name, kind)
    if key not in _TODAY:
        other = "openvino" if name == "llama.cpp" else "llama.cpp"
        rows = tuple(
            make_row(n, kind if n == name else "installed") for n in ("llama.cpp", "openvino")
        )
        assert other in [r.name for r in rows]
        obs = await drive(
            site,
            rows,
            monkeypatch,
            after_open=pick_row(name),
            until=lambda o: bool(o.saved) or o.confirm,
        )
        assert obs.saved or obs.confirm, f"control for {key} stored nothing: {obs}"
        _TODAY[key] = obs
    return _TODAY[key]


def reason_parts(rows: tuple[EngineOption, ...]) -> list[str]:
    """For a row nobody can choose: the engine name and the reason the picker row shows."""
    parts: list[str] = []
    for r in rows:
        parts.append(r.name)
        parts.append(
            msg.ENGINE_STATE_BY_HAND if r.route is InstallRoute.BY_HAND else msg.ENGINE_STATE_NO_DOWNLOAD
        )
    return parts


async def expected_for(
    site: str, rs: RowSet, monkeypatch: pytest.MonkeyPatch
) -> tuple[Expect, str]:
    n = len(rs.live)
    if n >= 2:
        return (
            Expect(
                modal=1,
                confirm=False,
                saved={},
                toasts=no_toast,
                toasts_text="none",
                result=[] if site == "picker-enter" else None,
                disabled=[False] + [not selectable(r) for r in rs.rows],
            ),
            "open picker, disabled rows as today",
        )
    if site == "picker-enter":
        return (
            Expect(
                modal=0,
                confirm=False,
                saved={},
                toasts=no_toast,
                toasts_text="none",
                result=[GGUF_REF],
            ),
            "no picker, model returned, nothing pinned",
        )
    if n == 1:
        sole = rs.live[0]
        kind = "installed" if sole.installed else "download"
        ctl = await today(site, sole.name, kind, monkeypatch)
        return (
            Expect(
                modal=0,
                confirm=ctl.confirm,
                saved=ctl.saved,
                toasts=toast_equals(ctl.toasts),
                toasts_text=str(ctl.toasts),
            ),
            f"no picker, row {sole.name} chosen as the picker does today",
        )
    if rs.rows:
        parts = reason_parts(rs.rows)
        return (
            Expect(
                modal=0,
                confirm=False,
                saved={},
                toasts=one_toast_with(parts),
                toasts_text=f"one toast naming {parts}",
            ),
            "no picker, one notice with the reason",
        )
    return (
        Expect(
            modal=0, confirm=False, saved={}, toasts=one_toast, toasts_text="one toast"
        ),
        "no picker, one notice",
    )


def _cell_line(
    site: str, label: str, total: int, live: int, want: str, bad: list[str]
) -> None:
    verdict = "RED " + "; ".join(bad) if bad else "OK"
    print(
        f"CELL site={site} rows=[{label}] engine_rows={total} selectable={live} "
        f"expect=<{want}> {verdict}",
        flush=True,
    )


CELLS = [(site, rs) for site in SITES for rs in ROWSETS]


@pytest.mark.parametrize(
    ("site", "rs"), CELLS, ids=[f"{s}|{rs.label}" for s, rs in CELLS]
)
async def test_the_picker_opens_only_when_two_engines_can_be_chosen(
    site: str, rs: RowSet, monkeypatch: pytest.MonkeyPatch
) -> None:
    exp, want = await expected_for(site, rs, monkeypatch)
    obs = await drive(site, rs.rows, monkeypatch, expect=exp)
    bad = mismatches(obs, exp)
    _cell_line(site, rs.label, rs.total, len(rs.live), want, bad)
    assert not bad


# --- contexts that must not change: head equals base -------------------------------------------

INSTALLED_PAIR = (make_row("llama.cpp", "installed"), make_row("openvino", "installed"))


@pytest.mark.parametrize(
    ("name", "kwargs", "want"),
    [
        (
            "setting-off",
            {"choose_on_pick": False},
            "choose_engine_on_pick off: model returned, no picker",
        ),
        ("remote-ref", {"model": REMOTE_REF}, "a hosted model: model returned, no picker"),
    ],
)
async def test_the_model_pick_that_never_asks_stays_that_way(
    name: str, kwargs: dict[str, Any], want: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = kwargs.get("model", GGUF_REF)
    exp = Expect(
        modal=0, confirm=False, saved={}, toasts=no_toast, toasts_text="none", result=[ref]
    )
    obs = await drive("picker-enter", INSTALLED_PAIR, monkeypatch, expect=exp, **kwargs)
    bad = mismatches(obs, exp)
    _cell_line(f"picker-enter/{name}", "llama=installed,openvino=installed", 2, 2, want, bad)
    assert not bad


@pytest.mark.parametrize("site", ROLE_SITES)
async def test_a_role_with_no_model_still_says_so_and_opens_nothing(
    site: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    exp = Expect(
        modal=0,
        confirm=False,
        saved={},
        toasts=one_toast_with(["No chat model is set"]),
        toasts_text="one toast: no chat model",
    )
    obs = await drive(site, INSTALLED_PAIR, monkeypatch, expect=exp, chat_model="")
    bad = mismatches(obs, exp)
    _cell_line(f"{site}/no-model", "llama=installed,openvino=installed", 2, 2, "no picker, no-model toast", bad)
    assert not bad


@pytest.mark.parametrize("site", EXPLICIT_SITES)
async def test_escape_in_the_picker_stores_nothing(
    site: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    exp = Expect(modal=0, confirm=False, saved={}, toasts=no_toast, toasts_text="none")
    obs = await drive(site, INSTALLED_PAIR, monkeypatch, expect=exp, escape=True)
    bad = mismatches(obs, exp)
    _cell_line(f"{site}/escape", "llama=installed,openvino=installed", 2, 2, "closed, nothing stored", bad)
    assert not bad


@pytest.mark.parametrize("site", EXPLICIT_SITES)
@pytest.mark.parametrize("name", ["llama.cpp", "openvino"])
async def test_picking_a_row_of_a_two_row_picker_stores_it(
    site: str, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctl = await today(site, name, "installed", monkeypatch)
    print(
        f"CONTROL site={site} pick={name} saved={ctl.saved} toasts={ctl.toasts} confirm={ctl.confirm}",
        flush=True,
    )
    assert ctl.saved and len(ctl.toasts) == 1 and name in ctl.toasts[0]


def test_the_generator_covers_every_class_and_is_not_empty() -> None:
    classes = {(rs.total, min(len(rs.live), 2)) for rs in ROWSETS}
    live_counts = {len(rs.live) for rs in ROWSETS}
    print(
        f"GENERATOR rowsets={len(ROWSETS)} sites={len(SITES)} cells={len(CELLS)} "
        f"live_counts={sorted(live_counts)} classes={len(classes)}",
        flush=True,
    )
    assert len(ROWSETS) > 10
    assert {0, 1} <= live_counts and any(c >= 2 for c in live_counts)
