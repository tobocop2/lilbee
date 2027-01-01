"""Tests for the Fleet view: FleetScreen hosting FleetBody.

These drive the real widgets (GPU toggle pills, replica steppers, key
bindings) rather than poking private state, so the input path is actually
exercised.
"""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace

import pytest
from textual.widgets import Label

from lilbee.app.placement import CLEAR_INSTRUCTION
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.messages import in_app
from lilbee.cli.tui.widgets.fleet_body import FleetBody, FleetPill
from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel
from lilbee.core import settings
from lilbee.core.config import cfg
from lilbee.core.remedy import Step, engine_command, remedy
from lilbee.providers.base import ProviderError
from lilbee.providers.roles import WorkerRole
from tests._async_wait import laid_out, press_widget, wait_until
from tests._fleet_editor import editor_spec
from tests._lilbee_app_test_host import LilbeeAppHost

GIB = 1024**3


def _make_view(  # type: ignore[type-arg]
    *,
    manual: bool = False,
    unplaceable: tuple = (),
    spec_json=None,
    swap_classes: tuple = (),
    rejected_spec_json=None,
):
    from lilbee.app.placement import GpuInfo, PlacementView, RolePlacementView
    from lilbee.providers.roles import WorkerRole

    return PlacementView(
        gpus=tuple(
            GpuInfo(i, "CUDA", f"CUDA{i}", "NVIDIA A40", 44 * GIB, 44 * GIB) for i in range(4)
        ),
        roles=(
            RolePlacementView(WorkerRole.EMBED, "org/embed.gguf", (0,), None, 1, "llama.cpp"),
            RolePlacementView(WorkerRole.CHAT, "org/chat.gguf", (1,), None, 1, "llama.cpp"),
        ),
        unplaceable=unplaceable,
        manual=manual,
        spec_json=spec_json,
        swap_classes=swap_classes,
        rejected_spec_json=rejected_spec_json,
    )


@pytest.fixture(autouse=True)
def _the_loaded_spec_is_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    """A patched view stands for the saved placement, so its spec goes to config.toml."""
    render = FleetBody._render_saved

    def _render(body: FleetBody, view) -> None:  # type: ignore[no-untyped-def]
        spec_json = view.spec_json or view.rejected_spec_json
        if spec_json:
            settings.update_values(cfg.data_root, {"placement": spec_json})
        else:
            settings.delete_values(cfg.data_root, ["placement"])
        render(body, view)

    monkeypatch.setattr(FleetBody, "_render_saved", _render)


class FleetTestApp(LilbeeAppHost):
    """Minimal app host for FleetScreen tests."""

    CSS = ""

    def on_mount(self) -> None:
        from lilbee.cli.tui.screens.fleet import FleetScreen

        self.push_screen(FleetScreen())


def _generated(app) -> str:  # type: ignore[no-untyped-def]
    """The equivalent-spec JSON the editor state produces.

    The on-screen spec readout was removed for a cleaner drawer; the underlying
    ``editor_spec`` it rendered is what these tests actually assert on.
    """
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.fleet.placement_spec import PlacementError

    body = app.screen.query_one(FleetBody)
    try:
        spec = editor_spec(body)
    except PlacementError as exc:
        return str(exc)
    return spec.to_json() if spec else "(auto)"


async def _toggle_device(pilot, selector: str, *, expect_on: bool = True) -> None:  # type: ignore[no-untyped-def]
    """Activate a GPU toggle and wait until the press has been applied.

    ``pilot.click`` resolves the target's screen coordinates up front, so under
    parallel load it can fire before layout settles and miss the pill
    entirely. ``FleetPill.press`` posts ``FleetPill.Pressed`` directly (no
    coordinates), and the handler flips the ``on`` class in the same step that
    mutates the device set -- so wait for that class as the post-condition.
    """
    pill = pilot.app.screen.query_one(selector, FleetPill)
    pill.press()
    for _ in range(100):
        await pilot.pause()
        if pill.has_class("on") == expect_on:
            return
    raise AssertionError(f"{selector} did not reach on={expect_on}")  # pragma: no cover


async def _step_until_generated(pilot, selector: str, app, predicate) -> None:  # type: ignore[no-untyped-def]
    """Activate a control and wait until the generated spec satisfies ``predicate``.

    The replica stepper has no ``on`` class to watch, so synchronise on the
    equivalent-spec text it drives. Uses ``FleetPill.press`` for the same
    coordinate-free reason as ``_toggle_device``.
    """
    pilot.app.screen.query_one(selector, FleetPill).press()
    for _ in range(100):
        await pilot.pause()
        if predicate(_generated(app)):
            return
    raise AssertionError(
        f"{selector}: generated never matched: {_generated(app)!r}"
    )  # pragma: no cover


def _make_view_with_skipped():
    from lilbee.app.placement import (
        GpuInfo,
        PlacementView,
        RolePlacementView,
        SkippedRole,
    )
    from lilbee.providers.roles import WorkerRole

    return PlacementView(
        gpus=(GpuInfo(0, "MTL", "MTL0", "Apple M3", 24 * GIB, 20 * GIB),),
        roles=(RolePlacementView(WorkerRole.EMBED, "org/embed.gguf", (0,), None, 1, "llama.cpp"),),
        unplaceable=(),
        manual=False,
        spec_json=None,
        skipped_not_installed=(SkippedRole(WorkerRole.CHAT, "Qwen/Qwen3-4B-GGUF/Q4.gguf"),),
    )


@pytest.mark.asyncio
async def test_skipped_role_shows_not_downloaded_note(monkeypatch):
    """A configured role skipped for a missing model shows a legible 'not downloaded'
    line, not an unexplained empty table."""
    from textual.widgets import Static

    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", _make_view_with_skipped)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        note = app.screen.query_one("#placement-skipped", Static)
        assert note.display is True
        rendered = str(note.render())
        assert "chat" in rendered
        assert "not downloaded" in rendered
        assert "Qwen3-4B" in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["local/[b]eta-model.gguf", "org/q[red]x.gguf"])
async def test_skipped_note_shows_a_bracketed_model_name_as_written(monkeypatch, model):
    """The skipped model comes from the configured ref; ``[b]`` must not restyle it."""
    from dataclasses import replace

    from textual.widgets import Static

    from lilbee.app.placement import SkippedRole
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.roles import WorkerRole

    view = replace(
        _make_view_with_skipped(), skipped_not_installed=(SkippedRole(WorkerRole.CHAT, model),)
    )
    monkeypatch.setattr(fbm, "get_placement", lambda: view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        rendered = str(app.screen.query_one("#placement-skipped", Static).render())
    assert f"chat: {fbm._clean_model_name(model)} not downloaded" in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(140, 44), (80, 30)])
async def test_a_role_with_no_engine_shows_its_notice(monkeypatch, size):
    """A role no installed engine loads shows its notice, naming the fix, not an empty table."""
    from dataclasses import replace

    from textual.widgets import Static

    from lilbee.app.placement import SkippedNoEngine
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.roles import WorkerRole

    notice = "No installed engine loads the mlx format. Run lilbee engine list to see them."
    view = replace(
        _make_view(), skipped_no_engine=(SkippedNoEngine(WorkerRole.CHAT, "org/m#mlx", notice),)
    )
    monkeypatch.setattr(fbm, "get_placement", lambda: view)

    app = FleetTestApp()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        note = app.screen.query_one("#placement-skipped", Static)
        assert note.display is True
        assert str(note.render()) == f"chat: {in_app(notice)}"


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(140, 44), (80, 30)])
async def test_a_model_of_unknown_size_shows_its_notice(monkeypatch, size):
    """A role placed on the unknown-size reserve says so in the fleet note, once."""
    from dataclasses import replace

    from textual.widgets import Static

    from lilbee.app.placement import SizeUnknownRole
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.roles import WorkerRole

    notice = "The size of the chat model org/m is unknown, so 8.0 GiB is reserved for it."
    view = replace(_make_view(), size_unknown=(SizeUnknownRole(WorkerRole.CHAT, "org/m", notice),))
    monkeypatch.setattr(fbm, "get_placement", lambda: view)

    app = FleetTestApp()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        note = app.screen.query_one("#placement-skipped", Static)
        assert note.display is True
        assert str(note.render()) == notice


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(140, 44), (80, 30)])
async def test_a_role_past_the_free_memory_shows_its_notice(monkeypatch, size):
    """A role that needs more memory than is free now says so in the fleet note."""
    from dataclasses import replace

    from textual.widgets import Static

    from lilbee.app.placement import LowMemoryRole
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.roles import WorkerRole

    notice = "Running the chat model org/m brings this plan to 24.0 GiB."
    short = LowMemoryRole(WorkerRole.CHAT, "org/m", 24, 18, notice)
    monkeypatch.setattr(fbm, "get_placement", lambda: replace(_make_view(), low_memory=(short,)))

    app = FleetTestApp()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        note = app.screen.query_one("#placement-skipped", Static)
        assert note.display is True
        assert str(note.render()) == notice


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(140, 44), (80, 30)])
async def test_a_tight_role_shows_how_much_memory_it_lacks_and_what_to_do(monkeypatch, size):
    """A role placed on a card that cannot hold it says so in the fleet note."""
    from textual.widgets import Static

    from lilbee.app import placement as app_placement
    from lilbee.core.config import cfg
    from lilbee.providers.fleet.devices import FleetDevice
    from lilbee.providers.fleet.placement import InstancePlan
    from lilbee.providers.fleet.planning import ResolvedPlacement
    from lilbee.providers.roles import WorkerRole

    plan = ResolvedPlacement(
        devices=(FleetDevice("CUDA", 0, "NVIDIA A40", 44 * GIB, 44 * GIB),),
        instances=(InstancePlan(role=WorkerRole.CHAT, devices=(0,)),),
        unplaceable_roles=(),
        model_refs={WorkerRole.CHAT: "org/m"},
        tight_roles={WorkerRole.CHAT: 3 * GIB},
    )
    monkeypatch.setattr(cfg, "placement", None)
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: plan)

    app = FleetTestApp()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        note = app.screen.query_one("#placement-skipped", Static)
        assert note.display is True
        rendered = str(note.render())
        assert "Memory is tight for the chat model org/m" in rendered
        assert "3.0 GiB more GPU memory than is available" in rendered
        assert "free up GPU memory or use a smaller model" in rendered


@pytest.mark.asyncio
async def test_two_tight_roles_show_one_line_each(monkeypatch):
    """The fleet note puts each tight role on its own line, in role-name order."""
    from textual.widgets import Static

    from lilbee.app import placement as app_placement
    from lilbee.core.config import cfg
    from lilbee.providers.fleet.devices import FleetDevice
    from lilbee.providers.fleet.placement import InstancePlan
    from lilbee.providers.fleet.planning import ResolvedPlacement
    from lilbee.providers.roles import WorkerRole

    plan = ResolvedPlacement(
        devices=(FleetDevice("CUDA", 0, "NVIDIA A40", 44 * GIB, 44 * GIB),),
        instances=(
            InstancePlan(role=WorkerRole.CHAT, devices=(0,)),
            InstancePlan(role=WorkerRole.EMBED, devices=(0,)),
        ),
        unplaceable_roles=(),
        model_refs={WorkerRole.CHAT: "org/chat", WorkerRole.EMBED: "org/embed"},
        tight_roles={WorkerRole.EMBED: 1 * GIB, WorkerRole.CHAT: 3 * GIB},
    )
    monkeypatch.setattr(cfg, "placement", None)
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: plan)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        lines = str(app.screen.query_one("#placement-skipped", Static).render()).split("\n")

    assert len(lines) == 2
    assert lines[0].startswith("Memory is tight for the chat model org/chat:")
    assert lines[1].startswith("Memory is tight for the embed model org/embed:")


@pytest.mark.asyncio
async def test_no_skipped_note_when_all_models_installed(monkeypatch):
    """With every configured model installed the note stays hidden."""
    from textual.widgets import Static

    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.screen.query_one("#placement-skipped", Static).display is False


@pytest.mark.asyncio
async def test_fleet_view_shows_live_rows_with_role_badges(monkeypatch):
    """Fleet view mounts FleetBody, which pushes role badges into GpuFleetPanel."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        panel = app.screen.query_one(GpuFleetPanel)
        # chat is on device 1; role badge for device 1 must start with "chat"
        assert panel._roles[1].plain.startswith("\u25a0 chat")


@pytest.mark.asyncio
async def test_screen_lists_gpus_with_roles(monkeypatch):
    """The live GPU table renders one row per GPU and shows each card's role."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets import gpu_fleet_panel as gfp
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel, GpuStat

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    stats = {i: GpuStat(i, None, 10 * GIB, 47 * GIB) for i in range(4)}
    monkeypatch.setattr(gfp, "probe_gpu_stats", lambda devices: stats)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        panel = app.screen.query_one(GpuFleetPanel)
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        rendered = str(panel.render())
        assert rendered.count("CUDA") == 4  # one row per GPU
        assert "embed" in rendered  # CUDA0's role
        assert "chat" in rendered  # CUDA1's role


@pytest.mark.asyncio
async def test_toggle_device_updates_spec(monkeypatch):
    """Clicking a GPU toggle for a role updates the generated spec live."""
    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _toggle_device(pilot, "#dev-embed-2")  # add CUDA2 to embed
        assert '"embed": {"devices": [0, 2]}' in _generated(app)


def _make_split_view():  # type: ignore[no-untyped-def]
    """A view whose chat role carries a manual, uneven tensor split across CUDA1+2."""
    from lilbee.app.placement import GpuInfo, PlacementView, RolePlacementView
    from lilbee.providers.roles import WorkerRole

    return PlacementView(
        gpus=tuple(
            GpuInfo(i, "CUDA", f"CUDA{i}", "NVIDIA A40", 44 * GIB, 44 * GIB) for i in range(4)
        ),
        roles=(
            RolePlacementView(WorkerRole.CHAT, "org/chat.gguf", (1, 2), (3, 1), 1, "llama.cpp"),
        ),
        unplaceable=(),
        manual=True,
        spec_json=None,
    )


@pytest.mark.asyncio
async def test_editor_preserves_manual_tensor_split_when_unedited(monkeypatch):
    """A loaded manual split is re-emitted verbatim, so re-applying an untouched
    placement doesn't fall back to an even split that OOMs unequal cards."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import WorkerRole

    monkeypatch.setattr(fbm, "get_placement", _make_split_view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        spec = editor_spec(app.screen.query_one(FleetBody))
        assert spec.roles[WorkerRole.CHAT].tensor_split == (3, 1)


@pytest.mark.asyncio
async def test_editing_devices_clears_stale_tensor_split(monkeypatch):
    """Toggling a role's devices drops the loaded split: its length no longer fits
    the new card set, so the planner re-derives a capacity split."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import WorkerRole

    monkeypatch.setattr(fbm, "get_placement", _make_split_view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _toggle_device(pilot, "#dev-chat-3")  # chat now on CUDA1+2+3
        spec = editor_spec(app.screen.query_one(FleetBody))
        assert spec.roles[WorkerRole.CHAT].devices == (1, 2, 3)
        assert spec.roles[WorkerRole.CHAT].tensor_split is None


@pytest.mark.asyncio
async def test_cannot_remove_last_device(monkeypatch):
    """A role must keep at least one GPU; toggling its only device is a no-op."""
    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _toggle_device(pilot, "#dev-embed-0", expect_on=True)  # only device -> stays
        assert '"embed": {"devices": [0]}' in _generated(app)


@pytest.mark.asyncio
async def test_replica_stepper(monkeypatch):
    """The +/- stepper changes replicas (floored at 1) for a replicated role."""
    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _step_until_generated(pilot, "#rep-embed-inc", app, lambda g: '"replicas": 2' in g)
        assert '"replicas": 2' in _generated(app)
        await _step_until_generated(pilot, "#rep-embed-dec", app, lambda g: "replicas" not in g)
        assert "replicas" not in _generated(app)
        app.screen.query_one("#rep-embed-dec", FleetPill).press()  # floored at 1 (stays omitted)
        await pilot.pause()
        assert "replicas" not in _generated(app)


@pytest.mark.asyncio
async def test_no_replica_stepper_for_chat(monkeypatch):
    """Non-replicated roles (chat) have no replica stepper."""
    from textual.css.query import NoMatches

    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        with pytest.raises(NoMatches):
            app.screen.query_one("#rep-chat-inc", FleetPill)


def _make_vision_view(*, replicas: int = 1, devices: tuple[int, ...] = (0,)):
    from lilbee.app.placement import GpuInfo, PlacementView, RolePlacementView
    from lilbee.providers.roles import WorkerRole

    return PlacementView(
        gpus=tuple(
            GpuInfo(i, "CUDA", f"CUDA{i}", "NVIDIA A40", 44 * GIB, 44 * GIB) for i in range(2)
        ),
        roles=(
            RolePlacementView(
                WorkerRole.VISION, "org/vision.gguf", devices, None, replicas, "llama.cpp"
            ),
        ),
        unplaceable=(),
        manual=False,
        spec_json=None,
    )


@pytest.mark.asyncio
async def test_vision_stepper_stays_at_one_on_a_gpu(monkeypatch):
    """A vision row on cards never steps past one server: a second would share its card."""
    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_vision_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        app.screen.query_one("#rep-vision-inc", FleetPill).press()
        await pilot.pause()
        assert "replicas" not in _generated(app)


@pytest.mark.asyncio
async def test_vision_replicas_on_the_cpu_step_up_and_clamp_back_on_a_card(monkeypatch):
    """The cpu target takes any count; pressing a card puts the role on it at one server."""
    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_vision_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _step_until_generated(pilot, "#tgt-vision-cpu", app, lambda g: '"cpu"' in g)
        await _step_until_generated(pilot, "#rep-vision-inc", app, lambda g: '"replicas": 2' in g)
        await _step_until_generated(pilot, "#rep-vision-inc", app, lambda g: '"replicas": 3' in g)
        await _step_until_generated(
            pilot, "#dev-vision-0", app, lambda g: '"devices": [0]' in g and "replicas" not in g
        )


@pytest.mark.asyncio
async def test_a_vision_row_edited_above_one_server_is_refused_on_apply(monkeypatch):
    """A vision row pinned to two servers raises the refusal the parser words."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.fleet.placement_spec import PlacementError
    from lilbee.providers.roles import WorkerRole

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_vision_view(replicas=2))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        body._edits[WorkerRole.VISION].planned = False
        body._touched[WorkerRole.VISION] = body._edits[WorkerRole.VISION]
        with pytest.raises(PlacementError, match=r"vision: replicas 2 would put 2 servers"):
            body._draft()


@pytest.mark.asyncio
async def test_an_auto_plan_of_two_vision_servers_saves_unedited(monkeypatch):
    """An auto plan with one vision server per card applies as the automatic plan."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import RoleTarget, WorkerRole

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_vision_view(replicas=2, devices=(0, 1)))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        spec = editor_spec(app.screen.query_one(FleetBody))
        assert spec is not None
        vision = spec.roles[WorkerRole.VISION]
        assert vision.target is RoleTarget.AUTO
        assert vision.devices == ()


@pytest.mark.asyncio
async def test_the_vision_minus_pill_drops_a_server_instead_of_splitting_one(monkeypatch):
    """Stepping two vision servers down leaves one server on one card, not one split server."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import WorkerRole

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_vision_view(replicas=2, devices=(0, 1)))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        app.screen.query_one("#rep-vision-dec", FleetPill).press()
        await pilot.pause()
        vision = editor_spec(app.screen.query_one(FleetBody)).roles[WorkerRole.VISION]
        assert vision.devices == (0,)
        assert vision.replicas == 1


@pytest.mark.asyncio
async def test_the_vision_plus_pill_keeps_the_servers_of_an_auto_plan(monkeypatch):
    """The plus pill on a row at the server count of its plan changes nothing."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import RoleTarget, WorkerRole

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_vision_view(replicas=2, devices=(0, 1)))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        app.screen.query_one("#rep-vision-inc", FleetPill).press()
        await pilot.pause()
        vision = editor_spec(app.screen.query_one(FleetBody)).roles[WorkerRole.VISION]
        assert vision.target is RoleTarget.AUTO
        assert list(app._notifications) == []


def _one_role_view(role, *, replicas: int, devices: tuple[int, ...]):  # type: ignore[no-untyped-def]
    from lilbee.app.placement import GpuInfo, PlacementView, RolePlacementView

    return PlacementView(
        gpus=tuple(
            GpuInfo(i, "CUDA", f"CUDA{i}", "NVIDIA A40", 44 * GIB, 44 * GIB) for i in range(2)
        ),
        roles=(RolePlacementView(role, "org/model.gguf", devices, None, replicas, "llama.cpp"),),
        unplaceable=(),
        manual=False,
        spec_json=None,
    )


@pytest.mark.asyncio
async def test_an_auto_plan_of_one_vision_server_keeps_its_card_in_an_edited_spec(monkeypatch):
    """One vision server is a plain row: an edited spec pins it to its card, not as automatic."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import RoleTarget, WorkerRole

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_vision_view(replicas=1, devices=(0,)))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        vision = editor_spec(app.screen.query_one(FleetBody)).roles[WorkerRole.VISION]
        assert vision.target is not RoleTarget.AUTO
        assert vision.devices == (0,)


@pytest.mark.asyncio
async def test_an_auto_plan_of_two_chat_replicas_keeps_both_in_an_edited_spec(monkeypatch):
    """A role that is not one-server-per-card keeps its replicas in an edited spec."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import RoleTarget, WorkerRole

    view = _one_role_view(WorkerRole.CHAT, replicas=2, devices=(0, 1))
    monkeypatch.setattr(fbm, "get_placement", lambda: view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        chat = editor_spec(app.screen.query_one(FleetBody)).roles[WorkerRole.CHAT]
        assert chat.target is not RoleTarget.AUTO
        assert chat.devices == (0, 1)
        assert chat.replicas == 2


@pytest.mark.asyncio
async def test_the_vision_minus_pill_keeps_the_cards_of_one_split_server(monkeypatch):
    """One vision server split across two cards is not stacked: minus leaves both cards."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import WorkerRole

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_vision_view(replicas=1, devices=(0, 1)))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        app.screen.query_one("#rep-vision-dec", FleetPill).press()
        await pilot.pause()
        vision = editor_spec(app.screen.query_one(FleetBody)).roles[WorkerRole.VISION]
        assert vision.devices == (0, 1)
        assert vision.replicas == 1


@pytest.mark.asyncio
async def test_preview_uses_edited_spec(monkeypatch):
    """ctrl+r resolves the placement built from the toggles, not a stale value."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.fleet.placement_spec import PlacementSpec
    from lilbee.providers.roles import WorkerRole

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    calls: list[object] = []

    def _preview(spec):  # type: ignore[no-untyped-def]
        calls.append(spec)
        return _make_view()

    monkeypatch.setattr(fbm, "preview_placement", _preview)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _toggle_device(pilot, "#dev-chat-3")  # chat now on CUDA1 + CUDA3
        await pilot.press("ctrl+r")
        await pilot.pause()
        await pilot.pause()

    assert calls and isinstance(calls[0], PlacementSpec)
    assert calls[0].roles[WorkerRole.CHAT].devices == (1, 3)


@pytest.mark.asyncio
async def test_apply_uses_edited_spec(monkeypatch):
    """ctrl+s applies the placement built from the toggles."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.fleet.placement_spec import PlacementSpec
    from lilbee.providers.roles import WorkerRole

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    calls: list[object] = []
    monkeypatch.setattr(
        fbm, "set_placement", lambda spec, check=None: calls.append(spec) or _make_view(manual=True)
    )

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _toggle_device(pilot, "#dev-embed-3")
        await pilot.press("ctrl+s")
        await pilot.pause()
        await pilot.pause()

    assert calls and isinstance(calls[0], PlacementSpec)
    assert calls[0].roles[WorkerRole.EMBED].devices == (0, 3)


@pytest.mark.asyncio
async def test_clear_calls_set_placement_none(monkeypatch):
    """ctrl+x restores auto placement via set_placement(None)."""
    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    calls: list[object] = []
    monkeypatch.setattr(
        fbm, "set_placement", lambda spec, check=None: calls.append(spec) or _make_view()
    )

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+x")
        await pilot.pause()
        await pilot.pause()

    assert calls == [None]


@pytest.mark.asyncio
async def test_preview_error_notifies(monkeypatch):
    """A PlacementError from preview surfaces as a notification, not a crash."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.fleet.placement_spec import PlacementError

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    def _boom(spec):  # type: ignore[no-untyped-def]
        raise PlacementError("chat needs 70 GiB but device 0 has 40 GiB free")

    monkeypatch.setattr(fbm, "preview_placement", _boom)

    notes: list[tuple[str, object]] = []
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one("FleetBody")
        monkeypatch.setattr(body, "notify", lambda msg, **k: notes.append((msg, k.get("severity"))))
        await _toggle_device(pilot, "#dev-embed-2")
        await pilot.press("ctrl+r")
        await app.workers.wait_for_complete()
        await pilot.pause()

    assert ("chat needs 70 GiB but device 0 has 40 GiB free", "error") in notes


@pytest.mark.asyncio
async def test_apply_error_notifies(monkeypatch):
    """A PlacementError from set_placement surfaces as a notification."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.fleet.placement_spec import PlacementError

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    def _oom(spec, check=None):  # type: ignore[no-untyped-def]
        raise PlacementError("oom")

    monkeypatch.setattr(fbm, "set_placement", _oom)
    monkeypatch.setattr(fbm, "wait_chat_ready", lambda: None)

    notes: list[tuple[str, object]] = []
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one("FleetBody")
        monkeypatch.setattr(body, "notify", lambda msg, **k: notes.append((msg, k.get("severity"))))
        await pilot.press("ctrl+s")
        await app.workers.wait_for_complete()
        await pilot.pause()

    assert ("oom", "error") in notes


@pytest.mark.asyncio
async def test_unplaceable_warns(monkeypatch):
    """A role that does not fit is surfaced as a warning on load."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.roles import WorkerRole

    view = _make_view(unplaceable=(WorkerRole.VISION,))
    monkeypatch.setattr(fbm, "get_placement", lambda: view)

    notes: list[str] = []
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        body = app.screen.query_one("FleetBody")
        body.notify = lambda msg, **k: notes.append(msg)  # type: ignore[method-assign]
        body._load_worker()
        await app.workers.wait_for_complete()
        await pilot.pause()

    assert any("vision" in n.lower() for n in notes)


@pytest.mark.asyncio
async def test_the_drawer_says_why_a_role_does_not_fit(monkeypatch):
    """A role that gets no server shows the planner's reason beside the warning, as the CLI does."""
    from dataclasses import replace

    from textual.widgets import Static

    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.roles import WorkerRole

    reason = (
        "vision model org/vision.gguf does not fit available memory and will not be served. "
        "Pick a smaller model."
    )
    view = replace(_make_view(unplaceable=(WorkerRole.VISION,)), refusal=reason)
    monkeypatch.setattr(fbm, "get_placement", lambda: view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        line = app.screen.query_one("#placement-skipped", Static)
        assert line.display
        assert str(line.render()) == reason


@pytest.mark.asyncio
async def test_a_fallback_drawer_names_the_reason_and_where_each_pinned_role_runs(monkeypatch):
    """After a placement fallback the drawer says what CLI, REST and MCP say."""
    from dataclasses import replace

    from textual.widgets import Static

    from lilbee.cli.tui.widgets import fleet_body as fbm

    reason = "embed is pinned to device 7, but this machine lists only devices 0 to 3."
    dropped = "The pins are dropped: embed was pinned to device 7 and now runs on device 0."
    view = replace(
        _make_view(rejected_spec_json='{"embed": {"devices": [7]}}'),
        refusal=reason,
        pins_dropped=dropped,
    )
    monkeypatch.setattr(fbm, "get_placement", lambda: view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        line = app.screen.query_one("#placement-skipped", Static)
        assert line.display
        assert str(line.render()).split("\n") == [reason, dropped, in_app(CLEAR_INSTRUCTION)]


@pytest.mark.asyncio
async def test_a_drawer_for_a_waiting_spec_does_not_offer_to_clear_it(monkeypatch):
    """A spec that waits for an engine is kept, so the drawer gives no clear instruction."""
    from dataclasses import replace

    from textual.widgets import Static

    from lilbee.app.placement import PlacementRefusal
    from lilbee.cli.tui.widgets import fleet_body as fbm

    view = replace(
        _make_view(rejected_spec_json='{"chat": {"devices": [0]}}'),
        refusal="The saved placement applies once an engine is installed.",
        refusal_kind=PlacementRefusal.WAITING_FOR_ENGINE,
    )
    monkeypatch.setattr(fbm, "get_placement", lambda: view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        line = app.screen.query_one("#placement-skipped", Static)
        assert CLEAR_INSTRUCTION not in str(line.render())


@pytest.mark.asyncio
async def test_co_tenant_roles_are_surfaced(monkeypatch):
    """Co-tenants are placed but share memory, so the drawer says so rather than
    letting two roles on one card read as an over-committed plan."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.roles import WorkerRole

    view = _make_view(swap_classes=(frozenset({WorkerRole.CHAT}), frozenset({WorkerRole.VISION})))
    monkeypatch.setattr(fbm, "get_placement", lambda: view)

    notes: list[str] = []
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        body = app.screen.query_one("FleetBody")
        body.notify = lambda msg, **k: notes.append(msg)  # type: ignore[method-assign]
        body._load_worker()
        await app.workers.wait_for_complete()
        await pilot.pause()

    assert any("one loaded at a time" in n for n in notes)
    assert any("chat, vision" in n for n in notes)


@pytest.mark.asyncio
async def test_apply_disables_editor_while_running(monkeypatch):
    """ctrl+s sets applying=True and disables the editor until set_placement returns."""
    from textual.containers import Vertical

    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import _EDITOR_ID

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    gate = threading.Event()
    monkeypatch.setattr(fbm, "set_placement", lambda spec, check=None: gate.wait() and _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+s")
        await pilot.pause()
        body = app.screen.query_one("FleetBody")
        assert body.applying is True
        assert body.query_one(_EDITOR_ID, Vertical).disabled is True
        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert body.applying is False


@pytest.mark.asyncio
async def test_apply_ignored_while_applying(monkeypatch):
    """A second ctrl+s while applying is a no-op (single-flight guard)."""
    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    calls: list[object] = []
    gate = threading.Event()

    def _blocking(spec, check=None):  # type: ignore[no-untyped-def]
        calls.append(spec)
        gate.wait()
        return _make_view()

    monkeypatch.setattr(fbm, "set_placement", _blocking)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+s")
        await pilot.pause()
        await pilot.press("ctrl+s")
        await pilot.pause()
        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()

    assert len(calls) == 1


@pytest.mark.asyncio
async def test_go_back_binding(monkeypatch):
    """q routes back to Chat via the guarded switch_view."""
    from lilbee.cli.tui.screens.fleet import FleetScreen
    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        assert isinstance(app.screen, FleetScreen)
        called: list[str] = []
        monkeypatch.setattr(app, "switch_view", lambda v: called.append(v))
        await pilot.press("q")
        await pilot.pause()

    assert called == ["Chat"]


@pytest.mark.asyncio
async def test_load_placement_error_notifies(monkeypatch):
    """An exception from get_placement on load shows a notification."""
    from lilbee.cli.tui.widgets import fleet_body as fbm

    def _boom():
        raise RuntimeError("probe failed")

    monkeypatch.setattr(fbm, "get_placement", _boom)
    notes: list[str] = []

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        body = app.screen.query_one("FleetBody")
        body.notify = lambda msg, **k: notes.append(msg)  # type: ignore[method-assign]
        body._load_worker()
        await app.workers.wait_for_complete()
        await pilot.pause()

    assert any("probe failed" in n for n in notes)


@pytest.mark.asyncio
async def test_remove_device_when_multiple_devices(monkeypatch):
    """Toggling off a GPU when a role owns two GPUs removes it and updates the spec."""
    from lilbee.app.placement import GpuInfo, PlacementView, RolePlacementView
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.roles import WorkerRole

    def _two_device_view():
        return PlacementView(
            gpus=tuple(GpuInfo(i, "CUDA", f"CUDA{i}", "A40", 44 * GIB, 44 * GIB) for i in range(4)),
            roles=(
                RolePlacementView(WorkerRole.EMBED, "org/embed.gguf", (0, 3), None, 1, "llama.cpp"),
                RolePlacementView(WorkerRole.CHAT, "org/chat.gguf", (1,), None, 1, "llama.cpp"),
            ),
            unplaceable=(),
            manual=False,
            spec_json=None,
        )

    monkeypatch.setattr(fbm, "get_placement", _two_device_view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        assert '"embed": {"devices": [0, 3]}' in _generated(app)
        await _toggle_device(pilot, "#dev-embed-3", expect_on=False)
        assert '"embed": {"devices": [0]}' in _generated(app)


@pytest.mark.asyncio
async def test_unrecognized_button_id_is_noop(monkeypatch):
    """A pill press with an unrecognized ID is silently ignored."""
    from unittest.mock import MagicMock

    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        before = _generated(app)
        pill = MagicMock(spec=FleetPill)
        pill.id = "some-other-pill"
        event = FleetPill.Pressed(pill)
        body = app.screen.query_one("FleetBody")
        body.on_fleet_pill_pressed(event)
        await pilot.pause()
        assert _generated(app) == before


@pytest.mark.asyncio
async def test_spec_from_editor_returns_none_with_no_edits(monkeypatch):
    """_spec_from_editor returns None when the edits dict is empty."""
    from lilbee.app.placement import GpuInfo, PlacementView
    from lilbee.cli.tui.widgets import fleet_body as fbm

    def _empty_view():
        return PlacementView(
            gpus=(GpuInfo(0, "CUDA", "CUDA0", "A40", 44 * GIB, 44 * GIB),),
            roles=(),
            unplaceable=(),
            manual=False,
            spec_json=None,
        )

    monkeypatch.setattr(fbm, "get_placement", _empty_view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one("FleetBody")
        assert editor_spec(body) is None


@pytest.mark.asyncio
async def test_preview_raises_placement_error_from_spec(monkeypatch):
    """ctrl+r shows a notification when the draft raises PlacementError."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.roles import WorkerRole

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    notes: list[str] = []

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one("FleetBody")
        monkeypatch.setattr(body, "notify", lambda msg, **k: notes.append(msg))
        await _toggle_device(pilot, "#dev-embed-2")
        body._edits[WorkerRole.EMBED].devices.clear()
        await pilot.press("ctrl+r")
        await pilot.pause()

    assert any("needs at least one GPU" in n or "GPU" in n for n in notes)


@pytest.mark.asyncio
async def test_apply_raises_placement_error_from_spec(monkeypatch):
    """ctrl+s shows a notification when the draft raises PlacementError."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.roles import WorkerRole

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    notes: list[str] = []

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one("FleetBody")
        monkeypatch.setattr(body, "notify", lambda msg, **k: notes.append(msg))
        await _toggle_device(pilot, "#dev-embed-2")
        body._edits[WorkerRole.EMBED].devices.clear()
        await pilot.press("ctrl+s")
        await pilot.pause()

    assert any("needs at least one GPU" in n or "GPU" in n for n in notes)


@pytest.mark.asyncio
async def test_preview_placement_error_notifies_the_bracketed_message(monkeypatch):
    """action_preview's PlacementError notification carries a bracketed message intact."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.fleet.placement_spec import PlacementError

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    notes: list[str] = []

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one("FleetBody")
        monkeypatch.setattr(body, "notify", lambda msg, **_k: notes.append(msg))

        def _boom() -> object:
            raise PlacementError("device [0] has [bold]red[/bold] free")

        monkeypatch.setattr(body, "_draft", _boom)
        await _toggle_device(pilot, "#dev-embed-2")
        await pilot.press("ctrl+r")
        await pilot.pause()

    assert any("device [0] has [bold]red[/bold] free" in n for n in notes)


@pytest.mark.asyncio
async def test_apply_placement_error_notifies_the_bracketed_message(monkeypatch):
    """action_apply's PlacementError notification carries a bracketed message intact."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.fleet.placement_spec import PlacementError

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    notes: list[str] = []

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one("FleetBody")
        monkeypatch.setattr(body, "notify", lambda msg, **_k: notes.append(msg))

        def _boom() -> object:
            raise PlacementError("spec for [role] is invalid")

        monkeypatch.setattr(body, "_draft", _boom)
        await _toggle_device(pilot, "#dev-embed-2")
        await pilot.press("ctrl+s")
        await pilot.pause()

    assert any("spec for [role] is invalid" in n for n in notes)


@pytest.mark.asyncio
async def test_preview_worker_error_notifies_the_bracketed_message(monkeypatch):
    """_preview_worker's exception notification carries a bracketed message intact."""
    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    def _boom(spec):  # type: ignore[no-untyped-def]
        raise RuntimeError("preview failed for org/model[q4].gguf")

    monkeypatch.setattr(fbm, "preview_placement", _boom)
    notes: list[str] = []

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one("FleetBody")
        monkeypatch.setattr(body, "notify", lambda msg, **_k: notes.append(msg))
        await pilot.press("ctrl+r")
        await pilot.pause()
        await pilot.pause()

    assert any("preview failed for org/model[q4].gguf" in n for n in notes)


@pytest.mark.asyncio
async def test_change_placement_error_notifies_the_bracketed_message(monkeypatch):
    """_change_placement's exception notification carries a bracketed message intact."""
    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    def _boom(spec, check=None):  # type: ignore[no-untyped-def]
        raise RuntimeError("apply failed for C:\\models\\[draft].gguf")

    monkeypatch.setattr(fbm, "set_placement", _boom)
    notes: list[str] = []

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one("FleetBody")
        monkeypatch.setattr(body, "notify", lambda msg, **_k: notes.append(msg))
        await pilot.press("ctrl+s")
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()

    assert any("apply failed for C:\\models\\[draft].gguf" in n for n in notes)


@pytest.mark.asyncio
async def test_clear_ignored_while_applying(monkeypatch):
    """ctrl+x is a no-op when apply is in progress (single-flight guard)."""
    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    calls: list[object] = []
    monkeypatch.setattr(fbm, "set_placement", lambda spec, check=None: calls.append(spec))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one("FleetBody")
        body.applying = True
        await pilot.press("ctrl+x")
        await pilot.pause()
        body.applying = False

    assert calls == []


@pytest.mark.asyncio
async def test_clear_worker_error_notifies(monkeypatch):
    """An exception from set_placement(None) in _clear_worker shows a notification."""
    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    def _boom(spec):  # type: ignore[no-untyped-def]
        raise RuntimeError("disk full")

    monkeypatch.setattr(fbm, "set_placement", _boom)
    notes: list[str] = []

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one("FleetBody")
        monkeypatch.setattr(body, "notify", lambda msg, **k: notes.append(msg))
        await pilot.press("ctrl+x")
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()

    assert any("disk full" in n for n in notes)


@pytest.mark.asyncio
async def test_apply_shows_rebuilding_status(monkeypatch):
    """While an apply reloads the fleet the state segment shows 'Rebuilding fleet…'
    instead of a silent, still-'edited' idle screen, and clears once it's ready."""
    from textual.widgets import Static

    from lilbee.cli.tui import messages as tui_msg
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import _STATE_ID

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    gate = threading.Event()
    monkeypatch.setattr(fbm, "set_placement", lambda spec, check=None: gate.wait() and _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _toggle_device(pilot, "#dev-embed-3")  # a dirty draft: state is 'edited'
        state = app.screen.query_one(_STATE_ID, Static)
        assert state.has_class("-edited")
        await pilot.press("ctrl+s")
        await pilot.pause()
        # mid-rebuild: the stale 'edited' label is gone, a rebuilding status shows
        assert state.has_class("-rebuilding")
        assert not state.has_class("-edited")
        assert tui_msg.FLEET_STATE_REBUILDING in str(state.render())
        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert not state.has_class("-rebuilding")


@pytest.mark.asyncio
async def test_reset_shows_rebuilding_then_clears_draft(monkeypatch):
    """Reset-to-auto drops the stale 'edited' draft immediately (rebuilding status),
    then returns to the read-only auto view with a fresh draft."""
    from textual.widgets import Static

    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import _STATE_ID, FleetBody
    from lilbee.providers.roles import WorkerRole

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    gate = threading.Event()
    monkeypatch.setattr(fbm, "set_placement", lambda spec, check=None: gate.wait() and _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _toggle_device(pilot, "#dev-embed-2")  # dirty draft: embed on {0, 2}
        state = app.screen.query_one(_STATE_ID, Static)
        assert state.has_class("-edited")
        await pilot.press("ctrl+x")  # reset to auto
        await pilot.pause()
        assert state.has_class("-rebuilding")
        assert not state.has_class("-edited")
        gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert not state.has_class("-rebuilding")
        assert not state.has_class("-edited")
        # a fresh draft off the live auto view, not the stale {0, 2} edit
        assert app.screen.query_one(FleetBody)._edits[WorkerRole.EMBED].devices == {0}


@pytest.mark.asyncio
async def test_failed_change_restores_live_view(monkeypatch):
    """A failed apply doesn't strand the rejected draft: the view re-renders from the
    live placement and drops the 'edited'/'rebuilding' state."""
    from textual.widgets import Static

    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import _STATE_ID, FleetBody
    from lilbee.providers.fleet.placement_spec import PlacementError
    from lilbee.providers.roles import WorkerRole

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    def _oom(spec, check=None):  # type: ignore[no-untyped-def]
        raise PlacementError("oom")

    monkeypatch.setattr(fbm, "set_placement", _oom)
    notes: list[str] = []

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        monkeypatch.setattr(body, "notify", lambda msg, **k: notes.append(msg))
        await _toggle_device(pilot, "#dev-embed-2")  # dirty draft
        await pilot.press("ctrl+s")
        await app.workers.wait_for_complete()
        await pilot.pause()
        state = app.screen.query_one(_STATE_ID, Static)
        assert not state.has_class("-edited")
        assert not state.has_class("-rebuilding")
        # the rejected draft is discarded; the editor reflects the live placement
        assert body._edits[WorkerRole.EMBED].devices == {0}
    assert any("oom" in n for n in notes)


@pytest.mark.asyncio
async def test_reload_read_error_after_a_failed_change_keeps_the_change_error(monkeypatch):
    """A change that failed is followed by a re-read of the live placement. If that read
    fails too, the change error surfaces and the editor doesn't hang in the applying state."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody

    def _fail(spec, check=None):  # type: ignore[no-untyped-def]
        raise RuntimeError("apply failed")

    monkeypatch.setattr(fbm, "set_placement", _fail)
    reads = {"n": 0}

    def _get():
        reads["n"] += 1
        if reads["n"] == 1:
            return _make_view()  # initial load populates the editor
        raise RuntimeError("probe failed on reload")

    monkeypatch.setattr(fbm, "get_placement", _get)
    notes: list[str] = []

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()  # finish the initial load
        body = app.screen.query_one(FleetBody)
        monkeypatch.setattr(body, "notify", lambda msg, **k: notes.append(msg))
        await pilot.press("ctrl+s")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert body.applying is False
    assert any("apply failed" in n for n in notes)


@pytest.mark.asyncio
async def test_spec_from_editor_errors_on_empty_devices(monkeypatch):
    """_spec_from_editor raises PlacementError when a role is left with no GPUs."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.fleet.placement_spec import PlacementError

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one("FleetBody")
        next(iter(body._edits.values())).devices.clear()
        with pytest.raises(PlacementError, match="at least one GPU"):
            editor_spec(body)


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        (
            "Qwen/Qwen3-235B-A22B-GGUF/Q4_K_M/Qwen3-235B-A22B-Q4_K_M-00001-of-00005.gguf",
            "Qwen3-235B-A22B",
        ),
        ("Qwen/Qwen3-Embedding-8B-GGUF/Qwen3-Embedding-8B-Q8_0.gguf", "Qwen3-Embedding-8B"),
        ("Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf", "Qwen3-4B"),
        ("bartowski/Llama-3.3-70B.gguf", "Llama-3.3-70B"),
        ("bartowski/Llama-3.3-70B.gguf#gguf", "Llama-3.3-70B"),
        ("plain-name-Q6_K.gguf", "plain-name"),
        ("solo-model-Q4_K_M-00001-of-00003.gguf", "solo-model"),
    ],
)
def test_clean_model_name(ref: str, expected: str) -> None:
    from lilbee.cli.tui.widgets.fleet_body import _clean_model_name

    assert _clean_model_name(ref) == expected


def _make_big_view(n: int):  # type: ignore[no-untyped-def]
    """A fleet larger than one page: chat split across all n, embed copied to all."""
    from lilbee.app.placement import GpuInfo, PlacementView, RolePlacementView
    from lilbee.providers.roles import WorkerRole

    return PlacementView(
        gpus=tuple(
            GpuInfo(i, "CUDA", f"CUDA{i}", "NVIDIA A100", 80 * GIB, 80 * GIB) for i in range(n)
        ),
        roles=(
            RolePlacementView(
                WorkerRole.CHAT, "org/chat.gguf", tuple(range(n)), None, 1, "llama.cpp"
            ),
            RolePlacementView(
                WorkerRole.EMBED, "org/embed.gguf", tuple(range(n)), None, n, "llama.cpp"
            ),
        ),
        unplaceable=(),
        manual=True,
        spec_json=None,
    )


def _shown_cards(app, role: str = "chat") -> list[int]:  # type: ignore[no-untyped-def]
    """The card of each toggle of *role* that the editor shows, one entry per toggle."""
    toggles = app.screen.query(".dev-toggle").results(FleetPill)
    prefix = f"dev-{role}-"
    return sorted(int(t.id.removeprefix(prefix)) for t in toggles if t.display and prefix in t.id)


def _shown_headers(app) -> list[str]:  # type: ignore[no-untyped-def]
    """The card numbers that the header row shows."""
    return [str(c.render()) for c in app.screen.query(".gpu-hdr").results(Label) if c.display]


def _page_text(app) -> str:  # type: ignore[no-untyped-def]
    return str(app.screen.query_one(".pg-info", Label).render())


async def _until_page(app, page: int) -> None:  # type: ignore[no-untyped-def]
    """Yield until the press of a pager is handled.

    ``pilot.pause()`` would wait for a pill that a test holds.
    """
    body = app.screen.query_one(FleetBody)
    async with asyncio.timeout(10):
        while body._page != page:
            await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_placement_grid_paginates_large_fleet(monkeypatch):
    """A fleet past one page shows a pager; pg-next/pg-prev move the visible page."""
    monkeypatch.setattr(
        "lilbee.cli.tui.widgets.fleet_body.get_placement", lambda: _make_big_view(10)
    )

    app = FleetTestApp()
    async with app.run_test(size=(160, 44)) as pilot:
        await pilot.pause()
        first_page = [str(i) for i in range(8)]
        assert _shown_cards(app) == _shown_cards(app, "embed") == list(range(8))
        assert _shown_headers(app) == first_page
        assert _page_text(app) == "GPUs 0-7  ·  page 1/2"
        # advance to page 2, which has fewer cards than page 1
        app.screen.query_one("#pg-next", FleetPill).press()
        await pilot.pause()
        assert _shown_cards(app) == _shown_cards(app, "embed") == [8, 9]
        assert _shown_headers(app) == ["8", "9"]
        assert _page_text(app) == "GPUs 8-9  ·  page 2/2"
        # back to page 1
        app.screen.query_one("#pg-prev", FleetPill).press()
        await pilot.pause()
        assert _shown_cards(app) == list(range(8))
        assert _shown_headers(app) == first_page


@pytest.mark.asyncio
async def test_a_page_change_never_shows_the_cards_of_both_pages(monkeypatch):
    """The screen holds one page as soon as the pager press is handled."""
    monkeypatch.setattr(
        "lilbee.cli.tui.widgets.fleet_body.get_placement", lambda: _make_big_view(10)
    )
    release = asyncio.Event()

    app = FleetTestApp()
    async with app.run_test(size=(160, 44)) as pilot:
        await pilot.pause()
        # A card pill that handles nothing until release, so a removal of its row cannot end.
        app.screen.query_one("#dev-chat-0", FleetPill).call_later(release.wait)
        app.screen.query_one("#pg-next", FleetPill).press()
        try:
            await _until_page(app, 1)
            shown = _shown_cards(app), _shown_headers(app)
        finally:
            release.set()
        assert shown == ([8, 9], ["8", "9"])


@pytest.mark.asyncio
async def test_a_plus_pressed_during_a_page_change_is_counted(monkeypatch):
    """The plus that the screen holds right after a page change takes the press."""
    applied = _record_calls(monkeypatch, _make_big_view(10))
    release = asyncio.Event()

    app = FleetTestApp()
    async with app.run_test(size=(170, 50)) as pilot:
        await pilot.pause()
        # The plus handles nothing until release, so a removal of it queues before its press.
        app.screen.query_one("#rep-embed-inc", FleetPill).call_later(release.wait)
        app.screen.query_one("#pg-next", FleetPill).press()
        try:
            await _until_page(app, 1)
            app.screen.query("#rep-embed-inc").first(FleetPill).press()
        finally:
            release.set()
        assert await wait_until(pilot, lambda: _shown_count(app, "embed") == "x11")
        await _press_keys(app, pilot, "ctrl+s")

    assert json.loads(applied[-1])["embed"]["replicas"] == 11


@pytest.mark.asyncio
@pytest.mark.parametrize("turns", range(10))
async def test_the_count_shown_after_a_page_change_is_the_applied_one(monkeypatch, turns):
    """A plus any number of loop turns after a page change shows the count that Apply sends."""
    applied = _record_calls(monkeypatch, _make_big_view(10))

    app = FleetTestApp()
    async with app.run_test(size=(170, 50)) as pilot:
        await pilot.pause()
        app.screen.query_one("#pg-next", FleetPill).press()
        for _ in range(turns):
            await asyncio.sleep(0)
        app.screen.query("#rep-embed-inc").first(FleetPill).press()
        await pilot.pause()
        shown = _shown_count(app, "embed")
        await _press_keys(app, pilot, "ctrl+s")

    assert shown == "x11"
    assert applied[-1] is not None
    assert json.loads(applied[-1])["embed"]["replicas"] == 11


@pytest.mark.asyncio
async def test_a_page_change_by_key_keeps_the_focus(monkeypatch):
    monkeypatch.setattr(
        "lilbee.cli.tui.widgets.fleet_body.get_placement", lambda: _make_big_view(10)
    )

    app = FleetTestApp()
    async with app.run_test(size=(160, 44)) as pilot:
        await pilot.pause()
        pager = app.screen.query_one("#pg-next", FleetPill)
        await press_widget(pilot, pager)
        await pilot.pause()
        assert _shown_cards(app) == [8, 9]
        assert app.focused is pager


@pytest.mark.asyncio
async def test_a_preview_from_a_card_of_the_second_page_focuses_apply(monkeypatch):
    """The preview goes back to the first page, which hides the card that had the focus."""
    _record_calls(monkeypatch, _make_big_view(10))

    app = FleetTestApp()
    async with app.run_test(size=(160, 44)) as pilot:
        await pilot.pause()
        app.screen.query_one("#pg-next", FleetPill).press()
        await pilot.pause()
        app.screen.set_focus(app.screen.query_one("#dev-chat-8", FleetPill))
        await _press_keys(app, pilot, "ctrl+r")
        assert _shown_cards(app) == list(range(8))
        apply = app.screen.query_one("#cmd-apply", FleetPill)
        assert await wait_until(pilot, lambda: app.focused is apply)


@pytest.mark.asyncio
async def test_a_card_pressed_on_the_page_that_is_leaving_is_kept(monkeypatch):
    """A press queued behind a page change still acts on the card it was made on."""
    monkeypatch.setattr(
        "lilbee.cli.tui.widgets.fleet_body.get_placement", lambda: _make_big_view(10)
    )

    app = FleetTestApp()
    async with app.run_test(size=(160, 44)) as pilot:
        await pilot.pause()
        card = app.screen.query_one("#dev-chat-0", FleetPill)
        app.screen.query_one("#pg-next", FleetPill).press()
        card.press()
        await pilot.pause()
        assert _shown_cards(app) == [8, 9]
        app.screen.query_one("#pg-prev", FleetPill).press()
        await pilot.pause()
        assert not app.screen.query_one("#dev-chat-0", FleetPill).has_class("on")


def _make_view_rerank():  # type: ignore[no-untyped-def]
    """A view with rerank enabled (a single pinned instance on one card)."""
    from lilbee.app.placement import GpuInfo, PlacementView, RolePlacementView
    from lilbee.providers.roles import WorkerRole

    return PlacementView(
        gpus=tuple(
            GpuInfo(i, "CUDA", f"CUDA{i}", "NVIDIA A40", 44 * GIB, 44 * GIB) for i in range(4)
        ),
        roles=(
            RolePlacementView(WorkerRole.CHAT, "org/chat.gguf", (0, 1), None, 1, "llama.cpp"),
            RolePlacementView(WorkerRole.EMBED, "org/embed.gguf", (0,), None, 1, "llama.cpp"),
            RolePlacementView(WorkerRole.RERANK, "org/rerank.gguf", (0,), None, 1, "llama.cpp"),
        ),
        unplaceable=(),
        manual=True,
        spec_json=None,
    )


@pytest.mark.asyncio
async def test_rerank_is_single_select(monkeypatch):
    """rerank is a single pinned instance: picking another card moves it, never adds."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import WorkerRole

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view_rerank())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        assert body._edits[WorkerRole.RERANK].devices == {0}
        # single-instance roles carry the 'single' kind and a 'one card' tag
        assert app.screen.query_one("#dev-rerank-0", FleetPill).has_class("single")
        assert any("one card" in str(lbl.render()) for lbl in app.screen.query(".role-tag"))
        # picking GPU 2 MOVES rerank there; it must not become {0, 2}
        app.screen.query_one("#dev-rerank-2", FleetPill).press()
        for _ in range(100):
            await pilot.pause()
            if body._edits[WorkerRole.RERANK].devices == {2}:
                break
        assert body._edits[WorkerRole.RERANK].devices == {2}
        assert app.screen.query_one("#dev-rerank-2", FleetPill).has_class("on")
        assert not app.screen.query_one("#dev-rerank-0", FleetPill).has_class("on")


def _view_naming(spec_json: str, roles):  # type: ignore[no-untyped-def]
    """A four-card manual view whose saved spec is *spec_json*, with *roles* as the plan."""
    from lilbee.app.placement import GpuInfo, PlacementView

    return PlacementView(
        gpus=tuple(
            GpuInfo(i, "CUDA", f"CUDA{i}", "NVIDIA A40", 44 * GIB, 44 * GIB) for i in range(4)
        ),
        roles=roles,
        unplaceable=(),
        manual=True,
        spec_json=spec_json,
    )


async def _press_until(pilot, selector: str, predicate) -> None:  # type: ignore[no-untyped-def]
    """Press a pill and wait on the state the press must produce."""
    from tests._async_wait import wait_until

    pilot.app.screen.query_one(selector, FleetPill).press()
    assert await wait_until(pilot, predicate)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 30), (140, 44)])
async def test_the_cpu_and_auto_choices_render_on_every_role_row(monkeypatch, size):
    """Row tui_cpu_choice_rendered: each role row offers cpu and auto, with no raw value."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    app = FleetTestApp()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        rows = [str(row.render()) for row in body.query(".dev-toggle")]
        assert rows.count(" cpu ") == 2
        assert rows.count(" auto ") == 2
        assert not [text for text in rows if "None" in text or "RoleTarget" in text]
        assert _generated(app) == '{"chat": {"devices": [1]}, "embed": {"devices": [0]}}'


@pytest.mark.asyncio
async def test_the_cpu_choice_takes_a_role_off_its_cards_and_keeps_the_others(monkeypatch):
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        await _press_until(
            pilot, "#tgt-embed-cpu", lambda: body.query_one("#tgt-embed-cpu").has_class("on")
        )
        assert _generated(app) == '{"chat": {"devices": [1]}, "embed": {"target": "cpu"}}'
        await _press_until(
            pilot, "#tgt-embed-auto", lambda: body.query_one("#tgt-embed-auto").has_class("on")
        )
        assert not body.query_one("#tgt-embed-cpu").has_class("on")
        assert _generated(app) == '{"chat": {"devices": [1]}, "embed": {"target": "auto"}}'
        await _press_until(
            pilot, "#dev-embed-2", lambda: body.query_one("#dev-embed-2").has_class("on")
        )
        assert not body.query_one("#tgt-embed-auto").has_class("on")
        assert _generated(app) == '{"chat": {"devices": [1]}, "embed": {"devices": [2]}}'


@pytest.mark.asyncio
async def test_pressing_a_chosen_target_again_leaves_the_role_with_no_card(monkeypatch):
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        await _press_until(
            pilot, "#tgt-chat-cpu", lambda: body.query_one("#tgt-chat-cpu").has_class("on")
        )
        await _press_until(
            pilot, "#tgt-chat-cpu", lambda: not body.query_one("#tgt-chat-cpu").has_class("on")
        )
        assert _generated(app) == "chat needs at least one GPU"


@pytest.mark.asyncio
async def test_an_unedited_apply_keeps_the_target_the_spec_names(monkeypatch):
    """The editor rebuilds the spec it loaded: a cpu role, an auto role and a named gpu stay."""
    from lilbee.app.placement import RolePlacementView
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.roles import RoleTarget, WorkerRole

    spec = (
        '{"chat": {"devices": [1], "target": "gpu"}, "embed": {"target": "cpu"}, '
        '"vision": {"target": "auto"}}'
    )
    view = _view_naming(
        spec,
        (
            RolePlacementView(WorkerRole.CHAT, "c.gguf", (1,), None, 1, "llama.cpp"),
            RolePlacementView(
                WorkerRole.EMBED, "e.gguf", (), None, 1, "llama.cpp", target=RoleTarget.CPU
            ),
            RolePlacementView(WorkerRole.VISION, "v.gguf", (2,), None, 1, "llama.cpp"),
        ),
    )
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        assert _generated(app) == (
            '{"chat": {"devices": [1], "target": "gpu"}, "embed": {"target": "cpu"}, '
            '"vision": {"target": "auto"}}'
        )


@pytest.mark.asyncio
async def test_one_card_still_offers_the_cpu_choice(monkeypatch):
    from lilbee.app.placement import GpuInfo, PlacementView, RolePlacementView
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import WorkerRole

    view = PlacementView(
        gpus=(GpuInfo(0, "CUDA", "CUDA0", "NVIDIA A40", 44 * GIB, 44 * GIB),),
        roles=(RolePlacementView(WorkerRole.EMBED, "e.gguf", (0,), None, 1, "llama.cpp"),),
        unplaceable=(),
        manual=False,
        spec_json=None,
    )
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    app = FleetTestApp()
    async with app.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        await _press_until(
            pilot, "#tgt-embed-cpu", lambda: body.query_one("#tgt-embed-cpu").has_class("on")
        )
        assert _generated(app) == '{"embed": {"target": "cpu"}}'


_LOST_CARD = (
    "chat is pinned to device 1, but this machine lists only device 0. "
    "Set the chat devices to a card that exists, or set its target to cpu."
)
_LOST_CARD_SPEC = (
    '{"chat": {"devices": [1], "target": "gpu"}, "embed": {"target": "cpu"}, '
    '"vision": {"devices": [0], "target": "gpu"}}'
)


def _one_card_view(roles, **kwargs):  # type: ignore[no-untyped-def]
    from lilbee.app.placement import GpuInfo, PlacementView

    return PlacementView(
        gpus=(GpuInfo(0, "CUDA", "CUDA0", "NVIDIA A40", 24 * GIB, 24 * GIB),),
        roles=roles,
        unplaceable=(),
        **kwargs,
    )


def _refused_view():  # type: ignore[no-untyped-def]
    """What the service returns for a spec that names a card the machine lost."""
    from lilbee.app.placement import RolePlacementView
    from lilbee.providers.roles import RoleTarget, WorkerRole

    return _one_card_view(
        (
            RolePlacementView(
                WorkerRole.EMBED, "e.gguf", (), None, 1, "llama.cpp", target=RoleTarget.CPU
            ),
            RolePlacementView(WorkerRole.VISION, "v.gguf", (0,), None, 1, "llama.cpp"),
        ),
        manual=False,
        spec_json=None,
        rejected_spec_json=_LOST_CARD_SPEC,
        refusal=_LOST_CARD,
    )


@pytest.mark.asyncio
async def test_choosing_cpu_on_a_swap_plan_leaves_the_other_roles_to_the_planner(monkeypatch):
    """Pinning chat and vision to the one card drops their swap group, so the spec is refused."""
    from lilbee.app.placement import RolePlacementView
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import WorkerRole

    view = _one_card_view(
        tuple(
            RolePlacementView(role, f"{role.value}.gguf", (0,), None, 1, "llama.cpp")
            for role in (WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.VISION)
        ),
        manual=False,
        spec_json=None,
        swap_classes=(frozenset({WorkerRole.CHAT}), frozenset({WorkerRole.VISION})),
    )
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        await _press_until(
            pilot, "#tgt-embed-cpu", lambda: body.query_one("#tgt-embed-cpu").has_class("on")
        )
        assert _generated(app) == (
            '{"chat": {"target": "auto"}, "embed": {"target": "cpu"}, "vision": {"target": "auto"}}'
        )
        assert body.query_one("#dev-chat-0").has_class("on")


@pytest.mark.asyncio
async def test_a_card_pressed_on_a_planned_role_pins_that_role(monkeypatch):
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.roles import WorkerRole

    view = _make_view(swap_classes=(frozenset({WorkerRole.CHAT, WorkerRole.EMBED}),))
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        assert _generated(app) == '{"chat": {"target": "auto"}, "embed": {"target": "auto"}}'
        await _toggle_device(pilot, "#dev-chat-2")
        assert _generated(app) == '{"chat": {"devices": [1, 2]}, "embed": {"target": "auto"}}'
        await _step_until_generated(
            pilot,
            "#rep-embed-inc",
            app,
            lambda text: '"embed": {"devices": [0], "replicas": 2}' in text,
        )


@pytest.mark.asyncio
async def test_a_refused_spec_keeps_every_role_the_user_chose(monkeypatch):
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import WorkerRole

    monkeypatch.setattr(fbm, "get_placement", _refused_view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        assert body.query_one("#tgt-embed-cpu").has_class("on")
        assert list(body._edits) == [WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.VISION]
        assert _generated(app) == _LOST_CARD_SPEC


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(60, 24), (140, 44)])
async def test_a_refused_spec_shows_the_service_reason_and_not_the_ignored_text(monkeypatch, size):
    from textual.widgets import Static

    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody

    monkeypatch.setattr(fbm, "get_placement", _refused_view)
    app = FleetTestApp()
    notes: list[str] = []
    async with app.run_test(size=size) as pilot:
        body = app.screen.query_one(FleetBody)
        body.notify = lambda msg, **k: notes.append(msg)  # type: ignore[method-assign]
        body._load_worker()
        await app.workers.wait_for_complete()
        await pilot.pause()
        line = body.query_one("#placement-skipped", Static)
        assert line.display
        assert str(line.render()) == f"{_LOST_CARD}\n{in_app(CLEAR_INSTRUCTION)}"
    assert not [note for note in notes if "being ignored" in note]


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(60, 24), (140, 44)])
async def test_a_hidden_gpu_shows_the_line_that_says_how_to_use_it(monkeypatch, size):
    from dataclasses import replace

    from textual.widgets import Static

    from lilbee.app.placement import RolePlacementView
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.roles import WorkerRole

    note = "Intel GPU not used: lilbee runs the engine on the NVIDIA GPU."
    view = replace(
        _one_card_view(
            (RolePlacementView(WorkerRole.CHAT, "c.gguf", (0,), None, 1, "llama.cpp"),),
            manual=False,
            spec_json=None,
        ),
        hidden_gpus=("Intel",),
        hidden_note=note,
    )
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    app = FleetTestApp()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        line = app.screen.query_one("#placement-skipped", Static)
        assert line.display
        assert str(line.render()) == note


@pytest.mark.asyncio
async def test_a_refused_spec_applies_unedited_and_applies_a_correction(monkeypatch):
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import RoleTarget, WorkerRole

    monkeypatch.setattr(fbm, "get_placement", _refused_view)
    calls: list[object] = []
    monkeypatch.setattr(
        fbm, "set_placement", lambda spec, check=None: calls.append(spec) or _refused_view()
    )
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        await _press_until(
            pilot, "#tgt-chat-cpu", lambda: body.query_one("#tgt-chat-cpu").has_class("on")
        )
        body.action_apply()
        await app.workers.wait_for_complete()
        await pilot.pause()
    assert len(calls) == 1
    roles = calls[0].roles
    assert roles[WorkerRole.CHAT].target is RoleTarget.CPU
    assert roles[WorkerRole.EMBED].target is RoleTarget.CPU
    assert roles[WorkerRole.VISION].devices == (0,)


@pytest.mark.asyncio
async def test_a_card_pressed_on_a_role_drops_the_card_the_machine_lost(monkeypatch):
    from lilbee.cli.tui.widgets import fleet_body as fbm

    monkeypatch.setattr(fbm, "get_placement", _refused_view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _toggle_device(pilot, "#dev-chat-0")
        assert '"chat": {"devices": [0], "target": "gpu"}' in _generated(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 40), (60, 30)])
async def test_the_screen_shows_the_saved_placement_and_each_missing_engine(
    monkeypatch, tmp_path, size
):
    """With no engine installed, the real read feeds the screen: no patched placement."""
    from textual.widgets import Static

    from lilbee.app import placement as app_placement
    from lilbee.cli.tui import messages as msg
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel
    from lilbee.core.config import cfg
    from tests._async_wait import wait_until

    monkeypatch.setattr(cfg, "data_root", tmp_path)
    settings.update_values(tmp_path, {"placement": '{"chat": {"devices": [0]}}'})
    monkeypatch.setattr("lilbee.app.engine_choice.installed_engines", dict)
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    # The stats tick would also settle the panel after a second; stop it so that
    # only the repaint on an empty device list can show the text.
    monkeypatch.setattr(GpuFleetPanel, "_request_stats", lambda self: None)

    app = FleetTestApp()
    async with app.run_test(size=size) as pilot:
        panel = app.screen.query_one("#gpu-fleet-panel", Static)
        assert await wait_until(pilot, lambda: msg.FLEET_NO_GPUS in str(panel.render()))
        assert msg.FLEET_GPU_PROBING not in str(panel.render())
        skipped = app.screen.query_one("#placement-skipped", Static)
        await wait_until(pilot, lambda: skipped.display is True)
        notes = str(skipped.render())
        assert "No installed engine loads" in notes
        assert notes.startswith("chat:")
        assert app_placement.SAVED_PLACEMENT_WAITS_FOR_ENGINE in notes
        state = str(app.screen.query_one("#placement-state", Static).render())
        assert state == msg.FLEET_STATE_AUTO


def _no_engine_saved_view():  # type: ignore[no-untyped-def]
    """What the service returns when a saved spec exists and no installed engine can run it."""
    from lilbee.app.placement import PlacementRefusal, PlacementView

    return PlacementView(
        gpus=(),
        roles=(),
        unplaceable=(),
        manual=False,
        spec_json=None,
        rejected_spec_json=_LOST_CARD_SPEC,
        # A sentence the screen has never seen: it reads the kind, not the words.
        refusal="Install an engine and this placement applies.",
        refusal_kind=PlacementRefusal.WAITING_FOR_ENGINE,
    )


def _no_model_saved_view():  # type: ignore[no-untyped-def]
    """What the service returns when a saved spec exists and no model is installed for it."""
    from lilbee.app.placement import (
        SAVED_PLACEMENT_WAITS_FOR_A_MODEL,
        PlacementRefusal,
        PlacementView,
    )

    return PlacementView(
        gpus=(),
        roles=(),
        unplaceable=(),
        manual=False,
        spec_json=None,
        rejected_spec_json=_LOST_CARD_SPEC,
        refusal=SAVED_PLACEMENT_WAITS_FOR_A_MODEL,
        refusal_kind=PlacementRefusal.WAITING_FOR_MODEL,
    )


@pytest.mark.asyncio
async def test_a_saved_spec_with_no_model_keeps_the_saved_rows(monkeypatch):
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import WorkerRole
    from tests._async_wait import wait_until

    monkeypatch.setattr(fbm, "get_placement", _no_model_saved_view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        body = app.screen.query_one(FleetBody)
        assert await wait_until(pilot, lambda: WorkerRole.CHAT in body._edits)


@pytest.mark.asyncio
async def test_a_saved_spec_with_no_engine_adds_no_editor_row(monkeypatch):
    from textual.css.query import NoMatches
    from textual.widgets import Static

    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from tests._async_wait import wait_until

    monkeypatch.setattr(fbm, "get_placement", _no_engine_saved_view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        body = app.screen.query_one(FleetBody)
        skipped = app.screen.query_one("#placement-skipped", Static)
        assert await wait_until(pilot, lambda: skipped.display is True)
        assert body._edits == {}
        for selector in ("#tgt-chat-cpu", "#tgt-chat-auto"):
            with pytest.raises(NoMatches):
                body.query_one(selector)


@pytest.mark.asyncio
async def test_a_refused_spec_with_an_engine_keeps_a_row_for_a_role_the_plan_lacks(monkeypatch):
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import RoleTarget, WorkerRole
    from tests._async_wait import wait_for_widget

    monkeypatch.setattr(fbm, "get_placement", _refused_view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        body = app.screen.query_one(FleetBody)
        await wait_for_widget(pilot, app, "#tgt-chat-cpu")
        chat = body._edits[WorkerRole.CHAT]
        assert chat.model == ""
        assert chat.target == RoleTarget.GPU
        assert chat.devices == {1}
        assert body.query_one("#tgt-chat-auto")


def _refused_nothing_placed_view():  # type: ignore[no-untyped-def]
    """What the service returns on a CPU host with an engine: the refused spec places no role."""
    from lilbee.app.placement import PlacementView, SkippedRole
    from lilbee.providers.roles import EngineBackend, WorkerRole

    return PlacementView(
        gpus=(),
        roles=(),
        unplaceable=(),
        manual=False,
        spec_json=None,
        rejected_spec_json=_LOST_CARD_SPEC,
        refusal=(
            "chat is pinned to device 1, but this machine lists no devices. "
            "Set the chat devices to a card that exists, or set its target to cpu."
        ),
        skipped_not_installed=(SkippedRole(WorkerRole.EMBED, "e.gguf"),),
        engine_backend=EngineBackend.CPU,
    )


@pytest.mark.asyncio
async def test_a_refused_spec_with_an_engine_and_nothing_placed_keeps_the_saved_rows(monkeypatch):
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import RoleTarget, WorkerRole
    from tests._async_wait import wait_for_widget

    monkeypatch.setattr(fbm, "get_placement", _refused_nothing_placed_view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        body = app.screen.query_one(FleetBody)
        await wait_for_widget(pilot, app, "#tgt-chat-cpu")
        assert set(body._edits) == {WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.VISION}
        chat = body._edits[WorkerRole.CHAT]
        assert chat.target == RoleTarget.GPU
        assert chat.devices == {1}
        assert body._edits[WorkerRole.EMBED].target == RoleTarget.CPU
        assert body.query_one("#tgt-chat-auto")


def _editor_row_view(spec_json, rejected_spec_json):  # type: ignore[no-untyped-def]
    """A view whose chat row runs a split model, with the saved spec in the named field."""
    from lilbee.app.placement import GpuInfo, PlacementView, RolePlacementView
    from lilbee.providers.roles import WorkerRole

    return PlacementView(
        gpus=tuple(
            GpuInfo(i, "CUDA", f"CUDA{i}", "NVIDIA A40", 44 * GIB, 44 * GIB) for i in range(3)
        ),
        roles=(
            RolePlacementView(WorkerRole.CHAT, "org/chat.gguf", (1, 2), (3, 1), 1, "llama.cpp"),
        ),
        unplaceable=(),
        manual=spec_json is not None,
        spec_json=spec_json,
        rejected_spec_json=rejected_spec_json,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("spec_json", "rejected_spec_json", "split"),
    [
        pytest.param(None, None, (3, 1), id="no-saved-spec"),
        pytest.param('{"chat": {"devices": [1, 2]}}', None, (3, 1), id="saved-spec-names-the-role"),
        pytest.param(None, '{"chat": {"devices": [1, 2]}}', None, id="refused-spec-names-the-role"),
    ],
)
async def test_an_editor_row_keeps_the_model_the_plan_runs(
    monkeypatch, spec_json, rejected_spec_json, split
):
    """Each branch that builds a row hands on the plan's model, and the plan's split unless a
    refused spec names the role."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import WorkerRole
    from tests._async_wait import wait_until

    view = _editor_row_view(spec_json, rejected_spec_json)
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        body = app.screen.query_one(FleetBody)
        assert await wait_until(pilot, lambda: WorkerRole.CHAT in body._edits)
        row = body._edits[WorkerRole.CHAT]
        assert row.model == "org/chat.gguf"
        assert row.tensor_split == split


@pytest.mark.asyncio
async def test_a_clear_the_planner_cannot_read_names_the_models_still_running(monkeypatch):
    """A clear that cannot read the plan shows the view it returned, not a fresh read that fails."""
    from textual.widgets import Static

    from lilbee.app.placement import PlacementView, SkippedNoEngine
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.roles import WorkerRole
    from tests._async_wait import wait_until

    notice = (
        "The chat model org/chat.gguf is still running: the placement could not be read, "
        "so the clear is saved but not applied. Restart lilbee to apply it."
    )
    returned = PlacementView(
        gpus=(),
        roles=(),
        unplaceable=(),
        manual=False,
        spec_json=None,
        skipped_no_engine=(SkippedNoEngine(WorkerRole.CHAT, "org/chat.gguf", notice),),
    )
    reads = iter([_make_view()])

    def _read():  # type: ignore[no-untyped-def]
        try:
            return next(reads)
        except StopIteration:
            raise RuntimeError("the plan cannot be read") from None

    monkeypatch.setattr(fbm, "get_placement", _read)
    monkeypatch.setattr(fbm, "set_placement", lambda spec, check=None: returned)
    monkeypatch.setattr(fbm, "wait_chat_ready", lambda: None)
    notes: list[str] = []

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        monkeypatch.setattr(
            app.screen.query_one("FleetBody"), "notify", lambda msg, **_k: notes.append(msg)
        )
        await pilot.press("ctrl+x")
        line = app.screen.query_one("#placement-skipped", Static)
        assert await wait_until(pilot, lambda: line.display)
        assert notice in str(line.render())

    assert notes == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "unanswered", "expected"),
    [
        ("cpu", None, "Engine backend: cpu"),
        ("unknown", "llama.cpp", "The device probe of llama.cpp did not answer"),
    ],
)
async def test_the_fleet_names_the_engine_backend(monkeypatch, backend, unanswered, expected):
    """A CPU host and a probe that never answered no longer draw the same empty table."""
    from dataclasses import replace

    from textual.widgets import Static

    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.fleet.engines.base import EngineName
    from lilbee.providers.roles import EngineBackend

    view = replace(
        _make_view(),
        gpus=(),
        engine_backend=EngineBackend(backend),
        unanswered_engine=None if unanswered is None else EngineName(unanswered),
    )
    monkeypatch.setattr(fbm, "get_placement", lambda: view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        line = app.screen.query_one("#placement-backend", Static)
        assert expected in str(line.render())
        assert len(app.screen.query(".single-gpu-note")) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("previewed", [False, True], ids=["saved", "previewed"])
async def test_a_refused_spec_offers_the_clear_hint_only_when_it_is_saved(monkeypatch, previewed):
    from dataclasses import replace

    from textual.widgets import Static

    from lilbee.app.placement import PREVIEW_PLACES_NO_ROLE, PlacementRefusal
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from tests._async_wait import wait_until

    view = replace(
        _make_view(rejected_spec_json="{}"),
        refusal=PREVIEW_PLACES_NO_ROLE,
        refusal_kind=PlacementRefusal.REFUSED,
        previewed=previewed,
    )
    monkeypatch.setattr(fbm, "get_placement", lambda: view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        skipped = app.screen.query_one("#placement-skipped", Static)
        assert await wait_until(pilot, lambda: PREVIEW_PLACES_NO_ROLE in str(skipped.render()))
        assert (in_app(CLEAR_INSTRUCTION) in str(skipped.render())) is (not previewed)


def _cpu_host_view(engine: str, runs_on: str):  # type: ignore[no-untyped-def]
    """The automatic plan of a computer with no GPU."""
    from lilbee.app.placement import PlacementView, RolePlacementView
    from lilbee.providers.roles import RunsOn, WorkerRole

    rows = tuple(
        RolePlacementView(role, model, (), None, 1, engine, runs_on=RunsOn(runs_on))
        for role, model in (
            (WorkerRole.CHAT, "org/chat.gguf"),
            (WorkerRole.EMBED, "org/embed.gguf"),
        )
    )
    return PlacementView(gpus=(), roles=rows, unplaceable=(), manual=False, spec_json=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("runs_on", ["own_gpu", "shared_pool", "cpu", "npu"])
@pytest.mark.parametrize(
    ("key", "call"), [("ctrl+r", "preview_placement"), ("ctrl+s", "set_placement")]
)
async def test_a_plan_that_nobody_changed_sends_no_spec(monkeypatch, runs_on, key, call):
    from lilbee.cli.tui.widgets import fleet_body as fbm

    view = _cpu_host_view("llama.cpp", runs_on)
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    monkeypatch.setattr(fbm, "wait_chat_ready", lambda: None)
    calls: list[object] = []
    monkeypatch.setattr(fbm, call, lambda spec, check=None: calls.append(spec) or view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await pilot.press(key)
        await app.workers.wait_for_complete()

    assert calls == [None]


@pytest.mark.asyncio
async def test_a_choice_on_one_cpu_row_leaves_the_other_to_the_planner(monkeypatch):
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody

    view = _cpu_host_view("ovms", "cpu")
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        await _press_until(
            pilot, "#tgt-embed-cpu", lambda: body.query_one("#tgt-embed-cpu").has_class("on")
        )
        assert _generated(app) == '{"chat": {"target": "auto"}, "embed": {"target": "cpu"}}'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "call", "saved"),
    [
        ("ctrl+r", "preview_placement", None),
        ("ctrl+s", "set_placement", '{"chat": {"target": "auto"}, "embed": {"target": "cpu"}}'),
    ],
    ids=["preview", "apply"],
)
async def test_the_cpu_choice_on_a_host_with_no_gpu_is_sent(monkeypatch, key, call, saved):
    from lilbee.app import placement as app_placement
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.core import settings
    from lilbee.core.config import cfg
    from lilbee.providers.fleet.planning import ResolvedPlacement

    view = _cpu_host_view("llama.cpp", "cpu")
    nothing = ResolvedPlacement(devices=(), instances=(), unplaceable_roles=(), model_refs={})
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda *_a, **_kw: nothing)
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    monkeypatch.setattr(app_placement, "clear_read_device_cache", lambda: None)
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    monkeypatch.setattr(fbm, "wait_chat_ready", lambda: None)
    sent: list[str] = []
    real = {
        "preview_placement": app_placement.preview_placement,
        "set_placement": app_placement.set_placement,
    }[call]
    monkeypatch.setattr(
        fbm, call, lambda spec, *check: sent.append(spec.to_json()) or real(spec, *check)
    )

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        await _press_until(
            pilot, "#tgt-embed-cpu", lambda: body.query_one("#tgt-embed-cpu").has_class("on")
        )
        await pilot.press(key)
        await app.workers.wait_for_complete()

    assert sent == ['{"chat": {"target": "auto"}, "embed": {"target": "cpu"}}']
    assert settings.load(cfg.data_root).get("placement") == saved


async def _turn_cpu_on_and_off(pilot, body) -> None:  # type: ignore[no-untyped-def]
    await _press_until(
        pilot, "#tgt-embed-cpu", lambda: body.query_one("#tgt-embed-cpu").has_class("on")
    )
    await _press_until(
        pilot, "#tgt-embed-cpu", lambda: not body.query_one("#tgt-embed-cpu").has_class("on")
    )


async def _step_down_at_one(pilot, body) -> None:  # type: ignore[no-untyped-def]
    from textual.widgets import Static

    state = pilot.app.screen.query_one("#placement-state", Static)
    await _press_until(pilot, "#rep-embed-dec", lambda: "edited" in str(state.render()))


async def _step_up_and_down(pilot, body) -> None:  # type: ignore[no-untyped-def]
    for pill, count in (("#rep-embed-inc", "x2"), ("#rep-embed-dec", "x1")):
        await _press_until(
            pilot,
            pill,
            lambda count=count: str(body.query_one("#repn-embed").render()) == count,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "undo",
    [_turn_cpu_on_and_off, _step_down_at_one, _step_up_and_down],
    ids=["cpu on then off", "minus at one", "plus then minus"],
)
@pytest.mark.parametrize("runs_on", ["own_gpu", "shared_pool", "cpu", "npu"])
@pytest.mark.parametrize(
    ("key", "call"), [("ctrl+r", "preview_placement"), ("ctrl+s", "set_placement")]
)
async def test_an_undone_choice_on_a_row_with_no_card_goes_back_to_the_planner(
    monkeypatch, undo, runs_on, key, call
):
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody

    view = _cpu_host_view("llama.cpp", runs_on)
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    monkeypatch.setattr(fbm, "wait_chat_ready", lambda: None)
    calls: list[object] = []
    monkeypatch.setattr(fbm, call, lambda spec, check=None: calls.append(spec) or view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await undo(pilot, app.screen.query_one(FleetBody))
        await pilot.press(key)
        await app.workers.wait_for_complete()

    assert calls == [None]


@pytest.mark.asyncio
async def test_replicas_left_over_from_the_cpu_choice_step_down_on_a_row_with_no_card(monkeypatch):
    from dataclasses import replace

    from lilbee.app.placement import RolePlacementView
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.providers.roles import RunsOn, WorkerRole

    vision = RolePlacementView(
        WorkerRole.VISION, "org/vision.gguf", (), None, 1, "llama.cpp", runs_on=RunsOn.CPU
    )
    view = replace(_cpu_host_view("llama.cpp", "cpu"), roles=(vision,))
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    monkeypatch.setattr(fbm, "wait_chat_ready", lambda: None)
    calls: list[object] = []
    monkeypatch.setattr(fbm, "set_placement", lambda spec, check=None: calls.append(spec) or view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)

        def count() -> str:
            return str(body.query_one("#repn-vision").render())

        def cpu_on() -> bool:
            return body.query_one("#tgt-vision-cpu").has_class("on")

        await _press_until(pilot, "#tgt-vision-cpu", cpu_on)
        await _press_until(pilot, "#rep-vision-inc", lambda: count() == "x2")
        await _press_until(pilot, "#tgt-vision-cpu", lambda: not cpu_on())
        await _press_until(pilot, "#rep-vision-dec", lambda: count() == "x1")
        await pilot.press("ctrl+s")
        await app.workers.wait_for_complete()

    assert calls == [None]


@pytest.mark.asyncio
async def test_a_saved_cpu_choice_turned_off_goes_back_to_the_planner(monkeypatch):
    from dataclasses import replace

    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody

    view = replace(
        _cpu_host_view("llama.cpp", "cpu"), manual=True, spec_json='{"embed": {"target": "cpu"}}'
    )
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    monkeypatch.setattr(fbm, "wait_chat_ready", lambda: None)
    calls: list[object] = []
    monkeypatch.setattr(fbm, "set_placement", lambda spec, check=None: calls.append(spec) or view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        assert body.query_one("#tgt-embed-cpu").has_class("on")
        await _press_until(
            pilot, "#tgt-embed-cpu", lambda: not body.query_one("#tgt-embed-cpu").has_class("on")
        )
        await pilot.press("ctrl+s")
        await app.workers.wait_for_complete()

    assert calls == [None]


@pytest.mark.asyncio
async def test_a_card_picked_on_a_row_with_no_card_stays_after_minus_at_one(monkeypatch):
    from dataclasses import replace

    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody

    view = replace(_cpu_host_view("llama.cpp", "cpu"), gpus=_make_view().gpus)
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    monkeypatch.setattr(fbm, "wait_chat_ready", lambda: None)
    calls: list[object] = []
    monkeypatch.setattr(fbm, "set_placement", lambda spec, check=None: calls.append(spec) or view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        await _press_until(
            pilot, "#dev-embed-2", lambda: body.query_one("#dev-embed-2").has_class("on")
        )
        app.screen.query_one("#rep-embed-dec", FleetPill).press()
        await pilot.pause()
        await pilot.press("ctrl+s")
        await app.workers.wait_for_complete()

    assert [str(spec) for spec in calls] == [
        '{"chat": {"target": "auto"}, "embed": {"devices": [2]}}'
    ]


@pytest.mark.asyncio
async def test_plus_on_a_row_with_no_card_does_not_send_the_automatic_plan(monkeypatch):
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from tests._async_wait import wait_until

    view = _cpu_host_view("llama.cpp", "cpu")
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    monkeypatch.setattr(fbm, "wait_chat_ready", lambda: None)
    calls: list[object] = []
    monkeypatch.setattr(fbm, "set_placement", lambda spec, check=None: calls.append(spec) or view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        await _press_until(
            pilot, "#rep-embed-inc", lambda: str(body.query_one("#repn-embed").render()) == "x2"
        )
        await pilot.press("ctrl+s")
        await app.workers.wait_for_complete()

        def refused() -> bool:
            return any(
                (n.message, n.severity) == (_AUTO_ROW_EMBED, "error") for n in app._notifications
            )

        assert await wait_until(pilot, lambda: bool(calls) or refused())

    assert calls == []


_AUTO_ROW_EMBED = "embed: an automatic row takes no replica count. Choose cpu to set one."


def _card_view(cards: int, spec_json: str | None = None):  # type: ignore[no-untyped-def]
    """An automatic or saved plan of the embed role on one or more cards."""
    from dataclasses import replace

    view = _make_view(manual=spec_json is not None, spec_json=spec_json)
    return replace(view, gpus=view.gpus[:cards], roles=(view.roles[0],))


def _record_calls(monkeypatch, view):  # type: ignore[no-untyped-def]
    """Stand in for preview and apply; each records the spec it got and returns *view*."""
    from lilbee.cli.tui.widgets import fleet_body as fbm

    calls: list[str | None] = []

    def _call(spec, check=None):  # type: ignore[no-untyped-def]
        calls.append(spec.to_json() if spec else None)
        return view

    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    monkeypatch.setattr(fbm, "preview_placement", _call)
    monkeypatch.setattr(fbm, "set_placement", _call)
    monkeypatch.setattr(fbm, "wait_chat_ready", lambda: None)
    return calls


async def _press_keys(app, pilot, *keys: str) -> None:  # type: ignore[no-untyped-def]
    for key in keys:
        await pilot.press(key)
        await app.workers.wait_for_complete()
        await pilot.pause()


@pytest.mark.asyncio
@pytest.mark.parametrize("cards", [1, 2])
@pytest.mark.parametrize("keys", [("ctrl+s",), ("ctrl+r", "ctrl+s")], ids=["apply", "preview"])
async def test_an_unchanged_automatic_placement_on_cards_stays_automatic(monkeypatch, cards, keys):
    calls = _record_calls(monkeypatch, _card_view(cards))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _press_keys(app, pilot, *keys)

    assert calls == [None] * len(keys)


@pytest.mark.asyncio
async def test_a_press_stays_a_choice_after_a_preview(monkeypatch):
    calls = _record_calls(monkeypatch, _card_view(2))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _toggle_device(pilot, "#dev-embed-1")
        await pilot.pause()
        await _toggle_device(pilot, "#dev-embed-1", expect_on=False)
        await _press_keys(app, pilot, "ctrl+r", "ctrl+s")

    assert calls == ['{"embed": {"devices": [0]}}'] * 2


@pytest.mark.asyncio
async def test_auto_forgets_the_presses_before_it(monkeypatch):
    calls = _record_calls(monkeypatch, _card_view(2))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _toggle_device(pilot, "#dev-embed-1")
        await _press_keys(app, pilot, "ctrl+x", "ctrl+s")

    assert calls == [None, None]


_VISION_PIN = '{"vision": {"devices": [0]}}'
_VISION_CPU = '{"vision": {"target": "cpu"}}'
_RERANK_PIN = '{"rerank": {"devices": [0]}}'


@pytest.mark.asyncio
@pytest.mark.parametrize("saved", [_VISION_PIN, _VISION_CPU, _RERANK_PIN])
@pytest.mark.parametrize("keys", [("ctrl+s",), ("ctrl+r", "ctrl+s")], ids=["apply", "preview"])
async def test_a_saved_entry_with_no_row_stays_in_each_sent_spec(monkeypatch, saved, keys):
    calls = _record_calls(monkeypatch, _card_view(2, spec_json=saved))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _press_keys(app, pilot, *keys)

    assert len(calls) == len(keys)
    [(role, entry)] = json.loads(saved).items()
    assert all(json.loads(spec)[role] == entry for spec in calls)


@pytest.mark.asyncio
async def test_a_saved_entry_with_no_row_stays_when_every_row_is_planned(monkeypatch):
    view = _cpu_host_view("llama.cpp", "cpu")
    from dataclasses import replace

    calls = _record_calls(monkeypatch, replace(view, manual=True, spec_json=_VISION_CPU))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _press_keys(app, pilot, "ctrl+s")

    assert calls == [
        '{"chat": {"target": "auto"}, "embed": {"target": "auto"}, "vision": {"target": "cpu"}}'
    ]


@pytest.mark.asyncio
async def test_a_spec_waiting_for_an_engine_is_applied_as_saved_and_not_cleared(monkeypatch):
    calls = _record_calls(monkeypatch, _no_engine_saved_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _press_keys(app, pilot, "ctrl+s")

    assert calls == [_no_engine_saved_view().rejected_spec_json]


def _two_server_cpu_view(spec_json: str | None = None):  # type: ignore[no-untyped-def]
    """The automatic plan of a computer with no GPU that runs two embed servers."""
    from dataclasses import replace

    view = _cpu_host_view("llama.cpp", "cpu")
    chat, embed = view.roles
    return replace(view, roles=(chat, replace(embed, replicas=2)), spec_json=spec_json)


@pytest.mark.asyncio
@pytest.mark.parametrize("spec_json", [None, '{"embed": {"target": "auto"}}'], ids=["none", "auto"])
async def test_minus_below_the_count_of_the_plan_says_why_and_keeps_the_count(
    monkeypatch, spec_json
):
    from textual.widgets import Label, Static

    calls = _record_calls(monkeypatch, _two_server_cpu_view(spec_json))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        app.screen.query_one("#rep-embed-dec", FleetPill).press()
        await pilot.pause()
        assert str(app.screen.query_one("#repn-embed", Label).render()) == "x2"
        assert "edited" not in str(app.screen.query_one("#placement-state", Static).render())
        assert [(n.message, n.severity) for n in app._notifications] == [
            (_AUTO_ROW_EMBED, "warning")
        ]
        await _press_keys(app, pilot, "ctrl+r")

    expected = (
        None
        if spec_json is None
        else '{"chat": {"target": "auto"}, ' + ('"embed": {"target": "auto"}}')
    )
    assert calls == [expected]


@pytest.mark.asyncio
async def test_plus_then_minus_on_a_two_server_plan_goes_back_to_the_planner(monkeypatch):
    from textual.widgets import Label

    calls = _record_calls(monkeypatch, _two_server_cpu_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        for pill, count in (("#rep-embed-inc", "x3"), ("#rep-embed-dec", "x2")):
            await _press_until(
                pilot,
                pill,
                lambda count=count: (
                    str(app.screen.query_one("#repn-embed", Label).render()) == count
                ),
            )
        await _press_keys(app, pilot, "ctrl+s")

    assert calls == [None]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["ctrl+r", "ctrl+s"])
@pytest.mark.parametrize("spec_json", [None, '{"embed": {"target": "auto"}}'], ids=["none", "auto"])
async def test_plus_on_a_planned_row_is_refused_with_no_call(monkeypatch, key, spec_json):
    from tests._async_wait import wait_until

    calls = _record_calls(monkeypatch, _two_server_cpu_view(spec_json))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        app.screen.query_one("#rep-embed-inc", FleetPill).press()
        await pilot.pause()
        await _press_keys(app, pilot, key)
        assert await wait_until(
            pilot,
            lambda: (
                (_AUTO_ROW_EMBED, "error") in [(n.message, n.severity) for n in app._notifications]
            ),
        )

    assert calls == []


@pytest.mark.asyncio
async def test_choosing_auto_drops_a_replica_count_from_the_cpu_choice(monkeypatch):
    from textual.widgets import Label

    calls = _record_calls(monkeypatch, _cpu_host_view("llama.cpp", "cpu"))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()

        def count() -> str:
            return str(app.screen.query_one("#repn-embed", Label).render())

        def chosen(target: str) -> bool:
            return app.screen.query_one(f"#tgt-embed-{target}", FleetPill).has_class("on")

        await _press_until(pilot, "#tgt-embed-cpu", lambda: chosen("cpu"))
        await pilot.pause()
        await _press_until(pilot, "#rep-embed-inc", lambda: count() == "x2")
        await _press_until(pilot, "#tgt-embed-auto", lambda: chosen("auto"))
        await pilot.pause()
        assert count() == "x1"
        await _press_keys(app, pilot, "ctrl+s")

    assert calls == ['{"chat": {"target": "auto"}, "embed": {"target": "auto"}}']


def _row_controls(app) -> tuple[list[str | None], list[str]]:  # type: ignore[no-untyped-def]
    """The lit toggles and the replica counts of the role rows."""
    lit = [pill.id for pill in app.screen.query(".dev-toggle.on")]
    return lit, [str(count.render()) for count in app.screen.query(".rep-count")]


async def _press_pill(app, pilot, selector: str) -> None:  # type: ignore[no-untyped-def]
    """Press a pill of a role row and wait until the rows show the change."""
    before = _row_controls(app)
    app.screen.query_one(selector, FleetPill).press()
    assert await wait_until(pilot, lambda: _row_controls(app) != before, timeout=30), selector


def _shown_count(app, role: str) -> str:  # type: ignore[no-untyped-def]
    from textual.widgets import Label

    return str(app.screen.query_one(f"#repn-{role}", Label).render())


def _notices(app) -> list[tuple[str, str]]:  # type: ignore[no-untyped-def]
    return [(n.message, n.severity) for n in app._notifications]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["ctrl+r", "ctrl+s"])
async def test_plus_on_a_row_freed_from_a_saved_cpu_entry_is_refused_as_automatic(monkeypatch, key):
    from dataclasses import replace

    view = replace(
        _cpu_host_view("llama.cpp", "cpu"), manual=True, spec_json='{"embed": {"target": "cpu"}}'
    )
    calls = _record_calls(monkeypatch, view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _press_pill(app, pilot, "#tgt-embed-cpu")
        assert _shown_count(app, "embed") == "x1"
        await _press_pill(app, pilot, "#rep-embed-inc")
        assert _shown_count(app, "embed") == "x2"
        # A key can reach its handler after the press of the key returns.
        await _press_keys(app, pilot, key)
        assert await wait_until(pilot, lambda: bool(_notices(app)), timeout=30)
        assert _notices(app) == [(_AUTO_ROW_EMBED, "error")]

    assert calls == []


@pytest.mark.asyncio
async def test_a_plus_pressed_right_after_a_choice_reaches_its_row(monkeypatch):
    """A press that lands before the screen settles after a choice is not lost."""
    view = replace(
        _cpu_host_view("llama.cpp", "cpu"), manual=True, spec_json='{"embed": {"target": "cpu"}}'
    )
    _record_calls(monkeypatch, view)
    release = asyncio.Event()

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.screen.query_one(FleetBody)
        # The plus pill handles nothing until release, so a removal of it queues before its press.
        app.screen.query_one("#rep-embed-inc", FleetPill).call_later(release.wait)
        app.screen.query_one("#tgt-embed-cpu", FleetPill).press()
        # pilot.pause() would wait for the held pill, so yield until the choice is handled.
        while body._edits[WorkerRole.EMBED].target is not None:
            await asyncio.sleep(0)
        app.screen.query_one("#rep-embed-inc", FleetPill).press()
        release.set()
        assert await wait_until(pilot, lambda: _shown_count(app, "embed") == "x2")


@pytest.mark.asyncio
async def test_a_choice_pressed_by_key_keeps_the_focus(monkeypatch):
    _record_calls(monkeypatch, _cpu_host_view("llama.cpp", "cpu"))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        pill = app.screen.query_one("#tgt-embed-cpu", FleetPill)
        await press_widget(pilot, pill)
        await pilot.pause()
        assert app.focused is pill


@pytest.mark.asyncio
async def test_a_choice_and_a_card_press_repaint_the_controls_of_the_row(monkeypatch):
    view = _make_view()
    embed, chat = view.roles
    split = replace(view, roles=(embed, replace(chat, devices=(0, 1))))
    monkeypatch.setattr("lilbee.cli.tui.widgets.fleet_body.get_placement", lambda: split)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()

        def lit() -> list[str]:
            return [pill.id for pill in app.screen.query(".dev-toggle.on") if "-chat-" in pill.id]

        def tagged() -> bool:
            return app.screen.query_one("#split-chat", Label).display

        assert (lit(), tagged()) == (["dev-chat-0", "dev-chat-1"], True)
        assert str(app.screen.query_one("#split-chat", Label).render()) == msg.FLEET_TAG_SPLIT
        await _press_pill(app, pilot, "#tgt-chat-cpu")
        assert (lit(), tagged()) == (["tgt-chat-cpu"], False)
        await _press_pill(app, pilot, "#dev-chat-1")
        assert (lit(), tagged()) == (["dev-chat-1"], False)
        await _press_pill(app, pilot, "#dev-chat-0")
        assert (lit(), tagged()) == (["dev-chat-0", "dev-chat-1"], True)
        await _press_pill(app, pilot, "#dev-chat-1")
        assert (lit(), tagged()) == (["dev-chat-0"], False)


@pytest.mark.asyncio
async def test_a_row_on_one_card_opens_with_no_split_tag(monkeypatch):
    monkeypatch.setattr("lilbee.cli.tui.widgets.fleet_body.get_placement", _make_view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        assert app.screen.query_one("#split-chat", Label).display is False


@pytest.mark.asyncio
@pytest.mark.parametrize("by", ["key", "mouse"])
async def test_minus_on_a_vision_row_on_two_cards_leaves_one_card_lit(monkeypatch, by):
    monkeypatch.setattr(
        "lilbee.cli.tui.widgets.fleet_body.get_placement",
        lambda: _make_vision_view(replicas=2, devices=(0, 1)),
    )
    # The first GPU sample grows the panel and moves the editor under a click.
    monkeypatch.setattr(GpuFleetPanel, "_request_stats", lambda self: None)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        minus = await laid_out(pilot, app.screen.query_one("#rep-vision-dec", FleetPill))

        def lit() -> list[str]:
            return [pill.id for pill in app.screen.query(".dev-toggle.on")]

        assert lit() == ["dev-vision-0", "dev-vision-1"]
        if by == "key":
            await press_widget(pilot, minus)
        else:
            assert await pilot.click("#rep-vision-dec")
        assert await wait_until(pilot, lambda: _shown_count(app, "vision") == "x1")
        assert lit() == ["dev-vision-0"]


@pytest.mark.asyncio
async def test_a_choice_leaves_the_count_of_the_other_rows(monkeypatch):
    embed = _make_view().roles[0]
    vision_view = _make_vision_view(replicas=2, devices=(0, 1))
    view = replace(vision_view, roles=(embed, *vision_view.roles))
    monkeypatch.setattr("lilbee.cli.tui.widgets.fleet_body.get_placement", lambda: view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        assert _shown_count(app, "vision") == "x2"
        await _press_pill(app, pilot, "#tgt-embed-cpu")
        assert (_shown_count(app, "embed"), _shown_count(app, "vision")) == ("x1", "x2")


@pytest.mark.asyncio
async def test_choosing_auto_on_a_row_freed_from_a_saved_cpu_entry_shows_one_server(monkeypatch):
    from dataclasses import replace

    view = replace(
        _cpu_host_view("llama.cpp", "cpu"), manual=True, spec_json='{"embed": {"target": "cpu"}}'
    )
    calls = _record_calls(monkeypatch, view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _press_pill(app, pilot, "#tgt-embed-cpu")
        await _press_pill(app, pilot, "#rep-embed-inc")
        await _press_pill(app, pilot, "#tgt-embed-auto")
        assert _shown_count(app, "embed") == "x1"
        await _press_keys(app, pilot, "ctrl+s")
        assert _notices(app) == []

    assert calls == ['{"chat": {"target": "auto"}, "embed": {"target": "auto"}}']


@pytest.mark.asyncio
async def test_the_cpu_choice_that_the_refusal_names_takes_a_replica_count(monkeypatch):
    calls = _record_calls(monkeypatch, _cpu_host_view("llama.cpp", "cpu"))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _press_pill(app, pilot, "#tgt-embed-cpu")
        await _press_pill(app, pilot, "#rep-embed-inc")
        await _press_keys(app, pilot, "ctrl+s")
        assert _notices(app) == []

    assert calls == ['{"chat": {"target": "auto"}, "embed": {"replicas": 2, "target": "cpu"}}']


@pytest.mark.asyncio
async def test_a_row_taken_off_cpu_on_a_computer_with_cards_asks_for_a_card(monkeypatch):
    calls = _record_calls(monkeypatch, _card_view(2))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _press_pill(app, pilot, "#tgt-embed-cpu")
        await _press_pill(app, pilot, "#tgt-embed-cpu")
        await _press_pill(app, pilot, "#rep-embed-inc")
        await _press_keys(app, pilot, "ctrl+s")
        assert _notices(app) == [("embed needs at least one GPU", "error")]

    assert calls == []


@pytest.mark.asyncio
async def test_a_row_with_a_picked_card_takes_a_replica_count(monkeypatch):
    from dataclasses import replace

    view = replace(_cpu_host_view("llama.cpp", "cpu"), gpus=_make_view().gpus)
    calls = _record_calls(monkeypatch, view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _toggle_device(pilot, "#dev-embed-0")
        await _press_pill(app, pilot, "#rep-embed-inc")
        await _press_keys(app, pilot, "ctrl+s")
        assert _notices(app) == []

    assert calls == ['{"chat": {"target": "auto"}, "embed": {"devices": [0], "replicas": 2}}']


@pytest.mark.asyncio
async def test_choosing_auto_keeps_the_two_servers_of_the_plan(monkeypatch):
    calls = _record_calls(monkeypatch, _two_server_cpu_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _press_pill(app, pilot, "#tgt-embed-auto")
        assert _shown_count(app, "embed") == "x2"
        await _press_keys(app, pilot, "ctrl+s")

    assert calls == ['{"chat": {"target": "auto"}, "embed": {"target": "auto"}}']


@pytest.mark.asyncio
async def test_a_saved_count_stays_off_the_planner_when_cpu_is_turned_off(monkeypatch):
    from dataclasses import replace

    view = _two_server_cpu_view('{"embed": {"target": "cpu", "replicas": 2}}')
    calls = _record_calls(monkeypatch, replace(view, manual=True))

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await _press_pill(app, pilot, "#tgt-embed-cpu")
        await _press_keys(app, pilot, "ctrl+s")
        assert [severity for _, severity in _notices(app)] == ["error"]

    assert calls == []


@pytest.mark.asyncio
async def test_the_fleet_names_a_skipped_role_and_a_dead_probe_in_app_words(monkeypatch):
    from dataclasses import replace

    from textual.widgets import Static

    from lilbee.app.placement import SkippedNoEngine
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.providers.fleet.engines.base import EngineName
    from lilbee.providers.roles import EngineBackend

    view = replace(
        _make_view(),
        gpus=(),
        engine_backend=EngineBackend.UNKNOWN,
        unanswered_engine=EngineName.LLAMA,
        skipped_no_engine=(
            SkippedNoEngine(WorkerRole.CHAT, "m", "Run " + engine_command("install tei") + "."),
        ),
    )
    monkeypatch.setattr(fbm, "get_placement", lambda: view)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        skipped = str(app.screen.query_one("#placement-skipped", Static).render())
        backend = str(app.screen.query_one("#placement-backend", Static).render())
        assert "Run /engine install tei." in skipped
        assert "Run /engine list." in backend
        assert "lilbee engine" not in skipped + backend


@pytest.mark.asyncio
async def test_a_failed_placement_read_shows_the_words_of_the_app(monkeypatch):
    from lilbee.cli.tui.widgets import fleet_body as fbm

    def _fail():
        raise ProviderError("Run " + remedy(Step.REBUILD, "lilbee rebuild") + ".")

    monkeypatch.setattr(fbm, "get_placement", _fail)

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        shown = str(app.screen.query_one(GpuFleetPanel).render())
        assert "Run /rebuild." in shown
        assert "lilbee rebuild" not in shown
