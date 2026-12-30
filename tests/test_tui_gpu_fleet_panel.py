"""Tests for the GpuFleetPanel widget.

Drives the real widget via a minimal Textual app host.  GPU probes are
monkeypatched at the module boundary (probe_gpu_stats) so no nvidia-smi
subprocess is needed.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest
from textual.app import ComposeResult
from textual.screen import Screen

from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost, ready_services

GIB = 1024**3


@dataclass(frozen=True)
class _FakeDevice:
    """Minimal DeviceLike-compatible stub for tests."""

    index: int
    backend: str
    total_bytes: int
    free_bytes: int
    name: str = "Test GPU"


def _make_stat(
    index: int,
    utilization_pct: int | None = 42,
    used_bytes: int = 10 * GIB,
    total_bytes: int = 24 * GIB,
) -> object:
    from lilbee.providers.fleet.gpu_stats import GpuStat

    free = total_bytes - used_bytes
    return GpuStat(
        index=index,
        utilization_pct=utilization_pct,
        free_bytes=free,
        total_bytes=total_bytes,
    )


def _make_device(index: int, backend: str = "CUDA", total_bytes: int = 24 * GIB) -> _FakeDevice:
    """Return a DeviceLike-compatible stub."""
    return _FakeDevice(
        index=index, backend=backend, total_bytes=total_bytes, free_bytes=total_bytes
    )


class _PanelHost(LilbeeAppHost):
    """Minimal app host that mounts GpuFleetPanel directly."""

    CSS = ""

    def compose(self) -> ComposeResult:
        from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

        yield GpuFleetPanel()


def test_panel_initial_content_is_loading_not_empty() -> None:
    """Before the first probe returns the panel shows a loading state, not the
    empty-GPUs text, so a multi-GPU box doesn't flash '(no GPUs detected)'."""
    from lilbee.cli.tui import messages as msg
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    panel = GpuFleetPanel()
    content = str(panel.render())
    assert msg.FLEET_GPU_PROBING in content
    assert msg.FLEET_NO_GPUS not in content


@pytest.mark.asyncio
async def test_panel_renders_empty_state_with_no_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    """A completed probe that finds no devices shows the empty-state text."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui import messages as msg
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {})

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel.set_devices([], labels={})
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        rendered = str(panel.render())
        assert msg.FLEET_NO_GPUS in rendered


@pytest.mark.asyncio
async def test_panel_holds_probing_until_devices_probed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The empty-GPUs text must not appear until the parent device probe completes.

    Regression for the cold-probe flash: the panel's own stat probe returns {}
    on a cold start (before set_devices runs), and that must keep the 'probing'
    placeholder, not flash '(no GPUs detected)'.
    """
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui import messages as msg
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {})

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        before_probe = str(panel.render())
        assert msg.FLEET_GPU_PROBING in before_probe
        assert msg.FLEET_NO_GPUS not in before_probe

        # A completed probe that genuinely finds no devices does show the empty state.
        panel.set_devices([], labels={})
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        after_probe = str(panel.render())
        assert msg.FLEET_NO_GPUS in after_probe


@pytest.mark.asyncio
async def test_panel_settles_on_the_empty_text_when_set_with_no_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty device list paints the empty text at once, with no stat tick between."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui import messages as msg
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {})

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        assert msg.FLEET_GPU_PROBING in str(panel.render())
        panel.set_devices([], labels={})
        rendered = str(panel.render())
        assert msg.FLEET_NO_GPUS in rendered
        assert msg.FLEET_GPU_PROBING not in rendered


@pytest.mark.asyncio
async def test_panel_renders_probe_failure_and_pauses_ticks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed device probe names its reason instead of probing forever (bb-0yf0),
    and the stat timer stops re-painting over it."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui import messages as msg
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    probes = {"n": 0}

    def _count(devices: object) -> dict:
        probes["n"] += 1
        return {}

    monkeypatch.setattr(panel_mod, "probe_gpu_stats", _count)

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel.set_probe_failed("GPU driver did not respond")
        rendered = str(panel.render())
        assert "GPU driver did not respond" in rendered
        assert msg.FLEET_GPU_PROBING not in rendered

        before = probes["n"]
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert probes["n"] == before  # ticks paused while the failure stands
        assert "GPU driver did not respond" in str(panel.render())


@pytest.mark.asyncio
async def test_panel_keeps_the_failure_when_an_in_flight_probe_lands_late(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stats worker started before the failure landed must not repaint the
    empty state over the failure message (the set_probe_failed/_apply_stats race)."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {})

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel.set_probe_failed("GPU driver did not respond")
        # Simulate the racing worker's completion callback arriving afterwards.
        panel._apply_stats({}, {}, {}, None)
        rendered = str(panel.render())
        assert "GPU driver did not respond" in rendered
        assert "no GPUs detected" not in rendered


@pytest.mark.asyncio
async def test_panel_recovers_from_probe_failure_on_set_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later successful device probe clears the failure state and resumes stats."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    device = _make_device(0)
    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {0: _make_stat(0)})

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel.set_probe_failed("GPU driver did not respond")
        panel.set_devices([device], labels={0: "CUDA0"})
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        rendered = str(panel.render())
        assert "CUDA0" in rendered
        assert "GPU driver did not respond" not in rendered


@pytest.mark.asyncio
async def test_panel_renders_card_label_and_vram(monkeypatch: pytest.MonkeyPatch) -> None:
    """With one CUDA GPU the panel renders the label and VRAM figures."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    stat = _make_stat(0, utilization_pct=55, used_bytes=10 * GIB, total_bytes=24 * GIB)
    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {0: stat})

    device = _make_device(0)
    labels = {0: "CUDA0"}

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel.set_devices([device], labels=labels)
        # Trigger a manual tick so we don't wait for the 1 s timer.
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        rendered = str(panel.render())
        assert "CUDA0" in rendered
        # VRAM numerics: 10.0/24G
        assert "10.0" in rendered
        assert "24" in rendered


@pytest.mark.asyncio
async def test_panel_shows_intel_grant_hint_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """An Intel GPU needing the CAP_PERFMON grant renders the localized setcap line."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel
    from lilbee.providers.fleet.gpu_backends import IntelHintKind, IntelUtilHint

    stat = _make_stat(0, utilization_pct=None)
    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {0: stat})
    monkeypatch.setattr(
        panel_mod,
        "intel_util_hint",
        lambda devices, stats: IntelUtilHint(IntelHintKind.GRANT, "/usr/bin/intel_gpu_top"),
    )

    app = _PanelHost()
    async with app.run_test(size=(120, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel.set_devices([_make_device(0, backend="SYCL")], labels={0: "SYCL0"})
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "setcap cap_perfmon+ep /usr/bin/intel_gpu_top" in str(panel.render())


@pytest.mark.asyncio
async def test_panel_shows_intel_install_hint_when_tool_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An Intel GPU with no util source and no intel_gpu_top renders the install line."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel
    from lilbee.providers.fleet.gpu_backends import IntelHintKind, IntelUtilHint

    stat = _make_stat(0, utilization_pct=None)
    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {0: stat})
    monkeypatch.setattr(
        panel_mod,
        "intel_util_hint",
        lambda devices, stats: IntelUtilHint(IntelHintKind.INSTALL, None),
    )

    app = _PanelHost()
    async with app.run_test(size=(120, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel.set_devices([_make_device(0, backend="SYCL")], labels={0: "SYCL0"})
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "igt-gpu-tools" in str(panel.render())


@pytest.mark.asyncio
async def test_panel_stays_responsive_while_the_intel_hint_probe_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blocking Intel hint probe must not freeze the UI thread; the hint shows once it returns."""
    import threading

    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel
    from lilbee.providers.fleet.gpu_backends import IntelHintKind, IntelUtilHint

    release = threading.Event()
    returned = threading.Event()
    callers: list[int] = []
    stat = _make_stat(0, utilization_pct=None)
    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {0: stat})

    def _blocking_hint(devices: object, stats: object) -> IntelUtilHint:
        callers.append(threading.get_ident())
        # Bounded so a regression fails the test instead of hanging it.
        release.wait(timeout=10)
        returned.set()
        return IntelUtilHint(IntelHintKind.INSTALL, None)

    monkeypatch.setattr(panel_mod, "intel_util_hint", _blocking_hint)

    app = _PanelHost()
    async with app.run_test(size=(120, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel.set_devices([_make_device(0, backend="SYCL")], labels={0: "SYCL0"})
        panel._request_stats()
        await wait_until(pilot, lambda: bool(callers))
        assert callers[0] != threading.get_ident()
        assert not returned.is_set()  # the app's loop ran on while the probe was held
        assert "igt-gpu-tools" not in str(panel.render())
        release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "igt-gpu-tools" in str(panel.render())


@pytest.mark.asyncio
async def test_panel_renders_stats_when_the_intel_hint_probe_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raising hint probe loses only the hint; the stats still render."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    stat = _make_stat(0, utilization_pct=None)
    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {0: stat})

    def _boom(devices: object, stats: object) -> None:
        raise RuntimeError("hint probe exploded")

    monkeypatch.setattr(panel_mod, "intel_util_hint", _boom)

    app = _PanelHost()
    async with app.run_test(size=(120, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel.set_devices([_make_device(0, backend="SYCL")], labels={0: "SYCL0"})
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        rendered = str(panel.render())
        assert "SYCL0" in rendered
        assert "igt-gpu-tools" not in rendered
        assert panel._probing is False


@pytest.mark.asyncio
async def test_panel_removed_while_the_probe_runs_gets_no_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A panel removed while its worker runs stays quiet: no repaint, no error.

    Textual cancels the worker when the panel is removed, and the worker's
    callback is then dropped because the removed node has no app. A callback
    already queued before the removal is not dropped that way, so the test
    also delivers one to the removed panel by hand.
    """
    import threading

    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    release = threading.Event()
    stat = _make_stat(0, utilization_pct=None)
    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {0: stat})

    def _slow(devices: object, stats: object) -> None:
        release.wait(timeout=3)

    monkeypatch.setattr(panel_mod, "intel_util_hint", _slow)

    app = _PanelHost()
    async with app.run_test(size=(120, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel.set_devices([_make_device(0, backend="SYCL")], labels={0: "SYCL0"})
        panel._request_stats()
        await panel.remove()
        updates: list[object] = []
        monkeypatch.setattr(panel, "update", updates.append)
        release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert updates == []
        # A callback queued before the removal still lands on the removed panel.
        panel._apply_stats({0: stat}, {0: "SYCL0"}, {}, None)
        assert updates == []


@pytest.mark.asyncio
async def test_panel_renders_utilization_percentage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Utilization percentage appears in the rendered output for a CUDA GPU."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    stat = _make_stat(0, utilization_pct=73)
    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {0: stat})

    device = _make_device(0)

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel.set_devices([device], labels={0: "CUDA0"})
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        rendered = str(panel.render())
        assert "73%" in rendered


@pytest.mark.asyncio
async def test_panel_shows_dash_when_util_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-CUDA backends (utilization_pct=None) render a dash, not a number."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import _UTIL_DASH, GpuFleetPanel

    stat = _make_stat(0, utilization_pct=None)
    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {0: stat})

    device = _make_device(0, backend="Vulkan")

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel.set_devices([device], labels={0: "Vulkan0"})
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        rendered = str(panel.render())
        assert _UTIL_DASH.strip() in rendered


@pytest.mark.asyncio
async def test_panel_updates_on_second_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    """The panel re-renders when stats change between ticks.

    The probe reports whatever the test has staged rather than keying off the
    call count, so the on_mount interval firing mid-setup cannot shift the
    sequence out from under the explicit ticks.
    """
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    staged: dict[str, object] = {"result": {}}  # on_mount probe: no devices yet

    def _probe(devices: object) -> object:  # type: ignore[no-untyped-def]
        return staged["result"]

    monkeypatch.setattr(panel_mod, "probe_gpu_stats", _probe)

    device = _make_device(0)

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        # Set devices after mount so explicit ticks have the right labels.
        panel.set_devices([device], labels={0: "CUDA0"})
        await app.workers.wait_for_complete()

        # First explicit tick
        staged["result"] = {0: _make_stat(0, utilization_pct=10)}
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        first_render = str(panel.render())
        assert "10%" in first_render

        # Second explicit tick
        staged["result"] = {0: _make_stat(0, utilization_pct=90)}
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        second_render = str(panel.render())
        assert "90%" in second_render


@pytest.mark.asyncio
async def test_panel_graceful_on_probe_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failing probe leaves the previous content intact and does not crash.

    The fake probe answers by the test's current phase, not by call count:
    the panel's own interval timer can slip extra ticks in between the
    explicit ones on a slow host, and a counter-keyed fake then hands the
    good-stats answer to a tick that snapshotted labels before
    ``set_devices`` ran, rendering the default GPU0 label.
    """
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    good_stat = _make_stat(0, utilization_pct=50)
    probe_phase = {"answer": "empty"}

    def _probe(devices: object) -> object:  # type: ignore[no-untyped-def]
        if probe_phase["answer"] == "empty":
            return {}
        if probe_phase["answer"] == "good":
            return {0: good_stat}
        raise OSError("nvidia-smi not found")

    monkeypatch.setattr(panel_mod, "probe_gpu_stats", _probe)

    device = _make_device(0)

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel.set_devices([device], labels={0: "CUDA0"})
        await app.workers.wait_for_complete()

        # Devices and labels are in, so a probe may now answer with stats.
        probe_phase["answer"] = "good"
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        content_after_good = str(panel.render())
        assert "CUDA0" in content_after_good

        # Every probe from here on raises; content must remain unchanged.
        probe_phase["answer"] = "raise"
        panel._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        content_after_fail = str(panel.render())
        assert "CUDA0" in content_after_fail


@pytest.mark.asyncio
async def test_tick_skips_while_probe_in_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tick during a slow probe skips instead of stacking another worker."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {})

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        await app.workers.wait_for_complete()
        launches: list[int] = []
        monkeypatch.setattr(panel, "_probe_worker", lambda *a: launches.append(1))
        panel._probing = True  # a probe is still running
        panel._request_stats()
        assert launches == []  # skipped, no pile-up
        panel._probing = False  # the running probe finished
        panel._request_stats()
        assert launches == [1]


@pytest.mark.asyncio
async def test_panel_timer_stops_on_unmount(monkeypatch: pytest.MonkeyPatch) -> None:
    """The internal timer is cleared when the panel is unmounted."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {})

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        # Timer is set after mount
        assert panel._timer is not None
    # After the context exits the app stops; the timer must be None or stopped.
    # The on_unmount callback is the mechanism; we verify it ran without error.
    assert panel._timer is None


@pytest.mark.asyncio
async def test_fleet_screen_mounts_panel(monkeypatch: pytest.MonkeyPatch) -> None:
    """The FleetScreen composes a GpuFleetPanel alongside the GPU table."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel
    from tests.test_tui_fleet import FleetTestApp, _make_view

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        # Panel must be present in the fleet screen's DOM.
        panel = app.screen.query_one(GpuFleetPanel)
        assert panel is not None


@pytest.mark.asyncio
async def test_fleet_screen_passes_devices_to_panel(monkeypatch: pytest.MonkeyPatch) -> None:
    """After loading placement the fleet panel receives the GPU device list."""
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel
    from tests.test_tui_fleet import FleetTestApp, _make_view

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())

    app = FleetTestApp()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        panel = app.screen.query_one(GpuFleetPanel)
        # The placement view has 4 GPUs (indices 0-3); all must be in the panel.
        assert len(panel._devices) == 4
        assert panel._labels[0] == "CUDA0"


@pytest.mark.asyncio
async def test_panel_renders_role_badge_one_row_per_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each GPU renders as a single table row carrying its role badge."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as pm
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    stat = lambda i, u: pm.GpuStat(i, u, 15 * 1024**3, 47 * 1024**3)  # noqa: E731
    monkeypatch.setattr(pm, "probe_gpu_stats", lambda d: {1: stat(1, 71), 2: stat(2, 68)})
    app = _PanelHost()
    async with app.run_test(size=(90, 24)) as pilot:
        await pilot.pause()
        p = app.query_one(GpuFleetPanel)
        p.set_devices(
            [_make_device(1), _make_device(2)],
            labels={1: "CUDA1", 2: "CUDA2"},
            roles={1: "chat - Qwen3-235B", 2: "chat - Qwen3-235B"},
        )
        p._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        r = str(p.render())
        assert "chat - Qwen3-235B" in r  # badge present
        assert r.count("CUDA") == 2  # both cards
        # one row per GPU: exactly two non-blank lines, no blank separators
        lines = [ln for ln in r.split("\n") if ln.strip()]
        assert len(lines) == 2
        assert "\n\n" not in r


@pytest.mark.asyncio
async def test_panel_uses_resolved_theme_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Theme tokens from app.theme_variables appear in the rendered markup."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as pm
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    # A hot util (>= _UTIL_HOT) should render the error token color.
    stat = _make_stat(0, utilization_pct=85)
    monkeypatch.setattr(pm, "probe_gpu_stats", lambda d: {0: stat})

    sentinel = "#deadbe"
    fake_theme = {"$error": sentinel, "$success": "#aabbcc", "$warning": "#ccbbaa"}

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        p = app.query_one(GpuFleetPanel)
        # Patch _resolve_theme so it returns our known token dict.
        monkeypatch.setattr(
            p,
            "_resolve_theme",
            lambda: {k.lstrip("$"): v for k, v in fake_theme.items()},
        )
        p.set_devices([_make_device(0)], labels={0: "CUDA0"})
        p._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        # _Static__content holds the Content passed to update(); .markup keeps its styles.
        raw_markup = p._Static__content.markup  # type: ignore[attr-defined]
        # The error token color must appear (util 85% >= _UTIL_HOT triggers error heat).
        assert sentinel in raw_markup


@pytest.mark.asyncio
async def test_a_bracketed_probe_failure_renders_as_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The failure reason is an exception message; an unbalanced ``[/x]`` must not parse."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    monkeypatch.setattr(panel_mod, "probe_gpu_stats", lambda devices: {})
    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(GpuFleetPanel)
        panel.set_probe_failed("driver at C:\\gpu\\[/x] failed")
        await pilot.pause()
        assert "driver at C:\\gpu\\[/x] failed" in str(panel.render())


@pytest.mark.asyncio
async def test_badge_without_separator(monkeypatch: pytest.MonkeyPatch) -> None:
    """A role string without ' - ' renders without splitting."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as pm
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    stat = _make_stat(0, utilization_pct=30)
    monkeypatch.setattr(pm, "probe_gpu_stats", lambda d: {0: stat})

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        p = app.query_one(GpuFleetPanel)
        p.set_devices([_make_device(0)], labels={0: "CUDA0"}, roles={0: "rerank"})
        p._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        rendered = str(p.render())
    assert rendered.rstrip().endswith("G  rerank")
    badge = pm._badge_content("rerank", "#111111", "#222222")
    assert badge.plain == "rerank"
    assert [(span.start, span.end, str(span.style)) for span in badge.spans] == [(0, 6, "#111111")]


@pytest.mark.asyncio
async def test_resolve_theme_falls_back_on_attribute_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_resolve_theme returns {} when app.theme_variables raises AttributeError."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as pm
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    monkeypatch.setattr(pm, "probe_gpu_stats", lambda d: {})

    app = _PanelHost()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        p = app.query_one(GpuFleetPanel)
        # Make theme_variables raise AttributeError so the except branch runs.
        monkeypatch.setattr(
            type(p.app),
            "theme_variables",
            property(lambda self: (_ for _ in ()).throw(AttributeError("no theme_variables"))),
            raising=False,
        )
        result = p._resolve_theme()
        assert result == {}


@pytest.mark.asyncio
async def test_update_fleet_panel_noop_when_panel_not_mounted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_update_fleet_panel is a no-op when GpuFleetPanel is not in the DOM."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as gfp
    from lilbee.app.placement import GpuInfo, PlacementView, RolePlacementView
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from lilbee.cli.tui.widgets.fleet_body import FleetBody
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel
    from lilbee.providers.roles import WorkerRole

    view = PlacementView(
        gpus=(GpuInfo(0, "CUDA", "CUDA0", "A40", 44 * GIB, 44 * GIB),),
        roles=(RolePlacementView(WorkerRole.CHAT, "org/chat.gguf", (0,), None, 1, "llama.cpp"),),
        unplaceable=(),
        manual=False,
        spec_json=None,
    )
    monkeypatch.setattr(fbm, "get_placement", lambda: view)
    monkeypatch.setattr(gfp, "probe_gpu_stats", lambda d: {})

    class _NoPanelHost(LilbeeAppHost):
        CSS = ""

        def compose(self) -> ComposeResult:
            yield FleetBody()

    app = _NoPanelHost()
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        body = app.query_one(FleetBody)
        # Remove the GpuFleetPanel child so NoMatches fires in _update_fleet_panel.
        panel = body.query_one(GpuFleetPanel)
        await panel.remove()
        await pilot.pause()
        # Must not raise; NoMatches is caught and the method returns early.
        body._update_fleet_panel(view)


@pytest.mark.asyncio
async def test_a_kept_fleet_screen_reads_no_gpu_while_it_is_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import lilbee.cli.tui.widgets.gpu_fleet_panel as panel_mod
    from lilbee.cli.tui.screens.fleet import FleetScreen
    from lilbee.cli.tui.screens.task_center import TaskCenter
    from lilbee.cli.tui.widgets import fleet_body as fbm
    from tests.test_tui_fleet import _make_view

    monkeypatch.setattr(fbm, "get_placement", lambda: _make_view())
    reads = {"n": 0}

    def _count(devices: object) -> dict:
        reads["n"] += 1
        return {}

    monkeypatch.setattr(panel_mod, "probe_gpu_stats", _count)
    monkeypatch.setattr(panel_mod, "_TICK_INTERVAL_S", 0.02)

    app = LilbeeAppHost()
    with ready_services():
        async with app.run_test(size=(120, 40)) as pilot:
            await app.push_screen(Screen())

            async def view(name: str, screen: type[Screen]) -> None:
                app.switch_view(name)
                assert await wait_until(pilot, lambda: isinstance(app.screen, screen), timeout=5)
                await pilot.pause()

            await view("Fleet", FleetScreen)
            assert await wait_until(pilot, lambda: reads["n"] > 2, timeout=5)

            await view("Tasks", TaskCenter)
            await app.workers.wait_for_complete()
            hidden = reads["n"]
            await asyncio.sleep(0.3)
            assert reads["n"] == hidden

            await view("Fleet", FleetScreen)
            assert await wait_until(pilot, lambda: reads["n"] > hidden + 2, timeout=5)


@pytest.mark.asyncio
async def test_a_bracketed_model_badge_renders_as_written(monkeypatch: pytest.MonkeyPatch) -> None:
    """The badge names a model ref, which a user can write with ``[/x]``."""
    import lilbee.cli.tui.widgets.gpu_fleet_panel as pm
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel

    monkeypatch.setattr(pm, "probe_gpu_stats", lambda d: {0: _make_stat(0, utilization_pct=30)})
    app = _PanelHost()
    async with app.run_test(size=(160, 24)) as pilot:
        await pilot.pause()
        p = app.query_one(GpuFleetPanel)
        p.set_devices([_make_device(0)], labels={0: "CUDA0"}, roles={0: "chat - odd[/x] [red]m"})
        p._request_stats()
        await app.workers.wait_for_complete()
        await pilot.pause()
        rendered = str(p.render())
    assert "chat - odd[/x] [red]m" in rendered


@pytest.mark.asyncio
async def test_panel_shows_new_cards_at_once_and_drops_a_sample_of_an_earlier_list(
    monkeypatch,
) -> None:
    """set_devices paints the rows; a sample of another card list does not replace them."""
    from lilbee.cli.tui.widgets import gpu_fleet_panel as gfp
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel
    from lilbee.providers.fleet.gpu_stats import GpuStat

    monkeypatch.setattr(gfp, "probe_gpu_stats", lambda devices: {})

    class _App(LilbeeAppHost):
        def compose(self):  # type: ignore[no-untyped-def]
            yield GpuFleetPanel()

    app = _App()
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        panel = app.screen.query_one(GpuFleetPanel)
        panel.set_devices([GpuStat(0, None, 0, 0)], labels={0: "CUDA0"})  # type: ignore[list-item]
        removed = {0: GpuStat(0, None, 0, 0), 1: GpuStat(1, None, 0, 0)}
        for earlier in ({}, removed):
            panel._apply_stats(earlier, {0: "CUDA0", 1: "CUDA1"}, {}, None)
        rendered = str(panel.render())
        assert "CUDA0" in rendered
        assert "CUDA1" not in rendered
        assert "0.0/" not in rendered
        row = next(line for line in rendered.splitlines() if "CUDA0" in line)
        assert row.rstrip().endswith("--")


@pytest.mark.asyncio
async def test_panel_shows_the_cards_at_once_after_a_failed_probe(monkeypatch) -> None:
    """The same card list replaces the failure message without a sample."""
    from lilbee.cli.tui.widgets import gpu_fleet_panel as gfp
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel
    from lilbee.providers.fleet.gpu_stats import GpuStat

    monkeypatch.setattr(gfp, "probe_gpu_stats", lambda devices: {})

    class _App(LilbeeAppHost):
        def compose(self):  # type: ignore[no-untyped-def]
            yield GpuFleetPanel()

    app = _App()
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        panel = app.screen.query_one(GpuFleetPanel)
        cards = [GpuStat(0, None, 0, 0)]
        panel.set_devices(cards, labels={0: "CUDA0"})  # type: ignore[arg-type]
        panel.set_probe_failed("no answer")
        panel.set_devices(cards, labels={0: "CUDA0"})  # type: ignore[arg-type]
        assert "CUDA0" in str(panel.render())


@pytest.mark.asyncio
async def test_panel_keeps_the_live_sample_when_the_same_cards_are_set(monkeypatch) -> None:
    """set_devices with the drawn card list does not repaint over a sample."""
    from lilbee.cli.tui.widgets import gpu_fleet_panel as gfp
    from lilbee.cli.tui.widgets.gpu_fleet_panel import GpuFleetPanel
    from lilbee.providers.fleet.gpu_stats import GpuStat

    monkeypatch.setattr(gfp, "probe_gpu_stats", lambda devices: {})

    class _App(LilbeeAppHost):
        def compose(self):  # type: ignore[no-untyped-def]
            yield GpuFleetPanel()

    app = _App()
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        panel = app.screen.query_one(GpuFleetPanel)
        cards = [GpuStat(0, None, 0, 0)]
        panel.set_devices(cards, labels={0: "CUDA0"})  # type: ignore[arg-type]
        panel._apply_stats({0: _make_stat(0, utilization_pct=37)}, {0: "CUDA0"}, {}, None)
        panel.set_devices(cards, labels={0: "CUDA0"})  # type: ignore[arg-type]
        assert "37%" in str(panel.render())
