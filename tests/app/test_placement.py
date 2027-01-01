import errno

import pytest

from lilbee.app import placement as app_placement
from lilbee.core.security import FileLockUnavailableError
from lilbee.core.settings import ReadOnlyConfigError
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.placement import InstancePlan, LowFreeMemory
from lilbee.providers.fleet.placement_spec import PlacementError, PlacementSpec, RolePlacement
from lilbee.providers.fleet.planning import ResolvedPlacement
from lilbee.providers.roles import WorkerRole
from tests._fleet_engines import engines_for_all_roles

GIB = 1024**3


def _resolved():
    return ResolvedPlacement(
        devices=(
            FleetDevice("CUDA", 0, "NVIDIA A100", 80 * GIB, 72 * GIB),
            FleetDevice("CUDA", 1, "NVIDIA A100", 80 * GIB, 80 * GIB),
        ),
        instances=(InstancePlan(role=WorkerRole.CHAT, devices=(0, 1), tensor_split=(1, 1)),),
        unplaceable_roles=(),
        model_refs={WorkerRole.CHAT: "org/chat.gguf"},
    )


def _resolved_with_skipped():
    from lilbee.providers.fleet.planning import ResolvedPlacement

    return ResolvedPlacement(
        devices=(FleetDevice("CUDA", 0, "NVIDIA A100", 80 * GIB, 72 * GIB),),
        instances=(InstancePlan(role=WorkerRole.EMBED, devices=(0,), tensor_split=None),),
        unplaceable_roles=(),
        model_refs={WorkerRole.EMBED: "org/embed.gguf"},
        skipped_not_installed={WorkerRole.CHAT: "org/Qwen3-4B.gguf"},
    )


def test_view_surfaces_skipped_not_installed(monkeypatch):
    from lilbee.app.placement import SkippedRole

    monkeypatch.setattr(
        app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved_with_skipped()
    )
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    view = app_placement.get_placement()
    assert view.skipped_not_installed == (
        SkippedRole(role=WorkerRole.CHAT, model="org/Qwen3-4B.gguf"),
    )
    # The skipped role is absent from the placed roles (that is the bug it explains).
    assert all(r.role is not WorkerRole.CHAT for r in view.roles)


def test_view_has_no_skipped_when_all_installed(monkeypatch):
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved())
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    assert app_placement.get_placement().skipped_not_installed == ()


def _provider_with(role_ready, warm_phase):
    import unittest.mock as m

    from lilbee.providers.warm_progress import WarmProgress

    provider = m.MagicMock()
    provider.role_ready.return_value = role_ready
    provider.warm_progress.return_value = (
        WarmProgress(phase=warm_phase) if warm_phase is not None else None
    )
    services = m.MagicMock()
    services.provider = provider
    return services


def test_warm_snapshot_none_without_services(monkeypatch):
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    assert app_placement.active_chat_warm_snapshot() is None


def test_warm_snapshot_returns_snapshot_during_active_phase(monkeypatch):
    from lilbee.providers.warm_progress import WarmPhase

    services = _provider_with(False, WarmPhase.READING_WEIGHTS)
    monkeypatch.setattr(app_placement, "peek_services", lambda: services)
    snapshot = app_placement.active_chat_warm_snapshot()
    assert snapshot is not None
    assert snapshot.phase is WarmPhase.READING_WEIGHTS
    services.provider.role_ready.assert_not_called()


def test_warm_snapshot_none_when_not_warming(monkeypatch):
    monkeypatch.setattr(app_placement, "peek_services", lambda: _provider_with(False, None))
    assert app_placement.active_chat_warm_snapshot() is None


def test_warm_snapshot_none_on_warm_error(monkeypatch):
    from lilbee.providers.warm_progress import WarmPhase

    monkeypatch.setattr(
        app_placement, "peek_services", lambda: _provider_with(False, WarmPhase.ERROR)
    )
    assert app_placement.active_chat_warm_snapshot() is None


def test_active_spec_reads_cfg(monkeypatch):
    monkeypatch.setattr(app_placement.cfg, "placement", None)
    assert app_placement._active_spec() is None


def test_active_spec_parses_stored_json(monkeypatch):
    spec = PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(0, 1))})
    monkeypatch.setattr(app_placement.cfg, "placement", spec.to_json())
    assert app_placement._active_spec() == spec


def test_get_placement_survives_a_saved_spec_the_hardware_rejects(monkeypatch):
    """The read path must not raise on a stale pin, driven through the real planner.

    Stubbing ``resolve_placement_plan`` cannot hold this: the whole point is the
    keyword ``get_placement`` passes it, so this reaches ``_placement_or_auto`` and
    only the auto resolve is allowed to answer.
    """
    from pathlib import Path

    from lilbee.providers.fleet import planning
    from lilbee.providers.fleet.placement import Placement
    from lilbee.providers.fleet.placement_spec import PlacementError
    from lilbee.providers.roles import EngineBackend

    spec = PlacementSpec({WorkerRole.EMBED: RolePlacement(devices=(1,))})
    monkeypatch.setattr(app_placement, "_active_spec", lambda: spec)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.resolve_llama_server", lambda: Path("/fake")
    )
    # The read path's only probe seam. Stubbing resolve_devices instead left the
    # real probe on the call path, so this test spawned a subprocess against
    # /fake and planned against whatever cards the host's Vulkan loader offered.
    monkeypatch.setattr(
        planning, "_read_devices", lambda _b, engine: planning.DeviceReading([], EngineBackend.CPU)
    )
    monkeypatch.setattr(
        planning,
        "_server_model_inputs",
        lambda roles, *, engines, **_k: (
            [],
            {},
            0,
            {},
        ),
    )

    def refuse(placement, *_a, **_kw):
        if placement is None:
            return Placement(instances=(), unplaceable_roles=())
        raise PlacementError("embed is pinned to device 1, but this machine lists no devices.")

    monkeypatch.setattr(planning, "_resolve_placement", refuse)
    planning.clear_read_device_cache()

    view = app_placement.get_placement()

    assert view.manual is False
    assert view.rejected_spec_json == spec.to_json()
    assert view.refusal == "embed is pinned to device 1, but this machine lists no devices."
    assert view.refusal_kind is app_placement.PlacementRefusal.REFUSED
    planning.clear_read_device_cache()


def test_get_placement_reports_a_saved_spec_that_did_not_apply_as_auto(monkeypatch):
    """A pin the hardware no longer satisfies is not the effective placement."""
    from dataclasses import replace

    spec = PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(0,))})
    monkeypatch.setattr(
        app_placement,
        "resolve_placement_plan",
        lambda _spec, **_kw: replace(
            _resolved(), spec_applied=False, spec_replaced_reason="chat is pinned to a lost card."
        ),
    )
    monkeypatch.setattr(app_placement, "_active_spec", lambda: spec)

    view = app_placement.get_placement()

    assert view.manual is False
    assert view.spec_json is None
    assert view.refusal == "chat is pinned to a lost card."
    assert view.refusal_kind is app_placement.PlacementRefusal.REFUSED


def test_get_placement_reports_an_applied_spec_as_manual(monkeypatch):
    spec = PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(0,))})
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda _spec, **_kw: _resolved())
    monkeypatch.setattr(app_placement, "_active_spec", lambda: spec)

    view = app_placement.get_placement()

    assert view.manual is True
    assert view.spec_json == spec.to_json()


def test_get_placement_renders_view(monkeypatch):
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved())
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    view = app_placement.get_placement()
    assert view.manual is False
    assert view.gpus[0].label == "CUDA0"
    assert view.gpus[0].free_bytes == 72 * GIB
    assert view.roles[0].role is WorkerRole.CHAT
    assert view.roles[0].devices == (0, 1)


def test_preview_passes_candidate_spec(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        app_placement,
        "resolve_placement_plan",
        lambda spec, *, engines, **_kw: seen.update({"spec": spec}) or _resolved(),
    )
    cand = PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(0,))})
    app_placement.preview_placement(cand)
    assert seen["spec"] is cand


def test_preview_has_no_side_effects(monkeypatch):
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved())
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    peeked = {"called": False}
    monkeypatch.setattr(app_placement, "peek_services", lambda: peeked.__setitem__("called", True))
    app_placement.preview_placement(None)
    assert peeked["called"] is False  # no reload, no services touch


class _FakeProviderServices:
    """A peeked services container whose provider records replan_fleet calls."""

    class _Provider:
        def __init__(self) -> None:
            self.reloads: list[bool] = []

        def replan_fleet(self, *, wait: bool = False) -> None:
            self.reloads.append(wait)

        def held_by_role(self) -> dict:
            return {}

        def low_memory(self) -> dict:
            return {}

    def __init__(self) -> None:
        self.provider = self._Provider()


def test_set_persists_and_reloads_live_fleet(monkeypatch):
    services = _FakeProviderServices()
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved())
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    monkeypatch.setattr(app_placement, "peek_services", lambda: services)
    prior = app_placement.cfg.placement
    spec = PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(0, 1), tensor_split=(1, 1))})
    try:
        app_placement.set_placement(spec)
        persisted = app_placement.settings.load(app_placement.cfg.data_root)
        assert persisted["placement"] == spec.to_json()
        # The live fleet applied the change surgically and synchronously.
        assert services.provider.reloads == [True]
        assert app_placement.cfg.placement == spec.to_json()
    finally:
        app_placement.cfg.placement = prior


def test_set_returns_what_the_live_fleet_started_short(monkeypatch):
    services = _FakeProviderServices()
    short = {WorkerRole.CHAT: LowFreeMemory(4 << 30, 3 << 30, "org/repo/chat.gguf")}
    monkeypatch.setattr(services.provider, "low_memory", lambda: short)
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved())
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    monkeypatch.setattr(app_placement, "peek_services", lambda: services)
    prior = app_placement.cfg.placement
    try:
        view = app_placement.set_placement(
            PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(0,))})
        )
        assert [row.role for row in view.low_memory] == [WorkerRole.CHAT]
    finally:
        app_placement.cfg.placement = prior


def test_set_reports_what_runs_when_the_environment_outranks_the_saved_spec(monkeypatch):
    """LILBEE_PLACEMENT wins over config.toml, so the view shows what runs, not the saved spec."""
    other = PlacementSpec({WorkerRole.EMBED: RolePlacement(devices=(0,))})
    monkeypatch.setenv("LILBEE_PLACEMENT", other.to_json())
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved())
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    prior = app_placement.cfg.placement
    try:
        view = app_placement.set_placement(
            PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(0,))})
        )
        assert view.manual is False
        assert view.spec_json is None
    finally:
        app_placement.cfg.placement = prior


def test_set_reports_a_saved_spec_as_manual_and_a_cleared_one_as_auto(monkeypatch):
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved())
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    monkeypatch.setattr(app_placement, "clear_read_device_cache", lambda: None)
    prior = app_placement.cfg.placement
    spec = PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(0, 1), tensor_split=(1, 1))})
    try:
        saved = app_placement.set_placement(spec)
        cleared = app_placement.set_placement(None)
    finally:
        app_placement.cfg.placement = prior
    assert saved.manual is True
    assert saved.spec_json == spec.to_json()
    assert cleared.manual is False
    assert cleared.spec_json is None


def test_set_clears_read_device_cache_when_nothing_runs(monkeypatch):
    """With no services built, the next boot should probe devices fresh."""
    cleared = {"called": False}
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved())
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    monkeypatch.setattr(app_placement.settings, "update_values", lambda root, d, check=None: None)
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    monkeypatch.setattr(
        app_placement, "clear_read_device_cache", lambda: cleared.__setitem__("called", True)
    )
    prior = app_placement.cfg.placement
    try:
        app_placement.set_placement(PlacementSpec({WorkerRole.EMBED: RolePlacement(devices=(0,))}))
        assert cleared["called"] is True
    finally:
        app_placement.cfg.placement = prior


def test_set_keeps_device_probe_on_the_live_path(monkeypatch):
    """The surgical reload diffs plans against the same clean-box probe (bb-a8f):
    re-probing under a loaded fleet would poison the chat context sizing."""
    cleared = {"called": False}
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved())
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    monkeypatch.setattr(app_placement.settings, "update_values", lambda root, d, check=None: None)
    monkeypatch.setattr(app_placement, "peek_services", _FakeProviderServices)
    monkeypatch.setattr(
        app_placement, "clear_read_device_cache", lambda: cleared.__setitem__("called", True)
    )
    prior = app_placement.cfg.placement
    try:
        app_placement.set_placement(PlacementSpec({WorkerRole.EMBED: RolePlacement(devices=(0,))}))
        assert cleared["called"] is False
    finally:
        app_placement.cfg.placement = prior


_EMBED_SPEC = PlacementSpec({WorkerRole.EMBED: RolePlacement(devices=(0,))})
_DISK_FULL = OSError(errno.ENOSPC, "No space left on device", "/data/config.toml")


class TestAFailedConfigWriteIsNotAProbeFailure:
    """A config write failure is named as one; the read-only and lock errors pass through."""

    @staticmethod
    def _host(monkeypatch):
        def plan(spec, **_kw):
            return _resolved()

        monkeypatch.setattr(app_placement, "resolve_placement_plan", plan)
        monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
        monkeypatch.setattr(app_placement, "peek_services", lambda: None)

    @staticmethod
    def _fail_write(monkeypatch, spec, error):
        def boom(*_args, **_kwargs):
            raise error

        name = "delete_values" if spec is None else "update_values"
        monkeypatch.setattr(app_placement.settings, name, boom)

    @pytest.mark.parametrize("spec", [None, _EMBED_SPEC])
    def test_a_disk_full_write_keeps_its_errno_and_reason(self, spec, monkeypatch):
        self._host(monkeypatch)
        self._fail_write(monkeypatch, spec, _DISK_FULL)
        with pytest.raises(app_placement.PlacementConfigWriteError) as raised:
            app_placement.set_placement(spec)
        assert raised.value.errno == errno.ENOSPC
        assert raised.value.strerror == "No space left on device"
        assert raised.value.filename == "/data/config.toml"

    @pytest.mark.parametrize("spec", [None, _EMBED_SPEC])
    @pytest.mark.parametrize(
        "error",
        [
            ReadOnlyConfigError("/data/config.toml is read-only"),
            FileLockUnavailableError("config.toml is locked"),
        ],
    )
    def test_the_read_only_and_lock_errors_pass_through(self, spec, error, monkeypatch):
        self._host(monkeypatch)
        self._fail_write(monkeypatch, spec, error)
        with pytest.raises(type(error)) as raised:
            app_placement.set_placement(spec)
        assert raised.value is error

    @pytest.mark.parametrize("spec", [None, _EMBED_SPEC])
    def test_an_unreadable_config_passes_through_as_a_read_failure(self, spec, monkeypatch):
        from lilbee.core.settings import ConfigReadFailedError

        error = ConfigReadFailedError(errno.EACCES, "Permission denied", "/data/config.toml")
        self._host(monkeypatch)
        self._fail_write(monkeypatch, spec, error)
        with pytest.raises(ConfigReadFailedError) as raised:
            app_placement.set_placement(spec)
        assert raised.value is error


def test_set_none_clears(monkeypatch):
    deletes = {}
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved())
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    monkeypatch.setattr(
        app_placement.settings,
        "delete_values",
        lambda root, keys, check=None: deletes.setdefault("keys", keys),
    )
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    prior = app_placement.cfg.placement
    try:
        app_placement.set_placement(None)
        assert deletes["keys"] == ["placement"]
        assert app_placement.cfg.placement is None
    finally:
        app_placement.cfg.placement = prior


def test_set_validates_before_persist(monkeypatch):
    from lilbee.providers.fleet.placement_spec import PlacementError

    def boom(spec, *, engines, **_kw):
        raise PlacementError("chat needs 70 GiB but device 0 has 40 GiB free")

    monkeypatch.setattr(app_placement, "resolve_placement_plan", boom)
    wrote = {"any": False}
    monkeypatch.setattr(
        app_placement.settings,
        "update_values",
        lambda root, d, check=None: wrote.__setitem__("any", True),
    )
    with pytest.raises(PlacementError):
        app_placement.set_placement(PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(0,))}))
    assert wrote["any"] is False


def test_view_multi_replica_unions_devices():
    resolved = ResolvedPlacement(
        devices=(
            FleetDevice("CUDA", 0, "NVIDIA A100", 80 * GIB, 72 * GIB),
            FleetDevice("CUDA", 1, "NVIDIA A100", 80 * GIB, 80 * GIB),
        ),
        instances=(
            InstancePlan(role=WorkerRole.EMBED, devices=(0,), tensor_split=None),
            InstancePlan(role=WorkerRole.EMBED, devices=(1,), tensor_split=None),
        ),
        unplaceable_roles=(),
        model_refs={WorkerRole.EMBED: "org/embed.gguf"},
    )
    view = app_placement._view(resolved, engines_for_all_roles(LLAMA), manual=False, spec_json=None)
    embed_views = [r for r in view.roles if r.role is WorkerRole.EMBED]
    assert len(embed_views) == 1
    role_view = embed_views[0]
    assert role_view.replicas == 2
    assert role_view.devices == (0, 1)


class _WaitProvider:
    """Provider stub scripting role_ready / warm_progress / warm_pending across polls."""

    def __init__(self, ready_after: int, snapshots: list, *, pending: bool = False) -> None:
        self._ready_after = ready_after
        self._snapshots = snapshots
        self._pending = pending
        self.polls = 0

    def role_ready(self, role: WorkerRole) -> bool:
        self.polls += 1
        return self.polls > self._ready_after

    def warm_progress(self):
        idx = min(self.polls - 1, len(self._snapshots) - 1)
        return self._snapshots[idx] if self._snapshots else None

    def warm_pending(self) -> bool:
        return self._pending


class _WaitServices:
    def __init__(self, provider: _WaitProvider) -> None:
        self.provider = provider


def test_wait_chat_ready_true_when_role_already_serves(monkeypatch):
    provider = _WaitProvider(ready_after=0, snapshots=[])
    monkeypatch.setattr(app_placement, "peek_services", lambda: _WaitServices(provider))
    assert app_placement.wait_chat_ready(timeout_s=5) is True


def test_wait_chat_ready_waits_out_an_active_warm(monkeypatch):
    from lilbee.providers.warm_progress import WarmPhase, WarmProgress

    loading = WarmProgress(phase=WarmPhase.LOADING_ENGINE)
    provider = _WaitProvider(ready_after=2, snapshots=[loading, loading])
    monkeypatch.setattr(app_placement, "peek_services", lambda: _WaitServices(provider))
    monkeypatch.setattr(app_placement, "_CHAT_READY_POLL_S", 0.01)
    assert app_placement.wait_chat_ready(timeout_s=5) is True
    assert provider.polls == 3  # two loading polls, then ready


def test_wait_chat_ready_stops_when_no_warm_in_flight(monkeypatch):
    # Not ready, nothing warming (stale finished snapshot): release after the
    # grace instead of holding the caller until the timeout.
    from lilbee.providers.warm_progress import WarmPhase, WarmProgress

    done = WarmProgress(phase=WarmPhase.READY)
    provider = _WaitProvider(ready_after=10_000, snapshots=[done])
    monkeypatch.setattr(app_placement, "peek_services", lambda: _WaitServices(provider))
    monkeypatch.setattr(app_placement, "_CHAT_READY_POLL_S", 0.01)
    monkeypatch.setattr(app_placement, "_CHAT_READY_GRACE_S", 0.0)
    assert app_placement.wait_chat_ready(timeout_s=5) is False


def test_wait_chat_ready_holds_while_a_warm_is_pending(monkeypatch):
    """A requested warm has no phase yet while the fleet spawns; hold anyway."""
    provider = _WaitProvider(ready_after=3, snapshots=[], pending=True)
    monkeypatch.setattr(app_placement, "peek_services", lambda: _WaitServices(provider))
    monkeypatch.setattr(app_placement, "_CHAT_READY_POLL_S", 0.0)
    monkeypatch.setattr(app_placement, "_CHAT_READY_GRACE_S", 0.0)
    # A zero grace would give up on the first poll if pending were ignored.
    assert app_placement.wait_chat_ready(timeout_s=5) is True


def test_wait_chat_ready_keeps_polling_within_the_grace(monkeypatch):
    """No warm in flight but the grace has not run out: keep polling until chat serves."""
    from lilbee.providers.warm_progress import WarmPhase, WarmProgress

    done = WarmProgress(phase=WarmPhase.READY)
    provider = _WaitProvider(ready_after=2, snapshots=[done])
    monkeypatch.setattr(app_placement, "peek_services", lambda: _WaitServices(provider))
    monkeypatch.setattr(app_placement, "_CHAT_READY_POLL_S", 0.0)
    monkeypatch.setattr(app_placement, "_CHAT_READY_GRACE_S", 60.0)
    assert app_placement.wait_chat_ready(timeout_s=5) is True
    assert provider.polls == 3


def test_wait_chat_ready_stops_on_warm_error(monkeypatch):
    from lilbee.providers.warm_progress import WarmPhase, WarmProgress

    failed = WarmProgress(phase=WarmPhase.ERROR, error="boom")
    provider = _WaitProvider(ready_after=10_000, snapshots=[failed])
    monkeypatch.setattr(app_placement, "peek_services", lambda: _WaitServices(provider))
    monkeypatch.setattr(app_placement, "_CHAT_READY_POLL_S", 0.01)
    monkeypatch.setattr(app_placement, "_CHAT_READY_GRACE_S", 0.0)
    assert app_placement.wait_chat_ready(timeout_s=5) is False


def test_wait_chat_ready_false_without_services(monkeypatch):
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    assert app_placement.wait_chat_ready(timeout_s=5) is False


def test_wait_chat_ready_times_out_while_warm_never_finishes(monkeypatch):
    from lilbee.providers.warm_progress import WarmPhase, WarmProgress

    stuck = WarmProgress(phase=WarmPhase.LOADING_ENGINE)
    provider = _WaitProvider(ready_after=10_000, snapshots=[stuck])
    monkeypatch.setattr(app_placement, "peek_services", lambda: _WaitServices(provider))
    monkeypatch.setattr(app_placement, "_CHAT_READY_POLL_S", 0.005)
    assert app_placement.wait_chat_ready(timeout_s=0.02) is False


def test_wait_chat_ready_reports_progress_to_the_caller(monkeypatch):
    """Each actively-loading snapshot reaches on_progress, so a caller can render it."""
    from lilbee.providers.warm_progress import WarmPhase, WarmProgress

    loading = WarmProgress(phase=WarmPhase.LOADING_ENGINE)
    provider = _WaitProvider(ready_after=2, snapshots=[loading, loading])
    monkeypatch.setattr(app_placement, "peek_services", lambda: _WaitServices(provider))
    monkeypatch.setattr(app_placement, "_CHAT_READY_POLL_S", 0.0)
    seen: list = []
    assert app_placement.wait_chat_ready(timeout_s=5, on_progress=seen.append) is True
    assert seen == [loading, loading]


def test_wait_chat_ready_aborts_when_asked(monkeypatch):
    """should_abort ends the wait at once, before any grace or timeout."""
    from lilbee.providers.warm_progress import WarmPhase, WarmProgress

    loading = WarmProgress(phase=WarmPhase.LOADING_ENGINE)
    provider = _WaitProvider(ready_after=10_000, snapshots=[loading])
    monkeypatch.setattr(app_placement, "peek_services", lambda: _WaitServices(provider))
    monkeypatch.setattr(app_placement, "_CHAT_READY_POLL_S", 0.0)
    assert app_placement.wait_chat_ready(timeout_s=5, should_abort=lambda: True) is False
    assert provider.polls == 1  # one readiness check, then straight out


def test_chat_warm_error_reports_the_failure(monkeypatch):
    from lilbee.providers.warm_progress import WarmPhase, WarmProgress

    failed = WarmProgress(phase=WarmPhase.ERROR, error="boom")
    provider = _WaitProvider(ready_after=10_000, snapshots=[failed])
    provider.polls = 1  # warm_progress indexes off the poll count
    monkeypatch.setattr(app_placement, "peek_services", lambda: _WaitServices(provider))
    assert app_placement.chat_warm_error() == "boom"


def test_chat_warm_error_none_without_a_failure(monkeypatch):
    from lilbee.providers.warm_progress import WarmPhase, WarmProgress

    loading = WarmProgress(phase=WarmPhase.LOADING_ENGINE)
    provider = _WaitProvider(ready_after=10_000, snapshots=[loading])
    provider.polls = 1
    monkeypatch.setattr(app_placement, "peek_services", lambda: _WaitServices(provider))
    assert app_placement.chat_warm_error() is None


def test_chat_warm_error_none_without_services(monkeypatch):
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    assert app_placement.chat_warm_error() is None


def test_chat_warm_error_empty_string_when_error_text_is_missing(monkeypatch):
    """An ERROR phase with no message still reads as a failure, not as None."""
    from lilbee.providers.warm_progress import WarmPhase, WarmProgress

    failed = WarmProgress(phase=WarmPhase.ERROR)
    provider = _WaitProvider(ready_after=10_000, snapshots=[failed])
    provider.polls = 1
    monkeypatch.setattr(app_placement, "peek_services", lambda: _WaitServices(provider))
    assert app_placement.chat_warm_error() == ""


def test_chat_warm_advice_is_the_advice_of_the_failure(monkeypatch):
    from lilbee.providers.warm_progress import ModelAdvice, WarmPhase, WarmProgress

    failed = WarmProgress(phase=WarmPhase.ERROR, error="boom", advice=ModelAdvice.SMALLER)
    provider = _WaitProvider(ready_after=10_000, snapshots=[failed])
    provider.polls = 1
    monkeypatch.setattr(app_placement, "peek_services", lambda: _WaitServices(provider))
    assert app_placement.chat_warm_advice() is ModelAdvice.SMALLER


def test_chat_warm_advice_none_without_services(monkeypatch):
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    assert app_placement.chat_warm_advice() is None


def test_request_engine_warm_kicks_the_provider(monkeypatch):
    from unittest.mock import MagicMock

    services = MagicMock()
    monkeypatch.setattr(app_placement, "peek_services", lambda: services)
    app_placement.request_engine_warm()
    services.provider.warm_up_pool.assert_called_once_with()


def test_request_engine_warm_noop_without_services(monkeypatch):
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    app_placement.request_engine_warm()  # nothing to warm; must not raise


def test_get_placement_names_the_engine_that_serves_each_role(monkeypatch):
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved())
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    assert [r.engine for r in app_placement.get_placement().roles] == ["llama.cpp"]
    assert [r.engine for r in app_placement.preview_placement().roles] == ["llama.cpp"]


def _resolved_size_unknown():
    from dataclasses import replace

    return replace(_resolved(), size_unknown_roles=(WorkerRole.CHAT,))


def test_view_lists_a_role_of_unknown_size_with_its_notice(monkeypatch):
    monkeypatch.setattr(
        app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved_size_unknown()
    )
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    view = app_placement.get_placement()
    assert view.size_unknown == (
        app_placement.SizeUnknownRole(
            role=WorkerRole.CHAT,
            model="org/chat.gguf",
            notice="The size of the chat model org/chat.gguf is unknown, "
            "so 8.0 GiB is reserved for it.",
        ),
    )


def test_view_lists_nothing_when_every_size_is_known(monkeypatch):
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved())
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    assert app_placement.get_placement().size_unknown == ()


def test_the_response_carries_the_role_of_unknown_size(monkeypatch):
    from lilbee.server.models import PlacementResponse

    monkeypatch.setattr(
        app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved_size_unknown()
    )
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    body = PlacementResponse.from_view(app_placement.get_placement()).model_dump(mode="json")
    assert body["size_unknown"] == [
        {
            "role": "chat",
            "model": "org/chat.gguf",
            "notice": "The size of the chat model org/chat.gguf is unknown, "
            "so 8.0 GiB is reserved for it.",
        }
    ]


def test_the_mcp_placement_tool_carries_the_role_of_unknown_size(monkeypatch):
    from lilbee.mcp_server import get_placement_tool

    monkeypatch.setattr(
        app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved_size_unknown()
    )
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    assert [s["role"] for s in get_placement_tool()["size_unknown"]] == ["chat"]


def test_size_unknown_notices_keeps_the_notices_of_the_asked_role(monkeypatch):
    from dataclasses import replace

    view = replace(
        _bare_view(),
        size_unknown=(
            app_placement.SizeUnknownRole(WorkerRole.CHAT, "a", "chat notice"),
            app_placement.SizeUnknownRole(WorkerRole.EMBED, "b", "embed notice"),
        ),
    )
    monkeypatch.setattr(app_placement, "_read_placement", lambda _reading: view)
    assert app_placement.size_unknown_notices(WorkerRole.CHAT) == ["chat notice"]
    assert app_placement.size_unknown_notices(WorkerRole.VISION) == []


@pytest.mark.parametrize(
    "failure",
    [
        ProviderError("llama-server binary not found."),
        PlacementError("A saved spec names a card the machine lacks."),
        OSError("model folder unreadable"),
    ],
    ids=["provider", "placement", "os"],
)
def test_size_unknown_notices_is_empty_when_the_placement_cannot_be_read(monkeypatch, failure):
    def unreadable(_reading):
        raise failure

    monkeypatch.setattr(app_placement, "_read_placement", unreadable)
    assert app_placement.size_unknown_notices(WorkerRole.CHAT) == []


def test_size_unknown_notices_lets_a_programming_error_through(monkeypatch):
    def broken(_reading):
        raise RuntimeError("bug")

    monkeypatch.setattr(app_placement, "_read_placement", broken)
    with pytest.raises(RuntimeError, match="bug"):
        app_placement.size_unknown_notices(WorkerRole.CHAT)


def _bare_view():
    return app_placement.PlacementView(
        gpus=(), roles=(), unplaceable=(), manual=False, spec_json=None
    )


def _services_with_warm(snapshot, pending):
    from types import SimpleNamespace

    provider = SimpleNamespace(warm_progress=lambda: snapshot, warm_pending=lambda: pending)
    return SimpleNamespace(provider=provider)


@pytest.mark.parametrize(
    ("phase", "pending", "expected"),
    [
        ("loading", False, True),
        (None, True, True),
        ("ready", False, False),
        ("error", False, False),
        (None, False, False),
    ],
)
def test_chat_warm_in_flight_reads_the_tracker_and_the_pending_flag(
    monkeypatch, phase, pending, expected
):
    from lilbee.providers.warm_progress import WarmPhase, WarmProgress

    phases = {
        "loading": WarmPhase.LOADING_ENGINE,
        "ready": WarmPhase.READY,
        "error": WarmPhase.ERROR,
    }
    snapshot = None if phase is None else WarmProgress(phase=phases[phase])
    monkeypatch.setattr(
        app_placement, "peek_services", lambda: _services_with_warm(snapshot, pending)
    )
    assert app_placement.chat_warm_in_flight() is expected


def test_chat_warm_in_flight_false_without_services(monkeypatch):
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    assert app_placement.chat_warm_in_flight() is False


def test_preview_refuses_a_spec_that_does_not_read_back(monkeypatch):
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved())
    split = RolePlacement(devices=(0,), tensor_split=(1, 1))
    with pytest.raises(PlacementError, match="tensor_split"):
        app_placement.preview_placement(PlacementSpec({WorkerRole.CHAT: split}))
