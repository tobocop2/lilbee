"""The placement view carries what the OS says each running role holds, beside the charge."""

from __future__ import annotations

import unittest.mock as mock

from lilbee.app import placement as app_placement
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.gpu_backends.process_memory import HeldMemory, MemorySource
from lilbee.providers.fleet.placement import InstancePlan
from lilbee.providers.fleet.planning import ResolvedPlacement
from lilbee.providers.roles import WorkerRole

GIB = 1024**3
_READING = HeldMemory({"0000:03:00.0": 2 * GIB}, MemorySource.NVIDIA_SMI)


def _resolved() -> ResolvedPlacement:
    return ResolvedPlacement(
        devices=(FleetDevice("CUDA", 0, "NVIDIA A100", 80 * GIB, 72 * GIB),),
        instances=(
            InstancePlan(role=WorkerRole.CHAT, devices=(0,), tensor_split=None),
            InstancePlan(role=WorkerRole.EMBED, devices=(0,), tensor_split=None),
        ),
        unplaceable_roles=(),
        model_refs={WorkerRole.CHAT: "org/chat.gguf", WorkerRole.EMBED: "org/embed.gguf"},
        charged_bytes={WorkerRole.CHAT: 3 * GIB, WorkerRole.EMBED: GIB},
    )


def _serve(monkeypatch, held):
    monkeypatch.setattr(app_placement, "resolve_placement_plan", lambda spec, **_kw: _resolved())
    monkeypatch.setattr(app_placement, "_active_spec", lambda: None)
    services = mock.MagicMock()
    services.provider.held_by_role.return_value = held
    monkeypatch.setattr(app_placement, "peek_services", lambda: services)


def test_a_running_role_shows_its_reading_beside_its_charge(monkeypatch) -> None:
    _serve(monkeypatch, {WorkerRole.CHAT: _READING})
    roles = {r.role: r for r in app_placement.get_placement().roles}
    assert roles[WorkerRole.CHAT].held == _READING
    assert roles[WorkerRole.CHAT].charge_bytes == 3 * GIB


def test_a_role_that_is_not_launched_has_no_held(monkeypatch) -> None:
    _serve(monkeypatch, {WorkerRole.CHAT: _READING})
    roles = {r.role: r for r in app_placement.get_placement().roles}
    assert roles[WorkerRole.EMBED].held is None
    assert roles[WorkerRole.EMBED].charge_bytes == GIB


def test_a_running_role_with_no_reading_has_no_held_not_zero(monkeypatch) -> None:
    _serve(monkeypatch, {WorkerRole.CHAT: None})
    roles = {r.role: r for r in app_placement.get_placement().roles}
    assert roles[WorkerRole.CHAT].held is None


def test_the_view_has_no_held_before_the_services_exist(monkeypatch) -> None:
    _serve(monkeypatch, {WorkerRole.CHAT: _READING})
    monkeypatch.setattr(app_placement, "peek_services", lambda: None)
    assert all(r.held is None for r in app_placement.get_placement().roles)


def test_the_planned_view_does_not_read_the_engines(monkeypatch) -> None:
    _serve(monkeypatch, {WorkerRole.CHAT: _READING})
    assert all(r.held is None for r in app_placement.get_planned_placement().roles)


def test_a_view_with_no_roles_does_not_ask_the_provider(monkeypatch) -> None:
    services = mock.MagicMock()
    monkeypatch.setattr(app_placement, "peek_services", lambda: services)
    view = app_placement.PlacementView(
        gpus=(), roles=(), unplaceable=(), manual=False, spec_json=None
    )
    assert app_placement._with_held(view) is view
    services.provider.held_by_role.assert_not_called()
