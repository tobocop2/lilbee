"""The fleet and its provider read the Config a library call binds, not the process config.

A Lilbee instance binds its own Config for each call. The planner and the routing
provider read it through the active config, so an instance with its own models plans
and serves those models.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from lilbee.core.config import Config, active_config, cfg, config_scope
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import planning
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.fleet.swap_manager import SwapGroup
from lilbee.providers.roles import WorkerRole
from lilbee.providers.routing_provider import RoutingProvider
from lilbee.providers.warm_progress import WarmLease

_INSTANCE_CHAT = "org/instance-chat/chat.gguf"
_INSTANCE_EMBED = "org/instance-embed/embed.gguf"


@pytest.fixture
def process_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the process config models that differ from the instance's."""
    monkeypatch.setattr(cfg, "chat_model", "org/process-chat/chat.gguf")
    monkeypatch.setattr(cfg, "embedding_model", "org/process-embed/embed.gguf")


def _instance_config() -> Config:
    update = {"chat_model": _INSTANCE_CHAT, "embedding_model": _INSTANCE_EMBED}
    return cfg.model_copy(update=update)


@pytest.mark.usefixtures("process_models")
@pytest.mark.parametrize(
    ("role", "process_ref", "instance_ref"),
    [
        (WorkerRole.CHAT, "org/process-chat/chat.gguf", _INSTANCE_CHAT),
        (WorkerRole.EMBED, "org/process-embed/embed.gguf", _INSTANCE_EMBED),
    ],
)
def test_the_planner_takes_each_role_model_from_the_bound_config(
    role: WorkerRole, process_ref: str, instance_ref: str
) -> None:
    assert planning._local_model_ref(role) == process_ref

    with config_scope(_instance_config()):
        assert planning._local_model_ref(role) == instance_ref


@pytest.mark.usefixtures("process_models")
def test_the_routing_provider_refuses_an_instance_with_no_embedding_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse_to_route(*_args: object) -> None:
        raise AssertionError("the provider routed the process embedding model")

    monkeypatch.setattr(RoutingProvider, "_announce", refuse_to_route)
    monkeypatch.setattr(RoutingProvider, "_pick_backend", refuse_to_route)
    instance = cfg.model_copy(update={"embedding_model": ""})

    with (
        config_scope(instance),
        pytest.raises(ProviderError, match="No embedding model is configured"),
    ):
        RoutingProvider().embed(["a sentence"])


def _record_chat_warm(provider: FleetProvider, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stand in for the engine calls of the chat warm; return the models it saw, in order."""
    seen: list[str] = []
    real_begin = provider._warm_tracker.begin

    def _begin(lease: WarmLease, label: str | None) -> None:
        seen.append(f"label:{label}")
        real_begin(lease, label)

    monkeypatch.setattr(provider._warm_tracker, "begin", _begin)
    monkeypatch.setattr(
        provider,
        "_prewarm_chat_weights",
        lambda: seen.append(f"prewarm:{active_config().chat_model}"),
    )
    monkeypatch.setattr(provider, "_warm_role_clients", lambda _role, _clients: False)
    return seen


@pytest.mark.usefixtures("process_models")
def test_the_warm_thread_reads_the_config_of_the_call_that_starts_the_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider = FleetProvider()
    provider._clients = {WorkerRole.CHAT: [object()]}  # type: ignore[dict-item]
    swap = SimpleNamespace(bound=False, running=True)
    provider._swaps = {SwapGroup.CHAT: swap}  # type: ignore[dict-item]
    seen = _record_chat_warm(provider, monkeypatch)
    monkeypatch.setattr(planning, "refresh_plan_devices", lambda _engines: None)
    monkeypatch.setattr(provider, "_engines", lambda: [])
    monkeypatch.setattr(provider, "_drain_stuck_groups", lambda _force, _owned: {})
    monkeypatch.setattr(provider, "_reload_dir", lambda: tmp_path)
    monkeypatch.setattr(provider, "_restart_changed", lambda *_args: [WorkerRole.CHAT])

    with config_scope(_instance_config()):
        provider.replan_fleet(wait=True)
    warm = provider._warm_thread
    assert warm is not None
    warm.join(timeout=5.0)

    assert not warm.is_alive()
    assert seen == [f"label:{_INSTANCE_CHAT}", f"prewarm:{_INSTANCE_CHAT}"]


@pytest.mark.fleet_warm_up
@pytest.mark.usefixtures("process_models")
def test_the_warm_up_reads_the_config_of_the_call_that_starts_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = FleetProvider()
    provider._clients = {WorkerRole.CHAT: [object()]}  # type: ignore[dict-item]
    seen = _record_chat_warm(provider, monkeypatch)
    monkeypatch.setattr(
        provider,
        "_run_fleet_work",
        lambda: seen.append(f"plan:{planning._local_model_ref(WorkerRole.CHAT)}"),
    )
    finished = threading.Event()
    monkeypatch.setattr(provider, "_finalize_warm_if_chat_never_ran", finished.set)

    with config_scope(_instance_config()):
        provider.warm_up_pool()

    assert finished.wait(timeout=5.0)
    assert seen == [
        f"label:{_INSTANCE_CHAT}",
        f"plan:{_INSTANCE_CHAT}",
        f"label:{_INSTANCE_CHAT}",
        f"prewarm:{_INSTANCE_CHAT}",
    ]
