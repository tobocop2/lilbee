"""The fleet and its provider read the Config a library call binds, not the process config.

A Lilbee instance binds its own Config for each call. The planner and the routing
provider read it through the active config, so an instance with its own models plans
and serves those models.
"""

from __future__ import annotations

import pytest

from lilbee.core.config import Config, cfg, config_scope
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import planning
from lilbee.providers.roles import WorkerRole
from lilbee.providers.routing_provider import RoutingProvider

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
