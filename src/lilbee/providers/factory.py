"""Factory for creating LLM provider instances."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never

from lilbee.core.client_text import for_client
from lilbee.core.config.enums import LlmProvider
from lilbee.providers import availability
from lilbee.providers.base import ProviderError

if TYPE_CHECKING:
    from lilbee.core.config import Config
    from lilbee.providers.base import LLMProvider
    from lilbee.providers.roles import ChatModelAdopt
    from lilbee.providers.sdk_backend import LlmSdkBackend
    from lilbee.providers.sdk_llm_provider import SdkLLMProvider

__all__ = ["SdkLibrary", "create_provider", "create_sdk_provider", "sdk_library"]


@dataclass(frozen=True)
class SdkLibrary:
    """The client library behind the SDK backend."""

    dist: str
    """Distribution name, as package metadata lists it."""
    module: str
    """Top-level import name."""
    create_backend: Callable[[], LlmSdkBackend]
    """Builds a new backend over the library."""
    list_models: Callable[[str, str | None], list[str] | None]
    """The model ids a server at a base URL lists; None when it gives no list."""


def sdk_library() -> SdkLibrary:
    """Return the client library's names and backend builder, importing nothing heavy."""
    # heavy: setup.py imports this module at CLI startup; the backend package
    # defers its backend module and the library to create_backend
    from lilbee.providers.backends.liter_llm import (
        SDK_DIST,
        SDK_MODULE,
        create_sdk_backend,
        list_server_models,
    )

    return SdkLibrary(
        dist=SDK_DIST,
        module=SDK_MODULE,
        create_backend=create_sdk_backend,
        list_models=list_server_models,
    )


def create_sdk_provider() -> SdkLLMProvider:
    """Return a new provider over the SDK backend, for remote and API models."""
    from lilbee.providers.sdk_llm_provider import SdkLLMProvider

    return SdkLLMProvider(sdk_library().create_backend())


def create_provider(
    config: Config,
    *,
    hold_warm: bool = False,
    config_refresh: Callable[[], None] | None = None,
    held_writes: Callable[[], Mapping[str, object]] | None = None,
    followed_keys: Callable[[], frozenset[str]] | None = None,
    adopt_chat_model: ChatModelAdopt | None = None,
) -> LLMProvider:
    """Create a new LLM provider instance from the given config.

    *hold_warm* marks the provider as serving an interactive session, so a local
    fleet bound to that session keeps its weights resident instead of
    idle-unloading for as long as the session owns the process (a fleet shared
    with other users, or kept warm, outlives it and keeps its idle window).
    Irrelevant to a remote provider, which has no local engine to hold.
    *config_refresh* takes config.toml changes now; the local engine runs it
    before it retries a call on an engine that went away. *held_writes* names the
    held keys config.toml changed during this run; the local engine asks it before
    it starts a private fleet beside one it cannot bind. *followed_keys* names the
    fleet reload keys this process takes from config.toml; the local engine records
    them on the fleets it plans. *adopt_chat_model* names a chat model that a request
    loaded on the config; the local engine calls it when the model has loaded.
    """
    match config.llm_provider:
        case LlmProvider.AUTO:
            # circular: routing_provider -> factory via create_sdk_provider
            from lilbee.providers.routing_provider import RoutingProvider

            return RoutingProvider(
                hold_warm=hold_warm,
                config_refresh=config_refresh,
                held_writes=held_writes,
                followed_keys=followed_keys,
                adopt_chat_model=adopt_chat_model,
            )

        case LlmProvider.REMOTE:
            if not availability.provider_sdk_available():
                raise for_client(ProviderError(availability.PROVIDER_SDK_MISSING_MESSAGE))
            return create_sdk_provider()

    assert_never(config.llm_provider)  # pragma: no cover
