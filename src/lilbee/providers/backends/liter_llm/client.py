"""Import and construct the liter-llm client."""

from __future__ import annotations

import functools
import ipaddress
from typing import Any

from lilbee.core.blocked_networks import CONNECT_BLOCKED_NETWORKS, IPV4_MULTICAST
from lilbee.core.client_text import for_client
from lilbee.providers.availability import PROVIDER_SDK_MISSING_MESSAGE
from lilbee.providers.base import ProviderError
from lilbee.providers.local_servers import local_server_for_key
from lilbee.providers.server_registry import is_loopback_url

# Seconds a single provider request may run. liter-llm has no unbounded default,
# so a long non-streaming generation needs an explicit ceiling.
_REQUEST_TIMEOUT_S = 600
# Retries after a failed request. A local server answers or is down, so a retry only
# repeats a long load; a hosted provider gets two (three attempts).
_LOCAL_SERVER_RETRIES = 0
_HOSTED_RETRIES = 2
# Any block list turns the proxy off. No model server listens on a multicast address.
_LOOPBACK_BLOCKED_NETWORKS = (IPV4_MULTICAST, ipaddress.ip_network("ff00::/8"))


def _require_sdk() -> Any:
    """Import ``liter_llm`` or raise a user-facing ProviderError with install steps."""
    try:
        import liter_llm
    except ImportError as exc:
        raise for_client(ProviderError(PROVIDER_SDK_MISSING_MESSAGE)) from exc
    return liter_llm


def _max_retries(model: str) -> int:
    """Return the retry count for a ``provider/model`` string: none for a local server."""
    provider = model.partition("/")[0]
    return _LOCAL_SERVER_RETRIES if local_server_for_key(provider) is not None else _HOSTED_RETRIES


def _blocked_networks(base_url: str | None, preset: bool) -> list[str] | None:
    """The networks a client refuses; a client that refuses any also uses no proxy."""
    if preset:
        return [str(n) for n in CONNECT_BLOCKED_NETWORKS]
    if base_url is not None and is_loopback_url(base_url):
        return [str(n) for n in _LOOPBACK_BLOCKED_NETWORKS]
    return None


@functools.lru_cache(maxsize=32)
def _client(model: str, base_url: str | None, api_key: str | None, preset: bool) -> Any:
    """Return the liter-llm client for one model, endpoint, key and kind of ref (cached).

    A *preset* client refuses to connect to a blocked network, so it never shares a client
    with a local server at the same address.
    """
    liter_llm = _require_sdk()
    options = liter_llm.ClientOptions(
        api_key=api_key or "",
        base_url=base_url,
        timeout_secs=_REQUEST_TIMEOUT_S,
        max_retries=_max_retries(model),
        model_hint=model,
        blocked_networks=_blocked_networks(base_url, preset),
    )
    return liter_llm.create_client_with_options(options)
