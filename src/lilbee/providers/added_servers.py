"""Whether a model ref of an added server can serve a role, and why not."""

from __future__ import annotations

from lilbee.providers import availability
from lilbee.providers.factory import sdk_library
from lilbee.providers.model_ref import ProviderModelRef, is_native_gguf_ref, parse_model_ref
from lilbee.providers.roles import WorkerRole
from lilbee.providers.server_registry import route_for

REASON_PROVIDERS_MISSING = "the providers extra isn't installed"
_REASON_NO_SERVER = "no added server is named '{server}'"
_REASON_ROLE = "the server '{server}' does not serve the {role} role"
_REASON_UNREACHABLE = "the server '{server}' is not reachable"
_REASON_NOT_LISTED = "the server '{server}' does not list the model '{model}'"


def added_server_ref(ref: str) -> ProviderModelRef | None:
    """*ref* parsed, when an added server is what it names; None for any other ref."""
    if "/" not in ref:
        return None
    parsed = parse_model_ref(ref)
    return parsed if parsed.is_preset else None


def server_refusal(ref: ProviderModelRef, role: WorkerRole) -> str | None:
    """Why the added server of *ref* cannot serve *role* with its model; None when it can.

    Asks the server for its models. The text names the server and never its address.
    """
    route = route_for(ref.provider)
    if route is None:
        return _REASON_NO_SERVER.format(server=ref.provider)
    if role not in route.roles:
        return _REASON_ROLE.format(server=route.name, role=role.value)
    if not availability.provider_sdk_available():
        return REASON_PROVIDERS_MISSING
    listed = sdk_library().list_models(route.base_url, route.api_key)
    if listed is None:
        return _REASON_UNREACHABLE.format(server=route.name)
    if ref.name not in listed:
        return _REASON_NOT_LISTED.format(server=route.name, model=ref.name)
    return None


def unadded_server_hint(ref: str) -> str | None:
    """The server a ref that resolves nowhere may have meant; None for a ref of a model file."""
    if "/" not in ref or "#" in ref or is_native_gguf_ref(ref) or not parse_model_ref(ref).is_local:
        return None
    return _REASON_NO_SERVER.format(server=ref.split("/", 1)[0])
