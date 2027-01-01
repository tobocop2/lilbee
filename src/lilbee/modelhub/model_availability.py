"""The one check that a model ref names a model lilbee can use now."""

from __future__ import annotations

from lilbee.catalog.refs import canonical_ref, first_file_ref, is_bare_hf_repo
from lilbee.catalog.types import KeyStatus
from lilbee.core.client_text import for_client
from lilbee.core.remedy import Step, remedy
from lilbee.modelhub.role_validator import is_registry_ref
from lilbee.providers.added_servers import (
    added_server_ref,
    server_refusal,
    unadded_server_hint,
)
from lilbee.providers.base import LLMProvider
from lilbee.providers.key_check import provider_api_key_in_use, provider_key_status
from lilbee.providers.local_servers import LocalServerSpec, local_server_for_key
from lilbee.providers.model_ref import (
    listing_contains,
    matching_listed_ref,
    parse_model_ref,
    sole_listed_ref,
)
from lilbee.providers.roles import WorkerRole
from lilbee.providers.sdk_backend import PROVIDER_API_KEY_FIELD


def _resolve_via_available_repo(model: str, available: set[str]) -> str | None:
    """Resolve a bare ``hf_repo`` to whichever quant of it *available* lists.

    The first quant by name, so the pick is deterministic when several are installed.
    """
    return first_file_ref(model, available) if is_bare_hf_repo(model) else None


def _resolve_via_parse(model: str, available: set[str]) -> str | None:
    """Resolve a hosted ref against *available*.

    The backend lists hosted models under bare names while selections carry the
    routing prefix. When the bare name is visible, return the prefixed ref so it
    keeps provider routing instead of falling through to the native check.
    """
    try:
        parsed = parse_model_ref(model)
    except ValueError:
        return None
    return model if listing_contains(parsed, available, fold=False) else None


def _local_server_of(model: str) -> LocalServerSpec | None:
    """The local server that *model* names, or None for any other model."""
    try:
        return local_server_for_key(parse_model_ref(model).provider)
    except ValueError:
        return None


def _resolve_on_server(model: str, server: LocalServerSpec, provider: LLMProvider) -> str | None:
    """The ref of *model* as *server* spells it, or None when it lists no such name."""
    names = provider.list_models(server=server)
    # A listed name can itself start with the prefix, so each one gets it.
    refs = {server.qualify(server.normalize_name(name)) for name in names}
    return matching_listed_ref(model, refs) or sole_listed_ref(parse_model_ref(model), refs)


def _resolve_native_or_hosted(model: str, provider: LLMProvider) -> str | None:
    """The installed or hosted form of *model*, or None when nothing holds it."""
    # A usable key answers for a hosted model, so no local server is asked about it.
    if hit := _resolve_via_provider_key(model):
        return hit
    available = set(provider.list_models())
    return (
        matching_listed_ref(model, available)
        or _resolve_via_available_repo(model, available)
        or _resolve_via_parse(model, available)
        or _resolve_other_spelling(model, available)
    )


def _resolve_other_spelling(model: str, available: set[str]) -> str | None:
    """The listed form of a remote ref that only one listed name spells in another way."""
    try:
        parsed = parse_model_ref(model)
    except ValueError:
        return None
    if not parsed.is_remote:
        return None
    prefix = model.partition("/")[0] + "/"
    refs = {name if name.startswith(prefix) else prefix + name for name in available}
    return sole_listed_ref(parsed, refs)


def _resolve_via_provider_key(model: str) -> str | None:
    """Accept an API-provider-prefixed ref when that provider's key is set and not rejected.

    Frontier models surface through ``discover_api_models``, not the default
    ``list_models()``, so they never appear in *available*. With a usable key,
    the SDK routes the ref (and validates the model name at call time).
    """
    try:
        parsed = parse_model_ref(model)
    except ValueError:
        return None
    if parsed.is_api and provider_key_status(parsed.provider) is KeyStatus.READY:
        return model
    return None


def model_fix(ref: str) -> str:
    """The action that makes the set model *ref* available again; it asks no server."""
    if is_registry_ref(ref):
        # A two-part ref can also name a model of a server that is no longer added.
        return "Pull it, or add its server again" if unadded_server_hint(ref) else "Pull it"
    parsed = parse_model_ref(ref)
    if not parsed.is_api:
        return "Start the server that holds it and load the model there"
    field = PROVIDER_API_KEY_FIELD.get(parsed.provider, "the API key")
    if provider_api_key_in_use(parsed.provider) is None:
        return f"Set {field} to a valid API key"
    return f"Check {field} and the model name"


def embedder_step(ref: str) -> str:
    """The step that clears an embedding model that is set and not available."""
    step = remedy(Step.USE_ROLE_MODEL, "'lilbee use-embedder <ref>'")
    return f"{model_fix(ref)}, or set another embedding model with " + step + "."


def require_available_model(model: str, role: WorkerRole, provider: LLMProvider) -> str:
    """Return the installed-and-routable form of *model*, or raise."""
    not_available = for_client(
        ValueError(f"Model '{model}' is not available. Pull it first or check the name.")
    )
    if not model:
        raise not_available
    model = canonical_ref(model)
    server_ref = added_server_ref(model)
    if server_ref is not None:
        reason = server_refusal(server_ref, role)
        if reason is not None:
            raise for_client(ValueError(f"Model '{model}' is not available: {reason}."))
        return model
    server = _local_server_of(model)
    if server is None:
        hit = _resolve_native_or_hosted(model, provider)
    else:
        hit = _resolve_on_server(model, server, provider)
    if hit is None:
        if is_registry_ref(model):
            raise not_available
        step = f"{model_fix(model)}, or check the name."
        raise for_client(ValueError(f"Model '{model}' is not available. {step}"))
    return hit
