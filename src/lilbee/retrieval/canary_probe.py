"""The canary probe of a store: it embeds canaries with the configured embedder."""

from __future__ import annotations

import uuid
from urllib.parse import urlsplit

from lilbee.core.config import Config
from lilbee.data.store.canary import CanaryProbe
from lilbee.modelhub.registry import ModelRegistry
from lilbee.providers.base import ProviderError
from lilbee.providers.engine_params import resolve_model_path
from lilbee.providers.fleet.binary import binary_signature, engine_build_id
from lilbee.providers.model_ref import parse_model_ref
from lilbee.providers.server_registry import route_for
from lilbee.retrieval.embedder import Embedder

# A remote embedder has no build to name, so each process names it afresh and checks once.
_PROCESS_TOKEN = uuid.uuid4().hex


def _origin_and_path(url: str) -> str:
    """The scheme, host, port and path of *url*: no login, query or fragment can enter a trigger."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}{parts.path}"


def _engine_identity(config: Config) -> tuple[str, str] | None:
    """The build that embeds, and the suffix naming an engine other than llama.cpp.

    None when that engine has no server.
    """
    from lilbee.app.engine_choice import resolve_engines
    from lilbee.providers.fleet.engines.base import EngineName
    from lilbee.providers.fleet.engines.choice import ADAPTERS
    from lilbee.providers.roles import WorkerRole

    name = resolve_engines(config, (WorkerRole.EMBED,)).choices[WorkerRole.EMBED].name
    if name is None or name == EngineName.LLAMA:
        return engine_build_id(), ""
    try:
        binary = ADAPTERS[name].binary()
    except ProviderError:
        return None
    return f"{binary}@{binary_signature(binary)}", f"|engine={name}"


def _local_trigger(config: Config, registry: ModelRegistry) -> str | None:
    """The trigger of an embedder that runs here: its engine build and its model file."""
    try:
        path = resolve_model_path(config.embedding_model, registry)
        stat = path.stat()
    except (ProviderError, OSError):
        return None
    engine = _engine_identity(config)
    if engine is None:
        return None
    build, suffix = engine
    return f"{build}|{path}@{stat.st_size}-{stat.st_mtime_ns}{suffix}"


def embedder_trigger(config: Config, registry: ModelRegistry) -> str | None:
    """Name the engine build and the model file that embed, or the process for a remote embedder.

    A preset embedder also names the preset and its URL, so an edit of the URL changes the trigger.
    """
    model = config.embedding_model
    if not model:
        return None
    ref = parse_model_ref(model)
    if ref.is_preset:
        route = route_for(ref.provider)
        if route is None:
            return None
        return f"process:{_PROCESS_TOKEN}:{route.name}@{_origin_and_path(route.base_url)}:{model}"
    if ref.is_remote:
        return f"process:{_PROCESS_TOKEN}:{model}"
    return _local_trigger(config, registry)


def canary_probe(config: Config, embedder: Embedder, registry: ModelRegistry) -> CanaryProbe:
    """The probe for a store whose vectors *embedder* makes."""
    return CanaryProbe(
        embed=embedder.embed_batch, trigger=lambda: embedder_trigger(config, registry)
    )
