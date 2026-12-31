"""Architecture compatibility classification for catalog entries."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from huggingface_hub import hf_hub_url
from huggingface_hub.utils import HFValidationError

from lilbee.catalog.header_probe import GgufHeader, probe_header
from lilbee.catalog.refs import (
    WILDCARD,
    gguf_filename_from_ref,
    hf_repo_from_ref,
    is_native_gguf_shape,
)
from lilbee.catalog.types import DeclaredArch, ModelCompat, ModelFormat
from lilbee.core.client_text import ClientFacing

if TYPE_CHECKING:
    from lilbee.catalog.hf_client import HfClient
    from lilbee.providers.fleet.engines.base import EngineAdapter
    from lilbee.providers.fleet.host_caps import HostCaps
    from lilbee.providers.roles import WorkerRole


def lists(
    engine: EngineAdapter, declared: DeclaredArch, role: WorkerRole | None, host: HostCaps
) -> bool:
    """True when *engine* lists *declared*, or has no set or nothing stated to compare."""
    known = engine.arch_set(declared.format, role, host)
    if known is None:
        return True
    stated = declared.names(known.key)
    return not stated or bool(known.names & stated)


def candidates(
    engines: Iterable[EngineAdapter], fmt: ModelFormat, role: WorkerRole | None
) -> list[EngineAdapter]:
    """The engines that load *fmt* and, when *role* is known, serve it for that format."""
    # circular: the engine modules import the catalog
    from lilbee.providers.fleet.engines.base import serves
    from lilbee.providers.fleet.engines.choice import refuses_format_for_role

    return [
        engine
        for engine in engines
        if fmt in engine.formats
        and (
            role is None
            or (serves(engine, role) and not refuses_format_for_role(engine.name, role, fmt))
        )
    ]


def classify(
    declared: DeclaredArch,
    role: WorkerRole | None,
    engines: Iterable[EngineAdapter],
    host: HostCaps,
) -> ModelCompat:
    """The verdict on *declared* across *engines*, the engines that can run on *host*."""
    able = candidates(engines, declared.format, role) if declared.stated else []
    if not able:
        return ModelCompat.UNKNOWN
    if any(lists(engine, declared, role, host) for engine in able):
        return ModelCompat.SUPPORTED
    return ModelCompat.UNSUPPORTED


def listed_names(
    declared: DeclaredArch,
    role: WorkerRole | None,
    engines: Iterable[EngineAdapter],
    host: HostCaps,
) -> frozenset[str]:
    """Every architecture that a candidate engine for *declared* lists."""
    sets = (
        e.arch_set(declared.format, role, host) for e in candidates(engines, declared.format, role)
    )
    return frozenset().union(*(known.names for known in sets if known is not None))


def resolve_arch_for_pull(ref: str, hf_client: HfClient) -> str:
    """Resolve general.architecture for *ref*: cache hit > Range-GET probe > empty (UNKNOWN).

    ``probe_header`` returns empty fields on any failure (network, non-200, parse),
    so an empty result means "undetermined", never a real verdict. Only a non-empty
    arch is cached; otherwise a transient probe failure would be cached permanently
    and disable the unsupported-arch guard for this ref on every later pull.
    """
    cached = hf_client.get_cached_arch(ref)
    if cached is not None:
        return cached
    url = _resolve_blob_url(ref)
    if not url:
        return ""
    arch = probe_header(url).architecture
    if arch:
        hf_client.cache_arch(ref, arch)
    return arch


def file_header(hf_repo: str, filename: str) -> GgufHeader:
    """The GGUF header of one repo file, empty when it cannot be read.

    An unreadable header is not a verdict: every field stays empty, which reads
    as "a model of undetermined architecture" so an offline or gated repo
    resolves the way it did before the probe existed.
    """
    try:
        url = hf_hub_url(hf_repo, filename)
    except (HFValidationError, ValueError):
        return GgufHeader()
    return probe_header(url)


def _resolve_blob_url(ref: str) -> str:
    """Return a probable .gguf blob URL for *ref*, or empty string if unresolvable.

    lilbee's canonical native refs are slash-delimited ``<org>/<repo>/<file>.gguf``
    (the filename may add subdirs for a quant), so the repo and filename are split
    on that shape; an ollama-style ``repo:tag`` ref is split on the colon.
    """
    if is_native_gguf_shape(ref):
        repo, filename = hf_repo_from_ref(ref), gguf_filename_from_ref(ref)
    elif ":" in ref:
        repo, filename = ref.split(":", 1)
    else:
        repo, filename = ref, ""
    if not filename or WILDCARD in filename:
        return ""
    try:
        return hf_hub_url(repo, filename)
    except (HFValidationError, ValueError):
        return ""


class UnsupportedArchError(ClientFacing, Exception):
    """Raised when no engine that can run here lists a model's architecture."""

    def __init__(self, ref: str, architecture: str, supported: frozenset[str]) -> None:
        self.ref = ref
        self.architecture = architecture
        self.supported = supported
        super().__init__(
            f"Model '{ref}' uses architecture {architecture!r}, "
            "which no engine on this computer supports."
        )


class UnsupportedQuantError(ClientFacing, RuntimeError):
    """Raised when a GGUF's tensors carry a type the bundled engine cannot decode.

    A RuntimeError so every pull surface renders it the way it already renders a
    failed pull. Unlike an unsupported architecture there is no preflight route
    and no list of accepted types to offer, so there is nothing structured for a
    client to read beyond the message.
    """

    def __init__(self, ref: str, quant: str) -> None:
        self.ref = ref
        self.quant = quant
        super().__init__(
            f"Model '{ref}' is quantized as {quant}, which this lilbee build cannot load. "
            "Pass --allow-unsupported to download it anyway."
        )
