"""Architecture compatibility classification for catalog entries."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from huggingface_hub import hf_hub_url
from huggingface_hub.utils import HFValidationError

from lilbee.catalog.header_probe import ExpertLayout, GgufHeader, header_layout, probe_header
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.refs import (
    WILDCARD,
    gguf_filename_from_ref,
    hf_repo_from_ref,
    is_gguf_filename,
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


_LAYOUT_PROBE_CAP = 24
_LAYOUT_PROBE_DEADLINE_S = 10.0
LAYOUT_PROBE_WORKERS = 8


def is_probeable_file(filename: str) -> bool:
    """True when *filename* names one concrete GGUF file whose header can be read."""
    return is_gguf_filename(filename) and WILDCARD not in filename


class LayoutProbes:
    """Expert layouts of GGUF files, from the client cache or at most *cap* header probes.

    No probe starts after *deadline_s*. A file that is not read, or is not a concrete
    GGUF file name, reads UNKNOWN. Every layout read, an unreadable one too, is cached per
    repo and file name.
    """

    def __init__(
        self,
        hf_client: HfClient,
        *,
        cap: int = _LAYOUT_PROBE_CAP,
        deadline_s: float = _LAYOUT_PROBE_DEADLINE_S,
    ) -> None:
        self._hf_client = hf_client
        self._probes_left = cap
        self._deadline = time.monotonic() + deadline_s
        self._lock = threading.Lock()

    def layout(self, repo: str, filename: str) -> ExpertLayout:
        """The layout of *filename* in *repo*."""
        if not is_probeable_file(filename):
            return ExpertLayout.UNKNOWN
        cached = self._hf_client.get_cached_layout(repo, filename)
        if cached is not None:
            return cached
        if not self._take_probe():
            return ExpertLayout.UNKNOWN
        layout = header_layout(file_header(repo, filename))
        self._hf_client.cache_layout(repo, filename, layout)
        return layout

    def of_model(self, model: CatalogModel) -> ExpertLayout:
        """The layout of the entry file of *model*."""
        return self.layout(model.hf_repo, model.gguf_filename)

    def prefetch(self, files: Iterable[tuple[str, str]]) -> None:
        """Read the layout of every (repo, file name) pair, a few probes at a time."""
        with ThreadPoolExecutor(max_workers=LAYOUT_PROBE_WORKERS) as pool:
            list(pool.map(lambda pair: self.layout(*pair), dict.fromkeys(files)))

    def _take_probe(self) -> bool:
        with self._lock:
            if self._probes_left <= 0 or time.monotonic() > self._deadline:
                return False
            self._probes_left -= 1
            return True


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
