"""The weight format and engine that a model download names on every surface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from lilbee.app.engine_choice import refusal_for
from lilbee.app.engine_service import EngineReads, format_engine, hub_declared, saved_engine
from lilbee.catalog.query import reclassify_by_name
from lilbee.catalog.refs import (
    canonical_ref,
    is_bare_hf_repo,
    model_format,
    without_format,
)
from lilbee.catalog.runnable import TASK_ROLE
from lilbee.catalog.types import DeclaredArch, ModelFormat, ModelSource, ModelTask
from lilbee.core.config import cfg
from lilbee.modelhub.registry import ModelRegistry
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import (
    INSTALL_DEPENDENT_FORMATS,
    installed_engines,
    shipped_adapter,
)
from lilbee.providers.roles import WorkerRole

_SEPARATOR: Final = " · "
FORMAT_NAMES: Final[dict[ModelFormat, str]] = {
    ModelFormat.GGUF: "GGUF",
    ModelFormat.MLX: "MLX",
    ModelFormat.OPENVINO: "OpenVINO",
    ModelFormat.SAFETENSORS: "safetensors",
    ModelFormat.XDNA: "XDNA",
}


@dataclass(frozen=True)
class DownloadTarget:
    """What a native download fetches, and the engine that runs it (None when none does)."""

    format: ModelFormat
    engine: str | None

    def label(self, name: str) -> str:
        """*name* followed by the format and, when an engine loads it, the engine."""
        return _SEPARATOR.join(p for p in (name, FORMAT_NAMES[self.format], self.engine) if p)

    def wire_fields(self) -> dict[str, str | None]:
        """The ``format`` and ``engine`` fields of a pull event or result."""
        return {"format": self.format, "engine": self.engine}


def download_target(
    ref: str,
    role: WorkerRole | None = None,
    reads: EngineReads | None = None,
    declared: DeclaredArch | None = None,
) -> DownloadTarget:
    """The target of *ref*: the engine saved for it, else the one that serves *role*.

    With no *role*, the role is the one a pull installs *ref* as. A bare GGUF repo
    also takes the engine saved for its installed file. *declared* is what a catalog row
    states, for a model that is not on disk. A saved engine that cannot run it is not named.
    """
    ref = canonical_ref(ref)
    registry = ModelRegistry(cfg.models_dir)
    installed = ref
    # Only a GGUF ref with no file names one, and the lookup reads every manifest.
    if model_format(ref) is ModelFormat.GGUF and is_bare_hf_repo(ref):
        installed = registry.installed_ref_for_repo(ref) or ref
    role_of_pull = role or _pull_role(registry, installed)
    saved = saved_engine(ref) or saved_engine(installed)
    if saved is not None and not _can_run(ref, saved, role_of_pull, declared):
        saved = None
    engine = saved or format_engine(ref, reads, role_of_pull, declared)[0]
    return DownloadTarget(model_format(ref), engine)


def _can_run(ref: str, name: str, role: WorkerRole | None, declared: DeclaredArch | None) -> bool:
    """False when the engine *name* does not list the architecture of *ref*."""
    adapter = shipped_adapter(name)
    if adapter is None:
        return True
    installed = installed_engines()
    return not refusal_for(cfg, ref, EngineName(name), role, installed, declared)


def pull_target(ref: str) -> DownloadTarget:
    """The target of a pull of *ref*, asking the Hub for the architecture of a new folder model."""
    ref = canonical_ref(ref)
    declared = None
    fmt = model_format(ref)
    if fmt in INSTALL_DEPENDENT_FORMATS and not ModelRegistry(cfg.models_dir).is_installed(ref):
        declared = hub_declared(without_format(ref), fmt)
    return download_target(ref, declared=declared)


def _pull_role(registry: ModelRegistry, ref: str) -> WorkerRole | None:
    """The role of *ref*: its installed task, else the task that its name gives."""
    manifest = registry.get_manifest(ref)
    named = ModelTask(reclassify_by_name(without_format(ref), ModelTask.CHAT))
    task = manifest.task if manifest else named
    return TASK_ROLE.get(task) if task else None


def describe_download(ref: str) -> str:
    """The quoted *ref* with its format and engine, for a sentence about its download."""
    return pull_target(ref).label(f"'{ref}'")


def pull_wire_fields(ref: str, source: ModelSource) -> dict[str, str | None]:
    """The wire fields of a pull from *source*; a remote server's model names neither."""
    if source is not ModelSource.NATIVE:
        return {}
    return pull_target(ref).wire_fields()
