"""The weight format and engine that a model download names on every surface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from lilbee.app.engine_service import EngineReads, format_engine, saved_engine
from lilbee.catalog.query import reclassify_by_name
from lilbee.catalog.refs import canonical_ref, is_bare_hf_repo, model_format, without_format
from lilbee.catalog.runnable import TASK_ROLE
from lilbee.catalog.types import ModelFormat, ModelSource, ModelTask
from lilbee.core.config import cfg
from lilbee.modelhub.registry import ModelRegistry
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
    ref: str, role: WorkerRole | None = None, reads: EngineReads | None = None
) -> DownloadTarget:
    """The target of *ref*: the engine saved for it, else the one that serves *role*.

    With no *role*, the role is the one a pull installs *ref* as. A bare GGUF repo
    also takes the engine saved for its installed file.
    """
    ref = canonical_ref(ref)
    registry = ModelRegistry(cfg.models_dir)
    installed = ref
    # Only a GGUF ref with no file names one, and the lookup reads every manifest.
    if model_format(ref) is ModelFormat.GGUF and is_bare_hf_repo(ref):
        installed = registry.installed_ref_for_repo(ref) or ref
    engine = (
        saved_engine(ref)
        or saved_engine(installed)
        or format_engine(ref, reads, role or _pull_role(registry, installed))[0]
    )
    return DownloadTarget(model_format(ref), engine)


def _pull_role(registry: ModelRegistry, ref: str) -> WorkerRole | None:
    """The role of *ref*: its installed task, else the task that its name gives."""
    manifest = registry.get_manifest(ref)
    if manifest is None:
        task = ModelTask(reclassify_by_name(without_format(ref), ModelTask.CHAT))
    else:
        task = manifest.task
    return TASK_ROLE.get(task)


def describe_download(ref: str) -> str:
    """The quoted *ref* with its format and engine, for a sentence about its download."""
    return download_target(ref).label(f"'{ref}'")


def pull_wire_fields(ref: str, source: ModelSource) -> dict[str, str | None]:
    """The wire fields of a pull from *source*; a remote server's model names neither."""
    if source is not ModelSource.NATIVE:
        return {}
    return download_target(ref).wire_fields()
