"""The weight format and engine that a model download names on every surface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from lilbee.app.engine_service import EngineReads, format_engine, saved_engine
from lilbee.catalog.refs import canonical_ref, model_format
from lilbee.catalog.types import ModelFormat, ModelSource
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
        return {"format": self.format.value, "engine": self.engine}


def download_target(
    ref: str, role: WorkerRole | None = None, reads: EngineReads | None = None
) -> DownloadTarget:
    """The target of *ref*: the engine saved for it, else the one the format picker shows."""
    ref = canonical_ref(ref)
    engine = saved_engine(ref) or format_engine(ref, reads, role)[0]
    return DownloadTarget(model_format(ref), engine)


def describe_download(ref: str) -> str:
    """The quoted *ref* with its format and engine, for a sentence about its download."""
    return download_target(ref).label(f"'{ref}'")


def pull_wire_fields(ref: str, source: ModelSource) -> dict[str, str | None]:
    """The wire fields of a pull from *source*; a remote server's model names neither."""
    if source is not ModelSource.NATIVE:
        return {}
    return download_target(ref).wire_fields()
