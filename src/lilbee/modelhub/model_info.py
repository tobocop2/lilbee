"""Public API for reading model architecture metadata for the configured models."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from lilbee.core.config import cfg
from lilbee.core.text import strip_control_characters
from lilbee.providers.folder_embed_width import read_folder_config

log = logging.getLogger(__name__)


@dataclass
class ModelArchInfo:
    """Architecture metadata for installed models."""

    chat_arch: str = "unknown"
    embed_arch: str = "unknown"
    vision_projector: str = "unknown"
    active_handler: str = "not loaded"


def get_model_architecture() -> ModelArchInfo:
    """Return architecture metadata for the currently configured models.

    Read on every call: the header reader caches by file, so a repeat read
    costs microseconds, and the chat handler follows the engine choice.
    Each reader degrades gracefully when its model is unset or unavailable.
    """
    return _read_vision_arch(_read_embed_arch(_read_chat_arch(ModelArchInfo())))


def _architecture(path: Path, read_header: Callable[[Path], dict[str, str] | None]) -> str:
    """The architecture of a model folder or weight file, or ``unknown``."""
    if path.is_dir():
        # A downloaded file supplies this text, and the screen prints it.
        found = strip_control_characters(str(read_folder_config(path).get("model_type") or ""))
    else:
        header = read_header(path) or {}
        found = strip_control_characters(header.get("architecture") or "")
    return found or "unknown"


def _read_chat_arch(info: ModelArchInfo) -> ModelArchInfo:
    """Read the chat architecture from the model and the handler from the chat engine."""
    try:
        from lilbee.app.engine_choice import resolve_engines
        from lilbee.providers.engine_params import resolve_model_path
        from lilbee.providers.fleet.engines.llama import LLAMA
        from lilbee.providers.roles import WorkerRole

        path = resolve_model_path(cfg.chat_model)
        engine = resolve_engines(cfg).for_role(WorkerRole.CHAT).adapter
        info.active_handler = engine.request_profile(WorkerRole.CHAT).label
        info.chat_arch = _architecture(path, LLAMA.model_meta)
    except Exception:
        log.debug("Failed to read chat model architecture", exc_info=True)
    return info


def _read_embed_arch(info: ModelArchInfo) -> ModelArchInfo:
    """Read the architecture of the embedding model."""
    try:
        from lilbee.providers.engine_params import resolve_model_path
        from lilbee.providers.gguf_meta import read_gguf_metadata

        path = resolve_model_path(cfg.embedding_model)
        info.embed_arch = _architecture(path, read_gguf_metadata)
    except Exception:
        log.debug("Failed to read embedding model architecture", exc_info=True)
    return info


def _read_vision_arch(info: ModelArchInfo) -> ModelArchInfo:
    """Read vision projector type from GGUF metadata for ``cfg.vision_model``.

    Reads the vision model name from the global ``cfg`` singleton (same
    pattern as :func:`_read_chat_arch` / :func:`_read_embed_arch`) rather
    than taking it as a parameter. The chat model is never inspected for
    vision capability here: role separation is explicit. Returns the
    input unchanged when no vision model is configured.
    """
    if not cfg.vision_model:
        return info
    try:
        from lilbee.providers.engine_params import resolve_model_path
        from lilbee.providers.gguf_meta import (
            find_mmproj_for_model,
            read_mmproj_projector_type,
            starts_with_gguf_magic,
        )

        path = resolve_model_path(cfg.vision_model)
        if not starts_with_gguf_magic(path):
            return info
        mmproj = find_mmproj_for_model(path)
        proj_type = read_mmproj_projector_type(mmproj)
        info.vision_projector = proj_type or "unknown"
    except Exception:
        log.debug("Failed to read vision projector type", exc_info=True)
    return info
