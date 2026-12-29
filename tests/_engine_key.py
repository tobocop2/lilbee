"""A fixed engine key for tests that render a llama-swap config."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from lilbee.providers.fleet.engine_key import NO_KEY_OPTION, EngineKey, KeyOption
from lilbee.providers.fleet.launch import InstanceLaunch

KEY = "test-engine-key"
KEY_FILE: Any = PurePosixPath("/engine/state/llama-swap-fleet.key.7")


def key_for(
    launches: Iterable[InstanceLaunch],
    option: KeyOption = NO_KEY_OPTION,
    *,
    options: Mapping[str, KeyOption] | None = None,
    file: Path = KEY_FILE,
) -> EngineKey:
    """The key of *launches*; each server reads it by *option*, or by its row in *options*."""
    given = options or {}
    return EngineKey(KEY, file, {ln.model_id: given.get(ln.model_id, option) for ln in launches})
