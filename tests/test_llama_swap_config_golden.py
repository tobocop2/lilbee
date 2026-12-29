"""The llama-swap config of the llama.cpp adapter equals the recorded golden."""

from __future__ import annotations

import json
import sys
from pathlib import Path, PurePosixPath

import pytest

from lilbee.providers.fleet import adapters
from lilbee.providers.fleet.engines.base import LaunchRequest
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.readback import engine_log_of
from lilbee.providers.fleet.swap_config import build_swap_config
from tests._engine_key import key_for
from tests._llama_swap_scenario import (
    BASE_PORT,
    BINARY,
    CONFIGS,
    LOG_DIR,
    LOG_DIRS,
    THREADS,
    members,
)

# The text recorded for the same model set, one string per config. Both entries give
# every member an engine log, as production does; the swap entry has one group per
# launch. The scenario binary prints no help text, so every optional flag is written.
GOLDEN = Path(__file__).parent / "llama_swap_config_main_golden.json"


def _launches() -> list[InstanceLaunch]:
    """The launches the adapter builds for the model set, each argv from the adapter."""
    launches = []
    for member in members():
        spec = LLAMA.role_spec(member.role, member.rerank_mode, member.meta)
        argv = LLAMA.launch_argv(spec, LaunchRequest(binary=BINARY, **member.argv))
        launches.append(
            InstanceLaunch(
                role=member.role,
                argv=argv,
                env_overrides=dict(member.env),
                model=member.argv["model_path"].name,
                weights_bytes=member.weights_bytes,
                replica=member.replica,
                rerank_mode=member.rerank_mode,
            )
        )
    return launches


@pytest.fixture(autouse=True)
def _fixed_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapters, "engine_thread_count", lambda: THREADS)


def test_the_model_set_covers_every_role_and_a_replica() -> None:
    launches = _launches()
    assert {launch.role.value for launch in launches} == {"chat", "embed", "rerank", "vision"}
    assert {launch.model_id for launch in launches} >= {"embed-0", "embed-1"}


def test_every_config_has_a_golden() -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert CONFIGS
    assert set(golden) == set(CONFIGS)


def test_the_scenario_paths_render_the_same_on_every_host() -> None:
    paths = [BINARY, LOG_DIR]
    for member in members():
        paths += [value for value in member.argv.values() if isinstance(value, PurePosixPath)]
    assert len(paths) > 2
    assert {type(path) for path in paths} == {PurePosixPath}


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_the_config_is_byte_identical_to_the_golden(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    launches = _launches()
    ports = {launch.model_id: BASE_PORT + i for i, launch in enumerate(launches)}
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    log_dir = LOG_DIRS.get(name)
    engine_logs = {}
    if log_dir is not None:
        engine_logs = {
            launch.model_id: path
            for launch in launches
            if (path := engine_log_of(LLAMA, launch, log_dir)) is not None
        }
    with monkeypatch.context() as patched:
        patched.setattr(sys, "platform", "linux")  # the golden text has POSIX quoting
        patched.setattr(sys, "executable", "/engine/python")  # runs the launch gate
        rendered = build_swap_config(
            launches,
            ports,
            engine_logs=engine_logs,
            key=key_for(launches, LLAMA.key_option),
            **CONFIGS[name],
        )
    assert rendered == golden[name]
