"""The llama-swap config changes only together with SWAP_CONFIG_REVISION.

A peer binds an engine only when its pin, which holds the revision, matches. A change to what
the writer renders without a new revision lets a peer adopt an engine launched under the old
config. The snapshot holds the full config for a fixed launch set, with the
revision it was recorded at. To update it, raise SWAP_CONFIG_REVISION in swap_config.py, then run

    UPDATE_SWAP_CONFIG_SNAPSHOT=1 uv run pytest tests/test_swap_config_revision.py

The update refuses to write when the revision and the config moved apart, and when CI is set.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any

import pytest

from lilbee.providers.fleet import card_scope
from lilbee.providers.fleet.engines.choice import discover_adapters
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.swap_config import SWAP_CONFIG_REVISION, build_swap_config
from lilbee.providers.roles import WorkerRole
from tests._engine_key import key_for

SNAPSHOT = Path(__file__).parent / "swap_config_revision_snapshot.json"
_UPDATE_VAR = "UPDATE_SWAP_CONFIG_SNAPSHOT"
_CI_VAR = "CI"
_BASE_PORT = 5900
_LOG_DIR = PurePosixPath("/engine/logs")
_LOCK_DIR = Path("/engine/launch-locks")
_PYTHON = "/engine/python"


def _launches() -> list[InstanceLaunch]:
    """Two launches with env and residency classes, then one per engine adapter.

    Each adapter launch carries that adapter's swap_extras, so a key or value an engine
    adds to its model entry is in the snapshot, and the way its server reads the key too.
    """
    chat = InstanceLaunch(
        role=WorkerRole.CHAT,
        replica=0,
        argv=["/engine/llama-server", "--model", "/m/chat.gguf"],
        env_overrides={"CUDA_VISIBLE_DEVICES": "0,1"},
        model="chat",
        swap_class="chat",
    )
    embed = InstanceLaunch(
        role=WorkerRole.EMBED,
        replica=0,
        argv=["/engine/llama-server", "--embeddings", "--memory"],
        env_overrides={},
        model="embed",
        swap_class="embed",
    )
    launches = [chat, embed]
    for name, adapter in discover_adapters().items():
        launches.append(
            InstanceLaunch(
                role=WorkerRole.RERANK,
                replica=len(launches),
                argv=[f"/engine/{name}-server"],
                env_overrides={},
                model=f"{name}-model",
                swap_extras=dict(adapter.swap_extras(chat)),
            )
        )
    return launches


def _peer() -> InstanceLaunch:
    """A launch of another group, pinned to a card that the chat launch also pins."""
    return InstanceLaunch(
        role=WorkerRole.VISION,
        replica=0,
        argv=["/engine/llama-server", "--mmproj", "/m/mmproj.gguf"],
        env_overrides={"CUDA_VISIBLE_DEVICES": "0"},
        model="vision",
    )


def _rendered() -> dict[str, Any]:
    """The parsed config for each way the writer is driven."""
    launches = _launches()
    ports = {launch.model_id: _BASE_PORT + i for i, launch in enumerate(launches)}
    all_logs: dict[str, Any] = {
        launch.model_id: _LOG_DIR / f"{launch.model_id}.log" for launch in launches
    }
    engine_options = {
        f"{name}-model": adapter.key_option for name, adapter in discover_adapters().items()
    }
    options = {ln.model_id: engine_options.get(ln.model, LLAMA.key_option) for ln in launches}
    key = key_for(launches, options=options)
    some_logs = {launches[0].model_id: all_logs[launches[0].model_id]}
    runs: dict[str, dict[str, Any]] = {
        "resident-no-logs": {"engine_logs": {}},
        "resident-logs": {"engine_logs": all_logs},
        "swap-ttl-some-logs": {"engine_logs": some_logs, "swap": True, "ttl_seconds": 300},
        "older-router": {"engine_logs": {}, "router_reads_streams": False},
        "gated": {"engine_logs": {}, "lock_dir": _LOCK_DIR, "peers": [_peer()]},
    }
    return {
        name: json.loads(build_swap_config(launches, ports, key=key, **kwargs))
        for name, kwargs in runs.items()
    }


def _recorded() -> dict[str, Any]:
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def _revision_problem(rendered: dict[str, Any], recorded: dict[str, Any]) -> str | None:
    """Why the config and the revision moved apart, or None when they moved together or not."""
    same_config = rendered == recorded["configs"]
    same_revision = recorded["revision"] == SWAP_CONFIG_REVISION
    if not same_config and same_revision:
        return (
            "The config build_swap_config writes changed, and SWAP_CONFIG_REVISION is still "
            f"{SWAP_CONFIG_REVISION}. Raise it in swap_config.py, then run "
            f"{_UPDATE_VAR}=1 uv run pytest tests/test_swap_config_revision.py"
        )
    if same_config and not same_revision:
        return (
            f"SWAP_CONFIG_REVISION is {SWAP_CONFIG_REVISION} and the snapshot was recorded at "
            f"{recorded['revision']}, but the config is the same. Undo the bump, or change "
            "what the writer renders."
        )
    return None


def test_swap_config_changes_only_with_a_revision_bump(monkeypatch: pytest.MonkeyPatch) -> None:
    # The gated command names the interpreter, and a launch that pins no card is gated off
    # Linux only; fix both so the snapshot is the same on every machine.
    monkeypatch.setattr(sys, "executable", _PYTHON)
    monkeypatch.setattr(card_scope, "sys", SimpleNamespace(platform="linux"))
    rendered = _rendered()
    if os.environ.get(_UPDATE_VAR):
        assert not os.environ.get(_CI_VAR), f"{_UPDATE_VAR} does not write the snapshot in CI."
        if SNAPSHOT.exists():
            # The update path must not bless a change the comparison below would refuse.
            problem = _revision_problem(rendered, _recorded())
            assert problem is None, problem
        record = {"revision": SWAP_CONFIG_REVISION, "configs": rendered}
        SNAPSHOT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    recorded = _recorded()
    problem = _revision_problem(rendered, recorded)
    assert problem is None, problem
    assert rendered == recorded["configs"], (
        "The snapshot is out of date. Run "
        f"{_UPDATE_VAR}=1 uv run pytest tests/test_swap_config_revision.py"
    )
