"""The llama-swap config runs every launch under the launch gate."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any

import pytest

from lilbee.providers.fleet import card_scope as card_scope_mod
from lilbee.providers.fleet.engines.base import PORT_SLOT
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.swap_config import (
    GATE_MODULE,
    build_swap_config,
    cold_load_timeout_s,
    health_check_timeout_s,
)
from lilbee.providers.roles import WorkerRole
from tests._engine_key import key_for

_CUDA = "CUDA_VISIBLE_DEVICES"
_LOCKS = PurePosixPath("/engine/launch-locks")
_BASE_PORT = 5900


@pytest.fixture(autouse=True)
def _linux(monkeypatch: pytest.MonkeyPatch) -> None:
    """A launch that pins no card sees every card on Linux; Metal is the one exception."""
    monkeypatch.setattr(card_scope_mod, "sys", SimpleNamespace(platform="linux"))


def _launch(
    role: WorkerRole,
    devices: str | None = None,
    *,
    argv: list[str] | None = None,
    weights_gib: int = 1,
    extras: dict[str, str] | None = None,
) -> InstanceLaunch:
    return InstanceLaunch(
        role=role,
        argv=argv or ["/bin/llama-server", "--model", f"/m/{role.value}.gguf"],
        env_overrides={} if devices is None else {_CUDA: devices},
        model=f"{role.value}-model",
        weights_bytes=weights_gib * 1024**3,
        swap_extras=extras or {},
    )


def _config(launches: list[InstanceLaunch], **kwargs: Any) -> dict:
    ports = {launch.model_id: _BASE_PORT + i for i, launch in enumerate(launches)}
    key = key_for(launches)
    return json.loads(build_swap_config(launches, ports, engine_logs={}, key=key, **kwargs))


def _command(launch: InstanceLaunch, **kwargs: Any) -> list[str]:
    entry = _config([launch], **kwargs)["models"][launch.model_id]
    return shlex.split(entry["cmd"], posix=sys.platform != "win32")


def _lock(card: str) -> str:
    return (_LOCKS / f"card-CUDA_VISIBLE_DEVICES-{card}.lock").as_posix()


def _lock_args(words: list[str]) -> list[str]:
    """The card locks a gate command names: the word after each --lock."""
    return [words[i + 1] for i, word in enumerate(words) if word == "--lock"]


def _host_lock() -> str:
    return (_LOCKS / "card-any.lock").as_posix()


def _poll_head(port: int = _BASE_PORT, health: str = "/health", stall: int = 600) -> list[str]:
    """The gate command words that every launch has."""
    return [
        sys.executable,
        "-m",
        GATE_MODULE,
        "--port",
        str(port),
        "--health-path",
        health,
        "--stall-s",
        str(stall),
    ]


def _gate_head(port: int = _BASE_PORT, health: str = "/health", stall: int = 600) -> list[str]:
    return [*_poll_head(port, health, stall), "--any-lock", _host_lock()]


class TestGateCommand:
    def test_without_a_lock_dir_the_gate_takes_no_lock(self) -> None:
        launch = _launch(WorkerRole.CHAT, "0")
        assert _command(launch) == [
            *_poll_head(),
            "--",
            "/bin/llama-server",
            "--model",
            "/m/chat.gguf",
            "--port",
            "5900",
        ]

    def test_a_pinned_launch_takes_the_lock_of_each_card_it_pins_before_the_engine(self) -> None:
        launch = _launch(WorkerRole.CHAT, "1,0")
        assert _command(launch, lock_dir=Path(_LOCKS)) == [
            *_gate_head(),
            "--lock",
            _lock("0"),
            "--lock",
            _lock("1"),
            "--",
            "/bin/llama-server",
            "--model",
            "/m/chat.gguf",
            "--port",
            "5900",
        ]

    def test_two_roles_on_one_card_name_one_lock_and_a_second_card_names_another(self) -> None:
        chat, embed, rerank = (
            _launch(WorkerRole.CHAT, "0"),
            _launch(WorkerRole.EMBED, "0"),
            _launch(WorkerRole.RERANK, "1"),
        )
        entries = _config([chat, embed, rerank], lock_dir=Path(_LOCKS))["models"]
        locks = {
            launch.role: _lock_args(
                shlex.split(entries[launch.model_id]["cmd"], posix=sys.platform != "win32")
            )
            for launch in (chat, embed, rerank)
        }
        assert locks[WorkerRole.CHAT] == locks[WorkerRole.EMBED] == [_lock("0")]
        assert locks[WorkerRole.RERANK] == [_lock("1")]

    def test_every_launch_of_the_config_runs_under_the_gate(self) -> None:
        launches = [
            _launch(WorkerRole.CHAT, "0"),
            _launch(WorkerRole.EMBED),
            _launch(WorkerRole.RERANK, "1"),
            _launch(WorkerRole.VISION, "1"),
        ]
        models = _config(launches, lock_dir=Path(_LOCKS))["models"]
        assert len(models) == len(launches)
        for entry in models.values():
            words = shlex.split(entry["cmd"], posix=sys.platform != "win32")
            assert words[:3] == [sys.executable, "-m", GATE_MODULE]
            assert "--" in words

    def test_the_gate_polls_the_health_endpoint_the_engine_declares(self) -> None:
        launch = _launch(WorkerRole.EMBED, "0", extras={"checkEndpoint": "/live"})
        head = _gate_head(health="/live", stall=120)
        assert _command(launch, lock_dir=Path(_LOCKS))[: len(head)] == head

    def test_the_port_the_gate_polls_is_the_port_the_engine_binds_when_argv_slots_it(self) -> None:
        launch = _launch(WorkerRole.CHAT, "0", argv=["/bin/engine", "--listen", PORT_SLOT])
        words = _command(launch, lock_dir=Path(_LOCKS))
        assert words[3:5] == ["--port", "5900"]
        assert words[words.index("--") :] == ["--", "/bin/engine", "--listen", "5900"]

    def test_a_launch_pinned_to_no_card_takes_no_lock(self) -> None:
        launch = _launch(WorkerRole.EMBED, "")
        assert _command(launch, lock_dir=Path(_LOCKS)) == [
            *_poll_head(stall=120),
            "--",
            "/bin/llama-server",
            "--model",
            "/m/embed.gguf",
            "--port",
            "5900",
        ]

    def test_an_unpinned_launch_on_macos_takes_no_lock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(card_scope_mod, "sys", SimpleNamespace(platform="darwin"))
        launch = _launch(WorkerRole.CHAT)
        assert "--any-lock" not in _command(launch, lock_dir=Path(_LOCKS))

    def test_an_unpinned_launch_takes_every_card_of_the_plan_and_reads_the_rest_at_launch(
        self,
    ) -> None:
        unpinned = _launch(WorkerRole.CHAT)
        peers = [_launch(WorkerRole.EMBED, "1"), _launch(WorkerRole.RERANK, "0,2")]
        words = _command(unpinned, lock_dir=Path(_LOCKS), peers=peers)
        locks = [words[i + 1] for i, word in enumerate(words) if word == "--lock"]
        assert locks == [_lock("0"), _lock("1"), _lock("2")]
        assert words[words.index("--sweep") + 1] == _LOCKS.as_posix()

    def test_an_unpinned_launch_with_no_pinned_peer_names_no_card_and_sweeps(self) -> None:
        words = _command(_launch(WorkerRole.CHAT), lock_dir=Path(_LOCKS))
        assert "--lock" not in words
        assert "--sweep" in words

    def test_every_gated_launch_names_the_host_wide_lock(self) -> None:
        for devices in ("0", None):
            words = _command(_launch(WorkerRole.CHAT, devices), lock_dir=Path(_LOCKS))
            assert words[words.index("--any-lock") + 1] == _host_lock()

    def test_a_pinned_launch_does_not_sweep_the_other_cards(self) -> None:
        assert "--sweep" not in _command(_launch(WorkerRole.CHAT, "0"), lock_dir=Path(_LOCKS))


class TestPeerWait:
    chat = _launch(WorkerRole.CHAT, "0", weights_gib=4)
    embed = _launch(WorkerRole.EMBED, "0", weights_gib=8)

    def test_a_launch_waiting_behind_a_peer_on_its_card_adds_the_ceiling_of_that_peer(self) -> None:
        own = cold_load_timeout_s(8 * 1024**3, WorkerRole.EMBED, 0)
        peer = cold_load_timeout_s(4 * 1024**3, WorkerRole.CHAT, 0)
        assert (own, peer) == (120, 600)
        assert health_check_timeout_s([self.embed], [self.chat]) == 7200

    def test_the_config_carries_the_wait(self) -> None:
        cfg = _config([self.embed], lock_dir=Path(_LOCKS), peers=[self.chat])
        assert cfg["healthCheckTimeout"] == 7200

    def test_a_peer_on_another_card_adds_nothing(self) -> None:
        elsewhere = _launch(WorkerRole.CHAT, "1", weights_gib=4)
        assert health_check_timeout_s([self.embed], [elsewhere]) == 3600

    def test_a_peer_that_allocates_on_no_card_adds_nothing(self) -> None:
        cpu = _launch(WorkerRole.CHAT, "", weights_gib=4)
        assert health_check_timeout_s([self.embed], [cpu]) == 3600

    def test_an_unpinned_peer_meets_a_pinned_launch(self) -> None:
        assert health_check_timeout_s([self.embed], [_launch(WorkerRole.CHAT)]) == 7200

    def test_every_peer_on_the_card_adds_its_ceiling(self) -> None:
        rerank = _launch(WorkerRole.RERANK, "0")
        assert health_check_timeout_s([self.embed], [self.chat, rerank]) == 3 * 3600

    def test_the_launch_that_waits_longest_sets_the_timeout(self) -> None:
        on_one = _launch(WorkerRole.EMBED, "1")
        assert health_check_timeout_s([on_one, self.embed], [self.chat]) == 7200

    def test_no_peer_leaves_the_slowest_own_ceiling(self) -> None:
        assert health_check_timeout_s([self.embed, self.chat]) == 3600

    def test_a_group_with_no_launch_takes_the_longest_floor_whatever_its_peers(self) -> None:
        assert health_check_timeout_s([], [self.chat]) == 3600
