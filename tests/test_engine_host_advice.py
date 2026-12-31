"""An install command is advised only on a computer where that install is not refused."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from lilbee.app import engine_choice, engine_service
from lilbee.catalog import runnable
from lilbee.catalog.types import DeclaredArch, ModelFormat
from lilbee.cli.commands.setup import _with_repair_command
from lilbee.core.client_text import split_text
from lilbee.core.config import cfg
from lilbee.providers.fleet import engine_manifest
from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.host_caps import HostCaps, collect
from lilbee.providers.roles import WorkerRole
from tests.test_engine_os_floor_advice import _install_refusal

_AVX2: dict[str, Any] = {"flags": ["avx2"]}
_COMPUTERS: dict[str, tuple[dict[str, Any], str]] = {
    "linux-arm64": ({"system": "Linux", "machine": "aarch64", "cpu_info": {}}, "2.39"),
    "intel-mac": ({"system": "Darwin", "machine": "x86_64", "cpu_info": _AVX2}, "14.0"),
    "linux-x86": ({"system": "Linux", "machine": "x86_64", "cpu_info": _AVX2}, "2.39"),
    "linux-no-avx2": (
        {"system": "Linux", "machine": "x86_64", "cpu_info": {"flags": ["sse4_2"]}},
        "2.39",
    ),
    "linux-nvidia-graphics": (
        {
            "system": "Linux",
            "machine": "x86_64",
            "cpu_info": _AVX2,
            "accel_devices": [],
            "display_vendors": [0x10DE],
        },
        "2.39",
    ),
    "apple-silicon": ({"system": "Darwin", "machine": "arm64", "cpu_info": {}}, "15.0"),
    "windows-x86": ({"system": "Windows", "machine": "AMD64", "cpu_info": _AVX2}, "10.0"),
}
_NO_PACK_COMPUTERS = ("linux-arm64", "intel-mac")
_SEPARATE = [name for name, adapter in choice.ADAPTERS.items() if not adapter.bundled]


def _computer(monkeypatch: pytest.MonkeyPatch, label: str) -> HostCaps:
    """Make *label* the session host, with no GPU."""
    kind, version = _COMPUTERS[label]
    mac_ver = version if kind["system"] == "Darwin" else ""
    host = collect(**kind, nvidia=None, mac_ver=mac_ver)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(engine_service, "refresh_session_host", lambda: host)
    monkeypatch.setattr(engine_manifest, "host_os_version", lambda _os: version)
    return host


@pytest.fixture(autouse=True)
def _empty_store(tmp_path: Path) -> None:
    cfg.models_dir = tmp_path / "models"


@pytest.mark.parametrize("name", _SEPARATE)
@pytest.mark.parametrize("label", list(_COMPUTERS))
def test_the_install_command_is_advised_only_where_the_install_goes_ahead(
    monkeypatch: pytest.MonkeyPatch, label: str, name: EngineName
) -> None:
    host = _computer(monkeypatch, label)
    advice = choice.install_advice(choice.ADAPTERS[name], host)
    refusal = _install_refusal(monkeypatch, name)
    assert (advice == f"Run lilbee engine install {name}.") is (refusal is None)
    assert ("lilbee engine install" in advice) is (refusal is None)


@pytest.mark.parametrize("label", _NO_PACK_COMPUTERS)
def test_a_computer_with_no_pack_is_told_so_and_given_no_command(
    monkeypatch: pytest.MonkeyPatch, label: str
) -> None:
    host = _computer(monkeypatch, label)
    servers = choice.serving_engines(ModelFormat.SAFETENSORS, WorkerRole.CHAT)
    advice = choice.server_advice(servers, host)
    assert advice.startswith("No engine for this model can be installed on this computer. ")
    assert "lilbee engine install" not in advice


@pytest.mark.parametrize("label", _NO_PACK_COMPUTERS)
def test_the_self_check_repair_names_no_command_where_none_installs(
    monkeypatch: pytest.MonkeyPatch, label: str
) -> None:
    _computer(monkeypatch, label)
    repair = _with_repair_command(WorkerRole.CHAT, "org/repo#safetensors", "No engine.")
    assert repair.startswith(
        "No engine. No engine for this model can be installed on this computer. "
    )
    assert "lilbee engine" not in repair


def test_the_self_check_prints_the_whole_reason_that_no_engine_installs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _computer(monkeypatch, "linux-x86")
    reason = split_text("The pin record /srv/pins is broken.", "The pin record is broken.")
    monkeypatch.setattr(choice, "install_advice", lambda *_a: reason)
    repair = _with_repair_command(WorkerRole.CHAT, "org/repo#safetensors", "No engine.")
    assert repair == "No engine. The pin record /srv/pins is broken."


def test_the_self_check_repair_names_an_engine_that_lists_the_model_for_the_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mistral.rs comes first and lists the class for chat only."""
    _computer(monkeypatch, "linux-x86")
    arch = DeclaredArch(ModelFormat.SAFETENSORS, model_type="qwen3", classes=("LlamaForCausalLM",))
    monkeypatch.setattr(engine_choice, "_installed_arch", lambda _config, _ref: arch)
    embed, chat = (
        _with_repair_command(role, "org/repo#safetensors", "No engine.")
        for role in (WorkerRole.EMBED, WorkerRole.CHAT)
    )
    assert embed == "No engine. Run lilbee engine install tei."
    assert chat == "No engine. Run lilbee engine install mistral.rs."


def test_the_advice_skips_a_server_that_this_computer_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _computer(monkeypatch, "windows-x86")
    servers = choice.serving_engines(ModelFormat.GGUF, WorkerRole.CHAT)
    offered = [name for name in servers if choice.install_offered(name, host)]
    refused = [name for name in servers if name not in offered]
    assert offered and refused
    advice = choice.server_advice([*refused, *offered], host)
    assert advice == f"Run lilbee engine install {offered[0]}."
