"""The ik_llama.cpp adapter: opt-in, gated by the CPU, composed from the llama.cpp adapter."""

from __future__ import annotations

import dataclasses
import fnmatch
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from typer.testing import CliRunner

from lilbee.app import engine_choice, engine_service
from lilbee.catalog import runnable
from lilbee.catalog.compat import lists
from lilbee.catalog.runnable import session_host
from lilbee.catalog.types import DeclaredArch, ModelFormat
from lilbee.cli import app as cli_app
from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import adapters as fleet_adapters
from lilbee.providers.fleet import engine_manifest, host_caps
from lilbee.providers.fleet.engine_store import (
    NOTICE_RULES,
    EngineStore,
    PinLock,
    UnsafeWheelError,
    engines_root,
    licence_permitted,
)
from lilbee.providers.fleet.engines import choice, ik_llama
from lilbee.providers.fleet.engines.base import EngineName, LaunchRequest
from lilbee.providers.fleet.engines.choice import installed_engines
from lilbee.providers.fleet.engines.ik_llama import IK_LLAMA
from lilbee.providers.fleet.engines.lemonade import LemonadeAdapter
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.engines.ovms import OvmsAdapter
from lilbee.providers.fleet.host_caps import NO_NVIDIA_DRIVER, collect
from lilbee.providers.fleet.memory_types import MemoryRequest
from lilbee.providers.roles import RoleTarget, WorkerRole
from tests._pack_workflow import (
    Cell,
    cells_below_the_record,
    pack_cells,
    pack_pins,
    pack_workflow,
)
from tests._published import publish
from tests._workflow_steps import commands, steps

COMMIT = "acb18b1da8df7cbaf76203da4d7a28c0574883e7"
runner = CliRunner()


def _host(system: str, machine: str, flags: list[str] | None) -> Any:
    cpu_info: dict[str, Any] = {} if flags is None else {"flags": flags, "brand_raw": "Test CPU"}
    return host_caps.collect(
        system=system,
        machine=machine,
        cpu_info=cpu_info,
        nvidia=None,
    )


def _make_wheel(path: Path, *, libraries: bool = True) -> str:
    with zipfile.ZipFile(path, "w") as archive:
        tool = zipfile.ZipInfo("lilbee_engine_ik/bin/llama-server")
        tool.external_attr = (stat.S_IFREG | 0o755) << 16
        archive.writestr(tool, "#!/bin/sh\n")
        if libraries:
            archive.writestr("lilbee_engine_ik/bin/libggml.so", "x")
            archive.writestr("lilbee_engine_ik/bin/libllama.so", "x")
        archive.writestr("lilbee_engine_ik-1.dist-info/METADATA", "License-Expression: MIT\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cfg, "models_dir", tmp_path / "models")
    monkeypatch.setattr(cfg, "preferred_engine", "auto")
    monkeypatch.setattr(cfg, "engine_choices", None)
    linux = collect(system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=None)
    monkeypatch.setattr(runnable, "detect", lambda: linux)


@pytest.fixture
def build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Install a fixture pack as the pinned build; the pin takes the digest of that pack."""
    wheel = tmp_path / "ik.whl"
    sha = _make_wheel(wheel)
    publish(monkeypatch, EngineName.IK_LLAMA, sha)
    lock = PinLock(
        EngineName.IK_LLAMA.value,
        ik_llama.VERSION,
        ik_llama.IkBackend.CPU,
        {},
        ("MIT",),
        sha,
        "llama-server",
    )
    return EngineStore(engines_root(cfg.models_dir)).install_from_wheel(lock, wheel)


def _pin_licences_are_permitted(pin: dict[str, Any]) -> bool:
    """Whether the install screen accepts every licence expression of *pin*."""
    notices = frozenset(rule.file for rule in NOTICE_RULES.values())
    return bool(pin["licenses"]) and all(licence_permitted(e, notices) for e in pin["licenses"])


def test_the_pin_names_the_commit_by_its_first_twelve_digits() -> None:
    pin = IK_LLAMA.pin_record()
    assert ik_llama.IK_LLAMA_COMMIT == COMMIT
    assert pin["version"] == f"0+git{COMMIT[:12]}"
    assert pin["upstream_ref"] == COMMIT
    assert pin["memory"] == {"sizing": ["gguf-parser", "--model", "{model}"], "rule": None}
    assert (pin["engine"], pin["backend"]) == ("ik_llama.cpp", "cpu")
    assert pin["licenses"] == [
        "MIT AND Apache-2.0 AND MIT-0 AND Unlicense AND LicenseRef-libgomp-exception"
    ]
    assert _pin_licences_are_permitted(pin)
    assert choice.pin_lock({**pin, "sha256": "a" * 64}).version == "0+gitacb18b1da8df"


def test_the_pin_expects_no_shared_library() -> None:
    assert "libraries" not in IK_LLAMA.pin_record()


def test_the_static_server_only_pack_installs_from_the_pin(tmp_path: Path) -> None:
    wheel = tmp_path / "ik.whl"
    sha = _make_wheel(wheel, libraries=False)
    lock = choice.pin_lock({**IK_LLAMA.pin_record(), "sha256": sha})
    root = EngineStore(engines_root(cfg.models_dir)).install_from_wheel(lock, wheel)
    assert lock.libraries == ()
    assert (root / "lilbee_engine_ik" / "bin" / "llama-server").is_file()


def test_the_llama_cpp_pin_refuses_the_one_ggml_library_layout(tmp_path: Path) -> None:
    wheel = tmp_path / "ik.whl"
    sha = _make_wheel(wheel)
    lock = choice.pin_lock({**LLAMA.pin_record(), "backend": "cpu", "sha256": sha})
    with pytest.raises(UnsafeWheelError, match="no library file for 'ggml-base'"):
        EngineStore(engines_root(cfg.models_dir)).install_from_wheel(lock, wheel)


def test_the_engine_is_registered_and_does_not_ship_in_the_package() -> None:
    assert choice.ADAPTERS[EngineName.IK_LLAMA] is IK_LLAMA
    assert IK_LLAMA.bundled is False
    assert LLAMA.bundled is True


def test_nothing_is_installed_without_a_store_record() -> None:
    assert EngineName.IK_LLAMA not in installed_engines()
    assert EngineName.LLAMA in installed_engines()
    assert not engines_root(cfg.models_dir).exists()


def test_a_complete_record_makes_the_engine_installed(build: Path) -> None:
    assert installed_engines()[EngineName.IK_LLAMA] == frozenset({ModelFormat.GGUF})


def test_a_record_of_another_wheel_leaves_the_engine_not_installed(
    build: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    publish(monkeypatch, EngineName.IK_LLAMA, "1" * 64)
    with caplog.at_level("WARNING"):
        assert EngineName.IK_LLAMA not in installed_engines()
    assert "different wheel" in caplog.text


def test_binary_is_the_server_of_the_installed_build(build: Path) -> None:
    assert IK_LLAMA.binary() == build / "lilbee_engine_ik" / "bin" / "llama-server"


def test_binary_without_a_build_names_the_install_command() -> None:
    with pytest.raises(ProviderError, match=r"lilbee engine install ik_llama\.cpp"):
        IK_LLAMA.binary()


def test_binary_skips_a_build_of_another_version_and_one_with_no_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = EngineStore(engines_root(cfg.models_dir))
    wheel = tmp_path / "ik.whl"
    sha = _make_wheel(wheel)
    other = PinLock("ik_llama.cpp", "0+gitaaaaaaaaaaaa", "cpu", {}, ("MIT",), sha, "llama-server")
    store.install_from_wheel(other, wheel)
    current = PinLock("ik_llama.cpp", ik_llama.VERSION, "cpu", {}, ("MIT",), sha, "llama-server")
    for server in store.install_from_wheel(current, wheel).glob("*/bin/llama-server*"):
        server.unlink()
    with pytest.raises(ProviderError, match="is not installed"):
        IK_LLAMA.binary()


@pytest.mark.parametrize(
    ("version", "backend"),
    [("0+gitaaaaaaaaaaaa", ik_llama.IkBackend.CPU), (ik_llama.VERSION, ik_llama.IkBackend.CUDA)],
)
def test_binary_skips_a_build_of_another_version_or_backend_that_has_a_server(
    version: str, backend: str, tmp_path: Path
) -> None:
    wheel = tmp_path / "ik.whl"
    sha = _make_wheel(wheel)
    lock = PinLock("ik_llama.cpp", version, backend, {}, ("MIT",), sha, "llama-server")
    EngineStore(engines_root(cfg.models_dir)).install_from_wheel(lock, wheel)
    with pytest.raises(ProviderError, match="is not installed"):
        IK_LLAMA.binary()


@pytest.mark.parametrize(
    ("system", "machine", "flags"),
    [("Linux", "x86_64", ["avx2"]), ("Darwin", "arm64", None)],
)
def test_a_cpu_with_avx2_or_neon_passes_the_gate(
    system: str, machine: str, flags: list[str] | None
) -> None:
    gate = IK_LLAMA.host_gate(_host(system, machine, flags))
    assert (gate.ok, gate.known, gate.auto_selectable) == (True, True, True)


def test_a_cpu_without_avx2_is_refused_naming_avx2() -> None:
    gate = IK_LLAMA.host_gate(_host("Linux", "x86_64", ["avx", "sse4_2"]))
    assert gate.ok is False
    assert gate.reason == "Test CPU lacks AVX2. ik_llama.cpp needs a CPU with AVX2 or NEON."


def test_an_unreadable_cpu_stays_selectable_but_never_automatic() -> None:
    gate = IK_LLAMA.host_gate(_host("Linux", "x86_64", None))
    assert (gate.ok, gate.known, gate.auto_selectable) == (True, False, False)
    assert gate.reason == "The CPU flags of this CPU could not be read."


def test_an_unreadable_architecture_stays_selectable_but_never_automatic() -> None:
    gate = IK_LLAMA.host_gate(_host("Plan9", "mips", None))
    assert (gate.ok, gate.known) == (True, False)


def test_install_on_a_host_without_avx2_is_refused_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runnable, "detect", lambda: _host("Linux", "x86_64", ["avx"]))
    with pytest.raises(engine_service.EngineRefusedError) as exc:
        engine_service.install("ik_llama.cpp")
    assert "AVX2" in str(exc.value)
    assert str(exc.value).endswith(
        "ik_llama.cpp needs a CPU with AVX2 or NEON. llama.cpp stays in use."
    )
    assert not engines_root(cfg.models_dir).exists()


def test_install_with_no_published_pack_says_so_for_a_wheel_and_the_packs_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runnable, "detect", lambda: _host("Linux", "x86_64", ["avx2"]))
    monkeypatch.setattr(engine_manifest, "MANIFESTS", {})
    wheel = tmp_path / "ik.whl"
    _make_wheel(wheel)
    packs = engines_root(cfg.models_dir) / "packs"
    packs.mkdir(parents=True)
    (packs / f"ik_llama.cpp-{ik_llama.VERSION}-cpu.whl").write_bytes(wheel.read_bytes())
    for given in (wheel, None):
        with pytest.raises(engine_service.EngineRefusedError) as exc:
            engine_service.install("ik_llama.cpp", given)
        assert str(exc.value) == "No pack of ik_llama.cpp is published yet. llama.cpp stays in use."
    assert EngineStore(engines_root(cfg.models_dir)).installed() == []


def test_install_from_a_pack_with_the_pinned_digest_lists_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runnable, "detect", lambda: _host("Linux", "x86_64", ["avx2"]))
    wheel = tmp_path / "ik.whl"
    publish(monkeypatch, EngineName.IK_LLAMA, _make_wheel(wheel))
    built = engine_service.install("ik_llama.cpp", wheel)
    assert (built.engine, built.version, built.backend) == (
        "ik_llama.cpp",
        f"0+git{COMMIT[:12]}",
        "cpu",
    )
    assert EngineName.IK_LLAMA in installed_engines()


def test_install_of_a_wheel_other_than_the_published_pack_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runnable, "detect", lambda: _host("Linux", "x86_64", ["avx2"]))
    wheel = tmp_path / "ik.whl"
    _make_wheel(wheel)
    publish(monkeypatch, EngineName.IK_LLAMA, "0" * 64)
    with pytest.raises(engine_service.EngineRefusedError, match="does not match its pin"):
        engine_service.install("ik_llama.cpp", wheel)
    assert EngineStore(engines_root(cfg.models_dir)).installed() == []


def test_install_on_a_system_below_the_published_floor_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runnable, "detect", lambda: _host("Linux", "x86_64", ["avx2"]))
    wheel = tmp_path / "ik.whl"
    publish(monkeypatch, EngineName.IK_LLAMA, _make_wheel(wheel), min_os="2.40", host_os="2.31")
    with pytest.raises(engine_service.EngineRefusedError, match=r"needs glibc 2\.40 or later"):
        engine_service.install("ik_llama.cpp", wheel)
    assert EngineStore(engines_root(cfg.models_dir)).installed() == []


@pytest.mark.parametrize("system", ["linux", "darwin"])
def test_auto_never_picks_the_installed_engine(system: str, build: Path, monkeypatch) -> None:
    machine = "arm64" if system == "darwin" else "x86_64"
    installed = installed_engines()
    assert EngineName.IK_LLAMA in installed
    monkeypatch.setattr(
        runnable,
        "session_host",
        lambda: collect(
            system=system.capitalize(), machine=machine, cpu_info={"flags": ["avx2"]}, nvidia=None
        ),
    )
    monkeypatch.setattr(engine_choice, "installed_engines", lambda: installed)
    got = engine_choice.resolve_engines(cfg).choices[WorkerRole.CHAT]
    assert got.name is not EngineName.IK_LLAMA
    assert got.name is not None
    assert got.notice is None


def test_the_installed_engine_is_chosen_when_the_user_names_it(build: Path, monkeypatch) -> None:
    monkeypatch.setattr(cfg, "preferred_engine", "ik_llama.cpp")
    got = engine_choice.resolve_engines(cfg).choices[WorkerRole.CHAT]
    assert got.name is EngineName.IK_LLAMA


def test_a_named_engine_that_is_not_installed_falls_back_with_the_notice(monkeypatch) -> None:
    monkeypatch.setattr(cfg, "preferred_engine", "ik_llama.cpp")
    got = engine_choice.resolve_engines(cfg).choices[WorkerRole.CHAT]
    assert got.name is EngineName.LLAMA
    assert got.notice is not None
    assert "Engine ik_llama.cpp is not installed. Using llama.cpp." in got.notice


def test_engine_list_shows_the_engine_as_not_installed_and_writes_nothing() -> None:
    result = runner.invoke(cli_app, ["engine", "list"])
    assert result.exit_code == 0
    assert "ik_llama.cpp not installed" in result.output
    assert not engines_root(cfg.models_dir).exists()


def test_engine_list_json_names_the_engines_that_are_not_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    monkeypatch.setattr(LemonadeAdapter, "user_binary", lambda self: None)
    monkeypatch.setattr(OvmsAdapter, "user_binary", lambda self: None)
    monkeypatch.setattr("lilbee.app.engine_service.llama_server_ready", lambda: False)
    result = runner.invoke(cli_app, ["--json", "engine", "list"])
    body = json.loads(result.output)
    assert body["builds"] == []
    assert sorted(body["not_installed"]) == sorted(
        ["llama.cpp", "ik_llama.cpp", "mistral.rs", "tei", "openvino", "lemonade", "ovms"]
    )


def test_engine_list_shows_an_installed_build_and_no_not_installed_line(build: Path) -> None:
    result = runner.invoke(cli_app, ["engine", "list"])
    assert f"ik_llama.cpp 0+git{COMMIT[:12]} (cpu)" in result.output
    assert "ik_llama.cpp not installed" not in result.output
    assert "tei not installed" in result.output


def test_engine_roles_shows_llama_cpp_with_the_engine_off() -> None:
    result = runner.invoke(cli_app, ["engine", "roles"])
    assert result.exit_code == 0
    assert "llama.cpp" in result.output
    assert "ik_llama.cpp" not in result.output


def _request() -> LaunchRequest:
    return LaunchRequest(
        binary=Path("/b/server"),
        model_path=Path("/m/x.gguf"),
        devices=(0, 1),
        device_names=("CUDA0", "CUDA1"),
        tensor_split=(1, 1),
        n_gpu_layers=99,
        slots=1,
        ctx_per_slot=4096,
        flash_attn="on",
    )


_HELP_NONE = "usage: server [options]\n  -m, --model FNAME     model path\n"
_HELP_BOTH = (
    _HELP_NONE
    + "  -fa, --flash-attn [on|off|auto]  attention\n"
    + "  -dev, --device <dev1,dev2,..>  devices\n"
    + "  -ts, --tensor-split N0,N1,N2,...  split\n"
)


@pytest.mark.parametrize("adapter", [LLAMA, IK_LLAMA], ids=["llama.cpp", "ik_llama.cpp"])
def test_placement_flags_are_dropped_when_the_help_omits_them(
    adapter: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = adapter.role_spec(WorkerRole.CHAT, None, None)
    monkeypatch.setattr(fleet_adapters, "engine_help", lambda _b: _HELP_NONE)
    argv = adapter.launch_argv(spec, _request())
    assert "--model" in argv
    assert "--device" not in argv
    assert "--tensor-split" not in argv
    monkeypatch.setattr(fleet_adapters, "engine_help", lambda _b: _HELP_BOTH)
    full = adapter.launch_argv(spec, _request())
    assert full[full.index("--device") + 1] == "CUDA0,CUDA1"
    assert full[full.index("--tensor-split") + 1] == "1,1"


def test_the_argv_is_the_llama_cpp_argv_with_context_shift_off_for_every_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fleet_adapters, "engine_help", lambda _b: _HELP_BOTH)
    for role in IK_LLAMA.served_roles:
        spec = IK_LLAMA.role_spec(role, None, None)
        assert IK_LLAMA.launch_argv(spec, _request()) == [
            *LLAMA.launch_argv(LLAMA.role_spec(role, None, None), _request()),
            "--no-context-shift",
        ]


_HELP_POOLING = _HELP_BOTH + "  --pooling TYPE  pooling\n"
_HELP_CONTEXT_SHIFT = _HELP_POOLING + "         --no-context-shift  disable context-shift.\n"


@pytest.mark.parametrize("role", list(WorkerRole), ids=lambda role: role.value)
def test_a_binary_set_as_the_llama_server_path_starts_with_context_shift_off(
    role: WorkerRole, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The llama.cpp adapter reads the flag from the help of the binary, ik_llama.cpp layout."""
    monkeypatch.setattr(fleet_adapters, "engine_help", lambda _b: _HELP_CONTEXT_SHIFT)
    argv = LLAMA.launch_argv(LLAMA.role_spec(role, None, None), _request())
    assert argv.count("--no-context-shift") == 1


@pytest.mark.parametrize("role", list(WorkerRole), ids=lambda role: role.value)
def test_a_binary_whose_help_omits_context_shift_gets_no_flag_from_the_llama_adapter(
    role: WorkerRole, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fleet_adapters, "engine_help", lambda _b: _HELP_POOLING)
    argv = LLAMA.launch_argv(LLAMA.role_spec(role, None, None), _request())
    assert "--no-context-shift" not in argv


@pytest.mark.parametrize("role", sorted(IK_LLAMA.served_roles), ids=lambda role: role.value)
def test_the_pack_adapter_writes_the_context_shift_flag_once_when_the_help_lists_it(
    role: WorkerRole, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fleet_adapters, "engine_help", lambda _b: _HELP_CONTEXT_SHIFT)
    spec = IK_LLAMA.role_spec(role, None, None)
    argv = IK_LLAMA.launch_argv(spec, _request())
    assert argv.count("--no-context-shift") == 1
    assert argv == LLAMA.launch_argv(LLAMA.role_spec(role, None, None), _request())


@pytest.mark.parametrize("target", [RoleTarget.GPU, RoleTarget.CPU], ids=["gpu", "cpu"])
def test_the_chat_server_starts_with_context_shift_off_on_every_target(
    target: RoleTarget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With context shift on, ik_llama.cpp cuts an oversize prompt and aborts in its sampler."""
    monkeypatch.setattr(fleet_adapters, "engine_help", lambda _b: _HELP_BOTH)
    spec = IK_LLAMA.role_spec(WorkerRole.CHAT, None, None)
    request = dataclasses.replace(_request(), target=target)
    argv = IK_LLAMA.launch_argv(spec, request)
    assert argv.count("--no-context-shift") == 1
    assert "--context-shift" not in argv


def test_the_request_profile_differs_from_llama_cpp_in_its_wording_only() -> None:
    mine = IK_LLAMA.request_profile(WorkerRole.CHAT)
    theirs = LLAMA.request_profile(WorkerRole.CHAT)
    assert mine.label == "ik_llama.cpp server"
    differing = {
        field
        for field in mine.__dataclass_fields__
        if getattr(mine, field) != getattr(theirs, field)
    }
    assert differing == {"label", "unreadable_embedding_hint"}


def test_the_embed_request_budget_is_the_figure_measured_on_the_cpu_pack() -> None:
    # Measured on D3, 2026-11-22, on the CPU pack of the pin (13cffc006b82) with --batch-size 648:
    # a request of 64 inputs of 600 tokens (38400 tokens) was accepted and every input was embedded,
    # on 1 slot and on 4. llama-server gave the same on 1 slot. One input of 700 tokens was refused.
    # The pack has no limit on a request below 2048 tokens, so llama.cpp's budget holds.
    assert IK_LLAMA.request_profile(WorkerRole.EMBED).request_tokens == 2048


def test_the_engine_serves_chat_and_embed_and_loads_gguf() -> None:
    assert IK_LLAMA.served_roles == {WorkerRole.CHAT, WorkerRole.EMBED}
    assert IK_LLAMA.formats == frozenset({ModelFormat.GGUF})
    declared = DeclaredArch(gguf="llama")
    host = session_host()
    assert lists(IK_LLAMA, declared, None, host) == lists(LLAMA, declared, None, host)


_SERVER_WITHOUT_LISTING = """#!/bin/sh
echo "$@" >> "{ran}"
echo "error: unknown argument: --list-devices"
exit 1
"""


def _server_without_listing(tmp_path: Path) -> tuple[Path, Path]:
    """A server that exits 1 on --list-devices, as this engine's server does; it records runs."""
    ran = tmp_path / "ran.txt"
    server = tmp_path / "llama-server"
    server.write_text(_SERVER_WITHOUT_LISTING.format(ran=ran), encoding="utf-8")
    server.chmod(0o755)
    return server, ran


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in server is a shell script")
def test_the_device_probe_never_runs_the_listing_this_server_lacks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    server, ran = _server_without_listing(tmp_path)
    with caplog.at_level("DEBUG"):
        probe = IK_LLAMA.discover_devices(server)
    assert not ran.exists()
    assert (probe.devices, probe.output, probe.spoke_protocol, probe.has_listing) == (
        [],
        "",
        False,
        False,
    )
    assert [r.levelname for r in caplog.records] == ["DEBUG"]
    assert "no --list-devices option" in caplog.text


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in server is a shell script")
def test_the_llama_cpp_probe_still_runs_the_listing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    server, ran = _server_without_listing(tmp_path)
    with caplog.at_level("WARNING"):
        probe = LLAMA.discover_devices(server)
    assert ran.read_text(encoding="utf-8").strip() == "--list-devices"
    assert probe.spoke_protocol is False
    assert "does not appear to support the flag" in caplog.text


def test_the_adapter_delegates_what_the_engine_shares_with_llama_cpp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def spy(name: str, result: Any = None):
        def inner(*_args: Any, **_kwargs: Any) -> Any:
            calls.append(name)
            return result

        return inner

    for method, result in [
        ("identity", "id"),
        ("model_meta", None),
        ("assert_loadable", None),
        ("runtime_env", {}),
        ("target_env", {}),
        ("estimate_memory", None),
        ("check_readback", False),
        ("supports_fit_target", False),
        ("supports_shared_kv", False),
        ("swap_extras", {}),
    ]:
        monkeypatch.setattr(type(LLAMA), method, spy(method, result))
    path = Path("/b/server")
    IK_LLAMA.identity(path)
    IK_LLAMA.model_meta(path)
    IK_LLAMA.assert_loadable("repo", "file", None)
    IK_LLAMA.runtime_env(path)
    IK_LLAMA.target_env(RoleTarget.CPU, 0)
    IK_LLAMA.estimate_memory(
        MemoryRequest(
            model_path=path,
            ctx=16,
            slots=1,
            gpu_layers=-1,
            flash_attn=False,
            kv_cache_type=cfg.kv_cache_type,
            on_cpu=True,
        )
    )
    IK_LLAMA.check_readback(path)
    IK_LLAMA.supports_fit_target(path)
    IK_LLAMA.supports_shared_kv(path)
    IK_LLAMA.swap_extras(None)  # type: ignore[arg-type]
    assert calls == [
        "identity",
        "model_meta",
        "assert_loadable",
        "runtime_env",
        "target_env",
        "estimate_memory",
        "check_readback",
        "supports_fit_target",
        "supports_shared_kv",
        "swap_extras",
    ]


def test_the_adapter_gives_llama_cpp_the_binary_the_server_will_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Path] = []

    def spy(self: Any, binary: Path) -> dict[str, str]:
        seen.append(binary)
        return {}

    monkeypatch.setattr(type(LLAMA), "runtime_env", spy)
    binary = Path("/b/ik-server")
    IK_LLAMA.runtime_env(binary)
    assert seen == [binary]


def _nvidia_host(
    system: str = "Linux",
    machine: str = "x86_64",
    *,
    cards: tuple[tuple[int, int], ...] = ((8, 9),),
    cuda: int | None = 12040,
) -> Any:
    facts = {
        "driver": "550.135",
        "cuda_driver": cuda,
        "gpus": [{"name": f"card{i}", "cc": list(cc)} for i, cc in enumerate(cards)],
    }
    return collect(system=system, machine=machine, cpu_info={"flags": ["avx2"]}, nvidia=facts)


@pytest.mark.parametrize(
    "cards",
    [((7, 5),), ((8, 9),), ((12, 0),), ((6, 1), (8, 6))],
    ids=["turing", "ada", "blackwell", "one-card-served"],
)
def test_a_linux_host_with_a_turing_or_newer_card_and_the_driver_gets_the_cuda_build(
    cards: tuple[tuple[int, int], ...],
) -> None:
    pick = IK_LLAMA.pick_build(_nvidia_host(cards=cards))
    assert pick.backend == "cuda"
    assert pick.reason == ""


@pytest.mark.parametrize(
    ("host", "reason"),
    [
        pytest.param(
            _nvidia_host(cards=((7, 0),)),
            "The NVIDIA GPU card0 has compute capability 7.0, "
            "and the CUDA build needs 7.5 or newer.",
            id="volta",
        ),
        pytest.param(
            _nvidia_host(cards=((6, 1),)),
            "The NVIDIA GPU card0 has compute capability 6.1, "
            "and the CUDA build needs 7.5 or newer.",
            id="pascal",
        ),
        pytest.param(
            _nvidia_host(cards=((6, 1), (7, 0))),
            "The NVIDIA GPU card1 has compute capability 7.0, "
            "and the CUDA build needs 7.5 or newer.",
            id="best-of-two-old-cards",
        ),
        pytest.param(
            _nvidia_host(cuda=12030),
            "The NVIDIA driver offers CUDA 12.3, and the CUDA build needs CUDA 12.4. "
            "Update the driver.",
            id="driver",
        ),
        pytest.param(
            _nvidia_host(cards=((7, 5),), cuda=12030),
            "The NVIDIA driver offers CUDA 12.3, and the CUDA build needs CUDA 12.4. "
            "Update the driver.",
            id="driver-with-the-oldest-served-card",
        ),
        pytest.param(
            _nvidia_host(cuda=None),
            "The NVIDIA driver offers CUDA 0.0, and the CUDA build needs CUDA 12.4. "
            "Update the driver.",
            id="driver-unreadable",
        ),
        pytest.param(_nvidia_host(cards=()), "No NVIDIA GPU found.", id="no-card"),
        pytest.param(
            collect(system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=None),
            NO_NVIDIA_DRIVER,
            id="no-driver",
        ),
        pytest.param(
            _nvidia_host("Linux", "aarch64"),
            "No CUDA build exists for this computer.",
            id="linux-arm64",
        ),
        pytest.param(
            _nvidia_host("Windows", "AMD64"),
            "No CUDA build exists for this computer.",
            id="windows",
        ),
        pytest.param(
            _nvidia_host("Darwin", "arm64"), "No CUDA build exists for this computer.", id="macos"
        ),
    ],
)
def test_a_host_the_cuda_build_cannot_serve_gets_the_cpu_build_with_the_reason(
    host: Any, reason: str
) -> None:
    pick = IK_LLAMA.pick_build(host)
    assert pick.backend == "cpu"
    assert pick.reason == reason


def test_the_pin_of_a_cuda_host_names_the_cuda_cell_and_its_licences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _nvidia_host())
    cpu = engine_manifest.MANIFESTS["ik_llama.cpp"][ik_llama.VERSION]["linux-x86_64-cpu"]
    table = {"ik_llama.cpp": {ik_llama.VERSION: {"linux-x86_64-cuda": {**cpu, "sha256": "c" * 64}}}}
    monkeypatch.setattr(engine_manifest, "MANIFESTS", table)
    pin = IK_LLAMA.pin_record()
    assert pin["backend"] == "cuda"
    assert pin["sha256"] == "c" * 64
    assert list(pin["platforms"]) == ["linux-x86_64-cuda"]
    assert pin["licenses"] == [
        "MIT AND LicenseRef-NVIDIA-CUDA-EULA AND Apache-2.0 AND MIT-0 AND Unlicense"
    ]
    assert _pin_licences_are_permitted(pin)


def test_binary_on_a_cuda_host_is_the_cuda_build_and_not_the_cpu_one(
    build: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _nvidia_host())
    with pytest.raises(ProviderError, match="is not installed"):
        IK_LLAMA.binary()
    wheel = tmp_path / "ik-cuda.whl"
    sha = _make_wheel(wheel)
    lock = PinLock("ik_llama.cpp", ik_llama.VERSION, "cuda", {}, ("MIT",), sha, "llama-server")
    cuda = EngineStore(engines_root(cfg.models_dir)).install_from_wheel(lock, wheel)
    assert IK_LLAMA.binary() == cuda / "lilbee_engine_ik" / "bin" / "llama-server"


_BUILD_SCRIPT = Path(__file__).resolve().parents[1] / "tools/wheel-build/ik_llama_manylinux.sh"


def test_the_driver_floor_is_the_cuda_version_the_build_script_installs() -> None:
    text = _BUILD_SCRIPT.read_text(encoding="utf-8")
    dash = re.search(r"^cuda_dash=(\d+)-(\d+)$", text, re.MULTILINE)
    assert dash is not None
    assert (int(dash[1]), int(dash[2])) == ik_llama._CUDA_DRIVER_FLOOR
    assert f"/usr/local/cuda-{dash[1]}.{dash[2]}" in text
    assert re.search(rf"^cuda_full={dash[1]}\.{dash[2]}\.\d+$", text, re.MULTILINE)


def test_the_vendored_apache_text_is_the_canonical_licence() -> None:
    """The file is the text at apache.org/licenses/LICENSE-2.0.txt, which section 4(a) requires."""
    text = (_BUILD_SCRIPT.parent / "LICENSE-Apache-2.0").read_bytes()
    assert hashlib.sha256(text).hexdigest() == (
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
    )


def _active_script() -> str:
    """The build script without its comment lines."""
    lines = _BUILD_SCRIPT.read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def _cuda_blocks() -> list[str]:
    """The active lines of each multi-line `if` block that runs for the CUDA backend only."""
    pattern = r'^if \[ "\$\{BACKEND\}" = cuda \]; then\n(.*?)^fi$'
    return re.findall(pattern, _active_script(), re.MULTILINE | re.DOTALL)


def _cuda_arch_set() -> list[str]:
    """The architecture set in the `else` branch of the CPU test, which is the CUDA build."""
    pattern = r'^if \[ "\$\{BACKEND\}" = cpu \]; then\n.*?^else\n(.*?)^fi$'
    found = re.search(pattern, _active_script(), re.MULTILINE | re.DOTALL)
    assert found is not None, "the build script has no active CUDA branch"
    listed = re.findall(r'"-DCMAKE_CUDA_ARCHITECTURES=([\d;a-z-]+)"', found[1])
    assert len(listed) == 1
    return listed[0].split(";")


def test_the_build_script_writes_the_nvidia_notice_from_the_libraries_it_copies() -> None:
    blocks = [block for block in _cuda_blocks() if "write_cuda_notice.py" in block]
    assert len(blocks) == 1, "the notice call is not inside an active CUDA block"
    call = re.search(r"^\s+python .*/write_cuda_notice\.py\" (.*)$", blocks[0], re.MULTILINE)
    assert call is not None
    assert call[1] == '"${NOTICE_FILE}" "${cuda_full}" "${SHA_FILE}"'
    assert (_BUILD_SCRIPT.parent / "write_cuda_notice.py").is_file()


def test_the_compute_floor_is_the_lowest_architecture_the_build_script_compiles() -> None:
    text = _active_script()
    lowest = min(int(arch.split("-")[0]) for arch in _cuda_arch_set())
    assert (lowest // 10, lowest % 10) == ik_llama._CUDA_MIN_COMPUTE
    assert "-DGGML_NATIVE=OFF" in text
    assert "-DGGML_NCCL=OFF" in text


def test_the_build_script_holds_a_virtual_architecture_at_or_above_hopper() -> None:
    """A card above the real architectures runs the PTX of the highest virtual one."""
    archs = _cuda_arch_set()
    virtual = [int(a.removesuffix("-virtual")) for a in archs if a.endswith("-virtual")]
    real = [int(a.removesuffix("-real")) for a in archs if a.endswith("-real")]
    assert real
    assert max(virtual) >= 90
    assert max(virtual) >= max(real)


def test_the_build_script_removes_lineinfo_before_the_first_compile() -> None:
    """nvcc -lineinfo puts source mtimes and process IDs into the GPU code; builds then differ."""
    text = _active_script()
    sed = "sed -i 's/ -lineinfo)/)/' \"${SRC_DIR}/ggml/src/CMakeLists.txt\""
    guard = "grep -rq -e '-lineinfo' \"${SRC_DIR}\" --include=CMakeLists.txt --include='*.cmake'"
    assert text.count(sed) == 1
    assert text.count(guard) == 1
    assert text.index("checkout -q FETCH_HEAD") < text.index(sed) < text.index(guard)
    assert text.index(guard) < text.index("cmake -S")
    assert text.count("exit 1") >= 1 and "-lineinfo is still in a CMake file" in text


def test_the_build_script_strips_exactly_the_first_party_files() -> None:
    """The strip drops the nvcc temporary file name, which holds a process ID. NVIDIA files stay."""
    text = _active_script()
    header = 'for f in "${BIN_DIR}"/llama-server "${BIN_DIR}"/libggml* "${BIN_DIR}"/libllama*; do'
    assert text.count(header) == 1
    body = text.split(header)[1].split("\ndone")[0]
    assert body.index("strip --strip-unneeded") < body.index("patchelf --set-rpath")
    assert text.count("strip --strip-unneeded") == 1
    assert "strip" not in "\n".join(_cuda_blocks())


# The ik cells of the packs repository build the wheels that the shipped table names.
# tests/shell/pack_ik.bats tests the script that builds and checks one cell.

_WHEEL_CHECK = _BUILD_SCRIPT.parent / "check_ik_wheel.py"
_THIRD = "licenses/THIRD-PARTY/ik_llama.cpp/"
_GRANT = "Permission is hereby granted, free of charge, to any person obtaining a copy"
_DIST = "lilbee_engine_ik_llama_cpp-0+gitacb18b1da8df.dist-info/"


def _workflow_job(name: str) -> dict[str, Any]:
    parsed = yaml.safe_load(pack_workflow().read_text(encoding="utf-8"))
    return cast(dict[str, Any], parsed["jobs"][name])


def _ik_cells() -> dict[str, dict[str, Any]]:
    return {cell["cell"]: cell for cell in pack_cells("ik")}


def test_the_ik_cells_build_the_commit_the_adapter_pins() -> None:
    pins = pack_pins("ik")
    assert pins["UPSTREAM_REPO"] == "ikawrakow/ik_llama.cpp"
    assert pins["UPSTREAM_COMMIT"] == ik_llama.IK_LLAMA_COMMIT
    assert f"0+git{pins['UPSTREAM_COMMIT'][:12]}" == ik_llama.VERSION


def test_the_pack_has_one_cell_for_each_build() -> None:
    cells = _ik_cells()
    assert set(cells) == {"linux-x86_64-cpu", "linux-x86_64-cuda"}
    for name, cell in cells.items():
        assert cell["backend"] == name.rsplit("-", 1)[1]
        assert cell["backend"] in {backend.value for backend in ik_llama.IkBackend}
        licences = ik_llama._CUDA_LICENCES if cell["backend"] == "cuda" else ik_llama._CPU_LICENCES
        pinned = licences[0].split(" AND ")
        stated = cell["license"].split(" AND ")
        assert pinned[: len(stated)] == stated


def _ik_builds() -> list[Cell]:
    platform = pack_pins("ik")["PLATFORM"]
    return [(n, c["backend"], platform, c["build_number"]) for n, c in _ik_cells().items()]


def test_a_cell_builds_no_number_below_a_published_wheel_of_its_name() -> None:
    """The publish step refuses an existing file name, and that keeps one name to one wheel."""
    below = cells_below_the_record("lilbee_engine_ik_llama_cpp", ik_llama.VERSION, _ik_builds())
    assert below == []


def test_the_ik_job_runs_when_the_plan_gives_it_cells_and_its_wheels_are_published() -> None:
    workflow = yaml.safe_load(pack_workflow().read_text(encoding="utf-8"))
    assert "ik" in workflow[True]["workflow_dispatch"]["inputs"]["engine"]["options"]
    assert _workflow_job("ik")["if"] == "needs.plan.outputs.ik != '[]'"
    assert "ik" in _workflow_job("publish")["needs"]
    (download,) = (
        s for s in steps(pack_workflow(), "publish") if s.get("uses", "").startswith("actions/down")
    )
    (upload,) = (
        s for s in steps(pack_workflow(), "ik") if s.get("uses", "").startswith("actions/upload")
    )
    assert fnmatch.fnmatch(upload["with"]["name"].replace("${{ matrix.cell }}", "x"), "*-pack-*")
    assert download["with"]["pattern"] == "*-pack-*"


def test_the_ik_job_gives_the_cuda_build_350_minutes() -> None:
    assert _workflow_job("ik")["timeout-minutes"] == 350


def test_the_platform_of_the_ik_cells_is_the_tag_of_the_shipped_names() -> None:
    platform = pack_pins("ik")["PLATFORM"]
    shipped = engine_manifest.MANIFESTS["ik_llama.cpp"][ik_llama.VERSION]
    assert shipped
    for name, row in shipped.items():
        assert row["url"].endswith(f"-py3-none-{platform}.whl"), name


def test_the_pack_script_checks_the_wheel_against_this_adapter() -> None:
    adapter = Path(ik_llama.__file__).relative_to(_BUILD_SCRIPT.parents[2]).as_posix()
    script = (_BUILD_SCRIPT.parent / "pack_ik.sh").read_text(encoding="utf-8")
    assert f"ADAPTER={adapter}" in script.splitlines()


_PUBLISH_STEP = "Create the release and upload the wheels"
# The fake answers the release list the way gh does: it serves one JSON file for each page, applies
# the --jq filter that the step passes to each page with real jq, and serves page 1 only without
# --paginate. API_FAIL makes the call fail at once (now) or after page 1 (after-first-page).
_FAKE_GH = """#!/bin/bash
case "$1" in
  api)
    echo "$@" > "${API_ARGS}"
    shift
    paginate=0
    filter=
    while [ $# -gt 0 ]; do
      case "$1" in
        --paginate) paginate=1 ;;
        --jq) filter="$2"; shift ;;
      esac
      shift
    done
    [ "${API_FAIL}" = now ] && { echo "gh: HTTP 502" >&2; exit 1; }
    for page in "${PAGES}"/*.json; do
      if [ -n "${filter}" ]; then jq -r "${filter}" "${page}"; else cat "${page}"; fi
      [ "${API_FAIL}" = after-first-page ] && { echo "gh: HTTP 502" >&2; exit 1; }
      [ "${paginate}" = 1 ] || break
    done ;;
  release)
    case "$2" in
      view) exit 1 ;;
      create) echo "$@" > "${CREATED}" ;;
      *) exit 2 ;;
    esac ;;
  *) exit 2 ;;
esac
"""

_Page = list[dict[str, Any]]


def _release(*names: str, draft: bool = False) -> dict[str, Any]:
    """A release of the GitHub API: the fields of a release that the filter of the step reads."""
    return {
        "tag_name": "engine-packs-1",
        "draft": draft,
        "assets": [{"name": name, "size": 1} for name in names],
    }


def _publish(
    tmp_path: Path, wheels: list[str], pages: list[_Page], api_fail: str = ""
) -> subprocess.CompletedProcess[str]:
    """Run the script of the publish step with a gh that serves *pages* and records the create."""
    (run,) = (s["run"] for s in steps(pack_workflow(), "publish") if s.get("name") == _PUBLISH_STEP)
    assert commands(run) == "bash scripts/publish.sh packs ${SUFFIX} ${LILBEE_TAG} ${LILBEE_COMMIT}"
    script = pack_workflow().parents[2] / "scripts" / "publish.sh"
    (tmp_path / "bin").mkdir()
    gh = tmp_path / "bin" / "gh"
    gh.write_text(_FAKE_GH, encoding="utf-8")
    gh.chmod(0o755)
    (tmp_path / "pages").mkdir()
    for number, page in enumerate(pages, 1):
        (tmp_path / "pages" / f"{number}.json").write_text(json.dumps(page), encoding="utf-8")
    (tmp_path / "packs").mkdir()
    for wheel in wheels:
        (tmp_path / "packs" / wheel).write_bytes(b"")
    env = {
        "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_REPOSITORY": "owner/packs",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        "PAGES": str(tmp_path / "pages"),
        "API_FAIL": api_fail,
        "API_ARGS": str(tmp_path / "api-args.txt"),
        "CREATED": str(tmp_path / "created.txt"),
    }
    return subprocess.run(
        ["bash", str(script), "packs", "", "pin", "abc"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


_WHEEL_3 = "lilbee_engine_ik_llama_cpp-0+gitabc-3.cpu-py3-none-manylinux_2_34_x86_64.whl"
_WHEEL_4 = "lilbee_engine_ik_llama_cpp-0+gitabc-4.cpu-py3-none-manylinux_2_34_x86_64.whl"
_OTHER = "lilbee_engine_llama_cpp-1-1.cpu-py3-none-win_amd64.whl"
_posix_only = pytest.mark.skipif(
    sys.platform == "win32" or (shutil.which("jq") is None and not os.environ.get("CI")),
    reason="the step is bash and the fake gh runs jq",
)


@_posix_only
def test_publish_refuses_a_wheel_whose_name_is_an_asset_of_any_release(tmp_path: Path) -> None:
    done = _publish(tmp_path, [_WHEEL_3, _WHEEL_4], [[_release(_OTHER, _WHEEL_3)]])
    assert done.returncode == 1
    assert f"The file {_WHEEL_3} is already an asset of a release" in done.stdout
    assert _WHEEL_4 not in done.stdout
    assert not (tmp_path / "created.txt").exists()


@_posix_only
@pytest.mark.parametrize("wheels", [[_WHEEL_3, _WHEEL_4], [_WHEEL_4, _WHEEL_3]])
def test_publish_refuses_a_clashing_wheel_in_any_position(
    tmp_path: Path, wheels: list[str]
) -> None:
    done = _publish(tmp_path, wheels, [[_release(_WHEEL_3), _release(_WHEEL_3)]])
    assert done.returncode == 1
    assert done.stdout.count("is already an asset of a release") == 1
    assert not (tmp_path / "created.txt").exists()


_HOLDERS = {
    "the newest release": [[_release(_WHEEL_3), _release()], [_release()], [_release()]],
    "a later release of the first page": [[_release(), _release(_WHEEL_3)], [_release()]],
    "a release of a later page": [
        [_release()],
        [_release(), _release()],
        [_release(), _release(_WHEEL_3)],
    ],
    "a draft release": [[_release()], [_release(), _release(_WHEEL_3, draft=True)]],
    "the only release, a draft": [[_release(_WHEEL_3, draft=True)]],
}


@_posix_only
@pytest.mark.parametrize("pages", _HOLDERS.values(), ids=_HOLDERS)
def test_publish_refuses_a_name_that_any_release_on_any_page_holds(
    tmp_path: Path, pages: list[_Page]
) -> None:
    done = _publish(tmp_path, [_WHEEL_4, _WHEEL_3], pages)
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"The file {_WHEEL_3} is already an asset of a release" in done.stdout
    assert not (tmp_path / "created.txt").exists()


@_posix_only
@pytest.mark.parametrize("api_fail", ["now", "after-first-page"])
def test_publish_stops_before_any_create_when_the_release_list_fails(
    tmp_path: Path, api_fail: str
) -> None:
    done = _publish(tmp_path, [_WHEEL_4], [[_release(_OTHER)], [_release(_WHEEL_3)]], api_fail)
    assert done.returncode != 0
    assert "HTTP 502" in done.stderr
    assert not (tmp_path / "created.txt").exists()


@_posix_only
def test_publish_matches_the_whole_file_name_of_an_asset(tmp_path: Path) -> None:
    longer = _release(f"old-{_WHEEL_4}", f"{_WHEEL_4}.sha256")
    done = _publish(tmp_path, [_WHEEL_4], [[longer]])
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "created.txt").exists()


@_posix_only
def test_publish_creates_the_release_for_names_that_no_release_holds(tmp_path: Path) -> None:
    pages = [[_release(_WHEEL_3, "notes.txt")], [_release(_OTHER, draft=True)]]
    done = _publish(tmp_path, [_WHEEL_4], pages)
    assert done.returncode == 0, done.stdout + done.stderr
    created = (tmp_path / "created.txt").read_text(encoding="utf-8")
    assert f"packs/{_WHEEL_4}" in created


@_posix_only
def test_publish_reads_every_page_of_the_release_list(tmp_path: Path) -> None:
    _publish(tmp_path, [_WHEEL_4], [[_release()]])
    args = (tmp_path / "api-args.txt").read_text(encoding="utf-8")
    assert "repos/owner/packs/releases" in args
    assert "--paginate" in args


@_posix_only
def test_publish_with_no_release_yet_creates_the_release(tmp_path: Path) -> None:
    done = _publish(tmp_path, [_WHEEL_4], [[]])
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "created.txt").exists()


_LIBGOMP_NOTICE = (
    "libgomp is linked into llama-server.\nGCC RUNTIME LIBRARY EXCEPTION\nVersion 3.1\n"
)


def _notice_entries(backend: str) -> dict[str, str]:
    """A wheel that holds every notice the check wants, each with the text it wants."""
    apache = (_BUILD_SCRIPT.parent / "LICENSE-Apache-2.0").read_text(encoding="utf-8")
    entries = {
        "licenses/LICENSE-ik_llama.cpp": f"MIT License\n\n{_GRANT}",
        _THIRD + "LICENSE-Apache-2.0": apache,
        _THIRD + "examples/server/public/index.html.gz.NOTICE": f"@license React\n{_GRANT}",
        _THIRD + "examples/server/public_llamacpp/index_llamacpp.html.gz.NOTICE": (
            "Copyright 2024 Mozilla Foundation\nApache License, Version 2.0"
        ),
        _THIRD + "vendor/nlohmann/json.hpp.NOTICE": f"Niels Lohmann\n{_GRANT}",
        _THIRD + "vendor/cpp-httplib/httplib.h.NOTICE": f"Yuji Hirose\n{_GRANT}",
        _THIRD + "vendor/stb/stb_image_resize2.h.NOTICE": (
            f"Sean Barrett\nALTERNATIVE A - MIT License\n{_GRANT}"
        ),
    }
    if backend == "cuda":
        eula = "Attachment A: libcudart libcublas libcublasLt\n" + "EULA text. " * 3000
        entries["licenses/NOTICE-NVIDIA-CUDA"] = eula
    else:
        entries["licenses/NOTICE-libgomp"] = _LIBGOMP_NOTICE
    return entries


def _run_wheel_check(
    tmp_path: Path,
    backend: str,
    *,
    drop: str | None = None,
    empty_first: str | None = None,
    text: dict[str, str] | None = None,
    built: str | None = None,
    metadata: str | None = None,
    pin_commit: str | None = None,
    adapter_without: str | None = None,
    metadata_files: int = 1,
) -> subprocess.CompletedProcess[str]:
    """Run the check on a fake wheel: *built* is the job's expression, *metadata* the wheel's.

    The wheel holds the entry *empty_first* two times: first empty, then with its text.
    """
    pinned = (ik_llama._CUDA_LICENCES if backend == "cuda" else ik_llama._CPU_LICENCES)[0]
    entries = _notice_entries(backend)
    entries.update(text or {})
    wheel = tmp_path / "ik.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        if empty_first is not None:
            archive.writestr(_DIST + empty_first, "")
        for name, body in entries.items():
            if drop is None or not name.endswith(drop):
                archive.writestr(_DIST + name, body)
        for number in range(metadata_files):
            folder = _DIST if number == 0 else f"other-{number}.dist-info/"
            archive.writestr(folder + "METADATA", f"License-Expression: {metadata or pinned}\n")
    adapter = Path(ik_llama.__file__)
    if adapter_without is not None:
        source = adapter.read_text(encoding="utf-8")
        lines = [n for n in source.splitlines() if not n.startswith(f"{adapter_without} = ")]
        assert len(lines) == len(source.splitlines()) - 1
        adapter = tmp_path / "ik_llama_without.py"
        adapter.write_text("\n".join(lines), encoding="utf-8")
    if pin_commit is not None:
        adapter = tmp_path / "ik_llama.py"
        source = Path(ik_llama.__file__).read_text(encoding="utf-8")
        assert ik_llama.IK_LLAMA_COMMIT in source
        adapter.write_text(source.replace(ik_llama.IK_LLAMA_COMMIT, pin_commit), encoding="utf-8")
    argv = [str(wheel), backend, built or pinned, ik_llama.IK_LLAMA_COMMIT, str(adapter)]
    return subprocess.run(
        [sys.executable, "-I", str(_WHEEL_CHECK), *argv],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_the_wheel_check_accepts_a_wheel_with_every_notice(tmp_path: Path, backend: str) -> None:
    done = _run_wheel_check(tmp_path, backend)
    assert done.returncode == 0, done.stderr
    assert "ok" in done.stdout


_REQUIRED_NOTICES = [
    "licenses/LICENSE-ik_llama.cpp",
    "index.html.gz.NOTICE",
    "index_llamacpp.html.gz.NOTICE",
    "vendor/nlohmann/json.hpp.NOTICE",
    "vendor/cpp-httplib/httplib.h.NOTICE",
    "vendor/stb/stb_image_resize2.h.NOTICE",
]


@pytest.mark.parametrize("notice", _REQUIRED_NOTICES)
def test_the_wheel_check_refuses_a_wheel_without_a_notice(tmp_path: Path, notice: str) -> None:
    done = _run_wheel_check(tmp_path, "cpu", drop=notice)
    assert done.returncode != 0
    assert "the wheel holds 0 entries that end with " in done.stderr
    assert notice in done.stderr


@pytest.mark.parametrize("notice", [n for n in _REQUIRED_NOTICES if n.endswith("NOTICE")])
def test_the_wheel_check_refuses_a_notice_that_holds_no_licence_text(
    tmp_path: Path, notice: str
) -> None:
    name = next(n for n in _notice_entries("cpu") if n.endswith(notice))
    done = _run_wheel_check(tmp_path, "cpu", text={name: "see the upstream project\n"})
    assert done.returncode != 0
    assert f"{notice} lacks the text" in done.stderr


_NVIDIA = "licenses/NOTICE-NVIDIA-CUDA"
_NOTICE_PHRASES = [
    ("licenses/LICENSE-ik_llama.cpp", "Permission is hereby granted"),
    (_THIRD + "examples/server/public/index.html.gz.NOTICE", "@license React"),
    (_THIRD + "examples/server/public/index.html.gz.NOTICE", "Permission is hereby granted"),
    (
        _THIRD + "examples/server/public_llamacpp/index_llamacpp.html.gz.NOTICE",
        "Mozilla Foundation",
    ),
    (
        _THIRD + "examples/server/public_llamacpp/index_llamacpp.html.gz.NOTICE",
        "Apache License, Version 2.0",
    ),
    (_THIRD + "vendor/nlohmann/json.hpp.NOTICE", "Niels Lohmann"),
    (_THIRD + "vendor/nlohmann/json.hpp.NOTICE", "Permission is hereby granted"),
    (_THIRD + "vendor/cpp-httplib/httplib.h.NOTICE", "Yuji Hirose"),
    (_THIRD + "vendor/cpp-httplib/httplib.h.NOTICE", "Permission is hereby granted"),
    (_THIRD + "vendor/stb/stb_image_resize2.h.NOTICE", "Sean Barrett"),
    (_THIRD + "vendor/stb/stb_image_resize2.h.NOTICE", "ALTERNATIVE A - MIT License"),
    (_THIRD + "vendor/stb/stb_image_resize2.h.NOTICE", "Permission is hereby granted"),
    (_NVIDIA, "Attachment A"),
    (_NVIDIA, "libcublasLt"),
    (_NVIDIA, "libcudart"),
]


@pytest.mark.parametrize(("notice", "phrase"), _NOTICE_PHRASES)
def test_the_wheel_check_refuses_a_notice_that_lacks_one_phrase(
    tmp_path: Path, notice: str, phrase: str
) -> None:
    whole = _notice_entries("cuda")[notice]
    assert phrase in whole
    done = _run_wheel_check(tmp_path, "cuda", text={notice: whole.replace(phrase, "")})
    assert done.returncode == 1
    assert done.stderr.splitlines() == [f"dist-info/{notice} lacks the text: {phrase}"]


@pytest.mark.parametrize("notice", _notice_entries("cuda"))
def test_the_wheel_check_refuses_a_notice_that_the_wheel_holds_two_times(
    tmp_path: Path, notice: str
) -> None:
    with pytest.warns(UserWarning, match="Duplicate name"):
        done = _run_wheel_check(tmp_path, "cuda", empty_first=notice)
    assert done.returncode == 1
    refusal = f"the wheel holds 2 entries that end with dist-info/{notice}, not one"
    if notice.endswith("LICENSE-Apache-2.0"):
        refusal = "the Apache-2.0 text is in 2 licence files, not one"
    assert refusal in done.stderr


def test_the_wheel_check_refuses_two_metadata_entries_with_one_name(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match="Duplicate name"):
        done = _run_wheel_check(tmp_path, "cpu", empty_first="METADATA")
    assert done.returncode == 1
    refusal = "the wheel holds 2 entries that end with .dist-info/METADATA, not one"
    assert done.stderr.splitlines() == [refusal]


@pytest.mark.parametrize(
    ("length", "problems"), [(19999, ["NOTICE-NVIDIA-CUDA is shorter than the EULA"]), (20000, [])]
)
def test_the_wheel_check_wants_a_cuda_notice_of_the_length_of_the_eula(
    tmp_path: Path, length: int, problems: list[str]
) -> None:
    notice = "Attachment A: libcudart libcublas libcublasLt".ljust(length, ".")
    done = _run_wheel_check(tmp_path, "cuda", text={_NVIDIA: notice})
    assert done.stderr.splitlines() == problems
    assert done.returncode == len(problems)


def test_the_wheel_check_refuses_a_cuda_notice_without_the_eula(tmp_path: Path) -> None:
    done = _run_wheel_check(tmp_path, "cuda", text={"licenses/NOTICE-NVIDIA-CUDA": "NVIDIA\n"})
    assert done.returncode != 0
    assert "NOTICE-NVIDIA-CUDA lacks the text: Attachment A" in done.stderr
    assert "NOTICE-NVIDIA-CUDA is shorter than the EULA" in done.stderr
    assert _run_wheel_check(tmp_path, "cuda", drop="NOTICE-NVIDIA-CUDA").returncode != 0


def test_the_wheel_check_wants_the_runtime_notice_in_a_cpu_wheel_only(tmp_path: Path) -> None:
    missing = _run_wheel_check(tmp_path, "cpu", drop="NOTICE-libgomp")
    assert missing.returncode == 1
    assert "the wheel holds 0 entries that end with dist-info/licenses/NOTICE-libgomp" in (
        missing.stderr
    )
    bare = _run_wheel_check(tmp_path, "cpu", text={"licenses/NOTICE-libgomp": "libgomp\n"})
    assert bare.returncode == 1
    assert bare.stderr.splitlines() == [
        "dist-info/licenses/NOTICE-libgomp lacks the text: GCC RUNTIME LIBRARY EXCEPTION"
    ]
    assert "licenses/NOTICE-libgomp" not in _notice_entries("cuda")
    assert _run_wheel_check(tmp_path, "cuda").returncode == 0


def test_the_cpu_pin_names_the_term_that_the_install_matches_to_the_runtime_notice() -> None:
    from lilbee.providers.fleet.engine_store import NOTICE_RULES

    term = "LicenseRef-libgomp-exception"
    assert ik_llama._CPU_LICENCES[0].endswith(f" AND {term}")
    assert term not in ik_llama._CUDA_LICENCES[0]
    rule = NOTICE_RULES[term]
    assert rule.file == "NOTICE-libgomp"
    assert rule.accepts(_LIBGOMP_NOTICE)
    assert not rule.accepts("libgomp\n")


def test_the_build_script_turns_openmp_off_for_cuda_only() -> None:
    text = _active_script()
    assert text.count("-DGGML_OPENMP=") == 1
    assert '"-DGGML_OPENMP=${openmp}"' in text
    assert re.search(
        r'^openmp=ON\nif \[ "\$\{BACKEND\}" = cuda \]; then openmp=OFF; fi$', text, re.M
    )


def test_the_wheel_check_wants_the_apache_text_once(tmp_path: Path) -> None:
    missing = _run_wheel_check(tmp_path, "cpu", drop="LICENSE-Apache-2.0")
    assert missing.returncode != 0
    assert "the Apache-2.0 text is in 0 licence files" in missing.stderr
    copy = _notice_entries("cpu")[_THIRD + "LICENSE-Apache-2.0"]
    twice = _run_wheel_check(tmp_path, "cpu", text={"licenses/COPY-Apache": copy})
    assert twice.returncode != 0
    assert "the Apache-2.0 text is in 2 licence files" in twice.stderr


def test_the_wheel_check_refuses_an_expression_that_the_pin_does_not_name(tmp_path: Path) -> None:
    stated = "MIT AND Apache-2.0"
    done = _run_wheel_check(tmp_path, "cpu", built=stated, metadata=stated)
    assert done.returncode != 0
    refusal = f"the lilbee pin names {ik_llama._CPU_LICENCES}, the wheel states {stated}"
    assert refusal in done.stderr
    assert "METADATA lacks" not in done.stderr


def test_the_wheel_check_refuses_a_wheel_whose_metadata_differs_from_the_build(
    tmp_path: Path,
) -> None:
    done = _run_wheel_check(tmp_path, "cpu", metadata="MIT")
    assert done.returncode != 0
    assert f"METADATA lacks License-Expression: {ik_llama._CPU_LICENCES[0]}" in done.stderr


def test_the_wheel_check_refuses_a_pin_for_another_commit(tmp_path: Path) -> None:
    done = _run_wheel_check(tmp_path, "cpu", pin_commit="0" * 40)
    assert done.returncode != 0
    assert "another ik_llama.cpp commit" in done.stderr


@pytest.mark.parametrize("name", ["IK_LLAMA_COMMIT", "_CPU_LICENCES", "_CUDA_LICENCES"])
def test_the_wheel_check_refuses_an_adapter_without_a_pin(tmp_path: Path, name: str) -> None:
    done = _run_wheel_check(tmp_path, "cpu", adapter_without=name)
    assert done.returncode != 0
    assert f"the adapter at the lilbee tag has no {name}" in done.stderr


@pytest.mark.parametrize("count", [0, 2])
def test_the_wheel_check_wants_one_metadata_file(tmp_path: Path, count: int) -> None:
    done = _run_wheel_check(tmp_path, "cpu", metadata_files=count)
    assert done.returncode != 0
    assert f"the wheel holds {count} entries that end with .dist-info/METADATA" in done.stderr


def test_the_wheel_check_refuses_a_long_cuda_notice_that_names_no_library(tmp_path: Path) -> None:
    notice = {"licenses/NOTICE-NVIDIA-CUDA": "Attachment A\n" + "EULA text. " * 3000}
    done = _run_wheel_check(tmp_path, "cuda", text=notice)
    assert done.returncode != 0
    assert done.stderr.splitlines() == [
        f"dist-info/{_NVIDIA} lacks the text: {library}"
        for library in ("libcublasLt", "libcudart", "libcublas")
    ]


def test_the_wheel_check_without_its_arguments_prints_the_usage() -> None:
    argv = [sys.executable, "-I", str(_WHEEL_CHECK)]
    done = subprocess.run(argv, capture_output=True, encoding="utf-8", check=False)
    assert done.returncode == 1
    assert "Usage: check_ik_wheel.py" in done.stderr
