"""Each adapter pins the version that the installed build runs, with the rest of its record."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

import pytest

from lilbee._generated.engine_archs import ENGINE_LLAMA_CPP_REF
from lilbee.catalog import runnable
from lilbee.providers.fleet import engine_manifest
from lilbee.providers.fleet.engine_record import load_licences
from lilbee.providers.fleet.engines import ik_llama, llama, mistral, mlx, openvino, ovms, tei
from lilbee.providers.fleet.engines.base import PORT_SLOT, EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.host_caps import HostArch, HostCaps, HostOS
from lilbee.providers.fleet.memory_types import MemoryKind
from tests.test_engine_update import HOST

NEWER = "9.9.9"
DIGEST = "d" * 64
PLATFORMS = {"linux-x86_64-cpu": {"wheel": "x.whl"}}
WINDOWS = replace(HOST, os=HostOS.WINDOWS)
FIXED_RESERVE = {"sizing": None, "rule": MemoryKind.FIXED_RESERVE.value}
NO_MEMORY_RULE = {"sizing": None, "rule": None}
COMPILED = {
    EngineName.LLAMA: llama._WHEEL_VERSION,
    EngineName.IK_LLAMA: ik_llama.VERSION,
    EngineName.MISTRAL: mistral._VERSION,
    EngineName.TEI: tei._VERSION,
    EngineName.MLX: mlx._VERSION,
    EngineName.OPENVINO: openvino._VERSION,
    EngineName.OVMS: ovms._VERSION,
}
PACK_ENGINE = {EngineName.OPENVINO: EngineName.LLAMA.value}
MODULES = {
    EngineName.LLAMA: llama,
    EngineName.IK_LLAMA: ik_llama,
    EngineName.MISTRAL: mistral,
    EngineName.TEI: tei,
    EngineName.MLX: mlx,
    EngineName.OPENVINO: openvino,
    EngineName.OVMS: ovms,
}


def _fixed_fields(name: EngineName, host: HostCaps) -> dict[str, Any]:
    """The fields of the record that the installed build does not change."""
    windows = host.os is HostOS.WINDOWS
    fixed: dict[EngineName, dict[str, Any]] = {
        EngineName.LLAMA: {
            "upstream_ref": ENGINE_LLAMA_CPP_REF,
            "tool": "llama-server",
            "libraries": llama._PIN_LIBRARIES,
            "launch": llama._PIN_LAUNCH,
            "memory": {"sizing": llama._PIN_SIZING, "rule": None},
            "licenses": llama._PACK_LICENCES,
        },
        EngineName.IK_LLAMA: {
            "upstream_ref": ik_llama.IK_LLAMA_COMMIT,
            "tool": "llama-server",
            "launch": ik_llama._PIN_LAUNCH,
            "memory": {"sizing": ik_llama._PIN_SIZING, "rule": None},
            "licenses": ik_llama._CPU_LICENCES,
        },
        EngineName.MISTRAL: {
            "tool": mistral._TOOL,
            "launch": [mistral._TOOL, "serve"],
            "memory": FIXED_RESERVE,
            "licenses": mistral._UNPUBLISHED_LICENCES,
        },
        EngineName.TEI: {
            "tool": tei._TOOL,
            "launch": tei._PIN_LAUNCH,
            "memory": FIXED_RESERVE,
            "licenses": ["Apache-2.0"],
        },
        EngineName.MLX: {
            "tool": mlx._TOOL,
            "launch": [
                "{binary}",
                "--model",
                "{model}",
                "--host",
                "127.0.0.1",
                "--port",
                PORT_SLOT,
            ],
            "memory": FIXED_RESERVE,
            "licenses": mlx._LICENCES,
        },
        EngineName.OPENVINO: {
            "tool": openvino._TOOL,
            "launch": openvino._PIN_LAUNCH,
            "memory": NO_MEMORY_RULE,
            "licenses": openvino._LICENCES,
        },
        EngineName.OVMS: {
            "tool": ovms._TOOL,
            "launch": ovms._PIN_LAUNCH,
            "memory": NO_MEMORY_RULE,
            "licenses": ovms._WINDOWS_LICENCES if windows else ovms._LICENCES,
            "libraries": ovms._WINDOWS_PACK_LIBRARIES if windows else ovms._PACK_LIBRARIES,
        },
    }
    return fixed[name]


ARM = replace(HOST, arch=HostArch.ARM64)
HOSTS = [(name, HOST) for name in COMPILED] + [
    (EngineName.LLAMA, WINDOWS),
    (EngineName.LLAMA, ARM),
    (EngineName.OVMS, WINDOWS),
]


@dataclass
class Asked:
    """The calls that a pin record makes to the table, in order."""

    versions: list[tuple[Any, ...]] = field(default_factory=list)
    digests: list[tuple[Any, ...]] = field(default_factory=list)
    platforms: list[tuple[Any, ...]] = field(default_factory=list)


def _stand_in_for_the_table(monkeypatch: pytest.MonkeyPatch, module: Any) -> Asked:
    """Answer the version, digest and platforms of a pin record, and note each call."""
    asked = Asked()

    def pinned(*args: Any) -> str:
        asked.versions.append(args)
        return NEWER

    def digest(*args: Any) -> str:
        asked.digests.append(args)
        return DIGEST

    def platforms(*args: Any) -> dict[str, dict[str, str]]:
        asked.platforms.append(args)
        return PLATFORMS

    for holder in (engine_manifest, module):
        monkeypatch.setattr(holder, "pinned_version", pinned, raising=False)
        monkeypatch.setattr(holder, "pack_platforms", platforms, raising=False)
        monkeypatch.setattr(holder, "pack_digest", digest, raising=False)
    return asked


def test_an_ik_llama_cuda_build_pins_the_cuda_licences(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: HOST)
    monkeypatch.setattr(
        ik_llama.IkLlamaAdapter,
        "pick_build",
        lambda self, host: SimpleNamespace(backend=ik_llama.IkBackend.CUDA),
    )
    _stand_in_for_the_table(monkeypatch, ik_llama)
    record = dict(ADAPTERS[EngineName.IK_LLAMA].pin_record())
    assert record["backend"] == "cuda"
    assert record["licenses"] == ik_llama._CUDA_LICENCES


@pytest.mark.parametrize(
    ("name", "host"), HOSTS, ids=[f"{n.value}-{h.os.value}-{h.arch.value}" for n, h in HOSTS]
)
def test_the_pin_record_names_the_installed_build_in_every_field_that_follows_it(
    name: EngineName, host: HostCaps, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    called = _stand_in_for_the_table(monkeypatch, MODULES[name])
    asked, digested, platformed = called.versions, called.digests, called.platforms

    record = dict(ADAPTERS[name].pin_record())

    engine = PACK_ENGINE.get(name, name.value)
    [(_, compiled, seen_host, backend)] = asked
    assert (asked[0][0], compiled, seen_host) == (engine, COMPILED[name], host)
    assert backend is not None
    assert platformed == [(engine, NEWER, host, backend)]
    expected = {
        "engine": name.value,
        "version": NEWER,
        "backend": None if name is EngineName.LLAMA else backend,
        "platforms": PLATFORMS,
        **_fixed_fields(name, host),
    }
    cell = f"{host.os.value}-{host.arch.value}-{backend}"
    if published := load_licences().get(engine, {}).get(cell):
        expected["licenses"] = [published]
    if name is not EngineName.LLAMA:
        expected["sha256"] = DIGEST
        assert digested == [(engine, NEWER, host, backend)]
    assert record == expected
