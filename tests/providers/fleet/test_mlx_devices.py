"""The mlx adapter lists the GPU that its own pack reports, read once for each pack."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.engines import mlx as mlx_module
from lilbee.providers.fleet.engines.mlx import MLX
from lilbee.providers.roles import EngineBackend

_SERVER = (
    Path(__file__).parents[3]
    / "packaging"
    / "engine-mlx"
    / "lilbee_engine_mlx"
    / "mlx_embed_server.py"
)
_WORKING_SET = 30150672384
_ANSWER = json.dumps({"metal": True, "name": "Apple M3 Pro", "working_set": _WORKING_SET})


@pytest.fixture(autouse=True)
def _fresh_device_reads() -> None:
    mlx_module._read_pack_device.cache_clear()


def _binary(tmp_path: Path) -> Path:
    return tmp_path / "pack" / "bin" / "mlx-lm-server"


def _answer(monkeypatch: pytest.MonkeyPatch, output: str, returncode: int = 0) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake(argv: list[str], **_kwargs: object) -> tuple[str, int]:
        calls.append(argv)
        return output, returncode

    monkeypatch.setattr(mlx_module, "run_bounded", fake)
    return calls


def test_the_gpu_comes_from_the_pack_interpreter_beside_the_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _answer(monkeypatch, _ANSWER)
    probe = MLX.discover_devices(_binary(tmp_path))
    assert calls[0] == [
        str(tmp_path / "pack" / "python" / "bin" / "python3"),
        "-I",
        str(tmp_path / "pack" / "mlx_embed_server.py"),
        "--list-devices",
    ]
    (device,) = probe.devices
    assert (device.backend, device.index, device.name) == ("MTL", 0, "Apple M3 Pro")
    assert (device.total_bytes, device.free_bytes, device.unified) == (
        _WORKING_SET,
        _WORKING_SET,
        True,
    )
    assert (probe.spoke_protocol, probe.has_listing, probe.backend) == (
        True,
        True,
        EngineBackend.METAL,
    )


def test_a_pack_is_read_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _answer(monkeypatch, _ANSWER)
    MLX.discover_devices(_binary(tmp_path))
    MLX.discover_devices(_binary(tmp_path))
    assert len(calls) == 1


def test_a_second_pack_is_read_on_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _answer(monkeypatch, _ANSWER)
    MLX.discover_devices(_binary(tmp_path))
    MLX.discover_devices(_binary(tmp_path / "other"))
    assert len(calls) == 2


def test_a_host_without_metal_answers_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(monkeypatch, json.dumps({"metal": False}))
    probe = MLX.discover_devices(_binary(tmp_path))
    assert (probe.devices, probe.spoke_protocol, probe.backend) == ([], True, EngineBackend.CPU)


def test_a_failed_read_is_not_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(monkeypatch, "boom", returncode=1)
    with pytest.raises(ProviderError, match=r"The mlx engine did not report its GPU \(exit 1\)"):
        MLX.discover_devices(_binary(tmp_path))
    _answer(monkeypatch, _ANSWER)
    assert len(MLX.discover_devices(_binary(tmp_path)).devices) == 1


def test_a_read_that_cannot_run_names_the_engine_and_the_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_argv: list[str], **_kwargs: object) -> tuple[str, int]:
        raise subprocess.TimeoutExpired("python3", 60)

    monkeypatch.setattr(mlx_module, "run_bounded", refuse)
    with pytest.raises(ProviderError, match=r"did not report .*lilbee engine install") as raised:
        MLX.discover_devices(_binary(tmp_path))
    assert raised.value.kind is ProviderErrorKind.SERVER


def test_a_missing_interpreter_is_a_provider_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(argv: list[str], **_kwargs: object) -> tuple[str, int]:
        raise FileNotFoundError(argv[0])

    monkeypatch.setattr(mlx_module, "run_bounded", missing)
    with pytest.raises(ProviderError, match="did not report its GPU"):
        MLX.discover_devices(_binary(tmp_path))


@pytest.mark.parametrize(
    "output", ["not json", "[]", "{}", json.dumps({"metal": True, "name": "x"})]
)
def test_an_unreadable_answer_names_what_was_printed(
    output: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer(monkeypatch, output)
    with pytest.raises(ProviderError, match="unreadable answer"):
        MLX.discover_devices(_binary(tmp_path))


_STUB_MLX = """
class metal:
    @staticmethod
    def is_available():
        return {available}

def device_info():
    info = {{"device_name": "{name}", "architecture": "applegpu_g15s"}}
    if {gpu_default}:
        info["max_recommended_working_set_size"] = {working_set}
    return info
"""


def _run_the_program_on_a_stub_mlx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, available: bool, gpu_default: bool
) -> None:
    """Run the real server script with ``--list-devices`` over a stub ``mlx.core``.

    ``gpu_default`` False stands for the CPU as the default device, which reports no working set
    even while ``available`` is True, as the real runtime does.
    """
    package = tmp_path / "stub" / "mlx"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    name = "Apple M3 Pro" if gpu_default else "cpu"
    (package / "core.py").write_text(
        _STUB_MLX.format(
            available=available, gpu_default=gpu_default, name=name, working_set=_WORKING_SET
        ),
        encoding="utf-8",
    )
    script = tmp_path / "stub" / _SERVER.name
    shutil.copy(_SERVER, script)

    def run_the_program(argv: list[str], **_kwargs: object) -> tuple[str, int]:
        # The pack runs the script with -I; that mode drops the script folder from the path,
        # which is where the stub mlx lives, so the stub run omits it and keeps the flag.
        done = subprocess.run(
            [sys.executable, str(script), argv[-1]],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        return done.stdout, done.returncode

    monkeypatch.setattr(mlx_module, "run_bounded", run_the_program)


def test_the_real_program_reads_the_gpu_of_a_metal_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_the_program_on_a_stub_mlx(tmp_path, monkeypatch, available=True, gpu_default=True)
    probe = MLX.discover_devices(_binary(tmp_path))
    (device,) = probe.devices
    assert (device.name, device.total_bytes, probe.backend) == (
        "Apple M3 Pro",
        _WORKING_SET,
        EngineBackend.METAL,
    )


@pytest.mark.parametrize(
    ("available", "gpu_default"),
    [(False, False), (True, False), (False, True)],
    ids=[
        "no-metal",
        "metal-with-the-cpu-as-default-device",
        "metal-unavailable-though-the-device-reports-a-working-set",
    ],
)
def test_the_real_program_answers_cpu_when_the_default_device_has_no_working_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, available: bool, gpu_default: bool
) -> None:
    _run_the_program_on_a_stub_mlx(
        tmp_path, monkeypatch, available=available, gpu_default=gpu_default
    )
    probe = MLX.discover_devices(_binary(tmp_path))
    assert (probe.devices, probe.spoke_protocol, probe.backend) == ([], True, EngineBackend.CPU)
