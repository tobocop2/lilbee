"""Pin cmake_args.sh flag emission for every build cell."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the script under test is POSIX shell"
)

# Every x86_64 cell, split by CPU strategy. The union plus _ARM_CELLS is the
# script's whole case table; a new cell must join one of these lists.
_DISPATCH_CELLS = [
    ("cpu", "macOS"),
    ("cpu", "Linux"),
    ("cpu", "Windows"),
    ("vulkan", "Linux"),
]
_CAPPED_CELLS = [
    ("vulkan", "Windows"),
    *[(f"cu12{n}", os) for n in range(1, 6) for os in ("Linux", "Windows")],
    ("rocm", "Linux"),
]
_ARM_CELLS = [("cpu", "macOS", "arm64"), ("metal", "macOS", "arm64")]

_SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "tools/wheel-build/cmake_args.sh"


def _flags(backend: str, runner_os: str, target_arch: str, **extra: str) -> list[str]:
    """The CMAKE_ARGS the script emits for one build cell."""
    result = subprocess.run(
        ["bash", str(_SCRIPT), "--print"],
        capture_output=True,
        encoding="utf-8",
        env={
            "BACKEND": backend,
            "RUNNER_OS": runner_os,
            "TARGET_ARCH": target_arch,
            "PATH": "/usr/bin:/bin",
            **extra,
        },
        check=True,
    )
    return result.stdout.split()


@pytest.mark.parametrize(("backend", "runner_os"), _DISPATCH_CELLS)
def test_converted_x86_cells_build_runtime_dispatch(backend: str, runner_os: str) -> None:
    flags = _flags(backend, runner_os, "x86_64")
    assert "-DGGML_BACKEND_DL=ON" in flags
    assert "-DGGML_CPU_ALL_VARIANTS=ON" in flags
    # An AVX cap on a dispatch build would cap every variant.
    assert "-DGGML_AVX2=OFF" not in flags


def test_the_windows_vulkan_engine_pack_picks_the_cpu_variant_at_runtime() -> None:
    flags = _flags("vulkan", "Windows", "x86_64", ENGINE_SERVER_ONLY="1")
    assert {"-DGGML_BACKEND_DL=ON", "-DGGML_CPU_ALL_VARIANTS=ON", "-DGGML_VULKAN=ON"} <= set(flags)
    assert "-DGGML_AVX2=OFF" not in flags


def test_vulkan_linux_dispatch_keeps_the_vulkan_backend() -> None:
    flags = _flags("vulkan", "Linux", "x86_64")
    assert "-DGGML_VULKAN=ON" in flags


@pytest.mark.parametrize("runner_os", ["Linux", "Windows", "macOS"])
def test_openvino_is_not_a_cell_here(runner_os: str) -> None:
    # The OpenVINO pack builds in llama_gpu_manylinux.sh with its own flags.
    result = subprocess.run(
        ["bash", str(_SCRIPT), "--print"],
        capture_output=True,
        encoding="utf-8",
        env={
            "BACKEND": "openvino",
            "RUNNER_OS": runner_os,
            "TARGET_ARCH": "x86_64",
            "PATH": "/usr/bin:/bin",
        },
        check=False,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert f"unknown backend 'openvino' on {runner_os}" in result.stderr


def test_macos_arm64_cpu_stays_single_variant() -> None:
    flags = _flags("cpu", "macOS", "arm64")
    assert "-DGGML_BACKEND_DL=ON" not in flags
    assert "-DGGML_CPU_ALL_VARIANTS=ON" not in flags


@pytest.mark.parametrize(("backend", "runner_os"), _CAPPED_CELLS)
def test_deferred_gpu_cells_keep_the_avx_cap(backend: str, runner_os: str) -> None:
    flags = _flags(backend, runner_os, "x86_64")
    assert "-DGGML_AVX=ON" in flags
    assert "-DGGML_AVX2=OFF" in flags
    assert "-DGGML_CPU_ALL_VARIANTS=ON" not in flags


@pytest.mark.parametrize(
    ("runner_os", "target_arch"),
    [(o, a) for o in ("Linux", "Windows", "macOS") for a in ("x86_64", "arm64")],
)
def test_sycl_is_an_unknown_backend(runner_os: str, target_arch: str) -> None:
    result = subprocess.run(
        ["bash", str(_SCRIPT), "--print"],
        capture_output=True,
        encoding="utf-8",
        env={
            "BACKEND": "sycl",
            "RUNNER_OS": runner_os,
            "TARGET_ARCH": target_arch,
            "PATH": "/usr/bin:/bin",
        },
        check=False,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert "unknown backend 'sycl'" in result.stderr


@pytest.mark.parametrize(
    ("backend", "runner_os", "target_arch"),
    [(b, o, "x86_64") for b, o in _DISPATCH_CELLS + _CAPPED_CELLS] + _ARM_CELLS,
)
def test_no_cell_downloads_ui_assets(backend: str, runner_os: str, target_arch: str) -> None:
    flags = _flags(backend, runner_os, target_arch)
    assert "-DLLAMA_BUILD_UI=OFF" in flags
    assert "-DLLAMA_USE_PREBUILT_UI=OFF" in flags


_LINUX_GCC_CELLS = [(b, o) for b, o in _DISPATCH_CELLS + _CAPPED_CELLS if o == "Linux"]


@pytest.mark.parametrize(("backend", "runner_os"), [c for c in _LINUX_GCC_CELLS if c[0] != "rocm"])
def test_linux_gcc_cells_build_without_openmp(backend: str, runner_os: str) -> None:
    # GCC's libgomp is not in the build tree, so the bundle cannot carry it (#2361).
    assert "-DGGML_OPENMP=OFF" in _flags(backend, runner_os, "x86_64")


@pytest.mark.parametrize(
    ("backend", "runner_os"),
    [c for c in _DISPATCH_CELLS + _CAPPED_CELLS if c[1] != "Linux" or c[0] == "rocm"],
)
def test_cells_that_bundle_their_own_openmp_keep_it(backend: str, runner_os: str) -> None:
    # ROCm ships clang's runtime, Windows ships vcomp140, macOS never had libgomp.
    assert not any(f.startswith("-DGGML_OPENMP") for f in _flags(backend, runner_os, "x86_64"))


def test_the_linux_openmp_cells_are_a_nonempty_set() -> None:
    assert {"cpu", "vulkan", "cu124"} <= {b for b, _ in _LINUX_GCC_CELLS}


def test_the_windows_cuda_engine_pack_builds_like_the_linux_one() -> None:
    flags = _flags("cu124", "Windows", "x86_64", ENGINE_SERVER_ONLY="1")
    assert {"-DGGML_BACKEND_DL=ON", "-DGGML_CPU_ALL_VARIANTS=ON", "-DGGML_CUDA=ON"} <= set(flags)
    assert any(f.startswith("-DGGML_CUDA_CCCL_VERSION=v") for f in flags)
    # The compute floor of the pack is the default architecture list of llama.cpp.
    assert not any(f.startswith("-DCMAKE_CUDA_ARCHITECTURES") for f in flags)


@pytest.mark.parametrize(
    ("runner_os", "server_only"), [("Windows", ""), ("Linux", "1")], ids=["executable", "linux"]
)
def test_other_cuda_builds_keep_their_flags(runner_os: str, server_only: str) -> None:
    flags = _flags("cu124", runner_os, "x86_64", ENGINE_SERVER_ONLY=server_only)
    assert "-DCMAKE_CUDA_ARCHITECTURES=all-major" in flags
    assert "-DGGML_BACKEND_DL=ON" not in flags


@pytest.mark.skipif(sys.platform == "win32", reason="runs cmake_args.sh with bash")
def test_the_metal_build_keeps_core_graphics_linked() -> None:
    # macOS 14 hands a Metal device only to a process that loads CoreGraphics, and the
    # linker drops a framework that no symbol uses unless it is marked needed.
    flags = _flags("metal", "macOS", "arm64")
    assert "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-needed_framework,CoreGraphics" in flags
