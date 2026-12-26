"""Tests for the engine-bundle gate that keeps a backend-less wheel off a release."""

from __future__ import annotations

import importlib.util
import shlex
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from tests._elf_fixture import elf_file as _elf
from tests._macho_fixture import (
    CORE_GRAPHICS,
    LC_LOAD_WEAK_DYLIB,
    METAL,
    macho_file,
    metal_library,
)
from tests._pe_fixture import pe_file as _pe
from tests._workflow_steps import commands, steps

_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "qa" / "assert_engine_bundle.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("assert_engine_bundle", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


acb = _load()


def _tools(windows: bool) -> tuple[str, str]:
    """The two engine tools that the llama.cpp bundle carries, as *windows* or not names them."""
    suffix = ".exe" if windows else ""
    return (f"llama-swap{suffix}", f"gguf-parser{suffix}")


_LINUX_RUNTIME = ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12")
_WINDOWS_RUNTIME = ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll")
_WINDOWS_CRT = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll")
# What a rocm wheel must carry beside libggml-hip.so.
_ROCM_RUNTIME = (
    "libamdhip64.so.7",
    "librocblas.so.4",
    "libhipblas.so.3",
    "rocblas/library/TensileLibrary.dat",
)
# What a runtime-dispatch cell ships instead of a single libggml-cpu.
_LINUX_VARIANTS = ("libggml-cpu-x64.so", "libggml-cpu-haswell.so", "libggml-cpu-sapphirerapids.so")
_WINDOWS_VARIANTS = ("ggml-cpu-x64.dll", "ggml-cpu-haswell.dll")


def _content(entry: str) -> bytes:
    """The bytes of a bundled file: a Metal backend is read, every other file is not."""
    return metal_library() if entry.startswith("libggml-metal") else b"x"


def _wheel(tmp_path: Path, name: str, bin_files: tuple[str, ...]) -> Path:
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as zf:
        for entry in (*bin_files, *_tools("win_amd64" in name)):
            zf.writestr(f"lilbee_engine_llama_cpp/bin/{entry}", _content(entry))
    return path


def test_linux_cuda_wheel_without_runtime_is_rejected(tmp_path: Path) -> None:
    # The shipped-broken shape: ggml-cuda present, the runtime it links absent.
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.cu125-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-cuda.so"),
    )
    problems = acb.check(wheel)
    assert len(problems) == 3
    assert any("libcudart.so" in p for p in problems)
    assert any("libcublasLt.so" in p for p in problems)


def test_linux_cuda_wheel_with_runtime_passes(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.cu125-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-cuda.so", *_LINUX_RUNTIME),
    )
    assert acb.check(wheel) == []


def test_windows_cuda_wheel_without_runtime_is_rejected(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.cu125-py3-none-win_amd64.whl",
        ("llama-server.exe", "ggml-cuda.dll", *_WINDOWS_CRT),
    )
    assert len(acb.check(wheel)) == 3


def test_windows_cuda_wheel_with_runtime_passes(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.cu125-py3-none-win_amd64.whl",
        ("llama-server.exe", "ggml-cuda.dll", *_WINDOWS_RUNTIME, *_WINDOWS_CRT),
    )
    assert acb.check(wheel) == []


def test_cuda_detected_from_payload_not_filename(tmp_path: Path) -> None:
    # A freshly built wheel has no -1.cu125- build tag; that is added at attach time.
    # Detection must still fire, or the gate silently passes every build artifact.
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-py3-none-win_amd64.whl",
        ("llama-server.exe", "ggml-cuda.dll", *_WINDOWS_CRT),
    )
    assert len(acb.check(wheel)) == 3


def test_non_cuda_wheel_passes(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.cpu-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", *_LINUX_VARIANTS),
    )
    assert acb.check(wheel) == []


def test_non_cuda_wheel_carrying_cuda_runtime_is_rejected(tmp_path: Path) -> None:
    # Guards the other direction: the copy step must stay scoped to CUDA backends.
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.vulkan-py3-none-win_amd64.whl",
        ("llama-server.exe", "ggml-vulkan.dll", "cudart64_12.dll", *_WINDOWS_CRT),
    )
    problems = acb.check(wheel)
    assert len(problems) == 1
    assert "non-CUDA wheel ships CUDA runtime" in problems[0]


def _vulkan_windows_wheel(tmp_path: Path, imports: tuple[str, ...]) -> Path:
    """A vulkan wheel whose exe imports *imports*; it holds msvcp140.dll and no other runtime."""
    path = tmp_path / "lilbee_engine_llama_cpp-1.0-1.vulkan-py3-none-win_amd64.whl"
    files = {
        "llama-server.exe": _pe(("kernel32.dll", *imports)),
        "ggml-vulkan.dll": b"x",
        "msvcp140.dll": _pe(("kernel32.dll",)),
        **dict.fromkeys(_tools(windows=True), b"x"),
    }
    with zipfile.ZipFile(path, "w") as zf:
        for entry, data in files.items():
            zf.writestr(f"lilbee_engine_llama_cpp/bin/{entry}", data)
    return path


def test_windows_wheel_whose_exe_imports_a_missing_msvc_runtime_dll_is_rejected(
    tmp_path: Path,
) -> None:
    # A wheel ships only the runtime DLLs its files import, so the import check rejects a miss.
    imports = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")
    problems = acb.check(_vulkan_windows_wheel(tmp_path, imports))
    assert len(problems) == 1
    assert "llama-server.exe imports vcruntime140.dll, vcruntime140_1.dll" in problems[0]
    assert "msvcp140.dll" not in problems[0]


def test_windows_wheel_whose_exe_does_not_import_a_runtime_dll_may_lack_it(
    tmp_path: Path,
) -> None:
    assert acb.check(_vulkan_windows_wheel(tmp_path, ("msvcp140.dll",))) == []


def test_empty_bin_dir_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "lilbee_engine_llama_cpp-1.0-py3-none-win_amd64.whl"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("lilbee_engine_llama_cpp/__init__.py", b"")
    assert acb.check(path) == [f"{path.name}: no lilbee_engine_llama_cpp/bin/ payload at all"]


def test_macos_cuda_payload_asserts_nothing(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-py3-none-macosx_11_0_arm64.whl",
        ("llama-server", "libggml-cuda.so"),
    )
    assert acb.check(wheel) == []


def test_rocm_wheel_without_the_hip_backend_is_rejected(tmp_path: Path) -> None:
    # The shape that shipped: BACKEND=rocm, and the bundle holds only the CPU
    # backend because the cmake flag naming it was ignored.
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.rocm-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-base.so", "libggml-cpu.so"),
    )
    problems = acb.check(wheel)
    assert len(problems) == 1
    assert "libggml-hip.so" in problems[0]


def test_rocm_wheel_with_the_hip_backend_passes(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.rocm-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-cpu.so", "libggml-hip.so", *_ROCM_RUNTIME),
    )
    assert acb.check(wheel) == []


def test_a_versioned_soname_alone_satisfies_the_backend_check(tmp_path: Path) -> None:
    # The engine links by SONAME, so the versioned file is the real library and
    # the bare name is a symlink beside it. A bundle that carries only the former
    # is complete, and failing it would be a false alarm.
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.rocm-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-cpu.so", "libggml-hip.so.0.15.1", *_ROCM_RUNTIME),
    )
    assert acb.check(wheel) == []


def test_backend_argument_covers_a_wheel_built_before_its_tag_is_added(tmp_path: Path) -> None:
    # A freshly built artifact has no -1.rocm- tag, and that is exactly where the
    # gate has to fire: at build time, on the runner that produced it.
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-cpu.so"),
    )
    assert acb.check(wheel) == []
    problems = acb.check(wheel, backend="rocm")
    assert len(problems) == 1
    assert "libggml-hip.so" in problems[0]


def test_windows_vulkan_wheel_without_its_backend_is_rejected(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.vulkan-py3-none-win_amd64.whl",
        ("llama-server.exe", "ggml-cpu.dll", *_WINDOWS_CRT),
    )
    problems = acb.check(wheel)
    assert len(problems) == 1
    assert "ggml-vulkan.dll" in problems[0]


def test_macos_metal_wheel_checks_the_dylib_name(tmp_path: Path) -> None:
    missing = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.metal-py3-none-macosx_11_0_arm64.whl",
        ("llama-server", "libggml-cpu.dylib"),
    )
    problems = acb.check(missing)
    assert len(problems) == 1
    assert "libggml-metal.dylib" in problems[0]

    present = _wheel(
        tmp_path,
        "ok-1.0-1.metal-py3-none-macosx_11_0_arm64.whl",
        ("llama-server", "libggml-cpu.dylib", "libggml-metal.0.15.1.dylib"),
    )
    assert acb.check(present) == []


def test_every_cuda_flavor_maps_to_the_cuda_backend_library(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.cu124-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-cpu.so", *_LINUX_RUNTIME),
    )
    problems = acb.check(wheel)
    assert len(problems) == 1
    assert "libggml-cuda.so" in problems[0]


def test_an_unrecognised_backend_asserts_nothing(tmp_path: Path) -> None:
    # A new flavor should not fail the gate before anyone teaches it the name of
    # the library that flavor builds.
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.cann-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-cpu.so"),
    )
    assert acb.check(wheel) == []


def test_rocm_wheel_without_the_runtime_is_rejected(tmp_path: Path) -> None:
    # The backend is present but the libraries it links are not, so it loads on a
    # machine with ROCm installed and silently falls back to CPU everywhere else.
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.rocm-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-cpu.so", "libggml-hip.so"),
    )
    problems = acb.check(wheel)
    assert len(problems) == len(_ROCM_RUNTIME)
    assert any("libamdhip64" in p for p in problems)
    assert any("rocblas/library" in p for p in problems)


def test_rocm_wheel_with_the_runtime_passes(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.rocm-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-cpu.so", "libggml-hip.so", *_ROCM_RUNTIME),
    )
    assert acb.check(wheel) == []


def test_rocm_wheel_without_the_tensile_kernels_is_rejected(tmp_path: Path) -> None:
    # rocBLAS loads these as data at runtime rather than linking them, so the
    # library resolves and then fails on the first matrix multiply.
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.rocm-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-hip.so", *_ROCM_RUNTIME[:3]),
    )
    problems = acb.check(wheel)
    assert len(problems) == 1
    assert "rocblas/library" in problems[0]


def test_a_rocm_soname_bump_does_not_fail_the_gate(tmp_path: Path) -> None:
    # The gate must key on the library, not the ROCm release that produced it, or
    # every upgrade is a red build for a wheel that is in fact correct.
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.rocm-py3-none-manylinux_2_17_x86_64.whl",
        (
            "llama-server",
            "libggml-hip.so",
            "libamdhip64.so.9",
            "librocblas.so.10",
            "libhipblas.so.42",
            "rocblas/library/TensileLibrary.dat",
        ),
    )
    assert acb.check(wheel) == []


def test_a_non_rocm_wheel_is_not_asked_for_the_rocm_runtime(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.vulkan-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-vulkan.so", "libvulkan.so.1", *_LINUX_VARIANTS),
    )
    assert acb.check(wheel) == []


def test_cpu_linux_wheel_with_a_single_cpu_library_is_rejected(tmp_path: Path) -> None:
    # The pre-dispatch shape: one libggml-cpu.so carrying only the AVX baseline.
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.cpu-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-cpu.so"),
    )
    problems = acb.check(wheel)
    assert len(problems) == 1
    assert "libggml-cpu-<variant>.so" in problems[0]


def test_cpu_windows_wheel_needs_variant_modules(tmp_path: Path) -> None:
    single = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.cpu-py3-none-win_amd64.whl",
        ("llama-server.exe", "ggml-cpu.dll", *_WINDOWS_CRT),
    )
    problems = acb.check(single)
    assert len(problems) == 1
    assert "ggml-cpu-<variant>.dll" in problems[0]

    dispatched = _wheel(
        tmp_path,
        "ok-1.0-1.cpu-py3-none-win_amd64.whl",
        ("llama-server.exe", *_WINDOWS_VARIANTS, *_WINDOWS_CRT),
    )
    assert acb.check(dispatched) == []


def test_a_lone_variant_module_is_rejected(tmp_path: Path) -> None:
    # One variant means the build host's instruction set, not runtime dispatch.
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.cpu-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-cpu-haswell.so"),
    )
    problems = acb.check(wheel)
    assert len(problems) == 1
    assert "libggml-cpu-<variant>.so" in problems[0]


def test_vulkan_linux_wheel_is_not_asked_for_the_host_loader(tmp_path: Path) -> None:
    # The host driver install supplies the loader; the pack build refuses to ship it.
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.vulkan-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-vulkan.so", *_LINUX_VARIANTS),
    )
    assert acb.check(wheel) == []


def test_vulkan_linux_wheel_without_its_backend_is_still_rejected(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.vulkan-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", *_LINUX_VARIANTS),
    )
    problems = acb.check(wheel)
    assert len(problems) == 1
    assert "libggml-vulkan.so" in problems[0]


def test_vulkan_linux_wheel_with_one_cpu_variant_is_rejected(tmp_path: Path) -> None:
    # The host-loader exemption must not skip the runtime CPU dispatch rule.
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.vulkan-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-vulkan.so", "libggml-cpu-haswell.so"),
    )
    problems = acb.check(wheel)
    assert len(problems) == 1
    assert "libggml-cpu-<variant>.so" in problems[0]


def test_vulkan_windows_wheel_is_not_asked_for_variants_or_loader(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.vulkan-py3-none-win_amd64.whl",
        ("llama-server.exe", "ggml-vulkan.dll", "ggml-cpu.dll", *_WINDOWS_CRT),
    )
    assert acb.check(wheel) == []


def test_main_passes_the_backend_through(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-cpu.so"),
    )
    assert acb.main(["--backend", "rocm", str(wheel)]) == 1
    assert "libggml-hip.so" in capsys.readouterr().err


def test_main_returns_nonzero_and_names_the_wheel(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.cu125-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-cuda.so"),
    )
    assert acb.main([str(wheel)]) == 1
    assert "libcudart.so" in capsys.readouterr().err


def test_main_returns_zero_on_a_good_wheel(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.cu125-py3-none-manylinux_2_17_x86_64.whl",
        ("llama-server", "libggml-cuda.so", *_LINUX_RUNTIME),
    )
    assert acb.main([str(wheel)]) == 0


def test_main_rejects_a_missing_file(tmp_path: Path) -> None:
    assert acb.main([str(tmp_path / "nope.whl")]) == 1


def test_main_with_no_arguments_is_a_usage_error() -> None:
    assert acb.main([]) == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))


_ROCM_PAYLOAD = (
    "libggml-hip.so",
    "libamdhip64.so.7",
    "librocblas.so.5",
    "libhipblas.so.3",
    "rocblas/library/kernels.dat",
)
_ROCM_WHEEL = "lilbee_engine_llama_cpp-0.1-1.rocm-py3-none-manylinux_2_17_x86_64.whl"


def test_a_wheel_too_big_to_upload_is_a_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GitHub caps one artifact at 2 GiB, and a bundled ROCm engine is the one near it."""
    wheel = _wheel(tmp_path, _ROCM_WHEEL, _ROCM_PAYLOAD)
    monkeypatch.setattr(acb, "WHEEL_SIZE_LIMIT", 1)
    assert any("exceeds the" in p for p in acb.check(wheel))


def test_a_wheel_within_the_limit_passes(tmp_path: Path) -> None:
    """The common case must not pay for the check with a false failure."""
    wheel = _wheel(tmp_path, _ROCM_WHEEL, _ROCM_PAYLOAD)
    assert acb.check(wheel) == []


def _server_wheel(
    tmp_path: Path, *, server: str | None = "llama-server", mode: int = 0o755, base: bool = True
) -> Path:
    path = tmp_path / "lilbee_engine_llama_cpp-1-1.cpu-py3-none-manylinux_2_34_x86_64.whl"
    with zipfile.ZipFile(path, "w") as zf:
        if server:
            info = zipfile.ZipInfo(f"lilbee_engine_llama_cpp/bin/{server}")
            info.external_attr = (0o100000 | mode) << 16
            zf.writestr(info, b"x")
        for tool in _tools(windows=False):
            info = zipfile.ZipInfo(f"lilbee_engine_llama_cpp/bin/{tool}")
            info.external_attr = 0o100755 << 16
            zf.writestr(info, b"x")
        zf.writestr("lilbee_engine_llama_cpp/bin/libggml-cpu-x64.so", b"x")
        zf.writestr("lilbee_engine_llama_cpp/bin/libggml-cpu-haswell.so", b"x")
        if base:
            zf.writestr("lilbee_engine_llama_cpp/bin/libggml-base.so.0.9.5", b"x")
    return path


def test_a_wheel_with_the_pinned_server_passes_the_server_check(tmp_path: Path) -> None:
    assert acb.check(_server_wheel(tmp_path), "cpu", tool="llama-server") == []


@pytest.mark.parametrize(
    ("server", "mode", "message"),
    [
        (None, 0o755, "has no llama-server in its bin directory"),
        ("gguf-parser", 0o755, "has no llama-server in its bin directory"),
        ("llama-server", 0o644, "without the execute bit"),
    ],
)
def test_a_wheel_whose_server_cannot_run_fails_the_server_check(
    tmp_path: Path, server: str | None, mode: int, message: str
) -> None:
    wheel = _server_wheel(tmp_path, server=server, mode=mode)
    problems = acb.check(wheel, "cpu", tool="llama-server")
    assert [p for p in problems if message in p]


@pytest.mark.parametrize("tool", ["llama-swap", "gguf-parser"])
def test_a_wheel_tool_without_the_execute_bit_fails_the_server_check(
    tmp_path: Path, tool: str
) -> None:
    wheel = _file_wheel(tmp_path, "w-1-py3-none-manylinux_2_34_x86_64.whl", {})
    with zipfile.ZipFile(wheel, "w") as zf:
        for entry in ("llama-server", *_tools(windows=False), *_LINUX_VARIANTS):
            info = zipfile.ZipInfo(f"lilbee_engine_llama_cpp/bin/{entry}")
            info.external_attr = (0o100644 if entry == tool else 0o100755) << 16
            zf.writestr(info, b"x")
    assert acb.check(wheel, "cpu", tool="llama-server") == [
        f"{wheel.name}: holds 'lilbee_engine_llama_cpp/bin/{tool}' without the execute bit"
    ]


def test_the_server_check_asks_for_no_library_of_one_engine(tmp_path: Path) -> None:
    wheel = _server_wheel(tmp_path, base=False)
    assert acb.check(wheel, "cpu", tool="llama-server") == []


def test_a_wheel_with_no_server_passes_when_no_tool_is_named(tmp_path: Path) -> None:
    assert acb.check(_server_wheel(tmp_path, server=None), "cpu") == []


def test_the_tool_flag_reaches_the_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _server_wheel(tmp_path, mode=0o644)
    assert acb.main(["--backend", "cpu", "--tool", "llama-server", str(wheel)]) == 1
    assert "without the execute bit" in capsys.readouterr().err


def test_a_wheel_without_the_named_library_passes_without_the_flag(tmp_path: Path) -> None:
    wheel = _server_wheel(tmp_path, base=False)
    assert acb.main(["--tool", "llama-server", str(wheel)]) == 0


def test_a_wheel_without_the_named_library_fails_with_the_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _server_wheel(tmp_path, base=False)
    args = ["--tool", "llama-server", "--library", "ggml-base", str(wheel)]
    assert acb.main(args) == 1
    assert "no library file for 'ggml-base'" in capsys.readouterr().err


def test_a_library_outside_the_package_of_the_server_does_not_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _server_wheel(tmp_path, base=False)
    with zipfile.ZipFile(wheel, "a") as zf:
        zf.writestr("other_package/libggml-base.so", b"x")
    args = ["--tool", "llama-server", "--library", "ggml-base", str(wheel)]
    assert acb.main(args) == 1
    assert "no library file for 'ggml-base'" in capsys.readouterr().err


def test_a_wheel_with_the_named_library_passes_with_the_flag(tmp_path: Path) -> None:
    wheel = _server_wheel(tmp_path)
    assert acb.main(["--tool", "llama-server", "--library", "ggml-base", str(wheel)]) == 0


def test_every_named_library_is_required(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _server_wheel(tmp_path)
    args = ["--tool", "llama-server", "--library", "ggml-base", "--library", "ggml-rpc", str(wheel)]
    assert acb.main(args) == 1
    err = capsys.readouterr().err
    assert "'ggml-rpc'" in err
    assert "'ggml-base'" not in err


def test_a_library_without_a_tool_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _server_wheel(tmp_path)
    assert acb.main(["--library", "ggml-base", str(wheel)]) == 2
    assert "usage:" in capsys.readouterr().err


_WORKFLOWS = _SCRIPT.parents[2] / ".github" / "workflows"


def _bundle_check_calls(workflow: Path) -> list[list[str]]:
    """Return the argument list of each assert_engine_bundle.py call in a workflow's run scripts."""
    document = yaml.safe_load(workflow.read_text(encoding="utf-8"))
    calls: list[list[str]] = []
    for job in document["jobs"].values():
        for step in job["steps"]:
            script = step.get("run", "").replace("\\\n", " ")
            lexer = shlex.shlex(script, posix=True, punctuation_chars=";&|()\n")
            lexer.whitespace = " \t\r"
            lexer.whitespace_split = True
            lexer.commenters = "#"
            words = list(lexer)
            for index, word in enumerate(words):
                if word.endswith("assert_engine_bundle.py"):
                    end = index + 1
                    while end < len(words) and not set(words[end]) <= set(";&|()\n"):
                        end += 1
                    calls.append(words[index + 1 : end])
    return calls


def _flag_values(args: list[str], flag: str) -> list[str]:
    return [args[i + 1] for i, arg in enumerate(args[:-1]) if arg == flag]


_FOLDER_MODES = ("--prune-runtime", "--imports-only")


def _assert_asks_for_ggml_base(workflow: Path) -> None:
    """Every wheel check asks for ggml-base; the folder modes read import tables only."""
    calls = [args for args in _bundle_check_calls(workflow) if args[0] not in _FOLDER_MODES]
    assert calls
    for args in calls:
        assert _flag_values(args, "--tool") == ["llama-server"]
        assert _flag_values(args, "--library") == ["ggml-base"]


@pytest.mark.parametrize("workflow", ["verify-release.yml", "build-multigpu.yml"])
def test_the_release_workflows_ask_for_ggml_base(workflow: str) -> None:
    _assert_asks_for_ggml_base(_WORKFLOWS / workflow)


def test_a_comment_holding_the_flags_does_not_count_as_the_call(tmp_path: Path) -> None:
    workflow = tmp_path / "wf.yml"
    workflow.write_text(
        "jobs:\n"
        "  check:\n"
        "    steps:\n"
        "      - run: |\n"
        "          python tools/qa/assert_engine_bundle.py engine/*.whl"
        " # --tool llama-server --library ggml-base\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError):
        _assert_asks_for_ggml_base(workflow)
    assert _bundle_check_calls(workflow) == [["engine/*.whl"]]


def test_a_flag_in_another_command_does_not_count_as_the_call(tmp_path: Path) -> None:
    workflow = tmp_path / "wf.yml"
    workflow.write_text(
        "jobs:\n"
        "  check:\n"
        "    steps:\n"
        "      - run: |\n"
        "          python tools/qa/assert_engine_bundle.py \\\n"
        "            engine/*.whl && echo --tool llama-server --library ggml-base\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError):
        _assert_asks_for_ggml_base(workflow)


def _multigpu_step_index(name: str) -> int:
    names = [step.get("name") for step in steps("build-multigpu.yml", "build-multigpu")]
    return names.index(name)


def test_the_release_candidate_windows_wheel_prunes_then_checks_imports_after_the_mirror() -> None:
    prune_name = "Prune the runtime DLLs that nothing imports (Windows)"
    step = steps("build-multigpu.yml", "build-multigpu")[_multigpu_step_index(prune_name)]
    assert step["if"] == "runner.os == 'Windows'"
    run = commands(step["run"])
    bin_dir = "${PKG_DIR}/lilbee_engine_llama_cpp/bin"
    prune = f"tools/qa/assert_engine_bundle.py --prune-runtime {bin_dir}"
    check = f"tools/qa/assert_engine_bundle.py --imports-only {bin_dir}"
    assert "pip install pefile" in run
    assert run.index("pip install") < run.index(prune) < run.index(check)
    # The mirror keeps the whole engine, so the prune runs after it and before the wheel is built.
    assert _multigpu_step_index("Mirror the built engine") < _multigpu_step_index(prune_name)
    assert _multigpu_step_index(prune_name) < _multigpu_step_index(
        "Build the lilbee-engine-llama-cpp wheel"
    )


def _bin_dir(tmp_path: Path, bin_files: tuple[str, ...]) -> Path:
    root = tmp_path / "dist" / "lilbee.dist" / "lilbee_engine_llama_cpp" / "bin"
    windows = any(entry.endswith((".exe", ".dll")) for entry in bin_files)
    server = "llama-server.exe" if windows else "llama-server"
    for entry in dict.fromkeys((*bin_files, server, *_tools(windows))):
        (root / entry).parent.mkdir(parents=True, exist_ok=True)
        (root / entry).write_bytes(_content(entry))
    return root


def test_a_directory_with_every_windows_file_passes(tmp_path: Path) -> None:
    root = _bin_dir(
        tmp_path, ("llama-server.exe", "ggml-cuda.dll", *_WINDOWS_RUNTIME, *_WINDOWS_CRT)
    )
    assert acb.check(root, "cu124", "Windows") == []


def test_a_directory_without_vcomp140_is_rejected_as_an_executable(tmp_path: Path) -> None:
    files = ("llama-server.exe", "ggml-cuda.dll", *_WINDOWS_RUNTIME, *_WINDOWS_CRT[:-1])
    problems = acb.check(_bin_dir(tmp_path, files), "cu124", "Windows")
    assert len(problems) == 1
    assert "windows executable is missing vcomp140.dll" in problems[0]


def test_vcomp140_beside_the_bin_directory_does_not_count(tmp_path: Path) -> None:
    root = _bin_dir(
        tmp_path, ("llama-server.exe", "ggml-cuda.dll", *_WINDOWS_RUNTIME, *_WINDOWS_CRT[:-1])
    )
    (root.parent.parent / "vcomp140.dll").write_bytes(b"x")
    assert any("vcomp140.dll" in p for p in acb.check(root, "cu124", "Windows"))


def test_a_directory_rocm_runtime_is_read_from_nested_kernels(tmp_path: Path) -> None:
    files = ("libggml-hip.so.0.15.1", *_ROCM_PAYLOAD[1:])
    root = _bin_dir(tmp_path, files)
    assert acb.check(root, "rocm", "Linux") == []
    (root / "rocblas" / "library" / "kernels.dat").unlink()
    problems = acb.check(root, "rocm", "Linux")
    assert len(problems) == 1
    assert "Tensile kernels" in problems[0]


def test_a_directory_missing_its_backend_library_is_rejected(tmp_path: Path) -> None:
    root = _bin_dir(tmp_path, ("llama-server", "libggml-base.so"))
    problems = acb.check(root, "vulkan", "Linux")
    assert any("vulkan executable is missing libggml-vulkan.so" in p for p in problems)
    assert any("libvulkan.so.1" in p for p in problems)


def test_a_directory_has_no_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _bin_dir(tmp_path, ("llama-server", "libggml-metal.dylib"))
    monkeypatch.setattr(acb, "WHEEL_SIZE_LIMIT", 0)
    assert acb.check(root, "metal", "macOS") == []


def test_an_empty_directory_has_no_payload(tmp_path: Path) -> None:
    root = tmp_path / "bin"
    root.mkdir()
    assert "no lilbee_engine_llama_cpp/bin/ payload" in acb.check(root, "cpu", "Linux")[0]


def test_main_checks_a_directory_with_a_platform(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bin_dir(tmp_path, ("llama-server", "libggml-cuda.so"))
    args = ["--backend", "cu125", "--platform", "Linux", str(root)]
    assert acb.main(args) == 1
    assert "libcudart.so" in capsys.readouterr().err
    (root / "libcudart.so.12").write_bytes(b"x")
    (root / "libcublas.so.12").write_bytes(b"x")
    (root / "libcublasLt.so.12").write_bytes(b"x")
    assert acb.main(args) == 0


def test_main_refuses_a_directory_without_a_platform(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bin_dir(tmp_path, ("llama-server",))
    assert acb.main(["--backend", "cpu", str(root)]) == 1
    assert "needs --platform" in capsys.readouterr().err


def test_main_refuses_the_tool_check_on_a_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bin_dir(tmp_path, ("llama-server", "libggml-cpu.so"))
    args = ["--backend", "cpu", "--platform", "Linux", "--tool", "llama-server", str(root)]
    assert acb.main(args) == 1
    assert "--tool reads a wheel, not a directory" in capsys.readouterr().err


def test_main_refuses_a_directory_without_a_backend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _bin_dir(tmp_path, ("llama-server", "libggml-vulkan.so"))
    assert acb.main(["--platform", "Linux", str(root)]) == 1
    assert "needs --backend" in capsys.readouterr().err


_WIN_WHEEL = "lilbee_engine_llama_cpp-1.0-1.cpu-py3-none-win_amd64.whl"
_WIN_CPU = ("ggml-cpu-x64.dll", "ggml-cpu-haswell.dll")


def _windows_wheel(tmp_path: Path, files: dict[str, bytes]) -> Path:
    path = tmp_path / _WIN_WHEEL
    with zipfile.ZipFile(path, "w") as zf:
        for entry, data in {**dict.fromkeys(_tools(windows=True), b"x"), **files}.items():
            zf.writestr(f"lilbee_engine_llama_cpp/bin/{entry}", data)
    return path


def _windows_files(**pe_files: bytes) -> dict[str, bytes]:
    """Every file a windows cpu bundle must hold, plus *pe_files* (``_`` stands for ``-``)."""
    plain = {name: b"x" for name in (*_WIN_CPU, *_WINDOWS_CRT, "LICENSE.txt")}
    return {**plain, **{k.replace("_", "-") + ".dll": v for k, v in pe_files.items()}}


def test_the_import_table_of_a_synthetic_pe_is_read() -> None:
    assert acb._pe_imports(_pe(("KERNEL32.dll", "VCOMP140.DLL")), "a.dll") == [
        "kernel32.dll",
        "vcomp140.dll",
    ]


def test_the_delay_load_table_of_a_synthetic_pe_is_read() -> None:
    assert acb._pe_imports(_pe(("kernel32.dll",), ("nvcuda.dll",)), "a.dll") == [
        "kernel32.dll",
        "nvcuda.dll",
    ]


def test_a_file_that_is_not_a_pe_imports_nothing() -> None:
    assert acb._pe_imports(b"x", "a.dll") == []


def test_a_dll_imported_but_not_bundled_is_rejected(tmp_path: Path) -> None:
    wheel = _windows_wheel(tmp_path, _windows_files(ggml_base=_pe(("kernel32.dll", "zlib1.dll"))))
    problems = acb.check(wheel)
    assert len(problems) == 1
    assert "ggml-base.dll imports zlib1.dll" in problems[0]


def test_a_dll_imported_by_a_delay_load_table_and_not_bundled_is_rejected(tmp_path: Path) -> None:
    wheel = _windows_wheel(tmp_path, _windows_files(ggml_base=_pe((), ("zlib1.dll",))))
    assert any("imports zlib1.dll" in p for p in acb.check(wheel))


def test_a_windows_system_dll_import_needs_no_bundled_copy(tmp_path: Path) -> None:
    system = ("KERNEL32.dll", "api-ms-win-crt-runtime-l1-1-0.dll", "ucrtbase.dll", "vulkan-1.dll")
    wheel = _windows_wheel(tmp_path, _windows_files(ggml_base=_pe(system)))
    assert acb.check(wheel) == []


def test_the_system_dlls_of_the_rust_runtime_need_no_bundled_copy(tmp_path: Path) -> None:
    # Rust std imports ProcessPrng from bcryptprimitives.dll (Windows 8 and later, per
    # learn.microsoft.com/en-us/windows/win32/seccng/processprng); mistralrs.exe imports
    # the Performance Data Helper pdh.dll (Windows XP and later, per
    # learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhopenquerya).
    wheel = _windows_wheel(
        tmp_path, _windows_files(ggml_base=_pe(("bcryptprimitives.dll", "PDH.dll")))
    )
    assert acb.check(wheel) == []


def test_the_system_dlls_of_the_openvino_model_server_need_no_bundled_copy(
    tmp_path: Path,
) -> None:
    system = (
        "d3d11.dll",
        "mf.dll",
        "mfplat.dll",
        "mfreadwrite.dll",
        "OpenCL.dll",
        "winhttp.dll",
        "wintrust.dll",
    )
    wheel = _windows_wheel(tmp_path, _windows_files(ggml_base=_pe(system)))
    assert acb.check(wheel) == []


def test_the_level_zero_loader_is_no_system_dll_of_every_engine(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _windows_wheel(tmp_path, _windows_files(ggml_base=_pe(("ze_loader.dll",))))
    problems = acb.check(wheel)
    assert any("ggml-base.dll imports ze_loader.dll" in p for p in problems)
    root = _mistral_bin(tmp_path, {"ovms.exe": _pe(("kernel32.dll", "ze_loader.dll"))})
    assert acb.main(["--imports-only", str(root)]) == 1
    assert "ovms.exe imports ze_loader.dll" in capsys.readouterr().err


def test_an_engine_can_allow_the_level_zero_loader_of_the_gpu_driver(tmp_path: Path) -> None:
    root = _mistral_bin(tmp_path, {"ovms.exe": _pe(("kernel32.dll", "ze_loader.dll"))})
    assert acb.main(["--imports-only", "--allow", "ZE_Loader.dll", str(root)]) == 0


@pytest.mark.parametrize("bundled", ["Zlib1.DLL", "sub/zlib1.dll"], ids=["case", "folder"])
def test_a_bundled_dll_import_is_satisfied_whatever_its_case_or_folder(
    tmp_path: Path, bundled: str
) -> None:
    # The import is lower case and the only bundled copy differs in case or folder,
    # so only a lowered, folder-blind match finds it.
    files = _windows_files(ggml_base=_pe(("zlib1.dll",)))
    wheel = _windows_wheel(tmp_path, {**files, bundled: b"x"})
    assert acb.check(wheel) == []


def test_a_ggml_cpu_import_of_vcomp140_is_rejected_when_the_bundle_lacks_it(
    tmp_path: Path,
) -> None:
    # The file the bare-machine run found: ggml-cpu imports the OpenMP runtime.
    files = _windows_files(ggml_cpu=_pe(("vcomp140.dll",)))
    del files["vcomp140.dll"]
    problems = acb.check(_windows_wheel(tmp_path, files))
    assert any("ggml-cpu.dll imports vcomp140.dll" in p for p in problems)


def test_every_windows_bundle_is_checked_for_unbundled_imports(tmp_path: Path) -> None:
    # A directory bundle takes the same check as a wheel, and an exe counts like a dll.
    root = _bin_dir(tmp_path, (*_WIN_CPU, *_WINDOWS_CRT))
    (root / "llama-server.exe").write_bytes(_pe(("ggml-base.dll", "kernel32.dll")))
    problems = acb.check(root, "cpu", "Windows")
    assert len(problems) == 1
    assert "llama-server.exe imports ggml-base.dll" in problems[0]


def _mistral_bin(tmp_path: Path, files: dict[str, bytes]) -> Path:
    """A mistral.rs bin folder that holds *files*."""
    root = tmp_path / "lilbee_engine_mistral_rs" / "bin"
    root.mkdir(parents=True)
    for name, data in files.items():
        (root / name).write_bytes(data)
    return root


def test_a_mistral_exe_that_imports_an_unbundled_runtime_dll_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _mistral_bin(tmp_path, {"mistralrs.exe": _pe(("kernel32.dll", "vcruntime140_1.dll"))})
    assert acb.main(["--imports-only", str(root)]) == 1
    err = capsys.readouterr().err
    assert "mistralrs.exe imports vcruntime140_1.dll" in err
    assert "lilbee_engine_llama_cpp" not in err


def test_a_mistral_exe_whose_runtime_dll_is_bundled_passes(tmp_path: Path) -> None:
    root = _mistral_bin(
        tmp_path,
        {
            "mistralrs.exe": _pe(("kernel32.dll", "vcruntime140_1.dll")),
            "vcruntime140_1.dll": b"x",
        },
    )
    assert acb.main(["--imports-only", str(root)]) == 0


def test_a_bundled_dll_of_a_mistral_bundle_is_read_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _mistral_bin(
        tmp_path,
        {"mistralrs.exe": _pe(("engine.dll",)), "engine.dll": _pe((), ("msvcp140.dll",))},
    )
    assert acb.main(["--imports-only", str(root)]) == 1
    assert "engine.dll imports msvcp140.dll" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["--imports-only"], ["--imports-only", "no-such-folder"]])
def test_the_import_check_alone_needs_folders(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert acb.main(argv) == 2
    assert "usage" in capsys.readouterr().err


def test_a_non_windows_bundle_is_not_asked_for_imports(tmp_path: Path) -> None:
    root = _bin_dir(tmp_path, ("llama-server", "libggml-cpu-x64.so", "libggml-cpu-haswell.so"))
    (root / "llama-server").write_bytes(_pe(("zlib1.dll",)))
    assert acb.check(root, "cpu", "Linux") == []


def _runtime_bundle(tmp_path: Path, files: dict[str, bytes]) -> Path:
    """A bin folder of Windows files; each runtime DLL imports kernel32 only unless *files* says."""
    root = tmp_path / "bin"
    root.mkdir()
    for name, data in files.items():
        (root / name).write_bytes(data)
    return root


def _names(root: Path) -> list[str]:
    return sorted(p.name for p in root.iterdir())


_KERNEL = _pe(("kernel32.dll",))


def test_a_runtime_dll_that_nothing_imports_is_pruned_and_an_imported_one_is_kept(
    tmp_path: Path,
) -> None:
    root = _runtime_bundle(
        tmp_path,
        {
            "mistralrs.exe": _pe(("kernel32.dll", "VCRUNTIME140.dll")),
            "vcruntime140.dll": _KERNEL,
            "vcomp140.dll": _KERNEL,
        },
    )
    assert acb.main(["--prune-runtime", str(root)]) == 0
    assert _names(root) == ["mistralrs.exe", "vcruntime140.dll"]


def test_a_runtime_dll_that_only_a_bundled_dll_imports_is_kept(tmp_path: Path) -> None:
    root = _runtime_bundle(
        tmp_path,
        {
            "mistralrs.exe": _pe(("engine.dll",)),
            "engine.dll": _pe(("vcomp140.dll",)),
            "vcomp140.dll": _KERNEL,
            "msvcp140.dll": _KERNEL,
        },
    )
    assert acb.main(["--prune-runtime", str(root)]) == 0
    assert _names(root) == ["engine.dll", "mistralrs.exe", "vcomp140.dll"]


def test_a_runtime_dll_that_only_a_kept_runtime_dll_imports_is_kept(tmp_path: Path) -> None:
    root = _runtime_bundle(
        tmp_path,
        {
            "llama-server.exe": _pe(("msvcp140.dll",)),
            "msvcp140.dll": _pe(("vcruntime140.dll",)),
            "vcruntime140.dll": _pe(("vcruntime140_1.dll",)),
            "vcruntime140_1.dll": _KERNEL,
            "vcomp140.dll": _KERNEL,
        },
    )
    assert acb.main(["--prune-runtime", str(root)]) == 0
    assert _names(root) == [
        "llama-server.exe",
        "msvcp140.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
    ]


def test_a_delay_import_keeps_a_runtime_dll(tmp_path: Path) -> None:
    root = _runtime_bundle(
        tmp_path,
        {
            "ggml-cpu.dll": _pe(("kernel32.dll",), ("vcomp140.dll",)),
            "vcomp140.dll": _KERNEL,
        },
    )
    assert acb.main(["--prune-runtime", str(root)]) == 0
    assert _names(root) == ["ggml-cpu.dll", "vcomp140.dll"]


def test_runtime_dlls_that_only_each_other_import_are_pruned(tmp_path: Path) -> None:
    root = _runtime_bundle(
        tmp_path,
        {
            "mistralrs.exe": _KERNEL,
            "msvcp140.dll": _pe(("vcruntime140.dll",)),
            "vcruntime140.dll": _pe(("msvcp140.dll",)),
        },
    )
    assert acb.main(["--prune-runtime", str(root)]) == 0
    assert _names(root) == ["mistralrs.exe"]


def test_a_file_that_is_not_a_runtime_dll_is_never_pruned(tmp_path: Path) -> None:
    root = _runtime_bundle(
        tmp_path,
        {"mistralrs.exe": _KERNEL, "unused.dll": _KERNEL, "LICENSE.txt": b"x"},
    )
    assert acb.main(["--prune-runtime", str(root)]) == 0
    assert _names(root) == ["LICENSE.txt", "mistralrs.exe", "unused.dll"]


def test_a_pruned_bundle_passes_the_import_check(tmp_path: Path) -> None:
    root = _runtime_bundle(
        tmp_path,
        {"mistralrs.exe": _pe(("kernel32.dll", "msvcp140.dll")), "msvcp140.dll": _KERNEL},
    )
    (root / "vcomp140.dll").write_bytes(_KERNEL)
    assert acb.main(["--prune-runtime", str(root)]) == 0
    assert acb.main(["--imports-only", str(root)]) == 0


@pytest.mark.parametrize("argv", [["--prune-runtime"], ["--prune-runtime", "no-such-folder"]])
def test_the_prune_needs_folders(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert acb.main(argv) == 2
    assert "usage" in capsys.readouterr().err


def test_a_windows_wheel_without_a_runtime_dll_that_nothing_imports_passes(
    tmp_path: Path,
) -> None:
    files = _windows_files()
    del files["vcomp140.dll"]
    assert acb.check(_windows_wheel(tmp_path, files)) == []


@pytest.mark.parametrize("dll", _WINDOWS_CRT)
def test_a_windows_wheel_whose_exe_imports_an_absent_runtime_dll_fails(
    tmp_path: Path, dll: str
) -> None:
    # The wheel no longer needs every runtime DLL by name; the import check must still catch a miss.
    files = _windows_files()
    files["llama-server.exe"] = _pe(("kernel32.dll", dll))
    del files[dll]
    problems = acb.check(_windows_wheel(tmp_path, files))
    assert len(problems) == 1
    assert f"llama-server.exe imports {dll}" in problems[0]


@pytest.mark.parametrize("dll", _WINDOWS_CRT)
def test_a_windows_wheel_whose_exe_imports_a_bundled_runtime_dll_passes(
    tmp_path: Path, dll: str
) -> None:
    files = _windows_files()
    files["llama-server.exe"] = _pe(("kernel32.dll", dll))
    assert acb.check(_windows_wheel(tmp_path, files)) == []


def test_the_prune_fails_and_deletes_nothing_when_pefile_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _runtime_bundle(
        tmp_path, {"mistralrs.exe": _pe(("kernel32.dll",)), "vcomp140.dll": _KERNEL}
    )
    monkeypatch.setitem(sys.modules, "pefile", None)
    with pytest.raises(ImportError):
        acb.main(["--prune-runtime", str(root)])
    assert _names(root) == ["mistralrs.exe", "vcomp140.dll"]


# The headers of the synthetic PE file end at 0x200; the tables are after them.
_HEADERS = 0x200
_TRUNCATED = {
    "import": _pe(("kernel32.dll", "vcruntime140.dll"))[:_HEADERS],
    "delay-import": _pe((), ("vcruntime140.dll",))[:_HEADERS],
}


@pytest.mark.parametrize(
    ("table", "directory"), [("import", "ENTRY_IMPORT"), ("delay-import", "DELAY_IMPORT")]
)
def test_a_truncated_import_table_is_an_error_and_not_an_empty_list(
    table: str, directory: str
) -> None:
    with pytest.raises(
        ValueError, match=rf"{directory} table of llama-server\.exe is truncated or corrupt"
    ):
        acb._pe_imports(_TRUNCATED[table], "llama-server.exe")


@pytest.mark.parametrize("table", _TRUNCATED)
def test_the_prune_stops_and_deletes_nothing_for_a_truncated_import_table(
    tmp_path: Path, table: str
) -> None:
    root = _runtime_bundle(
        tmp_path, {"mistralrs.exe": _TRUNCATED[table], "vcruntime140.dll": _KERNEL}
    )
    with pytest.raises(ValueError, match=r"table of mistralrs\.exe is truncated or corrupt"):
        acb.main(["--prune-runtime", str(root)])
    assert _names(root) == ["mistralrs.exe", "vcruntime140.dll"]


def test_the_wheel_check_fails_for_a_truncated_import_table(tmp_path: Path) -> None:
    files = _windows_files()
    files["llama-server.exe"] = _TRUNCATED["import"]
    with pytest.raises(ValueError, match=r"table of llama-server\.exe is truncated or corrupt"):
        acb.check(_windows_wheel(tmp_path, files))


def test_a_truncated_pyd_import_table_names_the_pyd(tmp_path: Path) -> None:
    files = _windows_files()
    files["engine.pyd"] = _TRUNCATED["import"]
    with pytest.raises(ValueError, match=r"table of engine\.pyd is truncated or corrupt"):
        acb.check(_windows_wheel(tmp_path, files))


def test_a_pyd_that_imports_a_missing_dll_is_rejected(tmp_path: Path) -> None:
    files = _windows_files()
    files["engine.pyd"] = _pe(("kernel32.dll", "missing-dep.dll"))
    problems = acb.check(_windows_wheel(tmp_path, files))
    assert len(problems) == 1
    assert "engine.pyd imports missing-dep.dll" in problems[0]


def test_an_upper_case_pyd_that_imports_a_missing_dll_is_rejected(tmp_path: Path) -> None:
    # The suffix is matched lower case, so a .PYD goes through the import check like a .pyd.
    files = _windows_files()
    files["engine.PYD"] = _pe(("kernel32.dll", "missing-dep.dll"))
    problems = acb.check(_windows_wheel(tmp_path, files))
    assert len(problems) == 1
    assert "engine.PYD imports missing-dep.dll" in problems[0]


def test_a_pyd_that_imports_only_bundled_and_system_dlls_passes(tmp_path: Path) -> None:
    files = _windows_files()
    files["engine.pyd"] = _pe(("kernel32.dll", "vcruntime140.dll"))
    assert acb.check(_windows_wheel(tmp_path, files)) == []


def test_a_wheel_with_two_entries_of_the_same_name_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "lilbee_engine_llama_cpp-1.0-1.cpu-py3-none-manylinux_2_17_x86_64.whl"
    with zipfile.ZipFile(path, "w") as zf:
        for entry in ("llama-server", *_LINUX_VARIANTS, *_tools(windows=False)):
            zf.writestr(f"lilbee_engine_llama_cpp/bin/{entry}", b"x")
        with pytest.warns(UserWarning, match="Duplicate name"):
            zf.writestr("lilbee_engine_llama_cpp/bin/llama-server", b"y")
    problems = acb.check(path)
    assert len(problems) == 1
    assert "two entries named lilbee_engine_llama_cpp/bin/llama-server" in problems[0]


def test_two_repeated_names_are_both_reported_in_name_order(tmp_path: Path) -> None:
    path = tmp_path / "lilbee_engine_llama_cpp-1.0-1.cpu-py3-none-manylinux_2_17_x86_64.whl"
    with zipfile.ZipFile(path, "w") as zf:
        for entry in ("llama-server", *_LINUX_VARIANTS, *_tools(windows=False)):
            zf.writestr(f"lilbee_engine_llama_cpp/bin/{entry}", b"x")
        for entry in ("llama-server", "libggml-cpu-x64.so"):
            with pytest.warns(UserWarning, match="Duplicate name"):
                zf.writestr(f"lilbee_engine_llama_cpp/bin/{entry}", b"y")

    def repeated(entry: str) -> str:
        return (
            f"{path.name}: two entries named lilbee_engine_llama_cpp/bin/{entry} "
            "(a wheel with a repeated name is broken: readers disagree on which copy to take)"
        )

    assert acb.check(path) == [
        repeated("libggml-cpu-x64.so"),
        repeated("llama-server"),
    ]


def test_a_wheel_with_a_repeated_name_and_no_bin_payload_reports_both_problems(
    tmp_path: Path,
) -> None:
    # The repeated name is reported before the no-payload return ends the check.
    path = tmp_path / "lilbee_engine_llama_cpp-1.0-py3-none-manylinux_2_17_x86_64.whl"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("lilbee_engine_llama_cpp/__init__.py", b"")
        with pytest.warns(UserWarning, match="Duplicate name"):
            zf.writestr("lilbee_engine_llama_cpp/__init__.py", b"")
    assert acb.check(path) == [
        f"{path.name}: two entries named lilbee_engine_llama_cpp/__init__.py "
        "(a wheel with a repeated name is broken: readers disagree on which copy to take)",
        f"{path.name}: no lilbee_engine_llama_cpp/bin/ payload at all",
    ]


def test_a_pe_file_with_another_suffix_is_a_root(tmp_path: Path) -> None:
    root = _runtime_bundle(
        tmp_path,
        {
            "mistralrs.exe": _KERNEL,
            "engine.pyd": _pe(("vcruntime140.dll",)),
            "vcruntime140.dll": _KERNEL,
            "vcomp140.dll": _KERNEL,
        },
    )
    assert acb.main(["--prune-runtime", str(root)]) == 0
    assert _names(root) == ["engine.pyd", "mistralrs.exe", "vcruntime140.dll"]


def test_a_runtime_file_with_an_upper_case_name_is_matched_to_its_import(
    tmp_path: Path,
) -> None:
    root = _runtime_bundle(
        tmp_path,
        {
            "mistralrs.exe": _pe(("kernel32.dll", "vcruntime140.dll")),
            "VCRUNTIME140.DLL": _KERNEL,
            "VCOMP140.DLL": _KERNEL,
        },
    )
    assert acb.main(["--prune-runtime", str(root)]) == 0
    assert _names(root) == ["VCRUNTIME140.DLL", "mistralrs.exe"]


_MACOS_X86_VARIANTS = ("libggml-cpu-x64.so", "libggml-cpu-haswell.so", "libggml-cpu-skylakex.so")
_CPU_X86_64 = 0x01000007
_CPU_ARM64 = 0x0100000C


def _thin_macho(cpu: int) -> bytes:
    return b"\xcf\xfa\xed\xfe" + cpu.to_bytes(4, "little") + bytes(24)


def _fat_macho(*cpus: int) -> bytes:
    slices = b"".join(cpu.to_bytes(4, "big") + bytes(16) for cpu in cpus)
    return b"\xca\xfe\xba\xbe" + len(cpus).to_bytes(4, "big") + slices


def _macos_dir(tmp_path: Path, files: tuple[str, ...], content: bytes) -> Path:
    root = _bin_dir(tmp_path, files)
    for entry in files:
        (root / entry).write_bytes(content)
    return root


def test_an_intel_macos_cpu_directory_with_variant_modules_passes(tmp_path: Path) -> None:
    root = _macos_dir(tmp_path, ("llama-server", *_MACOS_X86_VARIANTS), _thin_macho(_CPU_X86_64))
    assert acb.check(root, "cpu", "macOS") == []


def test_an_intel_macos_cpu_directory_with_exactly_two_variant_modules_passes(
    tmp_path: Path,
) -> None:
    files = ("llama-server", *_MACOS_X86_VARIANTS[:2])
    root = _macos_dir(tmp_path, files, _thin_macho(_CPU_X86_64))
    assert acb.check(root, "cpu", "macOS") == []


def test_an_intel_macos_cpu_directory_with_one_variant_module_is_rejected(tmp_path: Path) -> None:
    files = ("llama-server", *_MACOS_X86_VARIANTS[:1])
    root = _macos_dir(tmp_path, files, _thin_macho(_CPU_X86_64))
    problems = acb.check(root, "cpu", "macOS")
    assert len(problems) == 1
    assert "has 1 libggml-cpu-<variant>.so modules" in problems[0]


def test_an_intel_macos_cpu_directory_with_one_library_is_rejected(tmp_path: Path) -> None:
    # The flag did not take effect: one libggml-cpu.dylib carries only the build host's set.
    root = _macos_dir(tmp_path, ("llama-server", "libggml-cpu.dylib"), _thin_macho(_CPU_X86_64))
    problems = acb.check(root, "cpu", "macOS")
    assert len(problems) == 1
    assert "has 0 libggml-cpu-<variant>.so modules" in problems[0]


def test_an_intel_only_universal_binary_counts_as_intel(tmp_path: Path) -> None:
    root = _macos_dir(tmp_path, ("llama-server", "libggml-cpu.dylib"), _fat_macho(_CPU_X86_64))
    assert any("libggml-cpu-<variant>.so" in p for p in acb.check(root, "cpu", "macOS"))


def test_an_arm64_macos_cpu_directory_with_one_library_passes(tmp_path: Path) -> None:
    root = _macos_dir(tmp_path, ("llama-server", "libggml-cpu.dylib"), _thin_macho(_CPU_ARM64))
    assert acb.check(root, "cpu", "macOS") == []


def test_an_arm64_macos_cpu_directory_keeps_the_single_library_rule(tmp_path: Path) -> None:
    root = _macos_dir(tmp_path, ("llama-server", *_MACOS_X86_VARIANTS), _thin_macho(_CPU_ARM64))
    problems = acb.check(root, "cpu", "macOS")
    assert len(problems) == 1
    assert "cpu executable is missing libggml-cpu.dylib" in problems[0]


@pytest.mark.parametrize(
    "content",
    [b"x", _fat_macho(_CPU_X86_64, _CPU_ARM64), _fat_macho(0x7)],
    ids=["not-macho", "both-archs", "unknown-arch"],
)
def test_a_macos_cpu_directory_with_no_single_arch_is_rejected(
    tmp_path: Path, content: bytes
) -> None:
    root = _macos_dir(tmp_path, ("llama-server", "libggml-cpu.dylib"), content)
    problems = acb.check(root, "cpu", "macOS")
    assert len(problems) == 1
    assert "cannot tell which architecture" in problems[0]


def test_a_macos_metal_directory_with_variant_modules_still_needs_the_metal_library(
    tmp_path: Path,
) -> None:
    root = _macos_dir(tmp_path, ("llama-server", *_MACOS_X86_VARIANTS), _thin_macho(_CPU_X86_64))
    problems = acb.check(root, "metal", "macOS")
    assert len(problems) == 1
    assert "metal executable is missing libggml-metal.dylib" in problems[0]


@pytest.mark.parametrize(
    ("tag", "files", "passes"),
    [
        ("macosx_10_15_x86_64", _MACOS_X86_VARIANTS, True),
        ("macosx_10_15_x86_64", ("libggml-cpu.dylib",), False),
        ("macosx_11_0_arm64", ("libggml-cpu.dylib",), True),
        ("macosx_11_0_arm64", _MACOS_X86_VARIANTS, False),
    ],
)
def test_a_macos_cpu_wheel_is_judged_by_the_arch_in_its_name(
    tmp_path: Path, tag: str, files: tuple[str, ...], passes: bool
) -> None:
    wheel = _wheel(
        tmp_path, f"lilbee_engine_llama_cpp-1.0-1.cpu-py3-none-{tag}.whl", ("llama-server", *files)
    )
    assert (acb.check(wheel) == []) is passes


def test_a_macos_cpu_wheel_that_names_no_arch_is_rejected(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path,
        "lilbee_engine_llama_cpp-1.0-1.cpu-py3-none-macosx_11_0_universal2.whl",
        ("llama-server", "libggml-cpu.dylib"),
    )
    problems = acb.check(wheel)
    assert len(problems) == 1
    assert "cannot tell which architecture" in problems[0]


_NO_SYMLINKS = pytest.mark.skipif(sys.platform == "win32", reason="symlinks need a privilege")


@_NO_SYMLINKS
def test_a_symlink_to_a_missing_file_is_one_problem_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _macos_dir(tmp_path, ("llama-server", *_MACOS_X86_VARIANTS), _thin_macho(_CPU_X86_64))
    (root / "libgone.dylib").symlink_to(tmp_path / "nowhere")
    problems = acb.check(root, "cpu", "macOS")
    assert problems == [
        f"{root}: libgone.dylib is a symlink to a file that does not exist "
        "(the bundle cannot be read)"
    ]
    assert acb.main(["--backend", "cpu", "--platform", "macOS", str(root)]) == 1
    assert capsys.readouterr().err.count("FAIL:") == 1


@_NO_SYMLINKS
def test_imports_only_reports_a_symlink_to_a_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _runtime_bundle(tmp_path, {"mistralrs.exe": _KERNEL})
    (root / "gone.dll").symlink_to(tmp_path / "nowhere")
    assert acb.main(["--imports-only", str(root)]) == 1
    assert capsys.readouterr().err == (
        f"FAIL: {root}: gone.dll is a symlink to a file that does not exist "
        "(the bundle cannot be read)\n"
    )


@_NO_SYMLINKS
def test_prune_runtime_refuses_a_symlink_to_a_missing_file_before_it_deletes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _runtime_bundle(tmp_path, {"mistralrs.exe": _KERNEL, "vcomp140.dll": _KERNEL})
    (root / "gone.dll").symlink_to(tmp_path / "nowhere")
    assert acb.main(["--prune-runtime", str(root)]) == 1
    assert _names(root) == ["gone.dll", "mistralrs.exe", "vcomp140.dll"]
    assert capsys.readouterr().err == (
        f"FAIL: {root}: gone.dll is a symlink to a file that does not exist "
        "(the bundle cannot be read)\n"
    )


def _second_runtime_bundle(tmp_path: Path, files: dict[str, bytes]) -> Path:
    """A second bin folder of Windows files, beside the one that `_runtime_bundle` makes."""
    root = tmp_path / "other"
    root.mkdir()
    for name, data in files.items():
        (root / name).write_bytes(data)
    return root


@_NO_SYMLINKS
def test_imports_only_reports_a_dangling_symlink_in_a_later_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _runtime_bundle(tmp_path, {"mistralrs.exe": _KERNEL})
    second = _second_runtime_bundle(tmp_path, {"mistralrs.exe": _KERNEL})
    (second / "gone.dll").symlink_to(tmp_path / "nowhere")
    assert acb.main(["--imports-only", str(first), str(second)]) == 1
    assert capsys.readouterr().err == (
        f"FAIL: {second}: gone.dll is a symlink to a file that does not exist "
        "(the bundle cannot be read)\n"
    )


@_NO_SYMLINKS
def test_prune_runtime_refuses_a_dangling_symlink_in_a_later_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _runtime_bundle(tmp_path, {"mistralrs.exe": _KERNEL, "vcomp140.dll": _KERNEL})
    second = _second_runtime_bundle(tmp_path, {"mistralrs.exe": _KERNEL})
    (second / "gone.dll").symlink_to(tmp_path / "nowhere")
    assert acb.main(["--prune-runtime", str(first), str(second)]) == 1
    assert _names(first) == ["mistralrs.exe", "vcomp140.dll"]
    assert capsys.readouterr().err == (
        f"FAIL: {second}: gone.dll is a symlink to a file that does not exist "
        "(the bundle cannot be read)\n"
    )


@_NO_SYMLINKS
def test_every_dangling_symlink_is_reported_in_path_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _runtime_bundle(tmp_path, {"mistralrs.exe": _KERNEL})
    for name in "mazcqexb":
        (root / f"{name}.dll").symlink_to(tmp_path / "nowhere")
    expected = [f"{root}: {n}.dll is a symlink" for n in "abcemqxz"]
    lines = [
        p.split(" to a file")[0] for p in acb.check(root, "cpu", "Windows") if " is a symlink" in p
    ]
    assert lines == expected
    assert acb.main(["--imports-only", str(root)]) == 1
    err_lines = capsys.readouterr().err.splitlines()
    dangling = [line.split(" to a file")[0] for line in err_lines if "is a symlink" in line]
    assert dangling == [f"FAIL: {e}" for e in expected]


@_NO_SYMLINKS
def test_a_symlink_to_a_missing_file_does_not_count_as_a_library(tmp_path: Path) -> None:
    root = _macos_dir(tmp_path, ("llama-server",), _thin_macho(_CPU_ARM64))
    (root / "libggml-cpu.dylib").symlink_to(tmp_path / "nowhere")
    problems = acb.check(root, "cpu", "macOS")
    assert any("symlink to a file that does not exist" in p for p in problems)
    assert any("cpu executable is missing libggml-cpu.dylib" in p for p in problems)


@_NO_SYMLINKS
def test_a_symlink_to_a_real_file_is_read_like_any_other(tmp_path: Path) -> None:
    root = _macos_dir(tmp_path, ("llama-server", "libggml-cpu.dylib"), _thin_macho(_CPU_ARM64))
    (root / "libggml-cpu.0.dylib").symlink_to(root / "libggml-cpu.dylib")
    assert acb.check(root, "cpu", "macOS") == []


def _fat_header(count: int, *cpus: int, tail: bytes = b"") -> bytes:
    slices = b"".join(cpu.to_bytes(4, "big") + bytes(16) for cpu in cpus)
    return b"\xca\xfe\xba\xbe" + count.to_bytes(4, "big") + slices + tail


@pytest.mark.timeout(5)
def test_a_fat_header_that_claims_four_billion_slices_is_read_to_its_bytes() -> None:
    assert acb._macho_archs(_fat_header(0xFFFFFFFF, _CPU_X86_64)) == {"x86_64"}


def test_a_partial_slice_after_the_last_whole_one_is_not_read() -> None:
    partial = _CPU_ARM64.to_bytes(4, "big") + bytes(15)
    head = _fat_header(0xFFFFFFFF, _CPU_X86_64, tail=partial)
    assert acb._macho_archs(head) == {"x86_64"}


def test_every_whole_slice_is_read_when_the_count_overshoots() -> None:
    head = _fat_header(0xFFFFFFFF, _CPU_X86_64, _CPU_ARM64)
    assert acb._macho_archs(head) == {"x86_64", "arm64"}


def test_a_count_of_two_reads_two_slices_of_three() -> None:
    # Little endian, bytes 00 00 00 02 would be a huge count and take the third slice too.
    head = _fat_header(2, _CPU_X86_64, 0x7, _CPU_ARM64)
    assert acb._macho_archs(head) == {"x86_64"}


def test_a_count_with_its_low_byte_first_is_not_taken_as_small() -> None:
    # Big endian, bytes 03 00 00 00 are huge; little endian they would be 3 and skip the fourth.
    head = _fat_header(0x03000000, _CPU_X86_64, 0x7, 0x7, _CPU_ARM64)
    assert acb._macho_archs(head) == {"x86_64", "arm64"}


def test_a_directory_with_a_mixed_arch_file_after_the_first_is_rejected(tmp_path: Path) -> None:
    root = _bin_dir(tmp_path, ("llama-server", "libggml-cpu.dylib", "libz.dylib"))
    (root / "libggml-cpu.dylib").write_bytes(_thin_macho(_CPU_X86_64))
    (root / "libz.dylib").write_bytes(_thin_macho(_CPU_ARM64))
    problems = acb.check(root, "cpu", "macOS")
    assert len(problems) == 1
    assert "cannot tell which architecture" in problems[0]


_CPU_WHEEL = "lilbee_engine_llama_cpp-1.0-1.cpu-py3-none-manylinux_2_17_x86_64.whl"
_BASE_SYSTEM = ["libc.so.6", "libm.so.6", "libstdc++.so.6", "libgcc_s.so.1"]


def _linux_cpu_files(server_needs: list[str], extra: dict[str, bytes] | None = None) -> dict:
    """The files of a Linux cpu bundle whose server needs *server_needs*."""
    files = {f"libggml-cpu-{v}.so": _elf(_BASE_SYSTEM) for v in ("x64", "haswell")}
    files["llama-server"] = _elf(server_needs)
    return {**files, **(extra or {})}


def _file_wheel(tmp_path: Path, name: str, files: dict[str, bytes]) -> Path:
    path = tmp_path / name
    tools = dict.fromkeys(_tools("win_amd64" in name), b"x")
    with zipfile.ZipFile(path, "w") as zf:
        for entry, data in {**tools, **files}.items():
            zf.writestr(f"lilbee_engine_llama_cpp/bin/{entry}", data)
    return path


def test_elf_needed_lists_the_libraries_in_file_order() -> None:
    assert acb._elf_needed(_elf(["libb.so.1", "liba.so.2"]), "x.so") == ["libb.so.1", "liba.so.2"]


@pytest.mark.parametrize(
    "data",
    [b"MZ\x90\x00", b"plain text", b"\x7fELF\x01\x01", b"\x7fELF\x02\x02"],
    ids=["pe", "text", "elf32", "elf64-big-endian"],
)
def test_elf_needed_reads_only_little_endian_elf64(data: bytes) -> None:
    assert acb._elf_needed(data, "x") == []


def test_elf_needed_refuses_a_file_without_section_headers() -> None:
    with pytest.raises(ValueError, match=r"x\.so has no section headers"):
        acb._elf_needed(_elf(["libgomp.so.1"], section_headers=False), "x.so")


def test_linux_wheel_that_needs_libgomp_without_carrying_it_is_rejected(tmp_path: Path) -> None:
    # The shipped-broken shape of #2361: the build host had libgomp, the bundle did not.
    files = _linux_cpu_files([*_BASE_SYSTEM, "libgomp.so.1"])
    problems = acb.check(_file_wheel(tmp_path, _CPU_WHEEL, files))
    assert len(problems) == 1
    assert "llama-server needs libgomp.so.1" in problems[0]
    assert "a Linux host does not provide" in problems[0]


def test_linux_wheel_that_carries_what_it_needs_passes(tmp_path: Path) -> None:
    files = _linux_cpu_files([*_BASE_SYSTEM, "libgomp.so.1"], {"libgomp.so.1": _elf([])})
    assert acb.check(_file_wheel(tmp_path, _CPU_WHEEL, files)) == []


def test_linux_wheel_needing_only_the_base_system_passes(tmp_path: Path) -> None:
    files = _linux_cpu_files([*_BASE_SYSTEM, "ld-linux-x86-64.so.2", "libdl.so.2", "librt.so.1"])
    assert acb.check(_file_wheel(tmp_path, _CPU_WHEEL, files)) == []


def test_every_file_of_a_linux_wheel_is_read_not_only_the_server(tmp_path: Path) -> None:
    # libggml-base is where the released engine named libgomp, not llama-server itself.
    files = _linux_cpu_files(_BASE_SYSTEM, {"libggml-base.so": _elf(["libgomp.so.1"])})
    problems = acb.check(_file_wheel(tmp_path, _CPU_WHEEL, files))
    assert len(problems) == 1
    assert "libggml-base.so needs libgomp.so.1" in problems[0]


def test_the_cuda_driver_library_is_left_to_the_host(tmp_path: Path) -> None:
    files = _linux_cpu_files(_BASE_SYSTEM, {"libggml-cpu-extra.so": _elf(["libcuda.so.1"])})
    assert acb.check(_file_wheel(tmp_path, _CPU_WHEEL, files)) == []


def test_only_the_rocm_bundle_leaves_the_driver_packages_to_the_host(tmp_path: Path) -> None:
    files = _linux_cpu_files(
        _BASE_SYSTEM, {"libhsa-runtime64.so.1": _elf(["libdrm.so.2", "libz.so.1"])}
    )
    wheel = _file_wheel(tmp_path, _CPU_WHEEL, files)
    cpu = acb.check(wheel)
    assert len(cpu) == 1
    assert "libhsa-runtime64.so.1 needs libdrm.so.2, libz.so.1" in cpu[0]
    assert acb._linux_import_problems(wheel, "w", ["libhsa-runtime64.so.1"], "wheel", "rocm") == []


def test_linux_directory_bundle_that_needs_libgomp_is_rejected(tmp_path: Path) -> None:
    root = _bin_dir(tmp_path, ("libggml-cpu-x64.so", "libggml-cpu-haswell.so"))
    (root / "llama-server").write_bytes(_elf(["libgomp.so.1"]))
    problems = acb.check(root, "cpu", "Linux")
    assert len(problems) == 1
    assert "llama-server needs libgomp.so.1" in problems[0]
    (root / "libgomp.so.1").write_bytes(_elf([]))
    assert acb.check(root, "cpu", "Linux") == []


def test_a_macos_bundle_is_not_read_for_elf_needs(tmp_path: Path) -> None:
    root = _bin_dir(tmp_path, ("llama-server", "libggml-metal.dylib"))
    (root / "llama-server").write_bytes(_elf(["libgomp.so.1"]))
    assert acb.check(root, "metal", "macOS") == []


_MANYLINUX = "manylinux_2_17_x86_64"
_TOOL_BUNDLES = {
    "linux": (f"cpu-py3-none-{_MANYLINUX}", ("llama-server", *_LINUX_VARIANTS), ""),
    "windows": (
        "cpu-py3-none-win_amd64",
        ("llama-server.exe", *_WINDOWS_VARIANTS, *_WINDOWS_CRT),
        ".exe",
    ),
    "macos": ("metal-py3-none-macosx_14_0_arm64", ("llama-server", "libggml-metal.dylib"), ""),
}


def _raw_wheel(
    tmp_path: Path, platform: str, tools: tuple[str, ...], empty: str | None = None
) -> Path:
    """A *platform* wheel with its server files and exactly *tools*; *empty* has no bytes."""
    tag, base, _ = _TOOL_BUNDLES[platform]
    path = tmp_path / f"lilbee_engine_llama_cpp-1.0-1.{tag}.whl"
    with zipfile.ZipFile(path, "w") as zf:
        for entry in (*base, *tools):
            data = b"" if entry == empty else _content(entry)
            zf.writestr(f"lilbee_engine_llama_cpp/bin/{entry}", data)
    return path


def _missing_line(name: str, file: str, kind: str = "wheel") -> str:
    return (
        f"{name}: {kind} is missing {file} from lilbee_engine_llama_cpp/bin/ "
        "(lilbee downloads it on first use, which fails on an offline machine)"
    )


@pytest.mark.parametrize("platform", list(_TOOL_BUNDLES))
@pytest.mark.parametrize("gone", ["llama-swap", "gguf-parser"])
def test_a_wheel_without_an_engine_tool_names_the_tool(
    tmp_path: Path, platform: str, gone: str
) -> None:
    suffix = _TOOL_BUNDLES[platform][2]
    kept = tuple(t for t in _tools(suffix == ".exe") if not t.startswith(gone))
    wheel = _raw_wheel(tmp_path, platform, kept)
    assert acb.check(wheel) == [_missing_line(wheel.name, f"{gone}{suffix}")]


@pytest.mark.parametrize("platform", list(_TOOL_BUNDLES))
def test_a_wheel_without_both_engine_tools_names_each(tmp_path: Path, platform: str) -> None:
    suffix = _TOOL_BUNDLES[platform][2]
    wheel = _raw_wheel(tmp_path, platform, ())
    assert acb.check(wheel) == [
        _missing_line(wheel.name, f"llama-swap{suffix}"),
        _missing_line(wheel.name, f"gguf-parser{suffix}"),
    ]


@pytest.mark.parametrize("platform", list(_TOOL_BUNDLES))
@pytest.mark.parametrize(
    "decoy",
    ["llama-swap{}/LICENSE", "LICENSE-llama-swap", "tools/llama-swap{}", "Llama-Swap{}"],
)
def test_a_file_that_only_holds_the_name_of_a_tool_does_not_count(
    tmp_path: Path, platform: str, decoy: str
) -> None:
    suffix = _TOOL_BUNDLES[platform][2]
    wheel = _raw_wheel(tmp_path, platform, (decoy.format(suffix), f"gguf-parser{suffix}"))
    assert acb.check(wheel) == [_missing_line(wheel.name, f"llama-swap{suffix}")]


@pytest.mark.parametrize("platform", list(_TOOL_BUNDLES))
def test_a_tool_named_for_another_system_does_not_count(tmp_path: Path, platform: str) -> None:
    suffix = _TOOL_BUNDLES[platform][2]
    wheel = _raw_wheel(tmp_path, platform, _tools(suffix != ".exe"))
    assert len(acb.check(wheel)) == 2


@pytest.mark.parametrize("windows", [False, True])
def test_a_wheel_of_an_unknown_platform_takes_either_name(tmp_path: Path, windows: bool) -> None:
    path = tmp_path / "lilbee_engine_llama_cpp-1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as zf:
        for entry in ("llama-server", *_tools(windows)):
            zf.writestr(f"lilbee_engine_llama_cpp/bin/{entry}", b"x")
    assert acb.check(path) == []


_PROGRAMS = ["llama-server", "llama-swap", "gguf-parser"]


@pytest.mark.parametrize("platform", list(_TOOL_BUNDLES))
@pytest.mark.parametrize("program", _PROGRAMS)
def test_a_wheel_with_an_empty_program_says_it_is_empty(
    tmp_path: Path, platform: str, program: str
) -> None:
    suffix = _TOOL_BUNDLES[platform][2]
    file = f"{program}{suffix}"
    wheel = _raw_wheel(tmp_path, platform, _tools(suffix == ".exe"), empty=file)
    assert acb.check(wheel) == [
        f"{wheel.name}: wheel has an empty {file} in lilbee_engine_llama_cpp/bin/"
    ]


@pytest.mark.parametrize("program", _PROGRAMS)
@pytest.mark.parametrize(
    ("runner_os", "backend", "files", "suffix"),
    [
        ("Linux", "cpu", _LINUX_VARIANTS, ""),
        ("Windows", "cpu", (*_WINDOWS_VARIANTS, *_WINDOWS_CRT), ".exe"),
        ("macOS", "metal", ("libggml-metal.dylib",), ""),
    ],
)
def test_an_executable_folder_with_an_empty_program_says_it_is_empty(
    tmp_path: Path, runner_os: str, backend: str, files: tuple[str, ...], suffix: str, program: str
) -> None:
    root = _bin_dir(tmp_path, (f"llama-server{suffix}", *files))
    (root / f"{program}{suffix}").write_bytes(b"")
    assert acb.check(root, backend, runner_os) == [
        f"{root}: executable has an empty {program}{suffix} in lilbee_engine_llama_cpp/bin/"
    ]


def test_a_wheel_without_its_server_gets_one_line(tmp_path: Path) -> None:
    wheel = _server_wheel(tmp_path, server=None)
    assert acb.check(wheel, "cpu", tool="llama-server") == [
        f"{wheel.name}: has no llama-server in its bin directory"
    ]


@pytest.mark.parametrize("gone", _PROGRAMS)
@pytest.mark.parametrize(
    ("runner_os", "files", "suffix"),
    [
        ("Linux", ("llama-server", *_LINUX_VARIANTS), ""),
        ("Windows", ("llama-server.exe", *_WINDOWS_VARIANTS, *_WINDOWS_CRT), ".exe"),
    ],
)
def test_an_executable_folder_without_an_engine_program_names_it(
    tmp_path: Path, runner_os: str, files: tuple[str, ...], suffix: str, gone: str
) -> None:
    root = _bin_dir(tmp_path, files)
    assert acb.check(root, "cpu", runner_os) == []
    (root / f"{gone}{suffix}").unlink()
    assert acb.check(root, "cpu", runner_os) == [
        _missing_line(str(root), f"{gone}{suffix}", "executable")
    ]


def test_the_import_check_of_a_pack_asks_for_no_engine_tool(tmp_path: Path) -> None:
    root = _runtime_bundle(tmp_path, {"llama-server.exe": _KERNEL})
    assert acb.main(["--imports-only", str(root)]) == 0


def test_the_engine_tools_are_the_ones_the_build_fetches() -> None:
    # A name of its own, so the pin modules that other tests hold stay as they are.
    name = "gen_engine_pins_for_the_bundle_check"
    path = _SCRIPT.parents[1] / "gen_engine_pins.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    assert tuple(tool.name for tool in module.TOOL_RELEASES) == acb.ENGINE_TOOLS


def _no_core_graphics(name: str, file: str) -> str:
    return (
        f"{name}: {file} does not load CoreGraphics, so the engine finds no GPU on macOS 14 "
        "and does not start"
    )


_METAL_WHEEL = "lilbee_engine_llama_cpp-1.0-1.metal-py3-none-macosx_11_0_arm64.whl"


def _metal_wheel(tmp_path: Path, library: bytes, name: str = _METAL_WHEEL) -> Path:
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as zf:
        for entry in ("llama-server", *_tools(False)):
            zf.writestr(f"lilbee_engine_llama_cpp/bin/{entry}", b"x")
        zf.writestr("lilbee_engine_llama_cpp/bin/libggml-metal.0.dylib", library)
    return path


@pytest.mark.parametrize("name", [_METAL_WHEEL, _METAL_WHEEL.replace("-1.metal", "")])
def test_a_metal_library_without_core_graphics_is_rejected(tmp_path: Path, name: str) -> None:
    wheel = _metal_wheel(tmp_path, macho_file(METAL), name)
    assert acb.check(wheel) == [_no_core_graphics(name, "libggml-metal.0.dylib")]


@pytest.mark.parametrize(
    "library",
    [metal_library(), macho_file(CORE_GRAPHICS, command=LC_LOAD_WEAK_DYLIB)],
    ids=["load", "weak"],
)
def test_a_metal_library_that_loads_core_graphics_passes(tmp_path: Path, library: bytes) -> None:
    assert acb.check(_metal_wheel(tmp_path, library)) == []


@pytest.mark.parametrize(
    "look_alike",
    [
        "@rpath/CoreGraphics.framework/CoreGraphics",
        "/usr/lib/libCoreGraphics.dylib",
        "/System/Library/Frameworks/CoreGraphicsKit.framework/CoreGraphicsKit",
    ],
)
def test_a_library_named_like_core_graphics_does_not_count(tmp_path: Path, look_alike: str) -> None:
    wheel = _metal_wheel(tmp_path, macho_file(METAL, look_alike))
    assert acb.check(wheel) == [_no_core_graphics(_METAL_WHEEL, "libggml-metal.0.dylib")]


def test_each_metal_library_is_checked_on_its_own(tmp_path: Path) -> None:
    (tmp_path / "libggml-metal.0.dylib").write_bytes(metal_library())
    (tmp_path / "libggml-metal.1.dylib").write_bytes(macho_file(METAL))
    problems = acb.check(tmp_path, runner_os="macOS")
    assert [p for p in problems if "CoreGraphics" in p] == [
        _no_core_graphics(str(tmp_path), "libggml-metal.1.dylib")
    ]


def test_a_metal_executable_without_core_graphics_is_rejected(tmp_path: Path) -> None:
    root = _bin_dir(tmp_path, ("llama-server", "libggml-metal.dylib"))
    (root / "libggml-metal.dylib").write_bytes(macho_file(METAL))
    assert acb.check(root, "metal", "macOS") == [
        _no_core_graphics(str(root), "libggml-metal.dylib")
    ]


def test_a_metal_library_that_is_not_a_macho_stops_the_check(tmp_path: Path) -> None:
    wheel = _metal_wheel(tmp_path, b"x")
    with pytest.raises(ValueError, match=r"libggml-metal\.0\.dylib is not a 64-bit Mach-O"):
        acb.check(wheel)


def test_metal_only_passes_a_folder_whose_library_loads_core_graphics(tmp_path: Path) -> None:
    (tmp_path / "libggml-metal.dylib").write_bytes(metal_library())
    assert acb.main(["--metal-only", str(tmp_path)]) == 0


def test_metal_only_rejects_a_folder_without_the_load(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "libggml-metal.dylib").write_bytes(macho_file(METAL))
    assert acb.main(["--metal-only", str(tmp_path)]) == 1
    assert _no_core_graphics(str(tmp_path), "libggml-metal.dylib") in capsys.readouterr().err


def test_metal_only_rejects_a_folder_with_no_metal_library(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "libggml.dylib").write_bytes(metal_library())
    assert acb.main(["--metal-only", str(tmp_path)]) == 1
    assert f"{tmp_path}: holds no libggml-metal library" in capsys.readouterr().err


@pytest.mark.parametrize("folders", [[], ["no-such-folder"]])
def test_metal_only_needs_a_folder(folders: list[str]) -> None:
    assert acb.main(["--metal-only", *folders]) == 2
