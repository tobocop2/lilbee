"""The ROCm bundle load check binds every symbol at once, as ggml does.

ggml loads each backend with ``dlopen(RTLD_NOW)``. One undefined symbol anywhere in the
closure of ``libggml-hip.so`` makes the load fail, ggml skips the backend, and the engine
runs on the CPU with no error. Plain ``ldd`` binds lazily and names only missing files, so
it passed a bundle whose ``libhipblas`` still called rocSOLVER (#1503).

The container script runs here on the host through a ``docker`` that pipes the script to
``bash``, with ``ldd`` and ``python3`` replaced by stand-ins that read marker words in each
file. The real loader is exercised by the CI cells that build the pack.
"""

from __future__ import annotations

import pathlib
import shutil
import stat
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the scripts under test are POSIX shell, Linux-only in CI"
)

_SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "tools/qa/assert_rocm_bundle_loads.sh"

_DOCKER = """#!/usr/bin/env bash
# Find the mounted bundle, point the script's /bundle at it, run the script here.
prev=""
for arg in "$@"; do
  case "${arg}" in *:/bundle:ro) dir="${arg%:/bundle:ro}" ;; esac
  [ "${prev}" = "-e" ] && export "${arg}"
  prev="${arg}"
done
sed "s#/bundle#${dir}#g" | bash -s
"""

# Lazy binding hides an undefined symbol; ldd -r shows it.
_LDD = """#!/usr/bin/env bash
file="${!#}"
bound_now=""
for arg in "$@"; do [ "${arg}" = "-r" ] && bound_now=1; done
echo "ldd $*" >> "${STUB_LOG}"
echo "	libc.so.6 => /lib/libc.so.6"
if [ -n "${bound_now}" ] && grep -q UNDEFINED_SYMBOL "${file}"; then
  echo "undefined symbol: rocsolver_cgetrf_npvt	(${file})"
fi
"""

# The last argument is the library, as in the real call.
_PYTHON = """#!/usr/bin/env bash
file="${!#}"
echo "dlopen ${file}" >> "${STUB_LOG}"
if grep -q DLOPEN_FAILS "${file}"; then
  echo "OSError: ${file}: cannot open shared object file" >&2
  exit 1
fi
"""

_NOOP = "#!/usr/bin/env bash\nexit 0\n"


def _stub(path: pathlib.Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def stubs(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "stubs"
    path.mkdir()
    _stub(path / "docker", _DOCKER)
    _stub(path / "ldd", _LDD)
    _stub(path / "python3", _PYTHON)
    for name in ("apt-get", "readelf"):
        _stub(path / name, _NOOP)
    return path


@pytest.fixture
def bundle(tmp_path: pathlib.Path) -> pathlib.Path:
    """The files the check names, all clean."""
    path = tmp_path / "bundle"
    path.mkdir()
    for name in ("llama-server", "libggml-hip.so", "libhipblas.so.3", "libamd_comgr.so.3"):
        (path / name).write_text(f"elf: {name}", encoding="utf-8")
    return path


def _run(stubs: pathlib.Path, bundle: pathlib.Path) -> subprocess.CompletedProcess[str]:
    bash = shutil.which("bash")
    assert bash, "bash is needed to run the container script here"
    log = bundle.parent / "calls.log"
    log.touch()
    env = {"PATH": f"{stubs}:/usr/bin:/bin", "STUB_LOG": str(log)}
    return subprocess.run(
        [bash, str(_SCRIPT), str(bundle)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )


def _calls(bundle: pathlib.Path) -> list[str]:
    return (bundle.parent / "calls.log").read_text(encoding="utf-8").splitlines()


def test_passes_a_bundle_that_binds_cleanly(stubs, bundle):
    """The baseline: nothing undefined and every library loads."""
    result = _run(stubs, bundle)
    assert result.returncode == 0, result.stderr
    assert "every ROCm dependency resolves" in result.stdout


def test_fails_on_an_undefined_symbol_that_only_immediate_binding_shows(stubs, bundle):
    """libhipblas called rocsolver_* with the library gone; lazy ldd printed nothing."""
    (bundle / "libhipblas.so.3").write_text("elf: libhipblas UNDEFINED_SYMBOL", encoding="utf-8")
    result = _run(stubs, bundle)
    assert result.returncode == 1
    assert "UNRESOLVED in libhipblas.so.3" in result.stderr
    assert "rocsolver_cgetrf_npvt" in result.stderr


def test_fails_on_an_undefined_symbol_in_the_server_binary(stubs, bundle):
    (bundle / "llama-server").write_text("elf: llama-server UNDEFINED_SYMBOL", encoding="utf-8")
    result = _run(stubs, bundle)
    assert result.returncode == 1
    assert "UNRESOLVED in llama-server" in result.stderr


def test_fails_when_a_library_does_not_load(stubs, bundle):
    """ldd -r can pass and the load still fail, so each library is also loaded."""
    (bundle / "libggml-hip.so").write_text("elf: libggml-hip DLOPEN_FAILS", encoding="utf-8")
    result = _run(stubs, bundle)
    assert result.returncode == 1
    assert "UNRESOLVED in libggml-hip.so" in result.stderr
    assert "dlopen failed" in result.stderr


def test_loads_every_library_not_only_the_backend(stubs, bundle):
    """hipBLAS is a dependency of the backend, and so is each library it links."""
    result = _run(stubs, bundle)
    assert result.returncode == 0, result.stderr
    loaded = {line.split()[1] for line in _calls(bundle) if line.startswith("dlopen ")}
    assert loaded == {
        str(bundle / "libggml-hip.so"),
        str(bundle / "libhipblas.so.3"),
        str(bundle / "libamd_comgr.so.3"),
    }


def test_binds_symbols_at_once_for_every_library(stubs, bundle):
    """ldd without -r binds lazily, which is the check that missed the bug."""
    _run(stubs, bundle)
    ldd_calls = [line for line in _calls(bundle) if line.startswith("ldd ")]
    assert ldd_calls
    assert all(" -r " in f"{line} " for line in ldd_calls)
