"""The ROCm bundler packs the runtime the engine links, discovered rather than listed.

The wheel this guards exists so an AMD user needs a kernel driver and nothing else.
These tests cover the walk that packs it: every dependency edge is declared by the
fixture, so a library the bundler fails to follow is a test failure rather than a
user's crash, and none of it needs a GPU or a six-hour build.

Whether the result actually loads on a machine without ROCm is settled elsewhere, by
``tools/qa/assert_rocm_bundle_loads.sh`` running it through a real ld.so in a container.
"""

from __future__ import annotations

import pathlib
import shlex
import shutil
import stat
import subprocess
import sys

import pytest

# These drive POSIX shell through bash and build a colon-separated PATH. The scripts
# they cover only ever run on the Linux wheel and executable builders.
pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the scripts under test are POSIX shell, Linux-only in CI"
)

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "tools/wheel-build/bundle_rocm_runtime.sh"

# What the stand-in for build_hipblas_without_solver.sh writes. The stub readelf reads it to
# give that copy the dependencies of a hipBLAS without the solver block.
_BUILT_MARK = "built without solver"
# A built hipBLAS that still has the solver block: the stub nm lists rocsolver_* as undefined.
_CALLS_MARK = "calls rocsolver"
_STUB_BUILD = f"""#!/usr/bin/env bash
echo "$@" >> "${{HIPBLAS_BUILD_LOG}}"
if [ -n "${{HIPBLAS_BUILD_FAILS:-}}" ]; then
  echo "hipBLAS build failed" >&2
  exit "${{HIPBLAS_BUILD_FAILS}}"
fi
mkdir -p "$2"
echo "elf: $1 {_BUILT_MARK}" > "$2/$1"
[ -z "${{HIPBLAS_BUILD_CALLS_SOLVER:-}}" ] || echo "{_CALLS_MARK}" >> "$2/$1"
"""
# What the engine build itself drops in the wheel's bin/, before any ROCm is packed.
_BUILT = ("llama-server", "libggml-hip.so", "libggml-base.so")

# The shared libraries the ROCm runtime links that the pack never ships: the host
# provides them.
_HOST_LIBS = (
    "libelf.so.1",
    "libdrm.so.2",
    "libdrm_amdgpu.so.1",
    "libnuma.so.1",
    "libz.so.1",
    "libzstd.so.1",
)

# A plausible ROCm 7.2 dependency graph. libomp sits in lib/llvm/lib rather than lib,
# which is the split that made the first version of this bundler ship an unloadable
# wheel, and rocblas <-> amdhip is a genuine cycle the walk has to terminate through.
_ROCM_GRAPH = {
    "libamdhip64.so.7": ["librocblas.so.5", *_HOST_LIBS],
    "librocblas.so.5": ["libamdhip64.so.7", "libstdc++.so.6"],
    # The SDK's hipBLAS drags in rocSOLVER for LAPACK entry points ggml never calls, and
    # rocSOLVER alone keeps rocroller alive. 888 MB and 80 MB in the real bundle. The
    # bundler packs a hipBLAS built without the solver instead (see "@nosolver" below).
    "libhipblas.so.3": ["librocblas.so.5", "librocsolver.so.0"],
    "librocsolver.so.0": ["librocroller.so.1"],
    "librocroller.so.1": [],
    "libomp.so": [],
    # Nothing declares comgr: libamdhip64 dlopens it by name.
    "libamd_comgr.so.3": [],
}
_LLVM_LIBS = ("libomp.so",)

# libomp hangs off llama-server and the base library rather than the HIP backend,
# which is how the rocm cell really links: everything is compiled with AMD's clang so
# ggml's OpenMP is libomp, but the HIP backend itself does not use OpenMP. Walking
# only the backend therefore never reaches it.
_NEEDED = {
    "llama-server": ["libggml-base.so", "libomp.so", "libc.so.6"],
    "libggml-hip.so": ["libamdhip64.so.7", "libhipblas.so.3"],
    "libggml-base.so": ["libstdc++.so.6", "libomp.so"],
    **_ROCM_GRAPH,
    # The copy built from source has no solver block, so no rocSOLVER edge.
    "libhipblas.so.3@nosolver": ["librocblas.so.5"],
}


def _write_stub_readelf(bin_dir: pathlib.Path, needed: dict[str, list[str]]) -> None:
    """A readelf that reports DT_NEEDED from *needed*, keyed by basename."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    cases = "\n".join(
        "    {name}) {body} ;;".format(
            name=name,
            body=(
                "printf '%s\\n' "
                + " ".join(f"' 0x0001 (NEEDED) Shared library: [{dep}]'" for dep in deps)
                if deps
                else ":"
            ),
        )
        for name, deps in needed.items()
    )
    stub = bin_dir / "readelf"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'target="${!#}"\n'
        'base="$(basename "${target}")"\n'
        f'if grep -q "{_BUILT_MARK}" "${{target}}" 2>/dev/null; then\n'
        '  base="${base}@nosolver"\n'
        "fi\n"
        'case "${base}" in\n'
        f"{cases}\n"
        "    *) ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def rocm_tree(tmp_path: pathlib.Path) -> pathlib.Path:
    """A ROCm install holding the graph above, split across lib and lib/llvm/lib."""
    lib = tmp_path / "rocm/lib"
    llvm = lib / "llvm/lib"
    (lib / "rocblas/library").mkdir(parents=True)
    llvm.mkdir(parents=True)
    (lib / "rocblas/library/TensileManifest.txt").write_text("shared metadata", encoding="utf-8")
    for arch in ("gfx906", "gfx90a", "gfx942", "gfx1100"):
        (lib / f"rocblas/library/TensileLibrary_{arch}.dat").write_text(
            f"kernels for {arch}", encoding="utf-8"
        )
    for name in _ROCM_GRAPH:
        target = llvm if name in _LLVM_LIBS else lib
        (target / name).write_text(f"elf: {name}", encoding="utf-8")
    # ROCm ships three names for comgr; only the SONAME form may be bundled.
    (lib / "libamd_comgr.so").write_text("elf: libamd_comgr.so.3", encoding="utf-8")
    (lib / "libamd_comgr.so.3.0.0").write_text("elf: libamd_comgr.so.3", encoding="utf-8")
    for package in _NOTICE_PACKAGES:
        docs = tmp_path / "rocm/share/doc" / package
        docs.mkdir(parents=True)
        (docs / "LICENSE.txt").write_text(_licence_text(package), encoding="utf-8")
    return tmp_path / "rocm"


@pytest.fixture
def bin_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    """The wheel's bin/ as the engine build leaves it."""
    path = tmp_path / "bin"
    path.mkdir()
    for name in _BUILT:
        (path / name).write_text(f"elf: {name}", encoding="utf-8")
    return path


def _write_stub_nm(bin_dir: pathlib.Path) -> None:
    """An nm that lists the dynamic undefined symbols of a stub library.

    Every library imports a hipBLAS-free symbol; one marked as still carrying the solver
    block also imports rocsolver_cgetrf_npvt, the first of the 68 that #1503 reported.
    """
    stub = bin_dir / "nm"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'target="${!#}"\n'
        'echo "                 U hipblasCreate"\n'
        f'if grep -q "{_CALLS_MARK}" "${{target}}"; then\n'
        '  echo "                 U rocsolver_cgetrf_npvt"\n'
        "fi\n",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)


def _write_stub_patchelf(bin_dir: pathlib.Path, log: pathlib.Path) -> None:
    """A patchelf that records its arguments instead of rewriting an ELF."""
    stub = bin_dir / "patchelf"
    stub.write_text(f'#!/usr/bin/env bash\necho "$@" >> "{log}"\n', encoding="utf-8")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)


# Everything bundle_rocm_runtime.sh shells out to, minus readelf and patchelf which
# are stubbed. PATH is built from this alone so "patchelf is absent" is a property of
# the test rather than of the host: CI runners have a real one, developer laptops
# usually do not, and the test that asserts absence flipped between them.
_REAL_TOOLS = (
    # bash and env first: the stubs below carry a #!/usr/bin/env bash shebang, which
    # resolves through this PATH like everything else.
    "bash",
    "env",
    "awk",
    "basename",
    "cat",
    "cmp",
    "cp",
    "cut",
    "dirname",
    "du",
    "find",
    "grep",
    "head",
    "ls",
    "mkdir",
    "mktemp",
    "mv",
    "readlink",
    "rm",
    "sed",
    "sort",
    "tr",
)

# The ROCm package that owns each library of the fake install, as rpm -qf answers.
_OWNERS = {
    "libamdhip64.so.7": "hip-runtime-amd",
    "librocblas.so.5": "rocblas",
    "libhipblas.so.3": "hipblas",
    "libomp.so": "rocm-llvm",
    "libamd_comgr.so.3": "comgr",
}
_DEB_SUFFIX = "7.2.4"
_NOTICE_PACKAGES = ("comgr", "hip-runtime-amd", "hipblas", "rocblas", "rocm-llvm")


def _licence_text(package: str) -> str:
    return f"licence text of the {package} package"


def _write_stub_rpm(bin_dir: pathlib.Path, rocm_tree: pathlib.Path) -> None:
    """An rpm that names the owner of a library, a licence and the licence files of a package."""
    cases = "\n".join(f"    {lib}) printf '%s' {pkg} ;;" for lib, pkg in _OWNERS.items())
    stub = bin_dir / "rpm"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'case "$1" in\n'
        "  -qf)\n"
        '    case "$(basename "${!#}")" in\n'
        f"{cases}\n"
        "    esac ;;\n"
        '  -q) echo "${!#}: MIT" ;;\n'
        f'  -ql) ls "{rocm_tree}/share/doc/${{!#}}/"* 2>/dev/null ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)


def _write_stub_dpkg(bin_dir: pathlib.Path, rocm_tree: pathlib.Path) -> None:
    """A dpkg that names the owner of a library and lists the files of a versioned package."""
    cases = "\n".join(
        f"    {lib}) echo '{pkg}{_DEB_SUFFIX}: '\"${{!#}}\" ;;" for lib, pkg in _OWNERS.items()
    )
    stub = bin_dir / "dpkg"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'case "$1" in\n'
        "  -S)\n"
        '    case "$(basename "${!#}")" in\n'
        f"{cases}\n"
        "    esac ;;\n"
        f'  -L) name="${{!#}}"; ls "{rocm_tree}/share/doc/${{name%{_DEB_SUFFIX}}}/"* ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)


def _write_foreign_rpm(bin_dir: pathlib.Path) -> None:
    """An rpm on a dpkg system: installed, with an empty database, so it owns no file."""
    stub = bin_dir / "rpm"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'case "$1" in\n'
        '  -qf) echo "file ${!#} is not owned by any package" ;;\n'
        '  -ql) echo "package ${!#} is not installed" ;;\n'
        "esac\n"
        "exit 1\n",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)


def _write_foreign_dpkg(bin_dir: pathlib.Path) -> None:
    """A dpkg installed on an rpm system: its database is empty, so it owns no file."""
    stub = bin_dir / "dpkg"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'echo "dpkg-query: no path found matching pattern ${!#}" >&2\n'
        "exit 1\n",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)


def _link_real_tools(stub_dir: pathlib.Path) -> None:
    stub_dir.mkdir(parents=True, exist_ok=True)
    for tool in _REAL_TOOLS:
        found = shutil.which(tool)
        assert found, f"{tool} not on PATH; the bundler needs it"
        target = stub_dir / tool
        if not target.exists():
            target.symlink_to(found)


def _write_failing_rm(stub_dir: pathlib.Path) -> None:
    """An rm that fails on a recursive delete, the one an EXIT trap runs, and passes the rest on."""
    real_rm = shutil.which("rm")
    assert real_rm, "rm not on PATH; the bundler needs it"
    stub = stub_dir / "rm"
    stub.unlink(missing_ok=True)
    stub.write_text(
        f'#!/usr/bin/env bash\ncase "$1" in -rf|-fr|-r) exit 1 ;; esac\nexec {real_rm} "$@"\n',
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)


def _sandbox(tmp_path: pathlib.Path) -> pathlib.Path:
    """The bundler beside a stand-in for the hipBLAS build, which needs ROCm sources and an SDK.

    The bundler finds its sibling script and engine-versions.env from its own location, so the
    real script runs unchanged from a copy of the tree layout.
    """
    root = tmp_path / "repo"
    tools = root / "tools/wheel-build"
    tools.mkdir(parents=True, exist_ok=True)
    script = tools / _SCRIPT.name
    if not script.exists():
        shutil.copy(_SCRIPT, script)
        shutil.copy(_ROOT / "engine-versions.env", root / "engine-versions.env")
        build = tools / "build_hipblas_without_solver.sh"
        build.write_text(_STUB_BUILD, encoding="utf-8")
        build.chmod(build.stat().st_mode | stat.S_IEXEC)
    return script


def _run(
    bin_dir: pathlib.Path,
    rocm_tree: pathlib.Path,
    tmp_path: pathlib.Path,
    needed: dict[str, list[str]] | None = None,
    targets: str | None = None,
    with_patchelf: bool = True,
    build_fails: int = 0,
    build_calls_solver: bool = False,
    rm_fails: bool = False,
    dpkg: bool = False,
    foreign_rpm: bool = False,
    foreign_dpkg: bool = False,
) -> subprocess.CompletedProcess[str]:
    stub_dir = tmp_path / "stub"
    _write_stub_readelf(stub_dir, _NEEDED if needed is None else needed)
    _write_stub_nm(stub_dir)
    (_write_stub_dpkg if dpkg else _write_stub_rpm)(stub_dir, rocm_tree)
    if foreign_rpm:
        _write_foreign_rpm(stub_dir)
    if foreign_dpkg:
        _write_foreign_dpkg(stub_dir)
    if with_patchelf:
        _write_stub_patchelf(stub_dir, tmp_path / "patchelf.log")
    _link_real_tools(stub_dir)
    if rm_fails:
        _write_failing_rm(stub_dir)
    env = {
        "ROCM_PATH": str(rocm_tree),
        "PATH": str(stub_dir),
        "HIPBLAS_BUILD_LOG": str(tmp_path / "hipblas-build.log"),
    }
    if targets is not None:
        env["ROCM_TARGETS"] = targets
    if build_fails:
        env["HIPBLAS_BUILD_FAILS"] = str(build_fails)
    if build_calls_solver:
        env["HIPBLAS_BUILD_CALLS_SOLVER"] = "1"
    # bash by absolute path: PATH above is the script's lookup table, not ours.
    bash = shutil.which("bash")
    assert bash, "bash not on PATH"
    return subprocess.run(
        [bash, str(_sandbox(tmp_path)), str(bin_dir), str(tmp_path / "notices")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )


@pytest.fixture
def bundled(bin_dir, rocm_tree, tmp_path):
    """A successful run, for the several assertions that share one."""
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert result.returncode == 0, result.stderr
    return bin_dir


def test_script_is_executable():
    """build_llama_server.sh invokes it by path, so a lost bit fails the rocm cell."""
    assert _SCRIPT.stat().st_mode & stat.S_IEXEC


def test_hipblas_build_script_is_executable():
    """The bundler runs it by path, so a lost bit fails the rocm cell after the engine built."""
    script = _ROOT / "tools/wheel-build/build_hipblas_without_solver.sh"
    assert script.stat().st_mode & stat.S_IEXEC


def test_builds_hipblas_under_the_sdks_soname(bundled, tmp_path):
    """The backend links libhipblas.so.3 by name; a build under another name is never found."""
    args = (tmp_path / "hipblas-build.log").read_text(encoding="utf-8").split()
    assert args[0] == "libhipblas.so.3"


def test_bundles_the_hipblas_built_without_the_solver(bundled):
    """The SDK copy calls 68 rocsolver_* functions; the build from source has none."""
    assert "built without solver" in (bundled / "libhipblas.so.3").read_text(encoding="utf-8")


def test_never_copies_rocsolver_into_the_bundle(bin_dir, rocm_tree, tmp_path):
    """Nothing links rocSOLVER now, so the walk never reaches its 888 MB, even for a moment."""
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert result.returncode == 0, result.stderr
    packed = next(
        line for line in result.stdout.splitlines() if line.startswith("bundled ROCm runtime:")
    )
    assert "librocsolver" not in packed
    assert not (bin_dir / "librocsolver.so.0").exists()


def test_fails_when_the_bundled_hipblas_calls_rocsolver(bin_dir, rocm_tree, tmp_path):
    """The pack ships no librocsolver, so one undefined rocsolver_ symbol fails the load of
    the HIP backend and the engine runs on the CPU with no error (#1503).
    """
    result = _run(bin_dir, rocm_tree, tmp_path, build_calls_solver=True)
    assert result.returncode == 1
    assert "libhipblas.so.3 calls rocSOLVER" in result.stderr
    assert "rocsolver_cgetrf_npvt" in result.stderr


def test_passes_a_hipblas_with_no_rocsolver_symbol(bundled):
    """The check passes the built copy, so the failure above is the symbol, not the check."""
    assert (bundled / "libhipblas.so.3").is_file()


def test_fails_when_hipblas_cannot_be_built(bin_dir, rocm_tree, tmp_path):
    """Falling back to the SDK copy would ship the library that cannot load."""
    result = _run(bin_dir, rocm_tree, tmp_path, build_fails=1)
    assert result.returncode != 0
    assert "hipBLAS build failed" in result.stderr
    assert not (bin_dir / "libhipblas.so.3").exists()


def test_a_hipblas_folder_that_cannot_be_removed_keeps_the_exit_code_of_a_pass(
    bin_dir, rocm_tree, tmp_path
):
    """The EXIT trap removes the scratch folder; a failed delete warns and does not fail."""
    result = _run(bin_dir, rocm_tree, tmp_path, rm_fails=True)
    assert result.returncode == 0, result.stderr
    assert "could not remove" in result.stderr
    assert (bin_dir / "libhipblas.so.3").is_file()


def test_a_hipblas_folder_that_cannot_be_removed_keeps_the_exit_code_of_a_failed_build(
    bin_dir, rocm_tree, tmp_path
):
    """The exit code of the failed hipBLAS build, not the one of the delete, reaches the caller."""
    result = _run(bin_dir, rocm_tree, tmp_path, build_fails=7, rm_fails=True)
    assert result.returncode == 7
    assert "could not remove" in result.stderr


def test_bundles_the_direct_dependencies(bundled):
    """hip and hipblas are what libggml-hip.so links; without them nothing loads."""
    assert (bundled / "libamdhip64.so.7").is_file()
    assert (bundled / "libhipblas.so.3").is_file()


def test_follows_the_closure_transitively(bundled):
    """rocblas is reached only through hip; a one-level copy would miss it."""
    assert (bundled / "librocblas.so.5").is_file()


def test_bundles_the_openmp_runtime_from_the_llvm_directory(bundled):
    """libomp lives in lib/llvm/lib, not lib, and is reached from llama-server alone.

    Two ways to miss it, both of which shipped: search only ROCm's lib directory, or
    seed the walk with the HIP backend rather than everything the build produced.
    """
    assert (bundled / "libomp.so").is_file()


def test_leaves_host_libraries_alone(bundled):
    """libc and libstdc++ come from the machine; bundling them breaks the ABI."""
    assert not (bundled / "libstdc++.so.6").exists()
    assert not (bundled / "libc.so.6").exists()


@pytest.mark.parametrize("soname", _HOST_LIBS)
def test_leaves_each_host_library_to_the_host(bundled, soname):
    """libnuma is LGPL and the other five match the host's driver stack or distro.

    The ROCm tree holds none of them, so the bundler has nothing to copy.
    """
    assert not (bundled / soname).exists()


def test_bundles_the_rocblas_kernels(bundled):
    """rocBLAS loads these as data at runtime; without them the first matmul fails."""
    assert (bundled / "rocblas/library/TensileLibrary_gfx942.dat").is_file()


def test_drops_a_soname_alias_nothing_loads_by(bin_dir, rocm_tree, tmp_path):
    """Three real copies of a 437MB library is most of the wheel, for nothing."""
    (bin_dir / "libggml-hip.so.0.15.1").write_text("elf: libggml-hip.so", encoding="utf-8")
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert result.returncode == 0, result.stderr
    assert not (bin_dir / "libggml-hip.so.0.15.1").exists()
    assert (bin_dir / "libggml-hip.so").is_file()


def test_keeps_an_alias_something_links_against(bin_dir, rocm_tree, tmp_path):
    """A name in someone's DT_NEEDED is load-bearing however identical the bytes."""
    (bin_dir / "libggml-base.so.0").write_text("elf: libggml-base.so", encoding="utf-8")
    needed = {**_NEEDED, "llama-server": ["libggml-base.so.0", "libomp.so"]}
    result = _run(bin_dir, rocm_tree, tmp_path, needed=needed)
    assert result.returncode == 0, result.stderr
    assert (bin_dir / "libggml-base.so.0").is_file()


def _alias_group(bin_dir: pathlib.Path, stem: str, body: str) -> None:
    """The three real files the build leaves where a SONAME symlink chain would be."""
    for name in (f"{stem}.so", f"{stem}.so.0", f"{stem}.so.0.15.1"):
        (bin_dir / name).write_text(body, encoding="utf-8")


def test_keeps_only_the_soname_when_the_backend_is_linked(bin_dir, rocm_tree, tmp_path):
    """GGML_BACKEND_DL is off here, so libggml.so.0 links the backend by SONAME.

    The plain name and the fully-versioned file are then dead weight, and at 437MB each
    they are most of the wheel.
    """
    _alias_group(bin_dir, "libggml-hip", "elf: libggml-hip.so")
    needed = {**_NEEDED, "libggml-base.so": ["libggml-hip.so.0", "libomp.so"]}
    result = _run(bin_dir, rocm_tree, tmp_path, needed=needed)
    assert result.returncode == 0, result.stderr
    assert (bin_dir / "libggml-hip.so.0").is_file()
    assert not (bin_dir / "libggml-hip.so.0.15.1").exists()
    assert not (bin_dir / "libggml-hip.so").exists()


def test_keeps_the_plain_name_when_nothing_links_the_group(bin_dir, rocm_tree, tmp_path):
    """The other build shape: with backends dlopened, the plain name is the only one asked for.

    Deleting it would leave a bundle that loads and then finds no GPU backend, which no
    linker-level check could catch.
    """
    _alias_group(bin_dir, "libggml-extra", "elf: libggml-extra.so")
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert result.returncode == 0, result.stderr
    assert (bin_dir / "libggml-extra.so").is_file()
    assert not (bin_dir / "libggml-extra.so.0").exists()
    assert not (bin_dir / "libggml-extra.so.0.15.1").exists()


def test_never_drops_the_only_copy_of_a_library(bin_dir, rocm_tree, tmp_path):
    """A lone versioned file has no surviving twin, so it must be left alone."""
    (bin_dir / "libsolo.so.4").write_text("elf: the only copy", encoding="utf-8")
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert result.returncode == 0, result.stderr
    assert (bin_dir / "libsolo.so.4").is_file()


def test_keeps_an_alias_whose_bytes_differ(bin_dir, rocm_tree, tmp_path):
    """Only an exact duplicate is redundant; a different build is a different library."""
    (bin_dir / "libggml-hip.so.0.15.1").write_text(
        "elf: a genuinely different build", encoding="utf-8"
    )
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert result.returncode == 0, result.stderr
    assert (bin_dir / "libggml-hip.so.0.15.1").is_file()


def test_repoints_copied_libraries_at_the_bundle(bundled, tmp_path):
    """A copied library keeps a runpath into the ROCm install, which a user has not.

    Without the rewrite the bundle only resolves on a machine that already has ROCm,
    which is every machine that can build it and no machine that needs it.
    """
    calls = (tmp_path / "patchelf.log").read_text(encoding="utf-8").splitlines()
    rewrites = [line for line in calls if "--set-rpath" in line]
    rewritten = {line.split()[-1].rsplit("/", 1)[-1] for line in rewrites}
    # Not rocsolver or rocroller: nothing in the bundle links them, so they are never copied.
    assert rewritten == {
        "libamdhip64.so.7",
        "librocblas.so.5",
        "libhipblas.so.3",
        "libomp.so",
        "libamd_comgr.so.3",
    }
    assert all("--set-rpath $ORIGIN" in line for line in rewrites)


def test_leaves_the_engines_own_libraries_alone(bundled, tmp_path):
    """The build already baked $ORIGIN into those; rewriting them is not this job."""
    calls = (tmp_path / "patchelf.log").read_text(encoding="utf-8")
    assert "libggml-hip.so" not in calls
    assert "llama-server" not in calls


def test_fails_when_patchelf_is_absent(bin_dir, rocm_tree, tmp_path):
    """Silently skipping the rewrite ships a bundle that resolves only where built."""
    result = _run(bin_dir, rocm_tree, tmp_path, with_patchelf=False)
    assert result.returncode == 1
    assert "patchelf is required" in result.stderr


def test_reports_what_it_packed_and_how_big(bin_dir, rocm_tree, tmp_path):
    """The build log is where the wheel's size is read from after a CI run."""
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert "libamdhip64.so.7" in result.stdout
    assert "rocm bundle size:" in result.stdout


def test_fails_when_the_backend_was_never_built(bin_dir, rocm_tree, tmp_path):
    """A CPU-only build is the exact bug this whole branch exists to stop shipping."""
    (bin_dir / "libggml-hip.so").unlink()
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert result.returncode == 1
    assert "no libggml-hip.so was built" in result.stderr


def test_fails_when_the_rocm_tree_is_absent(bin_dir, tmp_path):
    """Silently packing nothing would ship the CPU wheel again under a rocm tag."""
    result = _run(bin_dir, tmp_path / "nonexistent", tmp_path)
    assert result.returncode == 1
    assert "does not exist" in result.stderr


def test_fails_when_a_required_library_is_missing(bin_dir, rocm_tree, tmp_path):
    """hipblas unreachable through DT_NEEDED still means an engine that cannot load."""
    needed = {**_NEEDED, "libggml-hip.so": ["libamdhip64.so.7"]}
    result = _run(bin_dir, rocm_tree, tmp_path, needed=needed)
    assert result.returncode == 1
    assert "libhipblas" in result.stderr


def test_fails_when_the_kernels_are_missing(bin_dir, rocm_tree, tmp_path):
    """A library that loads and dies on first use is worse than one that never loads."""
    shutil.rmtree(rocm_tree / "lib/rocblas")
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert result.returncode == 1
    assert "rocBLAS kernels missing" in result.stderr


def test_drops_kernels_for_architectures_the_engine_cannot_run(bin_dir, rocm_tree, tmp_path):
    """rocBLAS ships kernels for every arch its own build covered, not the ones we compiled.

    They are the single largest thing in the bundle after the backend itself.
    """
    result = _run(bin_dir, rocm_tree, tmp_path, targets="gfx942;gfx1100")
    assert result.returncode == 0, result.stderr
    kernels = bin_dir / "rocblas/library"
    assert (kernels / "TensileLibrary_gfx942.dat").is_file()
    assert (kernels / "TensileLibrary_gfx1100.dat").is_file()
    assert not (kernels / "TensileLibrary_gfx906.dat").exists()
    assert not (kernels / "TensileLibrary_gfx90a.dat").exists()


def test_keeps_kernel_files_that_name_no_architecture(bin_dir, rocm_tree, tmp_path):
    """Shared metadata has no gfx token and dropping it would break every target."""
    result = _run(bin_dir, rocm_tree, tmp_path, targets="gfx942")
    assert result.returncode == 0, result.stderr
    assert (bin_dir / "rocblas/library/TensileManifest.txt").is_file()


def test_keeps_every_kernel_when_the_targets_are_unknown(bin_dir, rocm_tree, tmp_path):
    """Guessing wrong costs a card that silently falls back to CPU, so unset means keep all."""
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert result.returncode == 0, result.stderr
    kernels = bin_dir / "rocblas/library"
    assert (kernels / "TensileLibrary_gfx906.dat").is_file()
    assert (kernels / "TensileLibrary_gfx942.dat").is_file()


def test_does_not_edit_dependency_edges():
    """A removed DT_NEEDED entry leaves its symbols undefined and fails the load (#1503).

    hipBLAS is built without the solver instead, so the edge never exists. The old step
    dropped the rocSOLVER edge and kept the 68 calls through it.
    """
    assert "--remove-needed" not in _SCRIPT.read_text(encoding="utf-8")


def test_never_bundles_what_only_rocsolver_kept_alive(bundled):
    """rocroller is reachable only through rocSOLVER, so it is never copied either."""
    assert not (bundled / "librocroller.so.1").exists()


def test_keeps_libraries_still_reachable_by_another_path(bundled):
    """rocBLAS hangs off hip as well as hipBLAS; collecting one path must not take it."""
    assert (bundled / "librocblas.so.5").is_file()
    assert (bundled / "libhipblas.so.3").is_file()
    assert (bundled / "libamdhip64.so.7").is_file()


def test_bundles_the_library_that_is_only_ever_dlopened(bundled):
    """libamdhip64 loads comgr by SONAME, so no DT_NEEDED walk can discover it."""
    assert (bundled / "libamd_comgr.so.3").is_file()


def test_fails_when_the_dlopened_library_is_missing(bin_dir, rocm_tree, tmp_path):
    """Nothing links it, so only an explicit check can notice it never got copied."""
    (rocm_tree / "lib/libamd_comgr.so.3").unlink()
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert result.returncode == 1
    assert "libamd_comgr" in result.stderr


def test_takes_only_the_soname_of_a_dlopened_library(bundled):
    """cp -L on each of libfoo.so, .so.3 and .so.3.0.0 is three full copies of one library."""
    assert (bundled / "libamd_comgr.so.3").is_file()
    assert not (bundled / "libamd_comgr.so").exists()
    assert not (bundled / "libamd_comgr.so.3.0.0").exists()


def test_keeps_the_dlopened_soname_when_nothing_links_it(bin_dir, rocm_tree, tmp_path):
    """With rocroller gone nothing DT_NEEDEDs comgr, and dedup must still not take it."""
    needed = {**_NEEDED, "librocroller.so.1": []}
    result = _run(bin_dir, rocm_tree, tmp_path, needed=needed)
    assert result.returncode == 0, result.stderr
    assert (bin_dir / "libamd_comgr.so.3").is_file()


def test_never_repoints_a_library_it_deleted(bundled, tmp_path):
    """patchelf fails hard on a missing file, so the bundled list must track deletions.

    A stale entry took the whole rocm cell down after a dedup pass removed the file
    the repoint step then tried to rewrite.
    """
    rewritten = [
        line.split()[-1]
        for line in (tmp_path / "patchelf.log").read_text(encoding="utf-8").splitlines()
        if "--set-rpath" in line
    ]
    assert rewritten, "no runpaths rewritten at all"
    missing = [path for path in rewritten if not pathlib.Path(path).exists()]
    assert missing == [], f"repointed files that no longer exist: {missing}"


def _commands(path: str, start: str = ""):
    """Each command line of a script after `start`, as the words the shell passes on.

    Backslash continuations are joined and comments are dropped, so a word in a comment
    is not in the command.
    """
    text = (_ROOT / path).read_text(encoding="utf-8")
    text = text[text.index(start) :]
    for line in text.replace("\\\n", " ").splitlines():
        try:
            words = shlex.split(line, comments=True)
        except ValueError:  # a heredoc or here-string line with an open quote
            continue
        if words:
            yield words


def _one_command(path: str, start: str, *, has: str, begins: tuple[str, ...]) -> list[str]:
    found = [w for w in _commands(path, start) if tuple(w[: len(begins)]) == begins and has in w]
    assert len(found) == 1, f"{len(found)} commands {begins} with {has} in {path}"
    return found[0]


def test_the_manylinux_image_installs_rocm_cmake():
    """hipBLAS fetches rocm-cmake from GitHub at configure time when the image has none."""
    words = _one_command(
        "tools/wheel-build/llama_gpu_manylinux.sh",
        "  rocm)\n",
        has="hipcc",
        begins=("dnf", "install"),
    )
    assert "rocm-cmake" in words


def test_the_ubuntu_runner_installs_rocm_cmake_at_the_rocm_version():
    """The versioned name, like the other ROCm packages, so no other ROCm can answer."""
    words = _one_command(
        "tools/wheel-build/install_gpu_toolkit.sh",
        "linux_install_rocm()",
        has="patchelf",
        begins=("sudo", "apt-get", "install"),
    )
    assert "rocm-cmake${version}" in words


def test_the_hipblas_configure_cannot_download_rocm_cmake():
    """A configure that finds no rocm-cmake stops, rather than cloning a tag from GitHub."""
    words = _one_command(
        "tools/wheel-build/build_hipblas_without_solver.sh",
        "",
        has="-DBUILD_WITH_SOLVER=OFF",
        begins=("cmake", "-S"),
    )
    assert "-DFETCHCONTENT_FULLY_DISCONNECTED=ON" in words


def test_writes_one_licence_for_each_package_that_owns_a_shipped_library(
    bin_dir, rocm_tree, tmp_path
):
    """The notice of each shipped package is its own licence file, read from the install."""
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert result.returncode == 0, result.stderr
    written = sorted(path.name for path in (tmp_path / "notices").iterdir())
    assert written == [f"LICENSE-ROCm-{package}" for package in _NOTICE_PACKAGES]
    for package in _NOTICE_PACKAGES:
        text = (tmp_path / "notices" / f"LICENSE-ROCm-{package}").read_text(encoding="utf-8")
        assert _licence_text(package) in text


def test_each_licence_opens_with_the_libraries_of_its_package(bin_dir, rocm_tree, tmp_path):
    """A reader of the notice sees which shipped files the licence covers."""
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert result.returncode == 0, result.stderr
    rocblas = (tmp_path / "notices/LICENSE-ROCm-rocblas").read_text(encoding="utf-8")
    assert rocblas.startswith("Shipped libraries of the rocblas package:\n  librocblas.so.5\n")
    llvm = (tmp_path / "notices/LICENSE-ROCm-rocm-llvm").read_text(encoding="utf-8")
    assert "  libomp.so\n" in llvm


def test_a_dpkg_image_names_each_licence_without_the_version_suffix(bin_dir, rocm_tree, tmp_path):
    """The Ubuntu runner versions its package names; the notice file does not carry the version."""
    result = _run(bin_dir, rocm_tree, tmp_path, dpkg=True)
    assert result.returncode == 0, result.stderr
    written = sorted(path.name for path in (tmp_path / "notices").iterdir())
    assert written == [f"LICENSE-ROCm-{package}" for package in _NOTICE_PACKAGES]
    llvm = (tmp_path / "notices/LICENSE-ROCm-rocm-llvm").read_text(encoding="utf-8")
    assert _licence_text("rocm-llvm") in llvm


def test_a_dpkg_image_that_also_has_rpm_asks_dpkg(bin_dir, rocm_tree, tmp_path):
    """The Ubuntu runner carries rpm, and its ROCm packages are dpkg packages."""
    result = _run(bin_dir, rocm_tree, tmp_path, dpkg=True, foreign_rpm=True)
    assert result.returncode == 0, result.stderr
    written = sorted(path.name for path in (tmp_path / "notices").iterdir())
    assert written == [f"LICENSE-ROCm-{package}" for package in _NOTICE_PACKAGES]


def test_an_rpm_image_that_also_has_dpkg_asks_rpm(bin_dir, rocm_tree, tmp_path):
    """A Fedora or AlmaLinux image can carry dpkg, and its ROCm packages are rpm packages."""
    result = _run(bin_dir, rocm_tree, tmp_path, foreign_dpkg=True)
    assert result.returncode == 0, result.stderr
    written = sorted(path.name for path in (tmp_path / "notices").iterdir())
    assert written == [f"LICENSE-ROCm-{package}" for package in _NOTICE_PACKAGES]


def test_a_package_without_a_licence_file_stops_the_bundle(bin_dir, rocm_tree, tmp_path):
    """A shipped library with no licence text is not a bundle that can be published."""
    (rocm_tree / "share/doc/rocblas/LICENSE.txt").unlink()
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert result.returncode == 1
    assert "rocblas ships no licence file" in result.stderr


def test_rocm_llvm_notice_is_written_when_no_shipped_library_belongs_to_it(
    bin_dir, rocm_tree, tmp_path
):
    """With no shipped library owned by rocm-llvm, its notice comes from the explicit entry."""
    (rocm_tree / "lib/llvm/lib/libomp.so").unlink()
    result = _run(bin_dir, rocm_tree, tmp_path)
    assert result.returncode == 0, result.stderr
    assert not (bin_dir / "libomp.so").exists()
    written = sorted(path.name for path in (tmp_path / "notices").iterdir())
    assert written == [f"LICENSE-ROCm-{package}" for package in _NOTICE_PACKAGES]
    llvm = (tmp_path / "notices/LICENSE-ROCm-rocm-llvm").read_text(encoding="utf-8")
    assert _licence_text("rocm-llvm") in llvm
    assert "  libomp.so" not in llvm
