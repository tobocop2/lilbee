"""The bare-machine check fails a bundle that needs a library the base image lacks.

The release engine of v0.6.90b694 linked libgomp.so.1 and carried none: the build host
had it, so every check on the build host passed, and a clean Ubuntu host could not start
the server (#2361). The script runs here as the container runs it, with ``ldd`` replaced by
a stand-in that reads marker words in each file and ``MINIMAL_ROOT`` pointing at a folder
that plays the root of the image. The real loader is exercised by the CI cells that build
the engine.
"""

from __future__ import annotations

import pathlib
import re
import shlex
import shutil
import stat
import subprocess
import sys
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the script under test is POSIX shell, Linux-only in CI"
)

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "tools/wheel-build/check_server_minimal.sh"
_ACTION = ".github/actions/bundle-llama-server/action.yml"
_ENGINE_BIN = "packaging/engine-wheel/lilbee_engine_llama_cpp/bin"
_ENGINE_BUILDS = {
    _ACTION: "inputs.backend",
    ".github/workflows/build-multigpu.yml": "matrix.backend",
}

_LDD = """#!/usr/bin/env bash
file="${!#}"
echo "ldd ${file##*/}" >> "${STUB_LOG}"
if grep -q LDD_FAILS "${file}"; then
  echo "not a dynamic executable" >&2
  exit 1
fi
echo "	libc.so.6 => /lib/libc.so.6"
grep -q NEEDS_GOMP "${file}" && echo "	libgomp.so.1 => not found"
grep -q NEEDS_DRIVER "${file}" && echo "	libcuda.so.1 => not found"
exit 0
"""

_SERVER = """#!/usr/bin/env bash
echo "llama-server $*" >> "${STUB_LOG}"
grep -q "SERVER_FAI[L]S" "$0" && exit 127
exit 0
"""


def _stub(path: pathlib.Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def stubs(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "stubs"
    path.mkdir()
    _stub(path / "ldd", _LDD)
    return path


@pytest.fixture
def image_root(tmp_path: pathlib.Path) -> pathlib.Path:
    """A root folder that holds the C library and no OpenMP runtime, as the bare image does."""
    path = tmp_path / "image"
    (path / "lib").mkdir(parents=True)
    (path / "lib" / "libc.so.6").write_text("libc", encoding="utf-8")
    return path


@pytest.fixture
def bundle(tmp_path: pathlib.Path) -> pathlib.Path:
    """A clean bundle: a server and two libraries."""
    path = tmp_path / "bundle"
    path.mkdir()
    _stub(path / "llama-server", _SERVER)
    for name in ("libggml-base.so.0", "libllama.so.0"):
        (path / name).write_text(f"elf: {name}", encoding="utf-8")
    return path


def _run(
    stubs: pathlib.Path,
    image_root: pathlib.Path,
    bundle: pathlib.Path,
    *flags: str,
) -> subprocess.CompletedProcess[str]:
    bash = shutil.which("bash")
    assert bash, "bash is needed to run the check here"
    log = bundle.parent / "calls.log"
    log.touch()
    env = {
        "PATH": f"{stubs}:/usr/bin:/bin",
        "STUB_LOG": str(log),
        "MINIMAL_ROOT": str(image_root),
    }
    return subprocess.run(
        [bash, str(_SCRIPT), *flags, str(bundle / "llama-server")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )


def _calls(bundle: pathlib.Path) -> list[str]:
    return (bundle.parent / "calls.log").read_text(encoding="utf-8").splitlines()


def _servers(bundle: pathlib.Path) -> list[str]:
    return [call for call in _calls(bundle) if call.startswith("llama-server")]


def test_passes_a_bundle_that_resolves(stubs, image_root, bundle):
    result = _run(stubs, image_root, bundle, "--bundle")
    assert result.returncode == 0, result.stderr
    assert [call for call in _calls(bundle) if call.startswith("ldd ")] == [
        "ldd llama-server",
        "ldd libggml-base.so.0",
        "ldd libllama.so.0",
    ]


def test_fails_when_a_library_needs_libgomp_that_the_base_image_lacks(stubs, image_root, bundle):
    """The #2361 shape: the build host has libgomp, the bare image does not."""
    (bundle / "libggml-base.so.0").write_text("elf: NEEDS_GOMP", encoding="utf-8")
    result = _run(stubs, image_root, bundle, "--bundle")
    assert result.returncode == 1
    assert "libgomp.so.1 => not found" in result.stdout
    assert "libggml-base.so.0 has an unresolved library" in result.stderr


def test_without_bundle_only_the_server_is_resolved(stubs, image_root, bundle):
    (bundle / "libggml-base.so.0").write_text("elf: NEEDS_GOMP", encoding="utf-8")
    result = _run(stubs, image_root, bundle)
    assert result.returncode == 0, result.stderr
    assert [call for call in _calls(bundle) if call.startswith("ldd ")] == ["ldd llama-server"]
    assert _servers(bundle) == ["llama-server --version"]


def test_does_not_start_the_server_when_a_library_is_missing(stubs, image_root, bundle):
    (bundle / "libllama.so.0").write_text("elf: NEEDS_GOMP", encoding="utf-8")
    _run(stubs, image_root, bundle, "--bundle")
    assert not _servers(bundle)


def test_fails_when_the_server_itself_needs_a_missing_library(stubs, image_root, bundle):
    _stub(bundle / "llama-server", _SERVER + "# NEEDS_GOMP\n")
    result = _run(stubs, image_root, bundle, "--bundle")
    assert result.returncode == 1
    assert "llama-server has an unresolved library" in result.stderr


def test_names_every_file_that_misses_a_library(stubs, image_root, bundle):
    for name in ("libggml-base.so.0", "libllama.so.0"):
        (bundle / name).write_text("elf: NEEDS_GOMP", encoding="utf-8")
    result = _run(stubs, image_root, bundle, "--bundle")
    assert "libggml-base.so.0 has an unresolved" in result.stderr
    assert "libllama.so.0 has an unresolved" in result.stderr


def test_the_gpu_driver_library_is_missing_for_a_server_that_is_not_started(
    stubs, image_root, bundle
):
    (bundle / "libllama.so.0").write_text("elf: NEEDS_DRIVER", encoding="utf-8")
    result = _run(stubs, image_root, bundle, "--bundle", "--no-exec")
    assert result.returncode == 0, result.stderr


def test_the_gpu_driver_library_is_not_excused_for_a_server_that_is_started(
    stubs, image_root, bundle
):
    (bundle / "libllama.so.0").write_text("elf: NEEDS_DRIVER", encoding="utf-8")
    result = _run(stubs, image_root, bundle, "--bundle")
    assert result.returncode == 1
    assert "libcuda.so.1 => not found" in result.stdout


def test_a_failed_ldd_is_a_failure_not_a_pass(stubs, image_root, bundle):
    """ldd prints no 'not found' for a file it cannot analyse; its status is what shows it."""
    (bundle / "libllama.so.0").write_text("elf: LDD_FAILS", encoding="utf-8")
    result = _run(stubs, image_root, bundle, "--bundle")
    assert result.returncode == 1
    assert "not a dynamic executable" in result.stderr
    assert not _servers(bundle)


def test_starts_the_server_and_lists_the_devices(stubs, image_root, bundle):
    """ldd names a missing file; starting the server makes the loader open the backends."""
    _run(stubs, image_root, bundle, "--bundle")
    assert _servers(bundle) == ["llama-server --version", "llama-server --list-devices"]


def test_a_server_that_fails_to_start_fails_the_check(stubs, image_root, bundle):
    _stub(bundle / "llama-server", _SERVER + "# SERVER_FAILS\n")
    result = _run(stubs, image_root, bundle, "--bundle")
    assert result.returncode == 127


def test_no_exec_resolves_without_starting_the_server(stubs, image_root, bundle):
    """A CUDA server needs a driver to start, so only its libraries are resolved."""
    result = _run(stubs, image_root, bundle, "--bundle", "--no-exec")
    assert result.returncode == 0, result.stderr
    assert not _servers(bundle)
    assert len([call for call in _calls(bundle) if call.startswith("ldd ")]) == 3


def test_no_exec_still_fails_a_missing_library(stubs, image_root, bundle):
    (bundle / "libllama.so.0").write_text("elf: NEEDS_GOMP", encoding="utf-8")
    result = _run(stubs, image_root, bundle, "--bundle", "--no-exec")
    assert result.returncode == 1
    assert "libllama.so.0 has an unresolved library" in result.stderr


def test_fails_a_bundle_with_no_server(stubs, image_root, bundle):
    (bundle / "llama-server").unlink()
    result = _run(stubs, image_root, bundle, "--bundle")
    assert result.returncode == 1
    assert "no file" in result.stderr


def test_fails_a_bundle_that_holds_nothing_to_resolve(stubs, image_root, bundle):
    """A glob that matched nothing must not read as a clean bundle."""
    for name in ("libggml-base.so.0", "libllama.so.0"):
        (bundle / name).unlink()
    result = _run(stubs, image_root, bundle, "--bundle")
    assert result.returncode == 1
    assert "no file" in result.stderr
    assert not _servers(bundle)


def test_an_image_that_holds_libgomp_proves_nothing_and_is_refused(stubs, image_root, bundle):
    """The control: a bare image that gained libgomp would pass an unbundled build."""
    (image_root / "lib" / "libgomp.so.1").write_text("gomp", encoding="utf-8")
    result = _run(stubs, image_root, bundle, "--bundle")
    assert result.returncode == 1
    assert "the container holds an OpenMP runtime" in result.stderr
    assert not [call for call in _calls(bundle) if call.startswith("ldd ")]


def test_an_image_without_libc_is_refused(stubs, tmp_path, bundle):
    """An empty search must not read as a clean image."""
    empty = tmp_path / "empty"
    empty.mkdir()
    result = _run(stubs, empty, bundle, "--bundle")
    assert result.returncode == 1
    assert "the control found no libc.so.6" in result.stderr


def test_an_unknown_option_is_refused(stubs, image_root, bundle):
    result = _run(stubs, image_root, bundle, "--quiet")
    assert result.returncode == 1
    assert "unknown option --quiet" in result.stderr


def _engine_build_steps(workflow: str) -> list[dict[str, Any]]:
    """Return the steps of every job of *workflow* that run the bare check."""
    document = yaml.safe_load((_ROOT / workflow).read_text(encoding="utf-8"))
    if "runs" in document:
        step_lists = [document["runs"]["steps"]]
    else:
        step_lists = [job["steps"] for job in document["jobs"].values()]
    return [
        step
        for steps in step_lists
        for step in steps
        if _SCRIPT.name in step.get("run", "") + step.get("with", {}).get("args", "")
    ]


def _container_command(step: dict[str, Any]) -> list[str]:
    """Return the image of the check container and the command that it runs."""
    if "uses" in step:
        image = step["uses"].removeprefix("docker://")
        args = re.sub(r"\$\{\{.*?\}\}", "", step["with"]["args"])
        return [image, step["with"]["entrypoint"], *shlex.split(args)]
    words = shlex.split(step["run"], comments=True)
    assert words[:3] == ["set", "-euo", "pipefail"]
    assert "true" not in words
    assert words[words.index("docker") + 1] == "run"
    return words[words.index("ubuntu:22.04") :]


@pytest.mark.parametrize(("workflow", "backend"), sorted(_ENGINE_BUILDS.items()))
def test_every_engine_build_runs_the_bare_container_check(workflow, backend):
    """The step is parsed: a commented body or a false condition leaves it out of the build."""
    (step,) = _engine_build_steps(workflow)
    conditions = step["if"].split(" && ")
    assert "runner.os == 'Linux'" in conditions
    assert f"{backend} != 'rocm'" in conditions
    allowed = {"steps.engine.outputs.needs-build == 'true'", "runner.os == 'Linux'"}
    assert set(conditions) <= allowed | {f"{backend} != 'rocm'"}
    assert "continue-on-error" not in step
    image, shell, script, *arguments = _container_command(step)
    assert (image, shell) == ("ubuntu:22.04", "bash")
    assert script.endswith(("/check.sh", f"/{_SCRIPT.name}"))
    assert "--bundle" in arguments
    assert arguments[-1].endswith("/llama-server")


def test_the_action_names_the_check_and_the_bundle_by_their_workspace_paths():
    """The runner mounts the workspace at /github/workspace in the container that it starts."""
    (step,) = _engine_build_steps(_ACTION)
    _, _, script, *arguments = _container_command(step)
    workspace = "/github/workspace/"
    assert script == workspace + _SCRIPT.relative_to(_ROOT).as_posix()
    assert arguments[-1] == f"{workspace}{_ENGINE_BIN}/llama-server"
    no_exec = "${{ startsWith(inputs.backend, 'cu') && '--no-exec' || '' }}"
    assert no_exec in step["with"]["args"]
    assert step["env"] == {"LD_LIBRARY_PATH": ""}


def _actions_of_container_jobs() -> set[str]:
    """Return the composite actions of this repository that a job inside a container uses."""
    used: set[str] = set()
    for workflow in (_ROOT / ".github/workflows").glob("*.yml"):
        for job in yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"].values():
            if "container" in job:
                used.update(step.get("uses", "") for step in job["steps"])
    return {uses.removeprefix("./") for uses in used if uses.startswith("./.github/actions/")}


def test_no_action_of_a_container_job_needs_a_docker_client():
    """The image of a job container holds no docker command."""
    actions = _actions_of_container_jobs()
    assert ".github/actions/bundle-llama-server" in actions
    commands = {
        f"{action}: {step['name']}"
        for action in actions
        for step in yaml.safe_load((_ROOT / action / "action.yml").read_text(encoding="utf-8"))[
            "runs"
        ]["steps"]
        if re.search(r"^\s*(sudo\s+)?docker\s", step.get("run", ""), re.MULTILINE)
    }
    assert not commands
