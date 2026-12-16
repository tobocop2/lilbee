"""Every build of an engine wheel stamps the notices, and the executable build ships them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from tests._workflow_steps import commands, steps

_ROOT = Path(__file__).resolve().parents[1]
_ACTION = _ROOT / ".github" / "actions" / "bundle-llama-server" / "action.yml"
_BINARY_BUILD = _ROOT / "tools" / "wheel-build" / "build_lilbee_binary.sh"
_PIN = "write_engine_pin.sh"
_STAMP = "stamp_engine_notices.sh"


def _action_steps() -> list[dict[str, Any]]:
    return list(yaml.safe_load(_ACTION.read_text(encoding="utf-8"))["runs"]["steps"])


def _step_running(all_steps: list[dict[str, Any]], marker: str) -> dict[str, Any]:
    found = [s for s in all_steps if marker in commands(s.get("run", ""))]
    assert len(found) == 1, f"{len(found)} steps run {marker}"
    return found[0]


def _assert_stamped_between(step: dict[str, Any], last: str) -> None:
    """The step writes the pin, then stamps, then runs *last*, and has no condition."""
    script = commands(step["run"])
    assert "if" not in step
    assert script.index(_PIN) < script.index(_STAMP) < script.index(last)


def test_the_action_stamps_the_notices_between_the_pin_and_the_install() -> None:
    _assert_stamped_between(_step_running(_action_steps(), _PIN), "uv pip install")


def test_the_multigpu_wheel_is_stamped_between_the_pin_and_the_build() -> None:
    all_steps = steps("build-multigpu.yml", "build-multigpu")
    _assert_stamped_between(_step_running(all_steps, "python -m build --wheel"), "python -m build")


def _workflow_commands(parsed: dict[str, Any]) -> str:
    """The words of every run step of the *parsed* workflow, comments dropped."""
    runs = [
        step["run"]
        for job in parsed["jobs"].values()
        for step in job.get("steps", [])
        if "run" in step
    ]
    return "\n".join(commands(run) for run in runs)


def _folder_words(node: Any) -> list[str]:
    """Every value of an env, working-directory or run key at any level of *node*."""
    if isinstance(node, list):
        return [word for item in node for word in _folder_words(item)]
    if not isinstance(node, dict):
        return []
    words: list[str] = []
    for key, value in node.items():
        if key == "env" and isinstance(value, dict):
            words += [str(v) for v in value.values()]
        elif key == "working-directory" or (key == "run" and isinstance(value, str)):
            words.append(commands(str(value)))
        else:
            words += _folder_words(value)
    return words


def test_every_engine_wheel_build_stamps_the_notices() -> None:
    """A workflow that builds an engine wheel from the project folder runs the stamp."""
    parsed = {
        path.name: yaml.safe_load(path.read_text(encoding="utf-8"))
        for path in sorted((_ROOT / ".github" / "workflows").glob("*.yml"))
    }
    runs = {name: _workflow_commands(workflow) for name, workflow in parsed.items()}
    builders = [
        name
        for name, workflow in parsed.items()
        if "packaging/engine-wheel" in "\n".join(_folder_words(workflow))
        and "python -m build --wheel" in runs[name]
    ]
    assert builders == ["build-multigpu.yml"]
    for name in builders:
        assert _STAMP in runs[name]


def _build_script() -> str:
    """The build script as the shell reads it: one line of words, comments dropped."""
    return commands(_BINARY_BUILD.read_text(encoding="utf-8"))


def test_the_binary_build_collects_the_notices_before_nuitka_and_ships_them() -> None:
    script = _build_script()
    collect = script.index("collect_python_licences.py")
    nuitka = script.index("-m nuitka")
    assert collect < nuitka
    assert script.index("--include-data-dir=$NOTICE_OUT=lilbee/third_party") > nuitka
    between = script[collect:nuitka]
    assert "||" not in between
    assert "/dev/null" not in between


def test_the_binary_build_stages_the_environment_without_the_build_tool() -> None:
    script = _build_script()
    stage = script.index("stage_notice_closure.py ")
    collect = script.index("collect_python_licences.py")
    assert stage < collect
    assert "stage_notice_closure.py --runtime nuitka $NOTICE_SITE $NOTICE_STAGE nuitka " in script
    assert "||" not in script[stage:collect]


def test_each_rocm_notice_names_the_libraries_that_it_covers() -> None:
    pack = (_ROOT / "tools" / "wheel-build" / "llama_gpu_manylinux.sh").read_text(encoding="utf-8")
    rocm = pack[pack.index("owners=") : pack.index("esac", pack.index("owners="))]
    assert "rpm -qf" in rocm
    assert rocm.index("Shipped libraries of the ${pkg} package") < rocm.index('cat "${out}"')
    assert "$1 == pkg" in rocm


def test_the_binary_build_ships_the_interpreter_and_compiler_runtime_notices() -> None:
    script = _build_script()
    nuitka = script.index("-m nuitka")
    interpreter = script.index("--interpreter $PBS_DIR/python $PY_PREFIX")
    assert script.index("SOURCE-MPL-2.0") < interpreter < nuitka
    assert "$NOTICE_OUT/python-${PY_VERSION}" in script[interpreter:nuitka]
    assert "cp -R $NOTICE_STAGE/runtime/. $NOTICE_OUT/" in script[interpreter:nuitka]
    assert "||" not in script[script.index("PY_PREFIX=") : nuitka]


def test_the_binary_build_reads_the_release_of_the_interpreter_and_checks_the_archive() -> None:
    script = _build_script()
    tag = script[script.index("PBS_TAG=") : script.index("-m nuitka")]
    assert "sys.base_prefix, 'BUILD'" in tag
    assert "has no BUILD file" in tag
    assert "SHA256SUMS" in tag
    assert "if [ $PBS_GOT != $PBS_SHA256 ]" in tag
    assert tag.index("SHA256SUMS") < tag.index("zstd -dc")


def _uv_versions(workflow: str) -> list[str]:
    """The uv version of each setup-uv step in a job that runs the binary build script."""
    text = (_ROOT / ".github" / "workflows" / workflow).read_text(encoding="utf-8")
    versions = []
    for job in yaml.safe_load(text)["jobs"].values():
        job_steps = job.get("steps", [])
        if not any("build_lilbee_binary.sh" in s.get("run", "") for s in job_steps):
            continue
        versions += [
            s["with"]["version"]
            for s in job_steps
            if str(s.get("uses", "")).startswith("astral-sh/setup-uv@")
        ]
    return versions


@pytest.mark.parametrize(
    "workflow",
    [
        "release.yml",
        "build-gpu-executables.yml",
        "build-oldmac-executables.yml",
        "flatpak-validate.yml",
    ],
)
def test_the_executable_builds_pin_the_uv_that_writes_the_release_of_the_interpreter(
    workflow: str,
) -> None:
    versions = _uv_versions(workflow)
    assert versions, f"{workflow} has no setup-uv step in a job that builds an executable"
    assert set(versions) == {"0.13.8"}
