"""Every build of an engine wheel stamps the notices, and the executable build ships them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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


def _workflow_commands(path: Path) -> str:
    """The words of every run step of *path*, comments dropped."""
    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    runs = [
        step["run"]
        for job in parsed["jobs"].values()
        for step in job.get("steps", [])
        if "run" in step
    ]
    return "\n".join(commands(run) for run in runs)


def test_every_engine_wheel_build_stamps_the_notices() -> None:
    """A workflow that builds an engine wheel from the project folder runs the stamp."""
    words = {
        path.name: _workflow_commands(path)
        for path in sorted((_ROOT / ".github" / "workflows").glob("*.yml"))
    }
    builders = [
        name
        for name, text in words.items()
        if "packaging/engine-wheel" in text and "python -m build --wheel" in text
    ]
    assert builders == ["build-multigpu.yml"]
    for name in builders:
        assert _STAMP in words[name]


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
    assert "2>/dev/null" not in between


def test_the_binary_build_stages_the_environment_without_the_build_tool() -> None:
    script = _build_script()
    stage = "stage_notice_closure.py "
    assert script.index(stage) < script.index("collect_python_licences.py")
    assert stage + "$NOTICE_SITE $NOTICE_STAGE nuitka " in script
