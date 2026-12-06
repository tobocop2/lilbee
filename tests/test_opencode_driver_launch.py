"""The tmux call that starts opencode for a QA cell runs `uv` itself, with no shell."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_QA_DIR = Path(__file__).resolve().parents[1] / "tools" / "qa" / "opencode"
_LOCAL_MODULES = ("opencode_driver", "harness_config", "events")


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    """The QA driver, imported from its folder and removed from the module table afterwards."""
    monkeypatch.syspath_prepend(str(_QA_DIR))
    for name in _LOCAL_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module("opencode_driver")
    monkeypatch.setattr(module, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(module, "_wait_for_opencode_ui", lambda session, workspace: None)
    return module


def _tmux_calls(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **_: object) -> SimpleNamespace:
        calls.append(list(argv))
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def test_the_cell_starts_in_its_workspace_with_uv_and_no_shell(
    driver: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _tmux_calls(monkeypatch)
    workspace = tmp_path / "ws"

    driver.launch_opencode_in_tmux(workspace, "cell-1")

    (argv,) = [call for call in calls if call[:2] == ["tmux", "new-session"]]
    assert argv[argv.index("-c") + 1] == str(workspace)
    assert argv[-6:] == ["uv", "run", "lilbee", "launch", "opencode", "--no-prompt"]
    assert f"LILBEE_DATA={workspace / '.lilbee'}" in argv
    assert not {"sh", "bash", "-lc", "-c"} & set(argv[argv.index("-c") + 2 :])
