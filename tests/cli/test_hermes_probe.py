"""The probe file that lilbee runs by path in hermes's interpreter."""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from lilbee.cli.launchers import hermes_mcp
from lilbee.cli.launchers.probes import hermes_probe
from tests.conftest import child_pythonpath


def _run_by_path(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(hermes_mcp._PROBE), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_the_probe_file_is_the_module_that_the_tests_import() -> None:
    assert Path(hermes_probe.__file__) == hermes_mcp._PROBE
    assert hermes_mcp._PROBE.is_file()


def test_the_http_client_probe_passes_in_an_interpreter_that_has_the_client() -> None:
    done = _run_by_path(hermes_probe.HTTP_MCP)
    assert (done.returncode, done.stderr) == (0, "")


def test_the_http_client_probe_passes_in_process_when_the_client_imports() -> None:
    assert hermes_probe.main([hermes_probe.HTTP_MCP]) == 0


def test_the_http_client_probe_fails_when_the_client_is_missing() -> None:
    with patch.object(hermes_probe.importlib, "import_module", side_effect=ImportError("none")):
        assert hermes_probe.main([hermes_probe.HTTP_MCP]) == 1


def test_the_requirements_probe_prints_an_empty_list_when_hermes_is_not_installed() -> None:
    done = _run_by_path(hermes_probe.MCP_REQUIREMENTS)
    assert (done.returncode, json.loads(done.stdout)) == (0, [])


def test_the_requirements_probe_keeps_only_the_pins_of_the_mcp_extra(
    capsys: pytest.CaptureFixture[str],
) -> None:
    requirements = [
        "httpx>=0.27",
        "mcp==1.26.0; extra == 'mcp'",
        "starlette==1.0.1 ; extra == 'mcp'",
        "pytest>=8; extra == 'dev'",
        "mcp-extras==1; extra == 'all'",
    ]
    with patch.object(importlib.metadata, "requires", return_value=requirements):
        assert hermes_probe.main([hermes_probe.MCP_REQUIREMENTS]) == 0
    assert json.loads(capsys.readouterr().out) == ["mcp==1.26.0", "starlette==1.0.1"]


def test_the_requirements_probe_reads_the_metadata_of_hermes_agent() -> None:
    with patch.object(importlib.metadata, "requires", return_value=[]) as read:
        hermes_probe.mcp_requirements()
    read.assert_called_once_with("hermes-agent")


def test_a_requirement_with_two_semicolons_is_judged_by_its_first_marker() -> None:
    requirements = ["mcp==1.26.0; extra == 'mcp'; python_version >= '3.10'"]
    with patch.object(importlib.metadata, "requires", return_value=requirements):
        assert hermes_probe.mcp_requirements() == ["mcp==1.26.0"]


def test_metadata_that_is_not_utf8_reads_as_empty_without_a_traceback(
    tmp_path: Path,
) -> None:
    dist = tmp_path / "hermes_agent-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_bytes(b"Name: hermes-agent\nSummary: \xff\xfe\n")
    done = subprocess.run(
        [sys.executable, str(hermes_mcp._PROBE), hermes_probe.MCP_REQUIREMENTS],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        env={**os.environ, "PYTHONPATH": child_pythonpath(tmp_path)},
    )
    assert (done.returncode, json.loads(done.stdout), done.stderr) == (0, [], "")


def test_the_requirements_probe_reads_a_package_without_requirements_as_empty() -> None:
    with patch.object(importlib.metadata, "requires", return_value=None):
        assert hermes_probe.mcp_requirements() == []


def test_the_requirements_probe_reads_a_missing_package_as_empty() -> None:
    missing = importlib.metadata.PackageNotFoundError("hermes-agent")
    with patch.object(importlib.metadata, "requires", side_effect=missing):
        assert hermes_probe.mcp_requirements() == []


def test_an_unknown_probe_name_exits_with_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert hermes_probe.main(["nope"]) == 2
    assert "usage: hermes_probe.py" in capsys.readouterr().err


def test_the_probe_folder_holds_no_module_that_an_import_could_pick_up() -> None:
    folder = hermes_mcp._PROBE.parent
    names = sorted(entry.name for entry in folder.iterdir() if entry.suffix == ".py")
    assert names == ["__init__.py", "hermes_probe.py"]


def test_the_launcher_runs_the_probe_file_by_path_and_keeps_the_user_site() -> None:
    with patch.object(
        hermes_mcp.subprocess, "run", return_value=SimpleNamespace(returncode=0)
    ) as run:
        hermes_mcp.has_http_mcp("/py")
    assert run.call_args.args[0] == ["/py", str(hermes_mcp._PROBE), "http-mcp"]


def test_the_launcher_reads_the_requirements_by_path_and_keeps_the_user_site() -> None:
    answer = SimpleNamespace(stdout="[]")
    with patch.object(hermes_mcp.subprocess, "run", return_value=answer) as run:
        hermes_mcp._mcp_extra_requirements("/py")
    assert run.call_args.args[0] == ["/py", str(hermes_mcp._PROBE), "mcp-requirements"]
