"""Tests for ``lilbee.data.store.cpu_gate``: a CPU without AVX2 stops before lancedb loads."""

from __future__ import annotations

import importlib.metadata
import os
import subprocess
import sys
from pathlib import Path

import pytest

from lilbee.data.store import cpu_gate
from lilbee.runtime import cpu_features

_ROOT = Path(__file__).resolve().parents[1]
_BUILD_SCRIPT = _ROOT / "tools" / "wheel-build" / "build_lilbee_binary.sh"


def _installed(monkeypatch: pytest.MonkeyPatch, version: str | Exception) -> None:
    def read(name: str) -> str:
        assert name == "lancedb"
        if isinstance(version, Exception):
            raise version
        return version

    monkeypatch.setattr(cpu_gate.importlib.metadata, "version", read)


class TestRequireSupportedCpu:
    def test_a_cpu_without_avx2_exits_with_the_plain_message(self, monkeypatch) -> None:
        monkeypatch.setattr(cpu_features, "avx2_present", lambda: False)
        _installed(monkeypatch, "0.40.0")
        with pytest.raises(SystemExit, match="lacks AVX2") as stop:
            cpu_gate.require_supported_cpu()
        message = str(stop.value.code)
        assert message == cpu_gate.AVX2_MISSING
        assert "Haswell" in message
        assert "lilbee-compat" in message
        assert "lancedb" not in message

    @pytest.mark.parametrize("present", [True, None])
    def test_a_cpu_with_avx2_or_an_unread_cpu_passes(self, monkeypatch, present) -> None:
        monkeypatch.setattr(cpu_features, "avx2_present", lambda: present)
        _installed(monkeypatch, "0.40.0")
        cpu_gate.require_supported_cpu()

    @pytest.mark.parametrize("version", ["0.40.0+compat", "0.40.0+compat.1", "0.34.0b3+compat"])
    def test_the_compat_build_runs_without_avx2(self, monkeypatch, version) -> None:
        monkeypatch.setattr(cpu_features, "avx2_present", lambda: False)
        _installed(monkeypatch, version)
        cpu_gate.require_supported_cpu()

    @pytest.mark.parametrize("version", ["0.40.0+compatible", "0.40.0+local", "1.0.dev0"])
    def test_another_local_label_still_needs_avx2(self, monkeypatch, version) -> None:
        monkeypatch.setattr(cpu_features, "avx2_present", lambda: False)
        _installed(monkeypatch, version)
        with pytest.raises(SystemExit, match="lacks AVX2"):
            cpu_gate.require_supported_cpu()

    @pytest.mark.parametrize(
        "version", [importlib.metadata.PackageNotFoundError("lancedb"), "not a version"]
    )
    def test_an_unreadable_version_does_not_refuse(self, monkeypatch, version) -> None:
        monkeypatch.setattr(cpu_features, "avx2_present", lambda: False)
        _installed(monkeypatch, version)
        cpu_gate.require_supported_cpu()


# Each entry point of lilbee, run in a fresh interpreter with the CPU probe faked to lack AVX2.
# The cli and tui rows run lilbee's __main__, the module the frozen executable is built from.
_ENTRY_POINTS = {
    "cli": "sys.argv = ['lilbee', '--version']\nrunpy.run_module('lilbee', run_name='__main__')",
    "tui": "sys.argv = ['lilbee']\nrunpy.run_module('lilbee', run_name='__main__')",
    "python_api": "from lilbee import Lilbee",
    "mcp": "import lilbee.mcp_server",
    "acp": "import lilbee.acp_server",
    "http_server": "import lilbee.server.app",
}

# The faked probe records which store modules had loaded when the check asked it, and the
# installed lancedb reads as the stock build, so a compat install does not change the result.
_RUNNER = """\
import importlib.metadata
import runpy
import sys

from lilbee.runtime import cpu_features

_read_version = importlib.metadata.version


def _version(name):
    return "0.40.0" if name == "lancedb" else _read_version(name)


def _no_avx2():
    loaded = sorted(n for n in sys.modules if n.startswith("lilbee.data.store."))
    print("store modules at the check:", loaded)
    return False


importlib.metadata.version = _version
cpu_features.avx2_present = _no_avx2
try:
{entry}
except SystemExit:
    print("vector library loaded:", "lancedb" in sys.modules)
    raise
print("entry point finished")
"""


@pytest.mark.parametrize("entry", sorted(_ENTRY_POINTS))
def test_every_entry_point_stops_before_the_vector_library_loads(entry, tmp_path: Path) -> None:
    body = "\n".join(f"    {line}" for line in _ENTRY_POINTS[entry].splitlines())
    env = {**os.environ, "LILBEE_DATA": str(tmp_path), "LILBEE_NO_SPLASH": "1"}
    done = subprocess.run(
        [sys.executable, "-c", _RUNNER.format(entry=body)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        stdin=subprocess.DEVNULL,
        timeout=120,
        check=False,
    )
    assert "entry point finished" not in done.stdout
    assert "store modules at the check: ['lilbee.data.store.cpu_gate']" in done.stdout
    assert "vector library loaded: False" in done.stdout, done.stderr
    assert cpu_gate.AVX2_MISSING in done.stderr
    assert done.returncode == 1


@pytest.mark.no_mutation_copy
def test_the_executable_bundles_the_version_the_check_reads() -> None:
    script = _BUILD_SCRIPT.read_text(encoding="utf-8")
    _, _, call = script.partition("python -m nuitka \\\n")
    command, entry, _ = call.partition("src/lilbee/__main__.py")
    assert entry, "the Nuitka call no longer ends at the lilbee entry module"
    options = [line.strip() for line in command.splitlines()]
    flag = f"--include-distribution-metadata={cpu_gate._DISTRIBUTION} \\"
    assert flag in options
