"""The conformance tools end a server that ignores SIGTERM, with a real child process."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests._recorded_waits import recording_limits
from tests.conformance import record_cpu_compare, record_hw
from tests.conformance import stop_procs as stop_procs_mod
from tests.conformance.stop_procs import stop_all

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM is a POSIX signal")

_TRAPS_SIGTERM = (
    "import signal, time\n"
    "signal.signal(signal.SIGTERM, lambda *_a: None)\n"
    "print('ready', flush=True)\n"
    "time.sleep(900)\n"
)
_HONOURS_SIGTERM = "import time\nprint('ready', flush=True)\ntime.sleep(900)\n"
_GRACE_S = 1.0


def _spawn(program: str) -> subprocess.Popen[bytes]:
    proc = subprocess.Popen([sys.executable, "-c", program], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    assert proc.stdout.readline() == b"ready\n"
    return proc


def test_a_server_that_traps_sigterm_is_killed_after_the_grace() -> None:
    proc = _spawn(_TRAPS_SIGTERM)
    begin = time.monotonic()
    killed = stop_all([proc], _GRACE_S)
    elapsed = time.monotonic() - begin
    assert killed == [proc.pid]
    assert proc.poll() is not None
    assert _GRACE_S <= elapsed < _GRACE_S + 10


def test_a_server_that_honours_sigterm_is_not_killed() -> None:
    proc = _spawn(_HONOURS_SIGTERM)
    assert stop_all([proc], 30.0) == []
    assert proc.poll() is not None


def test_the_grace_is_shared_by_all_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    procs = [_spawn(_TRAPS_SIGTERM) for _ in range(3)]
    limits: list[float] = []
    clock = SimpleNamespace(monotonic=time.monotonic, sleep=recording_limits(time.sleep, limits))
    monkeypatch.setattr(stop_procs_mod, "time", clock)
    for proc in procs:
        monkeypatch.setattr(proc, "wait", recording_limits(proc.wait, limits))
    killed = stop_all(procs, _GRACE_S)
    assert sorted(killed) == sorted(proc.pid for proc in procs)
    assert len(limits) == len(procs)
    assert sum(limits) < 2 * _GRACE_S  # one grace each would add up to three


def test_the_cpu_compare_recorder_leaves_no_server_that_ignores_sigterm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(record_cpu_compare, "STOP_GRACE_S", _GRACE_S)
    proc = _spawn(_TRAPS_SIGTERM)
    log = (tmp_path / "server.log").open("wb")
    servers = record_cpu_compare._Servers(tmp_path, [proc], [log])
    servers.stop()
    assert proc.poll() is not None
    assert log.closed


def test_the_hardware_recorder_leaves_no_server_that_ignores_sigterm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(record_hw, "STOP_GRACE_S", _GRACE_S)
    proc = _spawn(_TRAPS_SIGTERM)
    record_hw._stop([SimpleNamespace(proc=proc)])  # type: ignore[list-item]
    assert proc.poll() is not None
