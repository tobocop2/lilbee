"""A stop signal during ``lilbee remove`` leaves a finished removal."""

from __future__ import annotations

import signal
import subprocess
import sys
from pathlib import Path

import pytest
from filelock import FileLock

from conftest import clean_env
from lilbee.app.services import _STRAGGLER_BUDGET_S
from lilbee.runtime.lock import LOCK_TIMEOUT
from tests._signals import child_preexec

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal delivery")
_CEILING_S = 90

# One removal through real code. Only the store's delete is a stand-in: it waits
# for the stop inside the write lock and then takes X_HOLD_S seconds.
_ENTRY = """\
import os
import sys
import time

import lilbee.app.ingest as ingest
from lilbee.data.store.core import Store
from lilbee.data.store.types import RemoveResult


def mark(text):
    os.write(1, f"\\n{text}\\n".encode())


def slow_remove(self, names, holds=()):
    with self._write_lock():
        mark("WRITING")
        time.sleep(float(os.environ["X_HOLD_S"]))
        mark("INDEX WRITTEN")
    return RemoveResult(removed=list(names), not_found=[])


real_forget = ingest.forget_roots


def noted_forget(*args):
    roots = real_forget(*args)
    mark("REGISTRY WRITTEN")
    return roots


Store.remove_documents = slow_remove
ingest.forget_roots = noted_forget
sys.argv = ["lilbee", *sys.argv[1:]]
from lilbee.runtime.launcher import main

main()
"""


@posix_only
@pytest.mark.parametrize("hold_s", [1.0, _STRAGGLER_BUDGET_S + 2], ids=["short", "past-budget"])
@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGINT], ids=["term", "int"])
def test_a_stop_during_a_removal_ends_after_the_whole_removal(
    tmp_path: Path, stop: signal.Signals, hold_s: float
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    child = subprocess.Popen(
        [sys.executable, "-u", "-c", _ENTRY, "remove", "note.md", "--data-dir", str(data)],
        env={**clean_env(data), "HF_HUB_OFFLINE": "1", "X_HOLD_S": str(hold_s)},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        preexec_fn=child_preexec(),
    )
    assert child.stdout is not None
    try:
        seen = []
        for line in iter(child.stdout.readline, ""):
            seen.append(line)
            if line.strip() == "WRITING":
                break
        child.send_signal(stop)
        rest, _ = child.communicate(timeout=_CEILING_S)
    finally:
        child.kill()
    output = "".join(seen) + rest
    assert "INDEX WRITTEN" in output, output
    assert "REGISTRY WRITTEN" in output, output
    assert child.returncode == 128 + stop, output


@posix_only
def test_a_stop_ends_a_removal_that_waits_for_another_process(tmp_path: Path) -> None:
    data = tmp_path / "data"
    lancedb = data / "data" / "lancedb"
    lancedb.mkdir(parents=True)
    entry = _ENTRY.replace("Store.remove_documents = slow_remove", "Store.remove_documents = say")
    entry = entry.replace(
        "def noted_forget",
        "def say(self, names, holds=()):\n    mark('ASKING')\n"
        "    with self._write_lock():\n        mark('INDEX WRITTEN')\n\n\ndef noted_forget",
    )
    entry = entry.replace("ingest.forget_roots = noted_forget", "")
    entry = entry.replace(
        "sys.argv = ",
        "real_change = ingest.whole_change\n\n\ndef asking(*args):\n    mark('ASKING')\n"
        "    return real_change(*args)\n\n\ningest.whole_change = asking\nsys.argv = ",
    )
    with FileLock(lancedb / ".lock"):
        child = subprocess.Popen(
            [sys.executable, "-u", "-c", entry, "remove", "note.md", "--data-dir", str(data)],
            env={**clean_env(data), "HF_HUB_OFFLINE": "1"},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            preexec_fn=child_preexec(),
        )
        assert child.stdout is not None
        try:
            for line in iter(child.stdout.readline, ""):
                if line.strip() == "ASKING":
                    break
            child.send_signal(signal.SIGTERM)
            rest, _ = child.communicate(timeout=LOCK_TIMEOUT / 2)
        finally:
            child.kill()
    assert "INDEX WRITTEN" not in rest, rest
    assert "Traceback" not in rest, rest
    assert child.returncode == 128 + signal.SIGTERM, rest
