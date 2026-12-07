"""Ctrl+C in sync, add, rebuild, crawl, analyze, export and wiki, sent to the real entry point."""

from __future__ import annotations

import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from lilbee.app.services import _FORCE_QUIT_NOTE
from tests._signals import child_preexec
from tests.conftest import clean_env

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal delivery")

# The shell's status for a command that Ctrl+C stops; analyze ends with it too.
_INTERRUPTED = 128 + signal.SIGINT
# A kill at this ceiling ends a child that ignores the presses; its status is then -9.
# It is below pytest's own 60 s, which ends the test worker and reports no status.
_FAILURE_CEILING_S = 45.0

# The real entry point, with the work inside the command replaced by a step that
# opens the store, then waits. A "stuck" step never reaches a poll point, as a
# converter or a fetch caught in a native call does; a "pool" step is stuck on a
# thread of the ingest pool, and a "to_thread" step on a thread of the loop's own
# pool. A "polling" step checks the cancel as the real sync does between files,
# and stops when it is set.
_ENTRY = """\
import asyncio
import ctypes
import os
import sys
import threading
import time

import lilbee.app.analyze as analyze
import lilbee.app.dataset as dataset
import lilbee.crawler as crawler
import lilbee.data.ingest as ingest
from lilbee.app.ingest import AddRollback
from lilbee.app.services import get_services
from lilbee.data.offload import to_ingest_thread
from lilbee.data.store.core import Store
from lilbee.runtime.cancellation import SignalFlag, TaskCancelledError
from lilbee.wiki.lint import LintReport
from lilbee.wiki.prune import PruneReport
from lilbee.wiki.stats import BuildStats


def mark(text):
    os.write(1, f"\\n{text}\\n".encode())


real_set = SignalFlag.set


def noted_set(self):
    real_set(self)
    mark("CANCEL SET")


SignalFlag.set = noted_set
real_close = Store.close


def noted_close(self):
    real_close(self)
    mark("STORE CLOSED")


Store.close = noted_close
real_forget = AddRollback.forget_unfinished


def noted_forget(self):
    real_forget(self)
    mark("ROLLBACK RAN")


AddRollback.forget_unfinished = noted_forget
never = threading.Event()


def stuck():
    mark("READY")
    never.wait()


async def held(cancel):
    get_services().store
    hold = os.environ["X_HOLD"]
    if hold == "stuck":
        stuck()
    elif hold == "pool":
        await to_ingest_thread(stuck)
    elif hold == "to_thread":
        await asyncio.to_thread(stuck)
    mark("READY")
    while not cancel.is_set():
        await asyncio.sleep(0.01)


async def fake_sync(**kwargs):
    await held(kwargs["cancel"])
    raise asyncio.CancelledError


async def fake_crawl(url, **kwargs):
    await held(kwargs["cancel"])
    return []


async def fake_analysis(*args, **kwargs):
    await held(kwargs["cancel"])
    # The real analysis stops on the cancel by raising; returning no report would crash the command.
    raise TaskCancelledError


def native_stuck():
    # A lock the thread takes twice: no signal wakes a thread that waits on it, as
    # none wakes a read inside the vector store's native code.
    libc = ctypes.CDLL(None)
    mutex = ctypes.create_string_buffer(256)
    libc.pthread_mutex_init(mutex, None)
    libc.pthread_mutex_lock(mutex)
    mark("READY")
    libc.pthread_mutex_lock(mutex)


def held_blocking(cancel):
    # The commands whose library call is a plain function, not a coroutine.
    get_services().store
    if os.environ["X_HOLD"] == "native":
        native_stuck()
    mark("READY")
    while not cancel.is_set():
        time.sleep(0.01)


def fake_build(config, on_progress, cancel):
    held_blocking(cancel)
    return {"paths": [], "entities": 0, "count": 0, "stats": BuildStats().as_dict()}


def fake_synthesize(config, on_progress, cancel):
    held_blocking(cancel)
    return {"paths": [], "count": 0, "stats": BuildStats().as_dict()}


def fake_prune(store, cancel):
    held_blocking(cancel)
    return PruneReport()


def fake_lint(store, cancel, record_log=True):
    held_blocking(cancel)
    return LintReport()


def write_then_stick(output, cancel):
    # The real writer: it opens its temporary file, takes one batch, then the scan
    # sticks in a native call.
    import pyarrow as pa
    from lilbee.data.export import DatasetFormat, write_dataset

    first = pa.record_batch([pa.array(["a.md"])], names=["source"])

    def batches():
        yield first
        native_stuck()

    reader = pa.RecordBatchReader.from_batches(first.schema, batches())
    write_dataset(reader, output, DatasetFormat.PARQUET, cancel)


def fake_export(output, fmt, source, cancel):
    if os.environ["X_HOLD"] == "write":
        write_then_stick(output, cancel)
    held_blocking(cancel)
    raise TaskCancelledError


ingest.sync = fake_sync
import lilbee.wiki as wiki
import lilbee.wiki.lint as wiki_lint
import lilbee.wiki.prune as wiki_prune

wiki.run_full_build = fake_build
wiki.run_full_synthesize = fake_synthesize
wiki_prune.prune_wiki = fake_prune
wiki_lint.lint_all = fake_lint
dataset.export_to_path = fake_export
analyze.run_analysis = fake_analysis
crawler.crawler_available = lambda: True
crawler.crawl_and_save = fake_crawl
sys.argv = ["lilbee", *sys.argv[1:]]
from lilbee.runtime.launcher import main

main()
"""


def _argv(command: str, data: Path) -> list[str]:
    """The command line of *command*: the add takes a file, the crawl a URL."""
    if command == "add":
        doc = data.parent / "note.md"
        doc.write_text("# Note\n", encoding="utf-8")
        return ["add", str(doc), "--data-dir", str(data)]
    if command == "crawl":
        return ["add", "https://example.com/", "--crawl", "--data-dir", str(data)]
    if command == "export":
        return ["export", str(data.parent / "pages.parquet"), "--data-dir", str(data)]
    return [*command.split(), "--data-dir", str(data)]


class _Command:
    """One run of a lilbee command in a fresh interpreter, its output read line by line."""

    def __init__(self, tmp_path: Path, command: str, hold: str) -> None:
        data = tmp_path / "data"
        data.mkdir()
        (data / "wiki").mkdir()
        self.lines: list[str] = []
        self.process = subprocess.Popen(
            [sys.executable, "-u", "-c", _ENTRY, *_argv(command, data)],
            env={**clean_env(data), "HF_HUB_OFFLINE": "1", "LILBEE_WIKI": "1", "X_HOLD": hold},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            preexec_fn=child_preexec(),
        )
        # The kill turns a blocked read of the output into an EOF.
        self.ceiling = threading.Timer(_FAILURE_CEILING_S, self.process.kill)
        self.ceiling.daemon = True
        self.ceiling.start()

    @property
    def output(self) -> str:
        return "".join(self.lines)

    def read_until(self, marker: str) -> None:
        assert self.process.stdout is not None
        for line in iter(self.process.stdout.readline, ""):
            self.lines.append(line)
            if line.strip() == marker:
                return
        raise AssertionError(f"the command ended before {marker}:\n{self.output}")

    def press_ctrl_c(self) -> None:
        """Send one Ctrl+C and wait until the command's handler has set the cancel."""
        self.process.send_signal(signal.SIGINT)
        self.read_until("CANCEL SET")

    def status(self) -> int:
        """Read the rest of the output, then return the exit status."""
        assert self.process.stdout is not None
        self.lines.extend(iter(self.process.stdout.readline, ""))
        status = self.process.wait()
        self.ceiling.cancel()
        return status

    def end(self) -> None:
        self.ceiling.cancel()
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        if self.process.stdout is not None:
            self.process.stdout.close()


_COMMANDS = ["sync", "add", "rebuild", "crawl"]


def _status_after_two_presses(run: _Command) -> int:
    """Press Ctrl+C twice on a step that polls nothing, and return the exit status."""
    try:
        run.read_until("READY")
        run.press_ctrl_c()
        assert run.process.poll() is None, run.output
        run.process.send_signal(signal.SIGINT)
        return run.status()
    finally:
        run.end()


@posix_only
@pytest.mark.parametrize("hold", ["stuck", "pool", "to_thread"])
@pytest.mark.parametrize("command", _COMMANDS)
def test_a_second_ctrl_c_ends_a_command_stuck_between_poll_points(
    tmp_path: Path, command: str, hold: str
) -> None:
    run = _Command(tmp_path, command, hold)
    status = _status_after_two_presses(run)
    assert status == _INTERRUPTED, run.output
    rollback = run.output.find("ROLLBACK RAN")
    message = run.output.lower().find("cancelled")
    note = run.output.find(_FORCE_QUIT_NOTE)
    assert -1 < rollback < message < note, run.output


@posix_only
def test_a_second_ctrl_c_ends_an_analyze_stuck_on_a_pool_thread(tmp_path: Path) -> None:
    run = _Command(tmp_path, "analyze", "to_thread")
    status = _status_after_two_presses(run)
    assert status == _INTERRUPTED, run.output
    assert _FORCE_QUIT_NOTE in run.output, run.output


@posix_only
@pytest.mark.parametrize("command", _COMMANDS)
def test_the_first_ctrl_c_stops_at_the_poll_point_and_closes_the_store(
    tmp_path: Path, command: str
) -> None:
    run = _Command(tmp_path, command, "polling")
    try:
        run.read_until("READY")
        run.press_ctrl_c()
        status = run.status()
    finally:
        run.end()
    assert status == _INTERRUPTED, run.output
    assert "cancelled" in run.output.lower(), run.output
    assert any(line.strip() == "STORE CLOSED" for line in run.lines), run.output


@posix_only
def test_the_first_ctrl_c_stops_an_analyze_at_its_poll_point_with_status_130(
    tmp_path: Path,
) -> None:
    run = _Command(tmp_path, "analyze", "polling")
    try:
        run.read_until("READY")
        run.press_ctrl_c()
        status = run.status()
    finally:
        run.end()
    assert status == _INTERRUPTED, run.output
    assert "cancelled" in run.output.lower(), run.output
    assert any(line.strip() == "STORE CLOSED" for line in run.lines), run.output


# Commands whose library call is a plain function: the command binds it to a run, so a
# second Ctrl+C reaches the main thread while a native call holds the work.
_BLOCKING_COMMANDS = [
    "wiki build",
    "wiki synthesize",
    "wiki prune",
    "wiki status",
    "wiki lint",
    "export",
]


@posix_only
@pytest.mark.parametrize("command", _BLOCKING_COMMANDS)
def test_a_second_ctrl_c_ends_a_command_stuck_in_a_native_call(
    tmp_path: Path, command: str
) -> None:
    run = _Command(tmp_path, command, "native")
    status = _status_after_two_presses(run)
    assert status == _INTERRUPTED, run.output
    assert _FORCE_QUIT_NOTE in run.output, run.output


@posix_only
@pytest.mark.parametrize("command", _BLOCKING_COMMANDS)
def test_the_first_ctrl_c_stops_a_command_at_its_poll_point(tmp_path: Path, command: str) -> None:
    run = _Command(tmp_path, command, "polling")
    try:
        run.read_until("READY")
        run.press_ctrl_c()
        status = run.status()
    finally:
        run.end()
    # An export ends cancelled and exits 130; a wiki command reports what it finished and exits 0.
    assert status == (_INTERRUPTED if command == "export" else 0), run.output
    assert any(line.strip() == "STORE CLOSED" for line in run.lines), run.output


@posix_only
def test_a_second_ctrl_c_during_an_export_write_leaves_no_temporary_file(tmp_path: Path) -> None:
    run = _Command(tmp_path, "export", "write")
    try:
        run.read_until("READY")
        # Control: the writer's temporary file is there while the export is stuck.
        assert len(list(tmp_path.glob(".pages.parquet.*.tmp"))) == 1, run.output
        run.press_ctrl_c()
        run.process.send_signal(signal.SIGINT)
        status = run.status()
    finally:
        run.end()
    assert status == _INTERRUPTED, run.output
    assert sorted(path.name for path in tmp_path.iterdir()) == ["data"], run.output
