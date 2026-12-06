"""Send a real Windows console Ctrl+C to a lilbee command with a held step.

The command is the real entry point with the work inside it replaced by the
step of tests/test_cli_second_ctrl_c.py: a "polling" step stops when the cancel
is set, a "stuck" step never polls. The harness sends the event, then times the
exit. It prints one RESULT line per run and a table at the end.

Modes, by the way the event reaches the child:

- console: the child owns a new console and the helper attaches to it and sends
  CTRL_C_EVENT. This is a Ctrl+C key press. The fix must handle this one.
- group-ctrl-c: the child starts with CREATE_NEW_PROCESS_GROUP and the harness
  sends CTRL_C_EVENT to the group. Windows documents that this flag turns
  Ctrl+C off for the group, so the event is expected to be lost.
- group-break: as group-ctrl-c, with CTRL_BREAK_EVENT, which Python reports as
  SIGBREAK and the fix does not handle.

The console mode starts with a positive control: a plain Python child that gets
the same event through the same path and must end by KeyboardInterrupt. If it
does not, the console path is broken and the run is a HARNESS-BUG (exit 2), so
a hang of a real cell proves nothing. A real cell passes when it exits 130
within five seconds of an event, and a polling cell does so after one event.
Any other real cell fails the run (exit 1). With --stub the cells are a negative
control: the run fails (exit 2) if one of them prints CANCEL SET, the marker of
the lilbee handler. The exit status cannot judge it: Python's default handler
also ends a stubbed cell with 130. With --informational
the exit status is always 0.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import tests._suite_data_root  # noqa: F401  # the tests package needs it before lilbee loads
from tests.test_cli_second_ctrl_c import _ENTRY, _argv  # noqa: E402

_HERE = Path(__file__).resolve().parent
_EVENT_WAIT_S = 5.0
_READY_WAIT_S = 180.0
_INTERRUPTED = 130
_STUB = (
    "import signal as _s\n"
    "_real_signal = _s.signal\n"
    "_s.signal = lambda n, h: _s.getsignal(n) if n == _s.SIGINT else _real_signal(n, h)\n"
)
_CTRL_BREAK_EVENT = 1
_CONTROL = "control"
_CONTROL_RESET = "control-reset"
_CONTROLS = (_CONTROL, _CONTROL_RESET)
_EXIT_FINDING = 1
_EXIT_HARNESS_BUG = 2
_DIAG_PREFIX = (
    f"import sys\nsys.path.insert(0, {str(_HERE)!r})\nimport console_diag\nconsole_diag.install()\n"
)


@dataclass
class Outcome:
    mode: str
    command: str
    hold: str
    stub: bool
    run: int
    events: int
    status: str
    from_last_s: float
    from_first_s: float
    cancel_set: bool = False


def _kernel32() -> ctypes.WinDLL:
    return ctypes.WinDLL("kernel32", use_last_error=True)


def _send(mode: str, pid: int) -> None:
    if mode == "console":
        done = subprocess.run(
            [sys.executable, str(_HERE / "send_ctrl_c.py"), str(pid)],
            creationflags=subprocess.DETACHED_PROCESS,
            capture_output=True,
            text=True,
            timeout=30,
        )
        print(f"  helper rc={done.returncode} {done.stdout.strip()}", flush=True)
        if done.returncode != 0:
            raise RuntimeError(f"the helper failed: {done.stdout}")
        return
    event = _CTRL_BREAK_EVENT if mode == "group-break" else 0
    if not _kernel32().GenerateConsoleCtrlEvent(event, pid):
        raise RuntimeError(f"GenerateConsoleCtrlEvent failed: {ctypes.get_last_error()}")


def _wait_for(path: Path, marker: str, process: subprocess.Popen[bytes], limit: float) -> bool:
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if marker in path.read_text(encoding="utf-8", errors="replace"):
            return True
        if process.poll() is not None:
            return False
        time.sleep(0.05)
    return False


def _wait_exit(process: subprocess.Popen[bytes], limit: float) -> bool:
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return True
        time.sleep(0.02)
    return False


def _one_run(mode: str, command: str, hold: str, stub: bool, number: int) -> Outcome:
    work = Path(tempfile.mkdtemp(prefix="ctrlc-"))
    data = work / "data"
    data.mkdir()
    (data / "wiki").mkdir()
    entry = work / "entry.py"
    entry.write_text((_STUB if stub else "") + _DIAG_PREFIX + _ENTRY, encoding="utf-8")
    argv = _argv(command, data) if command not in _CONTROLS else []
    if command == _CONTROL_RESET:
        argv = ["reset"]
    script = _HERE / "control_child.py" if command in _CONTROLS else entry
    out = work / "out.txt"
    out.write_text("", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("LILBEE_")}
    env.update(
        LILBEE_DATA=str(data),
        LILBEE_SKIP_MODEL_TASK_VALIDATION="1",
        HF_HUB_OFFLINE="1",
        LILBEE_WIKI="1",
        X_HOLD=hold,
        PYTHONUNBUFFERED="1",
    )
    flags = (
        subprocess.CREATE_NEW_CONSOLE if mode == "console" else subprocess.CREATE_NEW_PROCESS_GROUP
    )
    with out.open("wb") as sink:
        process = subprocess.Popen(
            [sys.executable, "-u", str(script), *argv],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=sink,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )
    events = 0
    first_at = last_at = 0.0
    status = "HUNG"
    try:
        if not _wait_for(out, "READY", process, _READY_WAIT_S):
            raise RuntimeError(f"no READY ({process.poll()}):\n{out.read_text(errors='replace')}")
        for events in (1, 2):
            last_at = time.monotonic()
            first_at = first_at or last_at
            _send(mode, process.pid)
            if _wait_exit(process, _EVENT_WAIT_S):
                status = str(process.returncode)
                break
            print(f"  alive {_EVENT_WAIT_S:.0f}s after event {events}", flush=True)
        ended = time.monotonic()
    finally:
        if process.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
            process.wait()
    text = out.read_text(errors="replace")
    print("  output:", " | ".join(text.split()), flush=True)
    return Outcome(
        mode,
        command,
        hold,
        stub,
        number,
        events,
        status,
        ended - last_at,
        ended - first_at,
        cancel_set="CANCEL SET" in text,
    )


def _cell_ok(row: Outcome) -> bool:
    """A cell is right when it exits 130 within the wait, after one event if it polls."""
    in_time = row.status == str(_INTERRUPTED) and row.from_last_s <= _EVENT_WAIT_S + 0.5
    return in_time and (row.hold != "polling" or row.events == 1)


def _verdict(rows: list[Outcome], stub: bool) -> int:
    """Return 0, _EXIT_FINDING (a real cell failed) or _EXIT_HARNESS_BUG (a control failed)."""
    controls = [r for r in rows if r.command in _CONTROLS]
    cells = [r for r in rows if r.command not in _CONTROLS]
    broken = sorted({r.command for r in controls if not _cell_ok(r)})
    if broken:
        print(f"HARNESS-BUG: {broken} did not end by KeyboardInterrupt", flush=True)
        return _EXIT_HARNESS_BUG
    if stub:
        # Python's default handler also ends the child with 130, so the exit status
        # cannot tell a stubbed cell from a real one; the lilbee handler's marker can.
        shown = [r for r in cells if r.cancel_set]
        if not cells or shown:
            print(
                f"HARNESS-BUG: {len(shown)} of {len(cells)} stubbed cell(s) set the cancel",
                flush=True,
            )
            return _EXIT_HARNESS_BUG
        print(f"CONTROL OK: 0 of {len(cells)} stubbed cells set the cancel", flush=True)
        return 0
    failed = [r for r in cells if not _cell_ok(r)]
    for r in failed:
        print(f"FINDING {r.command} {r.hold} run {r.run}: {r.status}", flush=True)
    if failed:
        print(f"FINDING: {len(failed)} of {len(cells)} cells did not show 130", flush=True)
        return _EXIT_FINDING
    print(f"PROVEN: {len(cells)} of {len(cells)} cells showed 130 within the wait", flush=True)
    return 0


def _lilbee_commit() -> str:
    """Name the last commit that changed src: the lilbee code the rows measure."""
    last = subprocess.run(
        ["git", "log", "-1", "--format=%H %s", "--", "src"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, encoding="utf-8"
    )
    return f"head={head.stdout.strip()} last_src_commit={last.stdout.strip()}"


def _table(rows: list[Outcome]) -> str:
    head = (
        "| mode | stub | command | hold | run | events | status | s from last | s from first |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    body = "".join(
        f"| {r.mode} | {r.stub} | {r.command} | {r.hold} | {r.run} | {r.events} | {r.status} "
        f"| {r.from_last_s:.2f} | {r.from_first_s:.2f} |\n"
        for r in rows
    )
    return head + body


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="console")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--commands", default="sync,add,analyze")
    ap.add_argument("--holds", default="polling,stuck")
    ap.add_argument("--informational", action="store_true")
    args = ap.parse_args()
    print(f"LILBEE UNDER TEST {_lilbee_commit()}", flush=True)
    print(f"harness SIGINT disposition {signal.getsignal(signal.SIGINT)!r}", flush=True)
    # A child inherits "ignore Ctrl+C" from an ancestor that set it; the runner may have.
    _kernel32().SetConsoleCtrlHandler(None, False)
    rows: list[Outcome] = []
    commands = args.commands.split(",")
    if args.mode == "console" and not args.stub:
        commands = [*_CONTROLS, *commands]
    for command in commands:
        holds = ["polling"] if command in _CONTROLS else args.holds.split(",")
        for hold in holds:
            for number in range(1, args.runs + 1):
                print(f"RUN {args.mode} stub={args.stub} {command} {hold} #{number}", flush=True)
                row = _one_run(args.mode, command, hold, args.stub, number)
                rows.append(row)
                print(
                    f"RESULT mode={row.mode} stub={row.stub} command={row.command} "
                    f"hold={row.hold} run={row.run} events={row.events} status={row.status} "
                    f"seconds_from_last={row.from_last_s:.2f} "
                    f"seconds_from_first={row.from_first_s:.2f}",
                    flush=True,
                )
    table = _table(rows)
    print(table, flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(table + "\n")
    code = _verdict(rows, args.stub)
    return 0 if args.informational else code


if __name__ == "__main__":
    sys.exit(main())
