"""Check that the shards of one test run together ran each collected test one time.

Usage: check_shards.py [--os <runner>] <shard count> <shard folder>...

A shard folder holds coverage.dat and, for each pytest session, collected*.txt (every
test id before the split) and report*.jsonl (the pytest-reportlog of the tests that ran).
With --os, each shard folder must hold both files for every session of that runner.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

# The pytest sessions of one shard, as the Makefile recipe of each runner names them.
SESSIONS = {
    "ubuntu-latest": ("all",),
    "windows-latest": ("all",),
    "macos-latest": ("tui", "rest"),
}
SESSION_FILES = (
    ("list of tests", "collected", "txt"),
    ("test report", "report", "jsonl"),
)


def collected_ids(folder: Path) -> set[str]:
    """Every id the sessions of *folder* collected."""
    return {
        line
        for listing in folder.glob("collected*.txt")
        for line in listing.read_text(encoding="utf-8").splitlines()
        if line
    }


def ran_ids(folder: Path) -> list[str]:
    """The id of each test that *folder*'s sessions started, once for each start."""
    ran: list[str] = []
    for report in folder.glob("report*.jsonl"):
        for line in report.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            # A skipped test has a setup report too.
            if entry.get("$report_type") == "TestReport" and entry.get("when") == "setup":
                ran.append(entry["nodeid"])
    return ran


def missing_files(folder: Path, sessions: tuple[str, ...]) -> list[str]:
    """The shard data that *folder* does not hold."""
    missing = [
        kind for kind, stem, suffix in SESSION_FILES if not any(folder.glob(f"{stem}*.{suffix}"))
    ]
    missing += [
        f"{kind} of session {session}"
        for session in sessions
        for kind, stem, suffix in SESSION_FILES
        if not (folder / f"{stem}-{session}.{suffix}").is_file()
    ]
    data = folder / "coverage.dat"
    if not data.is_file() or data.stat().st_size == 0:
        missing.append("coverage data")
    return missing


def run_problems(collected: set[str], counts: Counter[str]) -> list[str]:
    """What differs between the tests collected and the tests that ran."""
    findings = (
        ("run by no shard", collected - counts.keys()),
        ("run more than once", {node for node, count in counts.items() if count > 1}),
        ("run but not collected", counts.keys() - collected),
    )
    return [
        f"{len(nodes)} tests {label}, first: {min(nodes)}" for label, nodes in findings if nodes
    ]


def check(expected: int, folders: list[Path], sessions: tuple[str, ...]) -> tuple[list[str], int]:
    """The problems of the shard *folders*, and the number of tests they collected."""
    problems = []
    if len(folders) != expected:
        problems.append(f"{len(folders)} shard folders, expected {expected}")
    collected: set[str] | None = None
    counts: Counter[str] = Counter()
    for folder in folders:
        missing = missing_files(folder, sessions)
        if missing:
            problems.append(f"{folder.name}: no {', no '.join(missing)}")
            continue
        this = collected_ids(folder)
        if collected is not None and this != collected:
            problems.append(f"{folder.name}: collected a different list of tests")
        collected = this if collected is None else collected
        counts.update(ran_ids(folder))
    if not collected:
        return [*problems, "no collected tests"], 0
    return problems + run_problems(collected, counts), len(collected)


def main(argv: list[str]) -> int:
    """Print each problem; return 1 if there is one, else 0."""
    sessions: tuple[str, ...] = ()
    if len(argv) > 1 and argv[0] == "--os" and argv[1] in SESSIONS:
        sessions = SESSIONS[argv[1]]
        argv = argv[2:]
    if len(argv) < 1 or not argv[0].isdigit():
        print(__doc__, file=sys.stderr)
        return 2
    expected = int(argv[0])
    problems, total = check(expected, [Path(arg) for arg in argv[1:]], sessions)
    for problem in problems:
        print(f"check-shards: {problem}")
    if problems:
        return 1
    print(f"check-shards: {total} tests, each run once by {expected} shards")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
