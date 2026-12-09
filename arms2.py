"""Red arms for the round 2 rule changes: break the rule, run the test that pins it, restore the file.

Run from the root of the lilbee tree: `.venv/bin/python arms2.py`. Each arm prints RED when the
named tests fail with the break in place and GREEN-RESTORED when they pass again without it.
"""

import subprocess
import sys
from pathlib import Path

FILE = Path("tests/e2e/scenarios.py")
PYT = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--no-cov", "-q"]

ARMS = [
    (
        "F2 flag found by text, not by Typer",
        "    return flag in given_options(argv).get(owner, frozenset())",
        "    return any(a == flag or a.startswith(f'{flag}=') for a in argv)",
        "tests/e2e/test_scenarios.py",
        "root_flag or not_driven or positional_argument or the_options_are_read or flag_of_the_command",
    ),
    (
        "F3 any step may read a terminal cover",
        "None if any(_reads_effect(s) for s in typing) else",
        "None if any(_reads_effect(s) for s in steps) else",
        "tests/e2e/test_scenarios.py",
        "only_in_the_step_that_sends_the_key",
    ),
    (
        "F4 role checks are not an effect",
        "            or step.role_checks\n",
        "",
        "tests/e2e/test_scenarios.py",
        "role_check_reads",
    ),
    (
        "F4 a watch is not an effect",
        "            or step.watch\n",
        "",
        "tests/e2e/test_scenarios.py",
        "watch_reads",
    ),
    (
        "F4 exited is not an effect",
        "return bool(step.screen_contains or step.exited)",
        "return bool(step.screen_contains)",
        "tests/e2e/test_scenarios.py",
        "must_exit_reads",
    ),
    (
        "F5 the tmux key names are empty",
        "    return TMUX_KEY_NAMES.get(key, key)",
        "    return key",
        "tests/e2e/test_scenarios.py",
        "name_that_tmux_gives",
    ),
]


def run(tests: str, expr: str) -> int:
    done = subprocess.run([*PYT, tests, "-k", expr], capture_output=True, text=True, check=False)
    tail = [x for x in done.stdout.splitlines() if " passed" in x or " failed" in x]
    print("   ", tail[-1] if tail else done.stdout[-200:])
    return done.returncode


def main() -> None:
    original = FILE.read_text(encoding="utf-8")
    for name, old, new, tests, expr in ARMS:
        if old not in original:
            print(f"ARM-SKIP {name}: the text to break is not in the file")
            continue
        FILE.write_text(original.replace(old, new, 1), encoding="utf-8")
        try:
            broken = run(tests, expr)
        finally:
            FILE.write_text(original, encoding="utf-8")
        fixed = run(tests, expr)
        state = "RED" if broken != 0 else "NOT-RED"
        print(f"ARM {state} then {'GREEN-RESTORED' if fixed == 0 else 'STILL-RED'}: {name}")


main()
