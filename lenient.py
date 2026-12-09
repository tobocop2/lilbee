"""Run every step of the cli-options scenarios, keep going after a failed step, and print each failure.

Run from the root of the lilbee tree: `.venv/bin/python lenient.py <out folder> <glob>`.
"""

import sys
from fnmatch import fnmatchcase
from pathlib import Path

sys.path.insert(0, ".")

from tests.e2e.driver import Install, Run, this_host  # noqa: E402
from tests.e2e.engine_matrix import HOSTS, HostKind  # noqa: E402
from tests.e2e.scenarios import CORPUS_DIR, FIXTURE_DIR, StepKind, load_scenarios  # noqa: E402


def steps_of(run, steps):
    for index, step in enumerate(steps, start=1):
        try:
            if step.kind is StepKind.CLI:
                run.cli_step(index, step)
            elif step.kind is StepKind.TUI:
                run.tui_step(index, step)
            elif step.kind is StepKind.SERVE:
                run.serve_step(index, step)
            else:
                run.http_step(index, step)
        except Exception as exc:  # noqa: BLE001
            text = str(exc).splitlines()[0][:230] if str(exc) else repr(exc)
            print(f"LENIENT {run.scenario.id} step {index} {' '.join(step.argv)[:80]!r}: {text}")
            for name in ("stdout", "stderr"):
                f = run.evidence / f"{index}.{name}"
                if f.is_file():
                    body = f.read_text(encoding="utf-8", errors="replace").strip().replace("\n", " | ")
                    print(f"    {name}: {body[:330]}")
            screen = run.evidence / f"{index}.screen.txt"
            if screen.is_file():
                print(f"    screen: {screen.read_text(errors='replace').strip().replace(chr(10), ' | ')[:330]}")


def main():
    out = Path(sys.argv[1])
    wanted = sys.argv[2]
    install = Install.source()
    for scenario in load_scenarios():
        if not fnmatchcase(scenario.id, wanted):
            continue
        if scenario.host is not None:
            spec = HOSTS[HostKind(scenario.host)]
            if this_host() != (spec.os, spec.arch):
                continue
        folder = out / scenario.id.replace(":", "_")
        run = Run(scenario, install, folder, scenario.setup, fixtures=FIXTURE_DIR, corpus=CORPUS_DIR)
        print(f"SCENARIO {scenario.id}", flush=True)
        try:
            steps_of(run, scenario.steps)
        finally:
            run.close()


main()
