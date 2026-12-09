"""Run one drop-the-flag mutant of a scenario and print one MUTANT line.

Run from the root of the lilbee tree:
`.venv/bin/python -I mut_one.py <mutants.json> <n> <out folder> <first port> <full|step>`.
A mutant is KILLED when the step that lost its flag fails, LATER when only a later step fails,
and SURVIVED when every step still passes.
"""

import copy
import json
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, ".")

import tests.e2e.scenarios as sc  # noqa: E402
from tests.e2e.driver import Install, Run  # noqa: E402
from tests.e2e.scenarios import CORPUS_DIR, FIXTURE_DIR, StepKind  # noqa: E402

def _root_value_flags():
    import typer.main

    from lilbee.cli import app

    root = typer.main.get_command(app)
    return {o for p in root.params if not p.is_flag for o in p.opts}


ROOT_VALUE = _root_value_flags()


def command_start(argv):
    i = 0
    while i < len(argv) and argv[i].startswith("-"):
        i += 2 if argv[i] in ROOT_VALUE else 1
    return i


def drop(argv, owner, flag, with_value):
    """The argv without the flag of the owner command, and its value when it takes one."""
    s = command_start(argv)
    lo, hi = (0, s) if owner == "lilbee" else (s + len(owner.split()), len(argv))
    for i in range(lo, hi):
        if argv[i] == flag:
            return argv[:i] + argv[i + (2 if with_value else 1) :]
        if argv[i].startswith(flag + "="):
            return argv[:i] + argv[i + 1 :]
    raise SystemExit(f"the flag {flag} is not in {argv}")


def main():
    mutants = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    n = int(sys.argv[2])
    out = Path(sys.argv[3])
    port_base = int(sys.argv[4])
    mode = sys.argv[5]
    m = mutants[n]
    table = tomllib.loads(Path(m["file"]).read_text(encoding="utf-8"))
    raw = copy.deepcopy(next(s for s in table["scenario"] if s["id"] == m["scenario"]))
    if m["flag"] is not None:
        step = raw["steps"][m["step"]]
        for d in m["drops"]:
            if m["kind"] == "serve":
                full = drop(["serve", *step.get("args", [])], d["owner"], d["flag"], d["value"])
                step["args"] = full[1:]
            else:
                step[m["key"]] = drop(list(step["argv"]), d["owner"], d["flag"], d["value"])
    text = json.dumps(raw)
    ports = sorted({s["port"] for s in raw["steps"] if s["kind"] == "serve"})
    for k, port in enumerate(ports):
        text = text.replace(str(port), str(port_base + k))
    raw = json.loads(text)
    sc._drive_problem = lambda cover, steps: None
    scenario = sc.parse_scenario(raw, Path(m["file"]))
    run = Run(
        scenario, Install.source(), out / f"m{n}", scenario.setup, fixtures=FIXTURE_DIR, corpus=CORPUS_DIR
    )
    at = None
    later = []
    pre = []
    try:
        for index, step in enumerate(scenario.steps, start=1):
            pos = index - 1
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
                note = (str(exc).splitlines() or [repr(exc)])[0][:160]
                if m["flag"] is None or pos < m["step"]:
                    pre.append(f"{pos}:{note}")
                elif pos == m["step"]:
                    at = note
                else:
                    later.append(f"{pos}:{note}")
            if mode == "step" and pos >= m["step"]:
                break
    finally:
        run.close()
    if pre:
        verdict = "PREFAIL"
    elif at is not None:
        verdict = "KILLED"
    elif later:
        verdict = "LATER"
    else:
        verdict = "SURVIVED"
    detail = at or (later[0] if later else (pre[0] if pre else ""))
    print(
        f"MUTANT n={n} {m['scenario']} step={m['step']} {m.get('owner')} {m['flag']} "
        f"{verdict} {detail}",
        flush=True,
    )


main()
