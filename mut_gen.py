"""List one drop-the-flag mutant for each step that gives a cli-opt cover its flag.

Run from the root of the lilbee tree: `.venv/bin/python -I mut_gen.py <out json>`.
The first entry is a control that drops nothing. It must survive.
"""

import json
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, ".")

import typer.main  # noqa: E402

from lilbee.cli import app  # noqa: E402

ROOT_VALUE = {"--data-dir", "-d", "--model", "-m", "--log-level"}
SCENARIO_DIR = Path("tests/e2e/scenarios")


def command_for(owner):
    command = typer.main.get_command(app)
    if owner == "lilbee":
        return command
    for word in owner.split():
        command = command.commands[word]
    return command


def takes_value(owner, flag):
    for param in command_for(owner).params:
        if flag in param.opts:
            return not param.is_flag
    raise KeyError(f"{owner} {flag}")


def gives(argv, owner, flag):
    """Typer's own reading of the argv, through the rule function of the scenarios."""
    from tests.e2e.scenarios import _gives_option

    return _gives_option(tuple(argv), owner, flag)


GROUPED = {"cli-options:models", "cli-options:crawl"}
mutants = [
    {"n": 0, "file": "", "scenario": "", "step": 0, "flag": None, "kind": "control", "drops": []}
]
for path in sorted(SCENARIO_DIR.glob("cli_options_*.toml")):
    table = tomllib.loads(path.read_text(encoding="utf-8"))
    for raw in table["scenario"]:
        if not mutants[0]["file"]:
            mutants[0].update(file=str(path), scenario=raw["id"])
        seen = set()
        grouped = {}
        for cover in raw["covers"]:
            _, _, rest = cover.partition(":")
            owner, _, flag = rest.rpartition(":")
            for i, step in enumerate(raw["steps"]):
                key = "args" if step["kind"] == "serve" else "argv"
                argv = step.get(key, [])
                if step["kind"] == "serve":
                    argv = ["serve", *argv]
                if step["kind"] in {"cli", "serve", "tui"} and gives(argv, owner, flag):
                    if (i, flag, owner) in seen:
                        continue
                    seen.add((i, flag, owner))
                    drop = {"owner": owner, "flag": flag, "value": takes_value(owner, flag)}
                    if raw["id"] in GROUPED:
                        grouped.setdefault(i, []).append(drop)
                        continue
                    mutants.append(
                        {
                            "n": len(mutants),
                            "file": str(path),
                            "scenario": raw["id"],
                            "step": i,
                            "flag": flag,
                            "owner": owner,
                            "key": key,
                            "kind": step["kind"],
                            "drops": [drop],
                        }
                    )
        for i, drops in sorted(grouped.items()):
            step = raw["steps"][i]
            mutants.append(
                {
                    "n": len(mutants),
                    "file": str(path),
                    "scenario": raw["id"],
                    "step": i,
                    "flag": "+".join(d["flag"] for d in drops),
                    "owner": "group",
                    "key": "args" if step["kind"] == "serve" else "argv",
                    "kind": step["kind"],
                    "drops": drops,
                }
            )
root = typer.main.get_command(app)
from_app = sorted(o for p in root.params if not p.is_flag for o in p.opts)
print("ROOT-VALUE-FLAGS from the app:", from_app, "hand list in the rule:", sorted(ROOT_VALUE))
Path(sys.argv[1]).write_text(json.dumps(mutants, indent=0), encoding="utf-8")
print("mutants", len(mutants))
