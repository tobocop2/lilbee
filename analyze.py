"""Rule on the drop-the-flag mutants: which cli-opt covers has no killed mutant?

Run from the root of the lilbee tree:
`.venv/bin/python -I analyze.py <mutants.json> <log> [<log> ...]`.
A cover (scenario, owner, flag) is read when one of its mutants is KILLED or LATER.
"""

import json
import re
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

mutants = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
verdict = {}
for log in sys.argv[2:]:
    for line in Path(log).read_text(encoding="utf-8").splitlines():
        m = re.match(r"MUTANT n=(\d+) (\S+) step=(\d+) (.*?) (KILLED|LATER|SURVIVED|PREFAIL|TIMEOUT)\b(.*)", line)
        if m:
            verdict[int(m.group(1))] = (m.group(5), m.group(6).strip())

print("verdict counts", Counter(v for v, _ in verdict.values()))
missing = [m["n"] for m in mutants if m["n"] not in verdict]
print("mutants without a verdict line", len(missing), missing[:20])

by_cover = defaultdict(list)
for m in mutants:
    if m["flag"] is None or m["n"] not in verdict:
        continue
    for d in m["drops"]:
        by_cover[(m["scenario"], d["owner"], d["flag"])].append((m["n"], m["step"], verdict[m["n"]][0]))

read = 0
unread = []
for key, rows in sorted(by_cover.items()):
    if any(v in ("KILLED", "LATER") for _, _, v in rows):
        read += 1
    else:
        unread.append((key, rows))
print("covers with a mutant", len(by_cover), "read", read, "not read", len(unread))
for key, rows in unread:
    print("UNREAD", key[0], "|", key[1], key[2], "|", [(n, s, v) for n, s, v in rows])

declared = set()
for file in sorted(Path("tests/e2e/scenarios").glob("cli_options_*.toml")):
    table = tomllib.loads(file.read_text(encoding="utf-8"))
    for raw in table["scenario"]:
        for cover in raw["covers"]:
            if cover.startswith("cli-opt:"):
                _, _, rest = cover.partition(":")
                owner, _, flag = rest.rpartition(":")
                declared.add((raw["id"], owner, flag))
nomut = sorted(declared - set(by_cover))
print("declared cli-opt covers", len(declared), "with no mutant", len(nomut))
for key in nomut:
    print("NOMUTANT", *key)
