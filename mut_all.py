"""Run the mutants of mut_gen.py in parallel, one process for each, and print every MUTANT line.

Run from the root of the lilbee tree:
`.venv/bin/python -I mut_all.py <mutants.json> <out folder> <workers> <full|step> <scenario glob,...>`.
"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatchcase
from pathlib import Path

mutants = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out = Path(sys.argv[2])
workers = int(sys.argv[3])
mode = sys.argv[4]
globs = sys.argv[5].split(",")
here = Path(__file__).parent
one = here / "mut_one.py"


def run(m):
    n = m["n"]
    port = 30000 + (n % 700) * 4
    try:
        done = subprocess.run(
            [sys.executable, "-I", str(one), sys.argv[1], str(n), str(out), str(port), mode],
            capture_output=True,
            text=True,
            timeout=1500,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return f"MUTANT n={n} {m['scenario']} step={m['step']} {m.get('owner')} {m['flag']} TIMEOUT"
    lines = [x for x in done.stdout.splitlines() if x.startswith("MUTANT")]
    if lines:
        return lines[-1]
    tail = (done.stderr.strip().splitlines() or ["no output"])[-1][:200]
    return f"MUTANT n={n} {m['scenario']} step={m['step']} {m.get('owner')} {m['flag']} CRASH rc={done.returncode} {tail}"


only = set(sys.argv[6].split(",")) if len(sys.argv) > 6 else None
chosen = [
    m
    for m in mutants
    if any(fnmatchcase(m["scenario"], g) for g in globs)
    and (only is None or f"{m['scenario']}:{m['step']}" in only)
]
print("chosen", len(chosen), flush=True)
with ThreadPoolExecutor(max_workers=workers) as pool:
    for line in pool.map(run, chosen):
        print(line, flush=True)
print("MUTANTS-DONE", flush=True)
