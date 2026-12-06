#!/bin/bash
# Run the #2040 acceptance script in the tree that holds this script. Usage: run_2040.sh (no arguments)
# The tree is a clone under /home/jobs/a-design-2040; its Python is the lane's own.
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin
J=/home/jobs/a-design-2040
T=$(cd "$(dirname "$0")/../.." && pwd)
RESULT=$J/out/accept-$(git -C "$T" rev-parse --short HEAD).txt
MARKER=A-DESIGN-2040-DONE
export UV_PYTHON_INSTALL_DIR=$J/python
export UV_PYTHON_PREFERENCE=only-managed
export TMPDIR=$J/tmp
cd "$T" || exit 1
uv python install 3.12 > "$J/out/python.log" 2>&1
PY=$(ls -d "$J"/python/cpython-3.12*/bin/python3.12 | head -1)
uv sync --python "$PY" > "$J/out/sync.log" 2>&1
echo "STEP_RESULT name=sync rc=$?"
echo "VENV $(readlink -f .venv/bin/python)"
echo "TREE $T HEAD $(git rev-parse HEAD) src $(git rev-parse HEAD:src | head -c 12) main-src $(git rev-parse origin/main:src | head -c 12)"
export PYTHONPATH="$T/src"
: > "$RESULT"
# One process for each scenario: a crash of the interpreter costs one scenario, not the run.
for name in $(.venv/bin/python design/2040/accept_2040.py --list | tail -n +2); do
  .venv/bin/python design/2040/accept_2040.py "$name" >> "$RESULT" 2>&1
  rc=$?
  echo "SCENARIO-EXIT $name rc=$rc" >> "$RESULT"
done
echo "STEP_RESULT name=accept rc=done"
echo "RESULT $RESULT"
grep -E '^(ROW|TOTAL|SCENARIO-EXIT)' "$RESULT" | cut -c1-200
echo "$MARKER rc=0"
