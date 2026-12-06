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
PYTHONPATH="$T/src" .venv/bin/python design/2040/accept_2040.py > "$RESULT" 2>&1
echo "STEP_RESULT name=accept rc=$?"
echo "RESULT $RESULT"
grep -E '^(python|ROW|TOTAL)' "$RESULT" | cut -c1-200
echo "$MARKER rc=0"
