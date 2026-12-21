#!/bin/sh
# Run the #2355 acceptance rows from the checkout at /home/jobs/r-des-2355/lilbee. Marker: ACCEPT2355
# Argument 1: "selftest" runs the rows against the in-harness reference product.
set -u
LANE=r-des-2355
W=/home/jobs/$LANE
PATH=$HOME/.local/bin:$PATH
export PATH
export UV_PYTHON_INSTALL_DIR=$W/python
export UV_PYTHON_PREFERENCE=only-managed
cd "$W/lilbee" || { echo "ACCEPT2355 rc=11"; exit 11; }
git log -1 --format='head=%H'
uv python install 3.12 > "$W/py.log" 2>&1
PY=$(uv python find 3.12)
echo "python=$PY"
uv sync --python "$PY" --extra providers > "$W/sync.log" 2>&1
echo "sync rc=$?"
readlink -f .venv/bin/python
MODE=""
OUT=$W/result.txt
if [ "${1:-}" = "selftest" ]; then MODE="--selftest"; OUT=$W/selftest.txt; fi
PYTHONPATH=$W/lilbee/src:$W/lilbee timeout 1500 .venv/bin/python -B docs/acceptance/2355/accept_release_notice.py $MODE > "$OUT" 2>&1 < /dev/null
echo "run rc=$?"
grep '^SUMMARY' "$OUT"
echo "ACCEPT2355 rc=0"
