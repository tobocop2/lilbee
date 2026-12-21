#!/bin/sh
# Run the #2353 acceptance rows from the checkout this file sits in. Marker: ACCEPT2353
set -u
LANE=r-des-2353
W=/home/jobs/$LANE
PATH=$HOME/.local/bin:$PATH
export PATH
export UV_PYTHON_INSTALL_DIR=$W/python
export UV_PYTHON_PREFERENCE=only-managed
cd "$W/lilbee" || { echo "ACCEPT2353 rc=11"; exit 11; }
git log -1 --format='head=%H'
uv python install 3.12 > "$W/py.log" 2>&1
PY=$(uv python find 3.12)
echo "python=$PY"
uv sync --python "$PY" --extra providers > "$W/sync.log" 2>&1
echo "sync rc=$?"
PYTHONPATH=$W/lilbee/src timeout 900 .venv/bin/python -B docs/acceptance/2353/accept_engine_updates.py > "$W/result.txt" 2>&1 < /dev/null
echo "run rc=$?"
grep '^SUMMARY' "$W/result.txt"
echo "ACCEPT2353 rc=0"
