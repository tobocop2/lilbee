#!/bin/sh
# Acceptance run for #2353 at the base. Marker: ACCEPT2353
set -u
LANE=r-des-2353
W=/home/jobs/$LANE
export UV_PYTHON_INSTALL_DIR=$W/python
export UV_PYTHON_PREFERENCE=only-managed
mkdir -p "$W"
cd "$W" || exit 1
if [ ! -d lilbee/.git ]; then
  git clone -q https://github.com/tobocop2/lilbee lilbee || { echo "ACCEPT2353 rc=10"; exit 10; }
fi
cd lilbee || exit 11
git fetch -q origin engines/2353-design || { echo "ACCEPT2353 rc=12"; exit 12; }
git checkout -q 6e1092130cdca27bfcae3b49b974af40a0187b36 || { echo "ACCEPT2353 rc=13"; exit 13; }
uv python install 3.12 > "$W/py.log" 2>&1
PY=$(uv python find 3.12)
echo "python=$PY"
uv sync --python "$PY" --extra providers > "$W/sync.log" 2>&1
echo "sync rc=$?"
PYTHONPATH=$W/lilbee/src timeout 900 .venv/bin/python -B docs/acceptance/2353/accept_engine_updates.py > "$W/result.txt" 2>&1 < /dev/null
echo "run rc=$?"
grep -c '^GREEN' "$W/result.txt"
grep '^SUMMARY' "$W/result.txt"
echo "ACCEPT2353 rc=0"
