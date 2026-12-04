#!/bin/sh
# Build the base tree's venv with a Python of this lane only, then print the base facts.
J=/home/jobs/b-design-1917
export PATH=/home/tobias/.local/bin:$PATH
export UV_PYTHON_INSTALL_DIR=$J/py
export UV_PYTHON_PREFERENCE=only-managed
cd $J/lilbee || exit 1
uv python install 3.12 < /dev/null
PY=$(uv python find 3.12 --managed-python)
echo "python $PY"
uv sync --python "$PY" --extra providers < /dev/null
echo "SYNC rc=$?"
readlink -f .venv/bin/python
PYTHONPATH=$J/lilbee/src UV_NO_SYNC=1 .venv/bin/python $J/probe-base.py 2>&1 | tail -30
echo "SETUP-JOB rc=$?"
