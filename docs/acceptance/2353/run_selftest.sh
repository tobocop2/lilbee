#!/bin/sh
# Run the decision table against the oracle itself: the generator and the oracle must not crash. Marker: SELFTEST2353
set -u
W=/home/jobs/r-des-2353
cd "$W/lilbee" || { echo "SELFTEST2353 rc=11"; exit 11; }
PYTHONPATH=$W/lilbee/src timeout 600 .venv/bin/python -B docs/acceptance/2353/accept_engine_updates.py --selftest > "$W/selftest.txt" 2>&1 < /dev/null
echo "run rc=$?"
grep -E '^SELFTEST|^SUMMARY' "$W/selftest.txt"
echo "SELFTEST2353 rc=0"
