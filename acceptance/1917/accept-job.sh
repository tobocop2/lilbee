#!/bin/sh
# Run the acceptance script against the base tree. Output: the ROW lines and one SUMMARY line.
J=/home/jobs/b-design-1917
cd $J/lilbee || exit 1
git rev-parse HEAD
PYTHONPATH=$J/lilbee/src UV_NO_SYNC=1 .venv/bin/python $J/1917.py --record $J/record.json
echo "ACCEPT-JOB rc=$?"
