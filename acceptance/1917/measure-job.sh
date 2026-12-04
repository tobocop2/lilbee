#!/bin/sh
# Measure OpenVINO against llama.cpp on the build host. Run through gate-slot.sh take.
J=/home/jobs/b-design-1917
mkdir -p "$J/out" "$J/work"
test -d "$J/lilbee" || git clone -q --depth 1 https://github.com/tobocop2/lilbee "$J/lilbee"
git -C "$J/lilbee" fetch -q --depth 1 origin 23d7e39e752b1ce617848bf8f3de9ba0c41a1d7d
git -C "$J/lilbee" checkout -q 23d7e39e752b1ce617848bf8f3de9ba0c41a1d7d
timeout 3000 python3 -I "$J/measure.py" "$J/work" "$J/lilbee/src/lilbee/data/store/canary.py" "$J/out/measure.json" < /dev/null
echo "MEASURE-JOB rc=$?"
