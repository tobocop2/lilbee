#!/usr/bin/env bash
# Print the stack dumps that the hang watchdog (tests/_hang_watchdog.py) wrote.
#
# Usage: show_hang_dumps.sh <dump folder>

set -euo pipefail

found=""
for f in "${1:?usage: show_hang_dumps.sh <dump folder>}"/hang-*.txt; do
  [ -s "$f" ] || continue
  found=1
  echo "===== $f ====="
  cat "$f"
done
[ -n "$found" ] || echo "no hang-watchdog dumps (no worker wedged)"
