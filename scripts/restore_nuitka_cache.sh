#!/usr/bin/env bash
# Restore the Nuitka cache from the CI mirror and write the step outputs
# `restored` and `current`. A miss is not a failure.
#
# Usage: restore_nuitka_cache.sh <key> <cache-dir>

set -euo pipefail

key="${1:?usage: restore_nuitka_cache.sh <key> <cache-dir>}"
cache_dir="${2:?usage: restore_nuitka_cache.sh <key> <cache-dir>}"

status=0
bash "$(dirname "$0")/../tools/wheel-build/ci_mirror.sh" fetch "${key}" "${cache_dir}" || status=$?

# 0: the current age bucket. 3: the bucket before it, so publish the current one.
# Any other status is a miss.
case "${status}" in
    0) restored=true;  current=true ;;
    3) restored=true;  current=false ;;
    *) restored=false; current=false ;;
esac
{
    echo "restored=${restored}"
    echo "current=${current}"
} >> "${GITHUB_OUTPUT}"
