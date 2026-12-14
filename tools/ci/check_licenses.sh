#!/usr/bin/env bash
# Fail when the locked dependency tree holds a package with a licence that is
# incompatible with lilbee's MIT licence (every GPL and AGPL package).
#
# The input is `uv export` of uv.lock with every extra. The platform and Python
# markers are removed, so one run covers the packages of every OS and Python
# version, not only the installed environment. Pass a requirements file as the
# first argument to check that list instead of the lock.
set -euo pipefail

requirements="${1:-}"
work="$(mktemp -d)"
# A delete that fails is reported, and it does not change the exit code.
trap 'rm -rf "$work" || echo "check_licenses: could not remove $work" >&2' EXIT

if [ -z "$requirements" ]; then
  requirements="$work/requirements.txt"
  uv export --locked --all-extras --no-hashes --no-annotate --no-dev \
    --no-emit-project --no-emit-package lilbee-engine-llama-cpp \
    | sed -e 's/ *;.*//' -e '/^#/d' > "$requirements"
fi

# The checker runs in its own environment, pinned by the lock, so the
# project environment and its native libraries stay out of it.
checker="$work/checker.txt"
uv export --locked --only-group license-check --no-hashes --no-annotate \
  --no-emit-project > "$checker"

# licensecheck keeps a sqlite cache of registry answers in the user cache
# directory and offers no option to move it. Two runs on a cold shared cache
# can leave one run with an empty report. Each run gets its own cache
# directory through XDG_CACHE_HOME, and uv keeps its own cache directory.
uv_cache="${UV_CACHE_DIR:-$(uv cache dir)}"
run_checker=(env UV_CACHE_DIR="$uv_cache" XDG_CACHE_HOME="$work/cache"
  uv run --no-project --python 3.12 --with-requirements "$checker")
report="$work/report.json"

# --zero makes licensecheck exit non-zero on an incompatible package. It reads
# a package as compatible when any entry of its licence list is, so the second
# step fails on a GPL or AGPL entry in any list.
status=0
"${run_checker[@]}" licensecheck --requirements-paths "$requirements" \
  --format json --file "$report" --zero || status=$?
"${run_checker[@]}" python -I tools/ci/check_copyleft.py "$report" pyproject.toml || status=$?
exit "$status"
