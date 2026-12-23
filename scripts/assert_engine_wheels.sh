#!/usr/bin/env bash
# Fail when a release lacks an engine wheel for a flavor and platform of the
# build matrix. The wheel indexes on lilbee.sh need every one of them.
#
#   bash scripts/assert_engine_wheels.sh assets.txt [build-multigpu.yml]
#
# assets.txt holds the asset names of the release, one per line.

set -euo pipefail

assets="${1:?file with the asset names of the release is required}"
matrix="${2:-.github/workflows/build-multigpu.yml}"

cells=$(bash "$(dirname "$0")/release_required_assets.sh" --engine-wheels "${matrix}")

count=0
missing=0
while IFS=$'\t' read -r backend platform; do
  count=$((count + 1))
  if ! grep -qE "^lilbee_engine_llama_cpp-[^-]+-1\.${backend}-py3-none-${platform}\.whl$" "${assets}"; then
    echo "missing from the release: ${backend} engine wheel for ${platform}" >&2
    missing=$((missing + 1))
  fi
done <<< "${cells}"

if [ "${missing}" -gt 0 ]; then
  echo "assert_engine_wheels: rerun the failed build-multigpu cells and attach their wheels." >&2
  exit 1
fi

echo "every engine wheel is on the release (${count})"
