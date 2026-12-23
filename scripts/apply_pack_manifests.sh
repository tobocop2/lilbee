#!/usr/bin/env bash
# Apply the manifests of the published engine packs, and report each batch that fails.
#
# Usage: apply_pack_manifests.sh [<body-file>]
# The body file receives the pull request text: the cells that moved. GH_TOKEN reads the packs
# releases and opens the issues here. Exits with the status of the apply step.

set -euo pipefail

body="${1:-}"
report="$(dirname "$0")/engine_pack_issue.sh"
output=$(mktemp)
status=0
uv run python tools/apply_pack_manifests.py >"${output}" || status=$?
cat "${output}"

while IFS= read -r line; do
  line=${line#failed }
  bash "${report}" "${line%%: *}" "A published engine pack batch did not reach the pack list. ${line#*: }" || status=1
done < <(grep '^failed ' "${output}" || true)

if [ -n "${body}" ]; then
  {
    echo "The published engine packs that the pack list did not hold yet."
    echo
    echo "Each of these cells has a new build and needs a new conformance recording. A job cannot make a recording, so CI stays red until a person records it."
    echo
    sed -n 's/^changed \(.*\)$/- \1/p' "${output}"
  } >"${body}"
fi
exit "${status}"
