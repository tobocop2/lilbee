#!/usr/bin/env bash
# Report each engine whose pinned version has no published wheel, in the issue of that engine.
#
# Usage: report_unpublished_packs.sh
# Run it from the repository root. Needs uv, and GH_TOKEN with issues: write.

set -euo pipefail

packs_repo=tobocop2/lilbee-engine-packs
report="$(dirname "$0")/engine_pack_issue.sh"

status=0
# An assignment, not a process substitution: a list that cannot be read must fail the run.
missing=$(uv run python tools/unpublished_packs.py)
while IFS= read -r line; do
  [ -n "${line}" ] || continue
  runs="https://github.com/${packs_repo}/actions/workflows/build-packs.yml"
  bash "${report}" "${line%%: *}" "no published wheel" \
    "The pinned version ${line#*: } of ${line%%: *} has no published wheel in ${packs_repo}." \
    "The job cannot know why. A build of the pack failed, did not run, or did not publish." \
    "Read the build runs: ${runs}. Then run the build again, or correct the failure that it reports." \
    "Version ${line#*: } has no published wheel in ${packs_repo}. Read its build runs: ${runs}" || status=1
done <<<"${missing}"
exit "${status}"
