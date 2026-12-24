#!/usr/bin/env bash
# Report each engine whose pinned version has no published archive, in the issue of that engine.
#
# Usage: report_unpublished_packs.sh
# Run it from the repository root. Needs uv, and GH_TOKEN with issues: write.
# PINS_COMMIT names the commit of the pins when it is not the checked out one.

set -euo pipefail

packs_repo=tobocop2/lilbee-engine-packs
report="$(dirname "$0")/engine_pack_issue.sh"

status=0
# shellcheck source=scripts/engine_pack_names.sh
source "$(dirname "$0")/engine_pack_names.sh"
# An assignment, not a process substitution: a list that cannot be read must fail the run.
missing=$(uv run python tools/unpublished_packs.py)
commit="${PINS_COMMIT:-$(git rev-parse HEAD)}"
while IFS= read -r line; do
  [ -n "${line}" ] || continue
  runs="https://github.com/${packs_repo}/actions/workflows/build-packs.yml"
  pack=$(pack_of "${line%%: *}")
  # The title keeps its words, so that an open issue still matches.
  bash "${report}" "${line%%: *}" "no published wheel" \
    "The pinned version ${line#*: } of ${line%%: *} has no published archive in ${packs_repo}." \
    "The job cannot know why. A build of the pack failed, did not run, or did not publish." \
    "Read the build runs: ${runs}. Correct the failure that they report. Then run the build workflow of ${packs_repo} again with the inputs engine \`${pack}\`, lilbee_ref set to \`${commit}\` (the commit whose pins this job read), and tag_suffix \`${pack}-<suffix>\`, a suffix that no release has." \
    "Version ${line#*: } has no published archive in ${packs_repo}. Read its build runs: ${runs}" || status=1
done <<<"${missing}"
exit "${status}"
