#!/usr/bin/env bash
# Apply the manifests of the published engine packs, and report each batch that fails.
#
# Usage: apply_pack_manifests.sh [<body-file>]
# Run it from the repository root: the build steps name the checked out commit.
# The body file receives the pull request text: the cells that moved. GH_TOKEN reads the packs
# releases and opens the issues here. Exits with the status of the apply step.

set -euo pipefail

body="${1:-}"
report="$(dirname "$0")/engine_pack_issue.sh"
# shellcheck source=scripts/engine_pack_names.sh
source "$(dirname "$0")/engine_pack_names.sh"
output=$(mktemp)
status=0
uv run python tools/apply_pack_manifests.py >"${output}" || status=$?
cat "${output}"

engine=""
tag=""
cause=""
fix=""
build=""
# A failure is a "failed" line, indented lines of its cause, a "fix" line, "build" for a new batch and a "raw" line.
while IFS= read -r line; do
  case "${line}" in
    "failed "*)
      line=${line#failed }
      engine=${line%%: *}
      line=${line#*: }
      tag=${line%%: *}
      cause=${line#*: }
      build=""
      ;;
    "  "*) cause+=$'\n'"${line#  }" ;;
    "fix "*) fix=${line#fix } ;;
    "build") build=1 ;;
    "raw "*)
      steps="${fix} The daily job reads the release again on its next run."
      if [ -n "${build}" ]; then
        # A release with no known engine is reported under its tag.
        pack=$(pack_of "${engine}" 2>/dev/null) || pack=all
        commit="${PINS_COMMIT:-$(git rev-parse HEAD)}"
        steps+=$'\n\n'"$(build_steps "${pack}" "${commit}" "${pack}-<suffix>")"
      fi
      # On stdin: a long message is above the size limit of one argument.
      printf '%s' "A published engine pack batch did not reach the pack list. ${tag}: ${line#raw }" \
        | bash "${report}" "${engine}" "not in the pack list" \
          "The release \`${tag}\` is published, but its engine packs are not in the pack list of lilbee." \
          "${cause}" "${steps}" \
          - "${tag}" || status=1
      ;;
  esac
done <"${output}"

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
