#!/usr/bin/env bash
# Report an engine pack that was not built or published, in one issue per engine.
#
# Usage: engine_pack_issue.sh <engine> <what> <problem> <cause> <fix> <raw> [<other-name>]
# A <raw> of "-" is read from stdin, for a message above the size limit of one argument.
# Opens "Engine pack failed: <engine>, <what>", or comments on the open issue of that engine or of
# <other-name>. A raw message that the issue already holds is not posted again. Only the issues and
# comments of the Actions bot and of the repository owner count. Needs GH_TOKEN with issues: write.

set -euo pipefail

usage="usage: engine_pack_issue.sh <engine> <what> <problem> <cause> <fix> <raw> [<other-name>]"
engine="${1:?${usage}}"
what="${2:?${usage}}"
problem="${3:?${usage}}"
cause="${4:?${usage}}"
fix="${5:?${usage}}"
raw="${6:?${usage}}"
other="${7:-}"
[ "${raw}" != - ] || raw="$(cat)"
# GitHub refuses a body of more than 65536 characters.
raw="${raw:0:50000}"
# A fence that the raw message cannot close.
fence='```'
while [[ "${raw}" == *"${fence}"* ]]; do fence+='`'; done

message="## Problem"$'\n\n'"${problem}"$'\n\n'"## Cause"$'\n\n'"${cause}"$'\n\n'"## Fix"$'\n\n'"${fix}"
if [ -n "${GITHUB_RUN_ID:-}" ]; then
  message+=$'\n\n'"Run of the job: ${GITHUB_SERVER_URL}/${GITHUB_REPOSITORY}/actions/runs/${GITHUB_RUN_ID}"
fi
message+=$'\n\n'"<details>"$'\n'"<summary>Raw message of the job</summary>"$'\n\n'"${fence}"$'\n'"${raw}"$'\n'"${fence}"$'\n\n'"</details>"

# gh names the Actions bot "app/github-actions" on an issue and "github-actions" on a comment.
trusted='["app/github-actions", "github-actions", "tobocop2"]'

# The list, not the search: the search index lags and would let a second issue open.
numbers=$(gh issue list --state open --limit 1000 --json number,title,author | jq -r --argjson trusted "${trusted}" '
  . as $issues
  | $ARGS.positional[] as $name
  | "Engine pack failed: \($name)" as $title
  | $issues[]
  | select(.author.login | IN($trusted[]))
  | select(.title == $title or (.title | startswith($title + ", ")))
  | .number' --args "${engine}" ${other:+"${other}"})

first=""
for number in ${numbers}; do
  # The raw message is the same each day for one failure; the run link is not.
  # An assignment, not a pipe: an issue that cannot be read must end the run.
  view=$(gh issue view "${number}" --json body,comments)
  if jq -e --rawfile raw <(printf '%s' "${raw}") --argjson trusted "${trusted}" \
    '[.body, (.comments[] | select(.author.login | IN($trusted[])) | .body)]
    | any(.[] | split("\n")[]; rtrimstr("\r") == $raw)' <<<"${view}" >/dev/null; then
    echo "#${number} already says this"
    exit 0
  fi
  first="${first:-${number}}"
done

body=$(mktemp)
if [ -z "${first}" ]; then
  printf '%s' "${message}" >"${body}"
  # A label that the repository lacks, or cannot list, must not stop the issue.
  priority="P2: medium"
  label=()
  if gh label list --limit 1000 --json name | jq -e --arg name "${priority}" 'any(.[]; .name == $name)' >/dev/null; then
    label=(--label "${priority}")
  fi
  gh issue create --title "Engine pack failed: ${engine}, ${what}" --body-file "${body}" ${label[@]+"${label[@]}"}
else
  # The title names the first failure only.
  printf 'Failure: %s.\n\n%s' "${what}" "${message}" >"${body}"
  gh issue comment "${first}" --body-file "${body}"
fi
