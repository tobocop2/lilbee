#!/usr/bin/env bash
# Report an engine pack that was not built or published, in one issue per engine.
#
# Usage: engine_pack_issue.sh <engine> <what> <problem> <cause> <fix> <raw> [<other-name>]
# Opens "Engine pack failed: <engine>, <what>", or comments on the open issue of that engine or of
# <other-name>. A raw message that the issue already holds is not posted again. Needs GH_TOKEN with
# issues: write.

set -euo pipefail

usage="usage: engine_pack_issue.sh <engine> <what> <problem> <cause> <fix> <raw> [<other-name>]"
engine="${1:?${usage}}"
what="${2:?${usage}}"
problem="${3:?${usage}}"
cause="${4:?${usage}}"
fix="${5:?${usage}}"
raw="${6:?${usage}}"
other="${7:-}"
# GitHub refuses a body of more than 65536 characters.
raw="${raw:0:50000}"

message="## Problem"$'\n\n'"${problem}"$'\n\n'"## Cause"$'\n\n'"${cause}"$'\n\n'"## Fix"$'\n\n'"${fix}"
if [ -n "${GITHUB_RUN_ID:-}" ]; then
  message+=$'\n\n'"Run of the job: ${GITHUB_SERVER_URL}/${GITHUB_REPOSITORY}/actions/runs/${GITHUB_RUN_ID}"
fi
message+=$'\n\n'"<details>"$'\n'"<summary>Raw message of the job</summary>"$'\n\n'"${raw}"$'\n\n'"</details>"

# The list, not the search: the search index lags and would let a second issue open.
numbers=$(gh issue list --state open --limit 1000 --json number,title | jq -r '
  . as $issues
  | $ARGS.positional[] as $name
  | "Engine pack failed: \($name)" as $title
  | $issues[]
  | select(.title == $title or (.title | startswith($title + ", ")))
  | .number' --args "${engine}" ${other:+"${other}"})

first=""
for number in ${numbers}; do
  # The raw message is the same each day for one failure; the run link is not.
  if gh issue view "${number}" --json body,comments \
    | jq -e --arg raw "${raw}" \
      '[.body, .comments[].body] | any(.[] | split("\n")[]; rtrimstr("\r") == $raw)' >/dev/null; then
    echo "#${number} already says this"
    exit 0
  fi
  first="${first:-${number}}"
done

if [ -z "${first}" ]; then
  gh issue create --title "Engine pack failed: ${engine}, ${what}" --body "${message}"
else
  gh issue comment "${first}" --body "${message}"
fi
