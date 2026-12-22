#!/usr/bin/env bash
# Report an engine pack that was not built or published, in one issue per engine.
#
# Usage: engine_pack_issue.sh <engine> <message>
# Opens "Engine pack failed: <engine>", or comments on the open issue of that title. A message that
# the issue already holds is not posted again. Needs GH_TOKEN with issues: write.

set -euo pipefail

engine="${1:?usage: engine_pack_issue.sh <engine> <message>}"
message="${2:?usage: engine_pack_issue.sh <engine> <message>}"
title="Engine pack failed: ${engine}"

# The list, not the search: the search index lags and would let a second issue open.
number=$(gh issue list --state open --limit 1000 --json number,title \
  | jq -r --arg title "${title}" '[.[] | select(.title == $title) | .number] | first // empty')
if [ -z "${number}" ]; then
  gh issue create --title "${title}" --body "${message}"
elif gh issue view "${number}" --json body,comments \
  | jq -e --arg message "${message}" '[.body, .comments[].body] | index($message)' >/dev/null; then
  echo "#${number} already says this"
else
  gh issue comment "${number}" --body "${message}"
fi
