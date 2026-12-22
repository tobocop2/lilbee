#!/usr/bin/env bash
# Fail when the last finished run of the engine fork's sync workflow did not succeed.
# A failed sync makes no new tag, so the pin looks current while it falls behind upstream.
# Needs gh and GH_TOKEN.

set -euo pipefail

repo=tobocop2/llama.cpp
runs="repos/${repo}/actions/workflows/sync-upstream.yml/runs?status=completed&per_page=1"

run="$(gh api "${runs}" --jq '.workflow_runs[0] | "\(.conclusion) \(.html_url)"')"
read -r conclusion url <<< "${run}"

if [ "${conclusion}" != success ]; then
  echo "::error::The last sync-upstream run of ${repo} ended '${conclusion}', so the engine pin can be stale: ${url}"
  exit 1
fi
echo "The last sync-upstream run of ${repo} succeeded: ${url}"
