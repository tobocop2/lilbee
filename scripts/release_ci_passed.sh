#!/usr/bin/env bash
# Print ci_passed=true when CI already linted and tested this exact commit.
# The verdict is the only line on stdout; the reason goes to stderr.
#
# A CI run whose paths filter skipped the test jobs still concludes success, so a
# run counts only when its lint job and a test shard succeeded. A pull request run
# does not count: it can take fewer OS and Python versions. Fail-soft: any lookup
# that fails prints ci_passed=false, and the release runs lint and test itself.
# A queued or running CI run of the commit is waited for, at most
# CI_WAIT_MINUTES. A run that then fails or is cancelled does not pass.
#
# Usage: release_ci_passed.sh <owner/repo> <ref>

set -uo pipefail

repo="$1"
ref="${2#refs/tags/}"
ref="${ref#refs/heads/}"

verdict() {
  echo "ci_passed=$1"
  exit 0
}

if ! sha=$(gh api "repos/${repo}/commits/${ref}" --jq .sha) || [ -z "${sha}" ]; then
  echo "couldn't resolve ${ref} -> SHA; will run lint + test" >&2
  verdict false
fi

deadline=$(( $(date +%s) + ${CI_WAIT_MINUTES:-240} * 60 ))
while true; do
  if ! runs=$(gh api "repos/${repo}/actions/workflows/ci.yml/runs?head_sha=${sha}&per_page=100" \
      --jq '.workflow_runs[] | select(.event != "pull_request") | "\(.id) \(.status) \(.conclusion)"'); then
    echo "couldn't list the CI runs for ${sha}; will run lint + test" >&2
    verdict false
  fi
  pending=""
  while read -r id status conclusion; do
    case "${status}" in queued | in_progress | waiting | pending | requested) pending="${id}" ;; esac
    [ "${conclusion}" = success ] || continue
    if tested=$(gh api "repos/${repo}/actions/runs/${id}/jobs?per_page=100" \
        --jq '[.jobs[] | select(.conclusion == "success") | .name] | any(. == "lint") and any(startswith("test-shard ("))') \
        && [ "${tested}" = true ]; then
      echo "${ref} -> ${sha}; CI run ${id} linted and tested it" >&2
      verdict true
    fi
  done <<< "${runs}"
  [ -n "${pending}" ] && [ "$(date +%s)" -lt "${deadline}" ] || break
  echo "waiting for CI run ${pending} of ${sha}" >&2
  sleep 60
done

echo "${ref} -> ${sha}; no successful CI run linted and tested it" >&2
verdict false
