#!/usr/bin/env bash
# Print the number of the open pull request of a branch of this repository, or nothing.
#
# Usage: own_pr.sh <branch>
# Only a pull request of this repository is printed. Needs GH_TOKEN.

set -euo pipefail

branch="${1:?usage: own_pr.sh <branch>}"
# The list is filtered after the fetch, so the limit covers the pull requests of forks too.
gh pr list --head "${branch}" --state open --limit 1000 --json number,isCrossRepository \
  --jq '[.[] | select(.isCrossRepository | not)][0].number // empty'
