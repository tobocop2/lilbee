#!/usr/bin/env bash
# Commit the moved engine pins to a rolling branch, and open or refresh its pull request.
#
# Usage: open_pin_pr.sh <branch> <title> <body-file>
# Does nothing when no tracked file moved. Needs GH_TOKEN for gh and a push credential for origin.
#
# CI_PUSH_AFTER_OPEN=true pushes one empty commit after a new pull request is opened. GitHub
# holds the CI run of a pull request that GH_TOKEN opens, and not the run of a deploy key push.

set -euo pipefail

branch="${1:?usage: open_pin_pr.sh <branch> <title> <body-file>}"
title="${2:?usage: open_pin_pr.sh <branch> <title> <body-file>}"
body="${3:?usage: open_pin_pr.sh <branch> <title> <body-file>}"

if git diff --quiet; then
  echo "no engine pin moved; nothing to do"
  exit 0
fi

git config user.name "engine-pin-sync"
git config user.email "engine-pin-sync@users.noreply.github.com"
git checkout -B "${branch}"
# A version move can add licence files of the engine tools, which -a does not stage.
if [ -d tools/wheel-build/tool-notices ]; then git add -- tools/wheel-build/tool-notices; fi
git commit -am "${title}"
git push -f origin "${branch}"

pr=$(gh pr list --head "${branch}" --state open --json number --jq '.[0].number // empty')
if [ -z "${pr}" ]; then
  gh pr create --base main --head "${branch}" --title "${title}" --body-file "${body}" --reviewer tobocop2
  if [ "${CI_PUSH_AFTER_OPEN:-false}" = "true" ]; then
    git commit --allow-empty -m "Run CI on the pull request"
    bash "$(cd "$(dirname "$0")" && pwd)/ci_retry.sh" 3 git push origin "${branch}"
  fi
else
  gh pr edit "${pr}" --title "${title}" --body-file "${body}"
  gh pr comment "${pr}" --body "@tobocop2 refreshed: ${title}."
fi
