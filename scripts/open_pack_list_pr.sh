#!/usr/bin/env bash
# Commit the new pack list to the open pack pull request, or open one for the list alone.
#
# Usage: open_pack_list_pr.sh <body-file>
# The checked out branch is chore/engine-pack-sync when its pull request is open, else main.
# Does nothing when the records did not move or the open list pull request already holds them.
# Needs GH_TOKEN for gh and a push credential for origin.

set -euo pipefail

body="${1:?usage: open_pack_list_pr.sh <body-file>}"
sync_branch=chore/engine-pack-sync
list_branch=chore/engine-pack-list
title="Add the published engine packs"
records=(src/lilbee/providers/fleet/engine_packs.json src/lilbee/providers/fleet/engine_licences.json)

if git diff --quiet -- "${records[@]}"; then
  echo "the pack list did not move; nothing to do"
  exit 0
fi

if [ "$(git branch --show-current)" = "${sync_branch}" ]; then
  git config user.name "engine-pin-sync"
  git config user.email "engine-pin-sync@users.noreply.github.com"
  git commit -m "${title}" -- "${records[@]}"
  git push origin "${sync_branch}"
  pr=$(gh pr list --head "${sync_branch}" --state open --json number --jq '.[0].number // empty')
  gh pr comment "${pr}" --body-file "${body}"
  exit 0
fi

pr=$(gh pr list --head "${list_branch}" --state open --json number --jq '.[0].number // empty')
if [ -n "${pr}" ]; then
  git fetch origin "${list_branch}"
  if git diff --quiet FETCH_HEAD -- "${records[@]}"; then
    echo "#${pr} already holds this list"
    exit 0
  fi
fi
bash "$(dirname "$0")/open_pin_pr.sh" "${list_branch}" "${title}" "${body}"
