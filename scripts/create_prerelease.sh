#!/usr/bin/env bash
# Create the candidate pre-release, or keep the one the tag has. An asset named
# source-commit-<sha>.txt records the commit of its files. A pre-release is
# emptied only when such a record names another commit. With no record every file
# stays. A release that is not a pre-release is not touched.
# Every upload and the promotion check the commit again (require_tag_commit.sh).
# A new release for a promotion carries the source release's notes.
# Args: tag version repo commit [promoted-from].
set -euo pipefail

usage="usage: create_prerelease.sh <tag> <version> <repo> <commit> [promoted-from]"
tag="${1:?${usage}}"
version="${2:?${usage}}"
repo="${3:?${usage}}"
commit="${4:?${usage}}"
promoted_from="${5:-}"
record="source-commit-${commit}.txt"
any_record='^source-commit-.*\.txt$'
work=$(mktemp -d)

record_commit() {
  echo "${commit}" > "${work}/${record}"
  gh release upload "${tag}" "${work}/${record}" --repo "${repo}" --clobber
}

create() {
  local notes="${work}/notes"
  if [ -n "${promoted_from}" ] \
    && gh release view "${promoted_from}" --repo "${repo}" --json body -q .body > "${notes}.src" 2>/dev/null; then
    {
      echo "Promoted from [${promoted_from}](https://github.com/${repo}/releases/tag/${promoted_from}): the same source, released as ${version}."
      echo
      cat "${notes}.src"
    } > "${notes}"
  else
    echo "Release candidate building; executables attach here as each one finishes." > "${notes}"
  fi
  gh release create "${tag}" --repo "${repo}" --prerelease --notes-file "${notes}"
}

# Only the run of the commit the tag names may change the release, so that a rerun
# of an older run removes nothing.
require_tag_commit() {
  local current
  current=$(gh api "repos/${repo}/commits/${tag}" --jq .sha)
  if [ "${current}" != "${commit}" ]; then
    echo "create_prerelease: ${tag} is at ${current} and this run built ${commit}; run the release for the commit the tag names" >&2
    exit 1
  fi
}

# The records go last: after a delete that fails, the proof is still there.
empty() {  # asset names, one per line
  local name
  while IFS= read -r name; do
    [ -z "${name}" ] || gh release delete-asset "${tag}" "${name}" --repo "${repo}" --yes
  done <<< "$(grep -v "${any_record}" <<< "$1" || true; grep "${any_record}" <<< "$1")"
}

# First line: whether it is a pre-release. Then one asset name per line.
if ! state=$(gh release view "${tag}" --repo "${repo}" --json isPrerelease,assets \
  -q '.isPrerelease, .assets[].name' 2>/dev/null); then
  create
  record_commit
  exit 0
fi
case "$(head -n 1 <<< "${state}")" in
  true) ;;
  false) exit 0 ;;
  *) echo "create_prerelease: gh gave no answer about the release ${tag}; run the job again" >&2; exit 1 ;;
esac
assets=$(tail -n +2 <<< "${state}")
if grep -qxF "${record}" <<< "${assets}"; then exit 0; fi
require_tag_commit
if grep -q "${any_record}" <<< "${assets}"; then
  empty "${assets}"
else
  echo "create_prerelease: ${tag} records no commit, so files of an older commit can be left; a maintainer removes them by hand"
fi
record_commit
