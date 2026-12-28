#!/usr/bin/env bash
# Print the commit that a release tag names, for a run that is about to change
# the release. Fail when the tag names another commit than the given one, or when
# the pre-release records the files of another commit (scripts/create_prerelease.sh
# writes that record). A release with no record passes, and so does a release
# that does not exist yet.
#
# Usage: require_tag_commit.sh <tag> <owner/repo> [commit]
set -euo pipefail

usage="usage: require_tag_commit.sh <tag> <owner/repo> [commit]"
tag="${1:?${usage}}"
repo="${2:?${usage}}"
commit="${3:-}"

fail() {
  echo "require_tag_commit: $*" >&2
  exit 1
}

current=$(gh api "repos/${repo}/commits/${tag}" --jq .sha) && [ -n "${current}" ] \
  || fail "cannot tell which commit ${tag} names; run the job again"
[ -z "${commit}" ] || [ "${current}" = "${commit}" ] \
  || fail "${tag} is at ${current} and this run has the files of ${commit}; run the release for the commit the tag names"

if ! names=$(gh release view "${tag}" --repo "${repo}" --json assets -q '.assets[].name' 2>&1); then
  [[ "${names}" == *"release not found"* ]] || fail "cannot read the release ${tag}: ${names}"
  names=""
fi
if grep '^source-commit-.*\.txt$' <<< "${names}" | grep -qvxF "source-commit-${current}.txt"; then
  fail "${tag} is at ${current} and the release holds the files of another commit; run the release for the commit the tag names"
fi

echo "${current}"
