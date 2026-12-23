#!/usr/bin/env bash
# Which channels a release tag goes to. A release candidate (X.Y.ZrcN) goes to
# PyPI, npm and a GitHub pre-release only. Every other tag goes to every channel.
# Usage: release_channels.sh is-candidate <tag>            exit 0 for a candidate
#        release_channels.sh require-final <tag> <name>    fail for a candidate
#        release_channels.sh packages <tag> <channels>     print <channel>=true|false
set -euo pipefail

usage="usage: release_channels.sh is-candidate|require-final|packages <tag> [name|channels]"
command="${1:?${usage}}"
tag="${2:?${usage}}"

is_candidate() { [[ "${tag}" =~ ^v?[0-9]+\.[0-9]+\.[0-9]+rc[0-9]+$ ]]; }

refuse() {  # name
  echo "${tag} is a release candidate, which goes to PyPI, npm and a GitHub pre-release only. $1 takes betas and final releases." >&2
  exit 1
}

# "all" leaves an excluded channel out; naming one for a candidate fails.
packages() {  # channels
  local channels channel requested
  channels=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
  for channel in homebrew aur nix snap scoop npm; do
    requested=false
    case "${channels}" in
      all) requested=true ;;
      *"${channel}"*) requested=true ;;
    esac
    if [ "${channel}" != npm ] && is_candidate; then
      [[ "${channels}" != *"${channel}"* ]] || refuse "${channel}"
      requested=false
    fi
    echo "${channel}=${requested}"
  done
}

case "${command}" in
  is-candidate) is_candidate ;;
  require-final) if is_candidate; then refuse "${3:?${usage}}"; fi ;;
  packages) packages "${3?${usage}}" ;;
  *) echo "${usage}" >&2; exit 2 ;;
esac
