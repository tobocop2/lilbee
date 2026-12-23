#!/usr/bin/env bash
# Which channels a release tag goes to. A release candidate (X.Y.ZrcN) goes to
# PyPI, npm, a GitHub pre-release (with the snaps), the Docker rc tags and the
# Flatpak beta repository. It never reaches what a normal install reads.
# Usage: release_channels.sh is-candidate <tag>            exit 0 for a candidate
#        release_channels.sh require-final <tag> <name>    fail for a candidate
#        release_channels.sh off-scheme <tag>              print off_scheme=true|false
#        release_channels.sh pointers <tag>                print stable= and test=true|false
#        release_channels.sh docker-tags <tag> <suffix> <moving-tag>
#            print the image tags, one per line; line two is the tag the image names itself by
#        release_channels.sh packages <tag> <channels>     print <channel>=true|false
set -euo pipefail

usage="usage: release_channels.sh is-candidate|require-final|off-scheme|pointers|docker-tags|packages <tag> [...]"
command="${1:?${usage}}"
tag="${2:?${usage}}"

is_candidate() { [[ "${tag}" =~ ^v?[0-9]+\.[0-9]+\.[0-9]+rc[0-9]+$ ]]; }

refuse() {  # name
  echo "${tag} is a release candidate, which goes to PyPI, npm, a GitHub pre-release with the snaps, the Docker rc tags and the Flatpak beta repository only. $1 takes betas and final releases." >&2
  exit 1
}

# A tag that holds rc in any case and is not a candidate. The release tools make
# no such tag, and the callers of Docker, Flatpak and the vendor workflows skip it.
off_scheme() {
  local off=false
  if [[ "${tag}" == *[rR][cC]* ]] && ! is_candidate; then off=true; fi
  echo "off_scheme=${off}"
}

# stable: what a normal install reads. test: what a tester opts into.
pointers() {
  local stable=true test=false
  if is_candidate; then
    stable=false test=true
  elif [[ "${tag}" =~ ^v?[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    test=true
  fi
  printf 'stable=%s\ntest=%s\n' "${stable}" "${test}"
}

docker_tags() {  # suffix moving-tag
  local stable test
  eval "$(pointers)"
  echo "${tag#v}$1"
  if [ "${stable}" = true ]; then echo "$2"; fi
  if [ "${test}" = true ]; then echo "rc$1"; fi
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
    if [ "${channel}" != npm ] && [ "${channel}" != snap ] && is_candidate; then
      [[ "${channels}" != *"${channel}"* ]] || refuse "${channel}"
      requested=false
    fi
    echo "${channel}=${requested}"
  done
}

case "${command}" in
  is-candidate) is_candidate ;;
  require-final) if is_candidate; then refuse "${3:?${usage}}"; fi ;;
  off-scheme) off_scheme ;;
  pointers) pointers ;;
  docker-tags) docker_tags "${3?${usage}}" "${4:?${usage}}" ;;
  packages) packages "${3?${usage}}" ;;
  *) echo "${usage}" >&2; exit 2 ;;
esac
