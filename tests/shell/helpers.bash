#!/usr/bin/env bash
# Shared fixture builders for the release-script bats suites.

# Put an rm in <dir> that fails when its first argument is one of the flags given, and
# passes every other call to the real rm. The flags default to a recursive delete, the
# one an EXIT trap runs; pass -f for a trap that runs a plain `rm -f`. Put <dir> first
# on PATH to use it.
stub_failing_rm() {  # dir [flag...]
  mkdir -p "$1"
  local dir="$1"
  shift
  export STUB_RM_FAIL_ON="${*:--rf -fr -r}"
  cat > "${dir}/rm" <<'STUB'
#!/bin/sh
for flag in ${STUB_RM_FAIL_ON}; do
  [ "$1" = "${flag}" ] && exit 1
done
exec /bin/rm "$@"
STUB
  chmod +x "${dir}/rm"
}

# Write the release-candidate job list the stubbed `gh api .../jobs` serves,
# plus the check-run annotations each of those jobs carries.
rc_jobs() {  # name:conclusion[:timeout|:user|:force|:stopped|:queued|:timeout0|:norunner] ...
  local jobs="" entry name rest conclusion kind steps id=1000
  mkdir -p "${FIXTURE}/annotations"
  rm -f "${FIXTURE}/annotations"/*
  for entry in "$@"; do
    name="${entry%%:*}"
    rest="${entry#*:}"
    conclusion="${rest%%:*}"
    kind="none"
    [ "${rest}" != "${conclusion}" ] && kind="${rest#*:}"
    id=$(( id + 1 ))
    # A job that ran has steps. A queued job that a cancel took out never started, so it has none.
    steps='[{"name":"Set up job"}]'
    [ "${kind}" = "queued" ] && steps='[]'
    [ "${kind}" = "timeout0" ] && steps='[]'
    [ "${kind}" = "norunner" ] && steps='[]'
    jobs="${jobs}${jobs:+,}{\"id\":${id},\"name\":\"${name}\",\"conclusion\":\"${conclusion}\",\"steps\":${steps}}"
    case "${kind}" in
      queued) : > "${FIXTURE}/annotations/${id}" ;;
      timeout|timeout0)
        printf 'The job has exceeded the maximum execution time of 5h0m0s\nThe operation was canceled.\n' \
          > "${FIXTURE}/annotations/${id}"
        ;;
      norunner)
        printf 'The job was not acquired by Runner of type hosted even after multiple attempts\n' \
          > "${FIXTURE}/annotations/${id}"
        ;;
      user) printf 'The run was canceled by @someone.\n' > "${FIXTURE}/annotations/${id}" ;;
      force) printf 'The run was canceled forcefully by @someone.\n' > "${FIXTURE}/annotations/${id}" ;;
      stopped) printf 'The operation was canceled.\n' > "${FIXTURE}/annotations/${id}" ;;
      *) : > "${FIXTURE}/annotations/${id}" ;;
    esac
  done
  printf '{"jobs":[%s]}\n' "${jobs}" > "${FIXTURE}/rc_jobs.json"
}

# Put a gh in <dir> that logs each call to $CALLS and answers `pr list` from $PRS, a JSON
# array of {number, headRefName, isCrossRepository}, through the caller's own --jq filter.
stub_gh_prs() {  # dir
  mkdir -p "$1"
  cat > "$1/gh" <<'STUB'
#!/usr/bin/env bash
set -o pipefail
echo "gh $*" >> "${CALLS}"
[ "$1 $2" = "pr list" ] || exit 0
shift 2
head="" expr=""
while [ $# -gt 0 ]; do
  case "$1" in
    --head) head="$2"; shift 2 ;;
    --jq) expr="$2"; shift 2 ;;
    *) shift ;;
  esac
done
jq --arg head "${head}" 'map(select($head == "" or .headRefName == $head))' "${PRS}" | jq -r "${expr}"
STUB
  chmod +x "$1/gh"
}

# One entry of $PRS. A pull request of a fork is "true".
pr_entry() {  # number branch fork
  printf '{"number": %s, "headRefName": "%s", "isCrossRepository": %s}' "$1" "$2" "$3"
}
