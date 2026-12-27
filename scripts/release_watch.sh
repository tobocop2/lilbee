#!/usr/bin/env bash
# Watch the workflows a release candidate dispatches, and heal the ones that flake.
#
# release-selfheal.yml owns the candidate's build cells; this owns the workflows
# it dispatches, plus verify-release.
#
# Run it by hand against a finished release:
#   TAG=v0.6.90b434 DRY_RUN=true bash scripts/release_watch.sh
#
# Environment:
#   TAG             release tag to watch (required)
#   REPO            owner/name (default: tobocop2/lilbee)
#   RC_RUN_ID       release-candidate run that dispatched the legs (optional;
#                   when set, the script defers while that run is still healing)
#   DRY_RUN         true reports what it would do and changes nothing
#   MAX_ATTEMPTS    attempts per leg before it is called a defect (default 2)
#   APPEAR_MINUTES  how long a leg may take to show up before its dispatch is
#                   assumed lost and issued again (default 20)
#   WATCH_MINUTES   total watch budget (default 290)
#   PACKAGE         PyPI project name for the already-published check (default lilbee)

set -uo pipefail

TAG="${TAG:?TAG is required, e.g. TAG=v0.6.90b434}"
REPO="${REPO:-tobocop2/lilbee}"
RC_RUN_ID="${RC_RUN_ID:-}"
DRY_RUN="${DRY_RUN:-false}"
# One retry, matching release_selfheal.sh.
MAX_ATTEMPTS="${MAX_ATTEMPTS:-2}"
APPEAR_MINUTES="${APPEAR_MINUTES:-20}"
WATCH_MINUTES="${WATCH_MINUTES:-290}"
POLL_SECONDS="${POLL_SECONDS:-60}"
PACKAGE="${PACKAGE:-lilbee}"
SUMMARY="${GITHUB_STEP_SUMMARY:-/dev/stdout}"

# file | run-name prefix | may this leg be re-dispatched? | Docker variant
#
# verify-release must not be re-dispatched: its promote job is gated on
# github.event_name == 'workflow_run', so a dispatched copy never marks latest.
LEGS='publish.yml|Publish to PyPI|yes
publish-packages.yml|Publish Packages|yes
publish-cuda-packages.yml|Publish CUDA Packages|yes
publish-rocm-packages.yml|Publish ROCm Packages|yes
publish-compat-packages.yml|Publish compat packages|yes
publish-compat-cuda-packages.yml|Publish compat CUDA packages|yes
publish-docker.yml|Publish Docker Image|yes
publish-flatpak.yml|Publish Flatpak|yes
verify-release.yml|Verify release|no'

state_dir="$(mktemp -d "${TMPDIR:-/tmp}/release-watch.XXXXXX")"
# A delete that fails is reported, and it does not change the exit code.
trap 'rm -rf "${state_dir}" || echo "release_watch: could not remove ${state_dir}" >&2' EXIT

# Set when the candidate's dropped cells could not be established. The legs may
# all be green while a build cell is missing, so the report cannot claim success.
candidate_unread=0
# Set unless every release smoke check of the candidate ran and passed. A publish
# leg it gated never appears, and must not be dispatched in its place.
smoke_failed=0
# The release-candidate jobs that gate a publish.
SMOKE_GATES="smoke-wheels smoke-pip-install"

# A release candidate stays a pre-release, and has no PyPI, Docker or Flatpak leg.
# The compat-cuda image is a second run of the Docker workflow, which a candidate lacks.
# A tag of a form the script refuses has nothing to watch.
stable=$(bash "$(dirname "$0")/release_channels.sh" stable "${TAG}") || exit 1
candidate=0
if [ "${stable}" = "stable=false" ]; then
  candidate=1
  LEGS=$(grep -vE '^publish(-docker|-flatpak)?\.yml\|' <<< "${LEGS}")
else
  LEGS+=$'\npublish-docker.yml|Publish Docker Image|yes|compat-cuda'
fi

# A leg's name: its workflow file, with the variant when it has one.
leg_name() { echo "$1${2:+ ($2)}"; }  # file  variant

note() { echo "$*"; }
now() { date +%s; }

settle() {  # leg-file  state  reason
  echo "$2" > "${state_dir}/$1.state"
  echo "$3" > "${state_dir}/$1.reason"
  note "${1}: ${2} (${3})"
}

# Defer to release-selfheal while the candidate is still healing: a dropped
# build cell leaves the candidate green with an asset missing, and retrying
# verify-release now spends both its attempts before the cell re-attaches it.
# Self-heal's rerun starts a fresh watch, so nothing is lost by leaving.
defer_to_selfheal() {
  [ -n "${RC_RUN_ID}" ] || return 1

  local rc rc_attempt rc_conclusion rc_cells rc_failed
  rc=$(gh api "repos/${REPO}/actions/runs/${RC_RUN_ID}" \
         -q '"\(.run_attempt) \(.conclusion)"') || {
    note "could not read candidate ${RC_RUN_ID}; watching the legs rather than assuming a heal"
    candidate_unread=1
    return 1
  }
  rc_attempt="${rc%% *}"
  rc_conclusion="${rc#* }"
  # One definition of a dropped cell, shared with scripts/release_selfheal.sh.
  rc_cells=$(RUN_ID="${RC_RUN_ID}" REPO="${REPO}" \
               bash "$(dirname "$0")/release_dropped_cells.sh") || {
    note "could not read candidate ${RC_RUN_ID} jobs; watching the legs"
    candidate_unread=1
    return 1
  }
  rc_failed=$(printf '%s' "${rc_cells}" | grep -c .)

  if [ "${rc_conclusion}" = "success" ] && [ "${rc_failed:-0}" -eq 0 ]; then
    return 1
  fi
  # Self-heal refuses a run whose tag moved (scripts/release_selfheal.sh), so
  # deferring to it would leave the run with no owner. Same test, same inputs.
  local built built_ref built_sha tag_sha
  built=$(gh api "repos/${REPO}/actions/runs/${RC_RUN_ID}" -q '.head_branch + " " + .head_sha') || {
    note "could not read candidate ${RC_RUN_ID} commit; watching the legs"
    candidate_unread=1
    return 1
  }
  read -r built_ref built_sha <<< "${built}"
  tag_sha=$(gh api "repos/${REPO}/commits/${built_ref}" -q .sha) || {
    note "cannot tell which commit ${built_ref} points at; candidate ${RC_RUN_ID} is not handed to release-selfheal"
    candidate_unread=1
    return 1
  }
  if [ "${tag_sha}" != "${built_sha}" ]; then
    note "candidate ${RC_RUN_ID} is stale: it built ${built_sha}, but ${built_ref} points at ${tag_sha} now. Skipping it; release-selfheal refuses a superseded run. Nothing is rerun or deleted for it."
    return 1
  fi
  if [ "${rc_attempt:-1}" -lt "${MAX_ATTEMPTS}" ]; then
    note "candidate ${RC_RUN_ID} concluded ${rc_conclusion} with ${rc_failed} dropped cell(s) on attempt ${rc_attempt}."
    note "release-selfheal owns this; its rerun starts a fresh watch. Nothing to do."
    {
      echo "## Release watch ${TAG}"
      echo
      echo "release-selfheal owns this candidate: it concluded ${rc_conclusion} with ${rc_failed} dropped cell(s) on attempt ${rc_attempt}."
    } >> "${SUMMARY}"
    return 0
  fi
  note "candidate ${RC_RUN_ID} still has ${rc_failed} dropped cell(s) at attempt ${rc_attempt}; watching the legs that did dispatch."
  return 1
}

# True when each smoke check has a cell and every cell of it succeeded. A check that
# was skipped, cancelled, is absent or cannot be read did not pass.
smoke_checks_passed() {
  local jobs gate
  jobs=$(gh api "repos/${REPO}/actions/runs/${RC_RUN_ID}/jobs?per_page=100" \
    --paginate -q '.jobs[] | [.name, .conclusion] | @tsv') || return 1
  for gate in ${SMOKE_GATES}; do
    awk -F'\t' -v gate="${gate}" \
      'index($1, gate) == 1 { seen = 1; if ($2 != "success") bad = 1 } END { exit !(seen && !bad) }' \
      <<< "${jobs}" || return 1
  done
}

find_run() {  # workflow-file  run-title -> the newest matching run as JSON, or empty
  # An API error must not read as "this leg never ran": that path issues a real
  # dispatch and would publish a duplicate. --arg, so the title cannot alter the filter.
  # A leg starts by dispatch or workflow_run; only those runs count.
  gh run list --workflow="$1" --repo "${REPO}" --limit 30 \
    --json databaseId,status,conclusion,displayTitle,event \
    | jq -c --arg title "$2" '[.[] | select(.displayTitle == $title
        and (.event == "workflow_dispatch" or .event == "workflow_run"))] | first'
}

# publish.yml refuses when the version is already live on PyPI. That is the goal
# met, not a flake, so it must not spend a retry.
version_is_on_pypi() {
  curl -fsS -o /dev/null "https://pypi.org/pypi/${PACKAGE}/${TAG#v}/json"
}

handle_missing_leg() {  # file  variant  title  redispatchable
  local file="$1" variant="$2" title="$3" redispatchable="$4" leg deadline_file
  leg=$(leg_name "${file}" "${variant}")
  deadline_file="${state_dir}/${leg}.deadline"

  # Per leg: one leg's re-dispatch must not extend another leg's wait.
  [ -f "${deadline_file}" ] || echo "$(( $(now) + APPEAR_MINUTES * 60 ))" > "${deadline_file}"
  [ "$(now)" -lt "$(cat "${deadline_file}")" ] && return 0

  if [ "${smoke_failed}" -eq 1 ] && [ "${redispatchable}" = "yes" ]; then
    settle "${leg}" red "never appeared; the release smoke checks did not all pass, so it is not dispatched"
    return 0
  fi
  if [ "${redispatchable}" != "yes" ] || [ -f "${state_dir}/${leg}.redispatched" ]; then
    settle "${leg}" red "never appeared"
    return 0
  fi

  touch "${state_dir}/${leg}.redispatched"
  if [ "${DRY_RUN}" = "true" ]; then
    note "${leg}: would re-dispatch (no run titled '${title}' after ${APPEAR_MINUTES}m)"
    settle "${leg}" red "dry run: never appeared"
    return 0
  fi
  note "${leg}: no run titled '${title}' after ${APPEAR_MINUTES}m; the dispatch was lost, issuing it again"
  gh workflow run "${file}" --repo "${REPO}" -f tag="${TAG}" ${variant:+-f "variant=${variant}"} || true
  echo "$(( $(now) + APPEAR_MINUTES * 60 ))" > "${deadline_file}"
}

handle_completed_leg() {  # leg  run-json
  local file="$1" run="$2" conclusion run_id attempt
  conclusion=$(echo "${run}" | jq -r .conclusion)
  run_id=$(echo "${run}" | jq -r .databaseId)

  if [ "${conclusion}" = "success" ]; then
    settle "${file}" green "run ${run_id}"
    return 0
  fi
  if [ "${file}" = "publish.yml" ] && version_is_on_pypi; then
    settle "${file}" green "${PACKAGE} ${TAG#v} is live on PyPI"
    return 0
  fi
  if [ "${conclusion}" != "failure" ]; then
    settle "${file}" red "run ${run_id} concluded ${conclusion}"
    return 0
  fi

  attempt=$(gh api "repos/${REPO}/actions/runs/${run_id}" -q .run_attempt 2>/dev/null) || attempt="${MAX_ATTEMPTS}"
  if [ "${attempt}" -ge "${MAX_ATTEMPTS}" ]; then
    settle "${file}" red "run ${run_id} failed on attempt ${attempt}"
    return 0
  fi
  if [ "${DRY_RUN}" = "true" ]; then
    settle "${file}" red "dry run: would rerun ${run_id} (attempt ${attempt})"
    return 0
  fi
  note "${file}: run ${run_id} failed on attempt ${attempt}; rerunning its failed jobs"
  gh run rerun "${run_id}" --repo "${REPO}" --failed || true
}

# Not `gh run watch <id> --exit-status`: a leg that never appeared has no run id,
# and the fan-in needs one deadline and one attempt bound across every leg.
watch_legs() {
  local watch_deadline pending file label redispatchable variant leg title run status
  watch_deadline=$(( $(now) + WATCH_MINUTES * 60 ))

  while true; do
    pending=0
    while IFS='|' read -r file label redispatchable variant; do
      [ -n "${file}" ] || continue
      leg=$(leg_name "${file}" "${variant}")
      [ -f "${state_dir}/${leg}.state" ] && continue
      pending=1
      title="${label} ${TAG}${variant:+ (${variant})}"

      if ! run=$(find_run "${file}" "${title}"); then
        note "${leg}: could not list runs; leaving it pending rather than re-dispatching"
        continue
      fi
      if [ -z "${run}" ] || [ "${run}" = "null" ]; then
        handle_missing_leg "${file}" "${variant}" "${title}" "${redispatchable}"
        continue
      fi

      status=$(echo "${run}" | jq -r .status)
      [ "${status}" = "completed" ] || continue
      handle_completed_leg "${leg}" "${run}"
    done <<< "${LEGS}"

    [ "${pending}" -eq 0 ] && return 0
    if [ "$(now)" -ge "${watch_deadline}" ]; then
      note "watch budget of ${WATCH_MINUTES}m is spent; the legs below are still unsettled"
      return 0
    fi
    sleep "${POLL_SECONDS}"
  done
}

report() {  # -> 0 when everything shipped
  local failed=0 file label redispatchable variant leg state reason prerelease wanted=false
  local shipped="is promoted to latest" unshipped="is not promoted" standing="is latest"
  if [ "${candidate}" -eq 1 ]; then
    wanted=true
    shipped="stays a pre-release"
    standing="stays a pre-release"
    unshipped="must stay a pre-release"
  fi
  {
    echo "## Release watch ${TAG}"
    echo
    echo "| Leg | State | Detail |"
    echo "| --- | --- | --- |"
  } >> "${SUMMARY}"

  while IFS='|' read -r file label redispatchable variant; do
    [ -n "${file}" ] || continue
    leg=$(leg_name "${file}" "${variant}")
    if [ -f "${state_dir}/${leg}.state" ]; then
      state=$(cat "${state_dir}/${leg}.state")
      reason=$(cat "${state_dir}/${leg}.reason")
    else
      state="unsettled"
      reason="still running when the watch budget ran out"
    fi
    [ "${state}" = "green" ] || failed=1
    echo "| ${leg} | ${state} | ${reason} |" >> "${SUMMARY}"
  done <<< "${LEGS}"

  # isPrerelease=false is the definition of a shipped release, and true of a
  # shipped candidate. verify-release going green only implies it.
  prerelease=$(gh release view "${TAG}" --repo "${REPO}" --json isPrerelease -q .isPrerelease 2>/dev/null) || prerelease="unknown"
  if [ "${prerelease}" = "${wanted}" ]; then
    echo "| (release) | green | ${TAG} ${shipped} |" >> "${SUMMARY}"
  else
    failed=1
    echo "| (release) | red | ${TAG} ${unshipped} (isPrerelease=${prerelease}) |" >> "${SUMMARY}"
  fi

  if [ "${candidate_unread}" -eq 1 ]; then
    failed=1
    echo "| (candidate) | unknown | ${RC_RUN_ID} could not be read, so its dropped cells are unknown |" >> "${SUMMARY}"
  fi

  echo >> "${SUMMARY}"
  if [ "${failed}" -eq 0 ]; then
    echo "Every channel published and ${TAG} ${standing}. Nothing was left for a person." >> "${SUMMARY}"
    return 0
  fi
  echo "A row above did not reach green. An unknown candidate means a build cell may be missing. Each failing leg was retried once; read its logs before rerunning, because a second failure is a defect until proven otherwise." >> "${SUMMARY}"
  return 1
}

main() {
  if defer_to_selfheal; then
    return 0
  fi
  # A run started by hand names no candidate, so there are no checks to read.
  if [ -n "${RC_RUN_ID}" ] && ! smoke_checks_passed; then smoke_failed=1; fi
  watch_legs
  report
}

main "$@"
