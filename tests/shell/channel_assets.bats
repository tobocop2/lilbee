#!/usr/bin/env bats
# scripts/channel_asset_blockers.sh against the stubbed gh, and its call site.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/scripts/channel_asset_blockers.sh"
  FIXTURE="${BATS_TEST_TMPDIR}/fx"
  mkdir -p "${FIXTURE}/runs" "${FIXTURE}/views" "${FIXTURE}/bin"
  : > "${FIXTURE}/actions.log"
  : > "${FIXTURE}/release_assets"
  echo "[]" > "${FIXTURE}/empty.json"
  cp "${BATS_TEST_DIRNAME}/stubs/gh" "${FIXTURE}/bin/gh"
  chmod +x "${FIXTURE}/bin/gh"
}

blockers() {  # asset... ; RC_RUN_ID comes from the caller
  FIXTURE="${FIXTURE}" GH_TOKEN=stub REPO=tobocop2/lilbee TAG=v1.0.0 \
  PATH="${FIXTURE}/bin:${PATH}" bash "${SCRIPT}" "$@"
}

publisher_run() {  # workflow-file run-name-prefix status conclusion
  printf '[{"databaseId":55,"status":"%s","conclusion":"%s","displayTitle":"%s v1.0.0","event":"workflow_dispatch"}]\n' \
    "$3" "$4" "$2" > "${FIXTURE}/runs/$1.json"
}

rc_dispatch() {  # job:conclusion ...
  local jobs="" entry
  for entry in "$@"; do
    jobs="${jobs}${jobs:+,}{\"name\":\"${entry%%:*}\",\"conclusion\":\"${entry#*:}\"}"
  done
  printf '{"jobs":[%s]}\n' "${jobs}" > "${FIXTURE}/views/900.json"
}

count_run_lists() {  # put a counter in front of the stub: one line per run-list call
  mv "${FIXTURE}/bin/gh" "${FIXTURE}/bin/gh-stub"
  cat > "${FIXTURE}/bin/gh" <<'COUNTER'
#!/usr/bin/env bash
[ "$1 $2" != "run list" ] || echo "$*" >> "${FIXTURE}/run_list.log"
exec "${FIXTURE}/bin/gh-stub" "$@"
COUNTER
  chmod +x "${FIXTURE}/bin/gh"
  : > "${FIXTURE}/run_list.log"
}

@test "a skipped dispatch job blocks the artifact it would have produced" {
  rc_dispatch "dispatch-rocm:skipped" "dispatch-cuda:success"
  RC_RUN_ID=900 run blockers lilbee-linux-x86_64-rocm.snap
  [ "$status" -eq 0 ]
  [[ "$output" == "lilbee-linux-x86_64-rocm.snap: dispatch-rocm skipped"* ]]
}

@test "a failed dispatch job blocks its artifact" {
  rc_dispatch "dispatch-compat:failure"
  RC_RUN_ID=900 run blockers lilbee-compat-linux-x86_64.snap
  [[ "$output" == *"dispatch-compat failure"* ]]
}

@test "a skipped compat CUDA dispatch blocks the compat CUDA snap" {
  rc_dispatch "dispatch-compat-cuda:skipped"
  RC_RUN_ID=900 run blockers lilbee-compat-linux-x86_64-cu124.snap
  [ "$status" -eq 0 ]
  [[ "$output" == "lilbee-compat-linux-x86_64-cu124.snap: dispatch-compat-cuda skipped"* ]]
}

@test "a dispatch job that succeeded and has no run yet is still awaited" {
  rc_dispatch "dispatch-rocm:success"
  RC_RUN_ID=900 run blockers lilbee-linux-x86_64-rocm.snap
  [ "$status" -eq 0 ]
  [ -z "$output" ]
}

@test "a publisher run that finished without the artifact blocks it" {
  publisher_run publish-flatpak.yml "Publish Flatpak" completed failure
  run blockers lilbee-cuda.flatpakref
  [ "$status" -eq 0 ]
  [[ "$output" == *"publish-flatpak.yml run 55 finished (failure) without it"* ]]
}

@test "a publisher run that finished green without the artifact blocks it too" {
  publisher_run publish-packages.yml "Publish Packages" completed success
  run blockers lilbee-linux-x86_64.snap
  [[ "$output" == *"finished (success) without it"* ]]
}

@test "a publisher run still in progress is awaited" {
  publisher_run publish-flatpak.yml "Publish Flatpak" in_progress ""
  rc_dispatch "dispatch-fanout:success"
  RC_RUN_ID=900 run blockers lilbee.flatpakref
  [ "$status" -eq 0 ]
  [ -z "$output" ]
}

@test "a run of a pull request with the title of a publisher does not count" {
  printf '[{"databaseId":55,"status":"completed","conclusion":"failure","displayTitle":"Publish Flatpak v1.0.0","event":"pull_request"}]\n' \
    > "${FIXTURE}/runs/publish-flatpak.yml.json"
  run blockers lilbee.flatpakref
  [ "$status" -eq 0 ]
  [ -z "$output" ]
}

@test "the publisher runs are listed by the dispatch event" {
  publisher_run publish-flatpak.yml "Publish Flatpak" completed failure
  count_run_lists
  run blockers lilbee.flatpakref
  grep -q -- "--event workflow_dispatch " "${FIXTURE}/run_list.log"
}

# Evaluates the condition of the resolve job for one event, with jq operators.
resolve_runs() {  # event_name run-event conclusion head-branch
  local condition
  condition=$(yq -r '.jobs.resolve.if' "${REPO_ROOT}/.github/workflows/verify-release.yml" \
    | sed -E -e 's/&&/and/g' -e 's/\|\|/or/g' \
      -e "s/startsWith\(([^,]+), ('[^']*')\)/(\1 | startswith(\2))/g" \
      -e "s/'/\"/g" -e 's/github\./$github./g')
  jq -n --arg name "$1" --arg event "$2" --arg conclusion "$3" --arg branch "$4" \
    '{event_name: $name, event: {workflow_run: {event: $event, conclusion: $conclusion,
      head_branch: $branch}}} as $github | '"${condition}"
}

@test "a candidate run starts the verification only when a push started it" {
  [ "$(resolve_runs workflow_dispatch "" "" "")" = true ]
  [ "$(resolve_runs workflow_run push success v1.0.0)" = true ]
  [ "$(resolve_runs workflow_run pull_request success v1.0.0)" = false ]
  [ "$(resolve_runs workflow_run push failure v1.0.0)" = false ]
  [ "$(resolve_runs workflow_run push success main)" = false ]
}

@test "a publisher run for another tag does not count" {
  printf '[{"databaseId":55,"status":"completed","conclusion":"failure","displayTitle":"Publish Flatpak v0.9.9","event":"workflow_dispatch"}]\n' \
    > "${FIXTURE}/runs/publish-flatpak.yml.json"
  run blockers lilbee.flatpakref
  [ "$status" -eq 0 ]
  [ -z "$output" ]
}

@test "an artifact that landed while the verdicts were read is not blocked" {
  publisher_run publish-flatpak.yml "Publish Flatpak" completed success
  echo lilbee.flatpakref > "${FIXTURE}/release_assets"
  run blockers lilbee.flatpakref
  [ "$status" -eq 0 ]
  [ -z "$output" ]
}

@test "only the missing artifact of two is reported" {
  rc_dispatch "dispatch-rocm:skipped" "dispatch-cuda:skipped"
  RC_RUN_ID=900 run blockers lilbee-linux-x86_64-rocm.snap lilbee-linux-x86_64-cu125.snap
  [ "$(echo "${output}" | wc -l | tr -d ' ')" -eq 2 ]
}

@test "an unreadable release candidate is a failed lookup, not a verdict" {
  RC_RUN_ID=901 run blockers lilbee-linux-x86_64-rocm.snap
  [ "$status" -ne 0 ]
}

@test "artifacts of one publish workflow cost one run-list call" {
  count_run_lists
  publisher_run publish-flatpak.yml "Publish Flatpak" completed failure
  run blockers a.flatpakref b.flatpakref c.flatpakref d.flatpakref
  [ "$status" -eq 0 ]
  [ "$(wc -l < "${FIXTURE}/run_list.log" | tr -d ' ')" -eq 1 ]
  [ "$(echo "${output}" | wc -l | tr -d ' ')" -eq 4 ]
  [[ "$output" == *"d.flatpakref: publish-flatpak.yml run 55 finished (failure) without it" ]]
}

@test "a poll costs one run-list call per workflow, whatever the order of the artifacts" {
  count_run_lists
  publisher_run publish-flatpak.yml "Publish Flatpak" completed failure
  publisher_run publish-packages.yml "Publish Packages" in_progress ""
  run blockers lilbee-linux-x86_64.snap a.flatpakref lilbee-linux-x86_64.snap b.flatpakref
  [ "$status" -eq 0 ]
  [ "$(wc -l < "${FIXTURE}/run_list.log" | tr -d ' ')" -eq 2 ]
  [ "${lines[0]}" = "a.flatpakref: publish-flatpak.yml run 55 finished (failure) without it" ]
  [ "${lines[1]}" = "b.flatpakref: publish-flatpak.yml run 55 finished (failure) without it" ]
  [ "${#lines[@]}" -eq 2 ]
}

@test "a workflow with no run is looked up once and each artifact gets its dispatch verdict" {
  count_run_lists
  rc_dispatch "dispatch-fanout:skipped"
  RC_RUN_ID=900 run blockers a.flatpakref b.flatpakref
  [ "$status" -eq 0 ]
  [ "$(wc -l < "${FIXTURE}/run_list.log" | tr -d ' ')" -eq 1 ]
  [ "${#lines[@]}" -eq 2 ]
  [[ "${lines[1]}" == "b.flatpakref: dispatch-fanout skipped"* ]]
}

# Runs the real wait step of verify-release.yml, extracted with yq, from the
# repository root. sleep is stubbed, so a wait that polls again is visible.
# The step gets exactly the env the workflow sets for it, read from the file:
# a ${{ }} expression resolves through workflow_expr, a literal passes as is.
# A key the workflow drops is then missing here too, and the step fails.
WAIT_STEP='.jobs["verify-channel-assets"].steps[] | select(.name == "Every channel artifact reached the release")'

workflow_expr() {  # the value a ${{ }} expression takes in this fixture
  case "$1" in
    "github.token") echo stub ;;
    "needs.resolve.outputs.tag") echo v1.0.0 ;;
    "needs.resolve.outputs.stable") echo true ;;
    "github.event.workflow_run.id") echo "${RC_RUN_ID:-900}" ;;
    "github.repository") echo tobocop2/lilbee ;;
    *) echo "no fixture value for \${{ $1 }}" >&2; return 1 ;;
  esac
}

wait_step() {
  local workflow="${WORKFLOW_FILE:-${REPO_ROOT}/.github/workflows/verify-release.yml}" key value expr
  local -a step_env=()
  yq -r "${WAIT_STEP} | .run" "${workflow}" > "${BATS_TEST_TMPDIR}/wait.sh"
  while IFS= read -r key; do
    value=$(yq -r "${WAIT_STEP} | .env[\"${key}\"]" "${workflow}")
    if [[ "${value}" =~ ^\$\{\{[[:space:]]*(.*[^[:space:]])[[:space:]]*\}\}$ ]]; then
      expr="${BASH_REMATCH[1]}"
      value=$(workflow_expr "${expr}") || return 1
    fi
    step_env+=("${key}=${value}")
  done < <(yq -r "${WAIT_STEP} | .env | keys | .[]" "${workflow}")
  # WAIT_MINUTES stays a test knob: a test that wants a short wait sets it.
  [ -z "${WAIT_MINUTES:-}" ] || step_env+=("WAIT_MINUTES=${WAIT_MINUTES}")
  # A wait that never ends would hang the suite: the third poll stops the step.
  cat > "${FIXTURE}/bin/sleep" <<'STUB'
#!/usr/bin/env bash
echo "$1" >> "${SLEEP_LOG:?SLEEP_LOG is required}"
[ "$(wc -l < "${SLEEP_LOG}")" -lt 3 ] || kill -9 "${PPID}"
STUB
  chmod +x "${FIXTURE}/bin/sleep"
  cd "${REPO_ROOT}"
  # env -i: only the workflow's env and what the runner always provides.
  env -i HOME="${HOME}" PATH="${FIXTURE}/bin:${PATH}" FIXTURE="${FIXTURE}" \
    SLEEP_LOG="${FIXTURE}/sleep.log" GITHUB_REPOSITORY=tobocop2/lilbee \
    "${step_env[@]}" bash "${BATS_TEST_TMPDIR}/wait.sh"
}

@test "the wait step fails at once when the rocm dispatch was skipped" {
  : > "${FIXTURE}/sleep.log"
  rc_dispatch "dispatch-fanout:success" "dispatch-cuda:success" "dispatch-rocm:skipped"
  run wait_step
  [ "$status" -eq 1 ]
  [[ "$output" == *"channel artifacts that cannot arrive"* ]]
  [[ "$output" == *"lilbee-linux-x86_64-rocm.snap: dispatch-rocm skipped"* ]]
  [ ! -s "${FIXTURE}/sleep.log" ]
}

@test "the wait step keeps polling while every publisher can still deliver" {
  : > "${FIXTURE}/sleep.log"
  rc_dispatch "dispatch-fanout:success" "dispatch-cuda:success" "dispatch-rocm:success"
  WAIT_MINUTES=0 run wait_step
  [ "$status" -eq 1 ]
  [[ "$output" == *"still missing after 0m"* ]]
  [[ "$output" != *"cannot arrive"* ]]
}

@test "the wait step loses the blocker verdict when the workflow stops setting REPO" {
  WORKFLOW_FILE="${BATS_TEST_TMPDIR}/verify-release.yml"
  yq "del(${WAIT_STEP} | .env.REPO)" "${REPO_ROOT}/.github/workflows/verify-release.yml" > "${WORKFLOW_FILE}"
  # The mutation must be applied, or the assertions below prove nothing.
  [ "$(yq "${WAIT_STEP} | .env | has(\"REPO\")" "${WORKFLOW_FILE}")" = "false" ]
  : > "${FIXTURE}/sleep.log"
  rc_dispatch "dispatch-fanout:success" "dispatch-cuda:success" "dispatch-rocm:skipped"
  # Without REPO the blockers lookup fails, so the skipped dispatch goes unseen
  # and the step runs to its deadline instead of failing at once.
  WAIT_MINUTES=0 run wait_step
  [ "$status" -eq 1 ]
  [[ "$output" == *"still missing after 0m"* ]]
  [[ "$output" != *"cannot arrive"* ]]
}

# verify-release's own channel check, with no time to wait.
channel_check() {  # tag stable asset...
  local step wf="${REPO_ROOT}/.github/workflows/verify-release.yml" tag="$1" stable="$2"
  shift 2
  printf '%s\n' "$@" > "${FIXTURE}/release_assets"
  step=$(yq -r '.jobs."verify-channel-assets".steps[] | select(.name == "Every channel artifact reached the release") | .run' "${wf}")
  [ -n "${step}" ] || return 2
  mkdir -p "${BATS_TEST_TMPDIR}/tree"
  cp -R "${REPO_ROOT}/scripts" "${REPO_ROOT}/.github" "${BATS_TEST_TMPDIR}/tree/"
  (cd "${BATS_TEST_TMPDIR}/tree" && FIXTURE="${FIXTURE}" PATH="${FIXTURE}/bin:${PATH}" GH_TOKEN=stub \
    REPO=tobocop2/lilbee GITHUB_REPOSITORY=tobocop2/lilbee TAG="${tag}" STABLE="${stable}" \
    RC_RUN_ID="" WAIT_MINUTES=0 bash -c "${step}")
}

SNAPS="lilbee-linux-x86_64.snap lilbee-linux-x86_64-cu125.snap lilbee-linux-x86_64-rocm.snap
  lilbee-compat-linux-x86_64.snap lilbee-compat-linux-x86_64-cu124.snap"

@test "a candidate passes the channel check with its snaps and no Flatpak installer" {
  run channel_check v0.6.900rc1 false ${SNAPS}
  [ "$status" -eq 0 ]
  [[ "$output" != *"flatpakref"* ]]
}

@test "a candidate with a missing snap fails the channel check" {
  run channel_check v0.6.900rc1 false ${SNAPS/lilbee-linux-x86_64-cu125.snap/}
  [ "$status" -eq 1 ]
  [[ "$output" == *"lilbee-linux-x86_64-cu125.snap"* ]]
}

@test "a final release with no Flatpak installer fails the channel check" {
  run channel_check v0.6.900 true ${SNAPS}
  [ "$status" -eq 1 ]
  [[ "$output" == *"lilbee.flatpakref"* ]]
}
