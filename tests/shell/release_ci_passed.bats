#!/usr/bin/env bats
# scripts/release_ci_passed.sh: a release skips its own lint and test only when
# CI tested this exact commit, not when CI passed by skipping every job.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/scripts/release_ci_passed.sh"
  FIXTURE="${BATS_TEST_TMPDIR}/fx"
  mkdir -p "${FIXTURE}/bin" "${FIXTURE}/jobs"
  cp "${BATS_TEST_DIRNAME}/stubs/gh-ci-runs" "${FIXTURE}/bin/gh"
  chmod +x "${FIXTURE}/bin/gh"
  printf '#!/usr/bin/env bash\necho "$1" >> "${FIXTURE}/slept"\n' > "${FIXTURE}/bin/sleep"
  chmod +x "${FIXTURE}/bin/sleep"
  echo abc123 > "${FIXTURE}/sha"
  echo '{"workflow_runs":[]}' > "${FIXTURE}/runs.json"
}

# runs id:conclusion ...
runs() {
  local entry out=""
  for entry in "$@"; do
    out="${out}${out:+,}{\"id\":${entry%%:*},\"conclusion\":\"${entry#*:}\"}"
  done
  printf '{"workflow_runs":[%s]}\n' "${out}" > "${FIXTURE}/runs.json"
}

# A run that has not ended; the next read gives id:conclusion.
pending_then() {  # status id:conclusion
  printf '{"workflow_runs":[{"id":%s,"status":"%s","conclusion":null}]}\n' "${2%%:*}" "$1" \
    > "${FIXTURE}/runs.json"
  printf '{"workflow_runs":[{"id":%s,"status":"completed","conclusion":"%s"}]}\n' \
    "${2%%:*}" "${2#*:}" > "${FIXTURE}/runs.next.json"
}

# jobs run_id name:conclusion ...
jobs() {
  local id="$1" entry out=""
  shift
  for entry in "$@"; do
    out="${out}${out:+,}{\"name\":\"${entry%%:*}\",\"conclusion\":\"${entry#*:}\"}"
  done
  printf '{"jobs":[%s]}\n' "${out}" > "${FIXTURE}/jobs/${id}.json"
}

passed() {
  FIXTURE="${FIXTURE}" PATH="${FIXTURE}/bin:${PATH}" bash "${SCRIPT}" tobocop2/lilbee v1.2.3
}

@test "a successful run that linted and tested the commit passes" {
  runs 7:success
  jobs 7 changes:success lint:success "test-shard (ubuntu-latest, 3.12, 1)":success ci-result:success
  run passed
  [ "$status" -eq 0 ]
  [ "${lines[-1]}" = "ci_passed=true" ]
}

@test "a successful run that skipped every job does not pass" {
  runs 7:success
  jobs 7 changes:success lint:skipped "test-shard":skipped ci-result:success
  run passed
  [ "$status" -eq 0 ]
  [ "${lines[-1]}" = "ci_passed=false" ]
}

@test "a run that linted the commit and ran no test shard does not pass" {
  runs 7:success
  jobs 7 changes:success lint:success workflow-tests:success test-shard:skipped ci-result:success
  run passed
  [ "$status" -eq 0 ]
  [ "${lines[-1]}" = "ci_passed=false" ]
}

@test "a run that ran a test shard and skipped lint does not pass" {
  runs 7:success
  jobs 7 changes:success lint:skipped "test-shard (ubuntu-latest, 3.12, 1)":success ci-result:success
  run passed
  [ "$status" -eq 0 ]
  [ "${lines[-1]}" = "ci_passed=false" ]
}

@test "a run with no successful test shard does not pass" {
  local conclusion
  runs 7:success
  for conclusion in failure skipped cancelled; do
    jobs 7 changes:success lint:success "test-shard (ubuntu-latest, 3.12, 1)":"${conclusion}" ci-result:success
    run passed
    [ "${lines[-1]}" = "ci_passed=false" ] || { echo "${conclusion}: ${output}" >&2; return 1; }
  done
}

@test "a skipped run beside a tested one still passes" {
  runs 7:success 8:success
  jobs 7 changes:success lint:skipped ci-result:success
  jobs 8 changes:success lint:success "test-shard (ubuntu-latest, 3.12, 1)":success ci-result:success
  run passed
  [ "${lines[-1]}" = "ci_passed=true" ]
}

@test "a tested pull request run does not pass, running or finished" {
  local status_of
  for status_of in completed in_progress; do
    printf '{"workflow_runs":[{"id":7,"event":"pull_request","status":"%s","conclusion":"success"}]}\n' \
      "${status_of}" > "${FIXTURE}/runs.json"
    jobs 7 changes:success lint:success "test-shard (ubuntu-latest, 3.12, 1)":success ci-result:success
    run passed
    [ "${lines[-1]}" = "ci_passed=false" ] || { echo "${status_of}: ${output}" >&2; return 1; }
    [ ! -f "${FIXTURE}/slept" ]
  done
}

@test "a tested push run beside a pull request run passes" {
  echo '{"workflow_runs":[{"id":7,"event":"pull_request","conclusion":"success"},{"id":8,"event":"push","conclusion":"success"}]}' \
    > "${FIXTURE}/runs.json"
  jobs 8 changes:success lint:success "test-shard (ubuntu-latest, 3.12, 1)":success ci-result:success
  run passed
  [ "${lines[-1]}" = "ci_passed=true" ]
}

@test "a failed run does not pass" {
  runs 7:failure
  jobs 7 lint:success "test-shard (ubuntu-latest, 3.12, 1)":failure
  run passed
  [ "${lines[-1]}" = "ci_passed=false" ]
}

@test "no run for the commit does not pass" {
  run passed
  [ "$status" -eq 0 ]
  [ "${lines[-1]}" = "ci_passed=false" ]
}

@test "a ref that does not resolve does not pass" {
  rm "${FIXTURE}/sha"
  run passed
  [ "$status" -eq 0 ]
  [ "${lines[-1]}" = "ci_passed=false" ]
}

@test "a job list that cannot be read does not pass" {
  runs 7:success
  run passed
  [ "$status" -eq 0 ]
  [ "${lines[-1]}" = "ci_passed=false" ]
}

@test "the verdict is the only line on stdout, the step output it writes" {
  runs 7:success
  jobs 7 lint:success "test-shard (ubuntu-latest, 3.12, 1)":success
  out=$(passed 2>/dev/null)
  [ "${out}" = "ci_passed=true" ]
}

@test "a queued or running run is waited for and its result counts" {
  local status
  for status in queued in_progress waiting pending requested; do
    pending_then "${status}" 7:success
    jobs 7 lint:success "test-shard (ubuntu-latest, 3.12, 1)":success
    : > "${FIXTURE}/slept"
    run passed
    [ "${lines[-1]}" = "ci_passed=true" ] || { echo "${status}: ${output}" >&2; return 1; }
    [ "$(cat "${FIXTURE}/slept")" = 60 ]
  done
}

@test "a finished run that passes ends the wait for another run" {
  printf '{"workflow_runs":[{"id":6,"status":"queued","conclusion":null},'\
'{"id":7,"status":"completed","conclusion":"success"}]}\n' > "${FIXTURE}/runs.json"
  jobs 7 lint:success "test-shard (ubuntu-latest, 3.12, 1)":success
  run passed
  [ "${lines[-1]}" = "ci_passed=true" ]
  [ ! -e "${FIXTURE}/slept" ]
}

@test "a waited run that fails or is cancelled does not pass" {
  local conclusion
  for conclusion in failure cancelled; do
    pending_then in_progress "7:${conclusion}"
    jobs 7 lint:success "test-shard (ubuntu-latest, 3.12, 1)":success
    run passed
    [ "${lines[-1]}" = "ci_passed=false" ] || { echo "${conclusion}: ${output}" >&2; return 1; }
  done
}

@test "the wait ends after CI_WAIT_MINUTES" {
  pending_then queued 7:success
  rm "${FIXTURE}/runs.next.json"
  CI_WAIT_MINUTES=0 run passed
  [ "$status" -eq 0 ]
  [ "${lines[-1]}" = "ci_passed=false" ]
  [ ! -e "${FIXTURE}/slept" ]
}

@test "a commit with no run at all is not waited for" {
  run passed
  [ "${lines[-1]}" = "ci_passed=false" ]
  [ ! -e "${FIXTURE}/slept" ]
}

@test "a narrowed or forced build does not wait for CI" {
  run yq -r '.jobs.gate.steps[] | select(.id == "check") | .env.CI_WAIT_MINUTES' \
    "${REPO_ROOT}/.github/workflows/release.yml"
  [ "$output" = "\${{ (inputs.only_asset != '' || inputs.skip_tests) && '0' || '240' }}" ]
  # The job outlives the wait.
  [ "$(yq -r '.jobs.gate."timeout-minutes"' "${REPO_ROOT}/.github/workflows/release.yml")" -gt 240 ]
}

@test "the release gate asks this script" {
  # Run the real step body against a sentinel script, so a comment that names
  # the script does not pass.
  work="${BATS_TEST_TMPDIR}/work"
  mkdir -p "${work}/scripts"
  printf '#!/usr/bin/env bash\necho "ci_passed=sentinel"\n' > "${work}/scripts/release_ci_passed.sh"
  yq -r '.jobs.gate.steps[] | select(.id == "check") | .run' "${REPO_ROOT}/.github/workflows/release.yml" > "${work}/step.sh"
  : > "${work}/out"
  cd "${work}"
  GITHUB_OUTPUT="${work}/out" GITHUB_REPOSITORY=tobocop2/lilbee REF=v1.0.0 run bash step.sh
  [ "$status" -eq 0 ]
  [ "$(cat "${work}/out")" = "ci_passed=sentinel" ]
}
