#!/usr/bin/env bats
# scripts/release_watch.sh against a stubbed gh CLI. Every leg is a fixture file
# under $FIXTURE/runs, so a scenario is one jq edit away.

bats_require_minimum_version 1.5.0

setup() {
  load helpers
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/scripts/release_watch.sh"
  TAG="v0.6.90b999"
  FIXTURE="${BATS_TEST_TMPDIR}/fx"
  mkdir -p "${FIXTURE}/runs" "${FIXTURE}/attempts" "${FIXTURE}/conclusions" "${FIXTURE}/bin"

  : > "${FIXTURE}/actions.log"
  echo "[]" > "${FIXTURE}/empty.json"
  echo false > "${FIXTURE}/prerelease"

  # The release candidate that dispatched the legs: green, nothing to heal.
  echo 1 > "${FIXTURE}/attempts/900"
  echo success > "${FIXTURE}/conclusions/900"
  rc_jobs "build-binaries (ubuntu):success" "smoke-wheels (ubuntu-latest):success" "smoke-pip-install (ubuntu-latest):success"
  # The tag still points at the commit the candidate built.
  mkdir -p "${FIXTURE}/heads" "${FIXTURE}/commits"
  echo "${TAG} built" > "${FIXTURE}/heads/900"
  echo built > "${FIXTURE}/commits/${TAG}"

  cp "${BATS_TEST_DIRNAME}/stubs/gh" "${FIXTURE}/bin/gh"
  chmod +x "${FIXTURE}/bin/gh"
  stub_curl 22   # the version is not on PyPI unless a test says otherwise

  # A virtual clock. `date +%s` reads it and `sleep` advances it, so a poll loop
  # runs its passes instantly and deterministically instead of against wall time.
  echo 1000000 > "${FIXTURE}/clock"
  cat > "${FIXTURE}/bin/date" <<'CLOCK'
#!/usr/bin/env bash
[ "${1:-}" = "+%s" ] && { cat "${FIXTURE}/clock"; exit 0; }
exec /bin/date "$@"
CLOCK
  cat > "${FIXTURE}/bin/sleep" <<'CLOCK'
#!/usr/bin/env bash
echo $(( $(cat "${FIXTURE}/clock") + ${1:-0} )) > "${FIXTURE}/clock"
CLOCK
  chmod +x "${FIXTURE}/bin/date" "${FIXTURE}/bin/sleep"

  local i=1
  while IFS='|' read -r file label; do
    make_leg "${file}" "${label}" "$((100 + i))" success
    i=$((i + 1))
  done <<'LEGS'
publish.yml|Publish to PyPI
publish-packages.yml|Publish Packages
publish-cuda-packages.yml|Publish CUDA Packages
publish-rocm-packages.yml|Publish ROCm Packages
publish-compat-packages.yml|Publish compat packages
publish-docker.yml|Publish Docker Image
publish-flatpak.yml|Publish Flatpak
verify-release.yml|Verify release
publish-compat-cuda-packages.yml|Publish compat CUDA packages
LEGS
  add_compat_cuda_image_run
}

make_leg() {  # file  label  run-id  conclusion
  printf '[{"databaseId":%d,"status":"completed","conclusion":"%s","displayTitle":"%s %s"}]\n' \
    "$3" "$4" "$2" "${TAG}" > "${FIXTURE}/runs/$1.json"
  echo 1 > "${FIXTURE}/attempts/$3"
}

# The compat-cuda image is a second run of the Docker workflow, titled with its variant.
add_compat_cuda_image_run() {
  jq -c --arg title "Publish Docker Image ${TAG} (compat-cuda)" \
    '. + [{databaseId: 110, status: "completed", conclusion: "success", displayTitle: $title}]' \
    "${FIXTURE}/runs/publish-docker.yml.json" > "${FIXTURE}/t"
  mv "${FIXTURE}/t" "${FIXTURE}/runs/publish-docker.yml.json"
  echo 1 > "${FIXTURE}/attempts/110"
}

fail_run() {  # file  run-id
  jq -c --argjson id "$2" 'map(if .databaseId == $id then .conclusion = "failure" else . end)' \
    "${FIXTURE}/runs/$1.json" > "${FIXTURE}/t"
  mv "${FIXTURE}/t" "${FIXTURE}/runs/$1.json"
}

drop_run() {  # file  run-id
  jq -c --argjson id "$2" 'map(select(.databaseId != $id))' "${FIXTURE}/runs/$1.json" > "${FIXTURE}/t"
  mv "${FIXTURE}/t" "${FIXTURE}/runs/$1.json"
}

set_conclusion() {  # file  conclusion
  jq -c --arg c "$2" 'map(.conclusion = $c)' "${FIXTURE}/runs/$1.json" > "${FIXTURE}/t"
  mv "${FIXTURE}/t" "${FIXTURE}/runs/$1.json"
}

stub_curl() {  # exit-code
  printf '#!/usr/bin/env bash\nexit %s\n' "$1" > "${FIXTURE}/bin/curl"
  chmod +x "${FIXTURE}/bin/curl"
}

watch() {
  FIXTURE="${FIXTURE}" \
  GITHUB_STEP_SUMMARY="${FIXTURE}/summary.md" \
  GH_TOKEN=stub REPO=tobocop2/lilbee TAG="${TAG}" RC_RUN_ID="${RC_RUN_ID-900}" \
  DRY_RUN="${DRY_RUN:-false}" MAX_ATTEMPTS=2 POLL_SECONDS=60 \
  APPEAR_MINUTES="${APPEAR_MINUTES:-0}" WATCH_MINUTES="${WATCH_MINUTES:-5}" \
  PATH="${FIXTURE}/bin:${PATH}" \
    bash "${SCRIPT}"
}

dispatch_log() { cat "${FIXTURE}/actions.log"; }
summary() { cat "${FIXTURE}/summary.md"; }

@test "every leg green and the release promoted: exits 0 and touches nothing" {
  run watch
  [ "$status" -eq 0 ]
  [ ! -s "${FIXTURE}/actions.log" ]
  run summary
  [[ "$output" == *"Every channel published"* ]]
}

@test "a leg that failed on its first attempt is rerun and heals" {
  set_conclusion publish-packages.yml failure
  run watch
  [ "$status" -eq 0 ]
  run dispatch_log
  [[ "$output" == *"rerun 102"* ]]
}

@test "the compat CUDA fan-out is a watched leg that heals like the others" {
  set_conclusion publish-compat-cuda-packages.yml failure
  run watch
  [ "$status" -eq 0 ]
  run dispatch_log
  [[ "$output" == *"rerun 109"* ]]
}

@test "a leg already at the attempt bound is called a defect, not rerun again" {
  set_conclusion publish-flatpak.yml failure
  echo 2 > "${FIXTURE}/attempts/107"
  run watch
  [ "$status" -eq 1 ]
  [ ! -s "${FIXTURE}/actions.log" ]
  run summary
  [[ "$output" == *"failed on attempt 2"* ]]
}

@test "a rerun that fails again stops at the bound" {
  set_conclusion publish-docker.yml failure
  touch "${FIXTURE}/no_heal_106"
  run watch
  [ "$status" -eq 1 ]
  [ "$(grep -c 'rerun 106' "${FIXTURE}/actions.log")" -eq 1 ]
}

@test "a leg whose dispatch was lost is dispatched again exactly once" {
  rm "${FIXTURE}/runs/publish-docker.yml.json"
  run watch
  [ "$status" -eq 1 ]
  [ "$(grep -cx 'dispatch publish-docker.yml' "${FIXTURE}/actions.log")" -eq 1 ]
}

@test "the compat CUDA image run is watched and rerun like any other leg" {
  fail_run publish-docker.yml 110
  run watch
  [ "$status" -eq 0 ]
  [ "$(dispatch_log)" = "rerun 110" ]
  run summary
  [[ "$output" == *"| publish-docker.yml (compat-cuda) | green |"* ]]
}

@test "a lost compat CUDA image dispatch is issued again with its variant" {
  drop_run publish-docker.yml 110
  run watch
  [ "$status" -eq 1 ]
  [ "$(dispatch_log)" = "dispatch publish-docker.yml variant=compat-cuda" ]
}

@test "an off-scheme rc tag is not dispatched a compat CUDA image it never had" {
  TAG="v0.6.90b999-rc1"
  local i=1 file label
  while IFS='|' read -r file label; do
    make_leg "${file}" "${label}" "$((100 + i))" success
    i=$((i + 1))
  done <<'LEGS'
publish.yml|Publish to PyPI
publish-packages.yml|Publish Packages
publish-cuda-packages.yml|Publish CUDA Packages
publish-rocm-packages.yml|Publish ROCm Packages
publish-compat-packages.yml|Publish compat packages
publish-docker.yml|Publish Docker Image
publish-flatpak.yml|Publish Flatpak
verify-release.yml|Verify release
publish-compat-cuda-packages.yml|Publish compat CUDA packages
LEGS
  echo "${TAG} built" > "${FIXTURE}/heads/900"
  echo built > "${FIXTURE}/commits/${TAG}"
  run watch
  [ "$status" -eq 0 ]
  [ ! -s "${FIXTURE}/actions.log" ]
  run summary
  [[ "$output" != *"compat-cuda)"* ]]
}

@test "every publisher the release dispatches is in the watch table" {
  local dispatched watched file variant
  # "<file> <variant>" for each dispatch, with continuation lines joined.
  dispatched=$(cat "${REPO_ROOT}/.github/workflows/release-candidate.yml" \
      "${REPO_ROOT}/.github/actions/fanout-packaging/action.yml" \
    | sed -e ':a' -e '/\\$/{N;s/\\\n//;ba' -e '}' \
    | grep -o 'gh workflow run publish[a-z-]*\.yml.*' \
    | sed -E 's/^gh workflow run ([^ ]+)(.*variant=([a-z-]+))?.*$/\1 \3/')
  watched=$(sed -n "/^LEGS='/,/'\$/p; /^  *LEGS+=/p" "${SCRIPT}")
  [ "$(wc -l <<< "${dispatched}")" -ge 9 ]
  while read -r file variant; do
    if [ -n "${variant}" ]; then
      grep -q "${file}|[^|]*|yes|${variant}" <<< "${watched}" || { echo "${file} ${variant}" >&2; return 1; }
    else
      grep -Eq "(^|')${file}\|" <<< "${watched}" || { echo "${file}" >&2; return 1; }
    fi
  done <<< "${dispatched}"
}

# The candidate used both attempts, so the watch reads the legs, and publish.yml never appeared.
lost_publish_after() {  # candidate-conclusion  rc_jobs entries...
  echo 2 > "${FIXTURE}/attempts/900"
  echo "$1" > "${FIXTURE}/conclusions/900"
  shift
  rc_jobs "$@"
  rm "${FIXTURE}/runs/publish.yml.json"
  run watch
}

assert_publish_not_dispatched() {
  [ "$status" -eq 1 ]
  [ ! -s "${FIXTURE}/actions.log" ]
  [[ "$(summary)" == *"the release smoke checks did not all pass"* ]]
}

@test "a publish leg that a failed smoke check gated is not dispatched in its place" {
  lost_publish_after failure "smoke-wheels (ubuntu-latest):success" "smoke-pip-install (ubuntu-latest):failure"
  assert_publish_not_dispatched
}

@test "one failed cell of a smoke check keeps the publish from starting" {
  lost_publish_after failure "smoke-wheels (ubuntu-latest):success" \
    "smoke-pip-install (ubuntu-latest):success" "smoke-pip-install (windows-latest):failure"
  assert_publish_not_dispatched
}

@test "a publish is not started when a build failure skipped the smoke checks" {
  lost_publish_after failure "build-default-wheels:failure" "smoke-wheels:skipped" "smoke-pip-install:skipped"
  assert_publish_not_dispatched
}

@test "a publish is not started when one of the two smoke checks was skipped" {
  lost_publish_after failure "smoke-wheels:skipped" "smoke-pip-install (ubuntu-latest):success"
  assert_publish_not_dispatched
}

@test "a publish is not started when a person cancelled a smoke check" {
  lost_publish_after cancelled "smoke-wheels (ubuntu-latest):success" "smoke-pip-install (ubuntu-latest):cancelled:user"
  assert_publish_not_dispatched
}

@test "a publish is not started when the candidate has no smoke check" {
  lost_publish_after failure "build-cuda (ubuntu):failure"
  assert_publish_not_dispatched
}

@test "a publish is not started when the candidate's jobs cannot be read" {
  touch "${FIXTURE}/fail_api"
  rm "${FIXTURE}/runs/publish.yml.json"
  run watch
  assert_publish_not_dispatched
}

@test "a watch started by hand has no checks to read and issues a lost dispatch" {
  rm "${FIXTURE}/runs/publish.yml.json"
  touch "${FIXTURE}/fail_api"  # no run id: a read of the checks cannot succeed
  RC_RUN_ID="" run watch
  [ "$(grep -c 'dispatch publish.yml' "${FIXTURE}/actions.log")" -eq 1 ]
}

@test "a lost dispatch is issued again when the failed cell is not a smoke check" {
  lost_publish_after failure "build-cuda (ubuntu):failure" \
    "smoke-wheels (ubuntu-latest):success" "smoke-pip-install (ubuntu-latest):success"
  run dispatch_log
  [[ "$output" == *"dispatch publish.yml"* ]]
}

@test "a state folder that cannot be removed keeps the exit code of a pass" {
  stub_failing_rm "${BATS_TEST_TMPDIR}/failrm"
  PATH="${BATS_TEST_TMPDIR}/failrm:${PATH}"
  run --separate-stderr watch
  [ "$status" -eq 0 ]
  [[ "$stderr" == *"could not remove"* ]]
}

@test "a state folder that cannot be removed keeps the exit code of a defect" {
  set_conclusion publish-flatpak.yml failure
  echo 2 > "${FIXTURE}/attempts/107"
  stub_failing_rm "${BATS_TEST_TMPDIR}/failrm"
  PATH="${BATS_TEST_TMPDIR}/failrm:${PATH}"
  run --separate-stderr watch
  [ "$status" -eq 1 ]
  [[ "$stderr" == *"could not remove"* ]]
}

@test "a re-dispatched leg that lands is green" {
  cp "${FIXTURE}/runs/publish-docker.yml.json" "${FIXTURE}/appear_on_dispatch"
  rm "${FIXTURE}/runs/publish-docker.yml.json"
  run watch
  [ "$status" -eq 0 ]
}

@test "verify-release is never re-dispatched, because a dispatched copy cannot promote" {
  rm "${FIXTURE}/runs/verify-release.yml.json"
  run watch
  [ "$status" -eq 1 ]
  run dispatch_log
  [[ "$output" != *"verify-release.yml"* ]]
}

@test "while the candidate is still healing the watcher defers and changes nothing" {
  rc_jobs "cell-a:failure" "cell-b:failure" "cell-c:failure"
  set_conclusion publish-packages.yml failure
  run watch
  [ "$status" -eq 0 ]
  [ ! -s "${FIXTURE}/actions.log" ]
  run summary
  [[ "$output" == *"release-selfheal owns this"* ]]
}

@test "a candidate whose tag moved is not deferred to, and is named as stale" {
  rc_jobs "cell-a:failure" "cell-b:failure"
  echo moved > "${FIXTURE}/commits/${TAG}"
  run watch
  [ "$status" -eq 0 ]
  [ ! -s "${FIXTURE}/actions.log" ]
  [[ "$output" == *"candidate 900 is stale"* ]]
  [[ "$output" == *"built built"* ]]
  [[ "$output" == *"points at moved"* ]]
  run summary
  [[ "$output" != *"release-selfheal owns this"* ]]
  [[ "$output" == *"| publish.yml | green |"* ]]
}

@test "a candidate whose tag cannot be read is watched, never reported as every channel published" {
  rc_jobs "cell-a:failure"
  rm "${FIXTURE}/commits/${TAG}"
  run watch
  [ "$status" -eq 1 ]
  [[ "$output" == *"cannot tell which commit"* ]]
  run summary
  [[ "$output" != *"release-selfheal owns this"* ]]
  [[ "$output" == *"| (candidate) | unknown |"* ]]
}

@test "a candidate cell cancelled by its own time limit counts as a failed cell" {
  rc_jobs "build-binaries (compat-windows):cancelled:timeout"
  set_conclusion publish-packages.yml failure
  run watch
  [ "$status" -eq 0 ]
  [ ! -s "${FIXTURE}/actions.log" ]
  run summary
  [[ "$output" == *"release-selfheal owns this"* ]]
  [[ "$output" == *"1 dropped cell(s)"* ]]
}

@test "a candidate whose annotations cannot be read is not read as clean" {
  rc_jobs "build-binaries (compat-windows):cancelled:timeout"
  touch "${FIXTURE}/fail_annotations"
  run watch
  [ "$status" -eq 1 ]
  [[ "$output" == *"could not read candidate"* ]]
  run summary
  [[ "$output" != *"release-selfheal owns this"* ]]
  [[ "$output" != *"Every channel published"* ]]
  [[ "$output" == *"| (candidate) | unknown |"* ]]
}

@test "a candidate already at the attempt bound is watched rather than deferred to" {
  echo 2 > "${FIXTURE}/attempts/900"
  rc_jobs "cell-a:failure"
  run watch
  [ "$status" -eq 0 ]
}

@test "a red publish.yml whose version is live on PyPI spends no retry" {
  set_conclusion publish.yml failure
  stub_curl 0
  run watch
  [ "$status" -eq 0 ]
  [ ! -s "${FIXTURE}/actions.log" ]
  run summary
  [[ "$output" == *"is live on PyPI"* ]]
}

@test "every leg green but an unpromoted release is still a failure" {
  echo true > "${FIXTURE}/prerelease"
  run watch
  [ "$status" -eq 1 ]
  run summary
  [[ "$output" == *"is not promoted"* ]]
}

@test "a cancelled leg is reported, not rerun" {
  set_conclusion publish-cuda-packages.yml cancelled
  run watch
  [ "$status" -eq 1 ]
  [ ! -s "${FIXTURE}/actions.log" ]
  run summary
  [[ "$output" == *"concluded cancelled"* ]]
}

@test "a leg still running when the budget runs out is reported unsettled" {
  jq -c 'map(.status = "in_progress")' "${FIXTURE}/runs/publish-packages.yml.json" > "${FIXTURE}/t"
  mv "${FIXTURE}/t" "${FIXTURE}/runs/publish-packages.yml.json"
  run watch
  [ "$status" -eq 1 ]
  run summary
  [[ "$output" == *"unsettled"* ]]
}

@test "dry run reports what it would do and issues nothing" {
  set_conclusion publish-packages.yml failure
  DRY_RUN=true run watch
  [ "$status" -eq 1 ]
  [ ! -s "${FIXTURE}/actions.log" ]
  run summary
  [[ "$output" == *"would rerun"* ]]
}

@test "two legs whose dispatch was lost are re-dispatched in the same pass" {
  rm "${FIXTURE}/runs/publish-docker.yml.json" "${FIXTURE}/runs/publish-cuda-packages.yml.json"
  APPEAR_MINUTES=20 WATCH_MINUTES=60 run watch
  [ "$status" -eq 1 ]
  [ "$(grep -cx 'dispatch publish-docker.yml' "${FIXTURE}/actions.log")" -eq 1 ]
  [ "$(grep -c 'dispatch publish-cuda-packages.yml' "${FIXTURE}/actions.log")" -eq 1 ]
}

@test "a failing run list leaves the leg pending and dispatches nothing" {
  rm "${FIXTURE}/runs/publish-docker.yml.json"
  touch "${FIXTURE}/fail_run_list"
  run watch
  [ "$status" -eq 1 ]
  [ ! -s "${FIXTURE}/actions.log" ]
  run summary
  [[ "$output" == *"unsettled"* ]]
}

@test "an unreadable candidate is watched, but never reported as every channel published" {
  touch "${FIXTURE}/fail_api"
  run watch
  [ "$status" -eq 1 ]
  [[ "$output" == *"could not read candidate"* ]]
  run summary
  [[ "$output" != *"release-selfheal owns this"* ]]
  [[ "$output" != *"Every channel published"* ]]
  [[ "$output" == *"| (candidate) | unknown |"* ]]
}

candidate_release() {  # every leg ran for a release candidate, which stays a pre-release
  TAG="v0.6.900rc1"
  local i=1 file label
  while IFS='|' read -r file label; do
    make_leg "${file}" "${label}" "$((100 + i))" success
    i=$((i + 1))
  done <<'LEGS'
publish.yml|Publish to PyPI
publish-packages.yml|Publish Packages
publish-cuda-packages.yml|Publish CUDA Packages
publish-rocm-packages.yml|Publish ROCm Packages
publish-compat-packages.yml|Publish compat packages
publish-docker.yml|Publish Docker Image
publish-flatpak.yml|Publish Flatpak
verify-release.yml|Verify release
publish-compat-cuda-packages.yml|Publish compat CUDA packages
LEGS
  add_compat_cuda_image_run
  echo "${TAG} built" > "${FIXTURE}/heads/900"
  echo built > "${FIXTURE}/commits/${TAG}"
  echo true > "${FIXTURE}/prerelease"
}

@test "a release candidate watches every leg and passes as a pre-release" {
  candidate_release
  run watch
  [ "$status" -eq 0 ]
  [ ! -s "${FIXTURE}/actions.log" ]
  [ "$(grep -c '| green | run ' "${FIXTURE}/summary.md")" = 10 ]
  run summary
  [[ "$output" == *"v0.6.900rc1 stays a pre-release |"* ]]
}

@test "a release candidate reruns a failed Flatpak leg" {
  candidate_release
  set_conclusion publish-flatpak.yml failure
  run watch
  [ "$status" -eq 0 ]
  run dispatch_log
  [[ "$output" == *"rerun 107"* ]]
}

@test "a release candidate that was marked latest is red" {
  candidate_release
  echo false > "${FIXTURE}/prerelease"
  run watch
  [ "$status" -eq 1 ]
  run summary
  [[ "$output" == *"must stay a pre-release"* ]]
}

@test "a release candidate still reruns a failed npm leg" {
  candidate_release
  set_conclusion publish-packages.yml failure
  run watch
  grep -q 'rerun 102' "${FIXTURE}/actions.log"
}
