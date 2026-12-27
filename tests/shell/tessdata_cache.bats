#!/usr/bin/env bats
# .github/actions/tessdata-cache keeps the Tesseract language file between runs.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  ACTION="${REPO_ROOT}/.github/actions/tessdata-cache/action.yml"
  WORKFLOWS="${REPO_ROOT}/.github/workflows"
}

# steps workflow job -> one line for each step: its "uses", else its "run".
steps() {
  yq -r ".jobs[\"$2\"].steps[] | (.uses // .run) | sub(\"\n\"; \" \")" "${WORKFLOWS}/$1"
}

# The action must come before the step that runs the unit tests, in every run of the job.
assert_cached_before() {
  local all cache test_line condition
  all="$(steps "$1" "$2")"
  cache="$(grep -n -x -F './.github/actions/tessdata-cache' <<< "${all}" | cut -d: -f1)"
  test_line="$(grep -n -E "$3" <<< "${all}" | head -1 | cut -d: -f1)"
  condition="$(yq -r ".jobs[\"$2\"].steps[] | select(.uses == \"./.github/actions/tessdata-cache\") | .if" "${WORKFLOWS}/$1")"
  [ -n "${cache}" ] && [ -n "${test_line}" ] && [ "${cache}" -lt "${test_line}" ] && [ "${condition}" = "null" ]
}

@test "every job that runs the unit tests caches the language file first" {
  assert_cached_before ci.yml test-shard 'make test-ci'
  assert_cached_before min-versions.yml min-versions 'pytest .* tests/'
  assert_cached_before release.yml test 'make test-ci'
}

@test "the fetch is tried again, and the folder reaches the tests" {
  local script
  script="$(yq -r '.runs.steps[] | select(.env.CACHE_DIR != null) | .run' "${ACTION}" | grep -v -E '^[[:space:]]*(#|$)')"
  # The whole script: a line that is commented out or skipped by another line fails.
  [ "${script}" = 'bash scripts/ci_retry.sh 4 uv run --no-sync python scripts/tessdata.py fetch "${CACHE_DIR}"
echo "LILBEE_TEST_TESSDATA_DIR=${CACHE_DIR}" >> "${GITHUB_ENV}"' ]
}

@test "the steps restore, fetch and then save, and only the save has a condition" {
  run yq -r '.runs.steps[] | .uses // .id // .name' "${ACTION}"
  [ "$output" = "library"$'\n'"actions/cache/restore@v6"$'\n'"Fetch the Tesseract language file"$'\n'"actions/cache/save@v6" ]
  # No status function: a failed fetch skips the save.
  run yq -r '.runs.steps[] | .if' "${ACTION}"
  [ "$output" = "null"$'\n'"null"$'\n'"null"$'\n'"steps.cache.outputs.cache-hit != 'true'" ]
}

@test "restore, fetch and save use one folder and one key for each library version" {
  local folder='${{ runner.temp }}/tessdata-cache'
  local key='tessdata-eng-${{ runner.os }}-${{ steps.library.outputs.version }}'
  run yq -r '.runs.steps[] | .with.path // .env.CACHE_DIR // ""' "${ACTION}"
  [ "$output" = $'\n'"${folder}"$'\n'"${folder}"$'\n'"${folder}" ]
  run yq -r '.runs.steps[] | select(.with.key != null) | .with.key' "${ACTION}"
  [ "$output" = "${key}"$'\n'"${key}" ]
}
