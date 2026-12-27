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

# The action must come before the step that runs the unit tests.
assert_cached_before() {
  local all cache test_line
  all="$(steps "$1" "$2")"
  cache="$(grep -n -x -F './.github/actions/tessdata-cache' <<< "${all}" | cut -d: -f1)"
  test_line="$(grep -n -E "$3" <<< "${all}" | head -1 | cut -d: -f1)"
  [ -n "${cache}" ] && [ -n "${test_line}" ] && [ "${cache}" -lt "${test_line}" ]
}

@test "every job that runs the unit tests caches the language file first" {
  assert_cached_before ci.yml test-shard 'make test-ci'
  assert_cached_before min-versions.yml min-versions 'pytest .* tests/'
  assert_cached_before release.yml test 'make test-ci'
}

@test "the fetch is tried again, and the folder reaches the tests" {
  run yq -r '.runs.steps[] | select(.env.CACHE_DIR != null) | .run' "${ACTION}"
  [[ "$output" == *'bash scripts/ci_retry.sh 4 uv run --no-sync python scripts/tessdata.py fetch "${CACHE_DIR}"'* ]]
  [[ "$output" == *'echo "LILBEE_TEST_TESSDATA_DIR=${CACHE_DIR}" >> "${GITHUB_ENV}"'* ]]
}

@test "the cache is keyed on the library version and saved only after a good fetch" {
  local key='tessdata-eng-${{ runner.os }}-${{ steps.library.outputs.version }}'
  run yq -r '.runs.steps[] | select(.uses == "actions/cache/*") | .with.key' "${ACTION}"
  [ "$output" = "${key}"$'\n'"${key}" ]
  # No status function: a failed fetch skips the save.
  run yq -r '.runs.steps[] | select(.uses == "actions/cache/save@v6") | .if' "${ACTION}"
  [ "$output" = "steps.cache.outputs.cache-hit != 'true'" ]
  run yq -r '.runs.steps[-1].uses' "${ACTION}"
  [ "$output" = "actions/cache/save@v6" ]
}
