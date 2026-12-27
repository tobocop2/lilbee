#!/usr/bin/env bats
# The engine pin sync fails when the last finished sync run of the engine fork did not succeed.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/scripts/check_fork_sync.sh"
  WORKFLOW="${REPO_ROOT}/.github/workflows/engine-pin-sync.yml"
  STUBS="${BATS_TEST_TMPDIR}/stubs"
  ASKED="${BATS_TEST_TMPDIR}/asked"
  mkdir -p "${STUBS}"
  printf '#!/bin/sh\necho "$2" > "%s"\nprintf "%%s\\n" "${GH_REPLY}"\nexit "${GH_STATUS:-0}"\n' "${ASKED}" \
    > "${STUBS}/gh"
  chmod +x "${STUBS}/gh"
  PATH="${STUBS}:${PATH}"
}

@test "a successful last sync passes" {
  GH_REPLY="success https://example.test/run/1" run bash "${SCRIPT}"
  [ "${status}" -eq 0 ]
  [[ "${output}" == *"succeeded: https://example.test/run/1"* ]]
  [ "$(cat "${ASKED}")" = "repos/tobocop2/llama.cpp/actions/workflows/sync-upstream.yml/runs?status=completed&per_page=100" ]
}

@test "a newer run of a pull request does not hide a failed sync" {
  printf '%s\n' '{"workflow_runs": [{"event": "pull_request", "conclusion": "success", "html_url": "pr"},' \
    '{"event": "schedule", "conclusion": "failure", "html_url": "sync"}]}' > "${BATS_TEST_TMPDIR}/runs.json"
  printf '#!/bin/sh\njq -r "$4" "%s"\n' "${BATS_TEST_TMPDIR}/runs.json" > "${STUBS}/gh"
  run bash "${SCRIPT}"
  [ "${status}" -eq 1 ]
  [[ "${output}" == *"ended 'failure'"*"sync"* ]]
}

@test "a failed last sync fails and names the run" {
  GH_REPLY="failure https://example.test/run/2" run bash "${SCRIPT}"
  [ "${status}" -eq 1 ]
  [[ "${output}" == *"::error::"*"ended 'failure'"*"https://example.test/run/2"* ]]
}

@test "a cancelled last sync fails" {
  GH_REPLY="cancelled https://example.test/run/3" run bash "${SCRIPT}"
  [ "${status}" -eq 1 ]
  [[ "${output}" == *"ended 'cancelled'"* ]]
}

@test "a list with no finished run fails" {
  GH_REPLY="null null" run bash "${SCRIPT}"
  [ "${status}" -eq 1 ]
  [[ "${output}" == *"ended 'null'"* ]]
}

@test "a run list that cannot be read fails" {
  GH_REPLY="" GH_STATUS=1 run bash "${SCRIPT}"
  [ "${status}" -ne 0 ]
  [[ "${output}" != *"succeeded"* ]]
}

@test "the pin sync runs the check as its last step, with a token" {
  [ "$(yq -r '.jobs.bump.steps[-1].run' "${WORKFLOW}")" = "bash scripts/check_fork_sync.sh" ]
  [ "$(yq -r '.jobs.bump.steps[-1].env.GH_TOKEN' "${WORKFLOW}")" = '${{ github.token }}' ]
  [ "$(yq -r '.jobs.bump.steps[-1].if' "${WORKFLOW}")" = "null" ]
  [ "$(yq -r '.jobs.bump.steps[-1]."continue-on-error"' "${WORKFLOW}")" = "null" ]
}
