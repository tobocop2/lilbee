#!/usr/bin/env bats
# scripts/release_new_user_run.sh with a stubbed uv, tmux and package managers.

bats_require_minimum_version 1.5.0

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/scripts/release_new_user_run.sh"
  BIN="${BATS_TEST_TMPDIR}/bin"
  CALLS="${BATS_TEST_TMPDIR}/calls"
  EXE="${BATS_TEST_TMPDIR}/lilbee"
  mkdir -p "${BIN}"
  printf '#!/bin/sh\n' >"${EXE}"
  chmod +x "${EXE}"
  # Only these tools are on PATH, so the machine's own tmux never answers for the stub.
  for tool in bash uname; do
    ln -s "$(command -v "${tool}")" "${BIN}/${tool}"
  done
}

# A stub command that records its name, its arguments and the variables of the run.
stub() {  # name [exit-code]
  cat >"${BIN}/$1" <<STUB
#!/usr/bin/env bash
echo "$1 \$*" >>"${CALLS}"
echo "env \${LILBEE_E2E_INSTALL:-} \${LILBEE_E2E_FROZEN:-} \${LILBEE_E2E_SCENARIO:-} \${LILBEE_E2E_OUT:-} \${LANG:-}" >>"${CALLS}"
exit ${2:-0}
STUB
  chmod +x "${BIN}/$1"
}

run_script() {
  run env -u LANG "PATH=${BIN}" RUNNER_OS="${RUNNER_OS_FOR_TEST:-Linux}" bash "${SCRIPT}" "$@"
}

@test "it runs the new-user scenario on the executable and keeps the evidence" {
  stub uv
  stub tmux
  run_script "${EXE}" evidence
  [ "${status}" -eq 0 ]
  grep -qx "uv run --extra providers pytest tests/e2e/test_scenarios_run.py --no-cov -p no:randomly -q" "${CALLS}"
  grep -qx "env frozen ${EXE} new-user:\* evidence C.UTF-8" "${CALLS}"
}

@test "a failed run fails the script" {
  stub uv 1
  stub tmux
  run_script "${EXE}" evidence
  [ "${status}" -eq 1 ]
}

@test "a missing executable fails before the run" {
  stub uv
  stub tmux
  run_script "${EXE}.gone" evidence
  [ "${status}" -eq 1 ]
  [[ "${output}" == *"is not an executable file"* ]]
  [ ! -e "${CALLS}" ]
}

@test "it installs tmux with dnf when the container has none" {
  stub uv
  stub dnf
  run_script "${EXE}" evidence
  [ "${status}" -eq 0 ]
  grep -qx "dnf install -y tmux" "${CALLS}"
}

@test "it installs tmux with brew on macOS" {
  stub uv
  stub brew
  RUNNER_OS_FOR_TEST=macOS run_script "${EXE}" evidence
  [ "${status}" -eq 0 ]
  grep -qx "brew install tmux" "${CALLS}"
}

@test "it fails when tmux cannot be installed" {
  stub uv
  run_script "${EXE}" evidence
  [ "${status}" -eq 1 ]
  [[ "${output}" == *"no dnf or brew"* ]]
}

@test "Windows needs no tmux" {
  stub uv
  RUNNER_OS_FOR_TEST=Windows run_script "${EXE}" evidence
  [ "${status}" -eq 0 ]
  run ! grep -q "install" "${CALLS}"
}
