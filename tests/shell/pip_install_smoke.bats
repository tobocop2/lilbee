#!/usr/bin/env bats
# tools/qa/pip_install_smoke.sh against a stubbed python and lilbee.

setup() {
  load helpers
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/tools/qa/pip_install_smoke.sh"
  FIXTURE="${BATS_TEST_TMPDIR}/fx"
  MODELS="${FIXTURE}/home/models"
  ENGINES="${FIXTURE}/home/engines"
  mkdir -p "${FIXTURE}/bin" "${FIXTURE}/wheels" "${MODELS}"
  touch "${FIXTURE}/wheels/lilbee-1.0-py3-none-any.whl"
  touch "${MODELS}/Qwen3-0.6B-Q8_0.gguf" "${MODELS}/nomic-embed-text-v1.5.Q4_K_M.gguf"
  for cache_dir in models--Qwen--Qwen3-0.6B-GGUF models--nomic-ai--nomic-embed-text-v1.5-GGUF; do
    mkdir -p "${MODELS}/${cache_dir}"
  done
  cp "${BATS_TEST_DIRNAME}/stubs/python-pip-smoke" "${FIXTURE}/bin/python"
  cp "${BATS_TEST_DIRNAME}/stubs/curl-smoke" "${FIXTURE}/bin/curl"
  cp "${BATS_TEST_DIRNAME}/stubs/sleep" "${FIXTURE}/bin/sleep"
  cp "${BATS_TEST_DIRNAME}/stubs/timeout-smoke" "${FIXTURE}/bin/timeout"
  chmod +x "${FIXTURE}/bin/python" "${FIXTURE}/bin/curl" "${FIXTURE}/bin/sleep" "${FIXTURE}/bin/timeout"
  chmod +x "${BATS_TEST_DIRNAME}/stubs/lilbee-smoke"
  CALLS="${FIXTURE}/calls"
  SMOKE_LOG="${FIXTURE}/smoke-calls"
  : > "${CALLS}"
  : > "${SMOKE_LOG}"
  : > "${FIXTURE}/ask-models"
}

# A PATH with no llama-server, whatever the machine that runs the test has.
gate() {
  env -u LILBEE_LLAMA_SERVER_PATH \
    WHEEL_DIR="${FIXTURE}/wheels" MODELS_DIR="${MODELS}" PYTHON="${FIXTURE}/bin/python" \
    PIP_SMOKE_CALLS="${CALLS}" PIP_SMOKE_LILBEE="${BATS_TEST_DIRNAME}/stubs/lilbee-smoke" \
    PIP_SMOKE_FAIL="${PIP_SMOKE_FAIL:-}" \
    SMOKE_CALLS="${SMOKE_LOG}" SMOKE_ASK_MODELS="${FIXTURE}/ask-models" \
    SMOKE_FAIL_LEG="${SMOKE_FAIL_LEG:-}" SMOKE_CURL_CALLS="${FIXTURE}/curl-calls" \
    SLEEP_LOG="${FIXTURE}/sleeps" SMOKE_PULL_DIR="${FIXTURE}/pull-dir" \
    SMOKE_PULL_PID="${FIXTURE}/pull-pid" SMOKE_PULL_READY="${FIXTURE}/pull-ready" \
    DOWNLOAD_TIMEOUT=5 PATH="${FIXTURE}/bin:/usr/bin:/bin" \
    "${BASH}" "${SCRIPT}"
}

@test "the gate installs the wheel alone with --pre, runs the sweep and checks the engine" {
  run gate
  [ "$status" -eq 0 ]
  [[ "$output" == *"PIP INSTALL SMOKE PASSED"* ]]
  grep -qx -- "-m pip install --pre ${FIXTURE}/wheels/lilbee-1.0-py3-none-any.whl" "${CALLS}"
  grep -q 'pip_engine_check.py no-wheel' "${CALLS}"
  grep -q 'pip_engine_check.py pack' "${CALLS}"
  grep -q 'self-check --chat-model-path' "${SMOKE_LOG}"
  grep -q 'search blue quartz resonator' "${SMOKE_LOG}"
  ! grep -q 'self-check-extras' "${SMOKE_LOG}"
}

@test "a llama-server on PATH is refused before anything is installed" {
  printf '#!/bin/sh\n' > "${FIXTURE}/bin/llama-server"
  chmod +x "${FIXTURE}/bin/llama-server"
  run gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"a llama-server is already on PATH"* ]]
  [ ! -s "${CALLS}" ]
}

@test "a configured llama-server path is refused" {
  run env LILBEE_LLAMA_SERVER_PATH=/opt/llama-server WHEEL_DIR="${FIXTURE}/wheels" \
    MODELS_DIR="${MODELS}" PATH="${FIXTURE}/bin:/usr/bin:/bin" "${BASH}" "${SCRIPT}"
  [ "$status" -ne 0 ]
  [[ "$output" == *"LILBEE_LLAMA_SERVER_PATH is set"* ]]
}

@test "an engines folder that is not empty at start is refused" {
  mkdir -p "${ENGINES}/llama.cpp"
  run gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"the engines folder is not empty at start: ${ENGINES}"* ]]
  [ ! -s "${CALLS}" ]
}

@test "an empty engines folder is accepted" {
  mkdir -p "${ENGINES}"
  run gate
  [ "$status" -eq 0 ]
}

@test "a missing wheel names the folder" {
  rm "${FIXTURE}/wheels/lilbee-1.0-py3-none-any.whl"
  run gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"no lilbee wheel in ${FIXTURE}/wheels"* ]]
}

@test "an engine wheel in the venv stops the gate before the sweep" {
  PIP_SMOKE_FAIL=no-wheel run gate
  [ "$status" -ne 0 ]
  [ ! -s "${SMOKE_LOG}" ]
}

@test "a failed sweep fails the gate and skips the engine check" {
  SMOKE_FAIL_LEG=search run gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"FAIL: search exited"* ]]
  ! grep -q 'pip_engine_check.py pack' "${CALLS}"
}

@test "an engine that did not come from the pack fails the gate" {
  PIP_SMOKE_FAIL=pack run gate
  [ "$status" -ne 0 ]
  [[ "$output" != *"PIP INSTALL SMOKE PASSED"* ]]
}
