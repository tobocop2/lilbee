#!/usr/bin/env bats
# The notices of the llama.cpp engine that the executable bundles. build_llama_server.sh writes them under bin/, which
# the mirror and the Actions cache restore, and stamp_engine_notices.sh moves them into the wheel project on every path.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  ACTION="${REPO_ROOT}/.github/actions/bundle-llama-server/action.yml"
  PROJECT="${BATS_TEST_TMPDIR}/engine-wheel"
  cp -R "${REPO_ROOT}/packaging/engine-wheel" "${PROJECT}"
  NOTICES="${PROJECT}/lilbee_engine_llama_cpp/bin/NOTICES"
}

write_notices() {
  mkdir -p "${NOTICES}/THIRD-PARTY/llama-swap"
  printf 'MIT AND Apache-2.0\r\n' > "${NOTICES}/license-expression.txt"
  printf 'MIT License\n' > "${NOTICES}/LICENSE-llama.cpp"
  printf 'Apache License\n' > "${NOTICES}/THIRD-PARTY/llama-swap/LICENSE"
}

@test "the stamp moves the notices to the project and sets the licence of the wheel" {
  write_notices
  run bash "${REPO_ROOT}/tools/wheel-build/stamp_engine_notices.sh" "${PROJECT}"
  [ "$status" -eq 0 ]
  [ -s "${PROJECT}/LICENSE-llama.cpp" ]
  [ -s "${PROJECT}/THIRD-PARTY/llama-swap/LICENSE" ]
  [ ! -e "${NOTICES}" ]
  grep -qxF 'license = "MIT AND Apache-2.0"' "${PROJECT}/pyproject.toml"
  grep -q '^license-files = \["LICENSE-\*"' "${PROJECT}/pyproject.toml"
}

@test "the stamp stops when the engine has no notices" {
  run bash "${REPO_ROOT}/tools/wheel-build/stamp_engine_notices.sh" "${PROJECT}"
  [ "$status" -eq 1 ]
  [[ "$output" == *"the engine has no notices"* ]]
  ! grep -q '^license' "${PROJECT}/pyproject.toml"
}

@test "the engine wheel project asks for a setuptools that reads a licence expression" {
  grep -qxF 'requires = ["setuptools>=77"]' "${REPO_ROOT}/packaging/engine-wheel/pyproject.toml"
}

@test "the install step stamps the notices after the pin and before the install, with no condition" {
  run yq -r '.runs.steps[] | select((.run // "") | contains("write_engine_pin.sh")) | .run' "${ACTION}"
  [ "$status" -eq 0 ]
  pin="$(grep -n 'write_engine_pin.sh' <<< "${output}" | cut -d: -f1)"
  stamp="$(grep -n 'stamp_engine_notices.sh' <<< "${output}" | cut -d: -f1)"
  install="$(grep -n 'uv pip install' <<< "${output}" | cut -d: -f1)"
  [ "${pin}" -lt "${stamp}" ]
  [ "${stamp}" -lt "${install}" ]
  run yq -r '.runs.steps[] | select((.run // "") | contains("stamp_engine_notices.sh")) | .if' "${ACTION}"
  [ "$output" = "null" ]
}

@test "the multigpu wheel is stamped after the pin and before the build, with no condition" {
  workflow="${REPO_ROOT}/.github/workflows/build-multigpu.yml"
  run yq -r '.jobs["build-multigpu"].steps[] | select((.run // "") | contains("python -m build --wheel")) | .run' "${workflow}"
  [ "$status" -eq 0 ]
  pin="$(grep -n 'write_engine_pin.sh' <<< "${output}" | cut -d: -f1)"
  stamp="$(grep -n 'stamp_engine_notices.sh' <<< "${output}" | cut -d: -f1)"
  build="$(grep -n 'python -m build --wheel' <<< "${output}" | cut -d: -f1)"
  [ "${pin}" -lt "${stamp}" ]
  [ "${stamp}" -lt "${build}" ]
  run yq -r '.jobs["build-multigpu"].steps[] | select((.run // "") | contains("stamp_engine_notices.sh")) | .if' "${workflow}"
  [ "$output" = "null" ]
}

@test "the engine build writes the notices after it resets bin/" {
  local script="${REPO_ROOT}/tools/wheel-build/build_llama_server.sh" reset write
  reset="$(grep -n '^rm -rf "${pkg_bin_dir}"' "${script}" | cut -d: -f1)"
  write="$(grep -n 'LICENSE-llama.cpp' "${script}" | head -1 | cut -d: -f1)"
  [ -n "${reset}" ]
  [ "${reset}" -lt "${write}" ]
}

@test "the Go licence helpers live in pack_common.sh and take the output folder" {
  grep -q '^collect_go_licences() {  # out ' "${REPO_ROOT}/tools/wheel-build/pack_common.sh"
  grep -q '^collect_modules() {  # out ' "${REPO_ROOT}/tools/wheel-build/pack_common.sh"
  ! grep -q '^collect_go_licences()' "${REPO_ROOT}/tools/wheel-build/pack_llama.sh"
}

@test "the engine pins the go-licenses release that the packs use" {
  # shellcheck source=/dev/null
  . "${REPO_ROOT}/engine-versions.env"
  [ "${GO_LICENSES_VERSION}" = v2.0.1 ]
  grep -q "go-licenses/v2@v2.0.1" "${REPO_ROOT}/tests/shell/pack_llama.bats"
}
