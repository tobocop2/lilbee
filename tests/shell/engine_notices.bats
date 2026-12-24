#!/usr/bin/env bats
# The notices of the llama.cpp engine that the executable bundles. build_llama_server.sh writes them under bin/, which
# the mirror and the Actions cache restore, and stamp_engine_notices.sh moves them into the wheel project on every path.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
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

@test "the engine build writes the notices after it resets bin/" {
  local script="${REPO_ROOT}/tools/wheel-build/build_llama_server.sh" reset write
  reset="$(grep -n '^rm -rf "${pkg_bin_dir}"' "${script}" | cut -d: -f1)"
  write="$(grep -n 'LICENSE-llama.cpp' "${script}" | head -1 | cut -d: -f1)"
  [ -n "${reset}" ]
  [ "${reset}" -lt "${write}" ]
}

@test "the engine build takes llama-swap and gguf-parser from their release files and builds neither" {
  local script="${REPO_ROOT}/tools/wheel-build/build_llama_server.sh"
  grep -qxF 'TARGET_ARCH="${target_arch}" "${interpreter}" "${script_dir}/../fetch_engine_tools.py" "${pkg_bin_dir}"' "${script}"
  ! grep -qE '\bgo (build|install)\b|gguf-parser-go\.git|mostlygeek/llama-swap\.git' "${script}"
}

@test "the engine build copies the committed licence texts of the two tools" {
  local script="${REPO_ROOT}/tools/wheel-build/build_llama_server.sh"
  local texts="${REPO_ROOT}/tools/wheel-build/tool-notices"
  grep -qxF 'cp -R "${script_dir}/tool-notices/files/." "${notices_dir}/"' "${script}"
  [ -s "${texts}/files/LICENSE-llama-swap" ]
  [ -s "${texts}/files/LICENSE-gguf-parser" ]
  [ -s "${texts}/licences.txt" ]
}

@test "the Go licence helpers live in pack_common.sh and take the output folder" {
  grep -q '^collect_go_licences() {  # out ' "${REPO_ROOT}/tools/wheel-build/pack_common.sh"
  grep -q '^collect_modules() {  # out ' "${REPO_ROOT}/tools/wheel-build/pack_common.sh"
  ! grep -q '^collect_go_licences()' "${REPO_ROOT}/tools/wheel-build/pack_llama.sh"
}

@test "the engine pins the go-licenses release that the Go licence helpers run" {
  # shellcheck source=/dev/null
  . "${REPO_ROOT}/engine-versions.env"
  [ "${GO_LICENSES_VERSION}" = v2.0.1 ]
  grep -q 'go-licenses/v2@${GO_LICENSES_VERSION}' "${REPO_ROOT}/tools/wheel-build/pack_common.sh"
}
