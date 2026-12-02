#!/usr/bin/env bats
# tools/qa/assert_rocm_host_libs.sh against a stubbed docker that plays the loader of a clean container.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/tools/qa/assert_rocm_host_libs.sh"
  BUNDLE="${BATS_TEST_TMPDIR}/bin"
  mkdir -p "${BUNDLE}" "${BATS_TEST_TMPDIR}/path"
  touch "${BUNDLE}/llama-server" "${BUNDLE}/libggml-hip.so" "${BUNDLE}/libggml-base.so.0"
  cp "${BATS_TEST_DIRNAME}/stubs/docker-rocm-loader" "${BATS_TEST_TMPDIR}/path/docker"
  SIX="libdrm.so.2
libdrm_amdgpu.so.1
libelf.so.1
libnuma.so.1
libz.so.1
libzstd.so.1"
}

check() {
  PATH="${BATS_TEST_TMPDIR}/path:${PATH}" bash "${SCRIPT}" "${BUNDLE}"
}

@test "a pack that names exactly the six host libraries passes" {
  LOADER_MISSING="${SIX}" run check
  [ "$status" -eq 0 ]
  [[ "$output" == *"files checked: 3"* ]]
  [[ "$output" == *"the pack names exactly the six host libraries"* ]]
}

@test "a pack that names a seventh library is refused" {
  LOADER_MISSING="${SIX}
libextra.so.1" run check
  [ "$status" -ne 0 ]
  [[ "$output" == *"expected exactly"* ]]
  [[ "$output" == *"libextra.so.1"* ]]
}

@test "a pack that names five of the six libraries is refused" {
  LOADER_MISSING="$(printf '%s\n' "${SIX}" | sed '/libnuma/d')" run check
  [ "$status" -ne 0 ]
  [[ "$output" == *"expected exactly"* ]]
}

@test "a run of the loader that fails on one file is refused and names the file" {
  LOADER_MISSING="${SIX}" LOADER_FAIL_FILE=libggml-hip.so run check
  [ "$status" -ne 0 ]
  [[ "$output" == *"the loader failed on libggml-hip.so with status 125"* ]]
}

@test "a failed run shows the text of docker with the refusal" {
  LOADER_MISSING="${SIX}" LOADER_FAIL_FILE=libggml-base.so.0 LOADER_FAIL_MSG="docker: pull access denied" run check
  [ "$status" -ne 0 ]
  [[ "$output" == *"pull access denied"* ]]
}

@test "a failed run is refused with its status when no file reports a missing library" {
  LOADER_FAIL_FILE=llama-server LOADER_FAIL_RC=1 run check
  [ "$status" -ne 0 ]
  [[ "$output" == *"the loader failed on llama-server with status 1"* ]]
}

@test "a failed run whose text holds command not found is refused as a failed run" {
  LOADER_MISSING="${SIX}" LOADER_FAIL_FILE=libggml-hip.so LOADER_FAIL_RC=127 LOADER_FAIL_MSG="docker: command not found" run check
  [ "$status" -ne 0 ]
  [[ "$output" == *"the loader failed on libggml-hip.so with status 127"* ]]
  [[ "$output" == *"docker: command not found"* ]]
}

@test "a failed run whose text holds image not found is refused as a failed run" {
  LOADER_MISSING="${SIX}" LOADER_FAIL_FILE=llama-server LOADER_FAIL_RC=125 LOADER_FAIL_MSG="Unable to find image: manifest not found" run check
  [ "$status" -ne 0 ]
  [[ "$output" == *"the loader failed on llama-server with status 125"* ]]
  [[ "$output" == *"manifest not found"* ]]
}

@test "a failed run whose text lists missing libraries is refused and not read as a report" {
  LOADER_FAIL_FILE=libggml-hip.so LOADER_FAIL_RC=1 LOADER_FAIL_MSG="$(printf '\tlibdrm.so.2 => not found')" run check
  [ "$status" -ne 0 ]
  [[ "$output" == *"the loader failed on libggml-hip.so with status 1"* ]]
}

@test "a host with no docker is refused with status 127" {
  mkdir -p "${BATS_TEST_TMPDIR}/min"
  for tool in basename sed sort; do ln -s "$(command -v "${tool}")" "${BATS_TEST_TMPDIR}/min/${tool}"; done
  run env PATH="${BATS_TEST_TMPDIR}/min" "$(command -v bash)" "${SCRIPT}" "${BUNDLE}"
  [ "$status" -ne 0 ]
  [[ "$output" == *"the loader failed on llama-server with status 127"* ]]
}

@test "a failure on a later file is refused after an earlier file reported the six libraries" {
  LOADER_MISSING="${SIX}" LOADER_MISSING_FILE=llama-server LOADER_FAIL_FILE=libggml-hip.so run check
  [ "$status" -ne 0 ]
  [[ "$output" == *"the loader failed on libggml-hip.so"* ]]
}

@test "a pack where only one file reports the six libraries passes" {
  LOADER_MISSING="${SIX}" LOADER_MISSING_FILE=llama-server run check
  [ "$status" -eq 0 ]
  [[ "$output" == *"the pack names exactly the six host libraries"* ]]
}
