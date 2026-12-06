#!/usr/bin/env bats
# tools/wheel-build/pack_ovms.sh in a copy of the tree: the input contract and the refusals before any download.
# The repack and the wheel check have tests of their own in tests/test_ovms_pack_tools.py.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  ROOT="${BATS_TEST_TMPDIR}/lilbee"
  BIN="${BATS_TEST_TMPDIR}/bin"
  mkdir -p "${ROOT}/tools" "${ROOT}/engines" "${ROOT}/packaging" "${BIN}"
  cp -R "${REPO_ROOT}/tools/wheel-build" "${ROOT}/tools/"
  cp "${REPO_ROOT}/engines/ovms.env" "${ROOT}/engines/"
  cp -R "${REPO_ROOT}/packaging/engine-wheel-ovms" "${ROOT}/packaging/"
  SCRIPT="${ROOT}/tools/wheel-build/pack_ovms.sh"
  printf '%s\n' '#!/bin/sh' 'exit 0' > "${BIN}/ldd"
  printf '%s\n' '#!/bin/sh' 'echo "gh must not run" >&2' 'exit 1' > "${BIN}/gh"
  chmod +x "${BIN}"/*
  PATH="${BIN}:${PATH}"
  export BACKEND=openvino PLATFORM=manylinux_2_35_x86_64 BUILD_NUMBER=1 RUNNER_OS=Linux
  export OUT="${BATS_TEST_TMPDIR}/packs-out"
  cd "${BATS_TEST_TMPDIR}"
}

@test "every variable of the contract is required" {
  local name
  for name in BACKEND PLATFORM BUILD_NUMBER OUT; do
    run env -u "${name}" bash "${SCRIPT}"
    [ "$status" -eq 2 ]
    [[ "$output" == *"${name} is not set"* ]]
  done
}

@test "a computer that is not Linux or Windows builds no cell" {
  RUNNER_OS=macOS run bash "${SCRIPT}"
  [ "$status" -eq 2 ]
  [[ "$output" == *"no cell builds on macOS"* ]]
}

@test "a Windows computer builds the platform of the Windows archive only" {
  RUNNER_OS=Windows PLATFORM=manylinux_2_35_x86_64 run bash "${SCRIPT}"
  [ "$status" -eq 2 ]
  [[ "$output" == *"the pin builds win_amd64, not manylinux_2_35_x86_64"* ]]
}

@test "a Linux computer refuses the Windows platform" {
  PLATFORM=win_amd64 run bash "${SCRIPT}"
  [ "$status" -eq 2 ]
  [[ "$output" == *"the pin builds manylinux_2_35_x86_64, not win_amd64"* ]]
}

@test "a backend or a platform that the pin does not build is refused" {
  BACKEND=cpu run bash "${SCRIPT}"
  [ "$status" -eq 2 ]
  [[ "$output" == *"the pin builds openvino, not cpu"* ]]
  PLATFORM=manylinux_2_34_x86_64 run bash "${SCRIPT}"
  [ "$status" -eq 2 ]
  [[ "$output" == *"the pin builds manylinux_2_35_x86_64, not manylinux_2_34_x86_64"* ]]
}

@test "a checkout that an earlier build used is refused" {
  mkdir -p "${ROOT}/packaging/engine-wheel-ovms/dist"
  run bash "${SCRIPT}"
  [ "$status" -eq 2 ]
  [[ "$output" == *"an earlier build used this checkout"* ]]
}

@test "the Windows pack asks the runtime step for the two extra Visual C++ files" {
  printf '%s\n' '#!/bin/sh' 'echo "extra: ${VC_EXTRA_DLLS-unset}"' > "${ROOT}/tools/wheel-build/bundle_windows_runtime.sh"
  RUNNER_OS=Windows run bash -c 'cd "$1" && . tools/wheel-build/pack_ovms.sh && add_windows_runtime' _ "${ROOT}"
  [ "$status" -eq 0 ]
  [ "$output" = "extra: concrt140.dll msvcp140_codecvt_ids.dll" ]
}

@test "the licence expression is read for the platform of the wheel" {
  printf '%s\n' '#!/bin/sh' \
    'if [ "$2" = expression ]; then echo "expression-for-$4"; else echo "$*" >> "${PYTHON_LOG}"; fi' \
    > "${BIN}/python"
  chmod +x "${BIN}/python"
  printf 'text\n' > "${ROOT}/packaging/engine-wheel-ovms/LICENSE-ovms"
  printf 'text\n' > "${ROOT}/packaging/engine-wheel-ovms/NOTICE-libgit2"
  export PYTHON_LOG="${BATS_TEST_TMPDIR}/python.log"
  PLATFORM=win_amd64 run bash -c 'cd "$1" && . engines/ovms.env && . tools/wheel-build/pack_ovms.sh && stamp_project' _ "${ROOT}"
  [ "$status" -eq 0 ]
  [[ "$output" == *"License-Expression: expression-for-win_amd64"* ]]
  grep -qF "expression-for-win_amd64" "${PYTHON_LOG}"
}

@test "the Windows import audit allows the Level Zero loader and no other missing library" {
  printf '%s\n' '#!/bin/sh' 'echo "$*" >> "${PYTHON_LOG}"' > "${BIN}/python"
  chmod +x "${BIN}/python"
  export PYTHON_LOG="${BATS_TEST_TMPDIR}/python.log"
  mkdir -p "${ROOT}/tools/wheel-build/tree/lilbee_engine_ovms/bin"
  RUNNER_OS=Windows run bash -c 'cd "$1/tools/wheel-build/tree" && . ../pack_ovms.sh && check_windows_imports' _ "${ROOT}"
  [ "$status" -eq 0 ]
  grep -qF -e "--imports-only --allow ze_loader.dll lilbee_engine_ovms/bin" "${PYTHON_LOG}"
  [ "$(grep -c -e '--allow' "${PYTHON_LOG}")" -eq 1 ]
}
