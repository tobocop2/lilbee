#!/usr/bin/env bats
# tools/wheel-build/pack_mlx.sh in a copy of the tree, with a stand-in for mlx_pack.sh that writes a small pack root and
# a stand-in for the Python of the build venv. The archive, its checks and the start of the chat server are the real
# ones, on a pack whose server is a shell script. tests/test_engine_mlx_pin.py tests mlx_pack.sh.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  ROOT="${BATS_TEST_TMPDIR}/lil bee"
  BIN="${BATS_TEST_TMPDIR}/bin"
  mkdir -p "${ROOT}/tools" "${ROOT}/engines" "${BIN}"
  cp -R "${REPO_ROOT}/tools/wheel-build" "${ROOT}/tools/"
  cp "${REPO_ROOT}/engines/mlx.env" "${ROOT}/engines/"
  cp "${BATS_TEST_DIRNAME}/stubs/mlx-pack-root" "${ROOT}/tools/wheel-build/mlx_pack.sh"
  SCRIPT="${ROOT}/tools/wheel-build/pack_mlx.sh"

  REAL_PYTHON="$(command -v python3)"
  cp "${BATS_TEST_DIRNAME}/stubs/python-mlx-pack" "${BIN}/python"
  printf '%s\n' '#!/bin/sh' 'exit 0' > "${BIN}/zstd"
  chmod +x "${BIN}"/*
  PATH="${BIN}:${PATH}"

  export REAL_PYTHON PYTHON_LOG="${BATS_TEST_TMPDIR}/python.log"
  export MLX_BUILD_LOG="${BATS_TEST_TMPDIR}/build.log" MLX_SERVER_LOG="${BATS_TEST_TMPDIR}/server.log"
  export BACKEND=metal PLATFORM=macosx_14_0_arm64 BUILD_NUMBER=1 LICENSE_TERMS=MIT
  export RUNNER_OS=macOS OUT="${BATS_TEST_TMPDIR}/packs-out"
  ARCHIVE=mlx-0.32.2-1-macos-arm64-metal.tar.gz
  cd "${BATS_TEST_TMPDIR}"
}

@test "the archive, its sha256 file and the licence expression reach the output folder" {
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(ls "${OUT}" | sort)" = "$(printf '%s\n' "${ARCHIVE}" "${ARCHIVE}.sha256" license-expression.txt | sort)" ]
  (cd "${OUT}" && sha256sum -c "${ARCHIVE}.sha256")
  [ "$(cat "${OUT}/license-expression.txt")" = "MIT AND Apache-2.0" ]
}

@test "the expression of the pack is the expression the build wrote, not only the cell terms" {
  MLX_EXPRESSION="MIT AND PSF-2.0 AND MPL-2.0" run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(cat "${OUT}/license-expression.txt")" = "MIT AND PSF-2.0 AND MPL-2.0" ]
}

@test "every variable of the contract is required" {
  local name
  for name in BACKEND PLATFORM BUILD_NUMBER LICENSE_TERMS OUT; do
    run env -u "${name}" bash "${SCRIPT}"
    [ "$status" -eq 2 ]
    [[ "$output" == *"${name} is not set"* ]]
  done
  [ ! -e "${MLX_BUILD_LOG}" ]
}

@test "a computer that is not a Mac builds no cell" {
  RUNNER_OS=Linux run bash "${SCRIPT}"
  [ "$status" -eq 2 ]
  [[ "$output" == *"builds on macOS only"* ]]
  [ ! -e "${MLX_BUILD_LOG}" ]
}

@test "a Mac without curl or zstd is refused before the build" {
  local bare name missing
  for missing in curl zstd; do
    bare="${BATS_TEST_TMPDIR}/bare-${missing}"
    mkdir -p "${bare}"
    for name in bash dirname curl zstd; do
      [ "${name}" = "${missing}" ] || ln -s "$(command -v "${name}")" "${bare}/${name}"
    done
    PATH="${bare}" run "${bare}/bash" "${SCRIPT}"
    [ "$status" -eq 2 ]
    [[ "$output" == *"${missing} is not installed"* ]]
  done
  [ ! -e "${MLX_BUILD_LOG}" ]
}

@test "the members of the archive are 755 or 644 under a restrictive umask" {
  umask 077
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  run tar -tvzf "${OUT}/${ARCHIVE}"
  [ "$status" -eq 0 ]
  grep -q '^-rwxr-xr-x .* bin/mlx-lm-server$' <<< "$output"
  grep -q '^-rw-r--r-- .* mlx_embed_server.py$' <<< "$output"
  [ -z "$(grep -v -e '^-rwxr-xr-x ' -e '^-rw-r--r-- ' <<< "$output")" ]
}

@test "the chat server starts in a folder that holds no pack files" {
  local cwd
  MLX_SERVER_CWD="${BATS_TEST_TMPDIR}/server-cwd" run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  cwd="$(cat "${BATS_TEST_TMPDIR}/server-cwd")"
  [ -n "${cwd}" ]
  [ ! -e "${cwd}/tools/wheel-build/pack_mlx.sh" ]
  [ ! -e "${cwd}/check-pack" ]
}

@test "a backend that the pin file does not name is refused before the build" {
  BACKEND=cpu run bash "${SCRIPT}"
  [ "$status" -eq 2 ]
  [[ "$output" == *"names the backend cpu"*"names metal"* ]]
  [ ! -e "${MLX_BUILD_LOG}" ]
}

@test "a platform that the pin file does not name is refused before the build" {
  PLATFORM=macosx_15_0_arm64 run bash "${SCRIPT}"
  [ "$status" -eq 2 ]
  [[ "$output" == *"names the platform macosx_15_0_arm64"*"names macosx_14_0_arm64"* ]]
  [ ! -e "${MLX_BUILD_LOG}" ]
}

@test "each folder that an earlier build leaves is refused" {
  local name
  for name in out pack-venv check-pack; do
    mkdir "${ROOT}/${name}"
    run bash "${SCRIPT}"
    [ "$status" -eq 2 ]
    [[ "$output" == *"(${name} exists)"* ]]
    mv "${ROOT}/${name}" "${BATS_TEST_TMPDIR}/moved-${name}"
  done
  [ ! -e "${MLX_BUILD_LOG}" ]
}

@test "a Python other than 3.12 is refused before the build" {
  local name
  for name in python3.12 python3; do cp "${BIN}/python" "${BIN}/${name}"; done
  PYTHON_VERSION=3.11 run bash "${SCRIPT}"
  [ "$status" -ne 0 ]
  [[ "$output" == *"Python 3.12 is not on PATH"* ]]
  [ ! -e "${MLX_BUILD_LOG}" ]
}

@test "pip installs the pinned build tools and the mlx tools by their digests in the build venv" {
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(wc -l < "${PYTHON_LOG}")" -eq 1 ]
  grep -qF -- "-r tools/wheel-build/build-tools.constraints -r tools/wheel-build/mlx-tools-macos.constraints" "${PYTHON_LOG}"
  grep -qF " exe=${ROOT}/pack-venv/bin/python" "${PYTHON_LOG}"
}

@test "the build gets the output folder and the uv and delocate-wheel of the build venv" {
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  grep -qx "args=out" "${MLX_BUILD_LOG}"
  grep -qx "uv=${ROOT}/pack-venv/bin/uv delocate=${ROOT}/pack-venv/bin/delocate-wheel" "${MLX_BUILD_LOG}"
}

@test "the mlx tools pin uv and delocate at the versions of the pin file" {
  local file="${REPO_ROOT}/tools/wheel-build/mlx-tools-macos.constraints"
  grep -qx "uv==$(sed -n 's/^MLX_UV_VERSION=//p' "${REPO_ROOT}/engines/mlx.env") \\\\" "${file}"
  grep -qx "delocate==$(sed -n 's/^MLX_DELOCATE_VERSION=//p' "${REPO_ROOT}/engines/mlx.env") \\\\" "${file}"
  [ "$(grep -c '^[[:alnum:]].*==' "${file}")" -eq "$(grep -c -- '--hash=sha256:' "${file}")" ]
}

@test "a build that fails stops the pack" {
  MLX_BUILD_FAIL=1 run bash "${SCRIPT}"
  [ "$status" -ne 0 ]
  [ ! -e "${OUT}" ]
}

@test "the archive takes the build number of the cell" {
  BUILD_NUMBER=7 run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ -f "${OUT}/mlx-0.32.2-7-macos-arm64-metal.tar.gz" ]
}

@test "an archive with another build number is refused" {
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  export LICENSE_EXPRESSION="MIT AND Apache-2.0"
  local load='cd "$1" && . tools/wheel-build/pack_mlx.sh'
  run bash -c "${load} && check_identity out/archive/${ARCHIVE}" _ "${ROOT}"
  [ "$status" -eq 0 ]
  BUILD_NUMBER=2 run bash -c "${load} && check_identity out/archive/${ARCHIVE}" _ "${ROOT}"
  [ "$status" -eq 1 ]
  [[ "$output" == *"wrong name"* ]]
}

@test "a licence expression that does not start with the cell terms is refused" {
  MLX_EXPRESSION="Apache-2.0 AND MIT" run bash "${SCRIPT}"
  [ "$status" -ne 0 ]
  [[ "$output" == *"does not start with the cell terms 'MIT'"* ]]
  [ ! -e "${OUT}" ]
}

@test "a cell term that is only the start of a longer term is refused" {
  MLX_EXPRESSION="MIT-0 AND Apache-2.0" run bash "${SCRIPT}"
  [ "$status" -ne 0 ]
  [ ! -e "${OUT}" ]
}

@test "the chat server of the unpacked archive starts with --help" {
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(cat "${MLX_SERVER_LOG}")" = "--help" ]
}

@test "a chat server that does not start is refused" {
  MLX_SERVER_FAIL=1 run bash "${SCRIPT}"
  [ "$status" -ne 0 ]
  [[ "$output" == *"chat server of the pack does not start"* ]]
  [ ! -e "${OUT}" ]
}
