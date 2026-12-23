#!/usr/bin/env bats
# The pinned ROCm and the AMD repository path of a release. sudo, wget and gpg are stand-ins.

setup() {
  ROOT="${BATS_TEST_DIRNAME}/../.."
  TREE="${BATS_TEST_TMPDIR}/tree"
  BIN="${BATS_TEST_TMPDIR}/bin"
  mkdir -p "${TREE}/tools/wheel-build" "${BIN}"
  cp "${ROOT}/tools/wheel-build/install_gpu_toolkit.sh" "${TREE}/tools/wheel-build/"
  export REPO_LIST="${BATS_TEST_TMPDIR}/rocm.list"
  printf '%s\n' '#!/usr/bin/env bash' 'if [ "$1" = tee ]; then cat > "${REPO_LIST}"; fi' > "${BIN}/sudo"
  printf '%s\n' '#!/usr/bin/env bash' 'exit 0' > "${BIN}/wget"
  chmod +x "${BIN}/sudo" "${BIN}/wget"
  export PATH="${BIN}:${PATH}"
}

install_rocm() {  # version
  printf 'ENGINE_ROCM_VERSION=%s\n' "$1" > "${TREE}/engine-versions.env"
  BACKEND=rocm RUNNER_OS=Linux GITHUB_ENV='' GITHUB_PATH='' TOOLKIT_ENV_FILE='' \
    run bash "${TREE}/tools/wheel-build/install_gpu_toolkit.sh"
  [ "$status" -eq 0 ]
}

manylinux_baseurl() {  # version
  local line
  line="$(grep '^baseurl=https://repo.radeon.com' "${ROOT}/tools/wheel-build/llama_gpu_manylinux.sh")"
  ENGINE_ROCM_VERSION="$1" bash -c 'eval "echo \"$1\""' _ "${line}"
}

@test "the runner takes a patch release of ROCm from the repository of that patch" {
  [ -f /etc/os-release ] || skip "the script reads /etc/os-release"
  install_rocm 99.1.2
  grep -q 'https://repo.radeon.com/rocm/apt/99.1.2 ' "${REPO_LIST}"
}

@test "the runner takes a first release of ROCm from the repository of its series" {
  [ -f /etc/os-release ] || skip "the script reads /etc/os-release"
  install_rocm 99.1.0
  grep -q 'https://repo.radeon.com/rocm/apt/99.1 ' "${REPO_LIST}"
}

@test "the manylinux build names the same ROCm repository paths" {
  [ "$(manylinux_baseurl 99.1.2)" = "baseurl=https://repo.radeon.com/rocm/rhel9/99.1.2/main" ]
  [ "$(manylinux_baseurl 99.1.0)" = "baseurl=https://repo.radeon.com/rocm/rhel9/99.1/main" ]
}

@test "the pinned ROCm has a clang that compiles the gfx1100 kernels of llama.cpp" {
  # ROCm 7.2.0 stops on them with "Illegal instruction detected".
  . "${ROOT}/engine-versions.env"
  [ "$(printf '7.2.4\n%s\n' "${ENGINE_ROCM_VERSION}" | sort -V | head -n 1)" = 7.2.4 ]
}
