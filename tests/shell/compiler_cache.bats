#!/usr/bin/env bats
# tools/wheel-build/pack_compiler_cache.sh: the compiler cache of the Linux pack builds, with stubs for the download.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/tools/wheel-build/pack_compiler_cache.sh"
  BIN="${BATS_TEST_TMPDIR}/bin"
  mkdir -p "${BIN}"
  export CALLS="${BATS_TEST_TMPDIR}/calls"
  : > "${CALLS}"
  for name in curl sha256sum tar sccache chown docker; do
    printf '%s\n' '#!/usr/bin/env bash' "echo \"${name} \$*\" >> \"\${CALLS}\"" > "${BIN}/${name}"
    chmod +x "${BIN}/${name}"
  done
  export PATH="${BIN}:${PATH}" OWNER=1000:1000
  unset SCCACHE_DIR SCCACHE_CACHE_SIZE SCCACHE_DIRECT RUSTC_WRAPPER CMAKE_CUDA_COMPILER_LAUNCHER
}

# Run lines in a new shell that has sourced the script, as a build script does.
in_build() {  # line...
  printf '%s\n' 'set -euo pipefail' ". '${SCRIPT}'" "$@" > "${BATS_TEST_TMPDIR}/build.sh"
  run bash "${BATS_TEST_TMPDIR}/build.sh"
}

@test "without SCCACHE_DIR a build downloads nothing and gets no launcher and no mount" {
  in_build use_compiler_cache 'cached_docker_run image' 'echo "${RUSTC_WRAPPER:-none}"'
  [ "$status" -eq 0 ]
  [ "$output" = "none" ]
  [ "$(cat "${CALLS}")" = "docker run --rm image" ]
}

@test "with SCCACHE_DIR every compiler of CMake and Cargo goes through the pinned sccache" {
  export SCCACHE_DIR="${BATS_TEST_TMPDIR}/cache"
  in_build use_compiler_cache \
    'echo "${CMAKE_C_COMPILER_LAUNCHER} ${CMAKE_CXX_COMPILER_LAUNCHER} ${CMAKE_CUDA_COMPILER_LAUNCHER} ${CMAKE_HIP_COMPILER_LAUNCHER} ${RUSTC_WRAPPER}"'
  [ "$status" -eq 0 ]
  [[ "$output" == *"sccache sccache sccache sccache sccache"* ]]
  grep -q '^sha256sum -c -' "${CALLS}"
  grep -q '^sccache --show-stats' "${CALLS}"
  grep -q '^sccache --stop-server' "${CALLS}"
  grep -q "^chown -R 1000:1000 ${SCCACHE_DIR}" "${CALLS}"
}

@test "the preprocessor cache mode, which misses a header that shadows another, is off" {
  export SCCACHE_DIR="${BATS_TEST_TMPDIR}/cache"
  in_build use_compiler_cache 'echo "direct=${SCCACHE_DIRECT:-default}"'
  [ "$status" -eq 0 ]
  [[ "$output" == *"direct=false"* ]]
}

@test "a cache folder that cannot be made leaves the build without the cache" {
  : > "${BATS_TEST_TMPDIR}/file"
  export SCCACHE_DIR="${BATS_TEST_TMPDIR}/file/cache"
  in_build 'cached_docker_run image build'
  [ "$status" -eq 0 ]
  [ "$(cat "${CALLS}")" = "docker run --rm image build" ]
}

# A root user writes any folder, so this case needs a user that is not root, as the CI runners have.
@test "a cache folder that cannot be written leaves the build without the cache" {
  export SCCACHE_DIR="${BATS_TEST_TMPDIR}/cache"
  mkdir "${SCCACHE_DIR}"
  chmod 555 "${SCCACHE_DIR}"
  in_build 'cached_docker_run image build'
  [ "$status" -eq 0 ]
  [ "$(cat "${CALLS}")" = "docker run --rm image build" ]
}

@test "a failure at the end of the cache does not change the exit status of the build" {
  export SCCACHE_DIR="${BATS_TEST_TMPDIR}/cache"
  printf '%s\n' '#!/usr/bin/env bash' 'exit 1' > "${BIN}/chown"
  in_build use_compiler_cache 'echo built'
  [ "$status" -eq 0 ]
  in_build use_compiler_cache 'exit 7'
  [ "$status" -eq 7 ]
}

@test "a failed download warns and the build goes on without the cache" {
  export SCCACHE_DIR="${BATS_TEST_TMPDIR}/cache"
  printf '%s\n' '#!/usr/bin/env bash' 'echo "curl $*" >> "${CALLS}"' 'exit 22' > "${BIN}/curl"
  in_build use_compiler_cache 'echo "built with ${RUSTC_WRAPPER:-no wrapper} ${CMAKE_C_COMPILER_LAUNCHER:-no launcher}"'
  [ "$status" -eq 0 ]
  [[ "$output" == *"::warning::cannot download sccache"* ]]
  [[ "$output" == *"built with no wrapper no launcher"* ]]
  ! grep -qE '^(sha256sum|tar|sccache) ' "${CALLS}"
}

@test "a download that fails its digest stops the build" {
  export SCCACHE_DIR="${BATS_TEST_TMPDIR}/cache"
  printf '%s\n' '#!/usr/bin/env bash' 'exit 1' > "${BIN}/sha256sum"
  in_build use_compiler_cache 'echo built'
  [ "$status" -ne 0 ]
  [[ "$output" != *built* ]]
}

@test "the container gets the cache folder of the host" {
  export SCCACHE_DIR="${BATS_TEST_TMPDIR}/cache"
  in_build 'cached_docker_run image build'
  [ "$status" -eq 0 ]
  [ "$(cat "${CALLS}")" = "docker run --rm -v ${SCCACHE_DIR}:/sccache -e SCCACHE_DIR=/sccache -e SCCACHE_CACHE_SIZE image build" ]
  [ -d "${SCCACHE_DIR}" ]
}

@test "every Linux build script of a pack turns the cache on before it configures or builds" {
  local script on first count=0
  for script in "${REPO_ROOT}"/tools/wheel-build/*_manylinux.sh; do
    grep -qE '(cmake --build|cargo build)' "${script}" || continue
    on="$(grep -nx 'use_compiler_cache' "${script}" | cut -d: -f1)"
    first="$(grep -nE '^[^#]*(cmake (-S|-B|--build)|cargo build)' "${script}" | head -1 | cut -d: -f1)"
    [ -n "${on}" ] && [ "${on}" -lt "${first}" ] || { echo "${script}"; return 1; }
    count=$((count + 1))
  done
  [ "${count}" -ge 4 ]
}

@test "each function of a pack script that compiles in a container mounts the cache" {
  local build script
  printf '%s\n' '#!/usr/bin/env bash' 'echo "docker $*" >> "${CALLS}"' 'exit 1' > "${BIN}/docker"
  chmod +x "${BIN}/docker"
  export SCCACHE_DIR="${BATS_TEST_TMPDIR}/cache" MANYLINUX_IMAGE=image BACKEND=cpu ENGINE_CUDA_CCCL_VERSION=v1
  cd "${BATS_TEST_TMPDIR}"
  for build in pack_llama:build_cuda pack_llama:build_gpu pack_ik:build_server pack_tei:build_linux; do
    script="${REPO_ROOT}/tools/wheel-build/${build%:*}.sh"
    : > "${CALLS}"
    run bash -c '. "$1"; NOTICE_NAME=notice; "$2"' _ "${script}" "${build#*:}"
    grep -q -- "^docker run --rm -v ${SCCACHE_DIR}:/sccache -e SCCACHE_DIR=/sccache " "${CALLS}" \
      || { echo "${build}: $(cat "${CALLS}")"; echo "${output}"; return 1; }
  done
}

@test "no pack script has a container build without the cache" {
  run grep -h 'docker run --rm -v "${PWD}:/work"' "${REPO_ROOT}"/tools/wheel-build/pack_{llama,ik,tei}.sh
  [ "$status" -eq 1 ]
}
