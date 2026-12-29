#!/usr/bin/env bash
# Build and check the ik_llama.cpp engine pack of one cell. Run it from a fresh lilbee checkout:
#
#   OUT=/path/to/out BACKEND=cpu ... bash tools/wheel-build/pack_ik.sh
#
# The engine-packs repository sets the variables from engines/cells.yml and engine-pins.json (scripts/pack.sh):
#   UPSTREAM_REPO, UPSTREAM_COMMIT   the server source
#   PACK_VERSION                     the version of the pack
#   BACKEND, PLATFORM                the backend (cpu or cuda) and the platform tag of the pack
#   BUILD_NUMBER                     the build number of the pack
#   LICENSE_TERMS                    the licence terms of the cell, joined with " AND "
#   MANYLINUX_IMAGE                  the build image
#   OUT                              the folder that receives the checked archive and its sha256 file
#
# The script needs Linux, Python 3.12, git, docker and objdump. The build writes into pack-root/, so the
# script refuses a checkout that an earlier build used.
#   SCCACHE_DIR (optional) is the absolute path of the compiler cache of a Linux build; see pack_compiler_cache.sh.

set -euo pipefail

# shellcheck source=tools/wheel-build/pack_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_common.sh"
# shellcheck source=tools/wheel-build/pack_compiler_cache.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_compiler_cache.sh"

BIN=pack-root/bin
LICENSES=pack-root/licenses
ADAPTER=src/lilbee/providers/fleet/engines/ik_llama.py
PIN_FILE=engines/ik.env
# The server starts in this image, which holds no OpenMP runtime. The runner and the build image do hold one.
MINIMAL_IMAGE=debian:12-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e
LIBGOMP_TERM=LicenseRef-libgomp-exception

require_inputs() {
  local os name
  os="$(host_os)"
  [ "${os}" = Linux ] || { echo "pack_ik: no cell builds on ${os}" >&2; return 2; }
  for name in UPSTREAM_REPO UPSTREAM_COMMIT PACK_VERSION BACKEND PLATFORM BUILD_NUMBER LICENSE_TERMS MANYLINUX_IMAGE OUT; do
    [ -n "${!name:-}" ] || { echo "pack_ik: ${name} is not set" >&2; return 2; }
  done
  for name in git docker objdump; do
    command -v "${name}" > /dev/null || { echo "pack_ik: ${name} is not installed" >&2; return 2; }
  done
  for name in ik-src cuda-libs.sha256 cuda-stub vendored-terms.txt out pack-venv pack-root check-pack; do
    [ ! -e "${name}" ] || { echo "pack_ik: an earlier build used this checkout (${name} exists). Use a fresh one." >&2; return 2; }
  done
}

# Fetch the commit and build the server in the manylinux image. A CUDA build also copies the NVIDIA files unchanged
# and writes cuda-libs.sha256 and NOTICE-NVIDIA-CUDA. ik_llama_manylinux.sh installs the pinned build tools there.
build_server() {
  mkdir -p "${BIN}" "${LICENSES}"
  cached_docker_run -v "${PWD}:/work" -w /work \
    -e UPSTREAM_REPO -e UPSTREAM_COMMIT -e BACKEND \
    -e "BIN_DIR=/work/${BIN}" \
    -e SRC_DIR=/work/ik-src \
    -e SHA_FILE=/work/cuda-libs.sha256 \
    -e "NOTICE_FILE=/work/${LICENSES}/${NOTICE_NAME}" \
    -e "OWNER=$(id -u):$(id -g)" \
    "${MANYLINUX_IMAGE}" \
    bash /work/tools/wheel-build/ik_llama_manylinux.sh
  ls -l "${BIN}"
  if [ "${BACKEND}" = cuda ]; then cat cuda-libs.sha256; fi
  [ -s "${LICENSES}/${NOTICE_NAME}" ] || { echo "pack_ik: the build wrote no ${NOTICE_NAME}" >&2; return 1; }
  df -h / | tail -1
}

# Collect the licences of the server and the code it carries, and set LICENSE_EXPRESSION.
collect_licences() {
  local lic="${PWD}/${LICENSES}" file newline=$'\n'
  # The locale sets the order of the licence terms and of the list of the copied files, which are in the pack.
  local -x LC_ALL=C
  cp ik-src/LICENSE "${lic}/LICENSE-ik_llama.cpp"
  # The server compiles in two web pages and the sqlite_modern_cpp headers, all under skipped folders.
  bash tools/wheel-build/collect_vendored_licences.sh \
    --ship examples/server/public/index.html.gz \
    --ship examples/server/public_llamacpp/index_llamacpp.html.gz \
    --ship examples/server/sqlite_modern_cpp \
    ik-src "${lic}/THIRD-PARTY/ik_llama.cpp" vendored-terms.txt
  # The pack states every licence it carries: the terms of the cell, then the vendored terms.
  # A CPU server carries the OpenMP runtime of GCC, and the notice of that runtime states its term.
  LICENSE_EXPRESSION="$({
    printf '%s\n' "${LICENSE_TERMS// AND /${newline}}"
    tr -d '\r' < vendored-terms.txt | sort -u
    if [ "${BACKEND}" = cpu ]; then printf '%s\n' "${LIBGOMP_TERM}"; fi
  } | merge_terms)"
  echo "License-Expression: ${LICENSE_EXPRESSION}"
  for file in "${lic}"/LICENSE-*; do
    [ -s "${file}" ] || { echo "pack_ik: empty licence file ${file}" >&2; return 1; }
  done
  find "${lic}/THIRD-PARTY" -type f | wc -l
}

# Write the archive into out. Each member carries the commit time of the source. The subshell keeps that variable here.
write_archive() (
  epoch="$(bash tools/wheel-build/source_date_epoch.sh ik-src)"
  export "${epoch?}"
  write_pack python pack-root out --engine ik_llama.cpp --version "${PACK_VERSION}" \
    --build "${BUILD_NUMBER}" --platform-tag "${PLATFORM}" --backend "${BACKEND}" --license "${LICENSE_EXPRESSION}"
)

check_identity() {  # archive
  python -I tools/wheel-build/pack_archive.py verify "$1" --engine ik_llama.cpp \
    --version "${PACK_VERSION}" --build "${BUILD_NUMBER}" --platform-tag "${PLATFORM}" \
    --backend "${BACKEND}" --license "${LICENSE_EXPRESSION}"
}

# The server links the driver library, which a build host lacks. The toolkit stub stands in for it.
fetch_driver_stub() {
  mkdir cuda-stub
  docker run --rm -v "${PWD}/cuda-stub:/stub" \
    "${MANYLINUX_IMAGE}" \
    bash -euo pipefail -c 'curl --retry 5 --retry-all-errors -fsSL -o /etc/yum.repos.d/cuda-rhel9.repo https://developer.download.nvidia.com/compute/cuda/repos/rhel9/x86_64/cuda-rhel9.repo && dnf install -y cuda-driver-devel-12-4-12.4.127-1 && cp -L /usr/local/cuda-12.4/targets/x86_64-linux/lib/stubs/libcuda.so /stub/libcuda.so.1'
  ls -l cuda-stub
}

# Unpack the archive, check the libraries of its server and start it in the minimal image. The subshell keeps the variables here.
start_server() (  # archive
  root="${PWD}"
  python -I tools/wheel-build/pack_archive.py unpack "$1" check-pack
  bindir="${root}/check-pack/bin"
  echo "llama-server: ${bindir}/llama-server"
  ls -l "${bindir}"
  # The server runs in a container with no OpenMP runtime and no library path of this computer: a library that the
  # pack lacks stays missing there, where the runner and the build image would supply it.
  mounts=(-v "${bindir}:/pack:ro" -v "${root}/tools/wheel-build/check_server_minimal.sh:/check.sh:ro")
  paths=()
  if [ "${BACKEND}" = cuda ]; then
    # The NVIDIA files must match the files of the toolkit byte for byte (EULA 2.3).
    (cd "${bindir}" && sha256sum -c "${root}/cuda-libs.sha256")
    mounts+=(-v "${root}/cuda-stub:/stub:ro")
    paths=(-e LD_LIBRARY_PATH=/stub)
  fi
  bash tools/wheel-build/check_glibc_floor.sh "${bindir}"
  docker run --rm "${mounts[@]}" "${paths[@]}" "${MINIMAL_IMAGE}" bash /check.sh /pack/llama-server
)

main() {
  local archives
  cd "$(dirname "${BASH_SOURCE[0]}")/../.."
  require_inputs
  # The licence notice of the build: the NVIDIA EULA for CUDA, the runtime exception of libgomp for CPU.
  NOTICE_NAME=NOTICE-libgomp
  if [ "${BACKEND}" = cuda ]; then NOTICE_NAME=NOTICE-NVIDIA-CUDA; fi
  use_build_python
  build_server
  collect_licences
  write_archive
  # The archive sorts before its sha256 file.
  archives=(out/ik_llama.cpp-*)
  check_identity "${archives[0]}"
  python tools/wheel-build/check_ik_pack.py "${archives[0]}" "${BACKEND}" "${LICENSE_EXPRESSION}" "${UPSTREAM_COMMIT}" "${ADAPTER}" "${PIN_FILE}"
  if [ "${BACKEND}" = cuda ]; then fetch_driver_stub; fi
  start_server "${archives[0]}"
  # Only a pack that passed its checks reaches the output folder.
  mkdir -p "${OUT}"
  cp out/* "${OUT}/"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main
fi
