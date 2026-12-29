#!/usr/bin/env bash
# Build the llama.cpp engine pack of one cell. Run it from a fresh lilbee checkout:
#
#   OUT=/path/to/out BACKEND=cpu ... bash tools/wheel-build/pack_llama.sh
#
# The engine-packs repository sets the variables from engines/cells.yml and engine-pins.json (scripts/pack.sh):
#   UPSTREAM_REPO, UPSTREAM_TAG   the llama.cpp source; it must be the source pin of engine-versions.env
#   PACK_VERSION, BUILD_NUMBER    the version and the build number of the pack
#   BACKEND, PLATFORM             the backend and the platform tag of the pack
#   LICENSE_TERMS                 the licence terms of the cell, joined with " AND "
#   MANYLINUX_IMAGE               the image that compiles the server of a Linux cell
#   MACOSX_DEPLOYMENT_TARGET      the macOS floor of the server
#   OUT                           the folder that receives the archive and its sha256 file
#
# The script leaves license-expression.txt, cuda-libs.sha256, vs-licence.docx and pack-root/ in the checkout, and out/
# beside them. check_llama_pack.sh reads the first three, and only a pack that passes it reaches OUT.
#
# Every cell compiles the server from source. The script needs Python 3.12, git and a gh login. A Linux cell needs
# docker; a macOS or Windows cell needs cmake and the toolkit of its backend. The build
# writes into the wheel project, so the script refuses a checkout that an earlier build used.
#   SCCACHE_DIR (optional) is the absolute path of the compiler cache of a Linux build; see pack_compiler_cache.sh.

set -euo pipefail

# shellcheck source=tools/wheel-build/pack_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_common.sh"
# shellcheck source=tools/wheel-build/pack_compiler_cache.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_compiler_cache.sh"

WHEEL_TREE=packaging/engine-wheel
BIN="${WHEEL_TREE}/lilbee_engine_llama_cpp/bin"
# The source trees that a CUDA configure fetched (CCCL), for the licence step.
CUDA_DEPS=""

require_inputs() {
  local os name names tools
  os="$(host_os)"
  names=(UPSTREAM_REPO UPSTREAM_TAG PACK_VERSION BUILD_NUMBER BACKEND PLATFORM LICENSE_TERMS
    MACOSX_DEPLOYMENT_TARGET OUT)
  tools=(git gh)
  if [ "${os}" = Linux ]; then
    names+=(MANYLINUX_IMAGE)
    # check_llama_pack.sh runs ldd and objdump on a Linux pack.
    tools+=(docker ldd objdump)
  else
    tools+=(cmake)
  fi
  for name in "${names[@]}"; do
    [ -n "${!name:-}" ] || { echo "pack_llama: ${name} is not set" >&2; return 2; }
  done
  for name in "${tools[@]}"; do
    command -v "${name}" > /dev/null || { echo "pack_llama: ${name} is not installed" >&2; return 2; }
  done
  for name in deps-build cuda-libs.sha256 license-expression.txt vs-licence.docx out pack-venv pack-root check-pack \
    "${BIN}"; do
    [ ! -e "${name}" ] || { echo "pack_llama: an earlier build used this checkout (${name} exists). Use a fresh one." >&2; return 2; }
  done
}

# The pack compiles the llama.cpp that lilbee pins, so GET /memory is in every cell.
require_source_pin() {
  local repo="${ENGINE_LLAMA_CPP_REPO#https://github.com/}"
  repo="${repo%.git}"
  if [ "${UPSTREAM_REPO}" != "${repo}" ] || [ "${UPSTREAM_TAG}" != "${ENGINE_LLAMA_CPP_REF}" ]; then
    echo "pack_llama: the cell builds ${UPSTREAM_REPO} at ${UPSTREAM_TAG}, and lilbee pins ${repo} at ${ENGINE_LLAMA_CPP_REF}" >&2
    return 2
  fi
}

# Build the server of a macOS or Windows cell on this computer, and note the source trees that it fetched.
build_native() {
  local toolkit="${BACKEND}"
  # The CUDA 12.4 toolkit of the runner.
  if [ "${toolkit}" = cuda ]; then
    toolkit=cu124
    # The CCCL tree that the configure step clones has paths over the Windows limit of git.
    export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.longpaths GIT_CONFIG_VALUE_0=true
  fi
  ENGINE_SERVER_ONLY=1 BACKEND="${toolkit}" LLAMA_CPP_REPO="https://github.com/${UPSTREAM_REPO}.git" \
    LLAMA_CPP_REF="${UPSTREAM_TAG}" LLAMA_BUILD_DIR="${WORK}/native" bash tools/wheel-build/build_llama_server.sh
  # A copy of the CCCL tree fails on Windows at its symlinks, so the licence step reads it in place.
  if [ "${BACKEND}" = cuda ]; then CUDA_DEPS="${WORK}/native/llama.cpp-${UPSTREAM_TAG}/server-build/_deps"; fi
}

# Build the server with CUDA. The licence step reads the source trees that the configure step of this build fetched.
build_cuda() {
  CUDA_DEPS="${PWD}/deps-build/_deps"
  cached_docker_run -v "${PWD}:/work" -w /work \
    -e UPSTREAM_REPO -e UPSTREAM_TAG -e "ENGINE_CUDA_CCCL_VERSION=${ENGINE_CUDA_CCCL_VERSION}" \
    -e "BIN_DIR=/work/${BIN}" \
    -e SHA_FILE=/work/cuda-libs.sha256 -e DEPS_DIR=/work/deps-build/_deps -e "OWNER=$(id -u):$(id -g)" \
    "${MANYLINUX_IMAGE}" \
    bash /work/tools/wheel-build/llama_cuda_manylinux.sh
  ls -l "${BIN}" deps-build/_deps
  cat cuda-libs.sha256
}

# Build the server for CPU, Vulkan or ROCm. A ROCm build also writes LICENSE-ROCm-*.
build_gpu() {
  cached_docker_run -v "${PWD}:/work" -w /work \
    -e BACKEND -e UPSTREAM_REPO -e UPSTREAM_TAG \
    -e "BIN_DIR=/work/${BIN}" \
    -e "LICENSE_DIR=/work/${WHEEL_TREE}" \
    -e "OWNER=$(id -u):$(id -g)" \
    "${MANYLINUX_IMAGE}" \
    bash /work/tools/wheel-build/llama_gpu_manylinux.sh
  ls -l "${BIN}"
  df -h / | tail -1
}

# Collect the licences of llama.cpp and the code it carries. No cell links fetched TLS code or the web UI.
collect_llama_licences() {
  local deps=""
  git clone -q --depth 1 --branch "${UPSTREAM_TAG}" "https://github.com/${UPSTREAM_REPO}.git" "${WORK}/llama.cpp"
  if [ "${BACKEND}" = cuda ]; then deps="${CUDA_DEPS}"; fi
  bash tools/wheel-build/collect_vendored_licences.sh --skip tools/ui \
    "${WORK}/llama.cpp" "${PWD}/${WHEEL_TREE}/THIRD-PARTY/llama.cpp" "${WORK}/vendored-terms.txt" "${deps}"
}

# Set LICENSE_EXPRESSION: the terms of the cell, then the vendored llama.cpp licences.
name_licences() {
  local file newline=$'\n'
  LICENSE_EXPRESSION="$({
    printf '%s\n' "${LICENSE_TERMS// AND /${newline}}"
    tr -d '\r' < "${WORK}/vendored-terms.txt" | sort -u
  } | merge_terms)"
  echo "License-Expression: ${LICENSE_EXPRESSION}"
  printf '%s\n' "${LICENSE_EXPRESSION}" > license-expression.txt
  for file in "${WHEEL_TREE}"/LICENSE-*; do
    [ -s "${file}" ] || { echo "pack_llama: empty licence file ${file}" >&2; return 1; }
  done
  find "${WHEEL_TREE}/THIRD-PARTY" -type f | wc -l
}

# Collect every licence that llama.cpp carries, and set LICENSE_EXPRESSION.
collect_licences() {
  # The locale sets the order of the list of notices in the pack. The macOS packs list them in the English order of
  # the macOS runner, the other packs in the order of the bytes.
  local -x LC_ALL=C
  if [ "$(host_os)" = macOS ]; then LC_ALL=en_US.UTF-8; fi
  gh api -H "Accept: application/vnd.github.raw" "repos/${UPSTREAM_REPO}/contents/LICENSE?ref=${UPSTREAM_TAG}" > "${WHEEL_TREE}/LICENSE-llama.cpp"
  collect_llama_licences
  name_licences
}

# Put the Visual C++ runtime beside the exe.
add_windows_runtime() {
  bash tools/wheel-build/bundle_windows_runtime.sh "${BIN}" "${WHEEL_TREE}/NOTICE-MICROSOFT-VC-RUNTIME" vs-licence.docx
}

# Delete each Visual C++ runtime DLL that no file of the Windows pack imports. pefile reads the import tables.
prune_windows_runtime() {
  install_build_tools python tools/wheel-build/windows-bundle-tools.constraints
  python tools/qa/assert_engine_bundle.py --prune-runtime "${BIN}"
  ls "${BIN}"
}

# Lay out the pack in pack-root: the server folder, and the licence files and notices of the wheel project.
stage_pack() {
  local file
  mkdir -p pack-root/bin pack-root/licenses
  cp -R "${BIN}/." pack-root/bin/
  for file in "${WHEEL_TREE}"/LICENSE-* "${WHEEL_TREE}"/NOTICE-* "${WHEEL_TREE}/THIRD-PARTY"; do
    [ ! -e "${file}" ] || cp -R "${file}" pack-root/licenses/
  done
}

# Write the archive into out. Each member carries the commit time of the llama.cpp tag. The subshell keeps that
# variable here.
write_archive() (
  epoch="$(bash tools/wheel-build/source_date_epoch.sh "${WORK}/llama.cpp")"
  export "${epoch?}"
  write_pack python pack-root out --engine llama.cpp --version "${PACK_VERSION}" --build "${BUILD_NUMBER}" \
    --platform-tag "${PLATFORM}" --backend "${BACKEND}" --license "${LICENSE_EXPRESSION}"
)

# Write the list of gfx targets that the rocBLAS kernels in the pack cover.
list_gfx_targets() {  # file
  local kernels name
  for kernels in "${BIN}"/rocblas/library/TensileLibrary_lazy_gfx*.dat; do
    [ -e "${kernels}" ] || continue
    name="${kernels##*/TensileLibrary_lazy_}"
    echo "${name%.dat}"
  done | sort -u > "$1"
  [ -s "$1" ] || { echo "pack_llama: the pack carries no rocBLAS kernels" >&2; return 1; }
  cat "$1"
}

main() {
  local archives
  cd "$(dirname "${BASH_SOURCE[0]}")/../.."
  require_inputs
  # shellcheck source=/dev/null
  . ./engine-versions.env
  require_source_pin
  use_build_python
  WORK="$(mktemp -d)"
  mkdir -p "${BIN}"
  if [ "$(host_os)" != Linux ]; then build_native; elif [ "${BACKEND}" = cuda ]; then build_cuda; fi
  collect_licences
  if [ "${BACKEND}" = cuda ]; then
    python tools/wheel-build/llama_cuda_notice.py "${WHEEL_TREE}/NOTICE-NVIDIA-CUDA"
    wc -c "${WHEEL_TREE}/NOTICE-NVIDIA-CUDA"
  fi
  if [ "$(host_os)" = Linux ] && [ "${BACKEND}" != cuda ]; then build_gpu; fi
  if [ "$(host_os)" = Windows ]; then
    add_windows_runtime
    prune_windows_runtime
  fi
  stage_pack
  write_archive
  if [ "${BACKEND}" = rocm ]; then list_gfx_targets out/lilbee-linux-x86_64-rocm.gfx.txt; fi
  # The archive sorts before its sha256 file.
  archives=(out/llama.cpp-*)
  bash tools/wheel-build/check_llama_pack.sh "${archives[0]}"
  # Only a pack that passed its checks reaches the output folder.
  mkdir -p "${OUT}"
  cp out/* "${OUT}/"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main
fi
