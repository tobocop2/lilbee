#!/usr/bin/env bash
# Build the llama.cpp engine pack of one cell. Run it from a fresh lilbee checkout:
#
#   OUT=/path/to/out BACKEND=cpu ... bash tools/wheel-build/pack_llama.sh
#
# The engine-packs repository sets the variables from its cells file (scripts/pack.sh):
#   UPSTREAM_REPO, UPSTREAM_TAG   the llama.cpp source; it must be the source pin of engine-versions.env
#   WHEEL_VERSION, BUILD_NUMBER   the version and the build number of the wheel
#   GO_LICENSES_VERSION           the go-licenses release
#   BACKEND, PLATFORM             the backend and the platform tag of the wheel
#   LICENSE_TERMS                 the licence terms of the cell, joined with " AND "
#   MANYLINUX_IMAGE               the image that compiles the server of a Linux cell
#   MACOSX_DEPLOYMENT_TARGET      the macOS floor of the Go tools
#   OUT                           the folder that receives the wheel and its sha256 file
#
# engine-versions.env holds the pins of llama-swap, gguf-parser and Go. The script leaves license-expression.txt,
# cuda-libs.sha256 and vs-licence.docx in the checkout, and out/ beside them. check_llama_wheel.sh reads them, and
# only a wheel that passes it reaches OUT.
#
# Every cell compiles the server from source. The script needs Python 3.12, Go, git and a gh login. A Linux cell needs
# docker; a macOS or Windows cell needs cmake and the toolkit of its backend. The build
# writes into the wheel project, so the script refuses a checkout that an earlier build used.

set -euo pipefail

# The mode of each file goes into the wheel.
umask 022

# shellcheck source=tools/wheel-build/pack_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_common.sh"

WHEEL_TREE=packaging/engine-wheel
BIN="${WHEEL_TREE}/lilbee_engine_llama_cpp/bin"
# The source trees that a CUDA configure fetched (CCCL), for the licence step.
CUDA_DEPS=""

require_inputs() {
  local os name names tools
  os="$(host_os)"
  names=(UPSTREAM_REPO UPSTREAM_TAG WHEEL_VERSION BUILD_NUMBER GO_LICENSES_VERSION BACKEND PLATFORM LICENSE_TERMS
    MACOSX_DEPLOYMENT_TARGET OUT)
  tools=(go git gh)
  if [ "${os}" = Linux ]; then
    names+=(MANYLINUX_IMAGE)
    # check_llama_wheel.sh runs ldd and objdump on a Linux wheel.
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
  for name in deps-build cuda-libs.sha256 license-expression.txt vs-licence.docx repaired out pack-venv check-venv \
    "${BIN}" "${WHEEL_TREE}/dist"; do
    [ ! -e "${name}" ] || { echo "pack_llama: an earlier build used this checkout (${name} exists). Use a fresh one." >&2; return 2; }
  done
}

# The compiler goes into the Go tools, so it is the pinned one. GOTOOLCHAIN=local stops a download of another one.
require_go() {
  local version
  export GOTOOLCHAIN=local
  version="$(go env GOVERSION | tr -d '\r')"
  [ "${version}" = "go${ENGINE_GO_VERSION}" ] \
    || { echo "pack_llama: Go ${ENGINE_GO_VERSION} is required, this computer has ${version}" >&2; return 2; }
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
  docker run --rm -v "${PWD}:/work" -w /work \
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
  docker run --rm -v "${PWD}:/work" -w /work \
    -e BACKEND -e UPSTREAM_REPO -e UPSTREAM_TAG \
    -e "BIN_DIR=/work/${BIN}" \
    -e "LICENSE_DIR=/work/${WHEEL_TREE}" \
    -e "OWNER=$(id -u):$(id -g)" \
    "${MANYLINUX_IMAGE}" \
    bash /work/tools/wheel-build/llama_gpu_manylinux.sh
  ls -l "${BIN}"
  df -h / | tail -1
}

# Build llama-swap and gguf-parser, and copy their licence files.
build_go_tools() {
  local bin="${PWD}/${BIN}" suffix=""
  if [ "$(host_os)" = Windows ]; then suffix=.exe; fi
  git clone -q --depth 1 --branch "${ENGINE_LLAMA_SWAP_VERSION}" https://github.com/mostlygeek/llama-swap.git "${WORK}/llama-swap"
  (cd "${WORK}/llama-swap" && go build -trimpath -o "${bin}/llama-swap${suffix}" .)
  cp "${WORK}/llama-swap/LICENSE.md" "${WHEEL_TREE}/LICENSE-llama-swap"
  git clone -q --depth 1 --branch "${ENGINE_GGUF_PARSER_REF}" "${ENGINE_GGUF_PARSER_REPO}" "${WORK}/gguf-parser-go"
  # The parser reports the version in main.Version. Without the stamp it reports v0.0.0.
  (cd "${WORK}/gguf-parser-go/cmd/gguf-parser" && go build -trimpath -ldflags "-X main.Version=${ENGINE_GGUF_PARSER_REF}" -o "${bin}/gguf-parser${suffix}" .)
  cp "${WORK}/gguf-parser-go/LICENSE" "${WHEEL_TREE}/LICENSE-gguf-parser"
}

# Collect the licences of llama.cpp and the code it carries. No cell links fetched TLS code or the web UI.
collect_llama_licences() {
  local deps=""
  git clone -q --depth 1 --branch "${UPSTREAM_TAG}" "https://github.com/${UPSTREAM_REPO}.git" "${WORK}/llama.cpp"
  if [ "${BACKEND}" = cuda ]; then deps="${CUDA_DEPS}"; fi
  bash tools/wheel-build/collect_vendored_licences.sh --skip tools/ui \
    "${WORK}/llama.cpp" "${PWD}/${WHEEL_TREE}/THIRD-PARTY/llama.cpp" "${WORK}/vendored-terms.txt" "${deps}"
}

# Set LICENSE_EXPRESSION: the terms of the cell, then the Go module licences, the Go library licence and the vendored
# llama.cpp licences.
name_licences() {
  local file newline=$'\n'
  LICENSE_EXPRESSION="$({
    printf '%s\n' "${LICENSE_TERMS// AND /${newline}}"
    { cat "${WORK}/names.txt" "${WORK}/vendored-terms.txt"; echo BSD-3-Clause; } | tr -d '\r' | sort -u
  } | merge_terms)"
  echo "License-Expression: ${LICENSE_EXPRESSION}"
  printf '%s\n' "${LICENSE_EXPRESSION}" > license-expression.txt
  for file in "${WHEEL_TREE}"/LICENSE-*; do
    [ -s "${file}" ] || { echo "pack_llama: empty licence file ${file}" >&2; return 1; }
  done
  find "${WHEEL_TREE}/THIRD-PARTY" -type f | wc -l
}

# Build the Go tools, collect every licence that they and llama.cpp carry, and set LICENSE_EXPRESSION.
build_tools_and_licences() {
  # The locale sets the order of the list of notices in the wheel. The macOS packs list them in the English order of
  # the macOS runner, the other packs in the order of the bytes.
  local -x LC_ALL=C
  if [ "$(host_os)" = macOS ]; then LC_ALL=en_US.UTF-8; fi
  gh api -H "Accept: application/vnd.github.raw" "repos/${UPSTREAM_REPO}/contents/LICENSE?ref=${UPSTREAM_TAG}" > "${WHEEL_TREE}/LICENSE-llama.cpp"
  build_go_tools
  collect_go_licences "${PWD}/${WHEEL_TREE}" "${WORK}/llama-swap" "${WORK}/gguf-parser-go/cmd/gguf-parser"
  collect_llama_licences
  name_licences
}

# Put the Visual C++ runtime beside the exe.
add_windows_runtime() {
  bash tools/wheel-build/bundle_windows_runtime.sh "${BIN}" "${WHEEL_TREE}/NOTICE-MICROSOFT-VC-RUNTIME" vs-licence.docx
}

# Delete each Visual C++ runtime DLL that no file of the Windows wheel imports. The build tools hold pefile by now.
prune_windows_runtime() {
  [ "$(host_os)" = Windows ] || return 0
  python tools/qa/assert_engine_bundle.py --prune-runtime "${BIN}"
  ls "${BIN}"
}

# Set the version, the licence expression and the licence files in the wheel project, and write the pin of the engine.
stamp_project() {
  (cd "${WHEEL_TREE}" && python - "${WHEEL_VERSION}" "${LICENSE_EXPRESSION}" \
    "llama-cpp-${UPSTREAM_TAG}+swap-${ENGINE_LLAMA_SWAP_VERSION}+gguf-${ENGINE_GGUF_PARSER_REF}" <<'PY'
import pathlib, re, sys
version, expression, pin = sys.argv[1:]
p = pathlib.Path("pyproject.toml")
text = re.sub(r'(?m)^version = ".*"$', f'version = "{version}"', p.read_text(), count=1)
# License-Expression in METADATA needs setuptools 77 or later; lilbee refuses a wheel without it.
text = text.replace('requires = ["setuptools>=68"]', 'requires = ["setuptools>=77"]', 1)
files = '["LICENSE-*", "NOTICE-*", "THIRD-PARTY/**"]'
text = text.replace('requires-python', 'license = "%s"\nlicense-files = %s\nrequires-python' % (expression, files), 1)
p.write_text(text)
# The text of this file is in the wheel, so it keeps the words that the published packs have.
pathlib.Path("lilbee_engine_llama_cpp/pins.py").write_text(
    '"""Engine build identity; written by the build-packs workflow."""\n\nENGINE_PIN = "%s"\n' % pin)
PY
  )
  grep -E '^(license|license-files|requires)' "${WHEEL_TREE}/pyproject.toml"
  cat "${WHEEL_TREE}/lilbee_engine_llama_cpp/pins.py"
}

# Build the wheel into the dist folder, and on macOS its repaired copy into repaired. The subshell keeps the build
# variables here.
build_wheel() (
  # The wheel build, the retag and delocate stamp every entry with the commit time of the llama.cpp tag.
  epoch="$(bash tools/wheel-build/source_date_epoch.sh "${WORK}/llama.cpp")"
  export "${epoch?}"
  # A relative path: Windows Python does not read a Git Bash path.
  files=(tools/wheel-build/build-tools.constraints)
  if [ "$(host_os)" = macOS ]; then files+=(tools/wheel-build/llama-tools-macos.constraints); fi
  if [ "$(host_os)" = Windows ]; then files+=(tools/wheel-build/windows-bundle-tools.constraints); fi
  install_build_tools python "${files[@]}"
  prune_windows_runtime
  (
    cd "${WHEEL_TREE}"
    build_wheel_with_tools python -C--build-option="--build-number=${BUILD_NUMBER}.${BACKEND}"
    python -m wheel tags --remove --platform-tag "${PLATFORM}" dist/*.whl
    ls dist
  )
  if [ "$(host_os)" = macOS ]; then repair_macos; fi
)

repair_macos() {
  local wheel
  # Fails when any Mach-O needs a newer macOS than the tag (macosx_14_0) allows.
  delocate-wheel --require-archs arm64 --require-target-macos-version 14.0 -w repaired "${WHEEL_TREE}"/dist/*.whl
  ls repaired
  for wheel in repaired/*.whl; do
    case "${wheel}" in *-macosx_14_0_arm64.whl) ;; *) echo "pack_llama: wrong tag on ${wheel}" >&2; return 1 ;; esac
    python -m zipfile -l "${wheel}" > wheel-listing.txt
    if grep -q '\.dylibs/' wheel-listing.txt; then echo "pack_llama: delocate grafted a library into ${wheel}" >&2; return 1; fi
  done
}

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
  local wheels
  cd "$(dirname "${BASH_SOURCE[0]}")/../.."
  require_inputs
  # shellcheck source=/dev/null
  . ./engine-versions.env
  require_source_pin
  require_go
  use_build_python
  # A checkout that another umask made holds other modes.
  if [ "$(host_os)" != Windows ]; then chmod -R u=rwX,go=rX "${WHEEL_TREE}"; fi
  WORK="$(mktemp -d)"
  mkdir -p "${BIN}"
  if [ "$(host_os)" != Linux ]; then build_native; elif [ "${BACKEND}" = cuda ]; then build_cuda; fi
  build_tools_and_licences
  if [ "${BACKEND}" = cuda ]; then
    python tools/wheel-build/llama_cuda_notice.py "${WHEEL_TREE}/NOTICE-NVIDIA-CUDA"
    wc -c "${WHEEL_TREE}/NOTICE-NVIDIA-CUDA"
  fi
  if [ "$(host_os)" = Linux ] && [ "${BACKEND}" != cuda ]; then build_gpu; fi
  if [ "$(host_os)" = Windows ]; then add_windows_runtime; fi
  stamp_project
  build_wheel
  if [ "$(host_os)" = macOS ]; then collect_wheel repaired out; else collect_wheel "${WHEEL_TREE}/dist" out; fi
  if [ "${BACKEND}" = rocm ]; then list_gfx_targets out/lilbee-linux-x86_64-rocm.gfx.txt; fi
  wheels=(out/*.whl)
  bash tools/wheel-build/check_llama_wheel.sh "${wheels[0]}"
  # Only a wheel that passed its checks reaches the output folder.
  mkdir -p "${OUT}"
  cp out/* "${OUT}/"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main
fi
