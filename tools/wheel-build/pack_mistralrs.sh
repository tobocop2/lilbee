#!/usr/bin/env bash
# Build and check the mistral.rs engine pack of one cell. Run it from a fresh lilbee checkout:
#
#   OUT=/path/to/out BACKEND=cpu ... bash tools/wheel-build/pack_mistralrs.sh
#
# The engine-packs repository sets the variables from engines/cells.yml and engine-pins.json (scripts/pack.sh):
#   MISTRALRS_REPO, MISTRALRS_TAG   the upstream release
#   ASSET                           the archive of that release for this cell
#   BACKEND, PLATFORM               the backend and the platform tag of the pack
#   BUILD_NUMBER                    the build number of the pack
#   RUST_TARGET, RUST_FEATURES      the crate graph of the binary (empty for a cpu cell; a CUDA cell names the cuda features)
#   CUDA_VERSION, NCCL_TAG          a CUDA cell only: the toolkit of the upstream archive and the tag of its NCCL
#   CARGO_ABOUT_VERSION             the cargo-about release
#   ABOUT_TARGET                    the cargo-about build for this host
#   MISTRALRS_CHAT_MODEL            the model of the chat check
#   OUT                             the folder that receives the checked archive and its sha256 file
#
# The script needs Python 3.12, cargo, git and a gh login. It builds in pack-root/, so it refuses a
# checkout that an earlier build used.

set -euo pipefail

# shellcheck source=tools/wheel-build/pack_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_common.sh"

BIN=pack-root/bin
LICENSES=pack-root/licenses

require_inputs() {
  local name
  host_os > /dev/null
  for name in MISTRALRS_REPO MISTRALRS_TAG ASSET BACKEND PLATFORM BUILD_NUMBER RUST_TARGET CARGO_ABOUT_VERSION \
    ABOUT_TARGET MISTRALRS_CHAT_MODEL OUT; do
    [ -n "${!name:-}" ] || { echo "pack_mistralrs: ${name} is not set" >&2; return 2; }
  done
  if is_cuda; then
    for name in CUDA_VERSION NCCL_TAG RUST_FEATURES; do
      [ -n "${!name:-}" ] || { echo "pack_mistralrs: ${name} is not set for the CUDA cell ${BACKEND}" >&2; return 2; }
    done
  fi
  for name in upstream cargo-about mistral.rs pack-venv pack-root check-pack out; do
    [ ! -e "${name}" ] || { echo "pack_mistralrs: an earlier build used this checkout (${name} exists). Use a fresh one." >&2; return 2; }
  done
}

fetch_cargo_about() {
  local name tool
  name="cargo-about-${CARGO_ABOUT_VERSION}-${ABOUT_TARGET}.tar.gz"
  fetch_release_asset EmbarkStudios/cargo-about "${CARGO_ABOUT_VERSION}" "${name}" cargo-about
  tar -xzf "cargo-about/${name}" -C cargo-about
  tool="$(find cargo-about -type f \( -name cargo-about -o -name cargo-about.exe \) | head -n 1)"
  [ -n "${tool}" ] || { echo "pack_mistralrs: ${name} holds no cargo-about" >&2; return 1; }
  CARGO_ABOUT_BIN="${PWD}/${tool}"
}

collect_licences() {
  local third="${LICENSES}/THIRD-PARTY/mistral.rs" features=()
  git clone -q --depth 1 --branch "${MISTRALRS_TAG}" "https://github.com/${MISTRALRS_REPO}.git" mistral.rs
  if [ -n "${RUST_FEATURES:-}" ]; then features=(--features "${RUST_FEATURES}"); fi
  # The graph is the one that the release job builds: the locked crates for this target and these features.
  (cd mistral.rs && "${CARGO_ABOUT_BIN}" generate --format json --locked \
    -c ../tools/wheel-build/mistralrs-about.toml \
    -m mistralrs-cli/Cargo.toml --target "${RUST_TARGET}" ${features[@]+"${features[@]}"} \
    -o ../about.json)
  python tools/wheel-build/rust_licences.py about.json "${third}" | tr -d '\r' > crate-licences.txt
  cat crate-licences.txt
  mkdir -p "${LICENSES}"
  cp mistral.rs/LICENSE "${LICENSES}/LICENSE-mistral.rs"
  python tools/wheel-build/rust_notices.py about.json mistral.rs/Cargo.lock mistral.rs "${LICENSES}" | tr -d '\r' > notices.txt
  cat notices.txt
  find "${third}" -type f | wc -l
}

# Copy the tool into the pack and export the time of the tool as SOURCE_DATE_EPOCH.
repack() {
  local line
  line="$(python tools/wheel-build/repack_mistralrs.py "upstream/${ASSET}" "${BIN}" | tr -d '\r')"
  [[ "${line}" =~ ^SOURCE_DATE_EPOCH=[0-9]+$ ]] || { echo "pack_mistralrs: no time of the tool in '${line}'" >&2; return 1; }
  export SOURCE_DATE_EPOCH="${line#SOURCE_DATE_EPOCH=}"
  ls -lR "${BIN}"
}

is_cuda() {
  [[ "${BACKEND:-}" == cuda-sm* ]]
}

# The CUDA cells carry five libraries of NVIDIA. Four are in Attachment A of the CUDA EULA: the notice carries the EULA
# text and names them from their checksums. NCCL has its own BSD-3-Clause licence, which the tag of NCCL gives.
add_cuda_notices() {
  local lib="${BIN}/lib"
  is_cuda || return 0
  (cd "${lib}" && sha256sum -b libcudart.so.12 libcublas.so.12 libcublasLt.so.12 libcurand.so.10) > cuda-libs.sha256
  python tools/wheel-build/write_cuda_notice.py "${LICENSES}/NOTICE-NVIDIA-CUDA" "${CUDA_VERSION}" cuda-libs.sha256
  curl -fsSL --retry 3 "https://raw.githubusercontent.com/NVIDIA/nccl/${NCCL_TAG}/LICENSE.txt" > "${LICENSES}/LICENSE-NCCL"
  ls -l "${lib}"
}

add_windows_runtime() {
  [ "$(host_os)" = Windows ] || return 0
  bash tools/wheel-build/bundle_windows_runtime.sh "${BIN}" "${LICENSES}/NOTICE-MICROSOFT-VC-RUNTIME"
  ls "${BIN}"
}

# Set LICENSE_EXPRESSION and refuse an empty licence file.
name_licences() {
  local extra=(Apache-2.0 BSD-3-Clause) file
  if [ "$(host_os)" = Windows ]; then extra+=(LicenseRef-Microsoft-VC-Runtime); fi
  if is_cuda; then extra+=(LicenseRef-NVIDIA-CUDA-EULA); fi
  LICENSE_EXPRESSION="$({ echo MIT; cat crate-licences.txt; printf '%s\n' "${extra[@]}"; } | merge_terms)"
  export LICENSE_EXPRESSION
  echo "License-Expression: ${LICENSE_EXPRESSION}"
  for file in "${LICENSES}"/LICENSE-* "${LICENSES}"/NOTICE-* "${LICENSES}"/SOURCE-*; do
    [ -e "${file}" ] || continue
    [ -s "${file}" ] || { echo "empty licence file ${file}" >&2; return 1; }
  done
}

# Delete each Visual C++ runtime DLL that no file of the Windows pack imports. pefile reads the import tables.
prune_windows_runtime() {
  [ "$(host_os)" = Windows ] || return 0
  install_build_tools python tools/wheel-build/windows-bundle-tools.constraints
  python tools/qa/assert_engine_bundle.py --prune-runtime "${BIN}"
  ls "${BIN}"
}

# Write the archive into out. SOURCE_DATE_EPOCH, the time of the tool, is the time of every member.
write_archive() {
  write_pack python pack-root out --engine mistral.rs --version "${MISTRALRS_TAG#v}" --build "${BUILD_NUMBER}" \
    --platform-tag "${PLATFORM}" --backend "${BACKEND}" --license "${LICENSE_EXPRESSION}"
}

main() {
  local archives
  cd "$(dirname "${BASH_SOURCE[0]}")/../.."
  require_inputs
  use_build_python
  fetch_release_asset "${MISTRALRS_REPO}" "${MISTRALRS_TAG}" "${ASSET}" upstream
  ls -l upstream
  fetch_cargo_about
  collect_licences
  repack
  add_cuda_notices
  add_windows_runtime
  prune_windows_runtime
  name_licences
  write_archive
  # The archive sorts before its sha256 file.
  archives=(out/mistral.rs-*)
  bash tools/wheel-build/check_mistralrs_pack.sh "${archives[0]}" crate-licences.txt "${LICENSE_EXPRESSION}"
  # Only a pack that passed its check reaches the output folder.
  mkdir -p "${OUT}"
  cp out/* "${OUT}/"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main
fi
