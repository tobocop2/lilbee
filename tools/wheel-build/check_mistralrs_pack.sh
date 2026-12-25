#!/usr/bin/env bash
# Check one mistral.rs engine pack: its name and pack.json, the macOS floor of its Metal libraries, its licences, and
# that the tool starts on this computer.
#
#   check_mistralrs_pack.sh <archive> <crate-licences> <licence-expression>
#
# <crate-licences> is the list of licence ids that rust_licences.py prints, one per line. The check unpacks the archive
# into check-pack/ of the current folder.
# Reads:
#   MISTRALRS_TAG          the upstream release, which gives the version of the pack
#   BACKEND, PLATFORM      the backend and the platform tag of the pack (cuda-sm<NN> for a CUDA pack)
#   BUILD_NUMBER           the build number that the pack must have
#   MISTRALRS_CHAT_MODEL   the model of the chat check, which a cpu pack must answer

set -euo pipefail

# shellcheck source=tools/wheel-build/pack_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_common.sh"

refuse() {
  echo "check_mistralrs_pack: $1" >&2
  return 1
}

check_identity() {  # archive licence-expression
  python -I "$(dirname "${BASH_SOURCE[0]}")/pack_archive.py" verify "$1" --engine mistral.rs \
    --version "${MISTRALRS_TAG#v}" --build "${BUILD_NUMBER}" --platform-tag "${PLATFORM}" --backend "${BACKEND}" \
    --license "$2"
}

# Fail when a Metal library of the pack targets a newer macOS than the platform names. The result is a lower bound:
# the tool also makes a residency set, a class of macOS 15, for every Metal device, and no file of the pack states that
# floor.
check_metal_floor() {  # pack-folder
  [ "${BACKEND}" = metal ] || return 0
  python "$(dirname "${BASH_SOURCE[0]}")/metal_floor.py" "$1" "${PLATFORM}"
}

# Fail unless the pack holds the file.
packed() {  # pack-folder path name
  test -f "$1/$2" || refuse "pack lacks $3"
}

# Fail unless a folder of the pack holds a file.
packed_folder() {  # pack-folder path name
  [ -n "$(find "$1/$2" -type f -print -quit 2>/dev/null)" ] || refuse "pack lacks $3"
}

check_licences() {  # pack-folder crate-licences expression
  local pack="$1" crates="$2" expression="$3" listed pair
  if ! listed="$(cat "${crates}")" || [ -z "${listed}" ]; then
    refuse "no crate licences in ${crates}"
    return 1
  fi
  packed "${pack}" licenses/LICENSE-mistral.rs "the mistral.rs licence" || return 1
  packed_folder "${pack}" licenses/THIRD-PARTY/mistral.rs "the crate licences" || return 1
  packed_folder "${pack}" licenses/THIRD-PARTY/vendored "the vendored notices" || return 1
  for pair in MPL-2.0:SOURCE-MPL-2.0 OpenSSL:NOTICE-OpenSSL; do
    if grep -qx "${pair%%:*}" <<< "${listed}"; then
      packed "${pack}" "licenses/${pair#*:}" "${pair#*:}" || return 1
    fi
  done
  if [ "$(host_os)" = Windows ]; then
    packed "${pack}" licenses/NOTICE-MICROSOFT-VC-RUNTIME "the Visual C++ runtime notice" || return 1
  fi
  if is_cuda; then
    for pair in NOTICE-NVIDIA-CUDA LICENSE-NCCL; do
      packed "${pack}" "licenses/${pair}" "${pair}" || return 1
    done
    grep -qF "LicenseRef-NVIDIA-CUDA-EULA" <<< "${expression}" || refuse "the licence expression lacks LicenseRef-NVIDIA-CUDA-EULA" || return 1
  fi
}

is_cuda() {
  [[ "${BACKEND}" == cuda-sm* ]]
}

# Fail when the folder of the tool lacks one of the five CUDA libraries that the tool finds through $ORIGIN/lib.
check_cuda_libs() {  # lib folder
  local name
  for name in libcudart.so.12 libnccl.so.2 libcublas.so.12 libcublasLt.so.12 libcurand.so.10; do
    [ -f "$1/${name}" ] || refuse "pack lacks bin/lib/${name}" || return 1
  done
}

# Fail when a library of the output of `otool -L` is outside the system folders.
only_system_libraries() {
  ! awk 'NR > 1 {print $1}' | grep -v -E '^(/usr/lib/|/System/Library/)'
}

start_tool() {  # pack-folder
  local os tools exe bindir="$1/bin" libraries
  os="$(host_os)"
  tools="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  exe="${bindir}/mistralrs"
  if [ "${os}" = Windows ]; then exe="${exe}.exe"; fi
  echo "mistralrs: ${exe}"
  [ -f "${exe}" ] || refuse "pack lacks ${exe##*/}" || return 1
  if [ "${os}" != Windows ]; then [ -x "${exe}" ] || refuse "the tool of the pack is not executable" || return 1; fi
  ls -R "${bindir}"
  if [ "${os}" = Windows ]; then
    # Each DLL and exe of the pack may import only a DLL that the pack holds or Windows provides.
    python "${tools}/qa/assert_engine_bundle.py" --imports-only "${bindir}" || refuse "a file of the pack imports a DLL that nothing provides"
  fi
  if [ "${os}" = macOS ]; then
    libraries="$(otool -L "${exe}")" || refuse "otool failed on ${exe}" || return 1
    echo "${libraries}"
    only_system_libraries <<< "${libraries}" || refuse "the binary loads a library outside the system"
  fi
  # A CUDA tool needs libcuda.so.1 of the driver, which a build runner lacks: it stops at the library check.
  if is_cuda; then check_cuda_libs "${bindir}/lib"; return; fi
  cd /
  "${exe}" --version || refuse "the tool of the pack does not start"
  # A Metal cell needs a device to serve a model: it stops at the version and the library check.
  if [ "${BACKEND}" = cpu ]; then
    HF_HOME="${RUNNER_TEMP:-$(mktemp -d)}/hf" python "${tools}/qa/check_mistralrs_chat.py" "${exe}" "${MISTRALRS_CHAT_MODEL:?}"
  fi
}

main() {
  local pack="${PWD}/check-pack"
  if [ "$#" -ne 3 ]; then
    echo "usage: check_mistralrs_pack.sh <archive> <crate-licences> <licence-expression>" >&2
    return 2
  fi
  # Files of an earlier check would stand in for files that this archive lacks.
  [ ! -e "${pack}" ] || { echo "check_mistralrs_pack: an earlier check used this folder (check-pack exists). Use a fresh one." >&2; return 2; }
  check_identity "$1" "$3"
  python -I "$(dirname "${BASH_SOURCE[0]}")/pack_archive.py" unpack "$1" "${pack}"
  check_metal_floor "${pack}"
  check_licences "${pack}" "$2" "$3"
  start_tool "${pack}"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi
