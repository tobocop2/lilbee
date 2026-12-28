#!/usr/bin/env bash
# Build and check the OpenVINO Model Server engine pack. Run it from a fresh lilbee checkout:
#
#   OUT=/path/to/out BACKEND=openvino ... bash tools/wheel-build/pack_ovms.sh
#
# The archive, its digest, the version and the platform tag come from engines/ovms.env: the Ubuntu 22 archive on Linux
# and the Windows archive on Windows. The engine-packs repository sets the other variables from engines/cells.yml
# (scripts/pack.sh):
#   BACKEND, PLATFORM   the backend and the platform tag of the pack; both must be the ones of engines/ovms.env
#   BUILD_NUMBER        the build number of the pack
#   OUT                 the folder that receives the checked archive and its sha256 file
#
# The script needs Python 3.12 and a gh login, and on Linux ldd. It builds in pack-root/, so it refuses a
# checkout that an earlier build used.

set -euo pipefail

# The mode of each file goes into the pack.
umask 022

# shellcheck source=tools/wheel-build/pack_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_common.sh"

BIN=pack-root/bin
LICENSES=pack-root/licenses
ADAPTER=src/lilbee/providers/fleet/engines/ovms.py
SERVER_PATTERN='OpenVINO Model Server'
# The Visual C++ files that the files of the Windows archive import beyond the ones every Windows pack holds.
export VC_EXTRA_DLLS="concrt140.dll msvcp140_codecvt_ids.dll"

# Set ARCHIVE, ARCHIVE_SHA256 and PIN_PLATFORM from the pin file for the computer that builds.
pick_archive() {  # host-os
  case "$1" in
    Linux)
      ARCHIVE="${OVMS_ARCHIVE}"
      ARCHIVE_SHA256="${OVMS_ARCHIVE_SHA256}"
      PIN_PLATFORM="${OVMS_PLATFORM}"
      ;;
    Windows)
      ARCHIVE="${OVMS_WINDOWS_ARCHIVE}"
      ARCHIVE_SHA256="${OVMS_WINDOWS_ARCHIVE_SHA256}"
      PIN_PLATFORM="${OVMS_WINDOWS_PLATFORM}"
      ;;
    *)
      echo "pack_ovms: no cell builds on $1" >&2
      return 2
      ;;
  esac
}

require_inputs() {
  local os name
  os="$(host_os)"
  # shellcheck source=/dev/null
  . engines/ovms.env
  pick_archive "${os}"
  for name in BACKEND PLATFORM BUILD_NUMBER OUT; do
    [ -n "${!name:-}" ] || { echo "pack_ovms: ${name} is not set" >&2; return 2; }
  done
  [ "${BACKEND}" = "${OVMS_BACKEND}" ] || { echo "pack_ovms: the pin builds ${OVMS_BACKEND}, not ${BACKEND}" >&2; return 2; }
  [ "${PLATFORM}" = "${PIN_PLATFORM}" ] || { echo "pack_ovms: the pin builds ${PIN_PLATFORM}, not ${PLATFORM}" >&2; return 2; }
  command -v gh > /dev/null || { echo "pack_ovms: gh is not installed" >&2; return 2; }
  if [ "${os}" = Linux ]; then
    command -v ldd > /dev/null || { echo "pack_ovms: ldd is not installed" >&2; return 2; }
  fi
  for name in upstream pack-venv pack-root check-pack out; do
    [ ! -e "${name}" ] || { echo "pack_ovms: an earlier build used this checkout (${name} exists). Use a fresh one." >&2; return 2; }
  done
}

# Download the archive, compare it to the digest of the release and to the digest of the pin, and copy the server.
repack() {
  local line got
  fetch_release_asset "${OVMS_REPO}" "${OVMS_TAG}" "${ARCHIVE}" upstream
  got="$(sha256_line "upstream/${ARCHIVE}")"
  [ "${got%% *}" = "${ARCHIVE_SHA256}" ] \
    || { echo "pack_ovms: ${ARCHIVE} has the digest ${got%% *}, the pin names ${ARCHIVE_SHA256}" >&2; return 1; }
  line="$(python tools/wheel-build/repack_ovms.py "upstream/${ARCHIVE}" pack-root | tr -d '\r')"
  [[ "${line}" =~ ^SOURCE_DATE_EPOCH=[0-9]+$ ]] || { echo "pack_ovms: no time of the server in '${line}'" >&2; return 1; }
  export SOURCE_DATE_EPOCH="${line#SOURCE_DATE_EPOCH=}"
  find pack-root -maxdepth 3 -not -path '*/THIRD-PARTY/*' | sort
}

# Put the Visual C++ runtime beside ovms.exe, with the Microsoft notice.
add_windows_runtime() {
  [ "$(host_os)" = Windows ] || return 0
  bash tools/wheel-build/bundle_windows_runtime.sh "${BIN}" "${LICENSES}/NOTICE-MICROSOFT-VC-RUNTIME"
}

# Set LICENSE_EXPRESSION and refuse an empty licence file.
name_licences() {
  local file
  for file in "${LICENSES}"/LICENSE-* "${LICENSES}"/NOTICE-*; do
    [ -s "${file}" ] || { echo "pack_ovms: empty licence file ${file}" >&2; return 1; }
  done
  LICENSE_EXPRESSION="$(python tools/wheel-build/check_ovms_pack.py expression "${ADAPTER}" "${PLATFORM}" | tr -d '\r')"
  export LICENSE_EXPRESSION
  echo "License-Expression: ${LICENSE_EXPRESSION}"
}

# Delete each Visual C++ runtime DLL that no file of the Windows pack imports, then refuse a DLL import that neither the
# pack nor Windows holds. pefile reads the import tables.
check_windows_imports() {
  [ "$(host_os)" = Windows ] || return 0
  install_build_tools python tools/wheel-build/windows-bundle-tools.constraints
  python tools/qa/assert_engine_bundle.py --prune-runtime "${BIN}"
  # ze_loader.dll is the Level Zero loader of the Intel GPU and NPU driver; only this pack may import it.
  python tools/qa/assert_engine_bundle.py --imports-only --allow ze_loader.dll "${BIN}"
  ls "${BIN}"
}

# Write the archive into out. SOURCE_DATE_EPOCH, the time of the server, is the time of every member.
write_archive() {
  write_pack python pack-root out --engine ovms --version "${OVMS_VERSION}" --build "${BUILD_NUMBER}" \
    --platform-tag "${PLATFORM}" --backend "${BACKEND}" --license "${LICENSE_EXPRESSION}"
}

check_identity() {  # archive
  python -I tools/wheel-build/pack_archive.py verify "$1" --engine ovms --version "${OVMS_VERSION}" \
    --build "${BUILD_NUMBER}" --platform-tag "${PLATFORM}" --backend "${BACKEND}" --license "${LICENSE_EXPRESSION}"
}

# Unpack the archive and start its server, as the adapter launches it. On Linux the library folder is on
# LD_LIBRARY_PATH. The subshell keeps that variable here.
start_server() (  # archive
  server="${PWD}/check-pack/bin/ovms"
  python -I tools/wheel-build/pack_archive.py unpack "$1" check-pack
  if [ "$(host_os)" = Windows ]; then
    server="${server}.exe"
  else
    # The run path of the server does not reach libtbb, which a library loads: the adapter sets this variable too.
    export LD_LIBRARY_PATH="${PWD}/check-pack/lib"
    assert_libraries_resolve "${server}"
  fi
  echo "server: ${server}"
  version="$("${server}" --version)"
  echo "${version}"
  grep -qF "${SERVER_PATTERN} ${OVMS_VERSION}" <<< "${version}" \
    || { echo "pack_ovms: the server says '${version}', not ${SERVER_PATTERN} ${OVMS_VERSION}" >&2; return 1; }
)

main() {
  local archives
  cd "$(dirname "${BASH_SOURCE[0]}")/../.."
  require_inputs
  use_build_python
  repack
  add_windows_runtime
  check_windows_imports
  name_licences
  write_archive
  # The archive sorts before its sha256 file.
  archives=(out/ovms-*)
  check_identity "${archives[0]}"
  python tools/wheel-build/check_ovms_pack.py pack "${archives[0]}" "${PLATFORM}" "${ADAPTER}"
  start_server "${archives[0]}"
  # Only a pack that passed its checks reaches the output folder.
  mkdir -p "${OUT}"
  cp out/* "${OUT}/"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main
fi
