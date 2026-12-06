#!/usr/bin/env bash
# Build and check the OpenVINO Model Server engine pack. Run it from a fresh lilbee checkout:
#
#   OUT=/path/to/out BACKEND=openvino ... bash tools/wheel-build/pack_ovms.sh
#
# The archive, its digest, the version and the platform tag come from engines/ovms.env: the Ubuntu 22 archive on Linux
# and the Windows archive on Windows. The engine-packs repository sets the other variables from its cells file
# (scripts/pack.sh):
#   BACKEND, PLATFORM   the backend and the platform tag of the wheel; both must be the ones of engines/ovms.env
#   BUILD_NUMBER        the build number of the wheel
#   OUT                 the folder that receives the checked wheel and its sha256 file
#
# The script needs Python 3.12 and a gh login, and on Linux ldd. It stamps the wheel project in place, so it refuses a
# checkout that an earlier build used.

set -euo pipefail

# The mode of each file goes into the wheel.
umask 022

# shellcheck source=tools/wheel-build/pack_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_common.sh"

WHEEL_TREE=packaging/engine-wheel-ovms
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
  for name in upstream pack-venv wheel out "${WHEEL_TREE}/lilbee_engine_ovms/bin" "${WHEEL_TREE}/dist"; do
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
  line="$(python tools/wheel-build/repack_ovms.py "upstream/${ARCHIVE}" "${WHEEL_TREE}" | tr -d '\r')"
  [[ "${line}" =~ ^SOURCE_DATE_EPOCH=[0-9]+$ ]] || { echo "pack_ovms: no time of the server in '${line}'" >&2; return 1; }
  export SOURCE_DATE_EPOCH="${line#SOURCE_DATE_EPOCH=}"
  find "${WHEEL_TREE}" -maxdepth 3 -not -path '*/THIRD-PARTY/*' | sort
}

# Put the Visual C++ runtime beside ovms.exe, with the Microsoft notice.
add_windows_runtime() {
  [ "$(host_os)" = Windows ] || return 0
  bash tools/wheel-build/bundle_windows_runtime.sh "${WHEEL_TREE}/lilbee_engine_ovms/bin" "${WHEEL_TREE}/NOTICE-MICROSOFT-VC-RUNTIME"
}

# Refuse a licence file that is empty, then set the version, the licence expression and the licence files.
stamp_project() {
  local file
  for file in "${WHEEL_TREE}"/LICENSE-* "${WHEEL_TREE}"/NOTICE-*; do
    [ -s "${file}" ] || { echo "pack_ovms: empty licence file ${file}" >&2; return 1; }
  done
  LICENSE_EXPRESSION="$(python tools/wheel-build/check_ovms_wheel.py expression "${ADAPTER}" "${PLATFORM}" | tr -d '\r')"
  export LICENSE_EXPRESSION
  echo "License-Expression: ${LICENSE_EXPRESSION}"
  python tools/wheel-build/stamp_engine_wheel.py "${WHEEL_TREE}/pyproject.toml" "${OVMS_VERSION}" "${LICENSE_EXPRESSION}"
}

# Delete each Visual C++ runtime DLL that no file of the Windows pack imports, then refuse a DLL import that neither the
# pack nor Windows holds. Run it in the wheel project, after the build tools (pefile) are installed.
check_windows_imports() {
  [ "$(host_os)" = Windows ] || return 0
  # A relative path: Windows Python does not read a Git Bash path.
  python ../../tools/qa/assert_engine_bundle.py --prune-runtime lilbee_engine_ovms/bin
  # ze_loader.dll is the Level Zero loader of the Intel GPU and NPU driver; only this pack may import it.
  python ../../tools/qa/assert_engine_bundle.py --imports-only --allow ze_loader.dll lilbee_engine_ovms/bin
  ls lilbee_engine_ovms/bin
}

build_wheel() (
  cd "${WHEEL_TREE}"
  tools=(../../tools/wheel-build/build-tools.constraints)
  if [ "$(host_os)" = Windows ]; then tools+=(../../tools/wheel-build/windows-bundle-tools.constraints); fi
  install_build_tools python "${tools[@]}"
  check_windows_imports
  build_wheel_with_tools python -C--build-option="--build-number=${BUILD_NUMBER}.${BACKEND}"
  python -m wheel tags --remove --platform-tag "${PLATFORM}" dist/*.whl
  ls dist
)

# Print the path of a file of the installed wheel's bin folder, with forward slashes.
installed_tool() {  # venv-python file
  "$1" -c "import lilbee_engine_ovms as m, pathlib; print((pathlib.Path(m.__file__).parent / 'bin' / '$2').as_posix())" | tr -d '\r'
}

# Install the wheel and start its server, as the adapter launches it. On Linux the library folder is on LD_LIBRARY_PATH.
start_server() {  # wheel
  local server version
  python -m venv check-venv
  if [ "$(host_os)" = Windows ]; then
    # No pin: the wheel needs no other package, so pip installs this one local file.
    check-venv/Scripts/python -m pip install -q "$1"
    server="$(installed_tool check-venv/Scripts/python ovms.exe)"
  else
    check-venv/bin/python -m pip install -q "$1"
    server="$(installed_tool check-venv/bin/python ovms)"
    # The run path of the server does not reach libtbb, which a library loads: the adapter sets this variable too.
    export LD_LIBRARY_PATH="${server%/bin/ovms}/lib"
    assert_libraries_resolve "${server}"
  fi
  echo "server: ${server}"
  version="$("${server}" --version)"
  echo "${version}"
  grep -qF "${SERVER_PATTERN} ${OVMS_VERSION}" <<< "${version}" \
    || { echo "pack_ovms: the server says '${version}', not ${SERVER_PATTERN} ${OVMS_VERSION}" >&2; return 1; }
}

main() {
  local wheel
  cd "$(dirname "${BASH_SOURCE[0]}")/../.."
  require_inputs
  use_build_python
  repack
  add_windows_runtime
  stamp_project
  build_wheel
  collect_wheel "${WHEEL_TREE}/dist" wheel
  wheel="$(ls wheel/*.whl)"
  python tools/wheel-build/check_ovms_wheel.py wheel "${wheel}" "${OVMS_VERSION}" "${BUILD_NUMBER}.${BACKEND}" "${PLATFORM}" "${ADAPTER}"
  start_server "${wheel}"
  # Only a wheel that passed its checks reaches the output folder.
  mkdir -p "${OUT}"
  cp wheel/* "${OUT}/"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main
fi
