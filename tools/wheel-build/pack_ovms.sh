#!/usr/bin/env bash
# Build and check the OpenVINO Model Server engine pack. Run it from a fresh lilbee checkout:
#
#   OUT=/path/to/out BACKEND=openvino ... bash tools/wheel-build/pack_ovms.sh
#
# The archive, its digest, the version and the platform tag come from engines/ovms.env. The engine-packs repository
# sets the other variables from its cells file (scripts/pack.sh):
#   BACKEND, PLATFORM   the backend and the platform tag of the wheel; both must be the ones of engines/ovms.env
#   BUILD_NUMBER        the build number of the wheel
#   OUT                 the folder that receives the checked wheel and its sha256 file
#
# The script needs Linux, Python 3.12, ldd and a gh login. It stamps the wheel project in place, so it refuses a
# checkout that an earlier build used.

set -euo pipefail

# The mode of each file goes into the wheel.
umask 022

# shellcheck source=tools/wheel-build/pack_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_common.sh"

WHEEL_TREE=packaging/engine-wheel-ovms
ADAPTER=src/lilbee/providers/fleet/engines/ovms.py
SERVER_PATTERN='OpenVINO Model Server'

require_inputs() {
  local os name
  os="$(host_os)"
  [ "${os}" = Linux ] || { echo "pack_ovms: no cell builds on ${os}" >&2; return 2; }
  # shellcheck source=/dev/null
  . engines/ovms.env
  for name in BACKEND PLATFORM BUILD_NUMBER OUT; do
    [ -n "${!name:-}" ] || { echo "pack_ovms: ${name} is not set" >&2; return 2; }
  done
  [ "${BACKEND}" = "${OVMS_BACKEND}" ] || { echo "pack_ovms: the pin builds ${OVMS_BACKEND}, not ${BACKEND}" >&2; return 2; }
  [ "${PLATFORM}" = "${OVMS_PLATFORM}" ] || { echo "pack_ovms: the pin builds ${OVMS_PLATFORM}, not ${PLATFORM}" >&2; return 2; }
  for name in ldd gh; do
    command -v "${name}" > /dev/null || { echo "pack_ovms: ${name} is not installed" >&2; return 2; }
  done
  for name in upstream pack-venv wheel out "${WHEEL_TREE}/lilbee_engine_ovms/bin" "${WHEEL_TREE}/dist"; do
    [ ! -e "${name}" ] || { echo "pack_ovms: an earlier build used this checkout (${name} exists). Use a fresh one." >&2; return 2; }
  done
}

# Download the archive, compare it to the digest of the release and to the digest of the pin, and copy the server.
repack() {
  local line got
  fetch_release_asset "${OVMS_REPO}" "${OVMS_TAG}" "${OVMS_ARCHIVE}" upstream
  got="$(sha256_line "upstream/${OVMS_ARCHIVE}")"
  [ "${got%% *}" = "${OVMS_ARCHIVE_SHA256}" ] \
    || { echo "pack_ovms: ${OVMS_ARCHIVE} has the digest ${got%% *}, the pin names ${OVMS_ARCHIVE_SHA256}" >&2; return 1; }
  line="$(python tools/wheel-build/repack_ovms.py "upstream/${OVMS_ARCHIVE}" "${WHEEL_TREE}" | tr -d '\r')"
  [[ "${line}" =~ ^SOURCE_DATE_EPOCH=[0-9]+$ ]] || { echo "pack_ovms: no time of the server in '${line}'" >&2; return 1; }
  export SOURCE_DATE_EPOCH="${line#SOURCE_DATE_EPOCH=}"
  find "${WHEEL_TREE}" -maxdepth 3 -not -path '*/THIRD-PARTY/*' | sort
}

# Refuse a licence file that is empty, then set the version, the licence expression and the licence files.
stamp_project() {
  local file
  for file in "${WHEEL_TREE}"/LICENSE-* "${WHEEL_TREE}"/NOTICE-*; do
    [ -s "${file}" ] || { echo "pack_ovms: empty licence file ${file}" >&2; return 1; }
  done
  LICENSE_EXPRESSION="$(python tools/wheel-build/check_ovms_wheel.py expression "${ADAPTER}" | tr -d '\r')"
  export LICENSE_EXPRESSION
  echo "License-Expression: ${LICENSE_EXPRESSION}"
  python tools/wheel-build/stamp_engine_wheel.py "${WHEEL_TREE}/pyproject.toml" "${OVMS_VERSION}" "${LICENSE_EXPRESSION}"
}

build_wheel() (
  cd "${WHEEL_TREE}"
  install_build_tools python ../../tools/wheel-build/build-tools.constraints
  build_wheel_with_tools python -C--build-option="--build-number=${BUILD_NUMBER}.${BACKEND}"
  python -m wheel tags --remove --platform-tag "${PLATFORM}" dist/*.whl
  ls dist
)

# Install the wheel and start its server with the library folder on LD_LIBRARY_PATH, as the adapter launches it.
start_server() {  # wheel
  local server version
  python -m venv check-venv
  # No pin: the wheel needs no other package, so pip installs this one local file.
  check-venv/bin/python -m pip install -q "$1"
  server="$(check-venv/bin/python -c "import lilbee_engine_ovms as m, pathlib; print(pathlib.Path(m.__file__).parent / 'bin' / 'ovms')")"
  echo "server: ${server}"
  # The run path of the server does not reach libtbb, which a library loads: the adapter sets this variable too.
  export LD_LIBRARY_PATH="${server%/bin/ovms}/lib"
  assert_libraries_resolve "${server}"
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
