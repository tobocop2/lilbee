#!/usr/bin/env bash
# Build and check the Lemonade engine pack. Run it from a fresh lilbee checkout:
#
#   OUT=/path/to/out BACKEND=npu ... bash tools/wheel-build/pack_lemonade.sh
#
# The archive, its digest, the version and the platform tag come from engines/lemonade.env: the Ubuntu archive on Linux
# and the Windows archive on Windows. The engine-packs repository sets the other variables from its cells file
# (scripts/pack.sh):
#   BACKEND, PLATFORM   the backend and the platform tag of the wheel; both must be the ones of engines/lemonade.env
#   BUILD_NUMBER        the build number of the wheel
#   OUT                 the folder that receives the checked wheel and its sha256 file
#
# The pack holds no FastFlowLM (see engines/lemonade.env). The script needs Python 3.12 and a gh login, and on Linux
# ldd, apt-get and dpkg. It stamps the wheel project in place, so it refuses a checkout that an earlier build used.

set -euo pipefail

# The mode of each file goes into the wheel.
umask 022

# shellcheck source=tools/wheel-build/pack_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_common.sh"

WHEEL_TREE=packaging/engine-wheel-lemonade
ADAPTER=src/lilbee/providers/fleet/engines/lemonade.py
SERVER_PATTERN='lemond version'
HEALTH_WAIT_SECONDS=60

# Set ARCHIVE, ARCHIVE_SHA256 and PIN_PLATFORM from the pin file for the computer that builds.
pick_archive() {  # host-os
  case "$1" in
    Linux)
      ARCHIVE="${LEMONADE_ARCHIVE}"
      ARCHIVE_SHA256="${LEMONADE_ARCHIVE_SHA256}"
      PIN_PLATFORM="${LEMONADE_PLATFORM}"
      ;;
    Windows)
      ARCHIVE="${LEMONADE_WINDOWS_ARCHIVE}"
      ARCHIVE_SHA256="${LEMONADE_WINDOWS_ARCHIVE_SHA256}"
      PIN_PLATFORM="${LEMONADE_WINDOWS_PLATFORM}"
      ;;
    *)
      echo "pack_lemonade: no cell builds on $1" >&2
      return 2
      ;;
  esac
}

require_inputs() {
  local os name
  os="$(host_os)"
  # shellcheck source=/dev/null
  . engines/lemonade.env
  pick_archive "${os}"
  for name in BACKEND PLATFORM BUILD_NUMBER OUT; do
    [ -n "${!name:-}" ] || { echo "pack_lemonade: ${name} is not set" >&2; return 2; }
  done
  [ "${BACKEND}" = "${LEMONADE_BACKEND}" ] || { echo "pack_lemonade: the pin builds ${LEMONADE_BACKEND}, not ${BACKEND}" >&2; return 2; }
  [ "${PLATFORM}" = "${PIN_PLATFORM}" ] || { echo "pack_lemonade: the pin builds ${PIN_PLATFORM}, not ${PLATFORM}" >&2; return 2; }
  command -v gh > /dev/null || { echo "pack_lemonade: gh is not installed" >&2; return 2; }
  if [ "${os}" = Linux ]; then
    for name in ldd apt-get dpkg; do
      command -v "${name}" > /dev/null || { echo "pack_lemonade: ${name} is not installed" >&2; return 2; }
    done
  fi
  for name in upstream pack-venv wheel out libdrm "${WHEEL_TREE}/lilbee_engine_lemonade/bin" "${WHEEL_TREE}/dist"; do
    [ ! -e "${name}" ] || { echo "pack_lemonade: an earlier build used this checkout (${name} exists). Use a fresh one." >&2; return 2; }
  done
}

# Download the archive, compare it to the digest of the release and to the digest of the pin, and copy the server.
repack() {
  local line got
  fetch_release_asset "${LEMONADE_REPO}" "${LEMONADE_TAG}" "${ARCHIVE}" upstream
  got="$(sha256_line "upstream/${ARCHIVE}")"
  [ "${got%% *}" = "${ARCHIVE_SHA256}" ] \
    || { echo "pack_lemonade: ${ARCHIVE} has the digest ${got%% *}, the pin names ${ARCHIVE_SHA256}" >&2; return 1; }
  line="$(python tools/wheel-build/repack_lemonade.py "upstream/${ARCHIVE}" "${WHEEL_TREE}" | tr -d '\r')"
  [[ "${line}" =~ ^SOURCE_DATE_EPOCH=[0-9]+$ ]] || { echo "pack_lemonade: no time of the server in '${line}'" >&2; return 1; }
  export SOURCE_DATE_EPOCH="${line#SOURCE_DATE_EPOCH=}"
  find "${WHEEL_TREE}" -maxdepth 4 -not -path '*/THIRD-PARTY/*' | sort
}

# The Linux server needs libdrm_amdgpu.so.1, which the archive lacks. Take it from the Ubuntu package, with its notice.
add_libdrm() {
  [ "$(host_os)" = Linux ] || return 0
  local apt="${PWD}/libdrm/apt" options library notice
  mkdir -p "${apt}/lists/partial" "${apt}/cache/archives/partial" libdrm/deb libdrm/root
  options=(-o "Dir::State::lists=${apt}/lists" -o "Dir::Cache=${apt}/cache" -o Debug::NoLocking=1)
  apt-get "${options[@]}" update -qq
  (cd libdrm/deb && apt-get "${options[@]}" download libdrm-amdgpu1)
  dpkg -x libdrm/deb/libdrm-amdgpu1_*.deb libdrm/root
  library="$(find libdrm/root -name 'libdrm_amdgpu.so.1' | head -n 1)"
  notice="$(find libdrm/root -path '*/doc/libdrm-amdgpu1/copyright' | head -n 1)"
  [ -n "${library}" ] && [ -n "${notice}" ] || { echo "pack_lemonade: the libdrm-amdgpu1 package lacks the library or its notice" >&2; return 1; }
  mkdir -p "${WHEEL_TREE}/lilbee_engine_lemonade/lib" "${WHEEL_TREE}/THIRD-PARTY/libdrm"
  cp -L "${library}" "${WHEEL_TREE}/lilbee_engine_lemonade/lib/libdrm_amdgpu.so.1"
  cp -L "${notice}" "${WHEEL_TREE}/THIRD-PARTY/libdrm/copyright"
  chmod 644 "${WHEEL_TREE}/lilbee_engine_lemonade/lib/libdrm_amdgpu.so.1" "${WHEEL_TREE}/THIRD-PARTY/libdrm/copyright"
}

# Refuse a licence file that is empty, then set the version, the licence expression and the licence files.
stamp_project() {
  local file
  for file in "${WHEEL_TREE}"/LICENSE-* "${WHEEL_TREE}"/THIRD-PARTY/*/*; do
    [ -s "${file}" ] || { echo "pack_lemonade: empty licence file ${file}" >&2; return 1; }
  done
  LICENSE_EXPRESSION="$(python tools/wheel-build/check_lemonade_wheel.py expression "${ADAPTER}" | tr -d '\r')"
  export LICENSE_EXPRESSION
  echo "License-Expression: ${LICENSE_EXPRESSION}"
  python tools/wheel-build/stamp_engine_wheel.py "${WHEEL_TREE}/pyproject.toml" "${LEMONADE_VERSION}" "${LICENSE_EXPRESSION}"
}

# Refuse a DLL import that neither the pack nor Windows holds. Run it in the wheel project, after the build tools
# (pefile) are installed. The Windows server links its runtime statically, so it needs no Visual C++ file.
check_windows_imports() {
  [ "$(host_os)" = Windows ] || return 0
  # A relative path: Windows Python does not read a Git Bash path.
  python ../../tools/qa/assert_engine_bundle.py --imports-only lilbee_engine_lemonade/bin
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
  "$1" -c "import lilbee_engine_lemonade as m, pathlib; print((pathlib.Path(m.__file__).parent / 'bin' / '$2').as_posix())" | tr -d '\r'
}

# Start the server on a free port with empty folders, as the adapter does, and wait for its health route to answer.
serve_and_check() {  # server
  local port pid state=1 waited=0
  port="$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])' | tr -d '\r')"
  mkdir -p serve-check/cache serve-check/config
  "$1" --port "${port}" --host 127.0.0.1 --no-broadcast serve-check/cache serve-check/config > serve-check/log 2>&1 &
  pid=$!
  while [ "${waited}" -lt "${HEALTH_WAIT_SECONDS}" ]; do
    if curl -fsS "http://127.0.0.1:${port}/v1/health" > serve-check/health 2> /dev/null; then state=0; break; fi
    kill -0 "${pid}" 2> /dev/null || break
    sleep 1
    waited=$((waited + 1))
  done
  kill "${pid}" 2> /dev/null || true
  wait "${pid}" 2> /dev/null || true
  [ "${state}" -eq 0 ] || { echo "pack_lemonade: the server did not answer /v1/health" >&2; tail -n 20 serve-check/log >&2; return 1; }
  cat serve-check/health
  echo
  grep -qE "\"version\" *: *\"${LEMONADE_VERSION}\"" serve-check/health \
    || { echo "pack_lemonade: the health reply names another version than ${LEMONADE_VERSION}" >&2; return 1; }
}

# Install the wheel and start its server, as the adapter launches it. On Linux the library folder is on LD_LIBRARY_PATH.
start_server() {  # wheel
  local server version
  python -m venv check-venv
  if [ "$(host_os)" = Windows ]; then
    # No pin: the wheel needs no other package, so pip installs this one local file.
    check-venv/Scripts/python -m pip install -q "$1"
    server="$(installed_tool check-venv/Scripts/python lemond.exe)"
  else
    check-venv/bin/python -m pip install -q "$1"
    server="$(installed_tool check-venv/bin/python lemond)"
    export LD_LIBRARY_PATH="${server%/bin/lemond}/lib"
    assert_libraries_resolve "${server}"
  fi
  echo "server: ${server}"
  version="$("${server}" --version)"
  echo "${version}"
  grep -qF "${SERVER_PATTERN} ${LEMONADE_VERSION}" <<< "${version}" \
    || { echo "pack_lemonade: the server says '${version}', not ${SERVER_PATTERN} ${LEMONADE_VERSION}" >&2; return 1; }
  serve_and_check "${server}"
}

main() {
  local wheel
  cd "$(dirname "${BASH_SOURCE[0]}")/../.."
  require_inputs
  use_build_python
  repack
  add_libdrm
  stamp_project
  build_wheel
  collect_wheel "${WHEEL_TREE}/dist" wheel
  wheel="$(ls wheel/*.whl)"
  python tools/wheel-build/check_lemonade_wheel.py wheel "${wheel}" "${LEMONADE_VERSION}" "${BUILD_NUMBER}.${BACKEND}" "${PLATFORM}" "${ADAPTER}"
  start_server "${wheel}"
  # Only a wheel that passed its checks reaches the output folder.
  mkdir -p "${OUT}"
  cp wheel/* "${OUT}/"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main
fi
