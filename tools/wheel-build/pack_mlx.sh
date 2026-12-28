#!/usr/bin/env bash
# Build and check the mlx engine pack of its one cell. Run it from a fresh lilbee checkout:
#
#   OUT=/path/to/out BACKEND=metal ... bash tools/wheel-build/pack_mlx.sh
#
# The engine-packs repository sets the variables from engines/cells.yml and engine-pins.json (scripts/pack.sh):
#   BACKEND, PLATFORM   the backend and the platform tag of the pack: MLX_BACKEND and MLX_PLATFORM of engines/mlx.env
#   BUILD_NUMBER        the build number of the pack
#   LICENSE_TERMS       the licence terms of mlx-lm and mlx, which the licence expression of the pack starts with
#   OUT                 the folder that receives the checked archive, its sha256 file and its licence expression
#
# The other pins of the build are in engines/mlx.env. tools/wheel-build/mlx_pack.sh builds the pack root. The script
# needs macOS on arm64, Python 3.12, curl and zstd. It refuses a checkout that an earlier build used.

set -euo pipefail

# The mode of each file goes into the pack.
umask 022

# shellcheck source=tools/wheel-build/pack_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_common.sh"

PIN=engines/mlx.env

# Print the value of one key of the pin file.
pin_value() (  # key
  # shellcheck source=/dev/null
  . "./${PIN}" && printf '%s\n' "${!1}"
)

require_inputs() {
  local name want
  for name in BACKEND PLATFORM BUILD_NUMBER LICENSE_TERMS OUT; do
    [ -n "${!name:-}" ] || { echo "pack_mlx: ${name} is not set" >&2; return 2; }
  done
  [ "$(host_os)" = macOS ] || { echo "pack_mlx: the mlx pack builds on macOS only" >&2; return 2; }
  for name in curl zstd; do
    command -v "${name}" > /dev/null || { echo "pack_mlx: ${name} is not installed" >&2; return 2; }
  done
  want="$(pin_value MLX_BACKEND)"
  [ "${BACKEND}" = "${want}" ] || { echo "pack_mlx: the cell names the backend ${BACKEND}; ${PIN} names ${want}" >&2; return 2; }
  want="$(pin_value MLX_PLATFORM)"
  [ "${PLATFORM}" = "${want}" ] || { echo "pack_mlx: the cell names the platform ${PLATFORM}; ${PIN} names ${want}" >&2; return 2; }
  for name in out pack-venv check-pack; do
    [ ! -e "${name}" ] || { echo "pack_mlx: an earlier build used this checkout (${name} exists). Use a fresh one." >&2; return 2; }
  done
}

# Set LICENSE_EXPRESSION from the build. It must start with the terms of the cell.
read_expression() {  # file
  LICENSE_EXPRESSION="$(cat "$1")"
  case "${LICENSE_EXPRESSION}" in
    "${LICENSE_TERMS}" | "${LICENSE_TERMS} AND "*) ;;
    *)
      echo "pack_mlx: the licence expression '${LICENSE_EXPRESSION}' does not start with the cell terms '${LICENSE_TERMS}'" >&2
      return 1
      ;;
  esac
  echo "License-Expression: ${LICENSE_EXPRESSION}"
}

write_archive() {
  write_pack python out/pack-root out/archive --engine mlx --version "$(pin_value MLX_LM_VERSION)" \
    --build "${BUILD_NUMBER}" --platform-tag "${PLATFORM}" --backend "${BACKEND}" --license "${LICENSE_EXPRESSION}"
}

check_identity() {  # archive
  python -I tools/wheel-build/pack_archive.py verify "$1" --engine mlx --version "$(pin_value MLX_LM_VERSION)" \
    --build "${BUILD_NUMBER}" --platform-tag "${PLATFORM}" --backend "${BACKEND}" --license "${LICENSE_EXPRESSION}"
}

# Unpack the archive and ask its chat server for its help: the bundled interpreter loads mlx-lm, mlx and Metal.
start_server() {  # archive
  local server="${PWD}/check-pack/bin/mlx-lm-server"
  python -I tools/wheel-build/pack_archive.py unpack "$1" check-pack
  echo "server: ${server}"
  (cd / && "${server}" --help > /dev/null) \
    || { echo "pack_mlx: the chat server of the pack does not start" >&2; return 1; }
}

main() {
  local archives
  cd "$(dirname "${BASH_SOURCE[0]}")/../.."
  require_inputs
  use_build_python
  install_build_tools python tools/wheel-build/build-tools.constraints tools/wheel-build/mlx-tools-macos.constraints
  mkdir out
  bash tools/wheel-build/mlx_pack.sh out
  read_expression out/license-expression.txt
  write_archive
  # The archive sorts before its sha256 file.
  archives=(out/archive/mlx-*)
  check_identity "${archives[0]}"
  start_server "${archives[0]}"
  cp out/license-expression.txt out/archive/
  # Only a pack that passed its checks reaches the output folder.
  mkdir -p "${OUT}"
  cp out/archive/* "${OUT}/"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main
fi
