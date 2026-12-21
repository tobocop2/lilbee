#!/bin/bash
# Check an engine server in a container that holds no OpenMP runtime: every library of the server resolves and the server
# starts. A build image holds libraries that a user's host may lack, so the check runs where only the libc of the image is.
# pack_ik.sh and the engine build steps mount this file and the folder of the server into the container. The caller sets
# LD_LIBRARY_PATH for the NVIDIA driver library of a CUDA server.
#
#   check_server_minimal.sh [--bundle] [--no-exec] <server>
#
#   --bundle   also resolve every shared library beside the server, and list the devices so that the server opens each backend
#   --no-exec  do not start the server, and leave libcuda.so.1 to the driver of the host: a CUDA server needs a GPU to start
#
# Reads MINIMAL_ROOT: the folder where the control looks for libraries (the root of the container, /, by default).

set -euo pipefail

bundle=""
no_exec=""
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --bundle) bundle=1 ;;
    --no-exec) no_exec=1 ;;
    *) echo "check_server_minimal: unknown option $1" >&2; exit 1 ;;
  esac
  shift
done
server="${1:?the path of the server}"
root="${MINIMAL_ROOT:-/}"
# The control: the search finds the C library of the image and no OpenMP runtime.
found="$(find "${root}" -xdev \( -name 'libc.so.6' -o -name 'libgomp*' -o -name 'libomp*' \))"
grep -q 'libc\.so\.6$' <<< "${found}" || { echo "check_server_minimal: the control found no libc.so.6 under ${root}" >&2; exit 1; }
if grep -qE 'lib(gomp|omp)' <<< "${found}"; then
  echo "check_server_minimal: the container holds an OpenMP runtime: ${found}" >&2
  exit 1
fi

files=("${server}")
if [ -n "${bundle}" ]; then
  libraries=("${server%/*}"/*.so*)
  # An unmatched glob stays a pattern, and the next test refuses it.
  files+=("${libraries[@]}")
  [ "${#files[@]}" -ge 2 ] || { echo "check_server_minimal: the bundle holds ${#files[@]} loadable files" >&2; exit 1; }
fi
status=0
for file in "${files[@]}"; do
  [ -f "${file}" ] || { echo "check_server_minimal: no file ${file}" >&2; exit 1; }
  # ldd exits non-zero for a file it cannot read, which stops the script: a missing line alone would read as a pass.
  resolved="$(ldd "${file}")"
  missing="$(grep 'not found' <<< "${resolved}" || true)"
  if [ -n "${no_exec}" ]; then missing="$(grep -v 'libcuda\.so\.1' <<< "${missing}" || true)"; fi
  if [ -n "${missing}" ]; then
    echo "${missing}"
    echo "check_server_minimal: ${file##*/} has an unresolved library" >&2
    status=1
  fi
done
[ "${status}" = 0 ] || exit 1
cd /
if [ -z "${no_exec}" ]; then
  "${server}" --version
  if [ -n "${bundle}" ]; then "${server}" --list-devices; fi
fi
