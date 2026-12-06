#!/bin/bash
# Check an engine server in a container that holds no OpenMP runtime: every library of the server resolves and the server
# starts. A build image holds libraries that a user's host may lack, so the check runs where only the libc of Debian is.
# pack_ik.sh mounts this file and the folder of the server into the container. The caller sets LD_LIBRARY_PATH for the
# NVIDIA driver library of a CUDA server.
#
#   check_server_minimal.sh <server>
#
# Reads MINIMAL_ROOT: the folder where the control looks for libraries (the root of the container, /, by default).

set -euo pipefail

server="${1:?the path of the server}"
root="${MINIMAL_ROOT:-/}"
# The control: the search finds the C library of the image and no OpenMP runtime.
found="$(find "${root}" -xdev \( -name 'libc.so.6' -o -name 'libgomp*' -o -name 'libomp*' \))"
grep -q 'libc\.so\.6$' <<< "${found}" || { echo "check_server_minimal: the control found no libc.so.6 under ${root}" >&2; exit 1; }
if grep -qE 'lib(gomp|omp)' <<< "${found}"; then
  echo "check_server_minimal: the container holds an OpenMP runtime: ${found}" >&2
  exit 1
fi
libraries="$(ldd "${server}")"
if grep 'not found' <<< "${libraries}"; then echo "check_server_minimal: ${server##*/} has an unresolved library" >&2; exit 1; fi
cd /
"${server}" --version
