#!/usr/bin/env bash
# The compiler cache of the Linux pack builds, which SCCACHE_DIR turns on. Source this file.
#
# sccache reuses an object when the source it hashes, the arguments and the compiler are equal, also across commits
# and build images. Its preprocessor cache mode skips the preprocessor and misses a header that appears earlier on the
# include path, so it is off.

SCCACHE_VERSION=0.23.0
SCCACHE_SHA256=14a7dbbc66390341a5107c442d01e2c79b384d9730eaa5e480c7fbb75133fecb

# docker run --rm for a build container, which gets the cache folder of the host. A folder that cannot be written
# leaves the build without the cache.
cached_docker_run() {
  if [ -n "${SCCACHE_DIR:-}" ]; then
    if mkdir -p "${SCCACHE_DIR}" && [ -w "${SCCACHE_DIR}" ]; then
      set -- -v "${SCCACHE_DIR}:/sccache" -e SCCACHE_DIR=/sccache -e SCCACHE_CACHE_SIZE "$@"
    else
      echo "cannot write ${SCCACHE_DIR}: the build runs without the compiler cache" >&2
    fi
  fi
  docker run --rm "$@"
}

# In a build container, put sccache in front of every compiler of CMake and Cargo. It prints its counts at the exit of
# the build and leaves the cache to OWNER. A failed download leaves the build without the cache.
use_compiler_cache() {
  [ -n "${SCCACHE_DIR:-}" ] || return 0
  local name="sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl"
  if ! curl --retry 5 --retry-all-errors -fsSL -o "/tmp/${name}.tar.gz" \
    "https://github.com/mozilla/sccache/releases/download/v${SCCACHE_VERSION}/${name}.tar.gz"; then
    echo "::warning::cannot download sccache ${SCCACHE_VERSION}: the build runs without the compiler cache"
    return 0
  fi
  echo "${SCCACHE_SHA256}  /tmp/${name}.tar.gz" | sha256sum -c -
  tar -xzf "/tmp/${name}.tar.gz" -C /tmp
  export PATH="/tmp/${name}:${PATH}"
  export CMAKE_C_COMPILER_LAUNCHER=sccache CMAKE_CXX_COMPILER_LAUNCHER=sccache
  export CMAKE_CUDA_COMPILER_LAUNCHER=sccache CMAKE_HIP_COMPILER_LAUNCHER=sccache
  export RUSTC_WRAPPER=sccache
  export SCCACHE_DIRECT=false
  # An empty value is not a size, and sccache refuses to start with one.
  [ -n "${SCCACHE_CACHE_SIZE:-}" ] || unset SCCACHE_CACHE_SIZE
  # A failure here does not change the exit status of the build.
  trap '{ sccache --show-stats; sccache --stop-server; chown -R "${OWNER}" "${SCCACHE_DIR}"; } || true' EXIT
}
