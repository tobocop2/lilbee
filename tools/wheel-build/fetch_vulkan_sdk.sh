#!/usr/bin/env bash
# Get the Linux Vulkan SDK that engine-versions.env pins, from the mirror in the engine packs repository.
#
#   fetch_vulkan_sdk.sh <tarball>
#
# A tarball that is already there with the pinned checksum is kept. A download with another checksum is refused.

set -euo pipefail

mirror=https://github.com/tobocop2/lilbee-engine-packs/releases/download/toolchain-mirror

# shellcheck source=/dev/null
. "$(dirname "${BASH_SOURCE[0]}")/../../engine-versions.env"

if [ "$#" -ne 1 ]; then
  echo "usage: fetch_vulkan_sdk.sh <tarball>" >&2
  exit 2
fi
tarball="$1"
version="${ENGINE_VULKAN_SDK_VERSION:?ENGINE_VULKAN_SDK_VERSION is required}"
sha256="${ENGINE_VULKAN_SDK_SHA256:?ENGINE_VULKAN_SDK_SHA256 is required}"

pinned() {  # file
  [ -f "$1" ] && echo "${sha256}  $1" | sha256sum -c - > /dev/null 2>&1
}

if pinned "${tarball}"; then exit 0; fi
curl -fsSL --retry 3 -o "${tarball}.part" "${mirror}/vulkansdk-linux-x86_64-${version}.tar.xz"
if ! pinned "${tarball}.part"; then
  echo "fetch_vulkan_sdk: the download of Vulkan SDK ${version} does not have the sha256 ${sha256}" >&2
  rm -f "${tarball}.part"
  exit 1
fi
mv "${tarball}.part" "${tarball}"
