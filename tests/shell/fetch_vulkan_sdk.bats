#!/usr/bin/env bats
# fetch_vulkan_sdk.sh gets the pinned SDK from the mirror and refuses other bytes. curl is a stand-in that writes
# the text of SERVED and records its arguments.

setup() {
  ROOT="${BATS_TEST_DIRNAME}/../.."
  TREE="${BATS_TEST_TMPDIR}/tree"
  BIN="${BATS_TEST_TMPDIR}/bin"
  mkdir -p "${TREE}/tools/wheel-build" "${BIN}"
  cp "${ROOT}/tools/wheel-build/fetch_vulkan_sdk.sh" "${TREE}/tools/wheel-build/"
  export SERVED="the sdk" CURL_LOG="${BATS_TEST_TMPDIR}/curl.log"
  local sum
  sum="$(printf '%s' "${SERVED}" | sha256sum)"
  printf 'ENGINE_VULKAN_SDK_VERSION=9.9.9.0\nENGINE_VULKAN_SDK_SHA256=%s\n' "${sum%% *}" > "${TREE}/engine-versions.env"
  printf '%s\n' '#!/usr/bin/env bash' 'echo "$*" >> "${CURL_LOG}"' \
    'while [ "$1" != -o ]; do shift; done' 'printf "%s" "${SERVED}" > "$2"' > "${BIN}/curl"
  chmod +x "${BIN}/curl"
  export PATH="${BIN}:${PATH}"
  SDK="${BATS_TEST_TMPDIR}/sdk.tar.xz"
}

fetch() {
  run bash "${TREE}/tools/wheel-build/fetch_vulkan_sdk.sh" "${SDK}"
}

@test "the SDK of the pinned version comes from the mirror" {
  fetch
  [ "$status" -eq 0 ]
  [ "$(cat "${SDK}")" = "the sdk" ]
  grep -q 'lilbee-engine-packs/releases/download/toolchain-mirror/vulkansdk-linux-x86_64-9.9.9.0.tar.xz$' "${CURL_LOG}"
}

@test "a download with another checksum is refused and leaves no tarball" {
  SERVED="other bytes" fetch
  [ "$status" -eq 1 ]
  [[ "$output" == *"does not have the sha256"* ]]
  [ ! -e "${SDK}" ]
  [ ! -e "${SDK}.part" ]
}

@test "a tarball with the pinned checksum is not downloaded again" {
  printf '%s' "${SERVED}" > "${SDK}"
  fetch
  [ "$status" -eq 0 ]
  [ ! -e "${CURL_LOG}" ]
}

@test "a tarball with another checksum is downloaded again" {
  echo "stale" > "${SDK}"
  fetch
  [ "$status" -eq 0 ]
  [ "$(cat "${SDK}")" = "the sdk" ]
}

@test "no build downloads the Vulkan SDK from LunarG" {
  run grep -rn 'sdk\.lunarg\.com' "${ROOT}/tools" "${ROOT}/.github"
  [ "$status" -eq 1 ]
}

@test "every Linux Vulkan build fetches the SDK with the script" {
  local caller
  for caller in tools/wheel-build/llama_gpu_manylinux.sh tools/wheel-build/install_gpu_toolkit.sh \
    .github/workflows/release.yml .github/workflows/flatpak-validate.yml; do
    grep -q '^[^#]*bash .*fetch_vulkan_sdk\.sh' "${ROOT}/${caller}"
  done
}

@test "a change of the fetch script makes a new engine cache key" {
  local file
  for file in .github/actions/bundle-llama-server/action.yml .github/workflows/build-multigpu.yml; do
    grep -q "hashFiles(.*'tools/wheel-build/fetch_vulkan_sdk\.sh'" "${ROOT}/${file}"
  done
}

@test "a change of the fetch script builds the engines in CI" {
  grep -q "^ *- 'tools/wheel-build/fetch_vulkan_sdk\.sh'$" "${ROOT}/.github/workflows/ci.yml"
}
