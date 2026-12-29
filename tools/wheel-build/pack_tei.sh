#!/usr/bin/env bash
# Build and check the text-embeddings-inference engine pack of one cell. Run it from a fresh lilbee checkout:
#
#   OUT=/path/to/out BACKEND=cpu ... bash tools/wheel-build/pack_tei.sh
#
# The engine-packs repository sets the variables from engines/cells.yml and engine-pins.json (scripts/pack.sh):
#   TEI_REPO, TEI_TAG          the router source
#   RUSTC_VERSION              the Rust toolchain, which rust-toolchain.toml of the tag must name
#   WHEEL_VERSION              the version of the pack
#   BUILD_NUMBER               the build number of the pack
#   BACKEND, PLATFORM          the backend and the platform tag of the pack
#   CUDA_CC                    the CUDA compute capability of a Linux cell; empty for the CPU cell
#   CUDA_VERSION, CUDA_PACKAGE_SUFFIX   the CUDA toolkit of the Linux cells
#   MANYLINUX_IMAGE            the build image of the Linux cells
#   MACOSX_DEPLOYMENT_TARGET   the macOS floor of the macOS cell
#   OUT                        the folder that receives the checked archive, its sha256 file and its licence expression
#
# The script needs Python 3.12 and git. A Linux cell also needs docker and qemu-x86_64-static, the macOS cell
# Xcode, rustup and jq. The macOS cell builds under ${TMPDIR}/lilbee-tei-<tag>, because Rust writes the source paths
# into the router. The build writes into out/, so the script refuses a checkout that an earlier build used.
#   SCCACHE_DIR (optional) is the absolute path of the compiler cache of a Linux build; see pack_compiler_cache.sh.

set -euo pipefail

# shellcheck source=tools/wheel-build/pack_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_common.sh"
# shellcheck source=tools/wheel-build/pack_compiler_cache.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_compiler_cache.sh"

# The folder of the macOS build.
metal_work() {
  local base="${TMPDIR:-/tmp}"
  printf '%s\n' "${base%/}/lilbee-tei-${TEI_TAG}"
}

require_inputs() {
  local os name names tools used=(out pack-venv check-pack)
  os="$(host_os)"
  names=(TEI_REPO TEI_TAG RUSTC_VERSION WHEEL_VERSION BUILD_NUMBER BACKEND PLATFORM OUT)
  case "${os}" in
    Linux)
      names+=(CUDA_VERSION CUDA_PACKAGE_SUFFIX MANYLINUX_IMAGE)
      tools=(git docker qemu-x86_64-static)
      ;;
    macOS)
      names+=(MACOSX_DEPLOYMENT_TARGET)
      tools=(git rustup jq xcodebuild)
      ;;
    *)
      echo "pack_tei: no cell builds on ${os}" >&2
      return 2
      ;;
  esac
  for name in "${names[@]}"; do
    [ -n "${!name:-}" ] || { echo "pack_tei: ${name} is not set" >&2; return 2; }
  done
  for name in "${tools[@]}"; do
    command -v "${name}" > /dev/null || { echo "pack_tei: ${name} is not installed" >&2; return 2; }
  done
  if [ "${os}" = macOS ]; then used+=("$(metal_work)"); fi
  for name in "${used[@]}"; do
    [ ! -e "${name}" ] || { echo "pack_tei: an earlier build used this checkout or folder (${name} exists). Use a fresh checkout, and move the folder away." >&2; return 2; }
  done
}

# Build the pack folder in the manylinux image. tei_manylinux.sh installs the pinned build tools there.
build_linux() {
  cached_docker_run -v "${PWD}:/work" -w /work \
    -e TEI_REPO -e TEI_TAG -e RUSTC_VERSION -e WHEEL_VERSION -e CUDA_CC -e CUDA_PACKAGE_SUFFIX -e CUDA_VERSION \
    -e WORK=/work -e OUT=/work/out -e "OWNER=$(id -u):$(id -g)" \
    "${MANYLINUX_IMAGE}" \
    bash /work/tools/wheel-build/tei_manylinux.sh
  ls -lR out/pack-root/bin
  df -h / | tail -1
}

# Build the pack folder on this Mac. The subshell keeps the build variables away from the checks.
build_metal() (
  work="$(metal_work)"
  src="${work}/src"
  features=candle,metal,http
  mkdir -p "${work}/bin"
  xcodebuild -version
  rustup toolchain install "${RUSTC_VERSION}" --profile minimal
  # A variable of the computer must not change the build. CARGO_HOME starts empty: vendored_notices.sh copies
  # the notices of every crate in it, and a cargo config in it changes the flags.
  unset "${!CARGO_@}" RUSTC RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER
  export CARGO_HOME="${work}/cargo" RUSTUP_TOOLCHAIN="${RUSTC_VERSION}" LC_ALL=C
  bash tools/wheel-build/install_cargo_about.sh "${work}/bin"
  export PATH="${work}/bin:${PATH}"
  git clone -q --depth 1 --branch "${TEI_TAG}" "${TEI_REPO}" "${src}"
  grep -q "channel = \"${RUSTC_VERSION}\"" "${src}/rust-toolchain.toml" \
    || { echo "pack_tei: rust-toolchain.toml of ${TEI_TAG} does not name Rust ${RUSTC_VERSION}" >&2; exit 1; }
  # The upstream .cargo/config.toml builds for the CPU of the build host (target-cpu=native); RUSTFLAGS replaces it.
  export RUSTFLAGS="-C target-cpu=apple-m1"
  (cd "${src}" && cargo build --release --locked --bin text-embeddings-router --no-default-features --features "${features}")
  # A cargo that is not the rustup proxy ignores RUSTUP_TOOLCHAIN. Rust writes the commit of its compiler into the router.
  pinned="/rustc/$(rustup run "${RUSTC_VERSION}" rustc -vV | sed -n 's/^commit-hash: //p')/"
  compiled="$({ grep -aoE '/rustc/[0-9a-f]{40}/' "${src}/target/release/text-embeddings-router" || true; } | sort -u)"
  [ "${compiled}" = "${pinned}" ] \
    || { echo "pack_tei: the router comes from ${compiled:-no known compiler}, not from Rust ${RUSTC_VERSION} (${pinned})" >&2; exit 1; }
  install_build_tools python tools/wheel-build/build-tools.constraints tools/wheel-build/tei-tools-macos.constraints
  # delocate stamps every entry with the commit time of the source.
  epoch="$(bash tools/wheel-build/source_date_epoch.sh "${src}")"
  export "${epoch?}"
  PYTHON=python bash tools/wheel-build/tei_pack.sh "${src}" "${src}/target/release/text-embeddings-router" \
    "${features}" aarch64-apple-darwin out
  # Fails when any Mach-O needs a newer macOS than the tag (macosx_14_0) allows. delocate reads only wheels.
  binary_wheel python "${src}/target/release/text-embeddings-router" "${WHEEL_VERSION}" "${PLATFORM}" "${work}/delocate"
  delocate-wheel --require-archs arm64 --require-target-macos-version 14.0 -w "${work}/delocate/repaired" \
    "${work}"/delocate/dist/*.whl
  python -m zipfile -l "${work}"/delocate/repaired/*.whl > wheel-listing.txt
  if grep -q '\.dylibs/' wheel-listing.txt; then echo "pack_tei: the router loads a library outside the system" >&2; exit 1; fi
  ls -l out/pack-root/bin
)

# Write the archive into out. Each member carries the commit time of the source. The subshell keeps that variable here.
write_archive() (  # licence-expression
  export "$(cat out/source-date-epoch)"
  write_pack python out/pack-root out/archive --engine tei --version "${WHEEL_VERSION}" --build "${BUILD_NUMBER}" \
    --platform-tag "${PLATFORM}" --backend "${BACKEND}" --license "$1"
)

check_identity() {  # archive licence-expression
  python -I tools/wheel-build/pack_archive.py verify "$1" --engine tei --version "${WHEEL_VERSION}" \
    --build "${BUILD_NUMBER}" --platform-tag "${PLATFORM}" --backend "${BACKEND}" --license "$2"
}

# Unpack the archive and start its router. A Linux router also starts on an emulated CPU: the CPU of a runner can have
# AVX-512, so a start on it cannot see a router built for it. Nehalem has SSE4.2 and no AVX, the same floor as the
# x86-64-v2 build; qemu stops the router with SIGILL on any newer instruction.
start_router() {  # archive
  local root="${PWD}" router="${PWD}/check-pack/bin/text-embeddings-router" stubs="" cpu cpus=("")
  python -I tools/wheel-build/pack_archive.py unpack "$1" check-pack
  echo "router: ${router}"
  if [ -d out/stubs ]; then stubs="${root}/out/stubs"; fi
  if [ "$(host_os)" = Linux ]; then cpus+=(Nehalem); fi
  for cpu in "${cpus[@]}"; do
    (cd / && EMULATE_CPU="${cpu}" STUB_DIR="${stubs}" bash "${root}/tools/wheel-build/smoke_tei.sh" "${router}" "${BACKEND}")
  done
}

main() {
  local archives expression
  cd "$(dirname "${BASH_SOURCE[0]}")/../.."
  require_inputs
  use_build_python
  mkdir out
  if [ "$(host_os)" = Linux ]; then build_linux; else build_metal; fi
  expression="$(cat out/license-expression.txt)"
  write_archive "${expression}"
  # The archive sorts before its sha256 file.
  archives=(out/archive/tei-*)
  cp out/license-expression.txt out/archive/
  check_identity "${archives[0]}" "${expression}"
  # The check decompresses the PTX of a CUDA router, which needs the decoders.
  case "${BACKEND}" in cuda*) install_build_tools python tools/wheel-build/tei-check-tools.constraints ;; esac
  python tools/wheel-build/check_tei_pack.py "${archives[0]}" "${BACKEND}" out/license-expression.txt "${CUDA_VERSION:-}"
  start_router "${archives[0]}"
  # Only a pack that passed its checks reaches the output folder.
  mkdir -p "${OUT}"
  cp out/archive/* "${OUT}/"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main
fi
