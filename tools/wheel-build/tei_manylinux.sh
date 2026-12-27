#!/usr/bin/env bash
# Build the text-embeddings-router pack folder for Linux x86_64 inside the manylinux_2_34 image
# (AlmaLinux 9, glibc 2.34). Runs as root in the container.
#
# Reads:
#   TEI_REPO, TEI_TAG    the router source to build
#   RUSTC_VERSION        the Rust toolchain of the tag (rust-toolchain.toml)
#   CUDA_CC              the CUDA compute capability to build for, for example 89; empty for the CPU build
#   CUDA_PACKAGE_SUFFIX  the toolkit version in package names, for example 12-8
#   CUDA_VERSION         the full toolkit version, for example 12.8.1; names the EULA text of the notice
#   WHEEL_VERSION        the version of the pack
#   WORK                 the repository checkout (bind mounted)
#   OUT                  the directory for the pack folder and its notes (bind mounted)
#   OWNER                uid:gid that owns the files left behind
# Writes OUT/pack-root, OUT/license-expression.txt, OUT/source-date-epoch and, for a CUDA build, OUT/stubs/libcuda.so.1.
#
# The CUDA runtime and the cuBLAS libraries are linked into the router as static libraries and are
# not changed by this script, except that nvprune drops the GPU code of other architectures from
# libcublas_static.a, as the upstream Dockerfile-cuda does. The notice for them is written
# after the build, from the libraries the build log shows linked.

set -euo pipefail

: "${TEI_REPO:?}" "${TEI_TAG:?}" "${RUSTC_VERSION:?}" "${WHEEL_VERSION:?}" "${WORK:?}" "${OUT:?}" "${OWNER:?}"
# shellcheck source=tools/wheel-build/pack_common.sh
. "${WORK}/tools/wheel-build/pack_common.sh"
CUDA_CC="${CUDA_CC:-}"
jobs="$(nproc)"
py=/opt/python/cp312-cp312/bin
# The Python of the image holds other packages, so the build tools go into a new venv.
venv=/tmp/build-venv
[ ! -e "${venv}" ] || { echo "tei_manylinux: an earlier build used this container (${venv} exists). Use a new one." >&2; exit 2; }

packages=(gcc-toolset-13-gcc-c++ openssl-devel pkgconf-pkg-config jq)
if [ -n "${CUDA_CC}" ]; then
  : "${CUDA_PACKAGE_SUFFIX:?}" "${CUDA_VERSION:?}"
  curl --retry 5 --retry-all-errors -fsSL -o /etc/yum.repos.d/cuda-rhel9.repo \
    https://developer.download.nvidia.com/compute/cuda/repos/rhel9/x86_64/cuda-rhel9.repo
  packages+=("cuda-nvcc-${CUDA_PACKAGE_SUFFIX}" "cuda-cudart-devel-${CUDA_PACKAGE_SUFFIX}"
    "libcublas-devel-${CUDA_PACKAGE_SUFFIX}" "cuda-driver-devel-${CUDA_PACKAGE_SUFFIX}"
    "cuda-nvprune-${CUDA_PACKAGE_SUFFIX}" "cuda-nvrtc-devel-${CUDA_PACKAGE_SUFFIX}"
    "libcurand-devel-${CUDA_PACKAGE_SUFFIX}")
fi
dnf install -y "${packages[@]}"
"${py}/python" -m venv "${venv}"
install_build_tools "${venv}/bin/python" "${WORK}/tools/wheel-build/build-tools.constraints" \
  "${WORK}/tools/wheel-build/tei-tools-linux.constraints"

curl --proto '=https' --tlsv1.2 --retry 5 --retry-all-errors -fsSL https://sh.rustup.rs -o /tmp/rustup.sh
sh /tmp/rustup.sh -y --profile minimal --default-toolchain "${RUSTC_VERSION}"
export PATH="${HOME}/.cargo/bin:${venv}/bin:${PATH}"
test "$(rustc --version | cut -d' ' -f2)" = "${RUSTC_VERSION}"
bash "${WORK}/tools/wheel-build/install_cargo_about.sh" /usr/local/bin

src=/tmp/tei
git clone -q --depth 1 --branch "${TEI_TAG}" "${TEI_REPO}" "${src}"
# auditwheel stamps every entry with the commit time of the source.
export "$(bash "${WORK}/tools/wheel-build/source_date_epoch.sh" "${src}")"

features=candle,http
if [ -n "${CUDA_CC}" ]; then
  cuda_dir="/usr/local/cuda-${CUDA_PACKAGE_SUFFIX//-/.}"
  ln -sfn "${cuda_dir}" /usr/local/cuda
  [ -e "${cuda_dir}/lib64" ] || ln -s targets/x86_64-linux/lib "${cuda_dir}/lib64"
  export PATH="${cuda_dir}/bin:${PATH}"
  export CUDA_PATH="${cuda_dir}" CUDA_COMPUTE_CAP="${CUDA_CC}"
  # The linker needs libcuda to link against; the stub does that, and the GPU driver supplies the real file.
  export LIBRARY_PATH="${cuda_dir}/lib64/stubs:${cuda_dir}/lib64"
  gcc13=/opt/rh/gcc-toolset-13/root/usr/bin
  export CC="${gcc13}/gcc" CXX="${gcc13}/g++" NVCC_CCBIN="${gcc13}/g++"
  # The router is a position-independent executable; the flash attention version 1 kernels are built without -fPIC.
  export NVCC_APPEND_FLAGS="-Xcompiler -fPIC"
  nvcc --version | tail -2
  # Keep the cuBLAS code of this architecture only, as the upstream Dockerfile-cuda does.
  case "${CUDA_CC}" in
    7[5-9]) codes=(sm_"${CUDA_CC}") ;;
    8[0-9]) codes=(sm_80 sm_"${CUDA_CC}") ;;
    90 | 100 | 120) codes=(sm_"${CUDA_CC}") ;;
    *) echo "compute capability ${CUDA_CC} has no build" >&2; exit 1 ;;
  esac
  args=()
  for code in $(printf '%s\n' "${codes[@]}" | sort -u); do args+=(--generate-code "code=${code}"); done
  nvprune "${args[@]}" "${cuda_dir}/lib64/libcublas_static.a" -o /tmp/libcublas_static.a
  cp /tmp/libcublas_static.a "${cuda_dir}/lib64/libcublas_static.a"
  # Flash attention version 2 needs compute capability 8.0; Turing builds use version 1.
  case "${CUDA_CC}" in 7[5-9]) features=candle-cuda-turing,static-linking,http ;; *) features=candle-cuda,static-linking,http ;; esac
fi

# The upstream .cargo/config.toml builds for the CPU of the build host (target-cpu=native), and a
# runner with AVX-512 then yields a router that stops with SIGILL on a CPU without it. RUSTFLAGS
# replaces that setting. The x86-64-v2 baseline needs SSE4.2 and nothing newer.
export RUSTFLAGS="-C target-cpu=x86-64-v2"

# shellcheck source=tools/wheel-build/pack_compiler_cache.sh
. "${WORK}/tools/wheel-build/pack_compiler_cache.sh"
use_compiler_cache

build_log=/tmp/cargo-build.log
(cd "${src}" && cargo build -vv --release --locked --bin text-embeddings-router --no-default-features \
  --features "${features}" --jobs "${jobs}") 2>&1 | tee "${build_log}"
binary="${src}/target/release/text-embeddings-router"
test -x "${binary}"
if [ -n "${CUDA_CC}" ]; then
  # The notice names the NVIDIA libraries that the build linked, and stops on one that Attachment A does not list.
  mkdir -p "${OUT}/pack-root/licenses"
  "${py}/python" "${WORK}/tools/wheel-build/write_cuda_notice.py" "${OUT}/pack-root/licenses/NOTICE-NVIDIA-CUDA" \
    "${CUDA_VERSION}" "${build_log}"
fi
"${binary}" --version || true

mkdir -p "${OUT}"
export OPENSSL_LICENSE=/usr/share/licenses/openssl-libs/LICENSE.txt PYTHON="${venv}/bin/python"
bash "${WORK}/tools/wheel-build/tei_pack.sh" "${src}" "${binary}" "${features}" x86_64-unknown-linux-gnu "${OUT}"

# auditwheel copies each library that the manylinux policy does not give, from a throwaway wheel of the router.
graft=/tmp/graft
binary_wheel "${venv}/bin/python" "${binary}" "${WHEEL_VERSION}" linux_x86_64 "${graft}"
# The router loads libcuda from the GPU driver; every other library is in the image or grafted.
exclude=()
[ -z "${CUDA_CC}" ] || exclude=(--exclude libcuda.so.1)
auditwheel repair --plat manylinux_2_34_x86_64 --disable-isa-ext-check ${exclude[@]+"${exclude[@]}"} \
  -w "${graft}/repaired" "${graft}"/dist/*.whl
"${venv}/bin/python" -m zipfile -e "${graft}"/repaired/*.whl "${graft}/unpacked"
# The pack holds the grafted libraries beside the router, which finds them there.
bin="${OUT}/pack-root/bin"
cp "${graft}/unpacked/lilbee_engine_tei/bin/text-embeddings-router" "${bin}/"
for lib in "${graft}"/unpacked/*.libs/*; do
  [ ! -e "${lib}" ] || cp "${lib}" "${bin}/"
done
# shellcheck disable=SC2016  # $ORIGIN is a literal for the dynamic loader
patchelf --set-rpath '$ORIGIN' "${bin}/text-embeddings-router"

if [ -n "${CUDA_CC}" ]; then
  mkdir -p "${OUT}/stubs"
  cp "${cuda_dir}/lib64/stubs/libcuda.so" "${OUT}/stubs/libcuda.so.1"
fi
chown -R "${OWNER}" "${OUT}"
