#!/usr/bin/env bash
# Build libhipblas from the ROCm release tag that matches the installed SDK, with the
# rocSOLVER entry points compiled out (BUILD_WITH_SOLVER=OFF, a documented hipBLAS option).
#
# The SDK's libhipblas calls 68 rocsolver_* functions and resolves them from librocsolver, a
# library that is 888 MB and that this engine never calls (ggml uses only the GEMM family).
# Dropping the DT_NEEDED edge to librocsolver leaves those 68 symbols undefined, and ggml
# loads its backends with dlopen(RTLD_NOW), so the HIP backend fails to load and the engine
# runs on the CPU (#1503). A hipBLAS built without the solver block has no such symbols
# and no such edge.
#
# Arguments:
#   $1  the SONAME to produce, as the SDK ships it (libhipblas.so.3)
#   $2  the directory that receives the library, under that name
# Reads:
#   ROCM_PATH             the ROCm install to build against (default from engine-versions.env)
#   HIPBLAS_CXX_FLAGS     extra C++ compiler flags, for a build image whose default GCC is too old
#
# Needs git, cmake, a C++ build tool, rocm-cmake, and the SDK's hip, rocblas and hipblas-common
# development files. Nothing here needs a GPU.

set -euo pipefail

soname="${1:?the SONAME to produce is required}"
out_dir="${2:?the output directory is required}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${script_dir}/../../engine-versions.env"

rocm_root="${ROCM_PATH:-/opt/rocm-${ENGINE_ROCM_VERSION}}"
repo="https://github.com/ROCm/rocm-libraries"
tag="rocm-${ENGINE_ROCM_VERSION}"
project="projects/hipblas"

work="$(mktemp -d)"
# A delete that fails is reported, and it does not change the exit code.
trap 'rm -rf "${work}" || echo "build_hipblas_without_solver: could not remove ${work}" >&2' EXIT

# hipBLAS lives in the rocm-libraries monorepo from ROCm 7. Take only its directory.
git clone --quiet --depth 1 --filter=blob:none --sparse --branch "${tag}" "${repo}" "${work}/src"
git -C "${work}/src" sparse-checkout set "${project}"
commit="$(git -C "${work}/src" rev-parse HEAD)"
# A tag can move. The pin makes the source the one a reviewer read.
if [ "${commit}" != "${ENGINE_ROCM_LIBRARIES_COMMIT:?}" ]; then
  echo "${tag} of rocm-libraries is ${commit}, but engine-versions.env pins ${ENGINE_ROCM_LIBRARIES_COMMIT}" >&2
  exit 1
fi

# hipBLAS fetches rocm-cmake from GitHub when the SDK has none. The disconnected flag turns
# that download into a configure error, so the build uses the installed package or stops.
# The library lands in ${work}/lib. Without the output directory it goes to the build
# folder of library/src, a layout of the hipBLAS tree that this script does not own.
# shellcheck disable=SC2086  # HIPBLAS_CXX_FLAGS is a flag string on purpose
cmake -S "${work}/src/${project}" -B "${work}/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DBUILD_WITH_SOLVER=OFF \
  -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF \
  -DROCM_PATH="${rocm_root}" \
  -DCMAKE_PREFIX_PATH="${rocm_root}" \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="${work}/lib" \
  -DCMAKE_CXX_COMPILER="${rocm_root}/lib/llvm/bin/clang++" \
  -DCMAKE_CXX_FLAGS="${HIPBLAS_CXX_FLAGS:-}"
cmake --build "${work}/build" --target hipblas --parallel "$(nproc)"

built="$(readlink -f "${work}/lib/${soname}")"
[ -f "${built}" ] || { echo "the hipBLAS build produced no ${soname}" >&2; exit 1; }

# Same SONAME as the SDK copy, so ggml's DT_NEEDED entry finds it.
built_soname="$(readelf -d "${built}" | sed -n 's/.*SONAME.*\[\(.*\)\]/\1/p')"
[ "${built_soname}" = "${soname}" ] || {
  echo "the built hipBLAS has SONAME ${built_soname}, the SDK ships ${soname}" >&2
  exit 1
}

mkdir -p "${out_dir}"
cp "${built}" "${out_dir}/${soname}"
echo "built ${soname} from ${tag} (${commit}) without rocSOLVER"
