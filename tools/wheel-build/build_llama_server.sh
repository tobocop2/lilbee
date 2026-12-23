#!/usr/bin/env bash
# Build a SELF-CONTAINED llama.cpp `llama-server` binary for lilbee's local
# engine fleet. The binary plus its ggml/llama/mtmd shared libraries are copied
# into packaging/engine-wheel/ with a baked rpath (`$ORIGIN` on Linux,
# `@loader_path` on macOS), so the wheel carries everything it needs and lilbee
# depends on no separate inference library.
#
# Reads:
#   BACKEND            cpu|vulkan|metal|cu121..cu125|rocm
#   LLAMA_CPP_REPO     llama.cpp repo to clone (default: the pin in
#                      engine-versions.env)
#   LLAMA_CPP_REF      llama.cpp ref to build (default: the pin; cu121 pins
#                      upstream b9665 because CUDA 12.1's nvcc can't compile
#                      the newer CUDA kernels)
#   TARGET_ARCH        cross-compile target (optional; defaults to host)
#   LLAMA_BUILD_DIR    work dir (default /tmp/llama-build)
#   ENGINE_SERVER_ONLY set to 1 to stop after llama-server and its libraries, for the pack recipe

set -euxo pipefail

backend="${BACKEND:?BACKEND is required}"
build_dir="${LLAMA_BUILD_DIR:-/tmp/llama-build}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
target_arch="${TARGET_ARCH:-}"
pkg_bin_dir="${script_dir}/../../packaging/engine-wheel/lilbee_engine_llama_cpp/bin"

# Pinned engine sources live in engine-versions.env at the repo root (shared
# with CI's engine-helper install). LLAMA_CPP_REPO / LLAMA_CPP_REF from the
# environment override the pinned default.
source "${script_dir}/../../engine-versions.env"
source "${script_dir}/pack_common.sh"

# The licence texts and notices of the engine are written here, inside bin/, because the mirror and the Actions cache
# restore bin/ and nothing beside it. The install step copies them to the project of the wheel (stamp_engine_notices.sh).
notices_dir="${pkg_bin_dir}/NOTICES"

# The wheel's pin is not written here: a mirror or cache hit skips this script,
# so write_engine_pin.sh writes it in the step that builds the wheel.
repo="${LLAMA_CPP_REPO:-${ENGINE_LLAMA_CPP_REPO}}"
version="${LLAMA_CPP_REF:-${ENGINE_LLAMA_CPP_REF}}"

# rpath so the binary and libs find each other from the same dir at runtime.
case "$(uname -s)" in
  Darwin) rpath='@loader_path' ;;
  *)      rpath='$ORIGIN' ;;
esac

# GitHub sometimes 403s unauthenticated clones from shared runner IPs; retry
# with backoff, clearing any partial checkout first.
clone_with_retry() {
  local dest="${!#}" attempt
  for attempt in 1 2 3; do
    rm -rf "${dest}"
    if git clone "$@"; then
      return 0
    fi
    if [ "${attempt}" -lt 3 ]; then
      echo "git clone failed (attempt ${attempt}/3); retrying" >&2
      sleep $((attempt * 20))
    fi
  done
  return 1
}

# Windows MAX_PATH (260 chars): llama.cpp's server webui has paths long enough
# to fail checkout without long-path support. No-op elsewhere.
git config --global core.longpaths true
mkdir -p "${build_dir}"
# llama.cpp straight from the pinned repo at the pinned ref. No submodules:
# kompute is the only one and no backend here uses it.
src="${build_dir}/llama.cpp-${version}"
if [ ! -d "${src}" ]; then
  clone_with_retry --depth 1 --branch "${version}" "${repo}" "${src}"
fi
llama_src="${src}"
"${script_dir}/check_lazy_sources.sh" "${llama_src}"

# Same backend flags as the wheel build (GGML_* cmake flags apply to the server
# target verbatim), plus the server target and a baked install-rpath. SSL/CURL
# off: the fleet only talks to localhost servers, so we avoid the OpenSSL/libcurl
# link deps. BUILD_SHARED_LIBS=ON keeps ggml/llama/mtmd as separate libs we ship
# next to the binary, so a CUDA fatbin isn't statically duplicated per server.
eval "$(BACKEND="${backend}" TARGET_ARCH="${target_arch}" "${script_dir}/cmake_args.sh")"

# The pack recipe collects the licences itself, so its build links no web UI and no test or example code.
server_only="${ENGINE_SERVER_ONLY:-}"
if [ -n "${server_only}" ]; then
  CMAKE_ARGS="${CMAKE_ARGS} -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF"
fi

# CMAKE_CUDA_ARCHITECTURES=all-major is a CMake 3.23+ keyword. On older cmake it
# expands to an empty arch and nvcc fails ("Unsupported gpu architecture
# compute_"). Substitute an explicit arch list so older boxes still build.
_CUDA_ARCH_FALLBACK="70;75;80;86;89;90"
if [[ "${CMAKE_ARGS}" == *"all-major"* ]]; then
  cmake_version="$(cmake --version | head -1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
  cmake_major="${cmake_version%%.*}"
  cmake_minor="$(printf '%s' "${cmake_version}" | cut -d. -f2)"
  if (( cmake_major < 3 || (cmake_major == 3 && cmake_minor < 23) )); then
    echo "cmake ${cmake_version} < 3.23: substituting CUDA arch list ${_CUDA_ARCH_FALLBACK} for all-major" >&2
    CMAKE_ARGS="${CMAKE_ARGS/all-major/${_CUDA_ARCH_FALLBACK}}"
  fi
fi
# shellcheck disable=SC2086
# CMAKE_DISABLE_FIND_PACKAGE_OpenSSL: the vendored cpp-httplib links whatever
# OpenSSL the build host has (Homebrew on macOS runners, distro libssl on
# Linux) even with LLAMA_SERVER_SSL=OFF, baking in a library path that does
# not exist on user machines. The fleet only talks to localhost; hide OpenSSL
# from the build entirely.
cmake -S "${llama_src}" -B "${src}/server-build" \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=ON -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_SERVER_SSL=OFF -DLLAMA_CURL=OFF -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH="${rpath}" ${CMAKE_ARGS}
# Bounded parallelism: a bare -j lets make spawn unlimited jobs, and the CUDA/ROCm
# translation units OOM-kill the compilers on 7GB CI runners. ENGINE_BUILD_JOBS
# overrides; the default is the host's core count.
build_jobs="${ENGINE_BUILD_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
cmake --build "${src}/server-build" --target llama-server --config Release -j "${build_jobs}"

# Prefer the collected bin/ output: CMake also leaves a per-target copy of the
# binary in its target directory WITHOUT the shared libs beside it, and find's
# traversal order is filesystem-dependent, so picking "whichever comes first"
# shipped lib-less bundles.
binary=""
for candidate in "${src}/server-build/bin/llama-server" "${src}/server-build/bin/Release/llama-server.exe" "${src}/server-build/bin/llama-server.exe"; do
  if [ -f "${candidate}" ]; then
    binary="${candidate}"
    break
  fi
done
if [ -z "${binary}" ]; then
  binary=$(find "${src}/server-build" -type f \( -name 'llama-server' -o -name 'llama-server.exe' \) | head -1)
fi
[ -n "${binary}" ] || { echo "llama-server binary not found after build" >&2; exit 1; }

# Reset the bundle dir so a stale lib from a previous build can't ship.
rm -rf "${pkg_bin_dir}"
mkdir -p "${pkg_bin_dir}"
cp "${binary}" "${pkg_bin_dir}/"

# Bundle EVERY shared lib the server links: ggml (+ its backend split libs),
# llama, mtmd, and the server-impl split. Search the whole build tree, not just
# the binary's directory: this llama.cpp scatters library outputs across target
# directories. They sit beside the binary and the baked rpath resolves them
# there, so the wheel is self-contained on every platform.
# Symlinks included: the SONAME names the binary loads by (libllama.0.dylib)
# are symlinks to the versioned files; cp dereferences each into a regular
# file under the loadable name.
while IFS= read -r -d '' lib; do
  cp "${lib}" "${pkg_bin_dir}/"
done < <(find "${src}/server-build" \( -name CMakeFiles -o -name CMakeScratch -o -path '*vulkan-shaders-gen-prefix*' \) -prune -o \
  \( -type f -o -type l \) \( -name '*.so' -o -name '*.so.*' -o -name '*.dylib' -o -name '*.dll' \) -print0)

# cmake ignores an unknown -D, and a variant-less fallback would carry the build
# host's AVX2. Verify the dispatch modules actually exist on every dispatch cell.
if [[ "${CMAKE_ARGS}" == *"-DGGML_CPU_ALL_VARIANTS=ON"* ]]; then
  variant_count=$(find "${pkg_bin_dir}" \( -name 'libggml-cpu-*.so' -o -name 'ggml-cpu-*.dll' \) | wc -l)
  if [ "${variant_count}" -lt 2 ]; then
    echo "found ${variant_count} ggml-cpu variant modules in ${pkg_bin_dir}:" \
      "GGML_CPU_ALL_VARIANTS did not take effect" >&2
    exit 1
  fi
fi

# Under GGML_BACKEND_DL nothing links libvulkan: the vulkan module dlopens it, and
# a missing loader is a silent CPU fallback instead of a startup failure. Bundle
# the SDK's loader beside the binary; ICDs still come from the host's driver.
if [ "${backend}" = "vulkan" ] && [ "$(uname -s)" = "Linux" ]; then
  vulkan_loader="${VULKAN_SDK:-/opt/vulkan/x86_64}/lib/libvulkan.so.1"
  [ -e "${vulkan_loader}" ] || { echo "no Vulkan loader at ${vulkan_loader}" >&2; exit 1; }
  cp -L "${vulkan_loader}" "${pkg_bin_dir}/"
fi

# A CUDA build links the CUDA 12 runtime dynamically, and those libraries live in the
# toolkit, never in the build output copied above. Only libcuda / nvcuda comes from the
# driver; cudart, cublas and cublasLt do not, so they ship beside the binary like every
# other lib here. The baked $ORIGIN runpath resolves them on Linux, and on Windows the
# executable's own directory is the first place the loader looks.
#
# Both platforms broke without this, in different ways. On Windows cudart is a hard
# import of the process, so llama-server.exe died before binding its port with a
# "cudart64_12.dll was not found" dialog. On Linux the backend is a DT_NEEDED of
# libggml.so.0, since the cu12x cells build without GGML_BACKEND_DL (see
# cmake_args.sh), so a missing runtime is a loader failure at startup rather than a
# silent fall back to CPU.
#
# ROCm gets the same treatment further down, for the same reason and with the same
# goal: an AMD user should need a driver and nothing else, exactly as an NVIDIA one
# does. It is done separately because the closure has to be discovered rather than
# listed -- see the rocm block after this one.
# Every Windows build links the MSVC runtime dynamically. The llama.cpp release
# zips ship their OpenMP runtime but not the CRT, so the helper ships both beside
# the binary and fails when a redistributable file is absent.
case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*)
    if [ -z "${server_only}" ]; then
      mkdir -p "${notices_dir}"
      bash "${script_dir}/bundle_windows_runtime.sh" "${pkg_bin_dir}" "${notices_dir}/NOTICE-MICROSOFT-VC-RUNTIME"
    fi
    ;;
esac

case "${backend}_$(uname -s)" in
  cu12*_MINGW* | cu12*_MSYS* | cu12*_CYGWIN*) cuda_platform="windows" ;;
  cu12*_Linux)                                cuda_platform="linux" ;;
  *)                                          cuda_platform="" ;;
esac

if [ -n "${cuda_platform}" ]; then
  # nvrtc is optional: nothing in the current ggml links it (readelf shows no
  # DT_NEEDED for it), and the Windows toolkit install omits the sub-package.
  # Copy it when the toolkit provides it; the other three are hard requirements.
  case "${cuda_platform}" in
    windows)
      cuda_lib_dir="$(cygpath -u "${CUDA_PATH:?CUDA_PATH must be set for a Windows CUDA build}")/bin"
      required_libs=(cudart64 cublas64 cublasLt64)
      shopt -s nullglob
      cuda_libs=(
        "${cuda_lib_dir}"/cudart64_*.dll
        "${cuda_lib_dir}"/cublas64_*.dll
        "${cuda_lib_dir}"/cublasLt64_*.dll
        "${cuda_lib_dir}"/nvrtc64_*.dll
      )
      shopt -u nullglob
      ;;
    linux)
      # install_gpu_toolkit.sh exports CUDA_HOME; fall back to the versionless symlink.
      cuda_lib_dir="${CUDA_HOME:-/usr/local/cuda}/lib64"
      [ -d "${cuda_lib_dir}" ] || cuda_lib_dir="${CUDA_HOME:-/usr/local/cuda}/targets/x86_64-linux/lib"
      required_libs=(libcudart.so.12 libcublas.so.12 libcublasLt.so.12)
      # Copy the SONAME names the binary loads by. These are symlinks to the versioned
      # files in the toolkit; cp dereferences each into a real file under the loadable
      # name, as the ggml libs above are handled.
      shopt -s nullglob
      cuda_libs=(
        "${cuda_lib_dir}"/libcudart.so.12
        "${cuda_lib_dir}"/libcublas.so.12
        "${cuda_lib_dir}"/libcublasLt.so.12
        "${cuda_lib_dir}"/libnvrtc.so.12
      )
      shopt -u nullglob
      ;;
  esac

  [ -d "${cuda_lib_dir}" ] || { echo "CUDA library dir ${cuda_lib_dir} does not exist" >&2; exit 1; }
  for lib in ${cuda_libs[@]+"${cuda_libs[@]}"}; do
    cp -L "${lib}" "${pkg_bin_dir}/"
  done

  # The bundle can't be verified by exec here: a driverless build host has no
  # libcuda/nvcuda, so the CUDA backend never loads and the server starts clean
  # whether or not these are present. Gate on the copy instead, and fail the build
  # rather than ship a bundle that only breaks on a user's machine.
  for required in "${required_libs[@]}"; do
    case "${cuda_platform}" in
      windows) pattern="${pkg_bin_dir}/${required}_*.dll" ;;
      linux)   pattern="${pkg_bin_dir}/${required}" ;;
    esac
    compgen -G "${pattern}" >/dev/null || {
      echo "no ${required} under ${cuda_lib_dir}: the ${cuda_platform} CUDA bundle is incomplete" >&2
      exit 1
    }
  done
fi

# Same for ROCm: hip, hipblas and rocblas live in the ROCm install, not the build
# output, and only the kernel driver comes from the host. Its own script because,
# unlike the CUDA copy above, it can be exercised without a GPU.
if [ "${backend}" = "rocm" ]; then
  # The targets cmake was actually given, so the bundler can drop rocBLAS kernels for
  # architectures this engine cannot run on.
  rocm_targets="$(printf '%s\n' ${CMAKE_ARGS} | sed -n 's/^-DAMDGPU_TARGETS=//p')"
  ROCM_TARGETS="${rocm_targets}" "${script_dir}/bundle_rocm_runtime.sh" "${pkg_bin_dir}" "${notices_dir}"
fi

# The copied closure must actually resolve: exec the bundled binary from the
# bundle dir. A missing bundled lib fails here, at build time, instead of on a
# user's machine. Skipped when cross-compiling (the host can't exec the target)
# and for GPU-driver backends, whose binaries link the driver runtime
# (libcuda.so.1 / libamdhip64.so) that is absent on the driverless build host;
# the CPU/Vulkan/Metal cells exercise the identical copy logic, so the closure
# is still gated on every push.
case "${backend}" in
  cu* | rocm) _can_exec="" ;;
  *)          _can_exec="1" ;;
esac
if [ -n "${_can_exec}" ] && [ -z "${target_arch}" ]; then
  "${pkg_bin_dir}/llama-server" --version
fi

# The vulkan module only loads via dlopen now, so the exec above proves nothing
# about it, and a module that cannot resolve is a silent CPU fallback on the
# user's machine. An ICD-less build host cannot load the backend live (its reg
# returns null without a driver), so assert the module's link closure resolves.
if [ "${backend}" = "vulkan" ] && [ "$(uname -s)" = "Linux" ] && [ -z "${target_arch}" ]; then
  compgen -G "${pkg_bin_dir}/libggml-vulkan.so*" >/dev/null || {
    echo "no libggml-vulkan.so in ${pkg_bin_dir}: the vulkan cell produced no backend" >&2
    exit 1
  }
  for vk_module in "${pkg_bin_dir}"/libggml-vulkan.so*; do
    # ldd's own status is read first: a module it cannot read (not a dynamic file, another machine type) prints no
    # "not found" line and would pass the check below.
    libs=$(ldd "${vk_module}" 2>&1) || {
      echo "ldd failed on ${vk_module}: ${libs}" >&2
      exit 1
    }
    unresolved=$(grep "not found" <<< "${libs}" || true)
    if [ -n "${unresolved}" ]; then
      echo "$(basename "${vk_module}") does not resolve from the bundle:" >&2
      echo "${unresolved}" >&2
      exit 1
    fi
  done
fi

if [ -n "${server_only}" ]; then
  echo "Built llama-server (${backend}) -> ${pkg_bin_dir}/"
  exit 0
fi

# Build the two Go engine helpers into the same wheel bin/. llama-swap is the
# process supervisor + OpenAI proxy; gguf-parser is the UMA-aware VRAM estimator.
# Both are single static binaries with no shared libs (unlike llama-server).
command -v go >/dev/null || { echo "go toolchain required to build llama-swap/gguf-parser" >&2; exit 1; }
# A go.mod bump past the installed toolchain must fail, not silently download
# one: the shipped helpers' compiler is pinned by the builder, not the network.
export GOTOOLCHAIN=local
go_build_dir="${LLAMA_BUILD_DIR:-/tmp/llama-build}/go-engine"
exe_suffix=""
case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) exe_suffix=".exe" ;; esac

rm -rf "${go_build_dir}"
mkdir -p "${go_build_dir}"
clone_with_retry -q --depth 1 --branch "${ENGINE_LLAMA_SWAP_VERSION}" https://github.com/mostlygeek/llama-swap.git "${go_build_dir}/llama-swap"
( cd "${go_build_dir}/llama-swap" && go build -trimpath -o "${pkg_bin_dir}/llama-swap${exe_suffix}" . )

# gguf-parser's cmd has a nested go.mod, so build from inside cmd/gguf-parser.
clone_with_retry -q --depth 1 --branch "${ENGINE_GGUF_PARSER_REF}" "${ENGINE_GGUF_PARSER_REPO}" "${go_build_dir}/gguf-parser-go"
# The parser reports the version in main.Version. Without the stamp it reports v0.0.0.
( cd "${go_build_dir}/gguf-parser-go/cmd/gguf-parser" && go build -trimpath -ldflags "-X main.Version=${ENGINE_GGUF_PARSER_REF}" -o "${pkg_bin_dir}/gguf-parser${exe_suffix}" . )

# Notices of what the engine ships. The checks that the same collectors run for the engine packs apply: a Go module with a
# copyleft or unknown licence, or a fetched source tree with no licence file, stops the build.
WORK="${go_build_dir}"
mkdir -p "${notices_dir}/THIRD-PARTY"
: > "${WORK}/names.txt"
: > "${WORK}/vendored-terms.txt"
cp "${llama_src}/LICENSE" "${notices_dir}/LICENSE-llama.cpp"
cp "${go_build_dir}/llama-swap/LICENSE.md" "${notices_dir}/LICENSE-llama-swap"
cp "${go_build_dir}/gguf-parser-go/LICENSE" "${notices_dir}/LICENSE-gguf-parser"
collect_go_licences "${notices_dir}" "${go_build_dir}/llama-swap" "${go_build_dir}/gguf-parser-go/cmd/gguf-parser"
deps=()
if [ -d "${src}/server-build/_deps" ]; then deps=("${src}/server-build/_deps"); fi
bash "${script_dir}/collect_vendored_licences.sh" "${llama_src}" "${notices_dir}/THIRD-PARTY/llama.cpp" \
  "${WORK}/vendored-terms.txt" ${deps[@]+"${deps[@]}"}
# The NVIDIA CUDA EULA names the runtime libraries that the engine carries, on Linux and on Windows.
extra_terms=()
if [ -n "${cuda_platform}" ]; then
  cuda_names=()
  for lib in ${cuda_libs[@]+"${cuda_libs[@]}"}; do cuda_names+=("$(basename "${lib}")"); done
  (cd "${pkg_bin_dir}" && sha256sum -b "${cuda_names[@]}") > "${WORK}/cuda-libs.sha256"
  # CUDA_TOOLKIT_VERSION is the full toolkit version of the cell (12.4.0). Without it, cu124 means 12.4.0.
  cuda_digits="${backend#cu}"
  python "${script_dir}/write_cuda_notice.py" "${notices_dir}/NOTICE-NVIDIA-CUDA" \
    "${CUDA_TOOLKIT_VERSION:-${cuda_digits:0:2}.${cuda_digits:2}.0}" "${WORK}/cuda-libs.sha256"
  extra_terms+=(LicenseRef-NVIDIA-CUDA-EULA)
fi
if [ -f "${notices_dir}/NOTICE-MICROSOFT-VC-RUNTIME" ]; then extra_terms+=(LicenseRef-Microsoft-VC-Runtime); fi
# The expression names the terms of llama.cpp, the Go modules, the Go library and the vendored llama.cpp code.
{
  echo MIT
  printf '%s\n' ${extra_terms[@]+"${extra_terms[@]}"}
  cat "${WORK}/names.txt" "${WORK}/vendored-terms.txt"
  echo BSD-3-Clause
} | tr -d '\r' | grep -v '^$' | sort -u | merge_terms > "${notices_dir}/license-expression.txt"
cat "${notices_dir}/license-expression.txt"
find "${notices_dir}" -type f | wc -l

echo "Built self-contained engine (${backend}: llama-server + llama-swap + gguf-parser) -> ${pkg_bin_dir}/"
ls -lh "${pkg_bin_dir}/"
