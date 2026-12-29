#!/usr/bin/env bats
# tools/wheel-build/check_llama_pack.sh on archives that these tests build with pack_archive.py. Each bad pack differs
# from the good pack of its cell in one thing, and the script runs with bash -x: a test names the command that fails and
# a command that must not run after it. find, sha256sum, the archive code and the scripts that the check calls are the
# real ones. ldd, objdump, docker, file and otool are stand-ins that read marker files in the folder of the pack, so that
# a pack decides what they report. The server of the pack is a shell script that prints its version.

bats_require_minimum_version 1.5.0

setup_file() {
  real_python
  export REAL_PYTHON
}

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/tools/wheel-build/check_llama_pack.sh"
  BIN="${BATS_TEST_TMPDIR}/bin"
  mkdir -p "${BIN}"
  stand_ins
  PATH="${BIN}:${PATH}"
  unset BACKEND RUNNER_OS LC_ALL
  P=bin
  I=licenses
  EXPRESSION="MIT AND BSD-3-Clause"
  SERVER=$'#!/bin/sh\ncase "$1" in\n  --version) echo "llama.cpp stub" ;;\n  --help) echo "  --memory   serve GET /memory" ;;\n  --list-devices) echo "device 0" ;;\nesac'
  SKIP="|"
  N=0
}

# Set REAL_PYTHON to the first Python whose tarfile has the data filter.
real_python() {
  local base
  for base in python3.12 python3 python "$(uv python find 3.12 2> /dev/null || true)"; do
    [ -n "${base}" ] && command -v "${base}" > /dev/null || continue
    "${base}" -c 'import tarfile; tarfile.data_filter' 2> /dev/null || continue
    REAL_PYTHON="$(command -v "${base}")"
    return
  done
  echo "no Python here has the tar data filter: run 'uv python install 3.12'" >&2
  return 1
}

# Write one tool of BIN from its lines.
tool() {  # name line...
  local name="$1"
  shift
  printf '%s\n' '#!/usr/bin/env bash' "$@" > "${BIN}/${name}"
  chmod +x "${BIN}/${name}"
}

stand_ins() {
  tool python 'case "$*" in *assert_engine_bundle.py*) [ -z "${IMPORTS_FAIL-}" ] || { echo "FAIL: an import nothing provides" >&2; exit 1; } ;; esac' \
    'exec "${REAL_PYTHON}" "$@"'
  tool ldd 'dir="$(dirname "$1")"' '[ ! -e "${dir}/ldd-fails" ] || exit 1' '[ ! -e "${dir}/ldd-missing" ] || echo "	$(cat "${dir}/ldd-missing") => not found"' \
    'echo "	libc.so.6 => /lib64/libc.so.6"'
  tool objdump 'dir="$(dirname "${!#}")"' 'symbol=GLIBC_2.34' '[ ! -e "${dir}/glibc-symbol" ] || symbol="$(cat "${dir}/glibc-symbol")"' \
    'echo "0000000000000000      DF *UND*  0000000000000000  ${symbol}  memcpy"'
  tool docker 'for arg in "$@"; do case "${arg}" in *:/bundle:ro) dir="${arg%:/bundle:ro}" ;; esac; done' \
    'case "$*" in' '  *--entrypoint*)' \
    '    for lib in libdrm.so.2 libdrm_amdgpu.so.1 libelf.so.1 libnuma.so.1 libz.so.1 libzstd.so.1; do echo "	${lib} => not found"; done' \
    '    [ ! -e "${dir}/host-library" ] || echo "	$(cat "${dir}/host-library") => not found" ;;' \
    '  *) cat > /dev/null' '    if [ -e "${dir}/bundle-open" ]; then echo "the ROCm bundle does not close" >&2; exit 1; fi ;;' 'esac'
  tool file '[ ! -e "$(dirname "$1")/file-fails" ] || exit 1' 'case "$1" in *.dylib | */llama-server) echo "$1: Mach-O 64-bit arm64" ;; *) echo "$1: ASCII text" ;; esac'
  # -L lists the libraries and -l the load commands, in the layout of the real otool.
  tool otool 'dir="$(dirname "$2")"' '[ ! -e "${dir}/otool-fails" ] || exit 1' 'printf "%s:\n" "$2"' \
    'library() { printf "\t%s (compatibility version 0.0.0, current version 0.0.0)\n" "$1"; }' \
    'if [ "$1" = -L ]; then' \
    '  library @rpath/libggml.0.dylib; library /usr/lib/libSystem.B.dylib; library /System/Library/Frameworks/Metal.framework/Versions/A/Metal' \
    '  [ ! -e "${dir}/extra-library" ] || library "$(cat "${dir}/extra-library")"' \
    'elif [ -e "${dir}/load-commands" ]; then cat "${dir}/load-commands"' \
    'else printf "      cmd LC_BUILD_VERSION\n  cmdsize 32\n platform 1\n    minos 14.0\n      sdk 14.6\n   ntools 1\n     tool 3\n  version 1115.7\n"; fi'
  # The Windows runner has no unzip, so the check must not use one.
  tool unzip 'echo "unzip: command not found" >&2' 'exit 127'
}

# Choose the cell: one of linux-cpu, linux-vulkan, linux-rocm, linux-cuda, linux-openvino, windows-cpu, windows-vulkan, windows-cuda, macos-metal.
cell() {
  CELL="$1"
  export BACKEND="${1#*-}"
  case "$1" in
    linux-*) export RUNNER_OS=Linux ;;
    windows-*) export RUNNER_OS=Windows ;;
    macos-*) export RUNNER_OS=macOS ;;
  esac
}

# Write one file of the pack tree, unless SKIP names it.
put() {  # path mode content
  case "${SKIP}" in *"|$1|"*) return 0 ;; esac
  mkdir -p "$(dirname "${T}/$1")"
  printf '%s\n' "${3-x}" > "${T}/$1"
  chmod "$2" "${T}/$1"
}

licences() {
  put "${I}/LICENSE-llama.cpp" 644
  put "${I}/THIRD-PARTY/llama.cpp/LICENSE" 644
}

VARIANTS="x64 sse42 sandybridge ivybridge piledriver haswell skylakex cannonlake cascadelake icelake cooperlake zen4 alderlake sapphirerapids"

cpu_libraries() {
  local variant
  for variant in ${VARIANTS}; do put "${P}/libggml-cpu-${variant}.so" 755; done
}

windows_cpu_libraries() {
  local variant
  for variant in ${VARIANTS}; do put "${P}/ggml-cpu-${variant}.dll" 644; done
}

# Print the Distributable Code section of the licence file of Visual Studio.
terms() {
  printf '%s\n' 'DISTRIBUTABLE CODE. You may distribute it.' 'Distribution Requirements. Keep the notices.' 'Distribution Restrictions. Add no terms.'
}

docx() {  # file
  "${REAL_PYTHON}" -c '
import sys, zipfile
paragraphs = [line for line in sys.stdin.read().splitlines()] + ["TERMINATION. The next section."]
body = "".join("<w:p><w:r><w:t>%s</w:t></w:r></w:p>" % text for text in paragraphs)
namespace = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
with zipfile.ZipFile(sys.argv[1], "w") as archive:
    archive.writestr("word/document.xml", "<w:document xmlns:w=\"%s\"><w:body>%s</w:body></w:document>" % (namespace, body))
' "$1" <<< "$(terms)"
}

windows_runtime() {
  local dll
  for dll in msvcp140.dll vcruntime140.dll vcruntime140_1.dll; do put "${P}/${dll}" 644; done
  put "${I}/NOTICE-MICROSOFT-VC-RUNTIME" 644 "$(printf '%s\n' 'They are distributable code' "$(terms)")"
}

# Make the tree of the good pack of the chosen cell in a new folder, and the new folder that the check runs in.
build() {
  local exe="" name
  N=$((N + 1))
  T="${BATS_TEST_TMPDIR}/tree-${N}"
  W="${BATS_TEST_TMPDIR}/work-${N}"
  mkdir -p "${T}" "${W}"
  if [ "${RUNNER_OS}" = Windows ]; then exe=.exe; fi
  put "${P}/llama-server${exe}" 755 "${SERVER}"
  licences
  printf '%s\n' "${EXPRESSION}" > "${W}/license-expression.txt"
  case "${CELL}" in
    linux-cpu) cpu_libraries ;;
    linux-vulkan)
      cpu_libraries
      put "${P}/libggml-vulkan.so" 755
      ;;
    linux-rocm)
      cpu_libraries
      put "${P}/libggml-hip.so" 755
      put "${P}/rocblas/library/TensileLibrary_lazy_gfx90a.dat" 644
      for name in hsa-rocr comgr hip-runtime-amd rocblas hipblas hipblaslt rocm-llvm roctracer rocprofiler-register; do
        put "${I}/LICENSE-ROCm-${name}" 644
      done
      ;;
    linux-openvino)
      cpu_libraries
      openvino_runtime
      ;;
    linux-cuda)
      cpu_libraries
      put "${P}/libggml-cuda.so" 755
      put "${P}/libcudart.so.12" 644 cudart
      put "${P}/libcublas.so.12" 644 cublas
      cuda_licences
      (cd "${T}/${P}" && sha256sum libcudart.so.12 libcublas.so.12) > "${W}/cuda-libs.sha256"
      ;;
    windows-cpu)
      windows_runtime
      windows_cpu_libraries
      ;;
    windows-vulkan)
      windows_runtime
      put "${P}/ggml-vulkan.dll" 644
      windows_cpu_libraries
      ;;
    windows-cuda)
      windows_runtime
      windows_cpu_libraries
      for name in ggml-cuda.dll cudart64_12.dll cublas64_12.dll cublasLt64_12.dll; do put "${P}/${name}" 644; done
      cuda_licences
      ;;
    macos-metal)
      put "${P}/libggml.0.dylib" 755
      metal_library
      ;;
  esac
  if [ "${RUNNER_OS}" = Windows ]; then docx "${W}/vs-licence.docx"; fi
}

# The Metal backend of the pack, as a real Mach-O; "bare" leaves CoreGraphics out of it.
metal_library() {  # [bare]
  "${REAL_PYTHON}" "${BATS_TEST_DIRNAME}/../_macho_fixture.py" "${T}/${P}/libggml-metal.0.dylib" "$@"
  chmod 755 "${T}/${P}/libggml-metal.0.dylib"
}

# The backend library, the five plugins and the runtime of the pin in engines/openvino.env (2026.5.1 installs as 2651),
# with the licence that the check asks for when the pack bundles the runtime.
openvino_runtime() {
  local plugin
  put "${P}/libggml-openvino.so" 755
  for plugin in intel_cpu intel_gpu intel_npu auto hetero; do put "${P}/libopenvino_${plugin}_plugin.so" 755; done
  put "${P}/libopenvino.so.2651" 755
  put "${I}/LICENSE-OpenVINO-Apache-2.0" 644
}

cuda_licences() {
  put "${I}/NOTICE-NVIDIA-CUDA" 644
  put "${I}/THIRD-PARTY/llama.cpp/_deps/cccl/LICENSE" 644
}

# Archive the tree as the pack of the chosen cell, and set ARCHIVE to its path.
archive() {
  local tag
  case "${CELL}" in
    linux-*) tag=manylinux_2_34_x86_64 ;;
    windows-*) tag=win_amd64 ;;
    macos-*) tag=macosx_14_0_arm64 ;;
  esac
  ARCHIVE="$("${REAL_PYTHON}" "${REPO_ROOT}/tools/wheel-build/pack_archive.py" write "${T}" "${W}/out" --engine llama.cpp \
    --version 1.12032.1 --build 4 --platform-tag "${tag}" --backend "${BACKEND}" --license "${EXPRESSION}")"
}

run_check() {
  cd "${W}"
  run --separate-stderr bash -x "${SCRIPT}" "${ARCHIVE}"
}

check() {
  archive
  run_check
}

# Everything that the check printed: the trace and the messages on stderr, then the output of the commands.
seen() {
  printf '%s\n%s\n' "${stderr}" "${output}"
}

# Fail unless the check passed and the server printed its version.
passes() {
  if [ "${status}" -ne 0 ]; then seen; return 1; fi
  [[ "${output}" == *"llama.cpp stub"* ]]
}

# Fail unless stderr holds the message as a whole line. The trace lines start with "+", so the trace of the command that
# prints the message does not count.
says() {  # message
  if printf '%s\n' "${stderr}" | grep -Fxq -- "$1"; then return 0; fi
  echo "stderr has no line: $1"
  seen
  return 1
}

# Fail unless the check stopped with status 1, the command with the first fragment ran, no later check ran, and the
# server did not start.
stops() {  # failed-fragment [fragment that a later command would trace]
  local all
  all="$(seen)"
  if [ "${status}" -ne 1 ]; then echo "status ${status}"; echo "${all}"; return 1; fi
  if [[ "${all}" != *"$1"* ]]; then echo "no ${1}"; echo "${all}"; return 1; fi
  [[ "${all}" != *"llama.cpp stub"* ]]
  if [ -n "${2-}" ]; then [[ "${all}" != *"$2"* ]]; fi
}

# The check on a tree that the test changed: the fresh tree has one change, the cell passes with none. A failed fragment
# that starts with "pack lacks" is the message of the check, and stderr must hold it.
fails_without() {  # cell path failed-fragment [later fragment]
  cell "$1"
  SKIP="|$2|"
  build
  check
  stops "$3" "${4-}"
  case "$3" in "pack lacks"*) says "$3" ;; esac
}

@test "the check wants one argument" {
  run bash "${SCRIPT}"
  [ "$status" -eq 2 ]
  [[ "$output" == *"usage: check_llama_pack.sh <archive>"* ]]
}

@test "a good pack of the Linux CPU cell passes, and its server lists no devices" {
  cell linux-cpu
  build
  check
  passes
  [[ "${output}" != *"device 0"* ]]
}

@test "a good pack of the Linux Vulkan cell passes and lists its devices" {
  cell linux-vulkan
  build
  check
  passes
  [[ "${output}" == *"device 0"* ]]
}

@test "a good pack of the Linux ROCm cell passes and lists its devices" {
  cell linux-rocm
  build
  check
  passes
  [[ "${output}" == *"device 0"* ]]
}

@test "a good pack of the Linux CUDA cell passes and lists its devices" {
  cell linux-cuda
  build
  check
  passes
  [[ "${output}" == *"device 0"* ]]
}

@test "a good pack of the Windows CPU cell passes" {
  cell windows-cpu
  build
  check
  passes
  [[ "${output}" != *"device 0"* ]]
}

@test "a good pack of the Windows Vulkan cell passes and lists its devices" {
  cell windows-vulkan
  build
  check
  passes
  [[ "${output}" == *"device 0"* ]]
}

@test "a good pack of the Windows CUDA cell passes and lists its devices" {
  cell windows-cuda
  build
  check
  passes
  [[ "${output}" == *"device 0"* ]]
}

@test "a good pack of the macOS Metal cell passes" {
  cell macos-metal
  build
  check
  passes
}

@test "a pack that holds llama-swap or gguf-parser is refused" {
  local file
  for file in "${P}/llama-swap" "${P}/gguf-parser" "${I}/LICENSE-llama-swap" "${I}/THIRD-PARTY/gguf-parser/LICENSE"; do
    echo "file: ${file}"
    cell linux-cpu
    build
    put "${file}" 755
    check
    stops "pack holds ${file%/LICENSE}" "license-expression.txt"
  done
}

@test "a file that is not an archive stops at the unpack" {
  cell linux-cpu
  build
  ARCHIVE="${W}/broken.tar.gz"
  echo "not an archive" > "${ARCHIVE}"
  run_check
  stops "pack_archive.py unpack" "llama-server:"
  [[ "${stderr}" == *"ReadError"* ]]
}

@test "a pack without the server is refused" {
  fails_without linux-cpu "${P}/llama-server" "pack lacks llama-server" "license-expression.txt"
}

@test "a Windows pack needs a Visual C++ runtime library only when a file imports it" {
  cell windows-cpu
  SKIP="|${P}/msvcp140.dll||${P}/vcruntime140.dll||${P}/vcruntime140_1.dll|"
  build
  check
  passes
  [[ "$(seen)" == *"assert_engine_bundle.py --imports-only"* ]]
}

@test "a Windows pack with a file that imports a DLL that nothing provides is refused" {
  cell windows-cpu
  build
  IMPORTS_FAIL=1 check
  stops "a file of the pack imports a DLL that nothing provides" "cat license-expression.txt"
  says "a file of the pack imports a DLL that nothing provides"
}

@test "a Linux pack is not asked for the import tables" {
  cell linux-cpu
  build
  check
  passes
  [[ "$(seen)" != *"assert_engine_bundle.py"* ]]
}

@test "a second check in the same folder is refused, so that the files of the first cannot pass a pack" {
  cell linux-cpu
  build
  check
  passes
  run --separate-stderr bash -x "${SCRIPT}" "${ARCHIVE}"
  [ "${status}" -eq 2 ]
  says "check_llama_pack: an earlier check used this folder (check-pack exists). Use a fresh one."
  [[ "$(seen)" != *"pack_archive.py unpack"* ]]
}

@test "a pack with another licence expression than the one of the build is refused" {
  cell linux-cpu
  build
  printf '%s\n' "MIT AND GPL-3.0-only" > "${W}/license-expression.txt"
  check
  stops "pack.json states the licence expression" "LICENSE-llama.cpp"
  says "pack.json states the licence expression ${EXPRESSION}, and the build wrote MIT AND GPL-3.0-only"
}

@test "a pack whose expression only starts like the one of the build is refused" {
  cell linux-cpu
  build
  EXPRESSION="${EXPRESSION} AND GPL-3.0-only"
  check
  stops "pack.json states the licence expression" "LICENSE-llama.cpp"
}

@test "the server starts outside the folder of the check, so that a file of the checkout cannot stand in for the pack" {
  cell linux-cpu
  SERVER=$'#!/bin/sh\n[ ! -e license-expression.txt ] || { echo "the server ran in the checkout" >&2; exit 5; }\ncase "$1" in\n  --version) echo "llama.cpp stub" ;;\n  --help) echo "  --memory   serve GET /memory" ;;\nesac'
  build
  check
  passes
}

@test "a pack without the licence of llama.cpp is refused" {
  fails_without linux-cpu "${I}/LICENSE-llama.cpp" "pack lacks the llama.cpp licence"
}

@test "a pack without the third-party licences of llama.cpp is refused" {
  fails_without linux-cpu "${I}/THIRD-PARTY/llama.cpp/LICENSE" "pack lacks the llama.cpp third-party licences"
}

@test "a Windows pack without the notice of the Visual C++ runtime is refused" {
  fails_without windows-cpu "${I}/NOTICE-MICROSOFT-VC-RUNTIME" "pack lacks the Visual C++ runtime notice" "vs_distributable_terms"
}

@test "a Windows notice that does not hold the licence terms of Visual Studio is refused" {
  cell windows-cpu
  build
  put "${I}/NOTICE-MICROSOFT-VC-RUNTIME" 644 "$(printf '%s\n' 'They are distributable code' 'DISTRIBUTABLE CODE. You may distribute it.')"
  check
  stops "the notice does not hold the licence terms line for line"
}

@test "a Windows pack with libomp.dll and without the LLVM OpenMP licence is refused" {
  cell windows-cpu
  build
  put "${P}/libomp.dll" 644
  check
  stops "pack lacks the LLVM OpenMP licence"
  says "pack lacks the LLVM OpenMP licence"
}

@test "a Windows pack with libomp.dll and the LLVM OpenMP licence passes" {
  cell windows-cpu
  build
  put "${P}/libomp.dll" 644
  put "${I}/LICENSE-LLVM-OpenMP" 644
  check
  passes
}

@test "a Linux pack with a bundled third-party library and without its licence is refused" {
  local entry
  for entry in libhwloc.so.15:hwloc libtbb.so.12:oneTBB libtbbmalloc.so.2:oneTBB libtbbbind_2_5.so.3:oneTBB libOpenCL.so.1:ocl-icd libopenvino.so.2651:OpenVINO-Apache-2.0; do
    echo "library: ${entry%%:*}"
    cell linux-cpu
    build
    put "${P}/${entry%%:*}" 755
    check
    stops "pack lacks the ${entry#*:} licence"
    says "pack lacks the ${entry#*:} licence"
  done
}

@test "a Linux pack with bundled third-party libraries and their licences passes" {
  local entry
  cell linux-cpu
  build
  for entry in libhwloc.so.15:hwloc libtbb.so.12:oneTBB libOpenCL.so.1:ocl-icd libopenvino.so.2651:OpenVINO-Apache-2.0; do
    put "${P}/${entry%%:*}" 755
    put "${I}/LICENSE-${entry#*:}" 644
  done
  check
  passes
}

@test "a Linux CPU pack that lacks a CPU library is refused" {
  fails_without linux-cpu "${P}/libggml-cpu-zen4.so" "pack lacks the CPU library libggml-cpu-zen4.so" "ldd"
}

@test "a Linux CPU pack with an unresolved library is refused" {
  cell linux-cpu
  build
  echo libmissing.so.1 > "${T}/${P}/ldd-missing"
  check
  stops "llama-server has an unresolved library" "check_glibc_floor"
  says "llama-server has an unresolved library"
  [[ "${output}" == *"libmissing.so.1 => not found"* ]]
}

@test "a Linux CPU pack whose ldd fails is refused" {
  cell linux-cpu
  build
  touch "${T}/${P}/ldd-fails"
  check
  stops "ldd failed on" "check_glibc_floor"
  [[ "${stderr}" == *"ldd failed on "*"llama-server"* ]]
}

@test "a macOS pack whose file command fails is refused" {
  cell macos-metal
  build
  touch "${T}/${P}/file-fails"
  check
  stops "file failed on" "du -sk"
  [[ "${stderr}" == *"file failed on "* ]]
}

@test "a macOS pack whose otool fails is refused" {
  cell macos-metal
  build
  touch "${T}/${P}/otool-fails"
  check
  stops "otool failed on" "du -sk"
  [[ "${stderr}" == *"otool failed on "* ]]
}

@test "an unknown backend is refused before the archive is unpacked" {
  cell linux-cpu
  build
  archive
  export BACKEND=bogus
  run_check
  stops "unknown BACKEND: bogus" "pack_archive.py unpack"
  says "unknown BACKEND: bogus"
}

@test "a Linux CPU pack that needs a newer glibc than its tag is refused" {
  cell linux-cpu
  build
  echo GLIBC_2.35 > "${T}/${P}/glibc-symbol"
  check
  stops "needs glibc 2.35, above 2.34"
}

@test "a Linux Vulkan pack without the Vulkan backend is refused" {
  fails_without linux-vulkan "${P}/libggml-vulkan.so" "libggml-vulkan.so" "libvulkan*"
}

@test "a Windows Vulkan pack that lacks a CPU library is refused" {
  fails_without windows-vulkan "${P}/ggml-cpu-zen4.dll" "pack lacks the CPU library ggml-cpu-zen4.dll"
}

@test "a Linux Vulkan pack that lacks a CPU library is refused" {
  fails_without linux-vulkan "${P}/libggml-cpu-zen4.so" "pack lacks the CPU library libggml-cpu-zen4.so" "libvulkan"
}

@test "a Windows CPU or CUDA pack without a CPU library that only clang builds is refused" {
  local kind variant
  for kind in windows-cpu windows-cuda; do
    for variant in ivybridge piledriver cooperlake zen4 sapphirerapids; do
      fails_without "${kind}" "${P}/ggml-cpu-${variant}.dll" "pack lacks the CPU library ggml-cpu-${variant}.dll"
    done
  done
}

@test "a pack with a CPU library that the check does not list is refused" {
  local pair message
  for pair in windows-cpu:ggml-cpu-zen5.dll linux-cpu:libggml-cpu-zen5.so; do
    cell "${pair%:*}"
    build
    put "${P}/${pair#*:}" 755
    check
    message="pack holds a CPU library that the check does not list: ${pair#*:}"
    stops "${message}"
    says "${message}"
  done
}

@test "a Linux Vulkan pack that carries the Vulkan loader is refused" {
  cell linux-vulkan
  build
  put "${P}/libvulkan.so.1" 755
  check
  stops "the Vulkan loader must stay with the host" "ldd"
  says "the Vulkan loader must stay with the host"
}

@test "a Linux Vulkan pack with an unresolved library is refused" {
  cell linux-vulkan
  build
  echo libmissing.so.1 > "${T}/${P}/ldd-missing"
  check
  stops "llama-server has an unresolved library" "check_glibc_floor"
  says "llama-server has an unresolved library"
  [[ "${output}" == *"libmissing.so.1 => not found"* ]]
}

@test "a Linux Vulkan pack that needs a newer glibc than its tag is refused" {
  cell linux-vulkan
  build
  echo GLIBC_2.35 > "${T}/${P}/glibc-symbol"
  check
  stops "needs glibc 2.35, above 2.34"
}

@test "a Windows Vulkan pack without the Vulkan backend is refused" {
  fails_without windows-vulkan "${P}/ggml-vulkan.dll" "ggml-vulkan.dll"
}

@test "a Linux ROCm pack without the HIP backend is refused" {
  fails_without linux-rocm "${P}/libggml-hip.so" "libggml-hip.so" "rocblas/library"
}

@test "a Linux ROCm pack without the rocBLAS kernels folder is refused" {
  fails_without linux-rocm "${P}/rocblas/library/TensileLibrary_lazy_gfx90a.dat" "rocblas/library" "LICENSE-ROCm-"
}

@test "a Linux ROCm pack that lacks a CPU library is refused" {
  fails_without linux-rocm "${P}/libggml-cpu-zen4.so" "pack lacks the CPU library libggml-cpu-zen4.so" "LICENSE-ROCm-hsa-rocr$"
}

@test "a Linux ROCm pack without the licence of a ROCm library is refused" {
  local name
  for name in hsa-rocr comgr hip-runtime-amd rocblas hipblas hipblaslt rocm-llvm roctracer rocprofiler-register; do
    echo "licence: ${name}"
    fails_without linux-rocm "${I}/LICENSE-ROCm-${name}" "pack lacks the ${name} licence"
  done
}

@test "a Linux ROCm pack with an unresolved library is refused" {
  cell linux-rocm
  build
  echo libmissing.so.1 > "${T}/${P}/ldd-missing"
  check
  stops "llama-server has an unresolved library" "check_glibc_floor"
  says "llama-server has an unresolved library"
  [[ "${output}" == *"libmissing.so.1 => not found"* ]]
}

@test "a Linux ROCm pack that needs a newer glibc than its tag is refused" {
  cell linux-rocm
  build
  echo GLIBC_2.35 > "${T}/${P}/glibc-symbol"
  check
  stops "needs glibc 2.35, above 2.34" "assert_rocm_host_libs"
}

@test "a Linux ROCm pack that asks the host for a seventh library is refused" {
  cell linux-rocm
  build
  echo libextra.so.1 > "${T}/${P}/host-library"
  check
  stops "expected exactly" "assert_rocm_bundle_loads"
}

@test "a Linux ROCm pack whose bundle does not resolve its libraries is refused" {
  cell linux-rocm
  build
  echo yes > "${T}/${P}/bundle-open"
  check
  stops "the ROCm bundle does not close"
}

@test "a good pack of the Linux OpenVINO cell passes and lists its devices" {
  cell linux-openvino
  build
  check
  passes
  [[ "${output}" == *"device 0"* ]]
}

@test "the runtime that the test pack carries is the runtime of the pin" {
  grep -qx 'OPENVINO_VERSION=2026.5.1' "${REPO_ROOT}/engines/openvino.env"
}

@test "a Linux OpenVINO pack without the OpenVINO backend is refused" {
  fails_without linux-openvino "${P}/libggml-openvino.so" "libggml-openvino.so" "-name 'libopenvino.so.*'"
}

@test "a Linux OpenVINO pack without the backend library says why it is refused" {
  fails_without linux-openvino "${P}/libggml-openvino.so" "pack lacks the OpenVINO backend library libggml-openvino.so" "-name 'libopenvino.so.*'"
}

@test "a Linux OpenVINO pack that lacks a CPU library is refused" {
  fails_without linux-openvino "${P}/libggml-cpu-zen4.so" "pack lacks the CPU library libggml-cpu-zen4.so" "-name 'libopenvino.so.*'"
}

@test "a Linux OpenVINO pack with an unresolved library is refused" {
  cell linux-openvino
  build
  echo libmissing.so.1 > "${T}/${P}/ldd-missing"
  check
  stops "llama-server has an unresolved library" "check_glibc_floor"
  says "llama-server has an unresolved library"
  [[ "${output}" == *"libmissing.so.1 => not found"* ]]
}

@test "a Linux OpenVINO pack that needs a newer glibc than its tag is refused" {
  cell linux-openvino
  build
  echo GLIBC_2.35 > "${T}/${P}/glibc-symbol"
  check
  stops "needs glibc 2.35, above 2.34" "--list-devices"
}

@test "a Linux OpenVINO pack without one of the five plugins is refused" {
  local plugin
  for plugin in intel_cpu intel_gpu intel_npu auto hetero; do
    echo "plugin: ${plugin}"
    fails_without linux-openvino "${P}/libopenvino_${plugin}_plugin.so" "pack lacks the OpenVINO ${plugin} plugin" "-name 'libopenvino.so.*'"
  done
}

@test "a Linux OpenVINO pack without the runtime is refused" {
  cell linux-openvino
  SKIP="|${P}/libopenvino.so.2651|"
  build
  check
  stops "found: none"
  says "pack carries an OpenVINO runtime other than 2026.5.1 (libopenvino.so.2651); found: none"
}

@test "a Linux OpenVINO pack with a stale runtime is refused" {
  cell linux-openvino
  SKIP="|${P}/libopenvino.so.2651|"
  build
  put "${P}/libopenvino.so.2630" 755
  check
  stops "found: libopenvino.so.2630" "--list-devices"
  says "pack carries an OpenVINO runtime other than 2026.5.1 (libopenvino.so.2651); found: libopenvino.so.2630"
}

@test "a Linux OpenVINO pack with the pinned runtime and a second runtime is refused" {
  cell linux-openvino
  build
  put "${P}/libopenvino.so.2630" 755
  check
  stops "found: libopenvino.so.2630"
}

@test "a Linux CUDA pack without the NVIDIA notice is refused" {
  fails_without linux-cuda "${I}/NOTICE-NVIDIA-CUDA" "pack lacks the NVIDIA notice" "CCCL"
}

@test "a Linux CUDA pack without the CCCL licence is refused" {
  fails_without linux-cuda "${I}/THIRD-PARTY/llama.cpp/_deps/cccl/LICENSE" "pack lacks the CCCL licence" "sha256sum"
}

@test "a Linux CUDA pack with an NVIDIA file that is not the file of the toolkit is refused" {
  cell linux-cuda
  build
  put "${P}/libcudart.so.12" 644 "another cudart"
  check
  stops "libcudart.so.12: FAILED" "bin/libggml-cuda.so"
}

@test "a Linux CUDA pack without the CUDA backend is refused" {
  fails_without linux-cuda "${P}/libggml-cuda.so" "libggml-cuda.so" "unresolved"
}

@test "a Linux CUDA pack that lacks a CPU library is refused" {
  fails_without linux-cuda "${P}/libggml-cpu-zen4.so" "pack lacks the CPU library libggml-cpu-zen4.so" "ldd"
}

@test "a Linux CUDA pack with an unresolved library is refused" {
  cell linux-cuda
  build
  echo libmissing.so.1 > "${T}/${P}/ldd-missing"
  check
  stops "llama-server has an unresolved library"
  says "llama-server has an unresolved library"
}

@test "a Windows CUDA pack without the NVIDIA notice is refused" {
  fails_without windows-cuda "${I}/NOTICE-NVIDIA-CUDA" "pack lacks the NVIDIA notice" "CCCL"
}

@test "a Windows CUDA pack without the CCCL licence is refused" {
  fails_without windows-cuda "${I}/THIRD-PARTY/llama.cpp/_deps/cccl/LICENSE" "pack lacks the CCCL licence"
}

@test "a Windows CUDA pack without a CUDA library is refused" {
  local dll
  for dll in ggml-cuda.dll cudart64_12.dll cublas64_12.dll cublasLt64_12.dll; do
    echo "dll: ${dll}"
    fails_without windows-cuda "${P}/${dll}" "pack lacks ${dll}"
  done
}

@test "a macOS pack whose Metal library does not load CoreGraphics is refused" {
  cell macos-metal
  build
  metal_library bare
  check
  stops "does not load CoreGraphics" "du -sk"
  [[ "${stderr}" == *"libggml-metal.0.dylib does not load CoreGraphics"*"macOS 14"* ]]
}

@test "a macOS pack with no Metal library is refused" {
  cell macos-metal
  build
  rm "${T}/${P}/libggml-metal.0.dylib"
  check
  stops "holds no libggml-metal library" "du -sk"
}

@test "a macOS pack whose binary loads a library that is not beside it is refused" {
  cell macos-metal
  build
  put "${P}/extra-library" 644 @rpath/libmissing.dylib
  check
  stops "llama-server loads libmissing.dylib: missing" "du -sk"
  [[ "${output}" == *"llama-server loads libmissing.dylib: missing"* ]]
}

# The writer follows a link, so this archive is written with tar, which keeps it.
@test "a macOS pack with a symlink is refused" {
  cell macos-metal
  build
  ln -s llama-server "${T}/${P}/link"
  printf '{"license": "%s", "min_os": "14.0"}\n' "${EXPRESSION}" > "${T}/pack.json"
  ARCHIVE="${W}/link.tar.gz"
  (cd "${T}" && "${REAL_PYTHON}" -m tarfile -c "${ARCHIVE}" pack.json bin licenses)
  run_check
  stops "unexpected symlink" "du -sk"
  says "unexpected symlink"
}

@test "a macOS pack whose binary loads a library outside bin and the system is refused" {
  local library
  for library in /opt/homebrew/lib/libomp.dylib @loader_path/../lib/libomp.dylib libomp.dylib; do
    echo "library: ${library}"
    cell macos-metal
    build
    put "${P}/extra-library" 644 "${library}"
    check
    stops "loads ${library}: outside bin" "du -sk"
  done
}

@test "a macOS pack whose Mach-O needs a newer macOS than its floor is refused" {
  local command name key value
  for command in 'LC_BUILD_VERSION minos 14.1' 'LC_VERSION_MIN_MACOSX version 15.0'; do
    read -r name key value <<< "${command}"
    cell macos-metal
    build
    put "${P}/load-commands" 644 "$(printf '      cmd %s\n    %s %s\n' "${name}" "${key}" "${value}")"
    check
    stops "needs macOS ${value}, above 14.0" "du -sk"
  done
}

@test "a macOS pack with an older floor in the old load command passes" {
  cell macos-metal
  build
  put "${P}/load-commands" 644 "$(printf '      cmd LC_VERSION_MIN_MACOSX\n  version 11.0\n')"
  check
  passes
}

@test "a macOS pack whose Mach-O names no minimum macOS is refused" {
  cell macos-metal
  build
  put "${P}/load-commands" 644 "      cmd LC_SEGMENT_64"
  check
  stops "names no minimum macOS" "du -sk"
}

@test "a pack whose server does not print its version is refused" {
  cell linux-cpu
  SERVER=$'#!/bin/sh\nexit 3'
  build
  check
  [ "$status" -eq 3 ]
  [[ "${stderr}" == *"llama-server --version"* ]]
  [[ "${output}" != *"llama.cpp stub"* ]]
}

@test "a pack whose server does not list --memory is refused" {
  cell linux-cpu
  SERVER=$'#!/bin/sh\ncase "$1" in\n  --version) echo "llama.cpp stub" ;;\n  --help) echo "  --memory-f32  no readback" ;;\nesac'
  build
  check
  [ "$status" -eq 1 ]
  [[ "${stderr}" == *"llama-server does not list --memory"* ]]
}

@test "a pack whose server cannot print its help is refused" {
  cell linux-cpu
  SERVER=$'#!/bin/sh\ncase "$1" in\n  --version) echo "llama.cpp stub" ;;\n  --help) exit 6 ;;\nesac'
  build
  check
  [ "$status" -eq 1 ]
  [[ "${stderr}" == *"llama-server --help failed"* ]]
}

@test "a GPU pack whose server cannot list its devices is refused, and a CPU pack is not asked" {
  local name
  for name in linux-vulkan linux-rocm linux-cuda linux-openvino windows-vulkan windows-cuda macos-metal; do
    echo "cell: ${name}"
    cell "${name}"
    SERVER=$'#!/bin/sh\ncase "$1" in\n  --version) echo "llama.cpp stub" ;;\n  --help) echo "  --memory   serve GET /memory" ;;\n  --list-devices) exit 4 ;;\nesac'
    build
    check
    [ "$status" -eq 4 ]
    [[ "${stderr}" == *" --list-devices"* ]]
  done
  cell linux-cpu
  SERVER=$'#!/bin/sh\ncase "$1" in\n  --version) echo "llama.cpp stub" ;;\n  --help) echo "  --memory   serve GET /memory" ;;\n  --list-devices) exit 4 ;;\nesac'
  build
  check
  passes
}
