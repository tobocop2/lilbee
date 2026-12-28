#!/usr/bin/env bash
# Check one llama.cpp engine pack: unpack it, then check its files, its licences and its libraries, and start the
# server.
#
#   check_llama_pack.sh <archive>
#
# Run it in the checkout that pack_llama.sh built in. It reads license-expression.txt, cuda-libs.sha256 and
# vs-licence.docx there. Reads:
#   BACKEND   the backend of the pack
#   RUNNER_OS the host as GitHub names it (optional on a computer that uname names)

set -euo pipefail

# shellcheck source=tools/wheel-build/pack_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/pack_common.sh"

root="${PWD}"
tools="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
os="$(host_os)"
pack="${root}/check-pack"

refuse() {
  echo "$1" >&2
  return 1
}

# Fail unless the pack holds the file.
packed() {  # path message
  test -f "${pack}/$1" || refuse "$2"
}

# Print one field of pack.json.
pack_field() {  # key
  python -I -c 'import json, sys
with open(sys.argv[1], encoding="utf-8") as document:
    print(json.load(document)[sys.argv[2]])' "${pack}/pack.json" "$1" | tr -d '\r'
}

unresolved() {  # server
  local libs
  libs="$(ldd "$1")" || refuse "ldd failed on $1"
  if grep 'not found' <<< "${libs}"; then refuse "llama-server has an unresolved library"; fi
}

# The engine loads the best of these modules that the CPU of the host runs.
X86_CPU_VARIANTS="x64 sse42 sandybridge ivybridge piledriver haswell skylakex cannonlake cascadelake icelake"
X86_CPU_VARIANTS="${X86_CPU_VARIANTS} cooperlake zen4 alderlake sapphirerapids"

cpu_libraries() {  # bindir
  local bindir="$1" variant name file prefix=libggml-cpu- suffix=.so
  if [ "${os}" = Windows ]; then prefix=ggml-cpu- suffix=.dll; fi
  for variant in ${X86_CPU_VARIANTS}; do
    name="${prefix}${variant}${suffix}"
    test -f "${bindir}/${name}" || refuse "pack lacks the CPU library ${name}"
  done
  # A variant that a new llama.cpp adds goes into the list, or nothing wants it in the next pack.
  for file in "${bindir}"/*ggml-cpu-*; do
    name="${file##*/}"
    variant="${name#"${prefix}"}"
    case " ${X86_CPU_VARIANTS} " in
      *" ${variant%"${suffix}"} "*) ;;
      *) refuse "pack holds a CPU library that the check does not list: ${name}" ;;
    esac
  done
}

check_files() {  # bindir
  local bindir="$1" tool server=llama-server
  ls "${bindir}"
  tool="$(find "${pack}" \( -name '*llama-swap*' -o -name '*gguf-parser*' \) -print -quit)"
  [ -z "${tool}" ] || refuse "pack holds ${tool#"${pack}"/}, and no pack carries llama-swap or gguf-parser"
  if [ "${os}" = Windows ]; then server=llama-server.exe; fi
  packed "bin/${server}" "pack lacks ${server}"
  if [ "${os}" = Windows ]; then
    # The pack deletes each Visual C++ runtime DLL that no file imports, so a DLL is required only when a file imports it.
    python "${tools}/qa/assert_engine_bundle.py" --imports-only "${bindir}" || refuse "a file of the pack imports a DLL that nothing provides"
  fi
}

check_licences() {  # bindir
  local bindir="$1" expression built third notice=licenses/NOTICE-MICROSOFT-VC-RUNTIME
  expression="$(pack_field license)"
  built="$(cat license-expression.txt)"
  [ "${expression}" = "${built}" ] || refuse "pack.json states the licence expression ${expression}, and the build wrote ${built}"
  packed licenses/LICENSE-llama.cpp "pack lacks the llama.cpp licence"
  third="$(find "${pack}/licenses" -path '*/THIRD-PARTY/llama.cpp/*' -type f -print -quit)"
  [ -n "${third}" ] || refuse "pack lacks the llama.cpp third-party licences"
  if [ "${os}" = Windows ]; then
    packed "${notice}" "pack lacks the Visual C++ runtime notice"
    python -I "${tools}/wheel-build/vs_distributable_terms.py" --verify vs-licence.docx "${pack}/${notice}"
  fi
  if [ -f "${bindir}/libomp.dll" ]; then
    packed licenses/LICENSE-LLVM-OpenMP "pack lacks the LLVM OpenMP licence"
  fi
  bundled_licences "${bindir}"
}

# A third-party library that the pack carries ships with the licence file of its owner. Each entry is a file pattern of
# the bin folder and the name of the licence file.
bundled_licences() {  # bindir
  local bindir="$1" entry pattern lic
  for entry in 'libhwloc.so*:hwloc' 'libtbb*.so*:oneTBB' 'libOpenCL.so*:ocl-icd' 'libopenvino.so*:OpenVINO-Apache-2.0'; do
    pattern="${entry%%:*}"
    lic="${entry#*:}"
    if [ -n "$(find "${bindir}" -maxdepth 1 -name "${pattern}" -print -quit)" ]; then
      packed "licenses/LICENSE-${lic}" "pack lacks the ${lic} licence"
    fi
  done
}

check_openvino() {  # bindir
  local bindir="$1" plugin version year minor patch suffix found
  test -f "${bindir}/libggml-openvino.so" || refuse "pack lacks the OpenVINO backend library libggml-openvino.so"
  for plugin in intel_cpu intel_gpu intel_npu auto hetero; do
    test -f "${bindir}/libopenvino_${plugin}_plugin.so" || refuse "pack lacks the OpenVINO ${plugin} plugin"
  done
  # The runtime installs as libopenvino.so.<YYMP>, the year, minor and patch of the pin (2026.5.1 is 2651).
  # shellcheck source=/dev/null
  version="$(. "${tools}/../engines/openvino.env" && printf '%s' "${OPENVINO_VERSION}")"
  IFS=. read -r year minor patch <<< "${version}"
  suffix="${year#20}${minor}${patch}"
  found="$(find "${bindir}" -maxdepth 1 -name 'libopenvino.so.*' | sed 's|.*/||' | sort)"
  [ "${found}" = "libopenvino.so.${suffix}" ] \
    || refuse "pack carries an OpenVINO runtime other than ${version} (libopenvino.so.${suffix}); found: ${found:-none}"
  unresolved "${bindir}/llama-server"
  bash "${tools}/wheel-build/check_glibc_floor.sh" "${bindir}"
}

check_backend() {  # bindir
  local bindir="$1" lic dll
  # The macOS pack is arm64, which has one CPU library. Every other pack is x86.
  if [ "${os}" != macOS ]; then cpu_libraries "${bindir}"; fi
  if [ "${BACKEND}" = cpu ] && [ "${os}" = Linux ]; then
    unresolved "${bindir}/llama-server"
    bash "${tools}/wheel-build/check_glibc_floor.sh" "${bindir}"
  fi
  if [ "${BACKEND}" = vulkan ]; then
    if [ "${os}" = Windows ]; then
      test -f "${bindir}/ggml-vulkan.dll"
    else
      test -f "${bindir}/libggml-vulkan.so"
      if find "${bindir}" -name 'libvulkan*' | grep .; then refuse "the Vulkan loader must stay with the host"; fi
      unresolved "${bindir}/llama-server"
      bash "${tools}/wheel-build/check_glibc_floor.sh" "${bindir}"
    fi
  fi
  if [ "${BACKEND}" = rocm ]; then
    test -f "${bindir}/libggml-hip.so"
    test -d "${bindir}/rocblas/library"
    for lic in hsa-rocr comgr hip-runtime-amd rocblas hipblas hipblaslt rocm-llvm roctracer rocprofiler-register; do
      packed "licenses/LICENSE-ROCm-${lic}" "pack lacks the ${lic} licence"
    done
    unresolved "${bindir}/llama-server"
    bash "${tools}/wheel-build/check_glibc_floor.sh" "${bindir}"
    # A clean container names exactly the six host libraries; with them installed, everything resolves.
    bash "${tools}/qa/assert_rocm_host_libs.sh" "${bindir}"
    bash "${tools}/qa/assert_rocm_bundle_loads.sh" "${bindir}"
  fi
  if [ "${BACKEND}" = openvino ]; then check_openvino "${bindir}"; fi
  if [ "${BACKEND}" = metal ]; then
    python "${tools}/qa/assert_engine_bundle.py" --metal-only "${bindir}" || refuse "the Metal library cannot use the GPU of macOS 14"
  fi
  if [ "${BACKEND}" = cuda ]; then
    packed licenses/NOTICE-NVIDIA-CUDA "pack lacks the NVIDIA notice"
    packed licenses/THIRD-PARTY/llama.cpp/_deps/cccl/LICENSE "pack lacks the CCCL licence"
    if [ "${os}" = Windows ]; then
      for dll in ggml-cuda.dll cudart64_12.dll cublas64_12.dll cublasLt64_12.dll; do
        test -f "${bindir}/${dll}" || refuse "pack lacks ${dll}"
      done
    else
      # The NVIDIA files must match the toolkit's files byte for byte (EULA 2.3).
      (cd "${bindir}" && sha256sum -c "${root}/cuda-libs.sha256")
      test -f "${bindir}/libggml-cuda.so"
      unresolved "${bindir}/llama-server"
    fi
  fi
}

# GET /memory is the reason the pack builds the lilbee fork of llama.cpp, so a server without it is refused.
check_memory_flag() {  # server
  local help
  help="$("$1" --help 2>&1)" || refuse "llama-server --help failed"
  grep -qE -- '(^|[[:space:],])--memory([[:space:],=]|$)' <<< "${help}" \
    || refuse "llama-server does not list --memory, so it does not serve GET /memory"
}

# Every Mach-O runs on the lowest macOS of the pack, and loads only files of bin/ and libraries of the system.
check_macos() {  # bindir
  local bindir="$1" failed=0 floor f name kind libs loads minos version
  floor="$(pack_field min_os)"
  for f in "${bindir}"/*; do
    kind="$(file "${f}")" || refuse "file failed on ${f}"
    case "${kind}" in *Mach-O*) ;; *) continue ;; esac
    libs="$(otool -L "${f}")" || refuse "otool failed on ${f}"
    while IFS= read -r name; do
      case "${name}" in
        /usr/lib/* | /System/Library/*) ;;
        @*/*/*) echo "${f##*/} loads ${name}: outside bin"; failed=1 ;;
        @rpath/* | @loader_path/* | @executable_path/*)
          test -f "${bindir}/${name#@*/}" || { echo "${f##*/} loads ${name#@*/}: missing"; failed=1; } ;;
        *) echo "${f##*/} loads ${name}: outside bin"; failed=1 ;;
      esac
    done < <(sed -n 's/^[[:space:]]\{1,\}\(.*\) (compatibility .*/\1/p' <<< "${libs}")
    loads="$(otool -l "${f}")" || refuse "otool failed on ${f}"
    # LC_BUILD_VERSION names the floor as minos; the older LC_VERSION_MIN_MACOSX names it as version.
    minos="$(awk '$1 == "cmd" {c = $2}
      (c == "LC_BUILD_VERSION" && $1 == "minos") || (c == "LC_VERSION_MIN_MACOSX" && $1 == "version") {print $2}' <<< "${loads}")"
    [ -n "${minos}" ] || { echo "${f##*/} names no minimum macOS"; failed=1; }
    for version in ${minos}; do
      [ "$(printf '%s\n%s\n' "${version}" "${floor}" | sort -V | tail -1)" = "${floor}" ] \
        || { echo "${f##*/} needs macOS ${version}, above ${floor}"; failed=1; }
    done
  done
  test "${failed}" -eq 0
  find "${bindir}" -type l | grep . && refuse "unexpected symlink"
  du -sk "${bindir}"
}

main() {
  local archive exe bindir="${pack}/bin"
  if [ "$#" -ne 1 ]; then
    echo "usage: check_llama_pack.sh <archive>" >&2
    return 2
  fi
  archive="$1"
  case "${BACKEND-}" in cpu | vulkan | rocm | cuda | openvino | metal) ;; *) refuse "unknown BACKEND: ${BACKEND-}" ;; esac
  # Files of an earlier check would stand in for files that this archive lacks.
  [ ! -e "${pack}" ] || { echo "check_llama_pack: an earlier check used this folder (check-pack exists). Use a fresh one." >&2; return 2; }
  python -I "${tools}/wheel-build/pack_archive.py" unpack "${archive}" "${pack}"
  check_files "${bindir}"
  check_licences "${bindir}"
  check_backend "${bindir}"
  if [ "${os}" = macOS ]; then check_macos "${bindir}"; fi
  exe="${bindir}/llama-server"
  if [ "${os}" = Windows ]; then exe="${exe}.exe"; fi
  echo "llama-server: ${exe}"
  cd /
  "${exe}" --version
  check_memory_flag "${exe}"
  case "${BACKEND}" in cuda | vulkan | rocm | openvino | metal) "${exe}" --list-devices ;; esac
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi
