#!/usr/bin/env bash
# Pack the ROCm userspace the engine links into the wheel's bin/, so an AMD user
# needs only a kernel driver. Separate script because it is the one part of the
# engine build testable without a GPU (tests/test_bundle_rocm_runtime.py). Whether
# the result loads is settled by tools/qa/assert_rocm_bundle_loads.sh.
#
# Reads:
#   ROCM_PATH     the ROCm install to pack from (default from engine-versions.env)
#   ROCM_TARGETS  the gfx targets the engine was compiled for; rocBLAS kernels for any
#                 other architecture are dropped. Unset keeps them all.
# Arguments:
#   the wheel's bin/ directory, holding the freshly built engine
#   the directory that receives LICENSE-ROCm-<package>, one text for each ROCm package shipped

set -euo pipefail

pkg_bin_dir="${1:?the wheel bin/ directory is required}"
notice_dir="${2:?the notice directory is required}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${script_dir}/../../engine-versions.env"

rocm_root="${ROCM_PATH:-/opt/rocm-${ENGINE_ROCM_VERSION}}"
# SONAMEs copied out of the ROCm tree, set by copy_rocm_closure.
bundled=""
# ROCm 7 splits what the engine links: hip, rocblas and hipblas under lib, clang's
# OpenMP runtime under lib/llvm/lib. The rocm cell compiles with AMD's clang, so
# ggml's OpenMP is libomp from the second rather than the host's libgomp.
rocm_lib_dirs="${rocm_root}/lib ${rocm_root}/lib/llvm/lib"

# Where build_hipblas_without_solver puts its library.
hipblas_dir=""

# The libraries a required-check names. Everything else is discovered.
#
# libamd_comgr is here because nothing links it: libamdhip64 dlopens it by SONAME, on
# the ahead-of-time path, so the DT_NEEDED walk cannot see it and neither can an ldd
# gate. It is also seeded explicitly (copy_dlopened_libs), so the bundle never depends on
# another library happening to declare it.
required_libs="libamdhip64 librocblas libhipblas libamd_comgr"
# Stems loaded by name at runtime. Only the SONAME form is taken: ROCm ships
# libamd_comgr.so, .so.3 and .so.3.0.0, and cp -L would turn each into its own
# 152 MiB copy.
dlopened_libs="libamd_comgr.so"

needed_by() {
  readelf -d "$1" 2>/dev/null | sed -n 's/.*NEEDED.*\[\(.*\)\]/\1/p'
}

# Libraries loaded by name at runtime rather than linked. No walk can discover them.
copy_dlopened_libs() {
  local stem soname
  for stem in ${dlopened_libs}; do
    soname="$(soname_form "${stem}")"
    [ -n "${soname}" ] || { echo "no ${stem}.N under ${rocm_root}/lib" >&2; exit 1; }
    [ -e "${pkg_bin_dir}/${soname}" ] && continue
    cp -L "${rocm_root}/lib/${soname}" "${pkg_bin_dir}/"
    bundled="${bundled} ${soname}"
    pending="${pending} ${pkg_bin_dir}/${soname}"
    echo "bundled dlopened library: ${soname}"
  done
}

# The one name a loader asks for: libfoo.so.3, not the libfoo.so dev symlink and not
# the fully-versioned libfoo.so.3.0.0 behind it.
soname_form() {
  local stem="$1" match name
  for match in "${rocm_root}"/lib/"${stem}".[0-9]*; do
    [ -e "${match}" ] || continue
    name="$(basename "${match}")"
    case "${name#"${stem}".}" in
      *.*) continue ;;
    esac
    printf '%s' "${name}"
    return
  done
}

# The SDK's libhipblas calls rocsolver_* functions, so it cannot load without librocsolver
# (888 MB, and nothing here calls it). hipBLAS is built from the matching ROCm tag without
# the solver entry points, under the SDK's own SONAME, and the walk below finds that copy
# first. The SDK copy is never bundled, so rocSOLVER is never reached either.
build_hipblas_without_solver() {
  local soname
  soname="$(soname_form libhipblas.so)"
  [ -n "${soname}" ] || { echo "no libhipblas.so.N under ${rocm_root}/lib" >&2; exit 1; }
  hipblas_dir="$(mktemp -d)"
  # A delete that fails is reported, and it does not change the exit code.
  trap 'rm -rf "${hipblas_dir}" || echo "bundle_rocm_runtime: could not remove ${hipblas_dir}" >&2' EXIT
  ROCM_PATH="${rocm_root}" "${script_dir}/build_hipblas_without_solver.sh" "${soname}" "${hipblas_dir}"
}

resolve_in_rocm() {
  local soname="$1" dir
  # Libraries built here come before the SDK's.
  if [ -n "${hipblas_dir}" ] && [ -e "${hipblas_dir}/${soname}" ]; then
    printf '%s' "${hipblas_dir}/${soname}"
    return
  fi
  for dir in ${rocm_lib_dirs}; do
    if [ -e "${dir}/${soname}" ]; then
      printf '%s' "${dir}/${soname}"
      return
    fi
  done
}

# Breadth-first over DT_NEEDED, seeded with everything the build produced rather than
# the HIP backend alone: llama-server went through the same compiler and links libomp
# where the backend does not. SONAMEs move between ROCm releases, so the closure is
# discovered rather than listed.
copy_rocm_closure() {
  local pending next lib soname src
  bundled=""
  pending=$(find "${pkg_bin_dir}" -maxdepth 1 -type f)
  copy_dlopened_libs
  while [ -n "${pending}" ]; do
    next=""
    for lib in ${pending}; do
      for soname in $(needed_by "${lib}"); do
        case " ${bundled} " in *" ${soname} "*) continue ;; esac
        if [ -e "${pkg_bin_dir}/${soname}" ]; then continue; fi
        src="$(resolve_in_rocm "${soname}")"
        # A miss means the host owns it (libnuma, libdrm, libelf, zlib and zstd included).
        [ -n "${src}" ] || continue
        cp -L "${src}" "${pkg_bin_dir}/"
        bundled="${bundled} ${soname}"
        next="${next} ${pkg_bin_dir}/${soname}"
      done
    done
    pending="${next}"
  done
  echo "bundled ROCm runtime:${bundled:- NONE}"
}

# The build dereferences SONAME symlinks into real files, so each library ships up to
# three times (437 MB each for the HIP backend), and a wheel cannot carry symlinks.
# Which name is load-bearing is derived, not assumed: if anything DT_NEEDEDs a member
# of the group the backend is linked, so keep only those names; if nothing does, ggml
# dlopens the plain name, so keep that. Only drops a duplicate of a surviving name.
drop_redundant_copies() {
  local needed="" obj name stem keep
  for obj in "${pkg_bin_dir}"/*; do
    [ -f "${obj}" ] || continue
    needed="${needed} $(needed_by "${obj}" | tr '\n' ' ')"
  done

  for obj in "${pkg_bin_dir}"/*.so*; do
    [ -f "${obj}" ] || continue
    name="$(basename "${obj}")"
    stem="${name%%.so*}"
    # A name something links against is load-bearing whatever else is true.
    case " ${needed} " in *" ${name} "*) continue ;; esac
    if group_is_linked "${stem}" "${needed}"; then
      # Linked group: the SONAME carries it, so this alias is dead.
      keep=""
    else
      # dlopen group: the plain name is the only one ggml can ask for.
      [ "${name}" = "${stem}.so" ] && keep="1" || keep=""
    fi
    [ -z "${keep}" ] || continue
    identical_to_a_kept_name "${obj}" "${stem}" "${needed}" || continue
    rm -f "${obj}"
    forget_bundled "${name}"
    echo "dropped redundant copy: ${name}"
  done
}

# bundled names files that exist. Every pass that deletes one maintains that, because
# repoint_runpaths walks the list and patchelf fails hard on a missing file.
forget_bundled() {
  local gone="$1" soname kept=""
  for soname in ${bundled}; do
    [ "${soname}" = "${gone}" ] || kept="${kept} ${soname}"
  done
  bundled="${kept}"
}

# Does anything link against some member of this library's name group?
group_is_linked() {
  local stem="$1" needed="$2" n
  for n in ${needed}; do
    case "${n}" in "${stem}.so"*) return 0 ;; esac
  done
  return 1
}

# Only delete a file whose bytes survive under another name, so a mistake in the rules
# above cannot remove the last copy of a library.
identical_to_a_kept_name() {
  local obj="$1" stem="$2" needed="$3" other name
  for other in "${pkg_bin_dir}/${stem}".so*; do
    [ -f "${other}" ] || continue
    [ "${other}" != "${obj}" ] || continue
    name="$(basename "${other}")"
    case " ${needed} " in *" ${name} "*) cmp -s "${obj}" "${other}" && return 0 ;; esac
    [ "${name}" = "${stem}.so" ] || continue
    group_is_linked "${stem}" "${needed}" || { cmp -s "${obj}" "${other}" && return 0; }
  done
  return 1
}

# A copied library keeps the runpath it was built with, which points into the ROCm
# install that will not exist on a user's machine. Repoint each at its own directory
# so the bundle resolves against itself. patchelf is what auditwheel uses for this.
assert_patchelf_available() {
  command -v patchelf >/dev/null || {
    echo "patchelf is required to relocate the bundled ROCm libraries" >&2
    exit 1
  }
}

repoint_runpaths() {
  local soname
  for soname in $1; do
    patchelf --set-rpath '$ORIGIN' "${pkg_bin_dir}/${soname}"
  done
}

# rocBLAS loads its Tensile kernels as data rather than linking them, and looks beside
# its own .so for them. Omitting them yields a library that loads and then fails on
# the first matrix multiply. Sized by the gfx targets built, so this tracks
# AMDGPU_TARGETS rather than being a fixed cost.
copy_rocblas_kernels() {
  [ -d "${rocm_root}/lib/rocblas/library" ] || return 0
  mkdir -p "${pkg_bin_dir}/rocblas"
  cp -RL "${rocm_root}/lib/rocblas/library" "${pkg_bin_dir}/rocblas/"
  drop_kernels_for_unbuilt_targets
}

# rocBLAS ships kernels for every architecture its build covered, which is more than the
# engine was compiled for. A kernel file names its target, so the ones for architectures
# this wheel cannot run on are dead weight. ROCM_TARGETS is what cmake was given; without
# it nothing is dropped, since guessing wrong here costs a GPU that silently falls back.
drop_kernels_for_unbuilt_targets() {
  local dir="${pkg_bin_dir}/rocblas/library" file name target keep
  [ -n "${ROCM_TARGETS:-}" ] || { echo "ROCM_TARGETS unset: keeping every rocBLAS kernel"; return 0; }
  local wanted=" $(echo "${ROCM_TARGETS}" | tr ';' ' ') "

  for file in "${dir}"/*; do
    [ -f "${file}" ] || continue
    name="$(basename "${file}")"
    # The architecture this file is for, if it names one. Files that name none are
    # shared metadata and always stay.
    # || true: grep exits 1 on the metadata files that name no architecture, which
    # set -e would otherwise treat as a build failure.
    target="$(echo "${name}" | grep -o 'gfx[0-9a-f]*' | head -1 || true)"
    [ -n "${target}" ] || continue
    case "${wanted}" in *" ${target} "*) keep="1" ;; *) keep="" ;; esac
    [ -n "${keep}" ] || rm -f "${file}"
  done
  echo "rocBLAS kernels kept for:${ROCM_TARGETS}"
}

assert_rocm_dirs_exist() {
  local dir
  for dir in ${rocm_lib_dirs}; do
    [ -d "${dir}" ] || { echo "ROCm library dir ${dir} does not exist" >&2; exit 1; }
  done
}

assert_backend_was_built() {
  compgen -G "${pkg_bin_dir}/libggml-hip.so*" >/dev/null || {
    echo "no libggml-hip.so was built: the rocm cell produced no backend" >&2
    exit 1
  }
}

# hipBLAS with its solver block calls rocsolver_* functions, and the pack carries no
# librocsolver. ggml loads the HIP backend with dlopen(RTLD_NOW), so one undefined symbol
# fails that load and the engine runs on the CPU (#1503). Read the symbol table of what
# is about to ship rather than trusting that the build option took effect.
assert_hipblas_calls_no_rocsolver() {
  local lib calls
  for lib in "${pkg_bin_dir}"/libhipblas.so*; do
    [ -f "${lib}" ] || continue
    calls="$(nm -D --undefined-only "${lib}" | grep -E '(^|[[:space:]])rocsolver_' || true)"
    [ -z "${calls}" ] || {
      echo "$(basename "${lib}") calls rocSOLVER, which the bundle does not carry:" >&2
      echo "${calls}" | head -5 >&2
      exit 1
    }
  done
}

# A driverless runner cannot exec this to find out, so gate on the copy.
assert_bundle_is_complete() {
  local required
  for required in ${required_libs}; do
    compgen -G "${pkg_bin_dir}/${required}.so*" >/dev/null || {
      echo "no ${required} in the bundle: the ROCm bundle is incomplete" >&2
      exit 1
    }
  done
  [ -d "${pkg_bin_dir}/rocblas/library" ] || {
    echo "rocBLAS kernels missing: librocblas loads them at runtime and would fail on first use" >&2
    exit 1
  }
}

# Each ROCm package that owns a shipped library gets LICENSE-ROCm-<package> in the notice folder,
# read from the licence files of the installed package. The text opens with the shipped libraries
# of that package. libamd_comgr embeds the LLVM compiler, so the licence of rocm-llvm ships too.
# The image is an rpm system (the wheel build) or a dpkg system (the Ubuntu runner, whose package
# names end in the ROCm version). The notice file names the package without that suffix.
# An rpm system can carry dpkg and the Ubuntu runner carries rpm, so the owner of a ROCm library decides.
dpkg_system() {
  command -v dpkg >/dev/null &&
    dpkg -S "$(readlink -f "${rocm_root}/lib/$(soname_form librocblas.so)")" >/dev/null 2>&1
}

package_of() {
  if dpkg_system; then
    dpkg -S "$1" | head -1 | cut -d: -f1
  else
    rpm -qf --qf '%{NAME}' "$1"
  fi
}

package_files() {
  if dpkg_system; then dpkg -L "$1"; else rpm -ql "$1"; fi
}

write_rocm_notices() {
  local owners packages pkg label out file lib dir suffix=""
  owners="$(for file in "${pkg_bin_dir}"/*; do
    lib="$(basename "${file}")"
    for dir in ${rocm_lib_dirs}; do
      if [ -f "${dir}/${lib}" ]; then
        printf '%s %s\n' "$(package_of "$(readlink -f "${dir}/${lib}")")" "${lib}"
      fi
    done
  done | sort -u)"
  packages="$(printf '%s\n' "${owners}" | cut -d' ' -f1 | sort -u)"
  [ -n "${packages}" ] || { echo "no ROCm package owns a shipped library" >&2; exit 1; }
  if dpkg_system; then
    pkg="$(printf '%s\n' "${packages}" | head -1)"
    suffix="${pkg##*[!0-9.]}"
  fi
  packages="$(printf '%s\nrocm-llvm%s\n' "${packages}" "${suffix}" | sort -u)"
  mkdir -p "${notice_dir}"
  for pkg in ${packages}; do
    label="${pkg%"${suffix}"}"
    out="${notice_dir}/LICENSE-ROCm-${label}"
    : > "${out}"
    while IFS= read -r file; do
      [ -f "${file}" ] || continue
      { echo "== ${file}"; cat "${file}"; echo; } >> "${out}"
    done < <(package_files "${pkg}" | grep -E '/share/doc/[^/]+/LICENSE[^/]*$')
    [ -s "${out}" ] || { echo "${label} ships no licence file" >&2; exit 1; }
    {
      echo "Shipped libraries of the ${label} package:"
      printf '%s\n' "${owners}" | awk -v pkg="${pkg}" '$1 == pkg { print "  " $2 }'
      echo
      cat "${out}"
    } > "${out}.named"
    mv "${out}.named" "${out}"
  done
}

assert_patchelf_available
assert_rocm_dirs_exist
assert_backend_was_built
build_hipblas_without_solver
copy_rocm_closure
drop_redundant_copies
repoint_runpaths "${bundled}"
copy_rocblas_kernels
assert_hipblas_calls_no_rocsolver
assert_bundle_is_complete
write_rocm_notices
echo "rocm bundle size: $(du -sh "${pkg_bin_dir}" | cut -f1)"
