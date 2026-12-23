#!/usr/bin/env bash
# Functions that the engine pack scripts share. Source this file; the caller sets `set -euo pipefail`.

# The host as GitHub names it: Linux, macOS or Windows.
host_os() {
  if [ -n "${RUNNER_OS:-}" ]; then
    printf '%s\n' "${RUNNER_OS}"
    return
  fi
  case "$(uname -s)" in
    Linux) echo Linux ;;
    Darwin) echo macOS ;;
    MINGW* | MSYS* | CYGWIN*) echo Windows ;;
    *)
      echo "packs do not build on $(uname -s)" >&2
      return 1
      ;;
  esac
}

# Print the name of the first interpreter on PATH that is Python 3.12.
python_312() {
  local name version
  for name in python python3.12 python3; do
    command -v "${name}" >/dev/null || continue
    version="$("${name}" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null | tr -d '\r')" || continue
    if [ "${version}" = 3.12 ]; then
      printf '%s\n' "${name}"
      return
    fi
  done
  echo "Python 3.12 is not on PATH. Install it and run the command again." >&2
  return 1
}

# Put a venv of Python 3.12 first on PATH: the build tools do not go into the Python of the computer.
use_build_python() {
  local base
  base="$(python_312)"
  "${base}" -m venv pack-venv
  if [ "$(host_os)" = Windows ]; then PATH="${PWD}/pack-venv/Scripts:${PATH}"; else PATH="${PWD}/pack-venv/bin:${PATH}"; fi
  export PATH
}

# Print the header block of a METADATA text on stdin: the lines before the first blank line. The description follows that
# line and is free text. sed reads to the end, so a writer upstream gets no SIGPIPE.
metadata_header() {
  sed '/^$/,$d'
}

# Refuse when ldd cannot read a binary, or when a library that the binary needs is not found. A failed ldd (wrong
# architecture, no file, no execute right) prints no "not found" line, so its status is read before its text. The
# optional pattern names a library that the host supplies and the container lacks, such as the NVIDIA driver.
assert_libraries_resolve() {  # binary [host-library-pattern]
  local libs missing
  libs="$(ldd "$1" 2>&1)" || { echo "ldd failed on $1: ${libs}" >&2; return 1; }
  missing="$(grep 'not found' <<< "${libs}" || true)"
  if [ -n "${2:-}" ]; then missing="$(grep -v -- "$2" <<< "${missing}" || true)"; fi
  [ -z "${missing}" ] || { echo "${1##*/} has an unresolved library" >&2; echo "${missing}"; return 1; }
}

# Refuse a shared library that the list of allowed names lacks. stdin holds `readelf -d` text; each NEEDED line names one
# library. A pack must carry or declare every library that its server loads, so a new import stops the build.
assert_needed_allowed() {  # allowed-name...
  local line name candidate count=0 refused=() found
  while IFS= read -r line; do
    [[ "${line}" == *"(NEEDED)"* ]] || continue
    name="${line#*\[}"
    name="${name%\]*}"
    count=$((count + 1))
    # Each NEEDED name is compared as a whole with each allowed name, so a part of a name or a name that holds a space
    # cannot match.
    found=0
    for candidate in "$@"; do
      if [ "${name}" = "${candidate}" ]; then found=1; break; fi
    done
    [ "${found}" -eq 1 ] || refused+=("${name}")
  done
  [ "${count}" -gt 0 ] || { echo "assert_needed_allowed: no NEEDED line to check" >&2; return 1; }
  [ "${#refused[@]}" -eq 0 ] || { echo "the server needs a library that no pack carries: ${refused[*]}" >&2; return 1; }
}

# The libraries that the first-party files of an ik pack may import. The build image holds libraries that a host may lack
# (libgomp.so.1 is one), so a resolved library proves nothing. The files may import the libraries of every Linux host (the
# manylinux policy), the files of the pack and, for CUDA, the driver library of the host. Any other import stops the build.
assert_pack_imports_allowed() {  # backend bin-dir file...
  local pack_backend="$1" bin_dir="$2" f
  local allowed=(libc.so.6 libm.so.6 libgcc_s.so.1 libstdc++.so.6 ld-linux-x86-64.so.2)
  shift 2
  if [ "${pack_backend}" = cuda ]; then allowed+=(libcuda.so.1); fi
  for f in "${bin_dir}"/*; do allowed+=("${f##*/}"); done
  for f in "$@"; do assert_needed_allowed "${allowed[@]}" < <(readelf -d "${f}"); done
}

# Write the notice of a CPU pack, which links the OpenMP runtime of GCC statically. The text of the runtime exception comes
# from the toolchain, and a notice without it stops the build.
write_runtime_notice() {  # notice-file gcc-binary-dir doc-dir
  {
    echo "libgomp, the OpenMP runtime of $("$2/gcc" --version | head -1), is linked into llama-server."
    echo "It is under GPL-3.0-or-later with the GCC Runtime Library Exception, version 3.1, which follows."
    echo "The source is at https://gcc.gnu.org/git/gcc.git (the libgomp folder of the GCC 13 release)."
    echo
    cat "$3/COPYING.RUNTIME"
  } > "$1"
  grep -q 'GCC RUNTIME LIBRARY EXCEPTION' "$1"
}

# Print one file of the dist-info folder of a wheel with LF line ends: a Windows build writes CRLF. The folder of the
# wheel is at the top of the archive; a bundled interpreter holds more dist-info folders below it.
dist_info() {  # wheel file
  python -c 'import pathlib, sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
paths = [pathlib.PurePosixPath(n) for n in z.namelist()]
(path,) = [p for p in paths if p.name == sys.argv[2] and p.parent.suffix == ".dist-info" and len(p.parts) == 2]
sys.stdout.buffer.write(b"\n".join(z.read(str(path)).splitlines()) + b"\n")' "$1" "$2"
}

# Print the sha256 line of one file, "<digest>  <file name>", as sha256sum writes it in the folder of the file.
sha256_line() {  # file
  local dir name
  dir="$(dirname "$1")"
  name="$(basename "$1")"
  if command -v sha256sum >/dev/null; then
    (cd "${dir}" && sha256sum "${name}")
  else
    (cd "${dir}" && shasum -a 256 "${name}")
  fi
}

# Write a throwaway wheel that holds one server binary, for auditwheel and delocate: each reads only wheels.
binary_wheel() {  # python binary version platform-tag folder
  local python="$1" binary="$2" version="$3" platform="$4" out="$5" tree="$5/tree" info
  info="${tree}/lilbee_engine_tei-${version}.dist-info"
  mkdir -p "${tree}/lilbee_engine_tei/bin" "${info}"
  cp "${binary}" "${tree}/lilbee_engine_tei/bin/"
  printf 'Metadata-Version: 2.1\nName: lilbee-engine-tei\nVersion: %s\n' "${version}" > "${info}/METADATA"
  printf 'Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: py3-none-%s\n' "${platform}" > "${info}/WHEEL"
  "${python}" -m wheel pack "${tree}" -d "${out}/dist"
}

# Write the archive of a pack into a folder, and its sha256 file beside it. Run it at the root of the checkout.
write_pack() {  # python pack-root output-folder pack_archive-argument...
  local python="$1" root="$2" out="$3" archive
  shift 3
  archive="$("${python}" tools/wheel-build/pack_archive.py write "${root}" "${out}" "$@" | tr -d '\r')" || return 1
  sha256_line "${archive}" > "${archive}.sha256" || return 1
  cat "${archive}.sha256"
  ls -l "${out}"
}

# Download one asset of a GitHub release into a folder and compare it to the digest that GitHub lists.
fetch_release_asset() {  # repository tag asset folder
  local repo="$1" tag="$2" name="$3" dir="$4" want got
  gh release download "${tag}" -R "${repo}" --pattern "${name}" --dir "${dir}" || return 1
  want="$(gh release view "${tag}" -R "${repo}" --json assets \
    --jq ".assets[] | select(.name==\"${name}\") | .digest" | tr -d '\r')" || return 1
  got="$(sha256_line "${dir}/${name}")" || return 1
  got="sha256:${got%% *}"
  [ "${want}" = "${got}" ] || { echo "digest mismatch ${name}: ${want} ${got}" >&2; return 1; }
}

# Join the licence terms on stdin, one per line, with " AND ". A term keeps its first place; a repeat is dropped.
merge_terms() {
  tr -d '\r' | grep -v '^$' \
    | awk '!seen[$0]++ { printf "%s%s", (n++ ? " AND " : ""), $0 } END { print "" }'
}

golicenses() {
  go run "github.com/google/go-licenses/v2@${GO_LICENSES_VERSION}" "$@"
}

# Fail on a copyleft or unknown licence, save the texts of the modules that the binary links under <out>/THIRD-PARTY/<name>,
# and add their SPDX names to ${WORK}/names.txt. ${WORK}/names.tmpl is the go-licenses template that prints the names.
collect_modules() {  # out name folder [extra ignore arguments]
  local save="$1/THIRD-PARTY/$2" dir="$3"
  shift 3
  (
    cd "${dir}" || return
    golicenses check . "$@" --disallowed_types=forbidden,restricted,reciprocal,unknown
    golicenses save . "$@" --save_path "${save}"
    golicenses report . "$@" --template "${WORK}/names.tmpl" >> "${WORK}/names.txt"
  )
}

# Collect the licences of the Go modules that llama-swap and gguf-parser link, and copy the licence of the Go library to
# <out>/LICENSE-Go. <out> is an absolute path.
collect_go_licences() {  # out llama-swap-folder gguf-parser-command-folder
  local out="$1" swap="$2" parser="$3" std pkg goroot ignore=()
  # go-licenses cannot read the standard library, so every standard package is ignored. The licence of the library is
  # copied from GOROOT.
  std="$(go list std | tr -d '\r')"
  while IFS= read -r pkg; do ignore+=(--ignore "${pkg}"); done <<< "${std}"
  printf '{{ range . }}{{ .LicenseName }}\n{{ end }}' > "${WORK}/names.tmpl"
  collect_modules "${out}" llama-swap "${swap}" "${ignore[@]}"
  # The binary lives in a nested module that has no licence file of its own; the licence file at the repository root covers it.
  collect_modules "${out}" gguf-parser "${parser}" "${ignore[@]}" --ignore github.com/gpustack/gguf-parser-go/cmd/gguf-parser
  goroot="$(go env GOROOT | tr -d '\r')"
  cp "${goroot//\\//}/LICENSE" "${out}/LICENSE-Go"
}

# Install the pinned build tools into a Python. Each file is a requirements file that lists every tool, and what the
# tool needs, with one version and its digests. pip refuses a line without a version or a digest, an archive with
# another digest, and a listed tool that needs one that no file lists. pip does not know which tools the build needs, so
# it accepts a file that lacks one: the tests of the packs check the names. This function refuses a file that pins no
# tool, because pip installs nothing from it and succeeds.
# pip does not check the digest of a tool that the Python already holds at that version. --force-reinstall makes pip
# install each listed tool again from an archive that it checks. A package that no file lists stays in the Python and
# the build sees it, so the caller passes the Python of a fresh venv.
# A constraints file is not enough: a pip before 26.1 refuses a named tool that only a constraint pins.
install_build_tools() {  # python requirements-file...
  local python="$1" file files=()
  shift
  [ "$#" -gt 0 ] || { echo "install_build_tools: name a requirements file" >&2; return 2; }
  for file in "$@"; do
    grep -qE '^[[:alnum:]].*==' "${file}" || { echo "install_build_tools: ${file} pins no tool" >&2; return 2; }
    files+=(-r "${file}")
  done
  "${python}" -m pip install --require-hashes --force-reinstall "${files[@]}"
}

# Build the wheel of the project in the current folder with the tools that install_build_tools installed.
# The build makes no environment of its own, so it installs nothing: a tool that the project needs and the
# Python lacks stops the build.
build_wheel_with_tools() {  # python build-argument...
  local python="$1"
  shift
  "${python}" -m build --wheel --no-isolation "$@"
}

# Copy the one wheel of a build folder into the output folder and write its sha256 file beside it.
collect_wheel() {  # build-folder output-folder
  local from="$1" out="$2" wheels name
  mkdir -p "${out}"
  cp "${from}"/*.whl "${out}/" || return 1
  wheels=("${out}"/*.whl)
  [ "${#wheels[@]}" -eq 1 ] || { echo "expected one wheel in ${out}, found ${#wheels[@]}" >&2; return 1; }
  name="$(basename "${wheels[0]}")"
  sha256_line "${wheels[0]}" > "${out}/${name}.sha256" || return 1
  cat "${out}/${name}.sha256"
  ls -l "${out}"
}
