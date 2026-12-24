#!/usr/bin/env bash
# Write tool-notices/: the licence texts of what the llama-swap and gguf-parser release files carry, at the versions that
# the pins name. The release files carry no third-party licence texts, so the engine build copies these.
#
# files/         what the build copies into the notices of the engine
# licences.txt   the SPDX names that the licence expression of the engine takes from these texts
# pins.env       the versions that the texts belong to; make lint fails when they differ from the pins
# files.txt      the list of the texts; make lint fails when one is missing or new
#
# The Go modules come from the sources at the pinned tags, for each system that lilbee runs on. The npm packages of the
# llama-swap web page come from the source maps of a build of that page. Last, the module list that Go wrote into each
# release file is compared with the collected texts, so a module with no text stops the script.
#
# Needs git, curl, python3, Go at ENGINE_GO_VERSION or newer, node and npm.
#
# Usage: collect_tool_notices.sh [<folder>]   (default: tool-notices beside this script)

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="${script_dir}/../.."
# shellcheck source=/dev/null
source "${root}/engine-versions.env"
# shellcheck source=tools/wheel-build/pack_common.sh
source "${script_dir}/pack_common.sh"

out="${1:-${script_dir}/tool-notices}"
WORK="$(mktemp -d)"
export GOTOOLCHAIN=local

# The go-licenses binary is built for this computer once, so that GOOS selects the system that it reads and not the
# system that it runs on. This replaces the function of pack_common.sh, which builds it on each call.
GOBIN="${WORK}/bin" go install "github.com/google/go-licenses/v2@${GO_LICENSES_VERSION}"
golicenses() { "${WORK}/bin/go-licenses" "$@"; }

git clone -q --depth 1 --branch "${ENGINE_LLAMA_SWAP_VERSION}" "${ENGINE_LLAMA_SWAP_REPO}" "${WORK}/llama-swap"
git clone -q --depth 1 --branch "${ENGINE_GGUF_PARSER_REF}" "${ENGINE_GGUF_PARSER_REPO}" "${WORK}/gguf-parser-go"

collected="${WORK}/files"
mkdir -p "${collected}/THIRD-PARTY"
: > "${WORK}/names.txt"
for goos in linux darwin windows; do
  mkdir -p "${WORK}/${goos}/THIRD-PARTY"
  (
    export GOOS="${goos}" CGO_ENABLED=0
    collect_go_licences "${WORK}/${goos}" "${WORK}/llama-swap" "${WORK}/gguf-parser-go/cmd/gguf-parser"
  )
  cp -Rf "${WORK}/${goos}/." "${collected}/"
done
cp "${WORK}/llama-swap/LICENSE.md" "${collected}/LICENSE-llama-swap"
cp "${WORK}/gguf-parser-go/LICENSE" "${collected}/LICENSE-gguf-parser"

( cd "${WORK}/llama-swap/ui" && npm ci --no-audit --no-fund && npx vite build --sourcemap --outDir "${WORK}/ui-dist" --emptyOutDir )
python3 -I "${script_dir}/collect_npm_licences.py" "${WORK}/llama-swap/ui" "${WORK}/ui-dist" \
  "${collected}/THIRD-PARTY/llama-swap-ui" "${WORK}/names.txt"

# Each release file names the Go modules that are in it.
for cell in linux-x86_64 linux-arm64 macos-arm64 macos-x86_64 windows-x86_64; do
  python3 "${root}/tools/fetch_engine_tools.py" --cell "${cell}" "${WORK}/release/${cell}"
  for program in "${WORK}/release/${cell}"/*; do
    tool="$(basename "${program}" .exe)"
    listing="$(go version -m "${program}")"
    modules="$(awk '$1 == "dep" { print $2 }' <<< "${listing}")"
    [ -n "${modules}" ] || { echo "${program} names no module" >&2; exit 1; }
    while IFS= read -r module; do
      # The root module of gguf-parser has its text in LICENSE-gguf-parser.
      [ "${module}" != github.com/gpustack/gguf-parser-go ] || continue
      [ -d "${collected}/THIRD-PARTY/${tool}/${module}" ] || {
        echo "the ${cell} ${tool} release file holds ${module}, which has no collected licence" >&2
        exit 1
      }
    done <<< "${modules}"
  done
done

mkdir -p "${out}"
rm -rf "${out:?}/files"
cp -R "${collected}" "${out}/files"
# BSD-3-Clause is the licence of the Go library, in files/LICENSE-Go.
{ cat "${WORK}/names.txt"; echo BSD-3-Clause; } | tr -d '\r' | grep -v '^$' | LC_ALL=C sort -u > "${out}/licences.txt"
printf 'ENGINE_LLAMA_SWAP_VERSION=%s\nENGINE_GGUF_PARSER_REF=%s\n' \
  "${ENGINE_LLAMA_SWAP_VERSION}" "${ENGINE_GGUF_PARSER_REF}" > "${out}/pins.env"
( cd "${out}" && find files licences.txt -type f | LC_ALL=C sort > files.txt )
find "${out}" -type f | wc -l
