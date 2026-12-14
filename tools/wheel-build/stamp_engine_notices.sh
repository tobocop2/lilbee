#!/usr/bin/env bash
# Move the notices of the engine from bin/NOTICES to the project of the engine wheel, and set the licence expression and
# the licence files in the project file, so the wheel lists a licence for the engine and carries the notice files.
#
# build_llama_server.sh writes bin/NOTICES, because the mirror and the Actions cache restore bin/ and nothing beside it.
# The step that installs the wheel runs this script on every path (a built engine, a mirror hit or a cache hit), after
# the pin is written. The script stops when the engine has no notices.
#
# Usage: stamp_engine_notices.sh [<engine wheel project>]   (default: packaging/engine-wheel)

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="${1:-${script_dir}/../../packaging/engine-wheel}"
notices="${project}/lilbee_engine_llama_cpp/bin/NOTICES"

[ -s "${notices}/license-expression.txt" ] || { echo "the engine has no notices in ${notices}" >&2; exit 1; }
expression="$(tr -d '\r' < "${notices}/license-expression.txt")"
version="$(sed -n 's/^version = "\(.*\)"$/\1/p' "${project}/pyproject.toml" | head -1)"

rm "${notices}/license-expression.txt"
cp -R "${notices}/." "${project}/"
rm -r "${notices}"
interpreter="$(command -v python || command -v python3)"
"${interpreter}" "${script_dir}/stamp_engine_wheel.py" "${project}/pyproject.toml" "${version}" "${expression}"
grep -E '^(license|license-files|requires)' "${project}/pyproject.toml"
