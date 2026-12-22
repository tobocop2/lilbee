#!/usr/bin/env bash
# Start the pack build of each engine whose pin moved, and report each engine that gets no build.
#
# Usage: start_pack_builds.sh <lilbee-commit> <bump-output-file>
# The file holds the output of tools/bump_engine_pins.py. PACKS_TOKEN starts workflows of the packs
# repository; GH_TOKEN opens the issues here.

set -euo pipefail

commit="${1:?usage: start_pack_builds.sh <lilbee-commit> <bump-output-file>}"
output="${2:?usage: start_pack_builds.sh <lilbee-commit> <bump-output-file>}"
packs_repo=tobocop2/lilbee-engine-packs
report="$(dirname "$0")/engine_pack_issue.sh"

# The name that the packs workflow gives each engine of the bump output.
pack_of() {
  case "$1" in
    llama.cpp | OpenVINO) echo llama ;;
    ik_llama.cpp) echo ik ;;
    mistral.rs) echo mistralrs ;;
    TEI) echo tei ;;
    mlx-lm) echo mlx ;;
    "OpenVINO Model Server") echo ovms ;;
    Lemonade) echo lemonade ;;
    *)
      echo "start_pack_builds: no pack is named for the engine '$1'" >&2
      return 1
      ;;
  esac
}

while IFS= read -r line; do
  bash "${report}" "$(sed -E 's/^held ([^:]+): .*/\1/' <<<"${line}")" "The weekly sync held this engine, so no newer pack is built: ${line#*: }"
done < <(grep '^held ' "${output}" || true)

started=" "
while IFS= read -r line; do
  engine=$(sed -E 's/^bumped ([^:]+): .*/\1/' <<<"${line}")
  pack=$(pack_of "${engine}")
  case "${started}" in *" ${pack} "*) continue ;; esac
  started+="${pack} "
  if ! GH_TOKEN="${PACKS_TOKEN:-}" gh workflow run build-packs.yml --repo "${packs_repo}" \
    -f "engine=${pack}" -f "lilbee_ref=${commit}" -f "tag_suffix=${pack}-${commit:0:12}"; then
    bash "${report}" "${engine}" "The weekly sync could not start the pack build in ${packs_repo} for ${line#bumped } at lilbee commit ${commit}."
  fi
done < <(grep '^bumped ' "${output}" || true)
