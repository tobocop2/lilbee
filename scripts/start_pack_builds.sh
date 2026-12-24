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
# A report that fails stops no later report or build; the script then fails at its end.
status=0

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
  engine=$(sed -E 's/^held ([^:]+): .*/\1/' <<<"${line}")
  reason=${line#*: }
  case "${reason}" in
    *"does not resolve with"*)
      fix="Read the requirements of the newest ${engine} release. If a newer mlx or mlx-lm release corrects them, the next weekly sync takes it. If not, change the mlx rule in tools/bump_engine_pins.py so that it picks versions that resolve together."
      ;;
    *)
      fix="Check the newest release of ${engine}. If it is complete now, the next weekly sync takes it. If not, change the pack build or the pin rule of the engine for this release."
      ;;
  esac
  # An indented block: the reason holds text of other projects.
  bash "${report}" "${engine}" "held at the old version" \
    "The weekly sync did not move ${engine} to its newest release, so no newer pack is built." \
    "The sync reports:"$'\n\n'"    ${reason}" \
    "${fix}" \
    "The weekly sync held this engine, so no newer pack is built: ${reason}" || status=1
done < <(grep '^held ' "${output}" || true)

started=" "
while IFS= read -r line; do
  engine=$(sed -E 's/^bumped ([^:]+): .*/\1/' <<<"${line}")
  pack=$(pack_of "${engine}")
  case "${started}" in *" ${pack} "*) continue ;; esac
  started+="${pack} "
  if ! GH_TOKEN="${PACKS_TOKEN:-}" gh workflow run build-packs.yml --repo "${packs_repo}" \
    -f "engine=${pack}" -f "lilbee_ref=${commit}" -f "tag_suffix=${pack}-${commit:0:12}"; then
    bash "${report}" "${engine}" "build did not start" \
      "The weekly sync moved the pin of ${engine}, but the pack build did not start." \
      "GitHub did not accept the start of the build workflow in ${packs_repo} at lilbee commit ${commit}. The log of the job holds the error." \
      "Read the error in the log of the job and correct it. Then start one build by hand, as the README of ${packs_repo} says: run its build workflow with the inputs engine \`${pack}\`, lilbee_ref \`${commit}\` and tag_suffix \`${pack}-${commit:0:12}\`." \
      "The weekly sync could not start the pack build in ${packs_repo} for ${line#bumped } at lilbee commit ${commit}." || status=1
  fi
done < <(grep '^bumped ' "${output}" || true)
exit "${status}"
