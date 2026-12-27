#!/usr/bin/env bash
# The pack names and the build steps of the pack reports. Source this file.

pack_of() {  # engine
  case "$1" in
    llama.cpp | OpenVINO) echo llama ;;
    ik_llama.cpp) echo ik ;;
    mistral.rs) echo mistralrs ;;
    TEI) echo tei ;;
    mlx-lm) echo mlx ;;
    "OpenVINO Model Server") echo ovms ;;
    Lemonade) echo lemonade ;;
    *)
      echo "engine_pack_names: no pack is named for the engine '$1'" >&2
      return 1
      ;;
  esac
}

# How to build a pack again, for each text that asks for a build.
build_steps() {  # pack commit tag-suffix
  echo "Build steps: commit a new build number that the correction needs in engines/cells.yml of tobocop2/lilbee, as the header of that file says. Put a change that the build needs on the main branch of tobocop2/lilbee-engine-packs. Then run its build workflow (build-packs.yml) with the inputs engine \`$1\`, lilbee_ref \`$2\` (the commit whose pins this job read) and tag_suffix \`$3\`, a suffix that no release has. If the correction is a change in tobocop2/lilbee, give the commit that holds the correction and these pins instead."
}
