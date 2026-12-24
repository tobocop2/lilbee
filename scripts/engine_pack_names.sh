#!/usr/bin/env bash
# The name that the packs workflow gives each engine of a pack report. Source this file.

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
