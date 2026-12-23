#!/usr/bin/env bash
# Print the release build-matrix assets, one name per line.
#
#   bash scripts/release_required_assets.sh            # the required ones
#   bash scripts/release_required_assets.sh --soft     # the droppable ones
#   bash scripts/release_required_assets.sh --engine-wheels   # flavor and platform
#
# A cell carrying `soft: true` is droppable and every other cell is required.
# `soft` is declared once, in .github/release-cells.yml, and read once, here,
# so an asset cannot be droppable for one gate and required by another.
#
# The file argument is either a list of cells (the default) or a workflow whose
# `build` job carries them as a matrix.
#
# Two rules divide the callers:
#   - a gate that decides whether the RELEASE is complete requires only the
#     required set, so a droppable cell can never block a tag;
#   - a publisher that SHIPS an asset requires that asset whatever this says,
#     because it cannot publish without it, and its failure reaches only the
#     channel that ships it.

set -euo pipefail

# --engine-wheels [workflow]: print `backend<TAB>wheel-plat` for each cell of the
# engine wheel matrix. Every cell is required: the wheel indexes need each one.
if [ "${1:-}" = "--engine-wheels" ]; then
  matrix="${2:-.github/workflows/build-multigpu.yml}"
  cells=$(yq -r '(.jobs["build-multigpu"].strategy.matrix.include // [])[]
                 | [.backend // "", .["wheel-plat"] // ""] | @tsv' "${matrix}")
  if [ -z "${cells}" ]; then
    echo "release_required_assets: read no engine wheel cell out of ${matrix}." >&2
    exit 1
  fi
  if ! awk -F'\t' 'NF != 2 || $1 == "" || $2 == "" { exit 1 }' <<< "${cells}"; then
    echo "release_required_assets: a cell in ${matrix} lacks a backend or a wheel-plat." >&2
    exit 1
  fi
  printf '%s\n' "${cells}"
  exit 0
fi

want_soft=false
if [ "${1:-}" = "--soft" ]; then
  want_soft=true
  shift
fi
workflow="${1:-.github/release-cells.yml}"

# yq reads the cells as YAML, so a re-indented or reordered cell still counts.
# It ships with the ubuntu-latest runner image the release jobs run on. Its
# `type` names a list "array" or "!!seq" depending on the yq flavor.
case "$(yq -r 'type' "${workflow}")" in
  array | '!!seq') path='.[]' ;;
  *) path='(.jobs.build.strategy.matrix.include // [])[]' ;;
esac

cells=$(yq -r "${path} | [(.soft == true), .asset_name] | @tsv" "${workflow}")

if [ -z "${cells}" ]; then
  echo "release_required_assets: read no build cell out of ${workflow}." >&2
  echo "release_required_assets: the matrix shape changed; update this derivation." >&2
  exit 1
fi

selected=$(awk -F'\t' -v want="${want_soft}" '$1 == want { print $2 }' <<< "${cells}")

# A matrix with nothing droppable is a legitimate state, and the direction this
# repository moves in, so --soft returns nothing and succeeds. A matrix with
# nothing required is not: it would mean the release ships no binary at all.
if [ -z "${selected}" ]; then
  if [ "${want_soft}" = true ]; then
    exit 0
  fi
  echo "release_required_assets: every cell in ${workflow} is droppable." >&2
  echo "release_required_assets: the matrix shape changed; update this derivation." >&2
  exit 1
fi

printf '%s\n' "${selected}"
