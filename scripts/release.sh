#!/usr/bin/env bash
# Cut a release: bump the trailing counter (bNNN or rcN), commit, tag, and push
# from main. An argument names a release candidate to start instead.
#   release.sh                 0.6.90b693 -> 0.6.90b694, 0.6.900rc1 -> 0.6.900rc2
#   release.sh 0.6.900rc1      start a release candidate
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
cd "$(git rev-parse --show-toplevel)"

branch=$(git rev-parse --abbrev-ref HEAD)
[ "$branch" = "main" ] || { echo "release: must be on main (on $branch)" >&2; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "release: tracked changes present; commit or stash first" >&2; exit 1; }
git fetch -q origin main
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] \
  || { echo "release: main is not in sync with origin/main" >&2; exit 1; }

# X.Y.Z[bN|rcN] as a string that sorts in release order: beta, candidate, final.
release_key() {
  [[ "$1" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)((b|rc)([0-9]+))? ]] || return 1
  local phase=2
  case "${BASH_REMATCH[5]}" in b) phase=0 ;; rc) phase=1 ;; esac
  printf '%06d%06d%06d%d%06d' "$((10#${BASH_REMATCH[1]}))" "$((10#${BASH_REMATCH[2]}))" \
    "$((10#${BASH_REMATCH[3]}))" "${phase}" "$((10#${BASH_REMATCH[6]:-0}))"
}

cur=$(awk -F'"' '/^version *= */ { print $2; exit }' pyproject.toml)
target="${1:-}"
if [ -n "$target" ]; then
  [[ "$target" =~ ^[0-9]+\.[0-9]+\.[0-9]+rc[0-9]+$ ]] \
    || { echo "release: '$target' is not a release candidate version X.Y.ZrcN" >&2; exit 1; }
  if [[ "$(release_key "$target")" < "$(release_key "$cur")" ]]; then
    echo "release: ${target} is lower than the current version ${cur}" >&2
    exit 1
  fi
  next="$target"
else
  # The counter must END the version: 0.7.0rc1.post1 passes a "contains rcN" test
  # and then fails inside the arithmetic below.
  # 10# keeps a zero-padded counter out of bash's octal interpretation.
  case "$cur" in
    *.dev*)                    echo "release: '$cur' is a .dev version; name a release candidate, X.Y.ZrcN" >&2; exit 1 ;;
    *rc[0-9]|*rc[0-9][0-9]*)   next="${cur%rc*}rc$(( 10#${cur##*rc} + 1 ))" ;;
    *b[0-9]|*b[0-9][0-9]*)     next="${cur%b*}b$(( 10#${cur##*b} + 1 ))" ;;
    *) echo "release: version '$cur' does not end in a bNNN or rcN counter to bump" >&2; exit 1 ;;
  esac
fi
tag="v${next}"
# A tag that exists is a release that exists: stop before the commit.
published=$(git ls-remote --tags origin "refs/tags/${tag}")
if [ -n "$published" ]; then
  echo "release: ${tag} already exists on origin" >&2
  exit 1
fi
if git rev-parse -q --verify "refs/tags/${tag}" >/dev/null; then
  echo "release: ${tag} exists in this clone and not on origin; delete the local tag first" >&2
  exit 1
fi
# A promotion leaves main on the candidate, so a bump can name a released version.
if "${here}/release_channels.sh" is-candidate "$tag"; then
  final="${next%rc*}"
  released=$(git ls-remote --tags origin "refs/tags/v${final}")
  if [ -n "$released" ]; then
    echo "release: ${final} is released; start the next one with: make release VERSION=${final%.*}.$(( 10#${final##*.} + 1 ))rc1" >&2
    exit 1
  fi
fi
echo "release: $cur -> $next ($tag)"

# One helper stamps every file that carries the version: pyproject, uv.lock, the
# Claude plugin manifest, and the npm package (version, lilbee.release, lock file).
# It refuses a version with no npm mapping before it touches anything. A file that
# does not take the version restores the tree, so nothing half-stamped is committed.
if ! "${here}/release_version.sh" stamp . "$cur" "$next"; then
  git checkout -q -- .
  exit 1
fi

git diff --name-only -z | xargs -0 git add --
git commit -q -m "Release ${next}"
# Lightweight: tag.gpgsign would otherwise want a message and open an editor.
git tag --no-sign "$tag"
# One push: a rejected main (someone landed between the fetch above and here)
# must not leave the tag published against a commit that never reached main.
git push --atomic origin main "$tag"

echo "release: pushed ${tag}. The pipeline takes it from here: it builds, publishes"
if "${here}/release_channels.sh" is-candidate "$tag"; then
  echo "release: a GitHub pre-release and the lilbee-rc Scoop package only, and retries a leg that flakes."
else
  echo "release: every channel, retries a leg that flakes, and promotes the tag itself."
fi
echo "release: a red 'Watch ${tag}' run is the only thing that wants your attention."
