#!/usr/bin/env bats
# tools/wheel-build/prune_mirror.sh: the keep set of the engine mirror, against a
# stub asset list and a small git repository with a main branch and release
# tags. The stub gh records every delete call; no test touches a real release.

NOW=1800000000
DAY=86400

# The sha256 over the concatenated sha256 digests of the given files, as hashFiles does.
files_hash() {
  local f
  for f in "$@"; do openssl dgst -sha256 -binary < "${f}"; done | openssl dgst -sha256 -r | cut -d' ' -f1
}

# The Nuitka lock hash: the digest of the lock with lilbee's own version line removed.
lock_hash() {
  grep -v '^version = "own' "$1" | openssl dgst -sha256 -binary | openssl dgst -sha256 -r | cut -d' ' -f1
}

# Write a lock holding one dependency pin and lilbee's own version line.
write_lock() {  # <dir> <dep version> <own version>
  printf '[[package]]\nname = "dep"\nversion = "%s"\n\n[[package]]\nname = "lilbee"\nversion = "own%s"\n' "${2}" "${3}" > "${1}/uv.lock"
}

# Commit the current tree as <ref label>, one day after the previous commit.
commit_ref() {  # <label> [tag]
  COMMIT_N=$(( COMMIT_N + 1 ))
  local when="@$(( NOW - (100 - COMMIT_N) * DAY )) +0000"
  git -C "${WORK}" add -A
  GIT_AUTHOR_DATE="${when}" GIT_COMMITTER_DATE="${when}" git -C "${WORK}" commit -q -m "${1}"
  if [ -n "${2:-}" ]; then
    GIT_COMMITTER_DATE="${when}" git -C "${WORK}" tag -a -m "${2}" "${2}"
  fi
}

# Write the bundle-llama-server action a ref carries: its hashFiles list is the engine recipe.
write_action() {  # <recipe path>...
  local list="" f
  for f in "$@"; do list="${list}, '${f}'"; done
  mkdir -p "${WORK}/.github/actions/bundle-llama-server"
  printf "key: \${{ hashFiles('engine-versions.env'%s) }}\n" "${list}" \
    > "${WORK}/.github/actions/bundle-llama-server/action.yml"
}

# Add an asset row: id, name, age in days.
asset() {
  printf '%s\t%s\t1000\t2026-01-01T00:00:00Z\t%s\n' "${1}" "${2}" "$(( NOW - ${3} * DAY ))" >> "${ASSETS}"
}

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  WORK="${BATS_TEST_TMPDIR}/work"
  ASSETS="${BATS_TEST_TMPDIR}/assets.tsv"
  CALLS="${BATS_TEST_TMPDIR}/calls"
  COMMIT_N=0
  : > "${ASSETS}"
  : > "${CALLS}"
  mkdir -p "${BATS_TEST_TMPDIR}/bin" "${WORK}/tools/wheel-build" "${WORK}/scripts" "${WORK}/.github/actions/nuitka-object-cache"
  git init -q -b main "${WORK}"
  git -C "${WORK}" config user.name test
  git -C "${WORK}" config user.email test@example.com

  cp "${REPO_ROOT}/scripts/strip_own_version.sh" "${WORK}/scripts/"
  # The object-cache bucket default that a ref's own action file carries.
  printf 'inputs:\n  refresh-days:\n    required: false\n    default: "30"\n' \
    > "${WORK}/.github/actions/nuitka-object-cache/action.yml"

  # Three release tags, oldest first, each with its own recipe and lock. The two
  # oldest predate the age bucket, so their ci_mirror.sh does not name it.
  for tag in v0.9 v1.0 v1.1; do
    echo "recipe ${tag}" > "${WORK}/engine-versions.env"
    echo "script ${tag}" > "${WORK}/tools/wheel-build/build_llama_server.sh"
    printf '#!/bin/sh\n# no age bucket\n' > "${WORK}/tools/wheel-build/ci_mirror.sh"
    write_action tools/wheel-build/build_llama_server.sh
    write_lock "${WORK}" "${tag}" "${tag}"
    commit_ref "release ${tag}" "${tag}"
  done
  echo "recipe main" > "${WORK}/engine-versions.env"
  echo "script main" > "${WORK}/tools/wheel-build/build_llama_server.sh"
  # Main hashes a third recipe file that the tags do not have.
  echo "cmake main" > "${WORK}/tools/wheel-build/cmake_args.sh"
  write_action tools/wheel-build/build_llama_server.sh tools/wheel-build/cmake_args.sh
  cp "${REPO_ROOT}/tools/wheel-build/ci_mirror.sh" "${WORK}/tools/wheel-build/ci_mirror.sh"
  write_lock "${WORK}" main main
  commit_ref "main"
  cp "${REPO_ROOT}/tools/wheel-build/prune_mirror.sh" "${WORK}/tools/wheel-build/prune_mirror.sh"

  # The recipe hashes each ref computes, read here from the blobs at that ref.
  HASH_MAIN="$(files_hash "${WORK}/engine-versions.env" "${WORK}/tools/wheel-build/build_llama_server.sh" "${WORK}/tools/wheel-build/cmake_args.sh")"
  LOCK_MAIN="$(lock_hash "${WORK}/uv.lock")"
  show_ref() {  # <ref> <path> <dest>
    git -C "${WORK}" show "${1}:${2}" > "${3}"
  }
  for tag in v0.9 v1.0 v1.1; do
    show_ref "${tag}" engine-versions.env "${BATS_TEST_TMPDIR}/ev-${tag}"
    show_ref "${tag}" tools/wheel-build/build_llama_server.sh "${BATS_TEST_TMPDIR}/bl-${tag}"
    show_ref "${tag}" uv.lock "${BATS_TEST_TMPDIR}/lock-${tag}"
  done
  HASH_V11="$(files_hash "${BATS_TEST_TMPDIR}/ev-v1.1" "${BATS_TEST_TMPDIR}/bl-v1.1")"
  HASH_V10="$(files_hash "${BATS_TEST_TMPDIR}/ev-v1.0" "${BATS_TEST_TMPDIR}/bl-v1.0")"
  HASH_V09="$(files_hash "${BATS_TEST_TMPDIR}/ev-v0.9" "${BATS_TEST_TMPDIR}/bl-v0.9")"
  LOCK_V10="$(lock_hash "${BATS_TEST_TMPDIR}/lock-v1.0")"
  LOCK_V09="$(lock_hash "${BATS_TEST_TMPDIR}/lock-v0.9")"
  BUCKET=$(( NOW / (30 * DAY) ))
  OTHER="$(printf 'x%.0s' $(seq 1 10) | openssl dgst -sha256 -r | cut -d' ' -f1)"

  # A gh that serves the release id and the asset list, and records deletes.
  cat > "${BATS_TEST_TMPDIR}/bin/gh" <<'STUB'
#!/usr/bin/env bash
[ "$1" = "api" ] || { echo "stub gh: unexpected call: $*" >&2; exit 1; }
shift
case "$*" in
  "-X DELETE repos/o/r/releases/assets/"*) echo "delete ${3##*/}" >> "${CALLS}" ;;
  "repos/o/r/releases/tags/engine-binaries --jq .id") echo 7 ;;
  "--paginate repos/o/r/releases/7/assets?per_page=100 --jq "*) cat "${ASSETS}" ;;
  *) echo "stub gh: unexpected api call: $*" >&2; exit 1 ;;
esac
STUB
  chmod +x "${BATS_TEST_TMPDIR}/bin/gh"
  export PATH="${BATS_TEST_TMPDIR}/bin:${PATH}"
  export GITHUB_REPOSITORY=o/r CALLS ASSETS
}

prune() {
  (cd "${WORK}" && bash tools/wheel-build/prune_mirror.sh --now "${NOW}" "$@")
}

verdict_of() {  # <asset name>
  printf '%s\n' "${output}" | awk -F'\t' -v n="${1}" '$4 == n { print $1 }'
}

@test "the keep set follows main, the last two tags, the age bucket and the grace window" {
  asset 1 "engine-linux-cpu-tk-llcpb1-${HASH_MAIN}.tar.gz" 60
  asset 2 "engine-linux-cpu-tk-llcpb1-${HASH_V11}.tar.gz" 60
  asset 3 "engine-linux-cpu-tk-llcpb1-${HASH_V10}.tar.gz" 60
  asset 4 "engine-linux-cpu-tk-llcpb1-${HASH_V09}.tar.gz" 60
  asset 5 "engine-linux-cpu-tk-llcpb1-${OTHER}.tar.gz" 3
  asset 6 "nuitka-objects-linux-app-${LOCK_V10}.tar.gz" 60
  asset 7 "nuitka-objects-linux-app-${LOCK_V09}.tar.gz" 60
  asset 8 "nuitka-objects-linux-app-${LOCK_MAIN}.tar.gz" 60
  asset 9 "nuitka-objects-linux-app-${LOCK_MAIN}.b${BUCKET}.tar.gz" 60
  asset 10 "nuitka-objects-linux-app-${LOCK_MAIN}.b$((BUCKET - 1)).tar.gz" 60
  asset 11 "nuitka-objects-linux-app-${LOCK_MAIN}.b$((BUCKET - 2)).tar.gz" 60
  asset 12 "notes.txt" 60

  run prune
  [ "${status}" -eq 0 ]
  [ "$(verdict_of "engine-linux-cpu-tk-llcpb1-${HASH_MAIN}.tar.gz")" = KEEP ]
  [ "$(verdict_of "engine-linux-cpu-tk-llcpb1-${HASH_V11}.tar.gz")" = KEEP ]
  [ "$(verdict_of "engine-linux-cpu-tk-llcpb1-${HASH_V10}.tar.gz")" = KEEP ]
  [ "$(verdict_of "engine-linux-cpu-tk-llcpb1-${HASH_V09}.tar.gz")" = PRUNE ]
  [ "$(verdict_of "engine-linux-cpu-tk-llcpb1-${OTHER}.tar.gz")" = KEEP ]
  [ "$(verdict_of "nuitka-objects-linux-app-${LOCK_V10}.tar.gz")" = KEEP ]
  [ "$(verdict_of "nuitka-objects-linux-app-${LOCK_V09}.tar.gz")" = PRUNE ]
  [ "$(verdict_of "nuitka-objects-linux-app-${LOCK_MAIN}.tar.gz")" = PRUNE ]
  [ "$(verdict_of "nuitka-objects-linux-app-${LOCK_MAIN}.b${BUCKET}.tar.gz")" = KEEP ]
  [ "$(verdict_of "nuitka-objects-linux-app-${LOCK_MAIN}.b$((BUCKET - 1)).tar.gz")" = KEEP ]
  [ "$(verdict_of "nuitka-objects-linux-app-${LOCK_MAIN}.b$((BUCKET - 2)).tar.gz")" = PRUNE ]
  [ "$(verdict_of "notes.txt")" = KEEP ]
  [[ "${output}" == *"# KEEP assets=8"* ]]
  [[ "${output}" == *"# PRUNE assets=4 bytes=4000"* ]]
}

@test "an asset younger than the grace window is pruned once the window is zero" {
  asset 1 "engine-linux-cpu-tk-llcpb1-${OTHER}.tar.gz" 3
  run prune --grace-days 0
  [ "${status}" -eq 0 ]
  [ "$(verdict_of "engine-linux-cpu-tk-llcpb1-${OTHER}.tar.gz")" = PRUNE ]
}

@test "--tags 1 stops keeping the second newest tag" {
  asset 1 "engine-linux-cpu-tk-llcpb1-${HASH_V11}.tar.gz" 60
  asset 2 "engine-linux-cpu-tk-llcpb1-${HASH_V10}.tar.gz" 60
  run prune --tags 1
  [ "${status}" -eq 0 ]
  [ "$(verdict_of "engine-linux-cpu-tk-llcpb1-${HASH_V11}.tar.gz")" = KEEP ]
  [ "$(verdict_of "engine-linux-cpu-tk-llcpb1-${HASH_V10}.tar.gz")" = PRUNE ]
}

@test "the default run deletes nothing" {
  asset 1 "engine-linux-cpu-tk-llcpb1-${HASH_V09}.tar.gz" 60
  run prune
  [ "${status}" -eq 0 ]
  [ "$(verdict_of "engine-linux-cpu-tk-llcpb1-${HASH_V09}.tar.gz")" = PRUNE ]
  [[ "${output}" == *"nothing deleted"* ]]
  [ ! -s "${CALLS}" ]
}

@test "--delete removes the pruned assets and no others" {
  asset 11 "engine-linux-cpu-tk-llcpb1-${HASH_MAIN}.tar.gz" 60
  asset 12 "engine-linux-cpu-tk-llcpb1-${HASH_V09}.tar.gz" 60
  asset 13 "engine-linux-cpu-tk-llcpb1-${OTHER}.tar.gz" 60
  run prune --delete
  [ "${status}" -eq 0 ]
  [ "$(cat "${CALLS}")" = "$(printf 'delete 12\ndelete 13')" ]
}

@test "the workflow step runs the prune without --delete, on any line of its run block" {
  run yq -r '.jobs["prune-list"].steps[] | select((.run // "") | contains("prune_mirror.sh")) | .run' \
    "${REPO_ROOT}/.github/workflows/warm-engine-cache.yml"
  [ "${status}" -eq 0 ]
  [[ "${output}" == *"prune_mirror.sh"* ]]
  [[ "${output}" != *"--delete"* ]]
}

@test "the keep set holds two buckets at the exact start of an age bucket" {
  asset 1 "nuitka-objects-linux-app-${LOCK_MAIN}.b${BUCKET}.tar.gz" 60
  asset 2 "nuitka-objects-linux-app-${LOCK_MAIN}.b$((BUCKET - 1)).tar.gz" 60
  asset 3 "nuitka-objects-linux-app-${LOCK_MAIN}.b$((BUCKET - 2)).tar.gz" 60
  run prune --now "$(( BUCKET * 30 * DAY ))"
  [ "${status}" -eq 0 ]
  [ "$(verdict_of "nuitka-objects-linux-app-${LOCK_MAIN}.b${BUCKET}.tar.gz")" = KEEP ]
  [ "$(verdict_of "nuitka-objects-linux-app-${LOCK_MAIN}.b$((BUCKET - 1)).tar.gz")" = KEEP ]
  [ "$(verdict_of "nuitka-objects-linux-app-${LOCK_MAIN}.b$((BUCKET - 2)).tar.gz")" = PRUNE ]
}

@test "a ref whose action lists no engine recipe is an error, not an empty recipe" {
  git -C "${WORK}" rm -q .github/actions/bundle-llama-server/action.yml
  git -C "${WORK}" commit -q -m "drop the action"
  asset 1 "engine-linux-cpu-tk-llcpb1-${OTHER}.tar.gz" 60
  run prune --delete
  [ "${status}" -eq 1 ]
  [[ "${output}" == *"No engine recipe list"* ]]
  [ ! -s "${CALLS}" ]
}

@test "an empty asset list is an error, not an empty prune" {
  run prune --delete
  [ "${status}" -eq 1 ]
  [[ "${output}" == *"lists no assets"* ]]
  [ ! -s "${CALLS}" ]
}

@test "a clone with fewer release tags than asked for is an error, not a smaller keep set" {
  asset 1 "engine-linux-cpu-tk-llcpb1-${OTHER}.tar.gz" 60
  run prune --delete --tags 4
  [ "${status}" -eq 1 ]
  [[ "${output}" == *"fetch the tags"* ]]
  [ ! -s "${CALLS}" ]
}

@test "a number option that is not a whole number exits 2" {
  run prune --tags many
  [ "${status}" -eq 2 ]
  [[ "${output}" == *"whole number"* ]]
}

@test "an unknown argument exits 2" {
  run prune --purge
  [ "${status}" -eq 2 ]
  [[ "${output}" == *"unknown argument"* ]]
}
