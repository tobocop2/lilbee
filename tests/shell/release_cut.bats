#!/usr/bin/env bats
# scripts/release.sh and scripts/promote_release.sh against a throwaway repo and
# a bare origin. Real git, not the stub: the assertion is the tag object type.

bats_require_minimum_version 1.5.0

setup() {
  load helpers
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  FIXTURE="${BATS_TEST_TMPDIR}/fx"
  ORIGIN="${FIXTURE}/origin.git"
  WORK="${FIXTURE}/work"
  mkdir -p "${FIXTURE}/bin"
  # Only the throwaway repo's own config may decide the tag's shape.
  export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null
  export EDITOR_LOG="${FIXTURE}/editor.log"
  : > "${EDITOR_LOG}"
  cat > "${FIXTURE}/bin/editor" <<'EDITOR'
#!/usr/bin/env bash
echo "opened ${1:-}" >> "${EDITOR_LOG}"
exit 1
EDITOR
  chmod +x "${FIXTURE}/bin/editor"
  export GIT_EDITOR="${FIXTURE}/bin/editor"
}

npm_files() {  # an npm package whose version is stale, as a hand-bumped one is
  printf '{\n  "name": "lilbee",\n  "version": "9.9.9",\n  "lilbee": {\n    "repo": "o/r",\n    "release": "v0.0.1",\n    "glibcFloor": "2.34"\n  }\n}\n' \
    > "${WORK}/packages/lilbee/package.json"
  printf '{\n  "name": "lilbee",\n  "version": "9.9.9",\n  "lockfileVersion": 3,\n  "packages": {\n    "": {\n      "name": "lilbee",\n      "version": "9.9.9",\n      "license": "MIT"\n    },\n    "node_modules/undici": {\n      "version": "9.9.9"\n    }\n  }\n}\n' \
    > "${WORK}/packages/lilbee/package-lock.json"
}

make_repo() {  # tag.gpgsign value, then the seed version (default 1.2.3b7)
  local seed="${2:-1.2.3b7}"
  git init -q --bare "${ORIGIN}"
  git init -q -b main "${WORK}"
  git -C "${WORK}" config user.name "Release Test"
  git -C "${WORK}" config user.email "release@example.com"
  git -C "${WORK}" config commit.gpgsign false
  git -C "${WORK}" config tag.gpgsign "$1"
  printf 'version = "%s"\n' "${seed}" > "${WORK}/pyproject.toml"
  printf 'version = "%s"\n' "${seed}" > "${WORK}/uv.lock"
  mkdir -p "${WORK}/plugins/lilbee/.claude-plugin"
  printf '{\n  "name": "lilbee",\n  "version": "%s",\n  "license": "MIT"\n}\n' "${seed}" > "${WORK}/plugins/lilbee/.claude-plugin/plugin.json"
  mkdir -p "${WORK}/packages/lilbee"
  npm_files "${seed}"
  printf '{\n  "version": "9.9.9",\n  "packages": [\n    {\n      "registryType": "npm",\n      "version": "9.9.9"\n    }\n  ]\n}\n' > "${WORK}/server.json"
  git -C "${WORK}" add pyproject.toml uv.lock plugins/lilbee/.claude-plugin/plugin.json packages/lilbee/package.json packages/lilbee/package-lock.json server.json
  git -C "${WORK}" commit -q -m "Initial"
  git -C "${WORK}" remote add origin "${ORIGIN}"
  git -C "${WORK}" push -q -u origin main
}

seed_source_tag() {  # the tag promote_release.sh re-releases from
  git -C "${WORK}" -c tag.gpgsign=false tag v1.2.3b7
  git -C "${WORK}" push -q origin v1.2.3b7
}

cut() {  # [version]
  cd "${WORK}" && bash "${REPO_ROOT}/scripts/release.sh" "$@"
}

promote() {
  cd "${WORK}" && bash "${REPO_ROOT}/scripts/promote_release.sh" v1.2.3b7 1.2.3b8
}

@test "cutting a release under tag.gpgsign needs no editor" {
  make_repo true
  run cut
  [ "$status" -eq 0 ]
  [ ! -s "${EDITOR_LOG}" ]
  [ "$(git -C "${WORK}" tag -l)" = "v1.2.3b8" ]
  [ "$(git -C "${WORK}" cat-file -t v1.2.3b8)" = "commit" ]
  [ "$(git -C "${ORIGIN}" cat-file -t v1.2.3b8)" = "commit" ]
}

@test "cutting a release without tag signing behaves the same" {
  make_repo false
  run cut
  [ "$status" -eq 0 ]
  [ ! -s "${EDITOR_LOG}" ]
  [ "$(git -C "${WORK}" tag -l)" = "v1.2.3b8" ]
  [ "$(git -C "${WORK}" cat-file -t v1.2.3b8)" = "commit" ]
  [ "$(git -C "${ORIGIN}" cat-file -t v1.2.3b8)" = "commit" ]
}

@test "promoting a tag under tag.gpgsign needs no editor" {
  make_repo true
  seed_source_tag
  run promote
  [ "$status" -eq 0 ]
  [ ! -s "${EDITOR_LOG}" ]
  [ "$(git -C "${ORIGIN}" tag -l v1.2.3b8)" = "v1.2.3b8" ]
  [ "$(git -C "${ORIGIN}" cat-file -t v1.2.3b8)" = "commit" ]
}

@test "promoting a tag without tag signing behaves the same" {
  make_repo false
  seed_source_tag
  run promote
  [ "$status" -eq 0 ]
  [ ! -s "${EDITOR_LOG}" ]
  [ "$(git -C "${ORIGIN}" tag -l v1.2.3b8)" = "v1.2.3b8" ]
  [ "$(git -C "${ORIGIN}" cat-file -t v1.2.3b8)" = "commit" ]
}

@test "cutting a release moves the plugin version with the lilbee version" {
  make_repo false
  run cut
  [ "$status" -eq 0 ]
  grep -q '"version": "1.2.3b8"' "${WORK}/plugins/lilbee/.claude-plugin/plugin.json"
  [ -z "$(git -C "${WORK}" status --porcelain)" ]
  run git -C "${WORK}" show --stat --format= HEAD
  [[ "$output" == *"plugins/lilbee/.claude-plugin/plugin.json"* ]]
}

@test "a release stops when the plugin version does not follow the lilbee version" {
  make_repo false
  printf '{\n  "version": "9.9.9"\n}\n' > "${WORK}/plugins/lilbee/.claude-plugin/plugin.json"
  git -C "${WORK}" commit -q -a -m "Drift"
  git -C "${WORK}" push -q origin main
  run cut
  [ "$status" -eq 1 ]
  [[ "$output" == *"plugin.json did not take version 1.2.3b8"* ]]
  [ -z "$(git -C "${WORK}" status --porcelain)" ]
  [ -z "$(git -C "${WORK}" tag -l)" ]
}

detect() {  # tag: run detect_promotion.sh at the checked-out release commit
  cd "${WORK}" && bash "${REPO_ROOT}/scripts/detect_promotion.sh" "$1"
}

@test "a named release candidate starts from a beta and the next cut bumps it" {
  make_repo false 1.2.3b7
  run cut 1.2.30rc1
  [ "$status" -eq 0 ]
  [[ "$output" == *"release: a GitHub pre-release and the lilbee-rc Scoop package only"* ]]
  [ "$(git -C "${ORIGIN}" tag -l)" = "v1.2.30rc1" ]
  grep -qx 'version = "1.2.30rc1"' "${WORK}/pyproject.toml"
  [ "$(jq -r '.version' "${WORK}/packages/lilbee/package.json")" = "1.2.30-rc.1" ]
  [ "$(jq -r '.lilbee.release' "${WORK}/packages/lilbee/package.json")" = "v1.2.30rc1" ]
  [ "$(jq -r '.packages[0].version' "${WORK}/server.json")" = "1.2.30-rc.1" ]
  run cut
  [ "$status" -eq 0 ]
  [ "$(git -C "${ORIGIN}" tag -l v1.2.30rc2)" = "v1.2.30rc2" ]
  grep -qx 'version = "1.2.30rc2"' "${WORK}/pyproject.toml"
}

@test "a two digit release candidate bumps by value" {
  make_repo false 1.2.3rc9
  run cut
  [ "$status" -eq 0 ]
  run cut
  [ "$status" -eq 0 ]
  [ "$(git -C "${ORIGIN}" tag -l v1.2.3rc11)" = "v1.2.3rc11" ]
}

@test "an explicit version that is not a release candidate changes nothing" {
  make_repo false
  for version in 1.2.3b9 1.2.4 1.2.3b7.dev1 v1.2.4rc1 1.2.4rc1.post1; do
    run cut "${version}"
    [ "$status" -eq 1 ]
    [[ "$output" == *"'${version}' is not a release candidate version"* ]]
  done
  [ -z "$(git -C "${WORK}" tag -l)" ]
  [ "$(git -C "${WORK}" rev-list --count HEAD)" = 1 ]
}

@test "a release whose tag already exists stops before it commits" {
  make_repo false
  git -C "${WORK}" -c tag.gpgsign=false tag v1.2.3b8
  git -C "${WORK}" push -q origin v1.2.3b8
  run cut
  [ "$status" -eq 1 ]
  [[ "$output" == *"v1.2.3b8 already exists on origin"* ]]
  [ "$(git -C "${WORK}" rev-list --count HEAD)" = 1 ]
  [ -z "$(git -C "${WORK}" status --porcelain)" ]
}

@test "no cut creates a new dev version" {
  make_repo false 1.2.3b7.dev4
  run cut
  [ "$status" -eq 1 ]
  [[ "$output" == *"is a .dev version"* ]]
  [ -z "$(git -C "${WORK}" tag -l)" ]
}

@test "a release candidate promotes to its final version" {
  make_repo false 1.2.3rc2
  git -C "${WORK}" -c tag.gpgsign=false tag v1.2.3rc2
  git -C "${WORK}" push -q origin v1.2.3rc2
  cd "${WORK}"
  run bash "${REPO_ROOT}/scripts/promote_release.sh" v1.2.3rc2 1.2.3
  [ "$status" -eq 0 ]
  git -C "${WORK}" fetch -q origin tag v1.2.3
  [ "$(git -C "${WORK}" show v1.2.3:packages/lilbee/package.json | jq -r .version)" = "1.2.3" ]
  git -C "${WORK}" checkout -q --detach v1.2.3
  run detect v1.2.3
  [ "$status" -eq 0 ]
  [[ "$output" == *"promoted_from=v1.2.3rc2" ]]
}

@test "two releases in a row are not a promotion" {
  make_repo false
  run cut
  [ "$status" -eq 0 ]
  run cut
  [ "$status" -eq 0 ]
  [ "$(git -C "${WORK}" rev-parse HEAD^)" = "$(git -C "${WORK}" rev-parse v1.2.3b8^{commit})" ]
  run detect v1.2.3b9
  [ "$status" -eq 0 ]
  [ "$output" = "promoted_from=" ]
}

@test "a promoted tag is detected as a promotion of its source tag" {
  make_repo false
  seed_source_tag
  run promote
  [ "$status" -eq 0 ]
  git -C "${WORK}" fetch -q origin tag v1.2.3b8
  git -C "${WORK}" checkout -q --detach v1.2.3b8
  run detect v1.2.3b8
  [ "$status" -eq 0 ]
  [[ "$output" == *"promoted_from=v1.2.3b7" ]]
}

@test "a promotion moves the plugin manifest to the new version" {
  make_repo false
  seed_source_tag
  run promote
  [ "$status" -eq 0 ]
  git -C "${WORK}" fetch -q origin tag v1.2.3b8
  [ "$(git -C "${WORK}" show v1.2.3b8:pyproject.toml)" = 'version = "1.2.3b8"' ]
  git -C "${WORK}" show v1.2.3b8:plugins/lilbee/.claude-plugin/plugin.json | grep -q '"version": "1.2.3b8"'
}

@test "promoting a dev tag to its beta gives the plugin the beta version" {
  make_repo false 1.2.3b7.dev4
  git -C "${WORK}" -c tag.gpgsign=false tag v1.2.3b7.dev4
  git -C "${WORK}" push -q origin v1.2.3b7.dev4
  cd "${WORK}"
  run bash "${REPO_ROOT}/scripts/promote_release.sh" v1.2.3b7.dev4 1.2.3b7
  [ "$status" -eq 0 ]
  git -C "${WORK}" fetch -q origin tag v1.2.3b7
  git -C "${WORK}" show v1.2.3b7:plugins/lilbee/.claude-plugin/plugin.json | grep -q '"version": "1.2.3b7"'
}

@test "a promotion of a tag from before the plugin and npm package existed changes only the Python version files" {
  make_repo false
  git -C "${WORK}" rm -q -r plugins packages server.json
  git -C "${WORK}" commit -q -m "No plugin"
  git -C "${WORK}" push -q origin main
  seed_source_tag
  run promote
  [ "$status" -eq 0 ]
  git -C "${WORK}" fetch -q origin tag v1.2.3b8
  [ "$(git -C "${WORK}" diff --name-only v1.2.3b7 v1.2.3b8 | tr '\n' ' ')" = "pyproject.toml uv.lock " ]
}

@test "cutting a release stamps the npm version, the release tag and the lock file" {
  make_repo false 1.2.3b999
  run cut
  [ "$status" -eq 0 ]
  grep -q '^  "version": "1.2.3-beta.1000",$' "${WORK}/packages/lilbee/package.json"
  grep -q '^    "release": "v1.2.3b1000",$' "${WORK}/packages/lilbee/package.json"
  [ "$(head -5 "${WORK}/packages/lilbee/package-lock.json" | grep -c '"version": "1.2.3-beta.1000"')" = 1 ]
  grep -c '"version": "1.2.3-beta.1000"' "${WORK}/packages/lilbee/package-lock.json" | grep -q '^2$'
  grep -q '"version": "9.9.9"' "${WORK}/packages/lilbee/package-lock.json"
  [ -z "$(git -C "${WORK}" status --porcelain)" ]
  run git -C "${WORK}" show --stat --format= HEAD
  [[ "$output" == *"packages/lilbee/package.json"* ]]
  [[ "$output" == *"packages/lilbee/package-lock.json"* ]]
  [[ "$output" == *"plugins/lilbee/.claude-plugin/plugin.json"* ]]
}

@test "cutting a release stamps both version fields of the registry listing" {
  make_repo false 1.2.3b999
  run cut
  [ "$status" -eq 0 ]
  [ "$(jq -r '.version' "${WORK}/server.json")" = "1.2.3-beta.1000" ]
  [ "$(jq -r '.packages[0].version' "${WORK}/server.json")" = "1.2.3-beta.1000" ]
  [ "$(jq -r '.packages[0].registryType' "${WORK}/server.json")" = "npm" ]
  run git -C "${WORK}" show --stat --format= HEAD
  [[ "$output" == *"server.json"* ]]
}

@test "a promotion moves the registry listing to the new version" {
  make_repo false
  seed_source_tag
  run promote
  [ "$status" -eq 0 ]
  git -C "${WORK}" fetch -q origin tag v1.2.3b8
  [ "$(git -C "${WORK}" show v1.2.3b8:server.json | jq -r '[.version, .packages[].version] | unique | join(",")')" = "1.2.3-beta.8" ]
}

@test "a release stops, with nothing changed, when the registry listing does not take the version" {
  make_repo false
  printf '{ not json\n' > "${WORK}/server.json"
  git -C "${WORK}" commit -q -a -m "Drift"
  git -C "${WORK}" push -q origin main
  run cut
  [ "$status" -eq 1 ]
  [[ "$output" == *"server.json did not take version 1.2.3-beta.8"* ]]
  [ -z "$(git -C "${WORK}" status --porcelain)" ]
  [ -z "$(git -C "${WORK}" tag -l)" ]
}

@test "a release stops, with nothing changed, when the npm package does not take the version" {
  make_repo false
  printf '{ not json\n' > "${WORK}/packages/lilbee/package.json"
  git -C "${WORK}" commit -q -a -m "Drift"
  git -C "${WORK}" push -q origin main
  run cut
  [ "$status" -eq 1 ]
  [[ "$output" == *"package.json did not take version 1.2.3-beta.8"* ]]
  [ -z "$(git -C "${WORK}" status --porcelain)" ]
  [ -z "$(git -C "${WORK}" tag -l)" ]
}

@test "a promotion moves the npm package to the new version and is still detected" {
  make_repo false
  seed_source_tag
  run promote
  [ "$status" -eq 0 ]
  git -C "${WORK}" fetch -q origin tag v1.2.3b8
  git -C "${WORK}" show v1.2.3b8:packages/lilbee/package.json | grep -q '^  "version": "1.2.3-beta.8",$'
  git -C "${WORK}" show v1.2.3b8:packages/lilbee/package.json | grep -q '^    "release": "v1.2.3b8",$'
  git -C "${WORK}" checkout -q --detach v1.2.3b8
  run detect v1.2.3b8
  [ "$status" -eq 0 ]
  [[ "$output" == *"promoted_from=v1.2.3b7" ]]
}

@test "a promotion to a version with no npm mapping stops before it commits" {
  make_repo false
  seed_source_tag
  cd "${WORK}"
  run bash "${REPO_ROOT}/scripts/promote_release.sh" v1.2.3b7 1.2.3b8.dev1
  [ "$status" -ne 0 ]
  [[ "$output" == *"'1.2.3b8.dev1' has no npm version"* ]]
  [ -z "$(git -C "${ORIGIN}" tag -l v1.2.3b8.dev1)" ]
}

check_publish() {  # tag, package version, package lilbee.release, listing version, listing package version, mcpName, listing name
  mkdir -p "${FIXTURE}/pkg/packages/lilbee"
  printf '{"version": "%s", "mcpName": "%s", "lilbee": {"release": "%s"}}\n' "$2" "${6-io.example/lilbee}" "$3" \
    > "${FIXTURE}/pkg/packages/lilbee/package.json"
  printf '{"name": "%s", "version": "%s", "packages": [{"version": "%s"}]}\n' "${7-io.example/lilbee}" "${4:-$2}" "${5:-${4:-$2}}" \
    > "${FIXTURE}/pkg/server.json"
  cd "${FIXTURE}/pkg" && bash "${REPO_ROOT}/scripts/release_version.sh" check "$1"
}

@test "the publish check accepts the package the tag maps to" {
  run check_publish v1.2.3b1000 1.2.3-beta.1000 v1.2.3b1000
  [ "$status" -eq 0 ]
}

@test "the publish check refuses a package that is not the tag's release" {
  run check_publish v1.2.3b1000 1.2.3-beta.691 v1.2.3b1000
  [ "$status" -eq 1 ]
  [[ "$output" == *"needs version 1.2.3-beta.1000"* ]]
  run check_publish v1.2.3b1000 1.2.3-beta.1000 v1.2.3b691
  [ "$status" -eq 1 ]
  [[ "$output" == *"needs version 1.2.3-beta.1000"* ]]
}

@test "the publish check refuses a registry listing that is not the tag's version" {
  run check_publish v1.2.3b1000 1.2.3-beta.1000 v1.2.3b1000 1.2.3-beta.691
  [ "$status" -eq 1 ]
  [[ "$output" == *"server.json does not carry version 1.2.3-beta.1000"* ]]
  run check_publish v1.2.3b1000 1.2.3-beta.1000 v1.2.3b1000 1.2.3-beta.1000 1.2.3-beta.691
  [ "$status" -eq 1 ]
  [[ "$output" == *"server.json does not carry version 1.2.3-beta.1000"* ]]
}

@test "the publish check refuses a registry name that is not the package mcpName" {
  run check_publish v1.2.3b1000 1.2.3-beta.1000 v1.2.3b1000 "" "" io.example/lilbee io.example/other
  [ "$status" -eq 1 ]
  [[ "$output" == *"mcpName 'io.example/lilbee' must equal the name in server.json"* ]]
}

@test "the publish check refuses a package with no mcpName" {
  run check_publish v1.2.3b1000 1.2.3-beta.1000 v1.2.3b1000 "" "" "" io.example/lilbee
  [ "$status" -eq 1 ]
  [[ "$output" == *"must equal the name in server.json"* ]]
}

# A git that refuses `worktree remove`, so the cleanup of the promote script falls back to rm.
stub_git_without_worktree_remove() {
  STUB_REAL_GIT="$(command -v git)"
  export STUB_REAL_GIT
  mkdir -p "${FIXTURE}/nowt"
  cat > "${FIXTURE}/nowt/git" <<'STUB'
#!/bin/sh
if [ "$1" = worktree ] && [ "$2" = remove ]; then exit 1; fi
exec "${STUB_REAL_GIT}" "$@"
STUB
  chmod +x "${FIXTURE}/nowt/git"
}

@test "a promote work folder that cannot be removed keeps the exit code of a pass" {
  make_repo false
  seed_source_tag
  stub_git_without_worktree_remove
  stub_failing_rm "${FIXTURE}/failrm"
  PATH="${FIXTURE}/nowt:${FIXTURE}/failrm:${PATH}" run --separate-stderr promote
  [ "$status" -eq 0 ]
  [ "$(git -C "${ORIGIN}" cat-file -t v1.2.3b8)" = "commit" ]
  [[ "$stderr" == *"could not remove"* ]]
}

@test "a promote work folder that cannot be removed keeps the exit code of a refused promotion" {
  make_repo false
  seed_source_tag
  stub_git_without_worktree_remove
  stub_failing_rm "${FIXTURE}/failrm"
  # Drop the tag from origin so the version check is the refusal; the local tag stays.
  git -C "${ORIGIN}" tag -d v1.2.3b7
  cd "${WORK}"
  PATH="${FIXTURE}/nowt:${FIXTURE}/failrm:${PATH}" run --separate-stderr bash "${REPO_ROOT}/scripts/promote_release.sh" v1.2.3b7 1.2.3b7
  [ "$status" -eq 1 ]
  [[ "$stderr" == *"is already version 1.2.3b7"* ]]
  [[ "$stderr" == *"could not remove"* ]]
}

@test "after a promotion, a bump does not cut a candidate of the released version" {
  make_repo false 1.2.30rc2
  git -C "${WORK}" push -q origin HEAD:refs/tags/v1.2.30
  run cut
  [ "$status" -eq 1 ]
  [[ "$output" == *"1.2.30 is released; start the next one with: make release VERSION=1.2.31rc1"* ]]
  [ "$(git -C "${WORK}" log --format=%s -1)" = "Initial" ]
}

@test "a candidate lower than the current version is refused" {
  make_repo false 1.2.30rc3
  for lower in 1.2.29rc9 1.2.30rc2 1.1.40rc1; do
    run cut "${lower}"
    [ "$status" -eq 1 ] || { echo "${lower}: ${output}" >&2; return 1; }
    [[ "$output" == *"is lower than the current version 1.2.30rc3"* ]]
  done
  run cut 1.2.30rc10
  [ "$status" -eq 0 ]
}

@test "a tag that exists only in the clone stops the release before it commits" {
  make_repo false
  git -C "${WORK}" tag --no-sign v1.2.3b8
  run cut
  [ "$status" -eq 1 ]
  [[ "$output" == *"exists in this clone and not on origin"* ]]
  [ "$(git -C "${WORK}" log --format=%s -1)" = "Initial" ]
}
