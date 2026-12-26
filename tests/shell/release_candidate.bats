#!/usr/bin/env bats
# The release-candidate resolve shell against stubbed git and gh, plus the job
# graph the dispatch cascade depends on.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  CANDIDATE="${REPO_ROOT}/.github/workflows/release-candidate.yml"
  FIXTURE="${BATS_TEST_TMPDIR}/fx"
  mkdir -p "${FIXTURE}/bin" "${FIXTURE}/releases" "${FIXTURE}/release_body"
  : > "${FIXTURE}/actions.log"
  printf 'parent-sha\n' > "${FIXTURE}/parent"
  : > "${FIXTURE}/ls_remote"
  echo 0 > "${FIXTURE}/diff_rc"
  printf 'Promote 1.2.3\n' > "${FIXTURE}/subject"
  printf '[project]\nversion = "1.2.3"\n' > "${FIXTURE}/pyproject.toml"
  cp "${BATS_TEST_DIRNAME}/stubs/git-candidate" "${FIXTURE}/bin/git"
  cp "${BATS_TEST_DIRNAME}/stubs/gh-candidate" "${FIXTURE}/bin/gh"
  chmod +x "${FIXTURE}/bin/git" "${FIXTURE}/bin/gh"
}

compute() {  # event ref-name github-ref [input-ref]
  bash "${REPO_ROOT}/scripts/compute_version_tag.sh" \
    "${FIXTURE}/pyproject.toml" "$@" >> "${FIXTURE}/outputs"
}

detect() {  # tag
  PATH="${FIXTURE}/bin:${PATH}" FIXTURE="${FIXTURE}" \
    bash "${REPO_ROOT}/scripts/detect_promotion.sh" "$@" >> "${FIXTURE}/outputs"
}

prerelease() {  # tag version repo commit [from]
  PATH="${FIXTURE}/bin:${PATH}" FIXTURE="${FIXTURE}" \
    bash "${REPO_ROOT}/scripts/create_prerelease.sh" "$@"
}

# A pre-release the run of <commit> made and filled, each asset naming the commit.
released() {  # tag commit asset...
  local tag="$1" commit="$2" name
  shift 2
  mkdir -p "${FIXTURE}/assets/${tag}"
  : > "${FIXTURE}/releases/${tag}"
  for name in "source-commit-${commit}.txt" "$@"; do
    echo "${commit}" > "${FIXTURE}/assets/${tag}/${name}"
  done
}

# A build cell's upload to the release.
cell_uploads() {  # tag commit asset
  echo "$2" > "${BATS_TEST_TMPDIR}/$3"
  PATH="${FIXTURE}/bin:${PATH}" FIXTURE="${FIXTURE}" gh release upload "$1" "${BATS_TEST_TMPDIR}/$3" --clobber
}

assets_of() { ls "${FIXTURE}/assets/$1" | tr '\n' ' '; }  # tag

@test "a push tag matching the version resolves tag and ref" {
  run compute push v1.2.3 refs/tags/v1.2.3
  [ "$status" -eq 0 ]
  [ "$(cat "${FIXTURE}/outputs")" = "$(printf 'version=1.2.3\ntag=v1.2.3\nref=refs/tags/v1.2.3')" ]
}

@test "a push tag without the v prefix resolves" {
  run compute push 1.2.3 refs/tags/1.2.3
  [ "$status" -eq 0 ]
  grep -q '^tag=1.2.3$' "${FIXTURE}/outputs"
}

@test "a push tag that mismatches the version fails" {
  run compute push v9.9.9 refs/tags/v9.9.9
  [ "$status" -eq 1 ]
  [[ "$output" == *"does not match"* ]]
}

@test "a dispatch run defaults the ref to the branch" {
  run compute workflow_dispatch ignored refs/heads/main
  [ "$status" -eq 0 ]
  [ "$(cat "${FIXTURE}/outputs")" = "$(printf 'version=1.2.3\ntag=v1.2.3\nref=refs/heads/main')" ]
}

@test "a dispatch run honors an explicit input ref" {
  run compute workflow_dispatch ignored refs/heads/main refs/heads/hotfix
  [ "$status" -eq 0 ]
  grep -q '^ref=refs/heads/hotfix$' "${FIXTURE}/outputs"
}

@test "a pyproject without a version fails" {
  printf '[project]\n' > "${FIXTURE}/pyproject.toml"
  run compute push v1.2.3 refs/tags/v1.2.3
  [ "$status" -eq 1 ]
  [[ "$output" == *"could not parse version"* ]]
}

@test "a version-only change on a tagged parent is a promotion" {
  printf 'abc123 refs/tags/v1.2.2\n' > "${FIXTURE}/ls_remote"
  printf 'abc123\n' > "${FIXTURE}/parent"
  run detect v1.2.3
  [ "$status" -eq 0 ]
  [ "$(cat "${FIXTURE}/outputs")" = "promoted_from=v1.2.2" ]
  [[ "$output" == *"same-source promotion"* ]]
}

@test "an annotated source tag promotes through its peel" {
  # An annotated tag lists the tag object on the plain ref and the commit only
  # on the peel, so the peel is the sole line that can match the parent sha.
  printf 'tagobj9 refs/tags/v1.2.2\nabc123 refs/tags/v1.2.2^{}\n' > "${FIXTURE}/ls_remote"
  printf 'abc123\n' > "${FIXTURE}/parent"
  run detect v1.2.3
  [ "$status" -eq 0 ]
  [ "$(cat "${FIXTURE}/outputs")" = "promoted_from=v1.2.2" ]
}

@test "an annotated tag object sha does not promote" {
  printf 'abc123 refs/tags/v1.2.2\nfeed99 refs/tags/v1.2.2^{}\n' > "${FIXTURE}/ls_remote"
  printf 'feed99\n' > "${FIXTURE}/parent"
  run detect v1.2.3
  [ "$status" -eq 0 ]
  [ "$(cat "${FIXTURE}/outputs")" = "promoted_from=v1.2.2" ]
}

@test "a change outside the version files is not a promotion" {
  printf 'abc123 refs/tags/v1.2.2\n' > "${FIXTURE}/ls_remote"
  printf 'abc123\n' > "${FIXTURE}/parent"
  echo 1 > "${FIXTURE}/diff_rc"
  run detect v1.2.3
  [ "$status" -eq 0 ]
  [ "$(cat "${FIXTURE}/outputs")" = "promoted_from=" ]
}

@test "a version-only change with a release subject is not a promotion" {
  printf 'abc123 refs/tags/v1.2.2\n' > "${FIXTURE}/ls_remote"
  printf 'abc123\n' > "${FIXTURE}/parent"
  printf 'Release 1.2.3\n' > "${FIXTURE}/subject"
  run detect v1.2.3
  [ "$status" -eq 0 ]
  [ "$(cat "${FIXTURE}/outputs")" = "promoted_from=" ]
}

@test "a parent that is not a tag is not a promotion" {
  printf 'abc123 refs/heads/main\n' > "${FIXTURE}/ls_remote"
  printf 'abc123\n' > "${FIXTURE}/parent"
  run detect v1.2.3
  [ "$status" -eq 0 ]
  [ "$(cat "${FIXTURE}/outputs")" = "promoted_from=" ]
}

@test "a tag equal to its parent tag is not a promotion" {
  printf 'abc123 refs/tags/v1.2.3\n' > "${FIXTURE}/ls_remote"
  printf 'abc123\n' > "${FIXTURE}/parent"
  run detect v1.2.3
  [ "$status" -eq 0 ]
  [ "$(cat "${FIXTURE}/outputs")" = "promoted_from=" ]
}

@test "a root commit with no parent is not a promotion" {
  rm "${FIXTURE}/parent"
  run detect v1.2.3
  [ "$status" -eq 0 ]
  [ "$(cat "${FIXTURE}/outputs")" = "promoted_from=" ]
}

@test "a rerun for the same commit keeps the files of the first attempt" {
  released v1.2.3 aaa lilbee-linux-x86_64 lilbee.whl
  run prerelease v1.2.3 1.2.3 tobocop2/lilbee aaa
  [ "$status" -eq 0 ]
  [ ! -f "${FIXTURE}/created_notes" ]
  [ "$(cat "${FIXTURE}/actions.log")" = "view v1.2.3" ]
  [ "$(assets_of v1.2.3)" = "lilbee-linux-x86_64 lilbee.whl source-commit-aaa.txt " ]
}

@test "a moved tag leaves no file of the older commit, even where a new cell fails" {
  released v1.2.3 aaa lilbee-linux-x86_64 lilbee-macos-arm64
  echo bbb > "${FIXTURE}/tag_commit"
  run prerelease v1.2.3 1.2.3 tobocop2/lilbee bbb
  [ "$status" -eq 0 ]
  # The Linux cell of the new run uploads; the Mac cell fails and uploads nothing.
  cell_uploads v1.2.3 bbb lilbee-linux-x86_64
  old=$(grep -lx aaa "${FIXTURE}"/assets/v1.2.3/lilbee-* | wc -l | tr -d ' ')
  echo "files of the older commit: ${old}" >&2
  [ "${old}" = 0 ]
  [ "$(assets_of v1.2.3)" = "lilbee-linux-x86_64 source-commit-bbb.txt " ]
}

@test "a pre-release with no record of its commit keeps every file and says so" {
  released v1.2.3 aaa lilbee-linux-x86_64 SHA256SUMS
  rm "${FIXTURE}/assets/v1.2.3/source-commit-aaa.txt"
  echo bbb > "${FIXTURE}/tag_commit"
  run prerelease v1.2.3 1.2.3 tobocop2/lilbee bbb
  [ "$status" -eq 0 ]
  [ "$output" = "create_prerelease: v1.2.3 records no commit, so files of an older commit can be left; a maintainer removes them by hand" ]
  [ "$(assets_of v1.2.3)" = "SHA256SUMS lilbee-linux-x86_64 source-commit-bbb.txt " ]
}

@test "a delete that fails stops the run, and the next run removes the rest" {
  released v1.2.3 aaa lilbee-linux-x86_64 zz-lilbee.whl
  echo bbb > "${FIXTURE}/tag_commit"
  mkdir -p "${FIXTURE}/delete_fails" && : > "${FIXTURE}/delete_fails/zz-lilbee.whl"
  run prerelease v1.2.3 1.2.3 tobocop2/lilbee bbb
  [ "$status" -eq 1 ]
  [ "$(assets_of v1.2.3)" = "source-commit-aaa.txt zz-lilbee.whl " ]
  rm "${FIXTURE}/delete_fails/zz-lilbee.whl"
  run prerelease v1.2.3 1.2.3 tobocop2/lilbee bbb
  [ "$status" -eq 0 ]
  [ "$(assets_of v1.2.3)" = "source-commit-bbb.txt " ]
}

@test "an empty answer about the release is an error" {
  released v1.2.3 aaa lilbee-linux-x86_64
  : > "${FIXTURE}/empty_view"
  run prerelease v1.2.3 1.2.3 tobocop2/lilbee aaa
  [ "$status" -eq 1 ]
  [[ "$output" == *"gh gave no answer about the release v1.2.3"* ]]
  [ "$(cat "${FIXTURE}/actions.log")" = "view v1.2.3" ]
}

@test "a final release is never emptied" {
  released v1.2.3 aaa lilbee-linux-x86_64 SHA256SUMS
  mkdir -p "${FIXTURE}/full" && : > "${FIXTURE}/full/v1.2.3"
  echo bbb > "${FIXTURE}/tag_commit"
  run prerelease v1.2.3 1.2.3 tobocop2/lilbee bbb
  [ "$status" -eq 0 ]
  [ "$(cat "${FIXTURE}/actions.log")" = "view v1.2.3" ]
  [ "$(assets_of v1.2.3)" = "SHA256SUMS lilbee-linux-x86_64 source-commit-aaa.txt " ]
}

@test "a run of an older commit removes nothing and fails" {
  released v1.2.3 bbb lilbee-linux-x86_64
  echo bbb > "${FIXTURE}/tag_commit"
  run prerelease v1.2.3 1.2.3 tobocop2/lilbee aaa
  [ "$status" -eq 1 ]
  [[ "$output" == *"v1.2.3 is at bbb and this run built aaa"* ]]
  [ "$(assets_of v1.2.3)" = "lilbee-linux-x86_64 source-commit-bbb.txt " ]
}

@test "a new pre-release records its commit" {
  run prerelease v1.2.3 1.2.3 tobocop2/lilbee aaa
  [ "$status" -eq 0 ]
  [ "$(assets_of v1.2.3)" = "source-commit-aaa.txt " ]
}

@test "every step that creates the pre-release names the commit of its files" {
  for pair in workflows/release-candidate.yml=.jobs.create-prerelease.steps \
    workflows/release-candidate.yml=.jobs.attach-multigpu.steps \
    actions/attach-prerelease/action.yml=.runs.steps; do
    run yq -r "[.${pair#*=.}[] | .run // \"\" | select(test(\"create_prerelease\"))] | join(\",\")" \
      "${REPO_ROOT}/.github/${pair%=*}"
    [[ "$output" == *'create_prerelease.sh "$TAG" "$VERSION" '*' "$GITHUB_SHA"'* ]] \
      || { echo "${pair}: ${output}" >&2; return 1; }
  done
}

@test "a manual attach gives the release the commit of the run it takes the files from" {
  local step
  step=$(yq -r '.jobs.attach.steps[] | select(.name == "Create the pre-release if it is missing") | .run' \
    "${REPO_ROOT}/.github/workflows/attach-release-artifacts.yml")
  echo ccc > "${FIXTURE}/tag_commit"
  (cd "${REPO_ROOT}" && PATH="${FIXTURE}/bin:${PATH}" FIXTURE="${FIXTURE}" TAG=v1.2.3 VERSION=1.2.3 \
    GITHUB_REPOSITORY=o/r RUN_ID=7 bash -eo pipefail -c "${step}")
  grep -qx 'api repos/o/r/actions/runs/7' "${FIXTURE}/actions.log"
  [ "$(assets_of v1.2.3)" = "source-commit-ccc.txt " ]
}

@test "the multi-gpu wheels are attached only after the pre-release holds this commit" {
  yq -r '.jobs.attach-multigpu.needs[]' "${CANDIDATE}" | grep -qx 'create-prerelease'
  run yq -r '.jobs.attach-multigpu.if' "${CANDIDATE}"
  [[ "$output" == *"&& needs.create-prerelease.result == 'success'"* ]]
}

@test "a promotion carries the source notes under a banner" {
  printf 'source notes\n' > "${FIXTURE}/release_body/v1.2.2"
  run prerelease v1.2.3 1.2.3 tobocop2/lilbee aaa v1.2.2
  [ "$status" -eq 0 ]
  [ "$(cat "${FIXTURE}/created_notes")" = "$(printf 'Promoted from [v1.2.2](https://github.com/tobocop2/lilbee/releases/tag/v1.2.2): the same source, released as 1.2.3.\n\nsource notes')" ]
}

@test "a promotion whose source notes are gone falls back to the default notes" {
  run prerelease v1.2.3 1.2.3 tobocop2/lilbee aaa v1.2.2
  [ "$status" -eq 0 ]
  grep -q 'Release candidate building' "${FIXTURE}/created_notes"
}

@test "a normal release gets the default notes" {
  run prerelease v1.2.3 1.2.3 tobocop2/lilbee aaa
  [ "$status" -eq 0 ]
  grep -q 'Release candidate building' "${FIXTURE}/created_notes"
}

needs_of() {  # job
  yq -r "(.jobs.\"$1\".needs // [])[]" "${CANDIDATE}"
}

@test "every dispatch job waits for the plain pip install check" {
  local jobs job
  jobs=$(yq -r '.jobs | keys | .[] | select(test("^dispatch-"))' "${CANDIDATE}")
  [[ "${jobs}" == *"dispatch-publish"* ]]
  while IFS= read -r job; do
    echo "${job}" >&2
    needs_of "${job}" | grep -qx 'smoke-pip-install'
  done <<< "${jobs}"
}

@test "the plain pip install check installs the lilbee wheel alone and runs the script" {
  [ "$(yq -r '.jobs.smoke-pip-install.strategy.matrix.os | join(" ")' "${CANDIDATE}")" = \
    "ubuntu-latest macos-latest windows-latest" ]
  run yq -r '.jobs.smoke-pip-install.steps[] | .with.name // .run // ""' "${CANDIDATE}"
  [[ "$output" == *"wheel-default"* ]]
  [[ "$output" != *"wheel-multigpu"* ]]
  [[ "$output" == *"tools/qa/pip_install_smoke.sh"* ]]
}

@test "every dispatch job is gated on the build workflow it ships assets from" {
  # A dispatch that outruns its assets starts a publisher that skips the
  # missing one and still concludes success, which no rerun corrects. Only the
  # implicit success() on a `needs` entry makes the dispatch skip instead.
  # attach-prerelease is excluded from the walk: it is the one job that runs on
  # purpose with a cell missing, so reaching a build workflow through it gates
  # nothing. smoke-pip-install is excluded too: it gates every dispatch and
  # ships no asset.
  local jobs job direct reach hop
  jobs=$(yq -r '.jobs | keys | .[] | select(test("^dispatch-"))' "${CANDIDATE}")
  # A walk over no jobs passes without checking anything, so name one that must be in it.
  [[ "${jobs}" == *"dispatch-compat-cuda"* ]]
  while IFS= read -r job; do
    direct=$(echo "$(needs_of "${job}")" | grep -Ev '^(attach-prerelease|smoke-pip-install)$' || true)
    reach="${direct}"
    while IFS= read -r hop; do
      [ -n "${hop}" ] && reach="${reach}"$'\n'"$(needs_of "${hop}")"
    done <<< "${direct}"
    echo "${job} is gated by: ${reach}" >&2
    echo "${reach}" | grep -q '^build-'
  done <<< "${jobs}"
}

@test "no smoke check can fail without failing its job" {
  local job
  for job in smoke-wheels smoke-pip-install; do
    echo "${job}" >&2
    [ "$(yq -r ".jobs.\"${job}\" | has(\"continue-on-error\")" "${CANDIDATE}")" = "false" ]
    [ "$(yq -r "[.jobs.\"${job}\".steps[] | select(has(\"continue-on-error\"))] | length" "${CANDIDATE}")" = "0" ]
  done
}

@test "each smoke check ends with its sweep, unconditionally and with its exit code kept" {
  local last
  last=$(yq -r '.jobs."smoke-pip-install".steps[-1].run' "${CANDIDATE}")
  [ "${last}" = "tools/qa/pip_install_smoke.sh" ]
  # The substitution drops the trailing blank lines of the block; the expansion keeps the last line.
  last=$(yq -r '.jobs."smoke-wheels".steps[-1].run' "${CANDIDATE}")
  [ "${last##*$'\n'}" = 'LILBEE_EXE="${bin}/lilbee" bash tools/qa/artifact_smoke.sh' ]
  [ "$(yq -r '.jobs."smoke-pip-install".steps[-1] | has("if")' "${CANDIDATE}")" = "false" ]
  [ "$(yq -r '.jobs."smoke-wheels".steps[-1] | has("if")' "${CANDIDATE}")" = "false" ]
  # A shell with a wrapper can drop the exit code of the step.
  [ "$(yq -r '.jobs."smoke-pip-install".steps[-1].shell' "${CANDIDATE}")" = "bash" ]
  [ "$(yq -r '.jobs."smoke-wheels".steps[-1].shell' "${CANDIDATE}")" = "bash" ]
}

@test "the PyPI publish waits for both smoke checks" {
  needs_of dispatch-publish | grep -qx 'smoke-wheels'
  needs_of dispatch-publish | grep -qx 'smoke-pip-install'
}

@test "no dispatch job runs when a job it needs did not succeed" {
  # GitHub matches function names without case. A status function replaces the implicit success() that keeps a dispatch behind its needs.
  local jobs job condition
  jobs=$(yq -r '.jobs | keys | .[] | select(test("^dispatch-"))' "${CANDIDATE}")
  [[ "${jobs}" == *"dispatch-publish"* ]]
  while IFS= read -r job; do
    condition=$(yq -r ".jobs.\"${job}\".if" "${CANDIDATE}")
    echo "${job}: ${condition}" >&2
    run grep -Eiq '(always|cancelled|failure|success)[[:space:]]*\(' <<< "${condition}"
    [ "$status" -eq 1 ]
  done <<< "${jobs}"
}

@test "the release watcher reads every smoke check of the workflow" {
  local jobs gates
  jobs=$(yq -r '.jobs | keys | .[] | select(test("^smoke-"))' "${CANDIDATE}" | sort | paste -sd' ' -)
  gates=$(sed -n 's/^SMOKE_GATES="\(.*\)"$/\1/p' "${REPO_ROOT}/scripts/release_watch.sh" | tr ' ' '\n' | sort | paste -sd' ' -)
  [ "${jobs}" = "smoke-pip-install smoke-wheels" ]
  [ "${gates}" = "${jobs}" ]
}
