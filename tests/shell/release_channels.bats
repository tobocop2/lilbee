#!/usr/bin/env bats
# scripts/release_channels.sh and the workflows that call it: a release candidate
# goes to PyPI, npm and a GitHub pre-release only.

bats_require_minimum_version 1.5.0

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/scripts/release_channels.sh"
  WF="${REPO_ROOT}/.github/workflows"
}

packages() { bash "${SCRIPT}" packages "$@" | tr '\n' ' '; }

@test "only an rc tag is a release candidate" {
  for tag in v0.6.900rc1 0.6.900rc12; do
    bash "${SCRIPT}" is-candidate "${tag}"
  done
  for tag in v0.6.900 v0.6.90b694 v0.6.90b420.dev731 v0.6.900rc1.post1 main; do
    run bash "${SCRIPT}" is-candidate "${tag}"
    [ "$status" -eq 1 ] || { echo "${tag}" >&2; return 1; }
  done
}

@test "channels all publishes only npm for a candidate, and everything otherwise" {
  [ "$(packages v0.6.900rc1 all)" = "homebrew=false aur=false nix=false snap=false scoop=false npm=true " ]
  [ "$(packages v0.6.900 ALL)" = "homebrew=true aur=true nix=true snap=true scoop=true npm=true " ]
  [ "$(packages v0.6.90b694 homebrew,nix)" = "homebrew=true aur=false nix=true snap=false scoop=false npm=false " ]
  [ "$(packages v0.6.900rc1 npm)" = "homebrew=false aur=false nix=false snap=false scoop=false npm=true " ]
}

@test "naming an excluded channel for a candidate fails and says where it goes" {
  for channel in homebrew aur nix snap scoop; do
    run bash "${SCRIPT}" packages v0.6.900rc1 "npm,${channel}"
    [ "$status" -eq 1 ]
    [[ "$output" == *"release candidate, which goes to PyPI, npm and a GitHub pre-release only. ${channel} takes"* ]]
  done
}

# Run the step of a workflow that refuses a candidate, as the workflow runs it.
refusal() {  # workflow job tag
  local step
  step=$(yq -r ".jobs.$2.steps[] | select(.name == \"Refuse a release candidate\") | .run" "${WF}/$1.yml")
  [ -n "${step}" ] || return 2
  (cd "${REPO_ROOT}" && TAG="$3" bash -c "${step}")
}

@test "every other packaging workflow refuses a candidate before it reads the release" {
  for pair in publish-cuda-packages:resolve publish-rocm-packages:resolve publish-compat-packages:resolve \
    publish-compat-cuda-packages:resolve publish-flatpak:resolve publish-docker:docker; do
    run refusal "${pair%:*}" "${pair#*:}" v0.6.900rc1
    [ "$status" -eq 1 ] || { echo "${pair}: ${output}" >&2; return 1; }
    [[ "$output" == *"release candidate"* ]]
    refusal "${pair%:*}" "${pair#*:}" v0.6.900
    # The refusal comes first, after only the checkout it needs.
    run yq -r ".jobs.${pair#*:}.steps[1].name" "${WF}/${pair%:*}.yml"
    [ "$output" = "Refuse a release candidate" ] || { echo "${pair}: ${output}" >&2; return 1; }
  done
}

@test "every packaging channel job waits for the channel decision" {
  for channel in homebrew aur snap scoop npm; do
    run yq -r ".jobs.${channel}.if" "${WF}/publish-packages.yml"
    [ "$output" = "needs.resolve.outputs.${channel} == 'true'" ]
  done
  run yq -r '.jobs["nix-flake"].if' "${WF}/publish-packages.yml"
  [ "$output" = "needs.resolve.outputs.nix == 'true'" ]
}

@test "a candidate dispatches none of the excluded publishers" {
  for job in dispatch-cuda dispatch-rocm dispatch-compat dispatch-compat-cuda; do
    run yq -r ".jobs.${job}.if" "${WF}/release-candidate.yml"
    [ "$output" = "github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v') && !contains(github.ref_name, 'rc')" ] \
      || { echo "${job}: ${output}" >&2; return 1; }
  done
  action="${REPO_ROOT}/.github/actions/fanout-packaging/action.yml"
  for name in "Trigger Publish Docker Image" "Trigger Publish Flatpak"; do
    run yq -r ".runs.steps[] | select(.name == \"${name}\") | .if" "${action}"
    [ "$output" = "\${{ !contains(inputs.tag, 'rc') }}" ]
  done
  run yq -r '.runs.steps[] | select(.name == "Trigger Publish Packages") | .if' "${action}"
  [ "$output" = "null" ]
}

@test "verify-release checks a candidate without its channel artifacts and never marks it latest" {
  run yq -r '.jobs["verify-channel-assets"].if' "${WF}/verify-release.yml"
  [ "$output" = "\${{ !contains(needs.resolve.outputs.tag, 'rc') }}" ]
  run yq -r '.jobs.promote.if' "${WF}/verify-release.yml"
  [ "$output" = "github.event_name == 'workflow_run' && !contains(needs.resolve.outputs.tag, 'rc')" ]
  for job in verify-cuda-bundles verify-openapi verify-executables verify-wheels; do
    run yq -r ".jobs[\"${job}\"].if" "${WF}/verify-release.yml"
    [ "$output" = "null" ] || { echo "${job}: ${output}" >&2; return 1; }
  done
}

@test "the manual promotion refuses a candidate before it calls GitHub to edit" {
  mkdir -p "${BATS_TEST_TMPDIR}/bin"
  printf '#!/usr/bin/env bash\necho "$*" >> "%s"\necho 1\n' "${BATS_TEST_TMPDIR}/gh.log" > "${BATS_TEST_TMPDIR}/bin/gh"
  chmod +x "${BATS_TEST_TMPDIR}/bin/gh"
  cd "${REPO_ROOT}"
  PATH="${BATS_TEST_TMPDIR}/bin:${PATH}" run make release-promote TAG=v0.6.900rc1
  [ "$status" -ne 0 ]
  [[ "$output" == *"release candidate"* ]]
  ! grep -q 'release edit' "${BATS_TEST_TMPDIR}/gh.log"
}

@test "make release hands the named version to the release script" {
  cd "${REPO_ROOT}"
  # The suite runs under make, which would add its directory lines.
  run make --no-print-directory -n release VERSION=0.6.900rc1
  [ "$output" = "bash scripts/release.sh 0.6.900rc1" ]
}

@test "a manual promotion with no tag passes over a newer release candidate" {
  mkdir -p "${BATS_TEST_TMPDIR}/bin"
  cat > "${BATS_TEST_TMPDIR}/bin/gh" <<'STUB'
#!/bin/sh
# "release list" applies its own -q filter, as gh does; "run list" finds no green run.
case "$1 $2" in
  "release list")
    while [ "$1" != "-q" ]; do shift; done
    echo '[{"tagName":"v0.6.900rc1"},{"tagName":"v0.6.90b694"}]' | jq -r "$2" ;;
  "run list") echo 0 ;;
esac
STUB
  chmod +x "${BATS_TEST_TMPDIR}/bin/gh"
  cd "${REPO_ROOT}"
  PATH="${BATS_TEST_TMPDIR}/bin:${PATH}" run make release-promote
  [ "$status" -ne 0 ]
  [[ "$output" == *"REFUSING to promote v0.6.90b694:"* ]]
}

# A gh that keeps each release's pre-release flag in a file.
release_state_gh() {
  mkdir -p "${BATS_TEST_TMPDIR}/bin" "${BATS_TEST_TMPDIR}/releases"
  cat > "${BATS_TEST_TMPDIR}/bin/gh" <<'STUB'
#!/usr/bin/env bash
state="${BATS_TEST_TMPDIR}/releases/$3"
case "$2" in
  view)
    [ -f "${state}" ] || exit 1
    case "$*" in
      *assets,isPrerelease*)
        printf '{"isPrerelease":%s,"assets":[{"name":"lilbee-linux-x86_64","digest":"sha256:ab"}]}\n' "$(cat "${state}")" ;;
      *isPrerelease*) cat "${state}" ;;
    esac ;;
  create)
    case " $* " in *" --prerelease "*) echo true > "${state}" ;; *) echo false > "${state}" ;; esac ;;
  edit) case " $* " in *" --prerelease=false "*) echo false > "${state}" ;; esac ;;
  upload) cp "$4" "${BATS_TEST_TMPDIR}/SHA256SUMS" ;;
esac
STUB
  chmod +x "${BATS_TEST_TMPDIR}/bin/gh"
  export PATH="${BATS_TEST_TMPDIR}/bin:${PATH}" GH_TOKEN=x GITHUB_REPOSITORY=o/r
  export GITHUB_STEP_SUMMARY="${BATS_TEST_TMPDIR}/summary"
}

# Run one workflow step's script, with the two expressions the guards use filled in.
step_of() {  # file yq-path-to-steps name tag
  local step
  step=$(yq -r "$2[] | select(.name == \"$3\") | .run" "${REPO_ROOT}/.github/$1")
  [ -n "${step}" ] || return 2
  step=${step//'${{ inputs.tag }}'/$4}
  step=${step//'${{ github.repository }}'/o/r}
  (cd "${REPO_ROOT}" && TAG="$4" VERSION="${4#v}" bash -eo pipefail -c "${step}")
}

create_step() {  # tag
  step_of actions/attach-prerelease/action.yml .runs.steps "Create the pre-release if it is missing" "$1"
}

@test "no attach step sends the pre-release flag, and each creates the release first" {
  local file path
  for pair in actions/attach-prerelease/action.yml=.runs.steps \
    workflows/release-candidate.yml=.jobs.attach-multigpu.steps \
    workflows/attach-release-artifacts.yml=.jobs.attach.steps; do
    file="${REPO_ROOT}/.github/${pair%=*}" path="${pair#*=}"
    run yq -r "[${path}[] | select((.uses // \"\") == \"softprops/*\") | .with | has(\"prerelease\")] | join(\",\")" "${file}"
    [ "$output" = "false" ] || { echo "${pair}: ${output}" >&2; return 1; }
    run yq -r "[${path}[] | select(.name == \"Create the pre-release if it is missing\") | .run] | join(\",\")" "${file}"
    [[ "$output" == *"scripts/create_prerelease.sh"* ]] || { echo "${pair}: ${output}" >&2; return 1; }
  done
}

@test "an rc, a beta and a final tag are each created as a pre-release, and a promoted one stays full" {
  release_state_gh
  for tag in v0.6.900rc1 v0.6.90b695 v0.6.900; do
    create_step "${tag}"
    [ "$(cat "${BATS_TEST_TMPDIR}/releases/${tag}")" = "true" ]
  done
  echo false > "${BATS_TEST_TMPDIR}/releases/v0.6.900"
  create_step v0.6.900
  [ "$(cat "${BATS_TEST_TMPDIR}/releases/v0.6.900")" = "false" ]
}

@test "a final version passes the publish guards and gets its checksums before it is promoted" {
  release_state_gh
  create_step v0.6.900
  step_of workflows/publish.yml .jobs.guard.steps "Refuse if tag already has a non-prerelease published" v0.6.900
  run bash "${REPO_ROOT}/scripts/write_release_sums.sh" v0.6.900 o/r
  [ "$status" -eq 0 ]
  grep -q 'ab  lilbee-linux-x86_64' "${BATS_TEST_TMPDIR}/SHA256SUMS"
  step_of workflows/verify-release.yml .jobs.promote.steps "Mark the release latest" v0.6.900
  run step_of workflows/publish.yml .jobs.guard.steps "Refuse if tag already has a non-prerelease published" v0.6.900
  [ "$status" -eq 1 ]
}
