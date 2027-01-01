#!/usr/bin/env bats
# scripts/release_channels.sh and the workflows that call it: a release candidate
# goes to the GitHub pre-release (with the snaps) and the lilbee-rc Scoop package.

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
  for tag in v0.6.900 v0.6.90b694; do
    run bash "${SCRIPT}" is-candidate "${tag}"
    [ "$status" -eq 1 ] || { echo "${tag}" >&2; return 1; }
  done
}

stable() { bash "${SCRIPT}" stable "$1"; }

@test "only a release candidate is not a stable release" {
  [ "$(stable v0.6.900rc1)" = "stable=false" ]
  [ "$(stable v0.6.900rc12)" = "stable=false" ]
  for tag in v0.6.900 v0.6.90b694; do
    [ "$(stable "${tag}")" = "stable=true" ] || { echo "${tag}" >&2; return 1; }
  done
}

@test "channels all gives a candidate the snap and Scoop, and everything otherwise" {
  [ "$(packages v0.6.900rc1 all)" = "homebrew=false aur=false nix=false snap=true scoop=true npm=false " ]
  [ "$(packages v0.6.900rc1 snap)" = "homebrew=false aur=false nix=false snap=true scoop=false npm=false " ]
  [ "$(packages v0.6.900rc1 scoop)" = "homebrew=false aur=false nix=false snap=false scoop=true npm=false " ]
  [ "$(packages v0.6.900 ALL)" = "homebrew=true aur=true nix=true snap=true scoop=true npm=true " ]
  [ "$(packages v0.6.90b694 all)" = "homebrew=true aur=true nix=true snap=true scoop=true npm=true " ]
  [ "$(packages v0.6.90b694 homebrew,nix)" = "homebrew=true aur=false nix=true snap=false scoop=false npm=false " ]
}

@test "naming an excluded channel for a candidate fails and says where it goes" {
  for channel in homebrew aur nix npm; do
    run bash "${SCRIPT}" packages v0.6.900rc1 "snap,${channel}"
    [ "$status" -eq 1 ]
    [[ "$output" == *"release candidate, which goes to the GitHub pre-release and the lilbee-rc Scoop package only. ${channel} takes"* ]]
  done
}

OTHER_FORMS="v0.6.900RC1 v0.6.900Rc1 v0.6.900rc v0.6.900-rc1 v0.6.900-rc.1 v0.6.900.dev1 v0.6.900.post1
  v0.6.900a1 v0.6.900pre1 v0.6.900rc1.post1 v0.6.90b420.dev731 v0.6.900b v0.6 v0.6.900.1 vv0.6.900 v0.6.900rc1x xv0.6.900 main"

@test "every command refuses a tag of another form and names the accepted forms" {
  local tag command
  for tag in ${OTHER_FORMS}; do
    for command in is-candidate require-final stable packages; do
      run bash "${SCRIPT}" "${command}" "${tag}" all
      [ "$status" -eq 2 ] || { echo "${command} ${tag}: ${status} ${output}" >&2; return 1; }
      [ "$output" = "'${tag}' is not a release tag. Use vX.Y.Z (final), vX.Y.ZbN (beta) or vX.Y.ZrcN (release candidate)." ] \
        || { echo "${command} ${tag}: ${output}" >&2; return 1; }
    done
  done
}

@test "every command takes each form the release tools make" {
  local tag
  # make release bumps bN and rcN, and make promote stamps any of the three.
  for tag in v0.6.900 v0.6.900b1 v0.6.90b694 v0.6.900rc1 v0.6.900rc12 0.6.900; do
    bash "${REPO_ROOT}/scripts/release_version.sh" npm-version "${tag#v}" > /dev/null
    bash "${SCRIPT}" stable "${tag}" > /dev/null || { echo "${tag}" >&2; return 1; }
  done
}

# The tag push of a version pyproject names, as the candidate run resolves it.
resolve_push() {  # version
  printf '[project]\nversion = "%s"\n' "$1" > "${BATS_TEST_TMPDIR}/pyproject.toml"
  bash "${REPO_ROOT}/scripts/compute_version_tag.sh" "${BATS_TEST_TMPDIR}/pyproject.toml" \
    push "v$1" "refs/tags/v$1"
}

@test "a tag push of another form stops the candidate run at resolve" {
  local tag
  for tag in v0.6.900RC1 v0.6.900-rc.1 v0.6.900.dev1 v0.6.900.post1 v0.6.900a1 v0.6.900pre1; do
    run resolve_push "${tag#v}"
    [ "$status" -ne 0 ] || { echo "${tag}: ${output}" >&2; return 1; }
    [[ "$output" == *"Use vX.Y.Z (final), vX.Y.ZbN (beta) or vX.Y.ZrcN"* ]] || { echo "${output}" >&2; return 1; }
    [[ "$output" != *"tag="* ]]
  done
  # The form is checked before the version, so a mistyped tag gets the same message.
  printf '[project]\nversion = "0.6.900rc1"\n' > "${BATS_TEST_TMPDIR}/pyproject.toml"
  run bash "${REPO_ROOT}/scripts/compute_version_tag.sh" "${BATS_TEST_TMPDIR}/pyproject.toml" \
    push v0.6.900-rc.1 refs/tags/v0.6.900-rc.1
  [[ "$output" == *"is not a release tag"* ]]
  run resolve_push 0.6.900rc1
  [ "$status" -eq 0 ]
}

@test "a dry run of a development version reads no tag form" {
  run yq -r '.jobs.resolve.steps[] | select(.id == "scheme") | .if' "${WF}/release-candidate.yml"
  [ "$output" = "github.event_name == 'push'" ]
  printf '[project]\nversion = "0.6.900.dev1"\n' > "${BATS_TEST_TMPDIR}/pyproject.toml"
  run bash "${REPO_ROOT}/scripts/compute_version_tag.sh" "${BATS_TEST_TMPDIR}/pyproject.toml" \
    workflow_dispatch ignored refs/heads/main
  [ "$status" -eq 0 ]
}

@test "no job of the candidate run starts after resolve refused the tag" {
  local job condition
  for job in $(yq -r '.jobs | keys | .[] | select(. != "resolve")' "${WF}/release-candidate.yml"); do
    # Every job needs another, so each chain of needs starts at resolve.
    [ "$(yq -r ".jobs[\"${job}\"].needs | length" "${WF}/release-candidate.yml")" -gt 0 ]
    condition=$(yq -r ".jobs[\"${job}\"].if // \"\"" "${WF}/release-candidate.yml")
    # A status function drops the implicit success(), so the job must ask for a success itself.
    case "${condition}" in
      *"always()"* | *"cancelled()"* | *"failure()"*)
        [[ "${condition}" =~ needs\.[a-z-]+\.result\ ==\ \'success\' ]] || { echo "${job}" >&2; return 1; }
        ;;
    esac
  done
}

# Run one job's or action's "scheme" step: prints its step output.
scheme_output() {  # file yq-path-to-steps tag
  local step out="${BATS_TEST_TMPDIR}/scheme-$3"
  step=$(yq -r "$2[] | select(.id == \"scheme\") | .run" "${REPO_ROOT}/.github/$1")
  [ -n "${step}" ] || return 2
  : > "${out}"
  (cd "${REPO_ROOT}" && TAG="$3" GITHUB_OUTPUT="${out}" bash -eo pipefail -c "${step}")
  cat "${out}"
}

@test "each caller of a publisher reads the scheme of its own tag" {
  for triple in "actions/fanout-packaging/action.yml|.runs.steps|\${{ inputs.tag }}" \
    "workflows/release-candidate.yml|.jobs.resolve.steps|\${{ steps.ver.outputs.tag }}" \
    "workflows/verify-release.yml|.jobs.resolve.steps|\${{ steps.tag.outputs.tag }}"; do
    IFS='|' read -r file steps tag <<< "${triple}"
    [ "$(scheme_output "${file}" "${steps}" v0.6.900)" = "stable=true" ]
    [ "$(scheme_output "${file}" "${steps}" v0.6.900rc1)" = "stable=false" ]
    run yq -r "${steps}[] | select(.id == \"scheme\") | .env.TAG" "${REPO_ROOT}/.github/${file}"
    [ "$output" = "${tag}" ] || { echo "${file}: ${output}" >&2; return 1; }
  done
  for file in release-candidate verify-release; do
    run yq -r '.jobs.resolve.outputs.stable' "${WF}/${file}.yml"
    [ "$output" = '${{ steps.scheme.outputs.stable }}' ] || { echo "${file}: ${output}" >&2; return 1; }
  done
}

# <workflow>:<job> for every workflow that writes a channel other than through
# the packaging channel decision.
PUBLISHERS="publish:guard emergency-publish:guard publish-docker:docker publish-flatpak:resolve"

# Run one publisher's own refusal step, with the scripts where each checkout puts them.
refusal() {  # workflow job tag
  local step tree="${BATS_TEST_TMPDIR}/publisher"
  step=$(yq -r ".jobs.$2.steps[] | select(.name == \"Refuse a release candidate\") | .run" "${WF}/$1.yml")
  [ -n "${step}" ] || return 2
  mkdir -p "${tree}/workflow-scripts"
  cp -R "${REPO_ROOT}/scripts" "${tree}/"
  cp -R "${REPO_ROOT}/scripts" "${tree}/workflow-scripts/"
  (cd "${tree}" && TAG="$3" bash -eo pipefail -c "${step}")
}

@test "every publisher refuses a candidate and takes a beta and a final" {
  for publisher in ${PUBLISHERS}; do
    workflow="${publisher%:*}" job="${publisher#*:}"
    run refusal "${workflow}" "${job}" v0.6.900rc1
    [ "$status" -eq 1 ] || { echo "${publisher}: ${status} ${output}" >&2; return 1; }
    [[ "$output" == *"the GitHub pre-release and the lilbee-rc Scoop package only"* ]]
    for tag in v0.6.900 v0.6.90b694; do
      run refusal "${workflow}" "${job}" "${tag}"
      [ "$status" -eq 0 ] || { echo "${publisher} ${tag}: ${output}" >&2; return 1; }
    done
    run yq -r ".jobs.${job}.steps[] | select(.name == \"Refuse a release candidate\") | .env.TAG" "${WF}/${workflow}.yml"
    [ "$output" = '${{ inputs.tag }}' ] || { echo "${publisher}: ${output}" >&2; return 1; }
  done
}

@test "the PyPI publishers read the refusal from the commit the workflow runs from" {
  for workflow in publish emergency-publish; do
    checkout='.jobs.guard.steps[] | select(.with.path == "workflow-scripts") | .with'
    run yq -r "${checkout}.ref" "${WF}/${workflow}.yml"
    [ "$output" = '${{ github.sha }}' ] || { echo "${workflow}: ${output}" >&2; return 1; }
    run yq -r "${checkout}[\"sparse-checkout\"]" "${WF}/${workflow}.yml"
    [[ "$output" == *"scripts/release_channels.sh"* ]] || { echo "${workflow}: ${output}" >&2; return 1; }
    run yq -r '.jobs["publish-pypi"].needs[]' "${WF}/${workflow}.yml"
    [ "$output" = "guard" ] || { echo "${workflow}: ${output}" >&2; return 1; }
  done
}

@test "each decision step reads the tag it was given" {
  for workflow in publish-packages publish-cuda-packages publish-rocm-packages publish-compat-packages \
    publish-compat-cuda-packages; do
    run yq -r '.jobs.resolve.steps[] | select(.id == "channels") | .env.TAG' "${WF}/${workflow}.yml"
    [ "$output" = '${{ inputs.tag }}' ] || { echo "${workflow}: ${output}" >&2; return 1; }
  done
}

@test "each snap job needs only the channel decision" {
  for workflow in publish-packages publish-cuda-packages publish-rocm-packages publish-compat-packages \
    publish-compat-cuda-packages; do
    run yq -r '.jobs.snap.needs' "${WF}/${workflow}.yml"
    [ "$output" = "resolve" ] || { echo "${workflow}: ${output}" >&2; return 1; }
    run yq -r '.jobs.resolve.needs' "${WF}/${workflow}.yml"
    [ "$output" = "null" ] || { echo "${workflow}: ${output}" >&2; return 1; }
  done
}

# Run a variant workflow's channel step: prints its step outputs.
variant_channels() {  # workflow tag
  local step out="${BATS_TEST_TMPDIR}/$1-$2"
  step=$(yq -r '.jobs.resolve.steps[] | select(.id == "channels") | .run' "${WF}/$1.yml")
  [ -n "${step}" ] || return 2
  : > "${out}"
  (cd "${REPO_ROOT}" && TAG="$2" GITHUB_OUTPUT="${out}" bash -eo pipefail -c "${step}")
  cat "${out}"
}

@test "a variant publisher builds its snap for a candidate and skips every other channel" {
  stable="needs.resolve.outputs.stable == 'true'"
  for variant in cuda rocm compat compat-cuda; do
    wf="publish-${variant}-packages"
    [[ "$(variant_channels "${wf}" v0.6.900rc1)" == *"stable=false"* ]]
    [[ "$(variant_channels "${wf}" v0.6.900)" == *"stable=true"* ]]
    run yq -r '.jobs.resolve.outputs.stable' "${WF}/${wf}.yml"
    [ "$output" = '${{ steps.channels.outputs.stable }}' ] || { echo "${wf}: ${output}" >&2; return 1; }
    for job in $(yq -r '.jobs | keys | .[]' "${WF}/${wf}.yml"); do
      run yq -r ".jobs[\"${job}\"].if" "${WF}/${wf}.yml"
      case "${job}" in
        resolve | snap) [ "$output" = "null" ] ;;
        scoop) [[ "$output" == "${stable} && needs.resolve.outputs.sha_windows_"* ]] ;;
        *) [ "$output" = "${stable}" ] ;;
      esac || { echo "${wf} ${job}: ${output}" >&2; return 1; }
    done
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

# Whether a job or step runs on a tag push, its own condition applied to the outputs.
runs_for() {  # condition stable
  local expr="$1"
  [ "${expr}" != "null" ] || return 0
  expr=${expr//"github.event_name"/"'push'"}
  expr=${expr//"startsWith(github.ref, 'refs/tags/v')"/"1 == 1"}
  expr=${expr//"needs.resolve.outputs.stable"/"'$2'"}
  expr=${expr//"steps.scheme.outputs.stable"/"'$2'"}
  eval "[[ ${expr} ]]"
}

# Every "gh workflow run" a tag push of the release candidate run sends, the
# fan-out's steps included: "<workflow>[:<variant>]", sorted.
dispatched() {  # tag
  local tag="$1" rc="${WF}/release-candidate.yml" action="${REPO_ROOT}/.github/actions/fanout-packaging/action.yml"
  local stable job step name i count log="${BATS_TEST_TMPDIR}/dispatch-$1"
  stable=$(bash "${SCRIPT}" stable "${tag}") stable=${stable#stable=}
  mkdir -p "${BATS_TEST_TMPDIR}/bin"
  printf '#!/usr/bin/env bash\nvariant=$(printf "%%s\\n" "$@" | sed -n "s/^variant=/:/p")\necho "$3${variant}" >> "%s"\n' \
    "${log}" > "${BATS_TEST_TMPDIR}/bin/gh"
  chmod +x "${BATS_TEST_TMPDIR}/bin/gh"
  : > "${log}"
  for job in $(yq -r '.jobs | keys | .[] | select(test("^dispatch-"))' "${rc}"); do
    runs_for "$(yq -r ".jobs[\"${job}\"].if" "${rc}")" "${stable}" || continue
    if [ "${job}" = dispatch-fanout ]; then
      count=$(yq -r '.runs.steps | length' "${action}")
      for ((i = 0; i < count; i++)); do
        name=$(yq -r ".runs.steps[${i}].name" "${action}")
        [[ "${name}" == "Trigger "* ]] || continue
        runs_for "$(yq -r ".runs.steps[${i}].if" "${action}")" "${stable}" || continue
        step=$(yq -r ".runs.steps[${i}].run" "${action}")
        step=${step//'${{ github.repository }}'/o/r}
        step=${step//'${{ inputs.tag }}'/${tag}}
        PATH="${BATS_TEST_TMPDIR}/bin:${PATH}" bash -eo pipefail -c "${step}" || return 1
      done
      continue
    fi
    step=$(yq -r ".jobs[\"${job}\"].steps[-1].run" "${rc}")
    PATH="${BATS_TEST_TMPDIR}/bin:${PATH}" TAG="${tag}" REPO=o/r RUN_ID=1 STABLE="${stable}" \
      bash -eo pipefail -c "${step}" || return 1
  done
  sort "${log}" | tr '\n' ' '
}

SNAP_BUILDERS="publish-compat-cuda-packages.yml publish-compat-packages.yml publish-cuda-packages.yml publish-packages.yml publish-rocm-packages.yml "
EVERY_PUBLISHER="publish-compat-cuda-packages.yml publish-compat-packages.yml publish-cuda-packages.yml publish-docker.yml publish-docker.yml:compat-cuda publish-flatpak.yml publish-packages.yml publish-rocm-packages.yml publish.yml "

@test "a candidate dispatches the snap builders only" {
  [ "$(dispatched v0.6.900rc1)" = "${SNAP_BUILDERS}" ]
}

@test "a beta and a final tag dispatch every publisher" {
  for tag in v0.6.90b694 v0.6.900; do
    [ "$(dispatched "${tag}")" = "${EVERY_PUBLISHER}" ] || { echo "${tag}: $(dispatched "${tag}")" >&2; return 1; }
  done
}

@test "the compat CUDA dispatch reads the channel decision of the candidate run" {
  run yq -r '.jobs["dispatch-compat-cuda"].steps[-1].env.STABLE' "${WF}/release-candidate.yml"
  [ "$output" = '${{ needs.resolve.outputs.stable }}' ]
}

@test "verify-release reads the channel decision and never marks a candidate latest" {
  run yq -r '.jobs.promote.if' "${WF}/verify-release.yml"
  [ "$output" = "github.event_name == 'workflow_run' && !contains(needs.resolve.outputs.tag, 'rc')" ]
  run yq -r '.jobs["verify-channel-assets"].steps[-1].env.STABLE' "${WF}/verify-release.yml"
  [ "$output" = '${{ needs.resolve.outputs.stable }}' ]
  for job in verify-channel-assets verify-cuda-bundles verify-openapi verify-executables verify-wheels; do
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

# Promotes v1.2.3 when the only green verify run has the event <event>.
promote_with_verify_run() {  # event
  mkdir -p "${BATS_TEST_TMPDIR}/bin"
  cat > "${BATS_TEST_TMPDIR}/bin/gh" <<'STUB'
#!/bin/sh
# "run list" applies its own -q filter, as gh does; every other call is logged.
if [ "$1 $2" = "run list" ]; then
  while [ "$1" != "-q" ]; do shift; done
  printf '[{"displayTitle":"Verify release v1.2.3","conclusion":"success","event":"%s"}]\n' "${VERIFY_EVENT}" | jq -r "$2"
  exit
fi
echo "$*" >> "${BATS_TEST_TMPDIR}/gh.log"
[ "$1 $2" != "release view" ] || echo "Promoted from v1.2.3rc1"
STUB
  # The recipe runs the release scripts through bash; the stub keeps them off the network.
  printf '#!/bin/sh\nexit 0\n' > "${BATS_TEST_TMPDIR}/bin/bash"
  chmod +x "${BATS_TEST_TMPDIR}/bin/gh" "${BATS_TEST_TMPDIR}/bin/bash"
  cd "${REPO_ROOT}"
  VERIFY_EVENT="$1" PATH="${BATS_TEST_TMPDIR}/bin:${PATH}" run make release-promote TAG=v1.2.3
}

@test "a manual promotion counts a verification that the candidate run started" {
  promote_with_verify_run workflow_run
  [ "$status" -eq 0 ]
  grep -q '^release edit v1.2.3 .*--latest' "${BATS_TEST_TMPDIR}/gh.log"
}

@test "a manual promotion counts a dispatched verification" {
  promote_with_verify_run workflow_dispatch
  [ "$status" -eq 0 ]
  grep -q '^release edit v1.2.3 .*--latest' "${BATS_TEST_TMPDIR}/gh.log"
}

@test "a manual promotion does not count a verify run of a pull request" {
  promote_with_verify_run pull_request
  [ "$status" -ne 0 ]
  [[ "$output" == *"REFUSING to promote v1.2.3:"* ]]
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
  export GITHUB_STEP_SUMMARY="${BATS_TEST_TMPDIR}/summary" GITHUB_SHA=abc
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

# Run a workflow's tag form step, with its tag.
form_step() {  # workflow job tag
  local step
  step=$(yq -r ".jobs.$2.steps[] | select(.name == \"Refuse a tag that is not a release tag\") | .run" \
    "${REPO_ROOT}/.github/workflows/$1")
  (cd "${REPO_ROOT}" && TAG="$3" bash -eo pipefail -c "${step}")
}

@test "a manual attach refuses a tag of another form before it downloads a file" {
  run form_step attach-release-artifacts.yml attach v0.6.900-rc.1
  [ "$status" -eq 2 ]
  [[ "$output" == *"'v0.6.900-rc.1' is not a release tag"* ]]
  form_step attach-release-artifacts.yml attach v0.6.900rc1
  run yq -r '.jobs.attach.steps[1].name' "${REPO_ROOT}/.github/workflows/attach-release-artifacts.yml"
  [ "$output" = "Refuse a tag that is not a release tag" ]
}

@test "a GPU build for a tag of another form stops before it plans a cell" {
  local workflow="${REPO_ROOT}/.github/workflows/build-gpu-executables.yml"
  run form_step build-gpu-executables.yml plan v0.6.900-rc.1
  [ "$status" -eq 2 ]
  [[ "$output" == *"'v0.6.900-rc.1' is not a release tag"* ]]
  form_step build-gpu-executables.yml plan v0.6.900
  run yq -r '.jobs.plan.steps[1] | .name + " " + .if' "${workflow}"
  [ "$output" = "Refuse a tag that is not a release tag inputs.tag != ''" ]
  run yq -r '.jobs.build.needs' "${workflow}"
  [ "$output" = plan ]
}

# Run the Flatpak action's build and installer steps against stubbed flatpak
# tools, with /tmp moved under the test directory.
flatpak_publish() {  # tag
  local tree="${BATS_TEST_TMPDIR}/tree" step name
  export RUNNER_TEMP="${BATS_TEST_TMPDIR}/runner" GNUPGHOME="${BATS_TEST_TMPDIR}" KEYID=k
  mkdir -p "${tree}" "${BATS_TEST_TMPDIR}/bin" "${BATS_TEST_TMPDIR}/tmp"
  cp -R "${REPO_ROOT}/scripts" "${REPO_ROOT}/packaging" "${tree}/"
  for tool in flatpak flatpak-builder; do
    printf '#!/usr/bin/env bash\necho "%s $*" >> "%s"\n' "${tool}" "${BATS_TEST_TMPDIR}/flatpak.log" \
      > "${BATS_TEST_TMPDIR}/bin/${tool}"
    chmod +x "${BATS_TEST_TMPDIR}/bin/${tool}"
  done
  echo key > "${BATS_TEST_TMPDIR}/key.gpg"
  for name in "Render manifest and build into the OSTree repo" "Render the flatpakref installers"; do
    step=$(yq -r ".runs.steps[] | select(.name == \"${name}\") | .run" \
      "${REPO_ROOT}/.github/actions/publish-flatpak/action.yml")
    [ -n "${step}" ] || return 2
    step=${step//\/tmp\//${BATS_TEST_TMPDIR}/tmp/}
    (cd "${tree}" && PATH="${BATS_TEST_TMPDIR}/bin:${PATH}" VERSION="${1#v}" \
      MANIFEST=packaging/flatpak/io.github.tobocop2.lilbee.yml SHA_LINUX=ab SIZE_LINUX=1 \
      ASSET=lilbee-linux-x86_64 APP_ID=io.github.tobocop2.lilbee REF=lilbee.flatpakref \
      PUBKEY="${BATS_TEST_TMPDIR}/key.gpg" bash -eo pipefail -c "${step}") || return 1
  done
}

@test "the Flatpak is built into the repository that the installer names" {
  local published repo
  flatpak_publish v0.6.900
  # The pages site serves each folder of the clone, so the installer's URL names one.
  published=$(sed -n 's|^Url=https://tobocop2.github.io/flatpak/\(.*\)/$|\1|p' \
    "${BATS_TEST_TMPDIR}/tmp/lilbee.flatpakref")
  [ -n "${published}" ]
  repo="${BATS_TEST_TMPDIR}/tmp/pages/${published}"
  run sed -n 's/^flatpak-builder .* --repo=\([^ ]*\) .*/\1/p' "${BATS_TEST_TMPDIR}/flatpak.log"
  [ "$output" = "${repo}" ] || { echo "built into ${output}, published ${repo}" >&2; return 1; }
  grep -q "^flatpak build-update-repo .* ${repo}\$" "${BATS_TEST_TMPDIR}/flatpak.log"
}

@test "the Flatpak publisher writes the shared repository under the tobocop2 remote" {
  local step ref="${BATS_TEST_TMPDIR}/tmp/lilbee.flatpakref"
  flatpak_publish v0.6.900
  grep -qx 'Url=https://tobocop2.github.io/flatpak/repo/' "${ref}"
  grep -qx 'SuggestRemoteName=tobocop2' "${ref}"
  printf '#!/usr/bin/env bash\necho "$*" >> "%s"\n' "${BATS_TEST_TMPDIR}/git.log" \
    > "${BATS_TEST_TMPDIR}/bin/git"
  chmod +x "${BATS_TEST_TMPDIR}/bin/git"
  step=$(yq -r '.runs.steps[] | select(.name == "Clone the pages repo") | .run' \
    "${REPO_ROOT}/.github/actions/publish-flatpak/action.yml")
  step=${step//\/tmp\//${BATS_TEST_TMPDIR}/tmp/}
  PATH="${BATS_TEST_TMPDIR}/bin:${PATH}" PAGES_TOKEN=x bash -eo pipefail -c "${step}"
  grep -q '^clone https://x-access-token:x@github.com/tobocop2/flatpak.git ' "${BATS_TEST_TMPDIR}/git.log"
}

@test "the install commands add and use the shared Flatpak remote" {
  local file add remotes
  add='flatpak remote-add --if-not-exists tobocop2 https://tobocop2\.github\.io/flatpak/tobocop2\.flatpakrepo'
  for file in docs/install.md site/index.html; do
    grep -qE "${add}([^A-Za-z0-9._/-]|\$)" "${REPO_ROOT}/${file}" || { echo "${file} does not add the remote" >&2; return 1; }
  done
  # Every install of one of the apps names the remote that the command above adds.
  remotes=$(cd "${REPO_ROOT}" && grep -rhoE 'flatpak install( +-[A-Za-z0-9=_-]+)* +[A-Za-z0-9_-]+ +io\.github\.tobocop2' docs site README.md \
    | awk '{ print $(NF - 1) }' | sort -u)
  [ "${remotes}" = tobocop2 ] || { echo "installs name: ${remotes}" >&2; return 1; }
  # A remote added from the old address keeps its name; the guide moves it.
  grep -qF 'flatpak remote-modify --url=https://tobocop2.github.io/flatpak/repo/ lilbee' \
    "${REPO_ROOT}/docs/install.md"
  run grep -rn -e 'flatpak-lilbee' -e 'lilbee\.flatpakrepo' \
    "${REPO_ROOT}/README.md" "${REPO_ROOT}/docs" "${REPO_ROOT}/site" "${REPO_ROOT}/.github"
  [ "$status" = 1 ] || { echo "$output" >&2; return 1; }
}

@test "the published repository gets its empty folders back after the clone" {
  local step folder pages="${BATS_TEST_TMPDIR}/tmp/pages"
  mkdir -p "${BATS_TEST_TMPDIR}/bin"
  # The clone brings the files git can track: the repository's config.
  printf '#!/usr/bin/env bash\n[ "$1" = clone ] && mkdir -p "%s/repo" && touch "%s/repo/config"\nexit 0\n' \
    "${pages}" "${pages}" > "${BATS_TEST_TMPDIR}/bin/git"
  chmod +x "${BATS_TEST_TMPDIR}/bin/git"
  step=$(yq -r '.runs.steps[] | select(.name == "Clone the pages repo") | .run' \
    "${REPO_ROOT}/.github/actions/publish-flatpak/action.yml")
  step=${step//\/tmp\//${BATS_TEST_TMPDIR}/tmp/}
  PATH="${BATS_TEST_TMPDIR}/bin:${PATH}" PAGES_TOKEN=x bash -eo pipefail -c "${step}"
  for folder in refs/remotes refs/mirrors tmp state extensions; do
    [ -d "${pages}/repo/${folder}" ] || { echo "no ${folder}" >&2; return 1; }
  done
}

@test "each Docker image is pushed under the names of its own flavor only" {
  local pair tags
  # "<step>=<tags>", V standing for the version of the release.
  for pair in "default image=V latest " "CUDA image=V-cuda cuda " "ROCm image=V-rocm rocm " \
    "compat CUDA image=V-compat-cuda compat-cuda "; do
    tags=$(yq -r ".jobs.docker.steps[] | select(.name == \"Build & push ${pair%=*}\") | .with.tags" \
      "${WF}/publish-docker.yml" \
      | sed -e 's|^ghcr.io/${{ github.repository_owner }}/lilbee:||' -e 's|${{ steps.info.outputs.version }}|V|' -e '/^$/d' \
      | tr '\n' ' ')
    [ "${tags}" = "${pair#*=}" ] || { echo "${pair%=*}: ${tags}" >&2; return 1; }
  done
  run yq -r '[.jobs.docker.steps[] | select((.uses // "") == "docker/build-push-action*")] | length' \
    "${WF}/publish-docker.yml"
  [ "$output" = 4 ]
}

# The bucket: a bare repository that holds the four stable manifests.
make_bucket() {
  local seed="${BATS_TEST_TMPDIR}/seed" name
  export HOME="${BATS_TEST_TMPDIR}/home" GIT_CONFIG_NOSYSTEM=1
  mkdir -p "${HOME}" "${seed}/bucket" "${BATS_TEST_TMPDIR}/bin"
  for name in lilbee lilbee-cuda lilbee-compat lilbee-compat-cuda; do
    printf '{"version": "0.0.1", "url": "https://x/releases/download/v0.0.1/%s", "hash": "%064d"}\n' \
      "${name}" 0 > "${seed}/bucket/${name}.json"
  done
  cat > "${seed}/bucket/lilbee.json" <<'JSON'
{
    "version": "0.0.1",
    "url": "https://github.com/tobocop2/lilbee/releases/download/v0.0.1/lilbee-windows-x86_64.exe",
    "hash": "0000000000000000000000000000000000000000000000000000000000000000",
    "post_install": ["'cu125' = '0000000000000000000000000000000000000000000000000000000000000000'",
      "'cu124' = '0000000000000000000000000000000000000000000000000000000000000000'"]
}
JSON
  cat > "${seed}/bucket/lilbee-cuda.json" <<'JSON'
{
    "version": "0.0.1",
    "url": "https://github.com/tobocop2/lilbee/releases/download/v0.0.1/lilbee-windows-x86_64-cu125.exe",
    "hash": "0000000000000000000000000000000000000000000000000000000000000000"
}
JSON
  git init -q -b main "${seed}"
  git -C "${seed}" add bucket
  git -C "${seed}" -c user.name=t -c user.email=t@t commit -q -m seed
  git clone -q --bare "${seed}" "${BATS_TEST_TMPDIR}/bucket.git"
  # The workflow runs "python"; a host can have python3 only.
  printf '#!/usr/bin/env bash\nexec python3 "$@"\n' > "${BATS_TEST_TMPDIR}/bin/python"
  chmod +x "${BATS_TEST_TMPDIR}/bin/python"
}

# Run the scoop job's bash steps after the clone, each under its own condition.
publish_scoop() {  # tag
  local tag="$1" wf="${WF}/publish-packages.yml" tree="${BATS_TEST_TMPDIR}/tree-$1"
  local stable count i name condition step
  stable=$(bash "${SCRIPT}" stable "${tag}") stable=${stable#stable=}
  mkdir -p "${tree}"
  cp -R "${REPO_ROOT}/packaging" "${REPO_ROOT}/tools" "${tree}/"
  git clone -q "${BATS_TEST_TMPDIR}/bucket.git" "${tree}/scoop-bucket"
  count=$(yq -r '.jobs.scoop.steps | length' "${wf}")
  for ((i = 0; i < count; i++)); do
    [ "$(yq -r ".jobs.scoop.steps[${i}].shell" "${wf}")" = bash ] || continue
    name=$(yq -r ".jobs.scoop.steps[${i}].name" "${wf}")
    [ "${name}" != "Clone the bucket" ] || continue
    condition=$(yq -r ".jobs.scoop.steps[${i}].if" "${wf}")
    runs_for "${condition}" "${stable}" || continue
    step=$(yq -r ".jobs.scoop.steps[${i}].run" "${wf}")
    (cd "${tree}" && PATH="${BATS_TEST_TMPDIR}/bin:${PATH}" VERSION="${tag#v}" SHA_WINDOWS="$(printf '%064d' 1)" \
      SHA_WINDOWS_CU125="$(printf '%064d' 2)" SHA_WINDOWS_CU124="$(printf '%064d' 3)" \
      bash -eo pipefail -c "${step}") || return 1
  done
}

pushed_files() { git -C "${BATS_TEST_TMPDIR}/bucket.git" diff --name-only HEAD~1 HEAD | tr '\n' ' '; }

bucket_manifest() { git -C "${BATS_TEST_TMPDIR}/bucket.git" show "HEAD:bucket/$1.json"; }

@test "a candidate run writes lilbee-rc.json only, also into a bucket that has none" {
  make_bucket
  publish_scoop v0.6.900rc1
  [ "$(pushed_files)" = "bucket/lilbee-rc.json " ] || { pushed_files >&2; return 1; }
  [ "$(bucket_manifest lilbee-rc | yq -p json -r .version)" = "0.6.900rc1" ]
  [ "$(bucket_manifest lilbee-rc | yq -p json -r '.architecture["64bit"].url')" \
    = "https://github.com/tobocop2/lilbee/releases/download/v0.6.900rc1/lilbee-windows-x86_64.exe#/lilbee.exe" ]
  [ "$(bucket_manifest lilbee-rc | yq -p json -r '.architecture["64bit"].hash')" = "$(printf '%064d' 1)" ]
  # The next candidate updates the manifest that the bucket now has.
  publish_scoop v0.6.900rc2
  [ "$(pushed_files)" = "bucket/lilbee-rc.json " ]
  [ "$(bucket_manifest lilbee-rc | yq -p json -r .version)" = "0.6.900rc2" ]
}

@test "a candidate keeps a field that only the bucket's lilbee-rc.json has" {
  make_bucket
  publish_scoop v0.6.900rc1
  local edit="${BATS_TEST_TMPDIR}/edit"
  git clone -q "${BATS_TEST_TMPDIR}/bucket.git" "${edit}"
  yq -i -p json -o json '.notes = "bucket only"' "${edit}/bucket/lilbee-rc.json"
  git -C "${edit}" -c user.name=t -c user.email=t@t commit -q -m note bucket/lilbee-rc.json
  git -C "${edit}" push -q origin main
  publish_scoop v0.6.900rc2
  [ "$(bucket_manifest lilbee-rc | yq -p json -r .version)" = "0.6.900rc2" ]
  [ "$(bucket_manifest lilbee-rc | yq -p json -r .notes)" = "bucket only" ]
}

@test "a stable run writes the stable manifests and leaves lilbee-rc.json alone" {
  make_bucket
  publish_scoop v0.6.900rc1
  local before
  before=$(bucket_manifest lilbee-rc)
  publish_scoop v0.6.900
  [ "$(pushed_files)" = "bucket/lilbee-cuda.json bucket/lilbee.json " ] || { pushed_files >&2; return 1; }
  [ "$(bucket_manifest lilbee-rc)" = "${before}" ]
}

@test "the candidate smoke test runs the command that the candidate manifest adds" {
  local wf="${WF}/publish-packages.yml" step='.jobs.scoop.steps[] | select(.with["manifest-path"] == "scoop-bucket/bucket/lilbee-rc.json")'
  run yq -r "${step} | .if" "${wf}"
  [ "$output" = "needs.resolve.outputs.stable == 'false'" ] || { echo "$output" >&2; return 1; }
  run yq -r "${step} | .with.command" "${wf}"
  [ "$output" = "$(yq -p json -r '.bin[0][1]' "${REPO_ROOT}/packaging/scoop/lilbee-rc.json")" ]
  [ "$output" = "lilbee-rc" ]
  run yq -r "${step} | .with[\"expected-version\"]" "${wf}"
  [ "$output" = 'lilbee ${{ needs.resolve.outputs.version }}' ]
  # A stable install keeps the action's default command.
  run yq -r '.inputs.command.default' "${REPO_ROOT}/.github/actions/validate-scoop-install/action.yml"
  [ "$output" = "lilbee" ]
  run yq -r '.runs.steps[0].env.COMMAND' "${REPO_ROOT}/.github/actions/validate-scoop-install/action.yml"
  [ "$output" = '${{ inputs.command }}' ]
  run yq -r '.runs.steps[0].run' "${REPO_ROOT}/.github/actions/validate-scoop-install/action.yml"
  [[ "$output" == *'& $env:COMMAND --version'* ]]
}

@test "the scoop job reads the channel decision of its own tag" {
  run yq -r '.jobs.resolve.outputs.stable' "${WF}/publish-packages.yml"
  [ "$output" = '${{ steps.channels.outputs.stable }}' ]
  local step out="${BATS_TEST_TMPDIR}/out"
  step=$(yq -r '.jobs.resolve.steps[] | select(.id == "channels") | .run' "${WF}/publish-packages.yml")
  : > "${out}"
  (cd "${REPO_ROOT}" && TAG=v0.6.900rc1 CHANNELS=all GITHUB_OUTPUT="${out}" bash -eo pipefail -c "${step}")
  grep -qx 'stable=false' "${out}"
  grep -qx 'scoop=true' "${out}"
}

@test "every scoop step after the clone runs for one kind of tag only" {
  run yq -r '.jobs.scoop.steps[] | select(has("name")) | select(.name != "Clone the bucket") | .if' \
    "${WF}/publish-packages.yml"
  [ "${#lines[@]}" -ge 10 ]
  local line
  for line in "${lines[@]}"; do
    [[ "${line}" =~ ^needs\.resolve\.outputs\.stable\ ==\ \'(true|false)\'$ ]] || { echo "${line}" >&2; return 1; }
  done
}

@test "a candidate release without the Windows executable pushes no manifest" {
  local step
  step=$(yq -r '.jobs.scoop.steps[] | select(.name == "Render the candidate manifest") | .run' \
    "${WF}/publish-packages.yml")
  run env VERSION=0.6.900rc1 SHA_WINDOWS= bash -eo pipefail -c "${step}"
  [ "$status" -ne 0 ]
  [[ "$output" == *"lilbee-windows-x86_64.exe missing from release"* ]]
}
