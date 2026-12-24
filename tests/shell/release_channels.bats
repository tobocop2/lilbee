#!/usr/bin/env bats
# scripts/release_channels.sh and the workflows that call it: a release candidate
# reaches testers (PyPI, npm, the GitHub pre-release with the snaps, the Docker rc
# tags and the Flatpak beta repository) and never what a normal install reads.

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

pointers() { bash "${SCRIPT}" pointers "$1" | tr '\n' ' '; }

@test "a final release moves both pointers, a candidate only the tester one, a beta only the normal one" {
  [ "$(pointers v0.6.900)" = "stable=true test=true " ]
  [ "$(pointers v0.6.900rc1)" = "stable=false test=true " ]
  [ "$(pointers v0.6.900rc12)" = "stable=false test=true " ]
  for tag in v0.6.90b694 v0.6.90b420.dev731 v0.6.900rc1.post1; do
    [ "$(pointers "${tag}")" = "stable=true test=false " ] || { echo "${tag}" >&2; return 1; }
  done
}

@test "channels all publishes npm and the snap for a candidate, and everything otherwise" {
  [ "$(packages v0.6.900rc1 all)" = "homebrew=false aur=false nix=false snap=true scoop=false npm=true " ]
  [ "$(packages v0.6.900rc1 snap)" = "homebrew=false aur=false nix=false snap=true scoop=false npm=false " ]
  [ "$(packages v0.6.900 ALL)" = "homebrew=true aur=true nix=true snap=true scoop=true npm=true " ]
  [ "$(packages v0.6.90b694 homebrew,nix)" = "homebrew=true aur=false nix=true snap=false scoop=false npm=false " ]
  [ "$(packages v0.6.900rc1 npm)" = "homebrew=false aur=false nix=false snap=false scoop=false npm=true " ]
}

@test "naming an excluded channel for a candidate fails and says where it goes" {
  for channel in homebrew aur nix scoop; do
    run bash "${SCRIPT}" packages v0.6.900rc1 "npm,${channel}"
    [ "$status" -eq 1 ]
    [[ "$output" == *"release candidate, which goes to PyPI, npm, a GitHub pre-release with the snaps, the Docker rc tags and the Flatpak beta repository only. ${channel} takes"* ]]
  done
}

off_scheme() { bash "${SCRIPT}" off-scheme "$1"; }

@test "a tag that holds rc in any case and is not a candidate is off the scheme" {
  for tag in v0.6.900rc1.post1 v0.6.900-rc1 v0.6.900RC1 v0.6.900Rc1 v0.6.900rc; do
    [ "$(off_scheme "${tag}")" = "off_scheme=true" ] || { echo "${tag}" >&2; return 1; }
  done
  for tag in v0.6.900rc1 0.6.900rc12 v0.6.900 v0.6.90b694 v0.6.90b420.dev731; do
    [ "$(off_scheme "${tag}")" = "off_scheme=false" ] || { echo "${tag}" >&2; return 1; }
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
    [ "$(scheme_output "${file}" "${steps}" v0.6.900rc1.post1)" = "off_scheme=true" ]
    [ "$(scheme_output "${file}" "${steps}" v0.6.900rc1)" = "off_scheme=false" ]
    run yq -r "${steps}[] | select(.id == \"scheme\") | .env.TAG" "${REPO_ROOT}/.github/${file}"
    [ "$output" = "${tag}" ] || { echo "${file}: ${output}" >&2; return 1; }
  done
  for file in release-candidate verify-release; do
    run yq -r '.jobs.resolve.outputs.off_scheme' "${WF}/${file}.yml"
    [ "$output" = '${{ steps.scheme.outputs.off_scheme }}' ] || { echo "${file}: ${output}" >&2; return 1; }
  done
}

# Run the Docker workflow's own tag step: prints its step outputs.
docker_outputs() {  # tag
  local step out="${BATS_TEST_TMPDIR}/docker-$1"
  step=$(yq -r '.jobs.docker.steps[] | select(.id == "info") | .run' "${WF}/publish-docker.yml")
  [ -n "${step}" ] || return 2
  : > "${out}"
  (cd "${REPO_ROOT}" && TAG="$1" VARIANT="" GITHUB_REPOSITORY_OWNER=o GITHUB_OUTPUT="${out}" \
    bash -eo pipefail -c "${step}")
  cat "${out}"
}

# The names one flavor's image is pushed under, and the one it calls itself by.
docker_flavor() {  # outputs key
  local names baked
  names=$(sed -n "/^$2_tags<<END\$/,/^END\$/p" <<< "$1" | sed '1d;$d;s|^ghcr.io/o/lilbee:||' | tr '\n' ' ')
  baked=$(sed -n "s/^$2_image_tag=//p" <<< "$1")
  echo "${names}| ${baked}"
}

@test "a candidate image gets its version and the rc tag, never the tag a plain pull reads" {
  outputs=$(docker_outputs v0.6.900rc1)
  [ "$(docker_flavor "${outputs}" default)" = "0.6.900rc1 rc | rc" ]
  [ "$(docker_flavor "${outputs}" cuda)" = "0.6.900rc1-cuda rc-cuda | rc-cuda" ]
  [ "$(docker_flavor "${outputs}" rocm)" = "0.6.900rc1-rocm rc-rocm | rc-rocm" ]
  [ "$(docker_flavor "${outputs}" compat_cuda)" = "0.6.900rc1-compat-cuda rc-compat-cuda | rc-compat-cuda" ]
  [ "$(docker_flavor "$(docker_outputs v0.6.900rc12)" default)" = "0.6.900rc12 rc | rc" ]
}

@test "each decision step reads the tag it was given, and the Flatpak steps read the decision" {
  for pair in publish-docker.yml=docker:info publish-packages.yml=resolve:channels \
    publish-cuda-packages.yml=resolve:channels publish-rocm-packages.yml=resolve:channels \
    publish-compat-packages.yml=resolve:channels publish-compat-cuda-packages.yml=resolve:channels; do
    target="${pair#*=}"
    run yq -r ".jobs.${target%:*}.steps[] | select(.id == \"${target#*:}\") | .env.TAG" "${WF}/${pair%=*}"
    [ "$output" = '${{ inputs.tag }}' ] || { echo "${pair}: ${output}" >&2; return 1; }
  done
  action="${REPO_ROOT}/.github/actions/publish-flatpak/action.yml"
  run yq -r '.runs.steps[] | select(.id == "repos") | .env.TAG' "${action}"
  [ "$output" = '${{ inputs.tag }}' ]
  for name in "Render manifest and build into the OSTree repos" "Render the flatpakref installers"; do
    run yq -r ".runs.steps[] | select(.name == \"${name}\") | .env.TARGETS" "${action}"
    [ "$output" = '${{ steps.repos.outputs.targets }}' ] || { echo "${name}: ${output}" >&2; return 1; }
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

@test "a final image moves the normal tag and the rc tag" {
  outputs=$(docker_outputs v0.6.900)
  [ "$(docker_flavor "${outputs}" default)" = "0.6.900 latest rc | latest" ]
  [ "$(docker_flavor "${outputs}" cuda)" = "0.6.900-cuda cuda rc-cuda | cuda" ]
  [ "$(docker_flavor "${outputs}" rocm)" = "0.6.900-rocm rocm rc-rocm | rocm" ]
  [ "$(docker_flavor "${outputs}" compat_cuda)" = "0.6.900-compat-cuda compat-cuda rc-compat-cuda | compat-cuda" ]
}

@test "a beta image leaves the rc tag where it is" {
  outputs=$(docker_outputs v0.6.90b694)
  [ "$(docker_flavor "${outputs}" default)" = "0.6.90b694 latest | latest" ]
  [ "$(docker_flavor "${outputs}" cuda)" = "0.6.90b694-cuda cuda | cuda" ]
  [ "$(docker_flavor "${outputs}" rocm)" = "0.6.90b694-rocm rocm | rocm" ]
  [ "$(docker_flavor "${outputs}" compat_cuda)" = "0.6.90b694-compat-cuda compat-cuda | compat-cuda" ]
}

@test "each Docker build step pushes the tags and bakes the name of its own flavor" {
  for pair in "default image:default" "CUDA image:cuda" "ROCm image:rocm" "compat CUDA image:compat_cuda"; do
    step=".jobs.docker.steps[] | select(.name == \"Build & push ${pair%:*}\") | .with"
    run yq -r "${step}.tags" "${WF}/publish-docker.yml"
    [ "$output" = "\${{ steps.info.outputs.${pair#*:}_tags }}" ] || { echo "${pair}: ${output}" >&2; return 1; }
    run yq -r "${step}[\"build-args\"]" "${WF}/publish-docker.yml"
    [[ "$output" == *"IMAGE_TAG=\${{ steps.info.outputs.${pair#*:}_image_tag }}"* ]] \
      || { echo "${pair}: ${output}" >&2; return 1; }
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

# Run the Flatpak action's repository steps against stubbed flatpak tools, with
# /tmp moved under the test directory.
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
  : > "${BATS_TEST_TMPDIR}/flatpak.log"
  : > "${BATS_TEST_TMPDIR}/outputs"
  echo key > "${BATS_TEST_TMPDIR}/key.gpg"
  for name in "Resolve the target repositories" "Render manifest and build into the OSTree repos" \
    "Render the flatpakref installers"; do
    step=$(yq -r ".runs.steps[] | select(.name == \"${name}\") | .run" \
      "${REPO_ROOT}/.github/actions/publish-flatpak/action.yml")
    [ -n "${step}" ] || return 2
    step=${step//\/tmp\//${BATS_TEST_TMPDIR}/tmp/}
    (cd "${tree}" && PATH="${BATS_TEST_TMPDIR}/bin:${PATH}" TAG="$1" VERSION="${1#v}" \
      TARGETS="$(sed -n 's/^targets=//p' "${BATS_TEST_TMPDIR}/outputs")" \
      MANIFEST=packaging/flatpak/io.github.tobocop2.lilbee.yml SHA_LINUX=ab SIZE_LINUX=1 \
      ASSET=lilbee-linux-x86_64 APP_ID=io.github.tobocop2.lilbee REF=lilbee.flatpakref \
      PUBKEY="${BATS_TEST_TMPDIR}/key.gpg" GITHUB_OUTPUT="${BATS_TEST_TMPDIR}/outputs" \
      bash -eo pipefail -c "${step}") || return 1
  done
}

# "<repo> <branch>" for every build, in order, then every repo whose summary was rewritten.
built() {
  sed -n 's/^flatpak-builder .*--default-branch=\([a-z]*\) --repo=[^ ]*\/pages\/\([a-z-]*\) .*/\2 \1/p' \
    "${BATS_TEST_TMPDIR}/flatpak.log" | tr '\n' ','
}
summarised() {
  sed -n 's/^flatpak build-update-repo .*\/pages\/\([a-z-]*\)$/\1/p' "${BATS_TEST_TMPDIR}/flatpak.log" | tr '\n' ','
}
installer() { grep -E '^(Branch|Url|SuggestRemoteName)=' "${BATS_TEST_TMPDIR}/tmp/lilbee.flatpakref" | tr '\n' ' '; }

@test "both published repositories get their empty directories back after the clone" {
  local step pages="${BATS_TEST_TMPDIR}/tmp/pages"
  mkdir -p "${BATS_TEST_TMPDIR}/bin"
  # The clone brings the files git can track: each repository's config.
  printf '#!/usr/bin/env bash\n[ "$1" = clone ] && mkdir -p "%s/repo" "%s/repo-beta" && touch "%s/repo/config" "%s/repo-beta/config"\nexit 0\n' \
    "${pages}" "${pages}" "${pages}" "${pages}" > "${BATS_TEST_TMPDIR}/bin/git"
  chmod +x "${BATS_TEST_TMPDIR}/bin/git"
  step=$(yq -r '.runs.steps[] | select(.name == "Clone the pages repo") | .run' \
    "${REPO_ROOT}/.github/actions/publish-flatpak/action.yml")
  step=${step//\/tmp\//${BATS_TEST_TMPDIR}/tmp/}
  PATH="${BATS_TEST_TMPDIR}/bin:${PATH}" PAGES_TOKEN=x bash -eo pipefail -c "${step}"
  for repo in repo repo-beta; do
    [ -d "${pages}/${repo}/refs/remotes" ] || { echo "${repo}" >&2; return 1; }
  done
}

@test "a candidate is built into the beta repository only, and its installer names it" {
  flatpak_publish v0.6.900rc1
  [ "$(built)" = "repo-beta beta," ]
  [ "$(summarised)" = "repo-beta," ]
  [ "$(installer)" = "Branch=beta Url=https://tobocop2.github.io/flatpak-lilbee/repo-beta/ SuggestRemoteName=lilbee-beta " ]
}

@test "a final release is built into both repositories, and its installer names the normal one" {
  flatpak_publish v0.6.900
  [ "$(built)" = "repo master,repo-beta beta," ]
  [ "$(summarised)" = "repo,repo-beta," ]
  [ "$(installer)" = "Branch=master Url=https://tobocop2.github.io/flatpak-lilbee/repo/ SuggestRemoteName=lilbee " ]
}

@test "a beta is built into the normal repository only" {
  flatpak_publish v0.6.90b694
  [ "$(built)" = "repo master," ]
  [ "$(summarised)" = "repo," ]
  [ "$(installer)" = "Branch=master Url=https://tobocop2.github.io/flatpak-lilbee/repo/ SuggestRemoteName=lilbee " ]
}

@test "every packaging channel job waits for the channel decision" {
  for channel in homebrew aur snap scoop npm; do
    run yq -r ".jobs.${channel}.if" "${WF}/publish-packages.yml"
    [ "$output" = "needs.resolve.outputs.${channel} == 'true'" ]
  done
  run yq -r '.jobs["nix-flake"].if' "${WF}/publish-packages.yml"
  [ "$output" = "needs.resolve.outputs.nix == 'true'" ]
}

@test "no publisher refuses a candidate" {
  local seen=0
  for workflow in "${WF}"/publish*.yml; do
    seen=$((seen + 1))
    run grep -n 'require-final' "${workflow}"
    [ "$status" -eq 1 ] || { echo "${workflow}: ${output}" >&2; return 1; }
  done
  [ "${seen}" -ge 8 ]
}

@test "a candidate starts every publisher, and an off-scheme rc tag only the ones that took it" {
  for job in dispatch-cuda dispatch-rocm dispatch-compat dispatch-compat-cuda; do
    run yq -r ".jobs.${job}.if" "${WF}/release-candidate.yml"
    [ "$output" = "github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v') && needs.resolve.outputs.off_scheme != 'true'" ] \
      || { echo "${job}: ${output}" >&2; return 1; }
  done
  action="${REPO_ROOT}/.github/actions/fanout-packaging/action.yml"
  for name in "Trigger Publish Docker Image" "Trigger Publish Flatpak"; do
    run yq -r ".runs.steps[] | select(.name == \"${name}\") | .if" "${action}"
    [ "$output" = "steps.scheme.outputs.off_scheme != 'true'" ] || { echo "${name}: ${output}" >&2; return 1; }
  done
  run yq -r '.runs.steps[] | select(.name == "Trigger Publish Packages") | .if' "${action}"
  [ "$output" = "null" ]
}

@test "verify-release checks a candidate's channel artifacts and never marks it latest" {
  run yq -r '.jobs.promote.if' "${WF}/verify-release.yml"
  [ "$output" = "github.event_name == 'workflow_run' && !contains(needs.resolve.outputs.tag, 'rc')" ]
  run yq -r '.jobs["verify-channel-assets"].if' "${WF}/verify-release.yml"
  [ "$output" = "needs.resolve.outputs.off_scheme != 'true'" ]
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
