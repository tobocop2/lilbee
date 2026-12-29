#!/usr/bin/env bats
# scripts/require_tag_commit.sh, and every step that changes a release after it:
# a run of another commit than the tag's changes nothing.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/scripts/require_tag_commit.sh"
  FIXTURE="${BATS_TEST_TMPDIR}/fx"
  TREE="${BATS_TEST_TMPDIR}/tree"
  mkdir -p "${FIXTURE}/bin" "${FIXTURE}/releases" "${FIXTURE}/assets/v1.2.3" "${TREE}/dist" \
    "${TREE}/workflow-scripts" "${TREE}/engine/rocblas/library" "${BATS_TEST_TMPDIR}/tmp/pages"
  cp "${BATS_TEST_DIRNAME}/stubs/gh-candidate" "${FIXTURE}/bin/gh"
  # A git that changes nothing and always has a staged change.
  printf '#!/bin/sh\necho "git-$1" >> "${FIXTURE}/actions.log"\n[ "$*" != "diff --cached --quiet" ]\n' \
    > "${FIXTURE}/bin/git"
  chmod +x "${FIXTURE}/bin/gh" "${FIXTURE}/bin/git"
  cp -R "${REPO_ROOT}/scripts" "${REPO_ROOT}/.github" "${TREE}/"
  cp -R "${REPO_ROOT}/scripts" "${TREE}/workflow-scripts/"
  : > "${FIXTURE}/actions.log"
  : > "${FIXTURE}/releases/v1.2.3"
  : > "${TREE}/x"
  : > "${TREE}/dist/x"
  : > "${TREE}/dist/x.whl"
  : > "${BATS_TEST_TMPDIR}/tmp/x"
  : > "${TREE}/engine/rocblas/library/TensileLibrary_lazy_gfx900.dat"
  tag_at aaa
  record aaa
}

tag_at() { echo "$1" > "${FIXTURE}/tag_commit"; }  # commit

record() { : > "${FIXTURE}/assets/v1.2.3/source-commit-$1.txt"; }  # commit

require() {  # [commit]
  PATH="${FIXTURE}/bin:${PATH}" FIXTURE="${FIXTURE}" bash "${SCRIPT}" v1.2.3 o/r "$@"
}

@test "the commit of the tag and of the record is printed" {
  run require aaa
  [ "$status" -eq 0 ]
  [ "${lines[-1]}" = aaa ]
  run require
  [ "${lines[-1]}" = aaa ]
}

@test "a run of another commit than the tag's is refused" {
  tag_at bbb
  run require aaa
  [ "$status" -eq 1 ]
  [[ "$output" == *"v1.2.3 is at bbb and this run has the files of aaa"* ]]
}

@test "a release that records another commit is refused" {
  tag_at bbb
  run require
  [ "$status" -eq 1 ]
  [[ "$output" == *"the release holds the files of another commit"* ]]
  run require bbb
  [ "$status" -eq 1 ]
}

@test "a record of another commit beside the tag's is refused, in each order" {
  local other
  for other in 000 zzz; do
    record "${other}"
    run require aaa
    [ "$status" -eq 1 ] || { echo "${other}: ${output}" >&2; return 1; }
    mv "${FIXTURE}/assets/v1.2.3/source-commit-${other}.txt" "${BATS_TEST_TMPDIR}/gone-${other}"
  done
}

@test "a name that only holds a record name is not a record" {
  : > "${FIXTURE}/assets/v1.2.3/old-source-commit-bbb.txt"
  : > "${FIXTURE}/assets/v1.2.3/source-commit-bbb.txt.sha256"
  run require aaa
  [ "$status" -eq 0 ]
}

@test "a release with no record passes" {
  : > "${FIXTURE}/assets/v1.2.3/lilbee-linux-x86_64"
  mv "${FIXTURE}/assets/v1.2.3/source-commit-aaa.txt" "${BATS_TEST_TMPDIR}/gone"
  run require aaa
  [ "$status" -eq 0 ]
}

@test "a release that does not exist yet passes" {
  mv "${FIXTURE}/releases/v1.2.3" "${BATS_TEST_TMPDIR}/gone"
  run require aaa
  [ "$status" -eq 0 ]
}

@test "a release that cannot be read is refused" {
  printf '#!/usr/bin/env bash\n[ "$1" = api ] && { echo aaa; exit 0; }\necho "HTTP 502" >&2\nexit 1\n' \
    > "${FIXTURE}/bin/gh"
  run require aaa
  [ "$status" -eq 1 ]
  [[ "$output" == *"cannot read the release v1.2.3"* ]]
}

@test "a tag whose commit cannot be read is refused" {
  mv "${FIXTURE}/tag_commit" "${BATS_TEST_TMPDIR}/gone"
  run require aaa
  [ "$status" -eq 1 ]
  [[ "$output" == *"cannot tell which commit v1.2.3 names"* ]]
}

# Every step that uploads to a release, or that stands before an action or a
# command that does, as "file<TAB>steps path<TAB>index".
writing_steps() {
  local file path i count run
  for file in "${REPO_ROOT}"/.github/workflows/*.yml "${REPO_ROOT}"/.github/actions/*/action.yml; do
    [ "${file##*/}" = warm-ci-models.yml ] && continue
    for path in $(yq -r '(.jobs // {}) | keys | .[] | ".jobs[\"" + . + "\"].steps"' "${file}") \
      $(yq -r 'select(.runs.steps) | ".runs.steps"' "${file}"); do
      count=$(yq -r "(${path} // []) | length" "${file}")
      for ((i = 0; i < count; i++)); do
        run=$(yq -r "${path}[$i] | select((.id // \"\") != \"info\") | .run // \"\"" "${file}")
        case "${run}" in
          *"gh release upload"* | *require_tag_commit.sh*)
            printf '%s\t%s\t%s\n' "${file#"${REPO_ROOT}"/}" "${path}" "$i" ;;
        esac
      done
    done
  done
}

run_step() {  # file steps-path index commit-the-run-built
  local step
  step=$(yq -r "$2[$3].run" "${TREE}/$1")
  step=$(printf '%s' "${step}" | sed -E 's/\$\{\{[^}]*\}\}/x/g')
  step=${step//\/tmp\//${BATS_TEST_TMPDIR}/tmp/}
  (cd "${TREE}" && PATH="${FIXTURE}/bin:${PATH}" FIXTURE="${FIXTURE}" TAG=v1.2.3 REF=x RUN_ID=7 \
    GITHUB_REPOSITORY=o/r GH_REPO=o/r GITHUB_SHA="$4" BUILT="$4" COMMIT="$4" ROCM_ASSET=x VERSION=1.2.3 \
    ENGINE_BIN_DIR=engine GITHUB_OUTPUT="${BATS_TEST_TMPDIR}/out" bash -eo pipefail -c "${step}")
}

@test "every step that changes a release stops when the tag has moved" {
  local file path i count=0
  echo aaa > "${FIXTURE}/run_commit"
  while IFS=$'\t' read -r file path i; do
    tag_at aaa
    run run_step "${file}" "${path}" "$i" aaa
    [ "$status" -eq 0 ] || { echo "control ${file} ${path}[$i]: ${output}" >&2; return 1; }
    : > "${FIXTURE}/actions.log"
    tag_at bbb
    run run_step "${file}" "${path}" "$i" aaa
    [ "$status" -ne 0 ] || { echo "not stopped: ${file} ${path}[$i]" >&2; return 1; }
    [[ "$output" == *"require_tag_commit: v1.2.3 is at bbb"* ]] \
      || { echo "${file} ${path}[$i]: ${output}" >&2; return 1; }
    ! grep -qE '^(upload |git-push$)' "${FIXTURE}/actions.log" || { echo "wrote: ${file}" >&2; return 1; }
    # The new run has written its record: only the run's commit can refuse.
    mv "${FIXTURE}/assets/v1.2.3/source-commit-aaa.txt" "${BATS_TEST_TMPDIR}/old-record"
    record bbb
    run run_step "${file}" "${path}" "$i" aaa
    [[ "$status" -ne 0 && "$output" == *"this run has the files of aaa"* ]] \
      || { echo "old run passed: ${file} ${path}[$i]: ${output}" >&2; return 1; }
    mv "${FIXTURE}/assets/v1.2.3/source-commit-bbb.txt" "${BATS_TEST_TMPDIR}/new-record"
    record aaa
    count=$((count + 1))
  done <<< "$(writing_steps)"
  [ "${count}" -eq 19 ] || { echo "found ${count} steps" >&2; return 1; }
}

@test "every action that attaches files or promotes follows a commit check" {
  local file path i count found=0
  for file in "${REPO_ROOT}"/.github/workflows/*.yml "${REPO_ROOT}"/.github/actions/*/action.yml; do
    [ "${file##*/}" = warm-ci-models.yml ] && continue
    for path in $(yq -r '(.jobs // {}) | keys | .[] | ".jobs[\"" + . + "\"].steps"' "${file}") \
      $(yq -r 'select(.runs.steps) | ".runs.steps"' "${file}"); do
      count=$(yq -r "(${path} // []) | length" "${file}")
      for ((i = 0; i < count; i++)); do
        [[ "$(yq -r "${path}[$i] | (.uses // \"\") + \" \" + (.run // \"\")" "${file}")" \
          =~ ^softprops/|--latest ]] || continue
        found=$((found + 1))
        [[ "$(yq -r "${path}[$((i - 1))].run // \"\"" "${file}")" == *require_tag_commit.sh* ]] \
          || { echo "${file##*/} ${path}[$i]" >&2; return 1; }
      done
    done
  done
  [ "${found}" -eq 6 ] || { echo "found ${found}" >&2; return 1; }
}

SNAP_WORKFLOWS="publish-packages publish-cuda-packages publish-rocm-packages publish-compat-packages
  publish-compat-cuda-packages"

@test "a publisher stops before it reads a release that records another commit" {
  local wf step asset
  tag_at bbb
  for asset in "" -cu125 -rocm; do : > "${FIXTURE}/assets/v1.2.3/lilbee-linux-x86_64${asset}"; done
  for asset in "" -cu124; do : > "${FIXTURE}/assets/v1.2.3/lilbee-compat-linux-x86_64${asset}"; done
  for wf in ${SNAP_WORKFLOWS} publish-flatpak; do
    step=$(yq -r '.jobs.resolve.steps[] | select(.id == "info") | .run' "${REPO_ROOT}/.github/workflows/${wf}.yml")
    step=${step//\/tmp\//${BATS_TEST_TMPDIR}/tmp/}
    run env PATH="${FIXTURE}/bin:${PATH}" FIXTURE="${FIXTURE}" TAG=v1.2.3 REPO=o/r \
      GITHUB_REPOSITORY=o/r WAIT_MINUTES=0 ROCM_ASSET=lilbee-linux-x86_64-rocm \
      GITHUB_OUTPUT="${BATS_TEST_TMPDIR}/out" bash -c "cd '${TREE}' && ${step}"
    [ "$status" -ne 0 ] || { echo "not stopped: ${wf}" >&2; return 1; }
    [[ "$output" == *"require_tag_commit: v1.2.3 is at bbb"* ]] || { echo "${wf}: ${output}" >&2; return 1; }
  done
}

@test "each upload gets the commit that was checked when the release was read" {
  local wf file
  for wf in ${SNAP_WORKFLOWS} publish-flatpak; do
    file="${REPO_ROOT}/.github/workflows/${wf}.yml"
    [ "$(yq -r '.jobs.resolve.outputs.commit' "${file}")" = '${{ steps.info.outputs.commit }}' ]
  done
  for wf in ${SNAP_WORKFLOWS}; do
    run yq -r '.jobs.snap.steps[] | select(.name == "Attach to release") | .env.COMMIT' \
      "${REPO_ROOT}/.github/workflows/${wf}.yml"
    [ "$output" = '${{ needs.resolve.outputs.commit }}' ] || { echo "${wf}: ${output}" >&2; return 1; }
  done
  run yq -r '.jobs.publish.steps[-1].with.commit' "${REPO_ROOT}/.github/workflows/publish-flatpak.yml"
  [ "$output" = '${{ needs.resolve.outputs.commit }}' ]
  run yq -r '.runs.steps[-1].env.COMMIT' "${REPO_ROOT}/.github/actions/publish-flatpak/action.yml"
  [ "$output" = '${{ inputs.commit }}' ]
  run yq -r '.runs.steps[] | select(.name == "Push the pages repo") | .env.COMMIT + " " + .env.TAG' \
    "${REPO_ROOT}/.github/actions/publish-flatpak/action.yml"
  [ "$output" = '${{ inputs.commit }} ${{ inputs.tag }}' ]
}

@test "the verification checks the commit its candidate built, and the promotion the same one" {
  local file="${REPO_ROOT}/.github/workflows/verify-release.yml"
  run yq -r '.jobs.resolve.steps[] | select(.id == "commit") | .env.BUILT' "${file}"
  [ "$output" = '${{ github.event.workflow_run.head_sha }}' ]
  [ "$(yq -r '.jobs.resolve.outputs.commit' "${file}")" = '${{ steps.commit.outputs.commit }}' ]
  run yq -r '.jobs.promote.steps[] | select(.name == "The tag still names the verified commit") | .env.COMMIT' "${file}"
  [ "$output" = '${{ needs.resolve.outputs.commit }}' ]
}

@test "a GPU or old-Mac cell checks the commit it built" {
  local wf file
  for wf in build-gpu-executables build-oldmac-executables; do
    file="${REPO_ROOT}/.github/workflows/${wf}.yml"
    run yq -r '[.jobs.build.steps[].env.BUILT // "" | select(. != "")] | unique | join(",")' "${file}"
    [ "$output" = '${{ needs.plan.outputs.commit || github.sha }}' ] || { echo "${wf}: ${output}" >&2; return 1; }
    run yq -r '.jobs.plan.steps[] | select(.id == "commit") | .env.REF' "${file}"
    [ "$output" = '${{ inputs.ref || inputs.tag }}' ]
    # The script comes from the workflow's commit: an older tag has none.
    run yq -r '.jobs.build.steps[] | select(.with.path == "workflow-scripts")
      | .with.ref + " " + .with."sparse-checkout" + " " + .if' "${file}"
    [ "$output" = "\${{ github.sha }} scripts/require_tag_commit.sh inputs.release_tag != '' || inputs.tag != ''" ] \
      || { echo "${wf}: ${output}" >&2; return 1; }
  done
}

# Every step of every workflow and action, as "file<TAB>steps path<TAB>index".
every_step() {
  local file path i count
  for file in "${REPO_ROOT}"/.github/workflows/*.yml "${REPO_ROOT}"/.github/actions/*/action.yml; do
    for path in $(yq -r '(.jobs // {}) | keys | .[] | ".jobs[\"" + . + "\"].steps"' "${file}") \
      $(yq -r 'select(.runs.steps) | ".runs.steps"' "${file}"); do
      count=$(yq -r "(${path} // []) | length" "${file}")
      for ((i = 0; i < count; i++)); do
        printf '%s\t%s\t%s\n' "${file}" "${path}" "$i"
      done
    done
  done
}

@test "no step swallows a failed commit check" {
  local file path i found=0
  while IFS=$'\t' read -r file path i; do
    [[ "$(yq -r "${path}[$i].run // \"\"" "${file}")" == *require_tag_commit.sh* ]] || continue
    found=$((found + 1))
    [ "$(yq -r "${path}[$i] | has(\"continue-on-error\")" "${file}")" = false ] \
      || { echo "${file##*/} ${path}[$i]" >&2; return 1; }
  done <<< "$(every_step)"
  [ "${found}" -eq 25 ] || { echo "found ${found}" >&2; return 1; }
}

@test "the checksums are written after the commit check of their job" {
  local file path i run checked="" found=0
  while IFS=$'\t' read -r file path i; do
    run=$(yq -r "${path}[$i].run // \"\"" "${file}")
    [[ "${run}" != *require_tag_commit.sh* ]] || checked="${file} ${path}"
    [[ "${run}" == *write_release_sums.sh* ]] || continue
    found=$((found + 1))
    [ "${checked}" = "${file} ${path}" ] || { echo "no check before ${file##*/} ${path}[$i]" >&2; return 1; }
  done <<< "$(every_step)"
  [ "${found}" -eq 1 ] || { echo "found ${found}" >&2; return 1; }
}

@test "the flatpak repository is not pushed when the tag has moved" {
  local file=".github/actions/publish-flatpak/action.yml" i
  i=$(yq -r '.runs.steps | to_entries | .[] | select(.value.name == "Push the pages repo") | .key' "${TREE}/${file}")
  run run_step "${file}" .runs.steps "$i" aaa
  [ "$status" -eq 0 ] || { echo "control: ${output}" >&2; return 1; }
  grep -qx 'git-push' "${FIXTURE}/actions.log"
  : > "${FIXTURE}/actions.log"
  tag_at bbb
  run run_step "${file}" .runs.steps "$i" aaa
  [ "$status" -ne 0 ]
  [[ "$output" == *"require_tag_commit: v1.2.3 is at bbb"* ]]
  ! grep -qx 'git-push' "${FIXTURE}/actions.log"
}

@test "a manual promotion stops when the tag has moved" {
  local calls="${BATS_TEST_TMPDIR}/calls.log"
  mv "${FIXTURE}/bin/gh" "${FIXTURE}/bin/gh-release"
  printf '#!/bin/sh\necho "$*" >> "%s"\n[ "$1 $2" != "run list" ] || { echo 1; exit 0; }\nexec "%s" "$@"\n' \
    "${calls}" "${FIXTURE}/bin/gh-release" > "${FIXTURE}/bin/gh"
  chmod +x "${FIXTURE}/bin/gh"
  tag_at bbb
  run env PATH="${FIXTURE}/bin:${PATH}" FIXTURE="${FIXTURE}" make -C "${REPO_ROOT}" release-promote TAG=v1.2.3
  [ "$status" -ne 0 ]
  [[ "$output" == *"require_tag_commit: v1.2.3 is at bbb and the release holds"* ]] || { echo "${output}" >&2; return 1; }
  ! grep -qE '^(release (edit|upload)|workflow run) ' "${calls}"
}
