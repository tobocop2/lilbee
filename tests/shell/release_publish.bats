#!/usr/bin/env bats
# scripts/resolve_rc_run.sh and its call sites against the stubbed gh.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/scripts/resolve_rc_run.sh"
  FIXTURE="${BATS_TEST_TMPDIR}/fx"
  mkdir -p "${FIXTURE}/runs" "${FIXTURE}/views" "${FIXTURE}/bin"
  : > "${FIXTURE}/actions.log"
  cp "${BATS_TEST_DIRNAME}/stubs/gh" "${FIXTURE}/bin/gh"
  chmod +x "${FIXTURE}/bin/gh"
}

resolve() {  # RC_RUN_ID may be set by the caller
  FIXTURE="${FIXTURE}" GH_TOKEN=stub REPO=tobocop2/lilbee TAG=v1.0.0 SHA=good \
  PATH="${FIXTURE}/bin:${PATH}" bash "${SCRIPT}"
}

runs() {  # the release-candidate list the stub serves
  printf '%s\n' "$1" > "${FIXTURE}/runs/release-candidate.yml.json"
}

explicit_run() {  # id head-sha conclusion workflow-name event
  printf '{"headSha":"%s","conclusion":"%s","workflowName":"%s","event":"%s"}\n' "$2" "$3" "$4" "$5" \
    > "${FIXTURE}/views/$1.json"
}

@test "the newest run by creation time wins" {
  runs '[{"databaseId":2,"createdAt":"2026-09-21T23:38:52Z","conclusion":"success","headSha":"good"},
         {"databaseId":1,"createdAt":"2026-09-21T22:05:08Z","conclusion":"success","headSha":"good"}]'
  run resolve
  [ "$status" -eq 0 ]
  [ "$output" = "2" ]
}

@test "a run of another commit loses even when it is newest" {
  runs '[{"databaseId":1,"createdAt":"2026-09-21T22:05:08Z","conclusion":"success","headSha":"good"},
         {"databaseId":2,"createdAt":"2026-09-21T23:38:52Z","conclusion":"success","headSha":"stale"}]'
  run resolve
  [ "$status" -eq 0 ]
  [ "$output" = "1" ]
}

@test "a cancelled run is never picked" {
  runs '[{"databaseId":1,"createdAt":"2026-09-21T22:05:08Z","conclusion":"success","headSha":"good"},
         {"databaseId":2,"createdAt":"2026-09-21T23:38:52Z","conclusion":"cancelled","headSha":"good"}]'
  run resolve
  [ "$status" -eq 0 ]
  [ "$output" = "1" ]
}

@test "no run of the tag commit is a refusal" {
  runs '[{"databaseId":2,"createdAt":"2026-09-21T23:38:52Z","conclusion":"success","headSha":"stale"}]'
  run resolve
  [ "$status" -eq 1 ]
  [[ "$output" == *"no uncancelled 'Release candidate' run"* ]]
}

@test "an explicit run that built another commit is refused" {
  explicit_run 7 stale success "Release candidate" push
  RC_RUN_ID=7 run resolve
  [ "$status" -eq 1 ]
  [[ "$output" == *"refusing to publish a different commit"* ]]
}

@test "an explicit cancelled run is refused" {
  explicit_run 7 good cancelled "Release candidate" push
  RC_RUN_ID=7 run resolve
  [ "$status" -eq 1 ]
  [[ "$output" == *"was cancelled"* ]]
}

@test "an explicit run of the tag commit is used" {
  explicit_run 7 good failure "Release candidate" push
  RC_RUN_ID=7 run resolve
  [ "$status" -eq 0 ]
  [ "$output" = "7" ]
}

@test "an explicit run of another workflow is refused even at the tag commit" {
  explicit_run 7 good success "CI" push
  RC_RUN_ID=7 run resolve
  [ "$status" -eq 1 ]
  [[ "$output" == *"is not a 'Release candidate' run"* ]]
}

@test "an explicit release-candidate run that was not a push run is refused" {
  explicit_run 7 good success "Release candidate" workflow_dispatch
  RC_RUN_ID=7 run resolve
  [ "$status" -eq 1 ]
  [[ "$output" == *"was started by workflow_dispatch, not by a tag push"* ]]
}

@test "publish.yml resolves the run through the script" {
  run yq -r '.jobs.guard.steps[] | select(.id == "resolve") | .run' "${REPO_ROOT}/.github/workflows/publish.yml"
  [ "$status" -eq 0 ]
  [[ "$output" == *"scripts/resolve_rc_run.sh"* ]]
  [[ "$output" != *"run_started_at"* ]]
}

@test "publish.yml executes the resolver and publishes the run id it prints" {
  # Run the real step body in a scratch checkout. The resolver there is a
  # sentinel, so the output proves the step ran it and took its answer.
  work="${BATS_TEST_TMPDIR}/work"
  mkdir -p "${work}/workflow-scripts/scripts" "${work}/bin"
  printf '#!/usr/bin/env bash\necho ran >> "%s/resolver.log"\necho 4242\n' "${BATS_TEST_TMPDIR}" > "${work}/workflow-scripts/scripts/resolve_rc_run.sh"
  printf '#!/usr/bin/env bash\necho good\n' > "${work}/bin/git"
  printf '#!/usr/bin/env bash\necho "{\\"artifacts\\":[{\\"name\\":\\"wheel-default\\"},{\\"name\\":\\"sdist\\"}]}"\n' > "${work}/bin/gh"
  chmod +x "${work}/bin/git" "${work}/bin/gh"
  yq -r '.jobs.guard.steps[] | select(.id == "resolve") | .run' "${REPO_ROOT}/.github/workflows/publish.yml" > "${work}/step.sh"
  : > "${work}/out"
  cd "${work}"
  GITHUB_OUTPUT="${work}/out" REPO=tobocop2/lilbee TAG=v1.0.0 PATH="${work}/bin:${PATH}" run bash step.sh
  [ "$status" -eq 0 ]
  [ "$(cat "${BATS_TEST_TMPDIR}/resolver.log")" = "ran" ]
  [ "$(cat "${work}/out")" = "rc_run_id=4242" ]
}

@test "publish.yml resolves a tag cut before the resolver existed, from the workflow's own commit" {
  # The tag tree has no scripts/ folder. The resolver comes from a second
  # checkout of the commit this workflow runs from.
  work="${BATS_TEST_TMPDIR}/old-tag"
  mkdir -p "${work}/workflow-scripts/scripts" "${work}/bin"
  printf '#!/usr/bin/env bash\necho 4242\n' > "${work}/workflow-scripts/scripts/resolve_rc_run.sh"
  printf '#!/usr/bin/env bash\necho good\n' > "${work}/bin/git"
  printf '#!/usr/bin/env bash\necho "{\\"artifacts\\":[{\\"name\\":\\"wheel-default\\"},{\\"name\\":\\"sdist\\"}]}"\n' > "${work}/bin/gh"
  chmod +x "${work}/bin/git" "${work}/bin/gh"
  yq -r '.jobs.guard.steps[] | select(.id == "resolve") | .run' "${REPO_ROOT}/.github/workflows/publish.yml" > "${work}/step.sh"
  : > "${work}/out"
  [ ! -e "${work}/scripts" ]
  cd "${work}"
  GITHUB_OUTPUT="${work}/out" REPO=tobocop2/lilbee TAG=v0.1.0 PATH="${work}/bin:${PATH}" run bash step.sh
  [ "$status" -eq 0 ]
  [ "$(cat "${work}/out")" = "rc_run_id=4242" ]
}

@test "publish.yml checks out the workflow's own commit for the resolver, with no credentials kept" {
  step='.jobs.guard.steps[] | select(.with.path == "workflow-scripts")'
  run yq -r "${step} | .with.ref" "${REPO_ROOT}/.github/workflows/publish.yml"
  [ "$output" = '${{ github.sha }}' ]
  run yq -r "${step} | .with[\"persist-credentials\"]" "${REPO_ROOT}/.github/workflows/publish.yml"
  [ "$output" = "false" ]
  run yq -r "${step} | .with[\"sparse-checkout\"]" "${REPO_ROOT}/.github/workflows/publish.yml"
  [ "$output" = $'scripts/release_channels.sh\nscripts/resolve_rc_run.sh' ]
}

@test "publish.yml checks out the resolver before the step that runs it" {
  wf="${REPO_ROOT}/.github/workflows/publish.yml"
  run yq -r '.jobs.guard.steps | to_entries | .[] | select(.value.with.path == "workflow-scripts") | .key' "${wf}"
  [ "$status" -eq 0 ]
  checkout="$output"
  run yq -r '.jobs.guard.steps | to_entries | .[] | select(.value.id == "resolve") | .key' "${wf}"
  [ "$status" -eq 0 ]
  [[ "${checkout}" =~ ^[0-9]+$ ]]
  [[ "$output" =~ ^[0-9]+$ ]]
  [ "${checkout}" -lt "$output" ]
}

@test "the release candidate hands publish.yml its own run id" {
  run yq -r '.jobs["dispatch-publish"].steps[0].run' "${REPO_ROOT}/.github/workflows/release-candidate.yml"
  [ "$status" -eq 0 ]
  [[ "$output" == *'rc_run_id="${RUN_ID}"'* ]]
  run yq -r '.jobs["dispatch-publish"].steps[0].env.RUN_ID' "${REPO_ROOT}/.github/workflows/release-candidate.yml"
  [ "$output" = '${{ github.run_id }}' ]
}

@test "emergency-publish orders runs by creation time too" {
  run grep -c 'sort_by(.created_at)' "${REPO_ROOT}/.github/workflows/emergency-publish.yml"
  [ "$output" = "1" ]
  run grep -c 'run_started_at' "${REPO_ROOT}/.github/workflows/emergency-publish.yml"
  [ "$output" = "0" ]
}
