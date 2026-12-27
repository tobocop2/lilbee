#!/usr/bin/env bats
# The steps of engine-manifest.yml, run as GitHub runs them, on a local repository and a stubbed gh.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  WORKFLOW="${REPO_ROOT}/.github/workflows/engine-manifest.yml"
  BIN="${BATS_TEST_TMPDIR}/bin"
  WORK="${BATS_TEST_TMPDIR}/work"
  ORIGIN="${BATS_TEST_TMPDIR}/origin.git"
  FLEET=src/lilbee/providers/fleet
  export CALLS="${BATS_TEST_TMPDIR}/calls.log" RUNNER_TEMP="${BATS_TEST_TMPDIR}/runner"
  export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
  mkdir -p "${BIN}" "${RUNNER_TEMP}" "${WORK}/scripts" "${WORK}/${FLEET}"
  PATH="${BIN}:${PATH}"
  cp "${REPO_ROOT}"/scripts/{apply_pack_manifests,open_pack_list_pr,open_pin_pr,own_pr,engine_pack_issue,engine_pack_names}.sh "${WORK}/scripts/"
  git init -q --bare "${ORIGIN}"
  git init -q -b main "${WORK}"
  echo '[]' > "${WORK}/${FLEET}/engine_packs.json"
  in_work add scripts src
  in_work commit -qm main
  in_work remote add origin "${ORIGIN}"
  in_work push -q origin main
  touch "${CALLS}"
}

in_work() {
  git -C "${WORK}" -c user.name=t -c user.email=t@example.invalid "$@"
}

# gh answers `pr list --head <branch>` with the number of the open pull request of that branch.
stub_gh() {  # [sync-pr] [list-pr]
  cat > "${BIN}/gh" <<EOF
#!/usr/bin/env bash
echo "gh \$*" >> "\${CALLS}"
case "\$1 \$2 \$3 \$4" in
  "pr list --head chore/engine-pack-sync") printf '%s' "${1-}" ;;
  "pr list --head chore/engine-pack-list") printf '%s' "${2-}" ;;
  "issue list "*) echo '[]' ;;
esac
EOF
  chmod +x "${BIN}/gh"
}

# The apply tool moves one cell of the list, and exits with TOOL_STATUS.
stub_uv() {
  cat > "${BIN}/uv" <<'EOF'
#!/usr/bin/env bash
echo '["moved"]' > src/lilbee/providers/fleet/engine_packs.json
echo "changed llama.cpp linux-x86_64-rocm: new.whl"
if [ "${TOOL_STATUS:-0}" != 0 ]; then printf "failed TEI: engine-packs-9: bad\nfix f\nbuild\nraw bad\n"; fi
exit "${TOOL_STATUS:-0}"
EOF
  chmod +x "${BIN}/uv"
}

run_step() {  # step-name
  yq -r ".jobs.apply.steps[] | select(.name == \"$1\") | .run" "${WORKFLOW}" > "${BATS_TEST_TMPDIR}/step.sh"
  [ -s "${BATS_TEST_TMPDIR}/step.sh" ]
  cd "${WORK}"
  run bash -e "${BATS_TEST_TMPDIR}/step.sh"
}

on_origin() {  # branch
  git -C "${ORIGIN}" show "$1:${FLEET}/engine_packs.json"
}

@test "the pull request step runs after a failed batch" {
  stub_gh
  stub_uv
  TOOL_STATUS=1 run_step "Apply the manifests"
  [ "$status" -eq 1 ]
  [ "$(yq -r '.jobs.apply.steps[] | select(.name == "Commit to the pack pull request, or open one") | .if' "${WORKFLOW}")" = '${{ !cancelled() }}' ]
  run_step "Commit to the pack pull request, or open one"
  [ "$status" -eq 0 ]
  [ "$(on_origin chore/engine-pack-list)" = '["moved"]' ]
  grep -qF "gh pr create --base main --head chore/engine-pack-list --title Add the published engine packs" "${CALLS}"
  [ "$(yq -r '.permissions.issues' "${WORKFLOW}")" = "write" ]
  [ "$(yq -r '.permissions["pull-requests"]' "${WORKFLOW}")" = "write" ]
}

@test "an open pack pull request receives the list" {
  in_work checkout -qb chore/engine-pack-sync
  echo pins > "${WORK}/engine-versions.env"
  in_work add engine-versions.env
  in_work commit -qm bump
  in_work push -q origin chore/engine-pack-sync
  in_work checkout -q main
  stub_gh 7
  stub_uv
  run_step "Take the pins of the pack pull request"
  [ "$status" -eq 0 ]
  [ -f "${WORK}/engine-versions.env" ]
  run_step "Apply the manifests"
  [ "$status" -eq 0 ]
  run_step "Commit to the pack pull request, or open one"
  [ "$status" -eq 0 ]
  [ "$(on_origin chore/engine-pack-sync)" = '["moved"]' ]
  [ "$(git -C "${ORIGIN}" log --format=%s chore/engine-pack-sync)" = $'Add the published engine packs\nbump\nmain' ]
  grep -qF "gh pr comment 7 --body-file ${RUNNER_TEMP}/body.md" "${CALLS}"
  run grep -E "gh pr (create|edit)" "${CALLS}"
  [ "$status" -eq 1 ]
}

@test "a pull request of a fork on a pack branch is left alone" {
  load helpers
  export PRS="${BATS_TEST_TMPDIR}/prs.json"
  stub_gh_prs "${BIN}"
  echo "[$(pr_entry 9 chore/engine-pack-sync true), $(pr_entry 8 chore/engine-pack-list true)]" > "${PRS}"
  stub_uv
  # No sync branch on origin, so only the pull request lookup decides this step.
  run_step "Take the pins of the pack pull request"
  [ "$status" -eq 0 ]
  run_step "Apply the manifests"
  run_step "Commit to the pack pull request, or open one"
  [ "$status" -eq 0 ]
  grep -qF "gh pr create --base main --head chore/engine-pack-list" "${CALLS}"
  run grep -E "gh pr (edit|comment)" "${CALLS}"
  [ "$status" -eq 1 ]
}

@test "the list comment goes to the pack pull request, past a newer one of a fork" {
  load helpers
  export PRS="${BATS_TEST_TMPDIR}/prs.json"
  stub_gh_prs "${BIN}"
  echo "[$(pr_entry 9 chore/engine-pack-sync true), $(pr_entry 7 chore/engine-pack-sync false)]" > "${PRS}"
  in_work checkout -qb chore/engine-pack-sync
  in_work push -q origin chore/engine-pack-sync
  stub_uv
  run_step "Apply the manifests"
  run_step "Commit to the pack pull request, or open one"
  [ "$status" -eq 0 ]
  grep -qF "gh pr comment 7 --body-file ${RUNNER_TEMP}/body.md" "${CALLS}"
}

@test "a failed batch names the commit of the pins, on the pack branch or on main" {
  in_work checkout -qb chore/engine-pack-sync
  echo pins > "${WORK}/engine-versions.env"
  in_work add engine-versions.env
  in_work commit -qm bump
  in_work push -q origin chore/engine-pack-sync
  stub_uv

  local pr branch
  for pr in 7: :main; do
    branch="${pr#*:}"
    branch="${branch:-chore/engine-pack-sync}"
    in_work checkout -qf main
    stub_gh "${pr%:*}"
    # The body of the issue is in a file that the call names.
    echo 'for arg in "$@"; do [ ! -f "${arg}" ] || cat "${arg}" >> "${CALLS}"; done' >> "${BIN}/gh"
    : > "${CALLS}"
    run_step "Take the pins of the pack pull request"
    [ "$status" -eq 0 ]
    TOOL_STATUS=1 run_step "Apply the manifests"
    [ "$status" -eq 1 ]
    grep -qF "lilbee_ref \`$(in_work rev-parse "${branch}")\`" "${CALLS}"
    in_work checkout -q -- .
  done
}

@test "the body lists the cells that need a recording" {
  stub_gh
  stub_uv
  run_step "Apply the manifests"
  [ "$status" -eq 0 ]
  grep -qF -- "- llama.cpp linux-x86_64-rocm: new.whl" "${RUNNER_TEMP}/body.md"
  grep -qF "needs a new conformance recording" "${RUNNER_TEMP}/body.md"
}

@test "a list pull request that already holds the list is left alone" {
  in_work checkout -qb chore/engine-pack-list
  echo '["moved"]' > "${WORK}/${FLEET}/engine_packs.json"
  in_work commit -qam list
  in_work push -q origin chore/engine-pack-list
  in_work checkout -q main
  stub_gh "" 9
  stub_uv
  run_step "Apply the manifests"
  run_step "Commit to the pack pull request, or open one"
  [ "$status" -eq 0 ]
  [[ "$output" == *"#9 already holds this list"* ]]
  [ "$(git -C "${ORIGIN}" log --format=%s -1 chore/engine-pack-list)" = "list" ]
}

@test "records that did not move change nothing" {
  stub_gh
  run_step "Commit to the pack pull request, or open one"
  [ "$status" -eq 0 ]
  [[ "$output" == *"did not move"* ]]
  [ ! -s "${CALLS}" ]
}

@test "the workflow runs each day and by hand, and swallows no failure" {
  [ "$(yq -r '.on.schedule | length' "${WORKFLOW}")" = "1" ]
  [ "$(yq -r '.on | has("workflow_dispatch")' "${WORKFLOW}")" = "true" ]
  [ "$(yq -r '.jobs.apply.steps[0].with["ssh-key"]' "${WORKFLOW}")" = '${{ secrets.ENGINE_PIN_SYNC_KEY }}' ]
  run grep -q continue-on-error "${WORKFLOW}"
  [ "$status" -eq 1 ]
}
