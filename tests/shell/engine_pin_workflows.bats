#!/usr/bin/env bats
# The steps of engine-pin-sync.yml and engine-pack-watch.yml, run as GitHub runs them, with stubbed tools.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SYNC="${REPO_ROOT}/.github/workflows/engine-pin-sync.yml"
  WATCH="${REPO_ROOT}/.github/workflows/engine-pack-watch.yml"
  BIN="${BATS_TEST_TMPDIR}/bin"
  WORK="${BATS_TEST_TMPDIR}/work"
  export CALLS="${BATS_TEST_TMPDIR}/calls.log" RUNNER_TEMP="${BATS_TEST_TMPDIR}/runner"
  export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
  mkdir -p "${BIN}" "${WORK}/scripts" "${RUNNER_TEMP}"
  export GITHUB_ENV="${RUNNER_TEMP}/github.env"
  PATH="${BIN}:${PATH}"
}

# Put a tool on PATH that logs its call and prints the text.
stub() {  # name [text]
  printf '#!/usr/bin/env bash\necho "%s $*" >> "${CALLS}"\nprintf "%%s" %q\n' "$1" "${2-}" > "${BIN}/$1"
  chmod +x "${BIN}/$1"
}

run_step() {  # workflow job step-name folder
  yq -r ".jobs.$2.steps[] | select(.name == \"$3\") | .run" "$1" > "${BATS_TEST_TMPDIR}/step.sh"
  [ -s "${BATS_TEST_TMPDIR}/step.sh" ]
  cd "$4"
  run bash -e "${BATS_TEST_TMPDIR}/step.sh"
}

step_env() {  # workflow job step-name variable
  yq -r ".jobs.$2.steps[] | select(.name == \"$3\") | .env.$4" "$1"
}

@test "the watch opens an issue for an unpublished pack" {
  stub uv $'Lemonade: 6.0.0\n'
  stub gh '[]'
  # The body of the issue is in a file that the call names.
  echo 'for arg in "$@"; do [ ! -f "${arg}" ] || cat "${arg}" >> "${CALLS}"; done' >> "${BIN}/gh"
  run_step "${WATCH}" watch "Report each pack that is not published" "${REPO_ROOT}"
  [ "$status" -eq 0 ]
  grep -qF -- "gh issue create --title Engine pack failed: Lemonade, no published wheel --body-file " "${CALLS}"
  grep -qF -- "Version 6.0.0 has no published archive" "${CALLS}"
  [ "$(yq -r '.jobs.watch.env.GH_TOKEN' "${WATCH}")" = '${{ github.token }}' ]
  [ "$(yq -r '.permissions.issues' "${WATCH}")" = "write" ]
}

@test "the watch reads the pins of the open pack pull request, else those of main" {
  local git=(git -C "${WORK}" -c user.name=t -c user.email=t@example.invalid)
  git init -q -b main "${WORK}"
  mkdir "${WORK}/engines"
  echo 'A=1' | tee "${WORK}/engine-versions.env" > "${WORK}/engines/tei.env"
  "${git[@]}" add engine-versions.env engines
  "${git[@]}" commit -qm main
  "${git[@]}" checkout -qb chore/engine-pack-sync
  echo 'A=2' | tee "${WORK}/engine-versions.env" > "${WORK}/engines/tei.env"
  "${git[@]}" commit -qam bump
  "${git[@]}" checkout -q main
  "${git[@]}" remote add origin "${WORK}"
  cp "${REPO_ROOT}/scripts/own_pr.sh" "${WORK}/scripts/"

  load helpers
  export PRS="${BATS_TEST_TMPDIR}/prs.json"
  stub_gh_prs "${BIN}"
  echo "[$(pr_entry 9 chore/engine-pack-sync true)]" > "${PRS}"
  run_step "${WATCH}" watch "Take the pins of the pack pull request" "${WORK}"
  [ "$status" -eq 0 ]
  [ "$(cat "${WORK}/engines/tei.env")" = "A=1" ]

  stub gh
  run_step "${WATCH}" watch "Take the pins of the pack pull request" "${WORK}"
  [ "$status" -eq 0 ]
  [ "$(cat "${WORK}/engines/tei.env")" = "A=1" ]

  stub gh 7
  run_step "${WATCH}" watch "Take the pins of the pack pull request" "${WORK}"
  [ "$status" -eq 0 ]
  [ "$(cat "${WORK}/engine-versions.env" "${WORK}/engines/tei.env")" = $'A=2\nA=2' ]
  [ "$(yq -r '.permissions["pull-requests"]' "${WATCH}")" = "read" ]
}

@test "the watch names the commit of the pins it read, on the pack branch or on main" {
  local git=(git -C "${WORK}" -c user.name=t -c user.email=t@example.invalid)
  git init -q -b main "${WORK}"
  mkdir "${WORK}/engines"
  cp "${REPO_ROOT}"/scripts/{report_unpublished_packs,own_pr,engine_pack_issue,engine_pack_names}.sh "${WORK}/scripts/"
  echo 'A=1' | tee "${WORK}/engine-versions.env" > "${WORK}/engines/tei.env"
  "${git[@]}" add engine-versions.env engines scripts
  "${git[@]}" commit -qm main
  "${git[@]}" checkout -qb chore/engine-pack-sync
  echo 'A=2' > "${WORK}/engines/tei.env"
  "${git[@]}" commit -qam bump
  "${git[@]}" checkout -q main
  "${git[@]}" remote add origin "${WORK}"
  stub uv $'TEI: 2.0.0\n'

  local pr branch
  for pr in 7: :main; do
    branch="${pr#*:}"
    branch="${branch:-chore/engine-pack-sync}"
    : > "${CALLS}"
    : > "${GITHUB_ENV}"
    "${git[@]}" checkout -qf main
    stub gh "${pr%:*}"
    run_step "${WATCH}" watch "Take the pins of the pack pull request" "${WORK}"
    [ "$status" -eq 0 ]
    stub gh '[]'
    echo 'for arg in "$@"; do [ ! -f "${arg}" ] || cat "${arg}" >> "${CALLS}"; done' >> "${BIN}/gh"
    # GitHub gives the variables of GITHUB_ENV to each later step.
    set -a
    . "${GITHUB_ENV}"
    set +a
    run_step "${WATCH}" watch "Report each pack that is not published" "${WORK}"
    unset PINS_COMMIT
    [ "$status" -eq 0 ]
    grep -qF "lilbee_ref \`$("${git[@]}" rev-parse "${branch}")\`" "${CALLS}"
  done
}

@test "the sync starts the build of a moved pack at the pull request commit" {
  stub git 0123456789abcdef
  stub gh
  echo 'bumped TEI: {}' > "${RUNNER_TEMP}/bump.txt"
  run_step "${SYNC}" packs "Start the pack builds" "${REPO_ROOT}"
  [ "$status" -eq 0 ]
  grep -qF -- "gh workflow run build-packs.yml --repo tobocop2/lilbee-engine-packs -f engine=tei -f lilbee_ref=0123456789abcdef" "${CALLS}"
  [ "$(step_env "${SYNC}" packs "Start the pack builds" PACKS_TOKEN)" = '${{ secrets.ENGINE_PACKS_TOKEN }}' ]
  [ "$(step_env "${SYNC}" packs "Start the pack builds" GH_TOKEN)" = '${{ github.token }}' ]
  [ "$(yq -r '.jobs.packs.permissions.issues' "${SYNC}")" = "write" ]
}

@test "each sync job moves the pins of its group, then regenerates the copies" {
  # The runner has GNU sed; this stub edits in place on macOS too.
  printf '#!/bin/sh\n/usr/bin/env sed-real "$2" "$3" > "$3.new" && mv "$3.new" "$3"\n' > "${BIN}/sed"
  ln -s "$(PATH="${PATH#*:}" command -v sed)" "${BIN}/sed-real"
  chmod +x "${BIN}/sed"
  stub uv $'held TEI: v9 has no file\n'
  stub make
  printf 'ENGINE_LLAMA_CPP_REF=old\nOTHER=1\n' > "${WORK}/engine-versions.env"

  [ "$(step_env "${SYNC}" bump "Move the bundled pins and regenerate their copies" GH_TOKEN)" = '${{ github.token }}' ]
  [ "$(step_env "${SYNC}" packs "Move the pack pins and regenerate their copies" GH_TOKEN)" = '${{ github.token }}' ]

  TAG=memory-new run_step "${SYNC}" bump "Move the bundled pins and regenerate their copies" "${WORK}"
  [ "$status" -eq 0 ]
  [ "$(cat "${WORK}/engine-versions.env")" = $'ENGINE_LLAMA_CPP_REF=memory-new\nOTHER=1' ]
  [ "$(cat "${CALLS}")" = $'uv run python tools/bump_engine_pins.py bundled\nmake engine-pins engine-archs' ]
  [ "$(cat "${RUNNER_TEMP}/bump.txt")" = "held TEI: v9 has no file" ]

  : > "${CALLS}"
  run_step "${SYNC}" packs "Move the pack pins and regenerate their copies" "${WORK}"
  [ "$status" -eq 0 ]
  [ "$(cat "${CALLS}")" = $'uv run python tools/bump_engine_pins.py packs\nmake engine-pins engine-archs' ]
  [ "$(cat "${RUNNER_TEMP}/bump.txt")" = "held TEI: v9 has no file" ]
}

@test "the bundled job collects the licence texts of the tools only when they are stale" {
  stub python3
  printf 'echo collect >> "${CALLS}"\n' > "${WORK}/collect.sh"
  mkdir -p "${WORK}/tools/wheel-build"
  cp "${WORK}/collect.sh" "${WORK}/tools/wheel-build/collect_tool_notices.sh"

  run_step "${SYNC}" bump "Collect the licence texts of the engine tools" "${WORK}"
  [ "$status" -eq 0 ]
  [ "$(cat "${CALLS}")" = "python3 tools/gen_engine_pins.py --check" ]

  : > "${CALLS}"
  printf '#!/bin/sh\nexit 1\n' > "${BIN}/python3"
  run_step "${SYNC}" bump "Collect the licence texts of the engine tools" "${WORK}"
  [ "$status" -eq 0 ]
  [ "$(cat "${CALLS}")" = collect ]
}

@test "each sync job lists the held engines in its own rolling pull request" {
  printf 'echo "$1" >> "${CALLS}"\ncat "$3"\n' > "${WORK}/scripts/open_pin_pr.sh"
  echo 'held TEI: v9 has no file' > "${RUNNER_TEMP}/bump.txt"
  local job
  for job in bump packs; do
    TAG=memory-new run_step "${SYNC}" "${job}" "Open or refresh the rolling PR" "${WORK}"
    [ "$status" -eq 0 ]
    [[ "$output" == *"held TEI: v9 has no file"* ]]
  done
  [ "$(cat "${CALLS}")" = $'chore/engine-pin-sync\nchore/engine-pack-sync' ]
}

@test "make lint checks the copies of the engine pins" {
  run make -n -C "${REPO_ROOT}" lint
  [ "$status" -eq 0 ]
  [[ "$output" == *"tools/gen_engine_pins.py --check"* ]]
}

@test "only the bundled engine pull request asks for the push that starts CI" {
  [ "$(step_env "${SYNC}" bump "Open or refresh the rolling PR" CI_PUSH_AFTER_OPEN)" = "true" ]
  [ "$(step_env "${SYNC}" packs "Open or refresh the rolling PR" CI_PUSH_AFTER_OPEN)" = "null" ]
}
