#!/usr/bin/env bats
# scripts/open_pin_pr.sh in a real repository with a local remote and a stubbed gh.

setup() {
  SCRIPT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)/scripts/open_pin_pr.sh"
  BIN="${BATS_TEST_TMPDIR}/bin"
  export GH_LOG="${BATS_TEST_TMPDIR}/gh.log" GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
  mkdir -p "${BIN}"
  printf '%s\n' '#!/usr/bin/env bash' 'echo "$*" >> "${GH_LOG}"' \
    'if [ "$2" = list ]; then echo "${OPEN_PR:-}"; fi' \
    'if [ "$2" = create ]; then git rev-parse refs/remotes/origin/chore/pins > "${GH_LOG}.head"; fi' > "${BIN}/gh"
  chmod +x "${BIN}/gh"
  PATH="${BIN}:${PATH}"

  git init -q --bare "${BATS_TEST_TMPDIR}/remote.git"
  git init -q -b main "${BATS_TEST_TMPDIR}/work"
  cd "${BATS_TEST_TMPDIR}/work"
  echo 'TEI_TAG=v1' > tei.env
  git add tei.env
  git -c user.name=t -c user.email=t@example.invalid commit -qm first
  git remote add origin "${BATS_TEST_TMPDIR}/remote.git"
  echo "body text" > "${BATS_TEST_TMPDIR}/body.md"
}

pushed() {
  git -C "${BATS_TEST_TMPDIR}/remote.git" show "$1:tei.env"
}

@test "with no moved pin nothing is pushed and gh is not called" {
  run bash "${SCRIPT}" chore/pins "Bump" "${BATS_TEST_TMPDIR}/body.md"
  [ "$status" -eq 0 ]
  [[ "$output" == *"nothing to do"* ]]
  [ ! -e "${GH_LOG}" ]
  run pushed chore/pins
  [ "$status" -ne 0 ]
}

@test "a moved pin is pushed and opens a pull request" {
  echo 'TEI_TAG=v2' > tei.env
  run bash "${SCRIPT}" chore/pins "Bump" "${BATS_TEST_TMPDIR}/body.md"
  [ "$status" -eq 0 ]
  [ "$(pushed chore/pins)" = "TEI_TAG=v2" ]
  grep -qF -- "pr create --base main --head chore/pins --title Bump --body-file ${BATS_TEST_TMPDIR}/body.md --reviewer tobocop2" "${GH_LOG}"
}

@test "an open pull request is refreshed, not opened again" {
  echo 'TEI_TAG=v3' > tei.env
  OPEN_PR=7 run bash "${SCRIPT}" chore/pins "Bump" "${BATS_TEST_TMPDIR}/body.md"
  [ "$status" -eq 0 ]
  grep -qF -- "pr edit 7 --title Bump --body-file" "${GH_LOG}"
  grep -qF -- "pr comment 7 --body @tobocop2 refreshed: Bump." "${GH_LOG}"
  run grep -qF "pr create" "${GH_LOG}"
  [ "$status" -ne 0 ]
}

@test "a new licence text of an engine tool goes into the pin commit, and no other new file does" {
  mkdir -p tools/wheel-build/tool-notices
  echo old > tools/wheel-build/tool-notices/pins.env
  git add tools/wheel-build/tool-notices/pins.env
  git -c user.name=t -c user.email=t@example.invalid commit -qm notices
  echo new > tools/wheel-build/tool-notices/pins.env
  echo text > tools/wheel-build/tool-notices/LICENSE
  echo stray > stray.txt
  run bash "${SCRIPT}" chore/pins "Bump" "${BATS_TEST_TMPDIR}/body.md"
  [ "$status" -eq 0 ]
  [ "$(git -C "${BATS_TEST_TMPDIR}/remote.git" show chore/pins:tools/wheel-build/tool-notices/LICENSE)" = text ]
  run git -C "${BATS_TEST_TMPDIR}/remote.git" show chore/pins:stray.txt
  [ "$status" -ne 0 ]
}

commits_past_main() {
  git -C "${BATS_TEST_TMPDIR}/remote.git" rev-list --count chore/pins "^$(git rev-parse main)"
}

@test "a new pull request gets one more push, so CI runs on it without approval" {
  echo 'TEI_TAG=v2' > tei.env
  CI_PUSH_AFTER_OPEN=true run bash "${SCRIPT}" chore/pins "Bump" "${BATS_TEST_TMPDIR}/body.md"
  [ "$status" -eq 0 ]
  [ "$(commits_past_main)" = 2 ]
  [ "$(pushed chore/pins)" = "TEI_TAG=v2" ]
  # The extra commit is pushed after the pull request exists.
  [ "$(cat "${GH_LOG}.head")" != "$(git -C "${BATS_TEST_TMPDIR}/remote.git" rev-parse chore/pins)" ]
}

@test "the push that starts CI is tried again when it fails" {
  printf '%s\n' '#!/usr/bin/env bash' "count='${BATS_TEST_TMPDIR}/pushes'" \
    'n=$(($(cat "${count}" 2>/dev/null || echo 0) + 1))' 'echo "$n" > "${count}"' \
    '[ "$n" -ne 2 ]' > "${BATS_TEST_TMPDIR}/remote.git/hooks/pre-receive"
  chmod +x "${BATS_TEST_TMPDIR}/remote.git/hooks/pre-receive"
  printf '%s\n' '#!/usr/bin/env bash' 'exit 0' > "${BIN}/sleep"
  chmod +x "${BIN}/sleep"
  echo 'TEI_TAG=v2' > tei.env
  CI_PUSH_AFTER_OPEN=true run bash "${SCRIPT}" chore/pins "Bump" "${BATS_TEST_TMPDIR}/body.md"
  [ "$status" -eq 0 ]
  [ "$(cat "${BATS_TEST_TMPDIR}/pushes")" = 3 ]
  [ "$(commits_past_main)" = 2 ]
}

@test "a refreshed pull request gets one push alone" {
  echo 'TEI_TAG=v3' > tei.env
  OPEN_PR=7 CI_PUSH_AFTER_OPEN=true run bash "${SCRIPT}" chore/pins "Bump" "${BATS_TEST_TMPDIR}/body.md"
  [ "$status" -eq 0 ]
  [ "$(commits_past_main)" = 1 ]
}

@test "without the request a new pull request gets one push alone" {
  echo 'TEI_TAG=v2' > tei.env
  run bash "${SCRIPT}" chore/pins "Bump" "${BATS_TEST_TMPDIR}/body.md"
  [ "$status" -eq 0 ]
  [ "$(commits_past_main)" = 1 ]
}

@test "a pull request of a fork on the branch is not refreshed" {
  load helpers
  export CALLS="${GH_LOG}" PRS="${BATS_TEST_TMPDIR}/prs.json"
  stub_gh_prs "${BIN}"
  echo "[$(pr_entry 9 chore/pins true)]" > "${PRS}"
  echo 'TEI_TAG=v2' > tei.env
  run bash "${SCRIPT}" chore/pins "Bump" "${BATS_TEST_TMPDIR}/body.md"
  [ "$status" -eq 0 ]
  grep -qF -- "gh pr create --base main --head chore/pins" "${GH_LOG}"
  run grep -qE "gh pr (edit|comment)" "${GH_LOG}"
  [ "$status" -eq 1 ]
}

@test "a missing argument is refused" {
  run bash "${SCRIPT}" chore/pins
  [ "$status" -ne 0 ]
  [[ "$output" == *"usage: open_pin_pr.sh"* ]]
}
