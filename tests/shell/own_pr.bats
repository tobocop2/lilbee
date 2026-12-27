#!/usr/bin/env bats
# scripts/own_pr.sh finds the pull request of a branch of this repository, not of a fork.

setup() {
  load helpers
  SCRIPT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)/scripts/own_pr.sh"
  export CALLS="${BATS_TEST_TMPDIR}/calls.log" PRS="${BATS_TEST_TMPDIR}/prs.json"
  stub_gh_prs "${BATS_TEST_TMPDIR}/bin"
  PATH="${BATS_TEST_TMPDIR}/bin:${PATH}"
}

@test "the pull request of the repository is printed, past a newer one of a fork" {
  echo "[$(pr_entry 9 chore/pins true), $(pr_entry 7 chore/pins false)]" > "${PRS}"
  run bash "${SCRIPT}" chore/pins
  [ "$status" -eq 0 ]
  [ "$output" = "7" ]
  grep -qF -- "--limit 1000" "${CALLS}"
}

@test "a pull request of a fork alone prints nothing" {
  echo "[$(pr_entry 9 chore/pins true)]" > "${PRS}"
  run bash "${SCRIPT}" chore/pins
  [ "$status" -eq 0 ]
  [ "$output" = "" ]
}

@test "a list that cannot be read fails" {
  echo 'not json' > "${PRS}"
  run bash "${SCRIPT}" chore/pins
  [ "$status" -ne 0 ]
}

@test "a missing branch is refused" {
  run bash "${SCRIPT}"
  [ "$status" -ne 0 ]
  [[ "$output" == *"usage: own_pr.sh"* ]]
}
