#!/usr/bin/env bats
# scripts/release_notes.sh against a stubbed gh, git and table generator.

bats_require_minimum_version 1.5.0

setup() {
  load helpers
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/scripts/release_notes.sh"
  BIN="${BATS_TEST_TMPDIR}/bin"
  mkdir -p "${BIN}"
  cat > "${BIN}/gh" <<'STUB'
#!/bin/sh
printf '%s\n' '* Add a thing by @someone in https://github.com/o/r/pull/7' '**Full Changelog**: https://github.com/o/r/compare/v1...v2'
STUB
  cat > "${BIN}/git" <<'STUB'
#!/bin/sh
exit 0
STUB
  cat > "${BIN}/python3" <<'STUB'
#!/bin/sh
printf '%s\n' "${STUB_TABLE:-}"
exit "${STUB_PY_RC:-0}"
STUB
  chmod +x "${BIN}/gh" "${BIN}/git" "${BIN}/python3"
}

@test "the notes list each merged pull request and the architecture table" {
  STUB_TABLE="| arch | added |" PATH="${BIN}:${PATH}" run bash "${SCRIPT}" o/r v2 v1
  [ "$status" -eq 0 ]
  [[ "$output" == *"## Add a thing"* ]]
  [[ "$output" == *"[#7](https://github.com/o/r/pull/7)"* ]]
  [[ "$output" == *"| arch | added |"* ]]
}

@test "scratch files that cannot be removed keep the exit code of a pass" {
  stub_failing_rm "${BATS_TEST_TMPDIR}/failrm" -f
  PATH="${BIN}:${BATS_TEST_TMPDIR}/failrm:${PATH}" run --separate-stderr bash "${SCRIPT}" o/r v2 v1
  [ "$status" -eq 0 ]
  [[ "$output" == *"## Add a thing"* ]]
  [[ "$stderr" == *"could not remove"* ]]
}

@test "scratch files that cannot be removed keep the exit code of a failed table" {
  stub_failing_rm "${BATS_TEST_TMPDIR}/failrm" -f
  STUB_PY_RC=4 PATH="${BIN}:${BATS_TEST_TMPDIR}/failrm:${PATH}" run --separate-stderr bash "${SCRIPT}" o/r v2 v1
  [ "$status" -eq 4 ]
  [[ "$stderr" == *"could not remove"* ]]
}
