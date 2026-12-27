#!/usr/bin/env bats
# The script that applies the pack manifests, with a stubbed tool and a stubbed gh.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  BIN="${BATS_TEST_TMPDIR}/bin"
  export GH_LOG="${BATS_TEST_TMPDIR}/gh.log" ISSUES="${BATS_TEST_TMPDIR}/issues.json" VIEW="${BATS_TEST_TMPDIR}/view.json"
  mkdir -p "${BIN}"
  printf '%s\n' '#!/usr/bin/env bash' 'echo "$*" >> "${GH_LOG}"' 'case "$1 $2" in' \
    '  "issue list") cat "${ISSUES}" ;;' '  "issue view") cat "${VIEW}" ;;' \
    '  "issue create") while [ $# -gt 1 ] && [ "$1" != "--body-file" ]; do shift; done; cat "$2" >> "${GH_LOG}"; exit "${CREATE_STATUS:-0}" ;;' 'esac' > "${BIN}/gh"
  printf '%s\n' '#!/usr/bin/env bash' '[ "$*" = "run python tools/apply_pack_manifests.py" ] || exit 9' \
    'printf "%s" "${TOOL_OUTPUT-}"' 'exit "${TOOL_STATUS:-0}"' > "${BIN}/uv"
  chmod +x "${BIN}/gh" "${BIN}/uv"
  PATH="${BIN}:${PATH}"
  echo '[]' > "${ISSUES}"
  touch "${GH_LOG}"
}

apply() {
  run bash "${REPO_ROOT}/scripts/apply_pack_manifests.sh" "$@"
}

@test "a failed batch reports to its engine's issue and exits non-zero" {
  export TOOL_STATUS=1 TOOL_OUTPUT=$'failed TEI: engine-packs-9: x.whl: the url is not the release asset\'s.\nfix f\nraw x.whl: the url is not the release asset\'s.\nfailed mlx-lm: engine-packs-9: bad\nfix f\nraw bad\nchanged llama.cpp linux-x86_64-cpu: a.whl\n'
  apply
  [ "$status" -eq 1 ]
  grep -qF -- "issue create --title Engine pack failed: TEI, not in the pack list" "${GH_LOG}"
  grep -qF -- "engine-packs-9: x.whl: the url is not the release asset's." "${GH_LOG}"
  grep -qF -- "issue create --title Engine pack failed: mlx-lm, not in the pack list" "${GH_LOG}"
  [ "$(grep -c '^issue create' "${GH_LOG}")" -eq 2 ]
}

@test "the same failure adds no comment" {
  echo '[{"number": 4, "title": "Engine pack failed: TEI", "author": {"login": "app/github-actions"}}]' > "${ISSUES}"
  echo '{"body": "A published engine pack batch did not reach the pack list. engine-packs-9: bad", "comments": []}' > "${VIEW}"
  export TOOL_STATUS=1 TOOL_OUTPUT=$'failed TEI: engine-packs-9: bad\nfix f\nraw bad\n'
  apply
  [ "$status" -eq 1 ]
  run grep -E '^issue (create|comment)' "${GH_LOG}"
  [ "$status" -eq 1 ]
}

@test "a clean run reports nothing" {
  export TOOL_OUTPUT=$'skipped a.whl: the pins name another version\n'
  apply
  [ "$status" -eq 0 ]
  [ ! -s "${GH_LOG}" ]
}

@test "a tool that stops without a report line still fails the step" {
  export TOOL_STATUS=1
  apply
  [ "$status" -eq 1 ]
  [ ! -s "${GH_LOG}" ]
}

@test "an issue that cannot be opened stops neither the next report nor the body file" {
  export TOOL_STATUS=1 CREATE_STATUS=1 TOOL_OUTPUT=$'failed TEI: engine-packs-9: bad\nfix f\nraw bad\nfailed mlx-lm: engine-packs-9: bad\nfix f\nraw bad\nchanged llama.cpp linux-x86_64-cpu: a.whl\n'
  apply "${BATS_TEST_TMPDIR}/body.md"
  [ "$status" -eq 1 ]
  [ "$(grep -c '^issue create' "${GH_LOG}")" -eq 2 ]
  grep -qxF -- "- llama.cpp linux-x86_64-cpu: a.whl" "${BATS_TEST_TMPDIR}/body.md"
}
