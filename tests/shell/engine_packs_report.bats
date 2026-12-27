#!/usr/bin/env bats
# The scripts that start the pack builds and report the missing packs, with a stubbed gh.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  BIN="${BATS_TEST_TMPDIR}/bin"
  export GH_LOG="${BATS_TEST_TMPDIR}/gh.log" ISSUES="${BATS_TEST_TMPDIR}/issues.json" VIEW="${BATS_TEST_TMPDIR}/view.json"
  OUTPUT="${BATS_TEST_TMPDIR}/bump.txt"
  mkdir -p "${BIN}"
  printf '%s\n' '#!/usr/bin/env bash' 'echo "token=${GH_TOKEN-} $*" >> "${GH_LOG}"' 'case "$1 $2" in' \
    '  "issue list") cat "${ISSUES}" ;;' '  "issue view") cat "${VIEW}" ;;' \
    '  "issue create") exit "${CREATE_STATUS:-0}" ;;' \
    '  "workflow run") exit "${DISPATCH_STATUS:-0}" ;;' 'esac' > "${BIN}/gh"
  printf '%s\n' '#!/usr/bin/env bash' '[ "$*" = "run python tools/unpublished_packs.py" ] || exit 9' \
    'printf "%s" "${MISSING-}"' 'exit "${LIST_STATUS:-0}"' > "${BIN}/uv"
  chmod +x "${BIN}/gh" "${BIN}/uv"
  PATH="${BIN}:${PATH}"
  export GH_TOKEN=own PACKS_TOKEN=packs
  echo '[]' > "${ISSUES}"
}

# The open issues, each one of the Actions bot.
issues() {  # json
  jq -c 'map(.author = {login: "app/github-actions"})' <<<"$1" > "${ISSUES}"
}

start() {
  printf '%s\n' "$@" > "${OUTPUT}"
  run bash "${REPO_ROOT}/scripts/start_pack_builds.sh" 0123456789abcdef "${OUTPUT}"
}

@test "each moved engine starts its pack build once, with the packs token" {
  start 'bumped llama.cpp: {"LLAMA_PACK_TAG": "b2"}' 'bumped OpenVINO: {}' 'bumped mistral.rs: {}' 'bumped mlx-lm: {}' \
    'bumped OpenVINO Model Server: {}' 'bumped ik_llama.cpp: {}' 'bumped TEI: {}' 'bumped Lemonade: {}'
  [ "$status" -eq 0 ]
  local pack
  for pack in llama mistralrs mlx ovms ik tei lemonade; do
    [ "$(grep -c "^token=packs workflow run build-packs.yml --repo tobocop2/lilbee-engine-packs -f engine=${pack} " "${GH_LOG}")" -eq 1 ]
  done
  grep -qF -- "-f lilbee_ref=0123456789abcdef -f tag_suffix=llama-0123456789ab" "${GH_LOG}"
  run grep -q "issue" "${GH_LOG}"
  [ "$status" -ne 0 ]
}

@test "with nothing moved and nothing held, gh is not called" {
  start ''
  [ "$status" -eq 0 ]
  [ ! -e "${GH_LOG}" ]
}

@test "a build that cannot start opens the issue of its engine" {
  DISPATCH_STATUS=1 start 'bumped TEI: {"TEI_TAG": "v2"}'
  [ "$status" -eq 0 ]
  grep -q '^token=own issue create --title Engine pack failed: TEI, build did not start --body-file ' "${GH_LOG}"
}

@test "a held engine opens the issue of that engine with the reason" {
  start 'held OpenVINO Model Server: v9 has no x.tar.gz'
  [ "$status" -eq 0 ]
  grep -qF -- "issue create --title Engine pack failed: OpenVINO Model Server, held at the old version --body-file " "${GH_LOG}"
}

@test "an engine without a pack name stops the script" {
  start 'bumped new-engine: {}'
  [ "$status" -ne 0 ]
  [[ "$output" == *"no pack is named for the engine 'new-engine'"* ]]
}

@test "an open issue of the same title gets a comment, not a second issue" {
  issues '[{"number": 3, "title": "Engine pack failed: TEI (old)"}, {"number": 4, "title": "Engine pack failed: TEI"}]'
  echo '{"body": "first", "comments": []}' > "${VIEW}"
  run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI what p c f second
  [ "$status" -eq 0 ]
  grep -qF -- "issue comment 4 --body-file " "${GH_LOG}"
  run grep -qF "issue create" "${GH_LOG}"
  [ "$status" -ne 0 ]
}

@test "a message that the issue already holds is not posted again" {
  issues '[{"number": 4, "title": "Engine pack failed: TEI"}]'
  local view
  for view in '{"body": "same", "comments": []}' '{"body": "first", "comments": [{"author": {"login": "github-actions"}, "body": "same"}]}'; do
    echo "${view}" > "${VIEW}"
    run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI what p c f same
    [ "$status" -eq 0 ]
    [[ "$output" == *"#4 already says this"* ]]
  done
  run grep -qF -e "issue comment" -e "issue create" "${GH_LOG}"
  [ "$status" -ne 0 ]
}

@test "each unpublished pack opens the issue of its engine with the version" {
  export MISSING=$'ik_llama.cpp: 0+gitaaaaaaaaaaaa\nOpenVINO Model Server: 5.0.0\n'
  run bash "${REPO_ROOT}/scripts/report_unpublished_packs.sh"
  [ "$status" -eq 0 ]
  [ "$(grep -c "issue create" "${GH_LOG}")" -eq 2 ]
  grep -qF -- "token=own issue create --title Engine pack failed: ik_llama.cpp, no published wheel --body-file " "${GH_LOG}"
  grep -qF -- "issue create --title Engine pack failed: OpenVINO Model Server, no published wheel --body-file " "${GH_LOG}"
}

@test "an unpublished pack with an open issue gets a comment on it" {
  issues '[{"number": 4, "title": "Engine pack failed: TEI"}]'
  echo '{"body": "first", "comments": []}' > "${VIEW}"
  MISSING='TEI: 3.0.0' run bash "${REPO_ROOT}/scripts/report_unpublished_packs.sh"
  [ "$status" -eq 0 ]
  grep -qF -- "issue comment 4 --body-file " "${GH_LOG}"
  run grep -qF "issue create" "${GH_LOG}"
  [ "$status" -ne 0 ]
}

@test "every engine of the pack list has a pack name in the report" {
  export MISSING
  MISSING="$(sed -n '/^PACKS:/,/^}/s/^    "\([^"]*\)": .*/\1: 1.0/p' "${REPO_ROOT}/tools/unpublished_packs.py")"
  run bash "${REPO_ROOT}/scripts/report_unpublished_packs.sh"
  [ "$status" -eq 0 ]
  [ "$(grep -c ' issue create ' "${GH_LOG}")" -eq 7 ]
}

@test "with every pack published, gh is not called" {
  run bash "${REPO_ROOT}/scripts/report_unpublished_packs.sh"
  [ "$status" -eq 0 ]
  [ ! -e "${GH_LOG}" ]
}

@test "a list of packs that cannot be read fails and reports nothing" {
  MISSING='TEI: 3.0.0' LIST_STATUS=1 run bash "${REPO_ROOT}/scripts/report_unpublished_packs.sh"
  [ "$status" -ne 0 ]
  [ ! -e "${GH_LOG}" ]
}

@test "a report that fails stops no later build, and the script fails" {
  CREATE_STATUS=1 DISPATCH_STATUS=1 start 'held OpenVINO: a' 'held mlx-lm: b' 'bumped TEI: {}' 'bumped Lemonade: {}'
  [ "$status" -eq 1 ]
  [ "$(grep -c ' issue create ' "${GH_LOG}")" -eq 4 ]
  [ "$(grep -c ' workflow run ' "${GH_LOG}")" -eq 2 ]
}

@test "a report that fails stops no later report of a missing pack" {
  CREATE_STATUS=1 MISSING=$'TEI: 3.0.0\nLemonade: 6.0.0\n' run bash "${REPO_ROOT}/scripts/report_unpublished_packs.sh"
  [ "$status" -eq 1 ]
  [ "$(grep -c ' issue create ' "${GH_LOG}")" -eq 2 ]
}
