#!/usr/bin/env bats
# scripts/start_pack_builds.sh and scripts/engine_pack_issue.sh with a stubbed gh.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  BIN="${BATS_TEST_TMPDIR}/bin"
  export GH_LOG="${BATS_TEST_TMPDIR}/gh.log" ISSUES="${BATS_TEST_TMPDIR}/issues.json" VIEW="${BATS_TEST_TMPDIR}/view.json"
  OUTPUT="${BATS_TEST_TMPDIR}/bump.txt"
  mkdir -p "${BIN}"
  printf '%s\n' '#!/usr/bin/env bash' 'echo "token=${GH_TOKEN-} $*" >> "${GH_LOG}"' 'case "$1 $2" in' \
    '  "issue list") cat "${ISSUES}" ;;' '  "issue view") cat "${VIEW}" ;;' \
    '  "workflow run") exit "${DISPATCH_STATUS:-0}" ;;' 'esac' > "${BIN}/gh"
  chmod +x "${BIN}/gh"
  PATH="${BIN}:${PATH}"
  export GH_TOKEN=own PACKS_TOKEN=packs
  echo '[]' > "${ISSUES}"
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
  grep -q '^token=own issue create --title Engine pack failed: TEI --body The weekly sync could not start' "${GH_LOG}"
}

@test "a held engine opens the issue of that engine with the reason" {
  start 'held OpenVINO Model Server: v9 has no x.tar.gz'
  [ "$status" -eq 0 ]
  grep -qF -- "issue create --title Engine pack failed: OpenVINO Model Server --body The weekly sync held this engine, so no newer pack is built: v9 has no x.tar.gz" "${GH_LOG}"
}

@test "an engine without a pack name stops the script" {
  start 'bumped new-engine: {}'
  [ "$status" -ne 0 ]
  [[ "$output" == *"no pack is named for the engine 'new-engine'"* ]]
}

@test "an open issue of the same title gets a comment, not a second issue" {
  echo '[{"number": 3, "title": "Engine pack failed: TEI (old)"}, {"number": 4, "title": "Engine pack failed: TEI"}]' > "${ISSUES}"
  echo '{"body": "first", "comments": []}' > "${VIEW}"
  run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI second
  [ "$status" -eq 0 ]
  grep -qF -- "issue comment 4 --body second" "${GH_LOG}"
  run grep -qF "issue create" "${GH_LOG}"
  [ "$status" -ne 0 ]
}

@test "a message that the issue already holds is not posted again" {
  echo '[{"number": 4, "title": "Engine pack failed: TEI"}]' > "${ISSUES}"
  local view
  for view in '{"body": "same", "comments": []}' '{"body": "first", "comments": [{"body": "same"}]}'; do
    echo "${view}" > "${VIEW}"
    run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI same
    [ "$status" -eq 0 ]
    [[ "$output" == *"#4 already says this"* ]]
  done
  run grep -qF -e "issue comment" -e "issue create" "${GH_LOG}"
  [ "$status" -ne 0 ]
}
