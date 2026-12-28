#!/usr/bin/env bats
# The issue text of each kind of pack failure, and when the job comments again.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  BIN="${BATS_TEST_TMPDIR}/bin"
  export GH_LOG="${BATS_TEST_TMPDIR}/gh.log" ISSUES="${BATS_TEST_TMPDIR}/issues.json"
  export VIEW="${BATS_TEST_TMPDIR}/view.json" POSTED="${BATS_TEST_TMPDIR}/posted"
  mkdir -p "${BIN}"
  # Records each call, and keeps the body of each posted issue or comment in a file.
  printf '%s\n' '#!/usr/bin/env bash' 'echo "$1 $2 ${3-}" >> "${GH_LOG}"' 'case "$1 $2" in' \
    '  "issue list") cat "${ISSUES}" ;;' '  "issue view") [ -z "${VIEW_FAILS-}" ] || exit 1; cat "${VIEW}.$3" 2>/dev/null || cat "${VIEW}" ;;' \
    '  "workflow run") exit 1 ;;' \
    '  "issue create" | "issue comment")' \
    '    while [ $# -gt 1 ] && [ "$1" != "--body-file" ]; do [ "$1" != "--title" ] || echo "title: $2" >> "${GH_LOG}"; shift; done' \
    '    cat "$2" > "${POSTED}" ;;' 'esac' > "${BIN}/gh"
  printf '%s\n' '#!/usr/bin/env bash' 'printf "%s" "${TOOL_OUTPUT-}"' 'exit "${TOOL_STATUS:-0}"' > "${BIN}/uv"
  chmod +x "${BIN}/gh" "${BIN}/uv"
  PATH="${BIN}:${PATH}"
  export GITHUB_SERVER_URL=https://github.com GITHUB_REPOSITORY=tobocop2/lilbee GITHUB_RUN_ID=11
  export GH_TOKEN=own PACKS_TOKEN=packs
  RUN_LINK="Run of the job: https://github.com/tobocop2/lilbee/actions/runs/11"
  TAG=engine-packs-20261224-llama
  PACK=llama.cpp-1.12032.1-4-linux-x86_64-rocm.tar.gz
  echo '[]' > "${ISSUES}"
  touch "${GH_LOG}"
}

# posted_is <problem> <cause> <fix> <raw>: the posted body is exactly this.
posted_is() {
  local expected
  expected="$(printf '## Problem\n\n%s\n\n## Cause\n\n%s\n\n## Fix\n\n%s\n\n%s\n\n<details>\n<summary>Raw message of the job</summary>\n\n```\n%s\n```\n\n</details>' \
    "$1" "$2" "$3" "${RUN_LINK}" "$4")"
  diff <(printf '%s' "${expected}") "${POSTED}"
}

# The build steps of a text that asks for a build.
steps() {  # pack commit tag-suffix
  echo "Build steps: commit a new build number that the correction needs in engines/cells.yml of tobocop2/lilbee, as the header of that file says. Put a change that the build needs on the main branch of tobocop2/lilbee-engine-packs. Then run its build workflow (build-packs.yml) with the inputs engine \`$1\`, lilbee_ref \`$2\` (the commit whose pins this job read) and tag_suffix \`$3\`, a suffix that no release has. If the correction is a change in tobocop2/lilbee, give the commit that holds the correction and these pins instead."
}

# holds <title> <body>: one open issue of that title with that body.
holds() {
  jq -n --arg title "$1" '[{number: 4, title: $title, author: {login: "app/github-actions"}}]' > "${ISSUES}"
  jq -n --arg body "$2" '{body: $body, comments: []}' > "${VIEW}"
}

# An issue or a comment of <login>.
by() {  # login json
  jq -c --arg login "$1" '. + {author: {login: $login}}' <<<"$2"
}

@test "an issue of another account with the title gets no comment, and a new one opens" {
  by someone '{"number": 4, "title": "Engine pack failed: TEI"}' | jq -s . > "${ISSUES}"
  echo '{"body": "r", "comments": []}' > "${VIEW}"
  run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI what p c f r
  [ "$status" -eq 0 ]
  grep -qxF "title: Engine pack failed: TEI, what" "${GH_LOG}"
  run grep -E '^issue (view|comment)' "${GH_LOG}"
  [ "$status" -eq 1 ]
}

@test "a comment of another account does not stop the report" {
  holds "Engine pack failed: TEI" "first"
  by someone '{"body": "r"}' | jq -s '{body: "first", comments: .}' > "${VIEW}"
  run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI what p c f r
  [ "$status" -eq 0 ]
  grep -qxF "issue comment 4" "${GH_LOG}"
}

@test "an issue and a comment of the repository owner count" {
  by tobocop2 '{"number": 4, "title": "Engine pack failed: TEI"}' | jq -s . > "${ISSUES}"
  by tobocop2 '{"body": "r"}' | jq -s '{body: "first", comments: .}' > "${VIEW}"
  run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI what p c f r
  [ "$status" -eq 0 ]
  [[ "$output" == *"#4 already says this"* ]]
  run grep -E '^issue (create|comment)' "${GH_LOG}"
  [ "$status" -eq 1 ]
}

apply() {
  run bash "${REPO_ROOT}/scripts/apply_pack_manifests.sh"
}

format_failure() {
  export TOOL_STATUS=1
  TOOL_OUTPUT="failed llama.cpp: ${TAG}: The manifest of ${TAG} is in format 3, and lilbee reads format 2.
fix Make lilbee read it.
raw 1 validation error for Manifest schema Input should be 2
"
  export TOOL_OUTPUT
}

FORMAT_RAW="A published engine pack batch did not reach the pack list. engine-packs-20261224-llama: 1 validation error for Manifest schema Input should be 2"

posted_nothing() {
  run grep -E '^issue (create|comment)' "${GH_LOG}"
  [ "$status" -eq 1 ]
}

@test "a failed batch opens an issue with the problem, the cause, the fix and the raw message" {
  format_failure
  apply
  [ "$status" -eq 1 ]
  grep -qxF "title: Engine pack failed: llama.cpp, not in the pack list" "${GH_LOG}"
  posted_is "The release \`${TAG}\` is published, but its engine packs are not in the pack list of lilbee." \
    "The manifest of ${TAG} is in format 3, and lilbee reads format 2." \
    "Make lilbee read it. The daily job reads the release again on its next run." "${FORMAT_RAW}"
}

@test "a cause of many lines keeps its lines" {
  export TOOL_STATUS=1 TOOL_OUTPUT="failed llama.cpp: ${TAG}: The manifest has this fault:
  - In ${PACK}, the field build is not a whole number.
fix Check it.
raw 1 validation error
skipped ${PACK}: the pins name another version
"
  apply
  posted_is "The release \`${TAG}\` is published, but its engine packs are not in the pack list of lilbee." \
    "The manifest has this fault:"$'\n'"- In ${PACK}, the field build is not a whole number." \
    "Check it. The daily job reads the release again on its next run." \
    "A published engine pack batch did not reach the pack list. ${TAG}: 1 validation error"
}

@test "the same failure on the next day adds no comment" {
  format_failure
  apply
  holds "Engine pack failed: llama.cpp, not in the pack list" "$(cat "${POSTED}")"
  : > "${GH_LOG}"
  GITHUB_RUN_ID=12 apply
  [[ "$output" == *"#4 already says this"* ]]
  posted_nothing
}

@test "a different failure adds one comment, and only one" {
  holds "Engine pack failed: llama.cpp, not in the pack list" "another failure"
  format_failure
  apply
  grep -qxF "issue comment 4" "${GH_LOG}"
  [ "$(grep -c '^issue comment' "${GH_LOG}")" -eq 1 ]
  holds "Engine pack failed: llama.cpp, not in the pack list" "$(cat "${POSTED}")"
  : > "${GH_LOG}"
  apply
  posted_nothing
}

@test "a longer line that holds the raw message is another failure" {
  holds "Engine pack failed: llama.cpp, not in the pack list" "${FORMAT_RAW} and more"
  format_failure
  apply
  grep -qxF "issue comment 4" "${GH_LOG}"
}

@test "an issue with hand-written text and the same raw message gets no comment" {
  holds "Engine pack failed: ${TAG}" $'## Problem\r\n\r\nWords of a person.\r\n\r\n<details>\r\n\r\n'"${FORMAT_RAW}"$'\r\n\r\n</details>'
  format_failure
  apply
  [[ "$output" == *"#4 already says this"* ]]
  posted_nothing
}

@test "a new failure of a release with an issue named after its tag comments there" {
  holds "Engine pack failed: ${TAG}" "another failure"
  format_failure
  apply
  grep -qxF "issue comment 4" "${GH_LOG}"
  [ "$(grep -c '^issue create' "${GH_LOG}")" -eq 0 ]
}

@test "the second of two matching issues can hold the raw message" {
  jq -n --arg engine "Engine pack failed: llama.cpp, not in the pack list" --arg tag "Engine pack failed: ${TAG}" \
    '[{number: 4, title: $engine}, {number: 5, title: $tag}] | map(.author = {login: "app/github-actions"})' > "${ISSUES}"
  jq -n '{body: "another failure", comments: []}' > "${VIEW}.4"
  jq -n --arg body "${FORMAT_RAW}" '{body: $body, comments: []}' > "${VIEW}.5"
  format_failure
  apply
  [[ "$output" == *"#5 already says this"* ]]
  posted_nothing
}

@test "an issue of a longer engine name is not taken for the shorter one" {
  holds "Engine pack failed: OpenVINO Model Server, no published wheel" "x"
  run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" OpenVINO "held at the old version" p c f r
  [ "$status" -eq 0 ]
  grep -qxF "title: Engine pack failed: OpenVINO, held at the old version" "${GH_LOG}"
}

@test "a very long raw message still fits in an issue" {
  run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI what p c f "$(printf 'x%.0s' $(seq 70000))"
  [ "$status" -eq 0 ]
  [ "$(wc -c < "${POSTED}")" -lt 65536 ]
}

@test "a raw message of wide characters, above the argument limit in bytes, is compared" {
  # 45000 characters are under the cap, and their 135000 bytes are above the limit of one argument.
  printf '€%.0s' $(seq 45000) > "${BATS_TEST_TMPDIR}/raw"
  by app/github-actions '{"number": 4, "title": "Engine pack failed: TEI"}' | jq -s . > "${ISSUES}"
  jq -n --rawfile body "${BATS_TEST_TMPDIR}/raw" '{body: $body, comments: []}' > "${VIEW}"
  LC_ALL=C.UTF-8 run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI what p c f - < "${BATS_TEST_TMPDIR}/raw"
  [ "$status" -eq 0 ]
  [ "$output" = "#4 already says this" ]
  posted_nothing
}

@test "outside a workflow the text has no run link" {
  unset GITHUB_RUN_ID
  run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI what p c f r
  [ "$status" -eq 0 ]
  run grep -q "Run of the job" "${POSTED}"
  [ "$status" -eq 1 ]
}

@test "a held engine says the problem, the cause and what to check" {
  printf '%s\n' 'held OpenVINO Model Server: v9 has no x.tar.gz' > "${BATS_TEST_TMPDIR}/bump.txt"
  run bash "${REPO_ROOT}/scripts/start_pack_builds.sh" 0123456789abcdef "${BATS_TEST_TMPDIR}/bump.txt"
  [ "$status" -eq 0 ]
  grep -qxF "title: Engine pack failed: OpenVINO Model Server, held at the old version" "${GH_LOG}"
  posted_is "The weekly sync did not move OpenVINO Model Server to its newest release, so no newer pack is built." \
    "The sync reports:"$'\n\n'"    v9 has no x.tar.gz" \
    "Check the newest release of OpenVINO Model Server. If it is complete now, the next weekly sync takes it. If not, change its pack build in tools/wheel-build, or its pin rule in tools/bump_engine_pins.py, both in tobocop2/lilbee." \
    "The weekly sync held this engine, so no newer pack is built: v9 has no x.tar.gz"
}

@test "a build that did not start says how to start it" {
  printf '%s\n' 'bumped TEI: {"TEI_TAG": "v2"}' > "${BATS_TEST_TMPDIR}/bump.txt"
  run bash "${REPO_ROOT}/scripts/start_pack_builds.sh" 0123456789abcdef "${BATS_TEST_TMPDIR}/bump.txt"
  [ "$status" -eq 0 ]
  grep -qxF "title: Engine pack failed: TEI, build did not start" "${GH_LOG}"
  posted_is "The weekly sync moved the pin of TEI, but the pack build did not start." \
    "GitHub did not accept the start of the build workflow in tobocop2/lilbee-engine-packs at lilbee commit 0123456789abcdef. The log of the job holds the error." \
    "Read the error in the log of the job and correct it. Then start one build by hand with the build steps below, as the README of tobocop2/lilbee-engine-packs says."$'\n\n'"$(steps tei 0123456789abcdef tei-0123456789ab)" \
    'The weekly sync could not start the pack build in tobocop2/lilbee-engine-packs for TEI: {"TEI_TAG": "v2"} at lilbee commit 0123456789abcdef.'
}

@test "a version with no published wheel says where to read the builds" {
  export TOOL_OUTPUT=$'TEI: 3.0.0\n' PINS_COMMIT=0123456789abcdef
  run bash "${REPO_ROOT}/scripts/report_unpublished_packs.sh"
  [ "$status" -eq 0 ]
  grep -qxF "title: Engine pack failed: TEI, no published wheel" "${GH_LOG}"
  local runs=https://github.com/tobocop2/lilbee-engine-packs/actions/workflows/build-packs.yml
  posted_is "The pinned version 3.0.0 of TEI has no published archive in tobocop2/lilbee-engine-packs." \
    "The job cannot know why. A build of the pack failed, did not run, or did not publish." \
    "Read the build runs: ${runs}. Correct the failure that they report. Then build the pack again with the build steps below."$'\n\n'"$(steps tei 0123456789abcdef "tei-<suffix>")" \
    "Version 3.0.0 has no published archive in tobocop2/lilbee-engine-packs. Read its build runs: ${runs}"
}

@test "each unpublished engine is told its own pack name" {
  local pair
  for pair in llama.cpp=llama ik_llama.cpp=ik mistral.rs=mistralrs TEI=tei mlx-lm=mlx \
    "OpenVINO Model Server=ovms" Lemonade=lemonade; do
    TOOL_OUTPUT="${pair%=*}: 1.0" run bash "${REPO_ROOT}/scripts/report_unpublished_packs.sh"
    [ "$status" -eq 0 ]
    grep -qF "with the inputs engine \`${pair#*=}\`, " "${POSTED}"
    [ "$(grep -c '^Build steps: ' "${POSTED}")" -eq 1 ]
    grep -qF "tag_suffix \`${pair#*=}-<suffix>\`" "${POSTED}"
  done
}

@test "every text that asks for a new batch or a build holds the build steps" {
  export PINS_COMMIT=0123456789abcdef
  local engine
  printf '%s\n' 'bumped TEI: {}' > "${BATS_TEST_TMPDIR}/bump.txt"

  # The batch texts, for a known engine and for a release of no known engine.
  for engine in TEI=tei engine-packs-9=all; do
    TOOL_OUTPUT="failed ${engine%=*}: ${TAG}: c"$'\n'"fix f"$'\n'"build"$'\n'"raw r"$'\n' apply
    grep -qxF "$(steps "${engine#*=}" "${PINS_COMMIT}" "${engine#*=}-<suffix>")" "${POSTED}"
  done
  TOOL_OUTPUT=$'TEI: 3.0.0\n' run bash "${REPO_ROOT}/scripts/report_unpublished_packs.sh"
  grep -qxF "$(steps tei "${PINS_COMMIT}" "tei-<suffix>")" "${POSTED}"
  run bash "${REPO_ROOT}/scripts/start_pack_builds.sh" "${PINS_COMMIT}" "${BATS_TEST_TMPDIR}/bump.txt"
  grep -qxF "$(steps tei "${PINS_COMMIT}" tei-0123456789ab)" "${POSTED}"

  # A text that asks for no build has none, also after one that does.
  TOOL_OUTPUT="failed TEI: ${TAG}: c"$'\n'"fix f"$'\n'"build"$'\n'"raw r"$'\n'"failed Lemonade: ${TAG}: c"$'\n'"fix f"$'\n'"raw r2"$'\n' apply
  run grep -q '^Build steps: ' "${POSTED}"
  [ "$status" -eq 1 ]
}

# The label list of the repository holds these names.
labels() {
  printf '%s\n' '#!/usr/bin/env bash' 'echo "$*" >> "${GH_LOG}"' 'case "$1 $2" in' \
    '  "issue list") echo "[]" ;;' "  \"label list\") printf '%s' '$1'; exit ${2:-0} ;;" 'esac' > "${BIN}/gh"
}

@test "a new issue gets the priority label" {
  labels '[{"name": "bug"}, {"name": "P2: medium"}]'
  run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI what p c f r
  [ "$status" -eq 0 ]
  grep -qE '^issue create --title Engine pack failed: TEI, what --body-file [^ ]+ --label P2: medium$' "${GH_LOG}"
}

@test "an issue is created when the label does not exist or cannot be listed" {
  local list
  for list in '[{"name": "P2: medium-low"}] 0' ' 1'; do
    : > "${GH_LOG}"
    labels "${list% *}" "${list##* }"
    run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI what p c f r
    [ "$status" -eq 0 ]
    grep -q '^issue create --title Engine pack failed: TEI, what --body-file ' "${GH_LOG}"
    run grep -q -- '--label' "${GH_LOG}"
    [ "$status" -eq 1 ]
  done
}

@test "a held engine that does not resolve says what to change" {
  printf '%s\n' 'held mlx-lm: mlx-lm 9 does not resolve with these mlx files: no solution' > "${BATS_TEST_TMPDIR}/bump.txt"
  run bash "${REPO_ROOT}/scripts/start_pack_builds.sh" 0123456789abcdef "${BATS_TEST_TMPDIR}/bump.txt"
  [ "$status" -eq 0 ]
  posted_is "The weekly sync did not move mlx-lm to its newest release, so no newer pack is built." \
    "The sync reports:"$'\n\n'"    mlx-lm 9 does not resolve with these mlx files: no solution" \
    "Read the requirements of the newest mlx-lm release. If a newer mlx or mlx-lm release corrects them, the next weekly sync takes it. If not, change the mlx rule in tools/bump_engine_pins.py so that it picks versions that resolve together." \
    "The weekly sync held this engine, so no newer pack is built: mlx-lm 9 does not resolve with these mlx files: no solution"
}

@test "a comment names the kind of the failure in its first line" {
  holds "Engine pack failed: TEI, no published wheel" "another failure"
  run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI "build did not start" p c f r
  [ "$status" -eq 0 ]
  grep -qxF "issue comment 4" "${GH_LOG}"
  [ "$(head -n 1 "${POSTED}")" = "Failure: build did not start." ]
  [ "$(sed -n 3p "${POSTED}")" = "## Problem" ]
}

@test "a raw message with a code fence stays in one longer fence" {
  run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI what p c f 'see ``` here </details> @tobocop2'
  [ "$status" -eq 0 ]
  [ "$(grep -cxF '````' "${POSTED}")" -eq 2 ]
  grep -qxF 'see ``` here </details> @tobocop2' "${POSTED}"
}

@test "an issue that cannot be read gets nothing, and the job fails" {
  holds "Engine pack failed: llama.cpp, not in the pack list" "${FORMAT_RAW}"
  format_failure
  VIEW_FAILS=1 apply
  [ "$status" -eq 1 ]
  posted_nothing
}

@test "a view that fails ends the report with an error" {
  holds "Engine pack failed: TEI" "x"
  VIEW_FAILS=1 run bash "${REPO_ROOT}/scripts/engine_pack_issue.sh" TEI what p c f r
  [ "$status" -ne 0 ]
  posted_nothing
}

@test "a raw message above the argument limit of the system is still reported" {
  export TOOL_STATUS=1
  TOOL_OUTPUT="failed llama.cpp: ${TAG}: bad
fix f
raw $(head -c 200000 /dev/zero | tr '\0' x)
"
  printf '%s' "${TOOL_OUTPUT}" > "${BATS_TEST_TMPDIR}/output"
  unset TOOL_OUTPUT
  printf '%s\n' '#!/usr/bin/env bash' 'cat "${BATS_TEST_TMPDIR}/output"' 'exit 1' > "${BIN}/uv"
  apply
  [ "$status" -eq 1 ]
  grep -qxF "title: Engine pack failed: llama.cpp, not in the pack list" "${GH_LOG}"
  [ "$(wc -c < "${POSTED}")" -lt 65536 ]
}
