#!/usr/bin/env bats
# tools/qa/artifact_smoke.sh against a stubbed lilbee entrypoint.

setup() {
  load helpers
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/tools/qa/artifact_smoke.sh"
  FIXTURE="${BATS_TEST_TMPDIR}/fx"
  mkdir -p "${FIXTURE}/bin" "${FIXTURE}/models"
  touch "${FIXTURE}/models/Qwen3-0.6B-Q8_0.gguf" \
        "${FIXTURE}/models/nomic-embed-text-v1.5.Q4_K_M.gguf"
  # The mirror holds download records beside the HuggingFace cache folders.
  # Each cache folder links its snapshot file to a blob outside the folder.
  mkdir -p "${FIXTURE}/models/manifests" "${FIXTURE}/models/blobs"
  touch "${FIXTURE}/models/manifests/record.json" "${FIXTURE}/models/blobs/weights"
  for cache_dir in models--Qwen--Qwen3-0.6B-GGUF models--nomic-ai--nomic-embed-text-v1.5-GGUF; do
    mkdir -p "${FIXTURE}/models/${cache_dir}/snapshots/rev"
    ln -s ../../../blobs/weights "${FIXTURE}/models/${cache_dir}/snapshots/rev/weights.gguf"
  done
  cp "${BATS_TEST_DIRNAME}/stubs/lilbee-smoke" "${FIXTURE}/bin/lilbee"
  cp "${BATS_TEST_DIRNAME}/stubs/curl-smoke" "${FIXTURE}/bin/curl"
  cp "${BATS_TEST_DIRNAME}/stubs/sleep" "${FIXTURE}/bin/sleep"
  cp "${BATS_TEST_DIRNAME}/stubs/timeout-smoke" "${FIXTURE}/bin/timeout"
  chmod +x "${FIXTURE}/bin/lilbee" "${FIXTURE}/bin/curl" "${FIXTURE}/bin/sleep" "${FIXTURE}/bin/timeout"
  CALLS="${FIXTURE}/calls"
  CURL_CALLS="${FIXTURE}/curl-calls"
  SLEEPS="${FIXTURE}/sleeps"
  ASK_MODELS="${FIXTURE}/ask-models"
  : > "${ASK_MODELS}"
  : > "${CALLS}"
  : > "${CURL_CALLS}"
  : > "${SLEEPS}"
}

smoke() {
  LILBEE_EXE="${FIXTURE}/bin/lilbee" MODELS_DIR="${FIXTURE}/models" \
  SMOKE_CALLS="${CALLS}" SMOKE_ASK_MODELS="${ASK_MODELS}" SMOKE_CRAWL_INDEXED="${SMOKE_CRAWL_INDEXED:-1}" \
  SMOKE_FAIL_LEG="${SMOKE_FAIL_LEG:-}" SMOKE_BROWSER_INDEXED="${SMOKE_BROWSER_INDEXED:-1}" \
  SMOKE_NO_BROWSER="${SMOKE_NO_BROWSER:-0}" SMOKE_BROWSER_URL_ONLY="${SMOKE_BROWSER_URL_ONLY:-0}" \
  SMOKE_CURL_CALLS="${CURL_CALLS}" SMOKE_RESOLVE_FAILS="${SMOKE_RESOLVE_FAILS:-0}" \
  SMOKE_CURL_EXIT="${SMOKE_CURL_EXIT:-}" SLEEP_LOG="${SLEEPS}" \
  SMOKE_JSONL_ROWS="${SMOKE_JSONL_ROWS:-page}" SMOKE_PARQUET_ROWS="${SMOKE_PARQUET_ROWS:-page}" \
  SMOKE_PULL="${SMOKE_PULL:-progress}" SMOKE_PULL_DIR="${FIXTURE}/pull-dir" \
  SMOKE_PULL_PID="${FIXTURE}/pull-pid" SMOKE_PULL_READY="${FIXTURE}/pull-ready" \
  SMOKE_HUB_RESOLVE_FAILS="${SMOKE_HUB_RESOLVE_FAILS:-0}" DOWNLOAD_TIMEOUT="${DOWNLOAD_TIMEOUT:-5}" \
  SKIP_CRAWL="${SKIP_CRAWL:-0}" PATH="${FIXTURE}/bin:${PATH}" \
  bash "${SCRIPT}"
}

# A captured leg as it stood before the fix: the command substitution runs
# under set -e, and its output is printed on the following line.
old_leg() {
  SMOKE_CALLS="${CALLS}" SMOKE_FAIL_LEG=search \
  bash -c '
    set -euxo pipefail
    search_out=$("$1" search "blue quartz resonator")
    echo "${search_out}"
    echo "${search_out}" | grep -qi quartz
  ' _ "${FIXTURE}/bin/lilbee"
}

# The error the CLI printed reaches the log as a line of its own, rather than
# inside the `set -x` trace of the assignment that swallowed it.
printed_as_output() {  # output leg
  printf '%s\n' "$1" | grep -q "^Error: the ${2} leg"
}

@test "control: the old leg names neither the failing leg nor its exit code" {
  run old_leg
  [ "$status" -ne 0 ]
  [[ "$output" != *"FAIL: search exited"* ]]
  ! printed_as_output "$output" search
}

@test "every leg runs and the gate passes" {
  run smoke
  [ "$status" -eq 0 ]
  [[ "$(cat "${CALLS}")" == *"self-check-extras"* ]]
  [[ "$(cat "${CALLS}")" == *"search blue quartz resonator"* ]]
  [[ "$(cat "${CALLS}")" == *"ask What frequency"* ]]
  [[ "$(cat "${CALLS}")" == *"add https://example.com"* ]]
  [[ "$output" == *"ARTIFACT SMOKE PASSED: extras, self-check, ingest, search, export, ask"* ]]
}

@test "a crawled page that is not searchable fails the gate" {
  SMOKE_CRAWL_INDEXED=0 run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"crawled page not searchable"* ]]
  [[ "$output" != *"ARTIFACT SMOKE PASSED"* ]]
}

@test "a crawled page that is not searchable still ran ingest, search and ask" {
  SMOKE_CRAWL_INDEXED=0 run smoke
  [ "$status" -eq 1 ]
  [[ "$(cat "${CALLS}")" == *"search blue quartz resonator"* ]]
  [[ "$(cat "${CALLS}")" == *"ask What frequency"* ]]
}

@test "a failing search leg prints the error the CLI printed, then fails" {
  SMOKE_FAIL_LEG=search run smoke
  [ "$status" -eq 1 ]
  printed_as_output "$output" search
  [[ "$output" == *"FAIL: search exited 3"* ]]
}

@test "the gate exports both formats and imports the parquet file" {
  run smoke
  [ "$status" -eq 0 ]
  [ "$(grep -c '^export .*/pages\.jsonl ' "${CALLS}")" -eq 1 ]
  [ "$(grep -c '^export .*/pages\.parquet ' "${CALLS}")" -eq 1 ]
  [ "$(grep -c '^import .*/pages\.parquet ' "${CALLS}")" -eq 1 ]
}

data_dir_of() {  # command file
  sed -n "s|^${1} .*/${2} .*\\[data-dir=\\(.*\\)\\]\$|\\1|p" "${CALLS}"
}

@test "the parquet file goes into a library of its own, and that library is exported" {
  run smoke
  [ "$status" -eq 0 ]
  exported="$(data_dir_of export pages.parquet)"
  imported="$(data_dir_of import pages.parquet)"
  [ -n "${exported}" ]
  [ -n "${imported}" ]
  [ "${imported}" != "${exported}" ]
  [ "$(data_dir_of export imported.jsonl)" = "${imported}" ]
}

@test "an export or an import that fails prints its error, then fails the gate" {
  while read -r leg name; do
    SMOKE_FAIL_LEG="${leg}" run smoke < /dev/null
    [ "$status" -eq 1 ]
    printed_as_output "$output" "${leg}"
    [[ "$output" == *"FAIL: ${name} exited 3"* ]]
    [[ "$output" != *"ARTIFACT SMOKE PASSED"* ]]
  done <<'LEGS'
export-jsonl JSONL export
export-parquet parquet export
import parquet import
export-imported export after the import
LEGS
}

@test "an export with the wrong rows fails the gate" {
  while read -r rows message; do
    SMOKE_JSONL_ROWS="${rows}" run smoke < /dev/null
    [ "$status" -eq 1 ]
    [[ "$output" == *"FAIL: the JSONL export ${message}"* ]]
    SMOKE_PARQUET_ROWS="${rows}" run smoke < /dev/null
    [ "$status" -eq 1 ]
    [[ "$output" == *"FAIL: the parquet export ${message}"* ]]
  done <<'ROWS'
none holds 0 rows, not 1
doubled holds 2 rows, not 1
no-source does not name its source
no-text lost the page text
ROWS
}

@test "a failing ask leg prints the error the CLI printed, then fails" {
  SMOKE_FAIL_LEG=ask run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"could not reach the engine"* ]]
  [[ "$output" == *"FAIL: ask exited 3"* ]]
}

@test "a second ask runs from a folder that holds only the two cache folders" {
  run smoke
  [ "$status" -eq 0 ]
  [ "$(wc -l < "${ASK_MODELS}")" -eq 2 ]
  [[ "$(sed -n 1p "${ASK_MODELS}")" == *"manifests "* ]]
  [ "$(sed -n 2p "${ASK_MODELS}")" = "models--Qwen--Qwen3-0.6B-GGUF models--nomic-ai--nomic-embed-text-v1.5-GGUF " ]
}

@test "a failing ask from the cache folder prints the error, then fails" {
  SMOKE_FAIL_LEG=cache-ask run smoke
  [ "$status" -eq 1 ]
  [ "$(wc -l < "${ASK_MODELS}")" -eq 2 ]
  [[ "$output" == *"could not reach the engine"* ]]
  [[ "$output" == *"FAIL: ask from the cache folder exited 3"* ]]
  [[ "$output" != *"ARTIFACT SMOKE PASSED"* ]]
}

@test "an ask from the cache folders that prints an error and exits 0 fails the gate" {
  SMOKE_FAIL_LEG=cache-ask-error run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"FAIL: ask from the cache folder surfaced an error"* ]]
  [[ "$output" != *"ARTIFACT SMOKE PASSED"* ]]
}

@test "an ask from the cache folders that prints nothing fails the gate" {
  SMOKE_FAIL_LEG=cache-ask-empty run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"FAIL: ask from the cache folder returned an empty answer"* ]]
  [[ "$output" != *"ARTIFACT SMOKE PASSED"* ]]
}

@test "the cache folders are copied with no link left in them" {
  run smoke
  [ "$status" -eq 0 ]
  # Control: the mirror the first ask sees holds links, and the stub reports them.
  [[ "$(sed -n 1p "${ASK_MODELS}")" == *LINK ]]
  [ "$(sed -n 2p "${ASK_MODELS}")" = "models--Qwen--Qwen3-0.6B-GGUF models--nomic-ai--nomic-embed-text-v1.5-GGUF " ]
}

@test "a models folder without the chat cache folder fails before the cache ask" {
  rm -r "${FIXTURE}/models/models--Qwen--Qwen3-0.6B-GGUF"
  run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"models--Qwen--Qwen3-0.6B-GGUF not found under"* ]]
  [ "$(wc -l < "${ASK_MODELS}")" -eq 1 ]
}

@test "a models folder without the embedding cache folder fails before the cache ask" {
  rm -r "${FIXTURE}/models/models--nomic-ai--nomic-embed-text-v1.5-GGUF"
  run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"models--nomic-ai--nomic-embed-text-v1.5-GGUF not found under"* ]]
  [ "$(wc -l < "${ASK_MODELS}")" -eq 1 ]
}

@test "a failing crawl search leg prints the error the CLI printed, then fails" {
  SMOKE_FAIL_LEG=crawl run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"could not reach the engine"* ]]
  [[ "$output" == *"FAIL: crawl search exited 3"* ]]
}

@test "the gate crawls one page in browser mode and only that crawl" {
  run smoke
  [ "$status" -eq 0 ]
  [ "$(grep -c 'render=browser' "${CALLS}")" -ge 1 ]
  [ "$(grep -c '^add https://.*render=browser' "${CALLS}")" -eq 1 ]
  [[ "$(cat "${CALLS}")" == *"add https://example.com [render=]"* ]]
  [[ "$output" == *"ARTIFACT SMOKE PASSED: extras, self-check, ingest, search, export, ask, browser crawl"* ]]
}

@test "a browser-mode crawl that cannot start fails the gate with its error" {
  SMOKE_FAIL_LEG=browser run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"could not reach the engine"* ]]
  [[ "$output" == *"FAIL: browser crawl exited 3"* ]]
  [[ "$output" != *"ARTIFACT SMOKE PASSED"* ]]
}

@test "a browser-mode page that is not searchable fails the gate" {
  SMOKE_BROWSER_INDEXED=0 run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"browser-crawled page not searchable"* ]]
}

@test "a failing browser-mode search prints the error, then fails" {
  SMOKE_FAIL_LEG=browser-search run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"FAIL: browser crawl search exited 3"* ]]
}

@test "a browser-mode crawl that installs no Chromium fails the gate" {
  SMOKE_NO_BROWSER=1 run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"did not install or launch Chromium"* ]]
  [[ "$output" != *"ARTIFACT SMOKE PASSED"* ]]
}

@test "a printed URL alone does not make the browser-crawled page searchable" {
  SMOKE_BROWSER_URL_ONLY=1 run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"browser-crawled page not searchable"* ]]
}

# The watchdog under test, loaded from the script without running any leg.
load_watchdog() {
  eval "$(sed -n '/^watchdog_timeout()/,/^}/p' "${SCRIPT}")"
}

# Count live processes whose command line holds the marker.
live_with() {
  pgrep -f "$1" | grep -vx "$$" | wc -l | tr -d ' '
}

# The watchdog sends SIGTERM and returns; the signalled processes exit a
# moment later. Poll until none holds the marker, for at most 10 s, so a
# loaded host does not fail the test. A process that outlives the bound
# still fails it.
none_left_with() {
  local deadline=$(( SECONDS + 10 ))
  while [ "$(live_with "$1")" -ne 0 ]; do
    [ "${SECONDS}" -lt "${deadline}" ] || return 1
    sleep 0.05
  done
}

@test "the leftover check waits for a process that is slow to exit" {
  : > "${BATS_TEST_TMPDIR}/looks"
  live_with() {
    echo >> "${BATS_TEST_TMPDIR}/looks"
    if [ "$(wc -l < "${BATS_TEST_TMPDIR}/looks")" -lt 3 ]; then echo 1; else echo 0; fi
  }
  none_left_with marker
  [ "$(wc -l < "${BATS_TEST_TMPDIR}/looks")" -eq 3 ]
}

@test "the leftover check fails for a process that outlives its bound" {
  live_with() { echo 1; }
  # A plain variable as the clock: each wait adds one second and real time adds none.
  unset SECONDS
  SECONDS=0
  waits=0
  sleep() { SECONDS=$((SECONDS + 1)); waits=$((waits + 1)); }
  rc=0
  none_left_with marker || rc=$?
  [ "${rc}" -eq 1 ]
  [ "${waits}" -eq 10 ]
}

@test "the watchdog leaves no process behind when the command finishes" {
  load_watchdog
  watchdog_timeout 31.37 sh -c 'sleep 0.1; true'
  none_left_with 'sleep 31\.37'
}

@test "the watchdog kills the command and its children on a timeout" {
  load_watchdog
  rc=0
  watchdog_timeout 1 sh -c 'sleep 47.5 & sleep 47.6; wait' || rc=$?
  [ "${rc}" -eq 124 ]
  none_left_with 'sleep 47\.[56]'
}

@test "a missing model gguf fails before any leg runs" {
  rm "${FIXTURE}/models/Qwen3-0.6B-Q8_0.gguf"
  run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"chat model gguf not found"* ]]
  [ ! -s "${CALLS}" ]
}

@test "SKIP_CRAWL leaves the extras and crawl legs unrun" {
  SKIP_CRAWL=1 run smoke
  [ "$status" -eq 0 ]
  [[ "$(cat "${CALLS}")" != *"self-check-extras"* ]]
  [[ "$(cat "${CALLS}")" != *"add https://example.com"* ]]
  [ "$(grep -c 'render=browser' "${CALLS}")" -eq 0 ]
  [[ "$output" == *"(extras and crawl skipped)"* ]]
}

# Total seconds the script asked sleep for.
slept() {
  awk '{ total += $1 } END { print total + 0 }' "${SLEEPS}"
}

# The sleeps of the name probes: the one second sleeps belong to the download poll.
probe_sleeps() {
  grep -vx 1 "${SLEEPS}" || true
}

# Number of probes that went to a host.
probes_of() {  # host
  grep -cF -- "$1" "${CURL_CALLS}" || true
}

@test "a host name that never resolves skips both crawl legs with a warning" {
  SMOKE_RESOLVE_FAILS=always run smoke
  [ "$status" -eq 0 ]
  [[ "$output" == *"::warning::"*"example.com"* ]]
  [[ "$output" == *"ARTIFACT SMOKE PASSED: extras, self-check, ingest, search, export, ask, crawl skipped: example.com did not resolve"* ]]
  [[ "$output" != *"browser crawl"* ]]
  [[ "$(cat "${CALLS}")" != *"add https://"* ]]
}

@test "a host name that never resolves still runs extras, ingest, search and ask" {
  SMOKE_RESOLVE_FAILS=always run smoke
  [ "$status" -eq 0 ]
  [[ "$(cat "${CALLS}")" == *"self-check-extras"* ]]
  [[ "$(cat "${CALLS}")" == *"search blue quartz resonator"* ]]
  [[ "$(cat "${CALLS}")" == *"ask What frequency"* ]]
}

@test "the name probe retries at least three times within 300 seconds" {
  SMOKE_RESOLVE_FAILS=always run smoke
  [ "$status" -eq 0 ]
  [ "$(wc -l < "${CURL_CALLS}")" -ge 3 ]
  [ "$(slept)" -lt 300 ]
}

@test "every name probe call limits its own run time to 30 seconds or less" {
  SMOKE_RESOLVE_FAILS=always run smoke
  [ "$status" -eq 0 ]
  [ -s "${CURL_CALLS}" ]
  while read -r line; do
    [[ "${line}" =~ --max-time\ ([0-9]+) ]]
    [ "${BASH_REMATCH[1]}" -le 30 ]
  done < "${CURL_CALLS}"
}

@test "the name probe waits longer after each failed attempt" {
  SMOKE_RESOLVE_FAILS=always run smoke
  [ "$status" -eq 0 ]
  [ "$(probe_sleeps | wc -l)" -ge 2 ]
  [ "$(slept)" -gt 0 ]
  prev=0
  while read -r secs; do
    [ "${secs}" -gt "${prev}" ]
    prev="${secs}"
  done < <(probe_sleeps)
}

@test "a curl exit other than could-not-resolve counts as a name that resolved" {
  for code in 7 28; do
    : > "${CALLS}"; : > "${CURL_CALLS}"
    [ ! -e "${FIXTURE}/pull-ready" ] || mv "${FIXTURE}/pull-ready" "${FIXTURE}/pull-ready.${code}"
    SMOKE_CURL_EXIT="${code}" run smoke
    [ "$status" -eq 0 ]
    [ "$(probes_of example.com)" -eq 1 ]
    [ "$(probes_of huggingface.co)" -eq 1 ]
    [[ "$(cat "${CALLS}")" == *"model pull"* ]]
    [[ "$(cat "${CALLS}")" == *"add https://example.com [render=browser]"* ]]
    [[ "$output" != *"::warning::"* ]]
  done
}

@test "a host name that resolves on a retry runs both crawl legs" {
  SMOKE_RESOLVE_FAILS=2 run smoke
  [ "$status" -eq 0 ]
  [ "$(probes_of example.com)" -eq 3 ]
  [[ "$(cat "${CALLS}")" == *"add https://example.com [render=]"* ]]
  [[ "$(cat "${CALLS}")" == *"add https://example.com [render=browser]"* ]]
  [[ "$output" == *"ARTIFACT SMOKE PASSED: extras, self-check, ingest, search, export, ask, browser crawl"* ]]
  [[ "$output" != *"::warning::"* ]]
}

@test "a host name that resolves on the first try is probed once" {
  run smoke
  [ "$status" -eq 0 ]
  [ "$(probes_of example.com)" -eq 1 ]
  [ "$(probes_of huggingface.co)" -eq 1 ]
  [ -z "$(probe_sleeps)" ]
}

@test "a crawl that fails after the name resolved still fails the gate" {
  SMOKE_FAIL_LEG=crawl SMOKE_RESOLVE_FAILS=1 run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"FAIL: crawl search exited 3"* ]]
  [[ "$output" != *"ARTIFACT SMOKE PASSED"* ]]
}

@test "a probe tool that cannot run fails the gate instead of skipping" {
  SMOKE_CURL_EXIT=127 run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"FAIL: the name probe could not run curl"* ]]
  [[ "$output" != *"ARTIFACT SMOKE PASSED"* ]]
}

@test "SKIP_CRAWL probes no crawl host" {
  SKIP_CRAWL=1 SMOKE_RESOLVE_FAILS=always run smoke
  [ "$status" -eq 0 ]
  [ "$(probes_of example.com)" -eq 0 ]
  [ "$(probes_of huggingface.co)" -eq 1 ]
  [[ "$output" == *"ask (extras and crawl skipped)"* ]]
  [[ "$output" != *"::warning::"* ]]
}

@test "the gate pulls one model into an empty models dir and stops the pull" {
  run smoke
  [ "$status" -eq 0 ]
  [[ "$(cat "${CALLS}")" == *"model pull nomic-ai/nomic-embed-text-v1.5-GGUF"* ]]
  [ "$(grep -c '^model pull' "${CALLS}")" -eq 1 ]
  [[ "$(cat "${FIXTURE}/pull-dir")" == *"/download/models" ]]
  [[ "$(cat "${FIXTURE}/pull-dir")" != "${FIXTURE}/models" ]]
  [[ "$output" == *"ask, browser crawl, model download"* ]]
  ! kill -0 "$(cat "${FIXTURE}/pull-pid")" 2> /dev/null
}

@test "a pull whose child reports no bytes fails the gate" {
  SMOKE_PULL=silent run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"FAIL: the model download child reported no progress"* ]]
  [[ "$output" != *"ARTIFACT SMOKE PASSED"* ]]
  ! kill -0 "$(cat "${FIXTURE}/pull-pid")" 2> /dev/null
}

@test "a pull that dies before any bytes fails the gate and prints its error" {
  SMOKE_PULL=dies run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"the download process stopped"* ]]
  [[ "$output" == *"FAIL: the model download child reported no progress"* ]]
}

@test "a model hub name that never resolves skips the download leg with a warning" {
  SMOKE_HUB_RESOLVE_FAILS=always run smoke
  [ "$status" -eq 0 ]
  [[ "$output" == *"::warning::"*"download leg: huggingface.co did not resolve"* ]]
  [[ "$(cat "${CALLS}")" != *"model pull"* ]]
  [[ "$output" == *"browser crawl, download skipped: huggingface.co did not resolve"* ]]
}

@test "a model hub name that resolves on a retry runs the download leg" {
  SMOKE_HUB_RESOLVE_FAILS=2 run smoke
  [ "$status" -eq 0 ]
  [ "$(probes_of huggingface.co)" -eq 3 ]
  [[ "$(cat "${CALLS}")" == *"model pull"* ]]
}

@test "a crawl host name that never resolves still runs the download leg" {
  SMOKE_RESOLVE_FAILS=always run smoke
  [ "$status" -eq 0 ]
  [[ "$(cat "${CALLS}")" == *"model pull"* ]]
  [[ "$output" == *"crawl skipped: example.com did not resolve, model download"* ]]
}

@test "SKIP_CRAWL still runs the download leg" {
  SKIP_CRAWL=1 run smoke
  [ "$status" -eq 0 ]
  [[ "$(cat "${CALLS}")" == *"model pull"* ]]
}

@test "the pull asks for JSON events" {
  run smoke
  [ "$status" -eq 0 ]
  grep -qx 'pull-json=1' "${CALLS}"
}

@test "a pull that dies stops the poll at once instead of waiting out the timeout" {
  SMOKE_PULL=dies DOWNLOAD_TIMEOUT=30 run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"FAIL: the model download child reported no progress"* ]]
  [ "$(grep -cx 1 "${SLEEPS}")" -le 3 ]
}

@test "the work folder is gone after a pass" {
  mkdir -p "${FIXTURE}/tmp"
  TMPDIR="${FIXTURE}/tmp" run smoke
  [ "$status" -eq 0 ]
  [ -z "$(ls -A "${FIXTURE}/tmp")" ]
}

@test "a delete that fails keeps the exit code of a pass" {
  mkdir -p "${FIXTURE}/tmp"
  printf '#!/bin/sh\nexit 1\n' > "${FIXTURE}/bin/rm"
  chmod +x "${FIXTURE}/bin/rm"
  TMPDIR="${FIXTURE}/tmp" run smoke
  [ "$status" -eq 0 ]
  [ -n "$(ls -A "${FIXTURE}/tmp")" ]
}

@test "a delete that fails keeps the exit code of a failed leg" {
  mkdir -p "${FIXTURE}/tmp"
  printf '#!/bin/sh\nexit 1\n' > "${FIXTURE}/bin/rm"
  chmod +x "${FIXTURE}/bin/rm"
  TMPDIR="${FIXTURE}/tmp" SMOKE_FAIL_LEG=ask run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"FAIL: ask exited 3"* ]]
  [ -n "$(ls -A "${FIXTURE}/tmp")" ]
}

@test "a recursive delete that fails keeps the exit code of a pass and leaves the folder" {
  mkdir -p "${FIXTURE}/tmp"
  stub_failing_rm "${FIXTURE}/failrm"
  PATH="${FIXTURE}/failrm:${PATH}" TMPDIR="${FIXTURE}/tmp" run smoke
  [ "$status" -eq 0 ]
  [ -n "$(ls -A "${FIXTURE}/tmp")" ]
}

@test "the work folder is gone after a failed leg" {
  mkdir -p "${FIXTURE}/tmp"
  TMPDIR="${FIXTURE}/tmp" SMOKE_FAIL_LEG=ask run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"FAIL: ask exited 3"* ]]
  [ -z "$(ls -A "${FIXTURE}/tmp")" ]
}
