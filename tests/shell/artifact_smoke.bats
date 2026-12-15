#!/usr/bin/env bats
# tools/qa/artifact_smoke.sh against a stubbed lilbee entrypoint.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/tools/qa/artifact_smoke.sh"
  FIXTURE="${BATS_TEST_TMPDIR}/fx"
  mkdir -p "${FIXTURE}/bin" "${FIXTURE}/models" "${FIXTURE}/models/models--Qwen--Qwen3-0.6B-GGUF"
  touch "${FIXTURE}/models/Qwen3-0.6B-Q8_0.gguf" \
        "${FIXTURE}/models/nomic-embed-text-v1.5.Q4_K_M.gguf"
  cp "${BATS_TEST_DIRNAME}/stubs/lilbee-smoke" "${FIXTURE}/bin/lilbee"
  cp "${BATS_TEST_DIRNAME}/stubs/curl-smoke" "${FIXTURE}/bin/curl"
  cp "${BATS_TEST_DIRNAME}/stubs/sleep" "${FIXTURE}/bin/sleep"
  cp "${BATS_TEST_DIRNAME}/stubs/timeout-smoke" "${FIXTURE}/bin/timeout"
  chmod +x "${FIXTURE}/bin/lilbee" "${FIXTURE}/bin/curl" "${FIXTURE}/bin/sleep" "${FIXTURE}/bin/timeout"
  CALLS="${FIXTURE}/calls"
  CURL_CALLS="${FIXTURE}/curl-calls"
  SLEEPS="${FIXTURE}/sleeps"
  SCAN_CALLS="${FIXTURE}/scan-calls"
  : > "${CALLS}"
  : > "${CURL_CALLS}"
  : > "${SLEEPS}"
  : > "${SCAN_CALLS}"
}

smoke() {
  LILBEE_EXE="${FIXTURE}/bin/lilbee" MODELS_DIR="${FIXTURE}/models" \
  SMOKE_CALLS="${CALLS}" SMOKE_CRAWL_INDEXED="${SMOKE_CRAWL_INDEXED:-1}" \
  SMOKE_FAIL_LEG="${SMOKE_FAIL_LEG:-}" SMOKE_BROWSER_INDEXED="${SMOKE_BROWSER_INDEXED:-1}" \
  SMOKE_NO_BROWSER="${SMOKE_NO_BROWSER:-0}" SMOKE_BROWSER_URL_ONLY="${SMOKE_BROWSER_URL_ONLY:-0}" \
  SMOKE_CURL_CALLS="${CURL_CALLS}" SMOKE_RESOLVE_FAILS="${SMOKE_RESOLVE_FAILS:-0}" \
  SMOKE_SCAN_CALLS="${SCAN_CALLS}" SMOKE_CHAT_STATUS="${SMOKE_CHAT_STATUS:-ready}" \
  SMOKE_CHAT_COMPLETION="${SMOKE_CHAT_COMPLETION:-answered}" WARM_TIMEOUT="${WARM_TIMEOUT:-}" \
  SMOKE_CURL_EXIT="${SMOKE_CURL_EXIT:-}" SLEEP_LOG="${SLEEPS}" \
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
printed_as_output() {
  printf '%s\n' "$1" | grep -q '^Error: the search leg'
}

@test "control: the old leg names neither the failing leg nor its exit code" {
  run old_leg
  [ "$status" -ne 0 ]
  [[ "$output" != *"FAIL: search exited"* ]]
  ! printed_as_output "$output"
}

@test "every leg runs and the gate passes" {
  run smoke
  [ "$status" -eq 0 ]
  [[ "$(cat "${CALLS}")" == *"self-check-extras"* ]]
  [[ "$(cat "${CALLS}")" == *"search blue quartz resonator"* ]]
  [[ "$(cat "${CALLS}")" == *"ask What frequency"* ]]
  [[ "$(cat "${CALLS}")" == *"add https://example.com"* ]]
  [[ "$output" == *"ARTIFACT SMOKE PASSED: extras, self-check, ingest, search, ask"* ]]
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
  printed_as_output "$output"
  [[ "$output" == *"FAIL: search exited 3"* ]]
}

@test "a failing ask leg prints the error the CLI printed, then fails" {
  SMOKE_FAIL_LEG=ask run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"could not reach the engine"* ]]
  [[ "$output" == *"FAIL: ask exited 3"* ]]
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
  [[ "$output" == *"ARTIFACT SMOKE PASSED: extras, self-check, ingest, search, ask, browser crawl"* ]]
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

@test "a host name that never resolves skips both crawl legs with a warning" {
  SMOKE_RESOLVE_FAILS=always run smoke
  [ "$status" -eq 0 ]
  [[ "$output" == *"::warning::"*"example.com"* ]]
  [[ "$output" == *"ARTIFACT SMOKE PASSED: extras, self-check, ingest, search, ask, cache scan, crawl skipped: example.com did not resolve"* ]]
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
  [ "$(wc -l < "${SLEEPS}")" -ge 2 ]
  [ "$(slept)" -gt 0 ]
  prev=0
  while read -r secs; do
    [ "${secs}" -gt "${prev}" ]
    prev="${secs}"
  done < "${SLEEPS}"
}

@test "a curl exit other than could-not-resolve counts as a name that resolved" {
  for code in 7 28; do
    : > "${CALLS}"; : > "${CURL_CALLS}"
    SMOKE_CURL_EXIT="${code}" run smoke
    [ "$status" -eq 0 ]
    [ "$(wc -l < "${CURL_CALLS}")" -eq 1 ]
    [[ "$(cat "${CALLS}")" == *"add https://example.com [render=browser]"* ]]
    [[ "$output" != *"::warning::"* ]]
  done
}

@test "a host name that resolves on a retry runs both crawl legs" {
  SMOKE_RESOLVE_FAILS=2 run smoke
  [ "$status" -eq 0 ]
  [ "$(wc -l < "${CURL_CALLS}")" -eq 3 ]
  [[ "$(cat "${CALLS}")" == *"add https://example.com [render=]"* ]]
  [[ "$(cat "${CALLS}")" == *"add https://example.com [render=browser]"* ]]
  [[ "$output" == *"ARTIFACT SMOKE PASSED: extras, self-check, ingest, search, ask, browser crawl"* ]]
  [[ "$output" != *"::warning::"* ]]
}

@test "a host name that resolves on the first try is probed once" {
  run smoke
  [ "$status" -eq 0 ]
  [ "$(wc -l < "${CURL_CALLS}")" -eq 1 ]
  [ -z "$(cat "${SLEEPS}")" ]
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

@test "SKIP_CRAWL runs no name probe" {
  SKIP_CRAWL=1 SMOKE_RESOLVE_FAILS=always run smoke
  [ "$status" -eq 0 ]
  [ ! -s "${CURL_CALLS}" ]
  [[ "$output" == *"ask, cache scan (extras and crawl skipped)"* ]]
  [[ "$output" != *"::warning::"* ]]
}

@test "the cache-scan leg boots serve against a cache-only models dir with the bare chat ref" {
  run smoke
  [ "$status" -eq 0 ]
  [ "$(grep -c '^serve --port 9124' "${CALLS}")" -eq 1 ]
  [[ "$(grep '^serve models_dir=' "${CALLS}")" == *"cache-models"* ]]
  [[ "$(grep '^serve models_dir=' "${CALLS}")" == *"embedding_ref=" ]]
  [[ "$(cat "${SCAN_CALLS}")" == *"/api/health"* ]]
  [[ "$(cat "${SCAN_CALLS}")" == *"Bearer stub-session-token"* ]]
  [[ "$(cat "${SCAN_CALLS}")" == *"/v1/chat/completions"* ]]
  [[ "$(cat "${SCAN_CALLS}")" == *"Qwen/Qwen3-0.6B-GGUF"* ]]
  [[ "$output" == *"ARTIFACT SMOKE PASSED: extras, self-check, ingest, search, ask, browser crawl, cache scan"* ]]
}

@test "a chat warm that errors over the cache scan fails the gate" {
  SMOKE_CHAT_STATUS=error run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"FAIL: the cache scan could not warm the chat engine"* ]]
  [[ "$output" == *"chat_error"* ]]
  [[ "$output" != *"ARTIFACT SMOKE PASSED"* ]]
}

@test "a chat engine that never warms over the cache scan fails within its bound" {
  started=${SECONDS}
  WARM_TIMEOUT=3 SMOKE_CHAT_STATUS=loading run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"FAIL: the chat engine never warmed over the cache scan"* ]]
  [ $(( SECONDS - started )) -lt 60 ]
  [[ "$output" != *"ARTIFACT SMOKE PASSED"* ]]
}

@test "a cache-scan completion with an empty answer fails the gate" {
  SMOKE_CHAT_COMPLETION=empty run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"FAIL: the cache-scan completion answer was empty"* ]]
  [[ "$output" != *"ARTIFACT SMOKE PASSED"* ]]
}

@test "a missing chat cache folder fails the gate at the cache-scan leg" {
  rm -rf "${FIXTURE}/models/models--Qwen--Qwen3-0.6B-GGUF"
  run smoke
  [ "$status" -eq 1 ]
  [[ "$output" == *"chat model cache folder not found"* ]]
  [[ "$(cat "${CALLS}")" == *"ask What frequency"* ]]
}
