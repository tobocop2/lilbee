#!/usr/bin/env bash
# Core-functionality gate for a built lilbee artifact (standalone executable or
# an installed wheel's entrypoint). Drives the user-facing surface end to end:
# bundled extras (self-check-extras), engine inference
# (self-check: chat + embedding), document ingest + search, an export in both
# dataset formats, a RAG ask, an ask that finds the chat model by scanning the
# HuggingFace cache alone, an http-mode crawl, a browser-mode crawl that proves the frozen binary loads
# the crawler's native library and starts Chromium, and a model download that
# proves the download child starts. Models come from a pre-populated models
# directory (the ci-models mirror in CI); only the download leg contacts
# HuggingFace.
#
# Reads:
#   LILBEE_EXE   path to the lilbee entrypoint under test (required)
#   MODELS_DIR   models dir holding the mirror set (default: platform dir)
#   SKIP_CRAWL   set to 1 to skip the crawl legs (artifact lacks the crawler extra)
#                Without it, the crawl legs also skip, with a warning, when the
#                runner cannot resolve the crawl host name after a retried probe.
#                The download leg skips, with a warning, when the runner cannot
#                resolve the model hub name after a retried probe.
#   BROWSER_TIMEOUT  seconds the browser-mode crawl may run, including the
#                    first-use Chromium download (default: 900)
#   DOWNLOAD_MODEL   model ref the download leg pulls (default: nomic-ai/nomic-embed-text-v1.5-GGUF)
#   DOWNLOAD_TIMEOUT seconds the download leg waits for the first progress event (default: 300)

set -euxo pipefail

exe="${LILBEE_EXE:?LILBEE_EXE is required}"

# Run a command under a watchdog when timeout(1) is missing (macOS runners).
# Job control gives the command and the watchdog a process group each, so both
# paths kill whole groups: a timeout takes the command and its children, and a
# finish takes the watchdog and its sleep. Exits 124 on a timeout.
watchdog_timeout() {  # seconds command...
  local secs="$1" cmd_pid watchdog_pid rc=0
  shift
  set -m
  "$@" &
  cmd_pid=$!
  ( sleep "${secs}"; kill -TERM -- "-${cmd_pid}" 2> /dev/null ) &
  watchdog_pid=$!
  set +m
  wait "${cmd_pid}" || rc=$?
  kill -TERM -- "-${watchdog_pid}" 2> /dev/null || true
  wait "${watchdog_pid}" 2> /dev/null || true
  [ "${rc}" -le 128 ] || rc=124
  return "${rc}"
}

# Run a command under a hard time limit.
with_timeout() {  # seconds command...
  if command -v timeout > /dev/null; then
    timeout "$@"
  elif command -v gtimeout > /dev/null; then
    gtimeout "$@"
  else
    watchdog_timeout "$@"
  fi
}

# shellcheck source=tools/qa/default_models_dir.sh
. "$(dirname "${BASH_SOURCE[0]}")/default_models_dir.sh"
models_dir="${MODELS_DIR:-$(default_models_dir)}"
export LILBEE_MODELS_DIR="${models_dir}"

chat_gguf=$(find "${models_dir}" -name 'Qwen3-0.6B-Q8_0.gguf' \( -type f -o -type l \) | head -1)
embed_gguf=$(find "${models_dir}" -name 'nomic-embed-text-v1.5.Q4_K_M.gguf' \( -type f -o -type l \) | head -1)
[ -n "${chat_gguf}" ] || { echo "chat model gguf not found under ${models_dir}" >&2; exit 1; }
[ -n "${embed_gguf}" ] || { echo "embed model gguf not found under ${models_dir}" >&2; exit 1; }

# Leg 0: bundled extras import.
# Skipped with the crawl leg: the check needs the crawler extra.
if [ "${SKIP_CRAWL:-0}" != "1" ]; then
  "${exe}" self-check-extras
fi

# Leg 1: engine inference through the same launch builder the fleet uses.
"${exe}" self-check --chat-model-path "${chat_gguf}" --embed-model-path "${embed_gguf}"

# Legs 2-4 share one isolated knowledge base seeded with a marker document.
# Both model roles default to unconfigured, so the smoke names its refs
# explicitly; they resolve against the mirrored files found above.
work=$(mktemp -d)
# The folder goes on every exit path, a failed leg included. The download leg
# leaves a model in it. A delete that fails must not change the exit code.
trap 'rm -rf "${work}" || true' EXIT
data_dir="${work}/data"
export LILBEE_CHAT_MODEL="Qwen/Qwen3-0.6B-GGUF"
export LILBEE_EMBEDDING_MODEL="nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf"

cat > "${work}/smoke-doc.md" <<'EOF'
# Blue quartz operations manual

The blue quartz resonator array is calibrated to 432 megahertz and must be
kept below 40 degrees. The calibration engineer on record is Ada Marlowe.
EOF

# Leg 2: ingest + search.
# Every captured leg records its exit code and prints what it captured BEFORE
# it asserts. A leg that fails inside a command substitution under `set -e`
# ends the script at the assignment, and the error the CLI printed is lost.
"${exe}" --data-dir "${data_dir}" add "${work}/smoke-doc.md"
rc=0
search_out=$("${exe}" --data-dir "${data_dir}" search "blue quartz resonator") || rc=$?
echo "${search_out}"
[ "${rc}" -eq 0 ] || { echo "FAIL: search exited ${rc}" >&2; exit 1; }
echo "${search_out}" | grep -qi "quartz" || { echo "FAIL: search returned no quartz hit" >&2; exit 1; }

# Leg 2b: export the library in both dataset formats and check the rows. The
# JSONL file is read as it is. The parquet file goes through an import into a
# fresh library, whose JSONL export must hold the same row.
run_leg() {  # name command...
  local name="$1" out rc=0
  shift
  out=$("$@") || rc=$?
  echo "${out}"
  [ "${rc}" -eq 0 ] || { echo "FAIL: ${name} exited ${rc}" >&2; exit 1; }
}
assert_marker_row() {  # name file
  local rows
  cat "$2"
  rows=$(grep -c '' "$2" || true)
  [ "${rows}" -eq 1 ] || { echo "FAIL: ${1} holds ${rows} rows, not 1" >&2; exit 1; }
  grep -q 'smoke-doc\.md' "$2" || { echo "FAIL: ${1} does not name its source" >&2; exit 1; }
  grep -q '432 megahertz' "$2" || { echo "FAIL: ${1} lost the page text" >&2; exit 1; }
}
run_leg "JSONL export" "${exe}" --data-dir "${data_dir}" export "${work}/pages.jsonl"
assert_marker_row "the JSONL export" "${work}/pages.jsonl"
run_leg "parquet export" "${exe}" --data-dir "${data_dir}" export "${work}/pages.parquet"
run_leg "parquet import" "${exe}" --data-dir "${work}/import-data" import "${work}/pages.parquet"
run_leg "export after the import" \
  "${exe}" --data-dir "${work}/import-data" export "${work}/imported.jsonl"
assert_marker_row "the parquet export" "${work}/imported.jsonl"

# Leg 3: RAG ask through the real chat engine. Asserts the pipeline produces
# an answer, not the answer's content: a 0.6B model quoting the document is
# not deterministic, and retrieval correctness is already covered by leg 2.
rc=0
ask_out=$("${exe}" --data-dir "${data_dir}" ask "What frequency is the blue quartz resonator calibrated to?") || rc=$?
echo "${ask_out}"
[ "${rc}" -eq 0 ] || { echo "FAIL: ask exited ${rc}" >&2; exit 1; }
[ -n "$(echo "${ask_out}" | tr -d '[:space:]')" ] || { echo "FAIL: ask returned an empty answer" >&2; exit 1; }
case "${ask_out}" in *"Error:"*) echo "FAIL: ask surfaced an error" >&2; exit 1 ;; esac

# Leg 3b: ask with the chat model found by scanning the HuggingFace cache.
# The mirror restores download records beside the cache, so legs 1 to 3 resolve
# the model from those records and the executable never scans the cache. This
# leg gives it a models folder with the cache folders of the two models and no
# records, so the scan is the only way to find the chat model. The ask needs the
# embedding model too, and that one resolves from its cache folder without a
# scan. The folders are copied with their links followed, because the cache
# links its files into a store outside the folder, and because links are
# unreliable on the Windows runners. The question has no library behind it, so
# the leg checks the resolution and the engine start, not the answer.
cache_only="${work}/cache-only-models"
mkdir -p "${cache_only}"
for cache_dir in models--Qwen--Qwen3-0.6B-GGUF models--nomic-ai--nomic-embed-text-v1.5-GGUF; do
  [ -d "${models_dir}/${cache_dir}" ] \
    || { echo "FAIL: ${cache_dir} not found under ${models_dir}" >&2; exit 1; }
  cp -RL "${models_dir}/${cache_dir}" "${cache_only}/"
done
# A native Windows executable needs a Windows path in the environment.
if command -v cygpath > /dev/null; then
  cache_only=$(cygpath -m "${cache_only}")
fi
rc=0
cache_out=$(LILBEE_MODELS_DIR="${cache_only}" "${exe}" --data-dir "${work}/cache-data" \
  ask "What frequency is the blue quartz resonator calibrated to?") || rc=$?
echo "${cache_out}"
[ "${rc}" -eq 0 ] || { echo "FAIL: ask from the cache folder exited ${rc}" >&2; exit 1; }
[ -n "$(echo "${cache_out}" | tr -d '[:space:]')" ] || { echo "FAIL: ask from the cache folder returned an empty answer" >&2; exit 1; }
case "${cache_out}" in *"Error:"*) echo "FAIL: ask from the cache folder surfaced an error" >&2; exit 1 ;; esac

# Each network leg needs the runner to resolve its host name. One probe with a
# retry decides: a name that never resolves skips that leg with a warning, and
# any failure after it resolves still fails the script. The crawl host decides
# the two crawl legs; the model hub decides the download leg.
crawl_url="https://example.com"
crawl_host="${crawl_url#*://}"
hub_url="https://huggingface.co"
hub_host="${hub_url#*://}"
crawl="run"
[ "${SKIP_CRAWL:-0}" != "1" ] || crawl="off"

# Succeeds when the name resolves. curl exit 6 is its "could not resolve host".
host_resolves() {  # url
  local attempt rc
  for attempt in 1 2 3 4 5; do
    rc=0
    curl -sS -o /dev/null --head --max-time 15 "$1" || rc=$?
    [ "${rc}" -ne 127 ] || { echo "FAIL: the name probe could not run curl" >&2; exit 1; }
    [ "${rc}" -eq 6 ] || return 0
    [ "${attempt}" -eq 5 ] || sleep $((attempt * 10))
  done
  return 1
}

if [ "${crawl}" = "run" ] && ! host_resolves "${crawl_url}"; then
  crawl="skip"
  echo "::warning::artifact smoke skipped both crawl legs: ${crawl_host} did not resolve"
fi

# Leg 4: crawl a URL in the default http render mode (no browser needed) and
# confirm the page text became searchable.
if [ "${crawl}" = "run" ]; then
  "${exe}" --data-dir "${data_dir}" add "${crawl_url}"
  rc=0
  crawl_out=$("${exe}" --data-dir "${data_dir}" search "domain is for use in examples") || rc=$?
  echo "${crawl_out}"
  [ "${rc}" -eq 0 ] || { echo "FAIL: crawl search exited ${rc}" >&2; exit 1; }
  echo "${crawl_out}" | grep -qi "domain is for use in" || { echo "FAIL: crawled page not searchable" >&2; exit 1; }
fi

# Leg 5: crawl one page in browser mode into a fresh knowledge base and a fresh
# Chromium cache. The first crawl downloads Chromium, so the binary must load
# the crawler's native library, fetch the browser, launch it and render the
# page. The cache starts empty, so the headless shell can only be there if this
# crawl installed it: a crawl that ignored the setting and fetched over HTTP
# leaves the cache empty and fails. The hard timeout keeps a hung browser from
# holding the runner.
browser=""
if [ "${crawl}" = "run" ]; then
  browser=", browser crawl"
  browser_data="${work}/browser-data"
  browsers_dir="${work}/browsers"
  mkdir -p "${browsers_dir}"
  # A native Windows executable needs a Windows path in the environment.
  if command -v cygpath > /dev/null; then
    browsers_dir=$(cygpath -m "${browsers_dir}")
  fi
  rc=0
  LILBEE_CRAWL_RENDER_MODE=browser PLAYWRIGHT_BROWSERS_PATH="${browsers_dir}" \
    with_timeout "${BROWSER_TIMEOUT:-900}" \
    "${exe}" --data-dir "${browser_data}" add "${crawl_url}" || rc=$?
  [ "${rc}" -eq 0 ] || { echo "FAIL: browser crawl exited ${rc}" >&2; exit 1; }
  compgen -G "${browsers_dir}/chromium_headless_shell-*/INSTALLATION_COMPLETE" > /dev/null \
    || { echo "FAIL: the browser crawl did not install or launch Chromium" >&2; exit 1; }
  rc=0
  browser_out=$("${exe}" --data-dir "${browser_data}" search "domain is for use in documentation") || rc=$?
  echo "${browser_out}"
  [ "${rc}" -eq 0 ] || { echo "FAIL: browser crawl search exited ${rc}" >&2; exit 1; }
  # Match page body text; the printed URL alone must not satisfy the check.
  echo "${browser_out}" | grep -qi "domain is for use in" || { echo "FAIL: browser-crawled page not searchable" >&2; exit 1; }
fi

# Leg 6: the model download child starts from the built executable.
# A frozen executable starts the child by running itself again. The pull targets
# an empty models dir (no cache hit), and the parent prints a progress event
# above zero only for bytes its child reports. The leg waits for that event and
# then stops the pull if it still runs. On a fast link the whole model has
# arrived by then, so the stop only acts on a slow one.
download=""
if host_resolves "${hub_url}"; then
  download=", model download"
  download_dir="${work}/download"
  mkdir -p "${download_dir}"
  pull_out="${download_dir}/pull.jsonl"
  pull_err="${download_dir}/pull.err"
  PYTHONUNBUFFERED=1 LILBEE_MODELS_DIR="${download_dir}/models" \
    "${exe}" --data-dir "${download_dir}/data" --json model pull "${DOWNLOAD_MODEL:-nomic-ai/nomic-embed-text-v1.5-GGUF}" \
    > "${pull_out}" 2> "${pull_err}" &
  pull_pid=$!
  progressed=0
  for _ in $(seq 1 "${DOWNLOAD_TIMEOUT:-300}"); do
    if grep -Eq '"percent": (0\.[0-9]*[1-9]|[1-9])' "${pull_out}"; then
      progressed=1
      break
    fi
    kill -0 "${pull_pid}" 2> /dev/null || break
    sleep 1
  done
  kill -TERM "${pull_pid}" 2> /dev/null || true
  wait "${pull_pid}" 2> /dev/null || true
  cat "${pull_out}" "${pull_err}"
  [ "${progressed}" -eq 1 ] || { echo "FAIL: the model download child reported no progress" >&2; exit 1; }
else
  download=", download skipped: ${hub_host} did not resolve"
  echo "::warning::artifact smoke skipped the download leg: ${hub_host} did not resolve"
fi

skipped=""
[ "${crawl}" = "off" ] && skipped=" (extras and crawl skipped)"
[ "${crawl}" = "skip" ] && skipped=", crawl skipped: ${crawl_host} did not resolve"
echo "ARTIFACT SMOKE PASSED: extras, self-check, ingest, search, export, ask${browser}${skipped}${download}"
