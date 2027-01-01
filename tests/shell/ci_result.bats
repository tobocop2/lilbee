#!/usr/bin/env bats
# scripts/ci_result.sh decides the one required check from the needed jobs' results.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/scripts/ci_result.sh"
  CI="${REPO_ROOT}/.github/workflows/ci.yml"
}

# needs name:result ... -> the JSON GitHub gives for toJSON(needs).
needs() {
  local entry out=""
  for entry in "$@"; do
    out="${out}${out:+,}\"${entry%%:*}\":{\"result\":\"${entry#*:}\",\"outputs\":{}}"
  done
  printf '{%s}' "${out}"
}

gate() {
  NEEDS_JSON="$1" bash "${SCRIPT}" changes
}

@test "every needed job passing passes" {
  run gate "$(needs changes:success lint:success test:success)"
  [ "$status" -eq 0 ]
}

@test "jobs skipped because their paths did not change pass" {
  run gate "$(needs changes:success lint:skipped test:skipped flake:skipped)"
  [ "$status" -eq 0 ]
}

@test "a failed job fails the gate and is named" {
  run gate "$(needs changes:success lint:success test:failure)"
  [ "$status" -eq 1 ]
  [[ "$output" == *"test"* ]]
}

@test "a cancelled job fails the gate" {
  run gate "$(needs changes:success lint:cancelled test:skipped)"
  [ "$status" -eq 1 ]
  [[ "$output" == *"lint"* ]]
}

@test "a skipped path filter fails the gate, so nothing passes untested" {
  run gate "$(needs changes:skipped lint:skipped test:skipped)"
  [ "$status" -eq 1 ]
  [[ "$output" == *"changes"* ]]
}

@test "a failed path filter fails the gate" {
  run gate "$(needs changes:failure lint:skipped)"
  [ "$status" -eq 1 ]
}

@test "a result the gate does not know fails it" {
  run gate "$(needs changes:success lint:neutral)"
  [ "$status" -eq 1 ]
}

@test "an empty needs map fails the gate" {
  run gate '{}'
  [ "$status" -eq 1 ]
}

# Plain jq-style paths only: the laptop's yq is the jq wrapper, CI's is the Go one.
job_needs() {
  yq -r '.jobs | to_entries | .[] | .key + "=" + ((.value.needs // []) | join(","))' "${CI}"
}

@test "ci-result needs every other job in the workflow" {
  run job_needs
  [ "$status" -eq 0 ]
  others=$(printf '%s\n' "$output" | cut -d= -f1 | grep -vx 'ci-result' | sort | paste -sd, -)
  [ -n "${others}" ]
  needed=$(printf '%s\n' "$output" | grep '^ci-result=' | cut -d= -f2 | tr , '\n' | sort | paste -sd, -)
  [ "${needed}" = "${others}" ]
}

@test "ci-result runs whatever the needed jobs concluded" {
  run yq -r '.jobs["ci-result"].if' "${CI}"
  [ "$output" = "always()" ]
}

@test "every job behind the path filter waits for it" {
  run job_needs
  [ "$status" -eq 0 ]
  missing=$(printf '%s\n' "$output" | grep -v -e '^changes=' -e '^ci-result=' | grep -v -E '=(.*,)?changes(,|$)' || true)
  [ -z "${missing}" ]
}

@test "the workflow starts for every pull request and every push to main" {
  # The jq wrapper reads the bare key `on` as a boolean, so the filter is read as text.
  run grep -c -E '^    paths' "${CI}"
  [ "$output" = "0" ]
  run grep -c -E '^  (pull_request|push):' "${CI}"
  [ "$output" = "2" ]
}

@test "a push starts the run on main alone, so the engine pin pull request runs it once" {
  run yq -r '(.["on"] // .["true"]).push.branches | join(",")' "${CI}"
  [ "$output" = "main" ]
  run yq -r '(.["on"] // .["true"]).pull_request.branches | join(",")' "${CI}"
  [ "$output" = "main" ]
}

@test "ci-result decides with this script and requires the path filter to succeed" {
  run yq -r '.jobs["ci-result"].steps[] | select(.run != null) | .run' "${CI}"
  expected=$(printf '%s ' 'bash scripts/ci_result.sh changes' \
    "\${{ needs.changes.outputs.code == 'true' && 'test-shard coverage npm-launcher claude-plugin fuzz-smoke integration e2e-recorded' || '' }}" \
    "\${{ (needs.changes.outputs.code == 'true' || needs.changes.outputs.workflows == 'true') && 'lint shell' || '' }}" \
    "\${{ needs.changes.outputs.workflows == 'true' && needs.changes.outputs.code != 'true' && 'workflow-tests' || '' }}" \
    "\${{ needs.changes.outputs.flake == 'true' && 'flake' || '' }}" \
    "\${{ needs.changes.outputs.engine == 'true' && 'engine' || '' }}")
  [ "$output" = "${expected% }" ]
  run yq -r '.jobs["ci-result"].steps[] | select(.run != null) | .env.NEEDS_JSON' "${CI}"
  [ "$output" = '${{ toJSON(needs) }}' ]
}

@test "the flake job evaluates the flake against its pins" {
  run yq -r '.jobs.flake.if, (.jobs.flake.steps[] | select(.run != null) | .run)' "${CI}"
  [ "${lines[0]}" = "needs.changes.outputs.flake == 'true'" ]
  [[ "$output" == *"nix flake check --all-systems --no-build"* ]]
  [[ "$output" == *"p.drvPath"* ]]
  [[ "$output" == *"nix eval --option eval-cores 1 --json .#packages "* ]]
}

# The path filter's two groups, read as the YAML the filter action reads.
path_group() {
  yq -r '.jobs.changes.steps[] | select(.id == "filter") | .with.filters' "${CI}" | yq -r ".$1[]"
}

@test "the flake group is exactly the flake's inputs and this workflow" {
  run path_group flake
  [ "$status" -eq 0 ]
  expected=$(printf '%s\n' flake.nix flake.lock sources.json sources-cuda.json sources-rocm.json \
    sources-compat.json sources-compat-cuda.json .github/workflows/ci.yml)
  [ "$output" = "${expected}" ]
}

@test "the code group covers every tree the code jobs test" {
  run path_group code
  [ "$status" -eq 0 ]
  for p in 'src/**' 'tests/**' pyproject.toml uv.lock Makefile engine-versions.env 'engines/**' engine-pins.json 'packaging/engine-mlx/**' \
    scripts/check_style_rules.py scripts/check_shards.py scripts/tessdata.py 'scripts/*.sh' 'scripts/qa/**' 'tools/qa/**' 'packages/lilbee/**' \
    'tools/wheel-build/**' 'packaging/tools/**' .github/workflows/ci.yml 'plugins/**' '.claude-plugin/**' \
    server.json; do
    printf '%s\n' "$output" | grep -qxF -e "${p}" || { echo "code group lost ${p}" >&2; return 1; }
  done
}

@test "the workflows group is the whole of .github" {
  run path_group workflows
  [ "$output" = ".github/**" ]
}

# Sorted in the shell: the jq wrapper sorts keys and the Go yq keeps their order.
@test "the path filter defines these groups and no other" {
  run bash -c "yq -r '.jobs.changes.steps[] | select(.id == \"filter\") | .with.filters' '${CI}' | yq -r 'keys | .[]' | sort | paste -sd, -"
  [ "$output" = "code,engine,flake,platform,workflows" ]
  run bash -c "yq -r '.jobs.changes.outputs | keys | .[]' '${CI}' | sort | paste -sd, -"
  [ "$output" = "code,engine,flake,full,workflows" ]
}

@test "each job runs on the path group it tests" {
  run yq -r '.jobs | to_entries | .[] | select(.key != "changes" and .key != "ci-result") | .key + "=" + .value.if' "${CI}"
  [ "$status" -eq 0 ]
  expected=$(printf '%s\n' \
    "lint=needs.changes.outputs.code == 'true' || needs.changes.outputs.workflows == 'true'" \
    "shell=needs.changes.outputs.code == 'true' || needs.changes.outputs.workflows == 'true'" \
    "npm-launcher=needs.changes.outputs.code == 'true'" \
    "claude-plugin=needs.changes.outputs.code == 'true'" \
    "fuzz-smoke=needs.changes.outputs.code == 'true'" \
    "workflow-tests=needs.changes.outputs.workflows == 'true' && needs.changes.outputs.code != 'true'" \
    "e2e-recorded=needs.changes.outputs.code == 'true'" \
    "test-shard=needs.changes.outputs.code == 'true'" \
    "coverage=\${{ !cancelled() && needs.changes.outputs.code == 'true' }}" \
    "integration=needs.changes.outputs.code == 'true'" \
    "flake=needs.changes.outputs.flake == 'true'" \
    "engine=needs.changes.outputs.engine == 'true'")
  [ "$output" = "${expected}" ]
}

@test "a run on any integration branch never cancels another" {
  local group cancel
  group="\${{ (github.ref == 'refs/heads/main' || startsWith(github.ref, 'refs/heads/integration/')) && format('ci-{0}-{1}', github.ref, github.run_id) || format('ci-{0}', github.ref) }}"
  cancel="\${{ github.ref != 'refs/heads/main' && !startsWith(github.ref, 'refs/heads/integration/') }}"
  run yq -r '.concurrency.group' "${CI}"
  [ "$output" = "${group}" ]
  run yq -r '.concurrency."cancel-in-progress"' "${CI}"
  [ "$output" = "${cancel}" ]
}

@test "a skipped shard, coverage or recorded scenario job fails the gate" {
  local job
  for job in test-shard coverage e2e-recorded; do
    NEEDS_JSON="$(needs changes:success test-shard:success coverage:success e2e-recorded:success "${job}:skipped")" \
      run bash "${SCRIPT}" changes test-shard coverage e2e-recorded
    [ "$status" -eq 1 ]
    [[ "$output" == *"${job}"* ]]
  done
}

@test "a shard or integration cell that was cancelled fails the gate" {
  local job
  for job in test-shard coverage integration; do
    NEEDS_JSON="$(needs changes:success test-shard:success coverage:success integration:success "${job}:cancelled")" \
      run bash "${SCRIPT}" changes test-shard coverage integration
    [ "$status" -eq 1 ]
    [[ "$output" == *"${job}"* ]]
  done
}

@test "a skipped job that a workflow change needs fails the gate" {
  local job
  for job in lint shell workflow-tests; do
    NEEDS_JSON="$(needs changes:success lint:success shell:success workflow-tests:success "${job}:skipped")" \
      run bash "${SCRIPT}" changes lint shell workflow-tests
    [ "$status" -eq 1 ]
    [[ "$output" == *"${job}"* ]]
  done
}

@test "a Linux shard runs the full target and lets py-spy attach with sudo" {
  local step='.jobs["test-shard"].steps[] | select(.env.SHARD_COUNT != null)'
  run yq -r "${step} | .run" "${CI}"
  [[ "$output" == *$'else\n  make test-ci SHARDS="${SHARD_COUNT}" SHARD=${{ matrix.shard }}\nfi'* ]]
  run yq -r "${step} | .env.LILBEE_TEST_STALL_SUDO" "${CI}"
  [ "$output" = "\${{ runner.os == 'Linux' && '1' || '' }}" ]
}

@test "the recorded scenario job fills the browser folder before the run reads it" {
  local job='.jobs["e2e-recorded"].steps[]'
  local folder='${{ github.workspace }}/.playwright-browsers'
  run yq -r "${job} | .name | select(. == \"Download the headless Chromium\" or . == \"Run the recorded scenarios\")" "${CI}"
  [ "$output" = $'Download the headless Chromium\nRun the recorded scenarios' ]
  run yq -r "${job} | select(.name == \"Download the headless Chromium\") | .run + \"|\" + .env.PLAYWRIGHT_BROWSERS_PATH" "${CI}"
  [ "$output" = "uv run lilbee setup crawler|${folder}" ]
  run yq -r "${job} | select(.name == \"Run the recorded scenarios\") | .env.PLAYWRIGHT_BROWSERS_PATH" "${CI}"
  [ "$output" = "${folder}" ]
  run yq -r "${job} | select(.name == \"Download the headless Chromium\") | (has(\"if\") or has(\"continue-on-error\"))" "${CI}"
  [ "$output" = "false" ]
  run yq -r "${job} | select(.id == \"pw-cache\") | .with.key + \"|\" + .with.path" "${CI}"
  [ "$output" = "playwright-\${{ runner.os }}-headless-shell-\${{ steps.pw-rev.outputs.revision }}|${folder}" ]
}

@test "the recorded scenario job and its engine step can neither be skipped nor forgiven" {
  run yq -r '.jobs["e2e-recorded"] | has("continue-on-error")' "${CI}"
  [ "$output" = "false" ]
  run yq -r '.jobs["e2e-recorded"].steps[] | select(.uses == "./.github/actions/bundle-llama-server") | (has("if") or has("continue-on-error"))' "${CI}"
  [ "$output" = "false" ]
  run yq -r '.jobs["e2e-recorded"].steps[] | select(.name == "Check the engine of the venv") | (has("if") or has("continue-on-error"))' "${CI}"
  [ "$output" = "false" ]
}

@test "the recorded scenario job checks the engine of the venv before the run" {
  local job='.jobs["e2e-recorded"].steps[]'
  run yq -r "${job} | .name | select(. == \"Check the engine of the venv\" or . == \"Run the recorded scenarios\")" "${CI}"
  [ "$output" = $'Check the engine of the venv\nRun the recorded scenarios' ]
  run yq -r "${job} | select(.name == \"Check the engine of the venv\") | .run" "${CI}"
  [[ "$output" == *"get_llama_server_path"* ]]
  [[ "$output" == *"tools/qa/assert_engine_bundle.py --backend cpu --platform Linux"* ]]
}

@test "the recorded scenario job runs both of its parts and keeps the evidence of each" {
  run yq -r '.jobs["e2e-recorded"].strategy.matrix.part | join(",")' "${CI}"
  [ "$output" = "1,2" ]
  run yq -r '.jobs["e2e-recorded"].strategy["fail-fast"]' "${CI}"
  [ "$output" = "false" ]
  run yq -r '.jobs["e2e-recorded"].steps[] | select(.uses == "actions/upload-artifact@v7") | .with.name' "${CI}"
  [ "$output" = "e2e-recorded-evidence-\${{ matrix.part }}" ]
}

@test "the recorded scenario job installs the engine and tmux and runs the make target in UTF-8" {
  local job='.jobs["e2e-recorded"].steps[]'
  run yq -r "${job} | select(.uses == \"./.github/actions/bundle-llama-server\") | .with.backend" "${CI}"
  [ "$output" = "cpu" ]
  run yq -r "${job} | select(.name == \"Install tmux\") | .run" "${CI}"
  [[ "$output" == *"apt-get install -y tmux"* ]]
  run yq -r "${job} | select(.name == \"Run the recorded scenarios\") | .run + \"|\" + .env.LANG" "${CI}"
  [ "$output" = "make test-e2e-recorded SHARDS=2 SHARD=\${{ matrix.part }}|C.UTF-8" ]
  # A skipped or forgiven run step would leave the job green.
  run yq -r "${job} | select(.name == \"Run the recorded scenarios\") | (has(\"if\") or has(\"continue-on-error\"))" "${CI}"
  [ "$output" = "false" ]
  run yq -r "${job} | select(.name == \"Run the recorded scenarios\") | .[\"timeout-minutes\"]" "${CI}"
  [ "$output" = "25" ]
  run grep -A1 '^test-e2e-recorded:' "${REPO_ROOT}/Makefile"
  [[ "$output" == *"LILBEE_E2E_INSTALL=source LILBEE_E2E_REQUIRE_PASS=1"*"-m recorded_hub"* ]]
}

# GitHub runs none of these on a pull request that could show the race, so the option is pinned.
@test "every step that evaluates the flake in full does so on one core" {
  local steps
  steps="$(grep -rhE '(run:| ) *nix (flake check|eval)($|[^[:alnum:]_-])' "${REPO_ROOT}/.github" | grep -vE -- '--no-build|^ *(- )?name:|^ *#')"
  [ "$(grep -c . <<< "${steps}")" -eq 3 ]
  [ "$(grep -c -- '--option eval-cores 1 ' <<< "${steps}")" -eq 3 ]
}

# The shard count of a cell: the upload job, the gate job and the matrix must agree.
@test "the shard matrix, the runs and the gate use one shard count per OS" {
  run yq -r '.jobs["test-shard"].steps[] | select(.env.SHARD_COUNT != null) | .env.SHARD_COUNT' "${CI}"
  local in_shard="$output"
  run yq -r '.jobs.coverage.steps[] | select(.env.SHARD_COUNT != null) | .env.SHARD_COUNT' "${CI}"
  [ "$output" = "${in_shard}" ]
  [ "$in_shard" = "\${{ matrix.os == 'windows-latest' && 4 || matrix.os == 'macos-latest' && 2 || 3 }}" ]
  run yq -r '.jobs["test-shard"].strategy.matrix.shard | join(",")' "${CI}"
  [ "$output" = "1,2,3,4" ]
  run yq -r '.jobs["test-shard"].strategy.matrix.exclude[] | select(.shard != null) | .os + ":" + (.shard | tostring)' "${CI}"
  [ "$output" = $'ubuntu-latest:4\nmacos-latest:3\nmacos-latest:4' ]
}

@test "the shard job and the coverage job build the same cells" {
  local key
  for key in os '"python-version"'; do
    run yq -r ".jobs[\"test-shard\"].strategy.matrix.${key}" "${CI}"
    local in_shard="$output"
    [[ "$in_shard" == *"fromJSON(needs.changes.outputs.full != 'false' && "* ]]
    run yq -r ".jobs.coverage.strategy.matrix.${key}" "${CI}"
    [ "$output" = "${in_shard}" ]
  done
  local job
  for job in test-shard coverage; do
    run yq -r ".jobs[\"${job}\"].strategy.matrix.exclude[] | select(.shard == null) | .os + \":\" + .[\"python-version\"]" "${CI}"
    [ "$output" = $'macos-latest:3.11\nwindows-latest:3.11' ]
  done
}

@test "a draft integration pull request fails the gate and says why" {
  DRAFT_INTEGRATION=true run gate "$(needs changes:skipped lint:skipped test:skipped)"
  [ "$status" -eq 1 ]
  [[ "$output" == *"the tests did not run because this pull request is a draft"* ]]
}

@test "a draft integration pull request fails the gate even if every job passed" {
  DRAFT_INTEGRATION=true run gate "$(needs changes:success lint:success)"
  [ "$status" -eq 1 ]
}

@test "a run that is not a draft integration pull request is judged by its jobs" {
  DRAFT_INTEGRATION=false run gate "$(needs changes:success lint:success)"
  [ "$status" -eq 0 ]
  [[ "$output" != *"draft"* ]]
}
