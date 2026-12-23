#!/usr/bin/env bats
# The engine index step of pages.yml and the Pages dispatch of release-promote, on a stubbed gh.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  BIN="${BATS_TEST_TMPDIR}/bin"
  WORK="${BATS_TEST_TMPDIR}/work"
  export REPO_ROOT CALLS="${BATS_TEST_TMPDIR}/calls.log" RELEASE="${BATS_TEST_TMPDIR}/release.json"
  REAL_UV="$(command -v uv)"
  export REAL_UV
  mkdir -p "${BIN}" "${WORK}"
  ln -s "${REPO_ROOT}/tools" "${WORK}/tools"
  touch "${CALLS}"
  yq -r '.jobs.build-wheel-indexes.steps[] | select(.name == "Build PEP 503 wheel indexes") | .run' \
    "${REPO_ROOT}/.github/workflows/pages.yml" > "${BATS_TEST_TMPDIR}/step.sh"

  # gh api applies its own --jq filter; the stub applies it to a fixture release.
  cat > "${BIN}/gh" <<'STUB'
#!/bin/sh
echo "gh $*" >> "${CALLS}"
case "$1 $2" in
  "api --paginate") exec jq -c "$5" "${RELEASE}" ;;
  "run list") echo 1 ;;
  "release view") echo "Promoted from an earlier tag" ;;
esac
STUB
  # The step runs in the environment pages.yml syncs: the index group alone.
  cat > "${BIN}/uv" <<'STUB'
#!/bin/sh
[ "$1 $2 $3" = "run --no-sync python" ] || exit 9
shift 3
exec "${REAL_UV}" run --isolated --locked --only-group index --project "${REPO_ROOT}" python "$@"
STUB
  chmod +x "${BIN}/gh" "${BIN}/uv"
}

# Write a release that carries an engine wheel for each given flavor.
release_with() {  # flavor...
  local assets='{"name":"lilbee-1.2.3-py3-none-any.whl","browser_download_url":"https://gh.test/l.whl","digest":"sha256:aa"}'
  assets="${assets},{\"name\":\"SHA256SUMS\",\"browser_download_url\":\"https://gh.test/S\",\"digest\":null}"
  local flavor name
  for flavor in "$@"; do
    name="lilbee_engine-1.2.3-1.${flavor}-py3-none-manylinux_2_17_x86_64.whl"
    assets="${assets},{\"name\":\"${name}\",\"browser_download_url\":\"https://gh.test/${name}\",\"digest\":\"sha256:${flavor}0\"}"
  done
  printf '{"assets":[%s]}\n' "${assets}" > "${RELEASE}"
}

build_step() {
  cd "${WORK}" && PATH="${BIN}:${PATH}" bash -e "${BATS_TEST_TMPDIR}/step.sh"
}

@test "the Pages step writes an index of each flavor from the latest release" {
  release_with cpu cu124 cu125 metal rocm vulkan
  run build_step
  [ "$status" -eq 0 ]
  grep -qF "gh api --paginate repos/tobocop2/lilbee/releases/latest" "${CALLS}"
  local flavor name
  for flavor in cpu cu124 cu125 metal rocm vulkan; do
    name="lilbee_engine-1.2.3-1.${flavor}-py3-none-manylinux_2_17_x86_64.whl"
    grep -qF "href=\"https://gh.test/${name}#sha256=${flavor}0\"" \
      "${WORK}/wheel-indexes/${flavor}/lilbee-engine/index.html"
  done
}

@test "the Pages step fails when a flavor index would be empty" {
  release_with cpu cu124 cu125 metal vulkan
  run build_step
  [ "$status" -eq 1 ]
  [[ "$output" == *"no engine wheel for: rocm"* ]]
  [ ! -e "${WORK}/wheel-indexes" ]
}

@test "the Pages step fails when the release has no engine wheel" {
  release_with
  run build_step
  [ "$status" -eq 1 ]
  [[ "$output" == *"no engine wheel for: cpu, cu124, cu125, metal, rocm, vulkan"* ]]
  [ ! -e "${WORK}/wheel-indexes" ]
}

@test "a manual promotion redeploys the site" {
  # The recipe runs the checksum script through bash; the stub keeps it off the network.
  printf '#!/bin/sh\nexit 0\n' > "${BIN}/bash"
  chmod +x "${BIN}/bash"
  run env PATH="${BIN}:${PATH}" make -C "${REPO_ROOT}" release-promote TAG=v1.2.3
  [ "$status" -eq 0 ]
  [ "$(tail -n 2 "${CALLS}")" = "gh release edit v1.2.3 --repo tobocop2/lilbee --prerelease=false --latest
gh workflow run pages.yml --repo tobocop2/lilbee" ]
}

@test "the Pages workflow accepts the dispatch a manual promotion sends" {
  run yq -r '.on | has("workflow_dispatch")' "${REPO_ROOT}/.github/workflows/pages.yml"
  [ "$output" = "true" ]
}
