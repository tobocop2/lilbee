#!/usr/bin/env bats
# scripts/assert_engine_wheels.sh: a release holds one engine wheel for each
# flavor and platform of the build-multigpu matrix.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/scripts/assert_engine_wheels.sh"
  DERIVE="${REPO_ROOT}/scripts/release_required_assets.sh"
  MATRIX="${REPO_ROOT}/.github/workflows/build-multigpu.yml"
  VERIFY="${REPO_ROOT}/.github/workflows/verify-release.yml"
  FIXTURE="${BATS_TEST_TMPDIR}/fx"
  mkdir -p "${FIXTURE}"
  ASSETS="${FIXTURE}/assets.txt"
  # The engine wheels of v0.6.90b694, under the package name the build now gives them.
  TAGS=(
    cpu-py3-none-macosx_11_0_arm64
    cpu-py3-none-manylinux_2_17_x86_64
    cpu-py3-none-win_amd64
    cu124-py3-none-manylinux_2_17_x86_64
    cu124-py3-none-win_amd64
    cu125-py3-none-manylinux_2_17_x86_64
    cu125-py3-none-win_amd64
    metal-py3-none-macosx_11_0_arm64
    rocm-py3-none-manylinux_2_17_x86_64
    vulkan-py3-none-manylinux_2_17_x86_64
    vulkan-py3-none-win_amd64
  )
  write_assets "${TAGS[@]}"
}

wheel() { echo "lilbee_engine_llama_cpp-0.6.90b694-1.$1.whl"; }

write_assets() {
  {
    echo lilbee-0.6.90b694-py3-none-any.whl
    for tag in "$@"; do wheel "${tag}"; done
  } > "${ASSETS}"
}

check() { bash "${SCRIPT}" "${ASSETS}" "${1:-${MATRIX}}"; }

@test "a release with every engine wheel passes" {
  [ "${#TAGS[@]}" -eq 11 ]
  run check
  [ "$status" -eq 0 ]
  [[ "$output" == *"every engine wheel is on the release (11)"* ]]
}

@test "each missing wheel fails the check and is the only one named" {
  local checked=0
  for gone in "${TAGS[@]}"; do
    local kept=()
    for tag in "${TAGS[@]}"; do [ "${tag}" = "${gone}" ] || kept+=("${tag}"); done
    write_assets "${kept[@]}"
    run check
    [ "$status" -eq 1 ]
    [ "$(grep -c '^missing from the release:' <<< "$output")" -eq 1 ]
    [[ "$output" == *"missing from the release: ${gone%%-*} engine wheel for ${gone##*-}"* ]]
    checked=$(( checked + 1 ))
  done
  [ "${checked}" -eq 11 ]
}

@test "a new cell of the matrix asks for its wheel" {
  yq '.jobs["build-multigpu"].strategy.matrix.include += [{"os": "ubuntu-22.04", "backend": "sycl", "wheel-plat": "manylinux_2_17_x86_64"}]' \
    "${MATRIX}" > "${FIXTURE}/matrix.yml"
  run check "${FIXTURE}/matrix.yml"
  [ "$status" -eq 1 ]
  [[ "$output" == *"missing from the release: sycl engine wheel for manylinux_2_17_x86_64"* ]]
}

@test "a wheel under another package name does not count" {
  sed 's/^lilbee_engine_llama_cpp-/lilbee_engine-/' "${ASSETS}" > "${FIXTURE}/old.txt"
  ASSETS="${FIXTURE}/old.txt"
  run check
  [ "$status" -eq 1 ]
  [ "$(grep -c '^missing from the release:' <<< "$output")" -eq 11 ]
}

@test "a file that only starts like a wheel does not count" {
  sed 's/\.whl$/.whl.sha256/' "${ASSETS}" > "${FIXTURE}/sums.txt"
  ASSETS="${FIXTURE}/sums.txt"
  run check
  [ "$status" -eq 1 ]
}

@test "the checked package name is the one the engine wheel build uses" {
  name=$(awk -F'"' '/^name *=/ { print $2; exit }' "${REPO_ROOT}/packaging/engine-wheel/pyproject.toml")
  grep -qF "^${name//-/_}-" "${SCRIPT}"
}

@test "a matrix with no cell is an error, not an empty pass" {
  echo 'jobs: {}' > "${FIXTURE}/empty.yml"
  run check "${FIXTURE}/empty.yml"
  [ "$status" -ne 0 ]
  [[ "$output" == *"read no engine wheel cell"* ]]
}

@test "a cell without a platform is an error" {
  yq 'del(.jobs["build-multigpu"].strategy.matrix.include[0]["wheel-plat"])' \
    "${MATRIX}" > "${FIXTURE}/matrix.yml"
  run bash "${DERIVE}" --engine-wheels "${FIXTURE}/matrix.yml"
  [ "$status" -ne 0 ]
  [[ "$output" == *"lacks a backend or a wheel-plat"* ]]
}

# Run the workflow step itself: the release holds the assets, and the tag holds a
# matrix with one cell more than the checkout.
@test "the verify step reads the matrix of the tag and fails on its missing wheel" {
  local origin="${FIXTURE}/origin" clone="${FIXTURE}/clone" bin="${FIXTURE}/bin"
  local path=.github/workflows/build-multigpu.yml
  git init -q "${origin}"
  mkdir -p "${origin}/.github/workflows" "${bin}"
  cp "${MATRIX}" "${origin}/${path}"
  git -C "${origin}" add "${path}"
  git -C "${origin}" -c user.name=t -c user.email=t@example.com commit -qm base
  git clone -q "${origin}" "${clone}"
  yq -i '.jobs["build-multigpu"].strategy.matrix.include += [{"backend": "sycl", "wheel-plat": "win_amd64"}]' \
    "${origin}/${path}"
  git -C "${origin}" -c user.name=t -c user.email=t@example.com commit -qm cell "${path}"
  git -C "${origin}" tag v9.9.9
  cp -R "${REPO_ROOT}/scripts" "${clone}/scripts"
  printf '#!/bin/sh\ncat "%s"\n' "${ASSETS}" > "${bin}/gh"
  chmod +x "${bin}/gh"
  yq -r '.jobs["verify-cuda-bundles"].steps[] | select(.name == "Every engine wheel the matrix builds is on the release") | .run' \
    "${VERIFY}" > "${FIXTURE}/step.sh"
  [ -s "${FIXTURE}/step.sh" ]

  cd "${clone}"
  PATH="${bin}:${PATH}" TAG=v9.9.9 GITHUB_REPOSITORY=o/r RUNNER_TEMP="${FIXTURE}" \
    run bash -eo pipefail "${FIXTURE}/step.sh"
  [ "$status" -eq 1 ]
  [[ "$output" == *"missing from the release: sycl engine wheel for win_amd64"* ]]
}

@test "promotion needs the job that holds the check" {
  [ "$(yq -r '.jobs["verify-cuda-bundles"] | has("continue-on-error")' "${VERIFY}")" = false ]
  yq -r '.jobs.promote.needs[]' "${VERIFY}" | grep -qxF verify-cuda-bundles
}
