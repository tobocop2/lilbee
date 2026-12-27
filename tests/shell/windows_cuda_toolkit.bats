#!/usr/bin/env bats
# The Windows CUDA toolkit installs take their sub-packages from engine-versions.env, which the engine cache key
# hashes. llama.cpp includes nvml.h, which only nvml_dev carries.

setup() {
  ROOT="${BATS_TEST_DIRNAME}/../.."
}

@test "no Windows CUDA toolkit install names its packages outside the file that the engine key hashes" {
  local lines
  lines="$(grep -h "sub-packages:" "${ROOT}"/.github/workflows/*.yml)"
  [ -n "${lines}" ]
  run grep -v -F 'sub-packages: ${{ steps.cuda-packages.outputs.list }}' <<< "${lines}"
  [ "$status" -eq 1 ]
}

@test "each workflow that installs the CUDA toolkit reads a list with the NVML header from engine-versions.env" {
  local workflow run_block
  for workflow in build-multigpu build-gpu-executables; do
    run_block="$(yq -r '.jobs[].steps[] | select(.id == "cuda-packages") | .run' "${ROOT}/.github/workflows/${workflow}.yml")"
    [ -n "${run_block}" ]
    printf '%s\n' "${run_block}" > "${BATS_TEST_TMPDIR}/${workflow}.sh"
    (cd "${ROOT}" && GITHUB_OUTPUT="${BATS_TEST_TMPDIR}/${workflow}.out" bash "${BATS_TEST_TMPDIR}/${workflow}.sh")
    sed -n 's/^list=//p' "${BATS_TEST_TMPDIR}/${workflow}.out" | grep -F '"nvml_dev"'
  done
}
