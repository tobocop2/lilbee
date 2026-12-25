#!/usr/bin/env bats
# The Windows CUDA toolkit installs name their sub-packages. llama.cpp includes nvml.h, which only nvml_dev carries.

setup() {
  ROOT="${BATS_TEST_DIRNAME}/../.."
}

@test "every Windows CUDA toolkit install has the NVML header" {
  local lines
  lines="$(grep -h "sub-packages:" "${ROOT}"/.github/workflows/*.yml)"
  [ -n "${lines}" ]
  run grep -v '"nvml_dev"' <<< "${lines}"
  [ "$status" -eq 1 ]
}
