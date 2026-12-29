#!/usr/bin/env bats
# scripts/show_hang_dumps.sh prints the hang watchdog's stack dumps into a CI log.

setup() {
  SCRIPT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)/scripts/show_hang_dumps.sh"
}

@test "each dump that holds text is printed under its name" {
  printf 'Thread 0x1\n' > "${BATS_TEST_TMPDIR}/hang-gw0.txt"
  : > "${BATS_TEST_TMPDIR}/hang-gw1.txt"
  printf 'Thread 0x2\n' > "${BATS_TEST_TMPDIR}/hang-stall-gw1.txt"

  run bash "${SCRIPT}" "${BATS_TEST_TMPDIR}"

  [ "$status" -eq 0 ]
  [[ "$output" == *"hang-gw0.txt"*"Thread 0x1"* ]]
  [[ "$output" != *"hang-gw1.txt"* ]]
  [[ "$output" == *"hang-stall-gw1.txt"*"Thread 0x2"* ]]
}

@test "a folder with no dump says that no worker wedged" {
  run bash "${SCRIPT}" "${BATS_TEST_TMPDIR}/absent"

  [ "$status" -eq 0 ]
  [ "$output" = "no hang-watchdog dumps (no worker wedged)" ]
}
