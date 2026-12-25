#!/usr/bin/env bats
# tools/qa/default_models_dir.sh against a stubbed uname.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
}

models_dir_on() {  # kernel-name
  local kernel="$1"
  uname() { echo "${kernel}"; }
  # shellcheck source=tools/qa/default_models_dir.sh
  . "${REPO_ROOT}/tools/qa/default_models_dir.sh"
  HOME=/home/u default_models_dir
}

@test "the models folder on macOS is under Application Support" {
  run models_dir_on Darwin
  [ "$output" = "/home/u/Library/Application Support/lilbee/models" ]
}

@test "the models folder on Windows shells is under AppData" {
  local kernel
  for kernel in MINGW64_NT-10.0 MSYS_NT-10.0 CYGWIN_NT-10.0; do
    run models_dir_on "${kernel}"
    [ "$output" = "/home/u/AppData/Local/lilbee/models" ]
  done
}

@test "the models folder on Linux is under .local/share" {
  run models_dir_on Linux
  [ "$output" = "/home/u/.local/share/lilbee/models" ]
}
