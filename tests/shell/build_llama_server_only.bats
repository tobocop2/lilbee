#!/usr/bin/env bats
# tools/wheel-build/build_llama_server.sh with ENGINE_SERVER_ONLY, on stubs of git and cmake: the pack recipe runs it
# on macOS, and it must build llama-server with no web UI and stop before the Go tools and the notices.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  ROOT="${BATS_TEST_TMPDIR}/tree"
  BIN="${BATS_TEST_TMPDIR}/bin"
  mkdir -p "${ROOT}/tools" "${BIN}"
  cp -R "${REPO_ROOT}/tools/wheel-build" "${ROOT}/tools/"
  cp "${REPO_ROOT}/engine-versions.env" "${ROOT}/"
  tool uname 'if [ "${1-}" = -m ]; then echo arm64; else echo Darwin; fi'
  # The build reads common/arg.cpp of the clone; a source with no lazy flag passes that check.
  tool git 'if [ "$1" = clone ]; then mkdir -p "${!#}/common" && : > "${!#}/common/arg.cpp"; fi'
  tool cmake 'case "$1" in' \
    '-S) echo "$*" >> "${CMAKE_LOG}" ;;' \
    '--build) mkdir -p "$2/bin"; printf "#!/bin/sh\nexit 0\n" > "$2/bin/llama-server"; chmod +x "$2/bin/llama-server"; echo lib > "$2/bin/libggml.0.dylib" ;;' \
    'esac'
  tool go 'echo "go $*" >> "${CMAKE_LOG}"' 'exit 9'
  export PATH="${BIN}:${PATH}" CMAKE_LOG="${BATS_TEST_TMPDIR}/cmake.log" LLAMA_BUILD_DIR="${BATS_TEST_TMPDIR}/build"
  export BACKEND=metal RUNNER_OS=macOS
  PKG_BIN="${ROOT}/packaging/engine-wheel/lilbee_engine_llama_cpp/bin"
}

tool() {  # name line...
  local name="$1"
  shift
  printf '%s\n' '#!/usr/bin/env bash' "$@" > "${BIN}/${name}"
  chmod +x "${BIN}/${name}"
}

@test "the server-only build links no web UI, and leaves the server and its libraries only" {
  ENGINE_SERVER_ONLY=1 run bash "${ROOT}/tools/wheel-build/build_llama_server.sh"
  [ "$status" -eq 0 ]
  [ "$(ls "${PKG_BIN}" | tr '\n' ' ')" = "libggml.0.dylib llama-server " ]
  grep -q -- "-DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF" "${CMAKE_LOG}"
  ! grep -q '^go ' "${CMAKE_LOG}"
}

@test "the Windows dispatch build takes its CPU libraries from a clang build of ggml" {
  tool uname 'if [ "${1-}" = -m ]; then echo x86_64; else echo MINGW64_NT-10.0; fi'
  tool cmake 'case "$1" in' \
    '-S) echo "$*" >> "${CMAKE_LOG}" ;;' \
    '--build) echo "$*" >> "${CMAKE_LOG}"; mkdir -p "$2/bin"; by="${2##*/}"' \
    '  if [ "${by}" = cpu-build ]; then for v in x64 zen4; do echo "${by}" > "$2/bin/ggml-cpu-${v}.dll"; done' \
    '  else printf "#!/bin/sh\nexit 0\n" > "$2/bin/llama-server"; chmod +x "$2/bin/llama-server"; echo "${by}" > "$2/bin/ggml-cpu-x64.dll"; fi ;;' \
    'esac'
  export BACKEND=cpu RUNNER_OS=Windows
  ENGINE_SERVER_ONLY=1 run bash "${ROOT}/tools/wheel-build/build_llama_server.sh"
  [ "$status" -eq 0 ]
  [ "$(cat "${PKG_BIN}/ggml-cpu-x64.dll")" = cpu-build ]
  [ "$(cat "${PKG_BIN}/ggml-cpu-zen4.dll")" = cpu-build ]
  grep -q -- "cpu-build -G Ninja .*-DCMAKE_TOOLCHAIN_FILE=.*/cmake/x64-windows-llvm.cmake .*-DGGML_OPENMP=OFF" "${CMAKE_LOG}"
  grep -q -- "cpu-build --target ggml " "${CMAKE_LOG}"
}

@test "a Windows build that makes no pack runs no clang pass" {
  tool uname 'if [ "${1-}" = -m ]; then echo x86_64; else echo MINGW64_NT-10.0; fi'
  printf '%s\n' 'echo "runtime-bundled" >> "${CMAKE_LOG}"' > "${ROOT}/tools/wheel-build/bundle_windows_runtime.sh"
  tool cmake 'case "$1" in' \
    '-S) echo "$*" >> "${CMAKE_LOG}" ;;' \
    '--build) mkdir -p "$2/bin"; printf "#!/bin/sh\nexit 0\n" > "$2/bin/llama-server"; chmod +x "$2/bin/llama-server"; echo a > "$2/bin/ggml-cpu-a.dll"; echo b > "$2/bin/ggml-cpu-b.dll" ;;' \
    'esac'
  export BACKEND=cpu RUNNER_OS=Windows
  run bash "${ROOT}/tools/wheel-build/build_llama_server.sh"
  # The runtime step comes after the clang pass, so the build got past it.
  grep -q runtime-bundled "${CMAKE_LOG}"
  ! grep -q cpu-build "${CMAKE_LOG}"
}

@test "the server-only build on Windows leaves the Visual C++ runtime to the pack recipe" {
  tool uname 'if [ "${1-}" = -m ]; then echo x86_64; else echo MINGW64_NT-10.0; fi'
  printf '%s\n' 'echo "runtime-bundled" >> "${CMAKE_LOG}"' > "${ROOT}/tools/wheel-build/bundle_windows_runtime.sh"
  # A CPU build must leave two variant modules.
  tool cmake 'case "$1" in' \
    '-S) echo "$*" >> "${CMAKE_LOG}" ;;' \
    '--build) mkdir -p "$2/bin"; printf "#!/bin/sh\nexit 0\n" > "$2/bin/llama-server"; chmod +x "$2/bin/llama-server"; echo a > "$2/bin/ggml-cpu-a.dll"; echo b > "$2/bin/ggml-cpu-b.dll" ;;' \
    'esac'
  export BACKEND=cpu RUNNER_OS=Windows
  ENGINE_SERVER_ONLY=1 run bash "${ROOT}/tools/wheel-build/build_llama_server.sh"
  [ "$status" -eq 0 ]
  ! grep -q runtime-bundled "${CMAKE_LOG}"
}
