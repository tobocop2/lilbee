#!/usr/bin/env bats
# tools/wheel-build/pack_llama.sh in a copy of the tree, with stubs for docker, gh, git and the Python build tools.
# The licence collector, the epoch script and the archive writer are the real ones. The notice of
# NVIDIA, the server build of macOS and Windows and the Windows runtime are stand-ins: tests/test_llama_pack_tools.py
# tests the notice, and tests/shell/build_llama_server_only.bats tests the server build.

setup() {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  STUBS="${BATS_TEST_DIRNAME}/stubs"
  ROOT="${BATS_TEST_TMPDIR}/lil bee"
  BIN="${BATS_TEST_TMPDIR}/bin"
  mkdir -p "${ROOT}/packaging" "${ROOT}/tools" "${BIN}"
  cp -R "${REPO_ROOT}/tools/wheel-build" "${ROOT}/tools/"
  cp -R "${REPO_ROOT}/packaging/engine-wheel" "${ROOT}/packaging/"
  cp "${REPO_ROOT}/engine-versions.env" "${ROOT}/"
  SCRIPT="${ROOT}/tools/wheel-build/pack_llama.sh"
  # shellcheck source=/dev/null
  . "${REPO_ROOT}/engine-versions.env"

  REAL_PYTHON="$(command -v python3)"
  cp "${STUBS}/python-ik-pack" "${BIN}/python"
  cp "${STUBS}/docker-llama-pack" "${BIN}/docker"
  cp "${STUBS}/git-llama-pack" "${BIN}/git"
  tool go 'echo "go $*" >> "${PACK_LOG}"' 'exit 1'
  tool gh 'echo "gh $*" >> "${PACK_LOG}"' '[ -n "${EMPTY_LICENSE-}" ] || echo "llama.cpp licence"' 'exit "${GH_API_STATUS:-0}"'
  tool cmake 'exit 0'
  # The pack check uses these on a Linux pack; the check of this test is a stand-in.
  for name in ldd objdump; do tool "${name}" 'exit 0'; done
  # One locale sorts the lines in the order of the bytes and the other in the reverse order, so the order of a list
  # shows the locale of its sort. A sort of another locale fails.
  tool sort 'case "${LC_ALL-unset}" in C) ;; en_US.UTF-8) set -- -r "$@" ;; *) echo "sort in the locale ${LC_ALL-unset}" >&2; exit 4 ;; esac' \
    'LC_ALL=C exec "'"$(command -v sort)"'" "$@"'
  printf '%s\n' 'import pathlib, sys' 'pathlib.Path(sys.argv[1]).write_text("NVIDIA notice\n")' > "${ROOT}/tools/wheel-build/llama_cuda_notice.py"
  # The stand-in records its contract and writes what the real build leaves in the checkout.
  printf '%s\n' 'set -euo pipefail' \
    'echo "native backend=${BACKEND} server_only=${ENGINE_SERVER_ONLY} repo=${LLAMA_CPP_REPO} ref=${LLAMA_CPP_REF}" >> "${PACK_LOG}"' \
    'bin=packaging/engine-wheel/lilbee_engine_llama_cpp/bin' 'mkdir -p "${bin}"' \
    'case "${RUNNER_OS}" in' \
    'Windows) echo server > "${bin}/llama-server.exe"; echo ggml > "${bin}/ggml.dll" ;;' \
    '*) echo server > "${bin}/llama-server"; echo ggml > "${bin}/libggml.0.dylib" ;;' \
    'esac' \
    'if [ "${BACKEND}" = cu124 ]; then' \
    '  echo cudart > "${bin}/cudart64_12.dll"' \
    '  deps="${LLAMA_BUILD_DIR}/llama.cpp-${LLAMA_CPP_REF}/server-build/_deps/cccl-src"' \
    '  mkdir -p "${deps}"; echo "CCCL licence" > "${deps}/LICENSE"' \
    'fi' 'exit "${NATIVE_STATUS:-0}"' > "${ROOT}/tools/wheel-build/build_llama_server.sh"
  printf '%s\n' 'echo "runtime $*" >> "${PACK_LOG}"' 'echo runtime > "$1/vcomp140.dll"' 'echo runtime > "$1/msvcp140.dll"' 'echo notice > "$2"' 'echo docx > "$3"' \
    'exit "${RUNTIME_STATUS:-0}"' > "${ROOT}/tools/wheel-build/bundle_windows_runtime.sh"
  # The pack check is a stand-in that records what it saw: tests/shell/check_llama_pack.bats tests the check.
  CHECK_LOG="${BATS_TEST_TMPDIR}/check.log"
  printf '%s\n' "printf '%s\n' \"\$@\" > '${CHECK_LOG}'" "[ -e \"\${OUT}\" ] && echo 'the output folder existed' >> '${CHECK_LOG}'" \
    '[ -z "${CHECK_FAIL-}" ]' > "${ROOT}/tools/wheel-build/check_llama_pack.sh"
  PATH="${BIN}:${PATH}"

  export REAL_PYTHON PACK_LOG="${BATS_TEST_TMPDIR}/pack.log" DOCKER_LOG="${BATS_TEST_TMPDIR}/docker.log" PYTHON_CALLS="${BATS_TEST_TMPDIR}/calls.log"
  export ENGINE_CUDA_CCCL_VERSION UPSTREAM_REPO=tobocop2/llama.cpp UPSTREAM_TAG="${ENGINE_LLAMA_CPP_REF}" PACK_VERSION=1.12032.1 MACOSX_DEPLOYMENT_TARGET=14.0
  export BACKEND=cpu PLATFORM=manylinux_2_34_x86_64 BUILD_NUMBER=4 LICENSE_TERMS=MIT
  export MANYLINUX_IMAGE=quay.io/pypa/x@sha256:abc RUNNER_OS=Linux OUT="${BATS_TEST_TMPDIR}/packs-out"
  unset SOURCE_DATE_EPOCH PIP_CONSTRAINT LICENSE_EXPRESSION LC_ALL
  MODULE=lilbee_engine_llama_cpp
  archive_of linux-x86_64-cpu tar.gz
  cd "${BATS_TEST_TMPDIR}"
}

# Write one tool of BIN from its lines.
tool() {  # name line...
  local name="$1"
  shift
  printf '%s\n' '#!/usr/bin/env bash' "$@" > "${BIN}/${name}"
  chmod +x "${BIN}/${name}"
}

archive_of() {  # platform-backend extension
  ARCHIVE="llama.cpp-1.12032.1-4-$1.$2"
}

cuda() {
  export BACKEND=cuda LICENSE_TERMS='MIT AND LicenseRef-NVIDIA-CUDA-EULA'
  archive_of linux-x86_64-cuda tar.gz
}

rocm() {
  export BACKEND=rocm
  archive_of linux-x86_64-rocm tar.gz
}

# The Windows CUDA cell.
windows_cuda() {
  cuda
  export RUNNER_OS=Windows PLATFORM=win_amd64 MANYLINUX_IMAGE=""
  archive_of windows-x86_64-cuda zip
  # The prune stand-in records its arguments and deletes vcomp140: tests/test_assert_engine_bundle.py tests the real one.
  mkdir -p "${ROOT}/tools/qa"
  printf '%s\n' 'import os, sys' \
    "open('${BATS_TEST_TMPDIR}/prune.log', 'a').write(' '.join(sys.argv[1:]) + '\\n')" \
    'os.remove(os.path.join(sys.argv[2], "vcomp140.dll"))' > "${ROOT}/tools/qa/assert_engine_bundle.py"
}

macos() {
  export BACKEND=metal RUNNER_OS=macOS PLATFORM=macosx_14_0_arm64 MANYLINUX_IMAGE=""
  archive_of macos-arm64-metal tar.gz
}

# Print one file of the archive in the output folder.
pack_file() {  # path
  "${REAL_PYTHON}" -c 'import sys, tarfile, zipfile
path, name = sys.argv[1:]
data = zipfile.ZipFile(path).read(name) if path.endswith(".zip") else tarfile.open(path).extractfile(name).read()
sys.stdout.write(data.decode())' "${OUT}/${ARCHIVE}" "$1"
}

# Print the names of the members of the archive under a folder.
pack_names() {  # folder
  "${REAL_PYTHON}" -c 'import sys, tarfile, zipfile
path, folder = sys.argv[1:]
names = zipfile.ZipFile(path).namelist() if path.endswith(".zip") else tarfile.open(path).getnames()
print(*sorted(n[len(folder) + 1:] for n in names if n.startswith(folder + "/")))' "${OUT}/${ARCHIVE}" "$1"
}

# Run the pack in a copy of the tree, with one variable set.
run_copy() {  # folder variable=value
  mkdir -p "${ROOT}-$1"
  cp -R "${ROOT}/." "${ROOT}-$1/"
  run env "$2" bash "${ROOT}-$1/tools/wheel-build/pack_llama.sh"
}

# Run the pack in a copy for each variable=value. Each run ends with a status other than 0 and leaves no pack.
each_stops() {  # variable=value...
  local setting
  for setting in "$@"; do
    echo "setting: ${setting}"
    run_copy "${setting//[^A-Za-z0-9]/_}" "${setting}"
    [ "$status" -ne 0 ]
    [ ! -e "${OUT}" ]
    [ ! -e "${ROOT}-${setting//[^A-Za-z0-9]/_}/out" ]
  done
}

@test "the archive and its sha256 file reach the output folder" {
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(ls "${OUT}")" = "$(printf '%s\n' "${ARCHIVE}" "${ARCHIVE}.sha256")" ]
  (cd "${OUT}" && sha256sum -c "${ARCHIVE}.sha256")
}

@test "the archive holds pack.json, the server folder and the licences, and no tool beside the server" {
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(pack_names bin)" = llama-server ]
  [ "$(pack_file pack.json)" = '{"schema": 1, "engine": "llama.cpp", "version": "1.12032.1", "build": 4, "platform": "linux-x86_64", "min_os": "2.34", "backend": "cpu", "license": "MIT AND MIT-0 AND Unlicense"}' ]
  [[ " $(pack_names licenses) " != *llama-swap* ]]
  [[ " $(pack_names licenses) " != *gguf-parser* ]]
  [[ " $(pack_names licenses) " != *LICENSE-Go* ]]
}

@test "the pack calls no Go" {
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  ! grep -q '^go ' "${PACK_LOG}"
}

@test "the pack check reads the one archive of the checkout before the output folder exists" {
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(cat "${CHECK_LOG}")" = "out/${ARCHIVE}" ]
  [ -e "${OUT}/${ARCHIVE}" ]
}

@test "a pack that fails its check does not reach the output folder" {
  CHECK_FAIL=1 run bash "${SCRIPT}"
  [ "$status" -ne 0 ]
  [ -e "${CHECK_LOG}" ]
  [ ! -e "${OUT}" ]
  [ -e "${ROOT}/out/${ARCHIVE}" ]
}

@test "every variable of the contract is required" {
  local name
  for name in UPSTREAM_REPO UPSTREAM_TAG PACK_VERSION BUILD_NUMBER BACKEND PLATFORM LICENSE_TERMS MACOSX_DEPLOYMENT_TARGET MANYLINUX_IMAGE OUT; do
    run env "${name}=" bash "${SCRIPT}"
    [ "$status" -eq 2 ]
    [[ "$output" == *"${name} is not set"* ]]
  done
  [ ! -e "${PACK_LOG}" ]
}

@test "a computer without a tool of the cell is refused before the build" {
  local bare name missing os
  for missing in git gh docker ldd objdump cmake; do
    bare="${BATS_TEST_TMPDIR}/bare-${missing}"
    mkdir -p "${bare}"
    for name in bash dirname uname git gh docker cmake ldd objdump; do
      [ "${name}" = "${missing}" ] || ln -s "$(command -v "${name}")" "${bare}/${name}"
    done
    os=Linux
    if [ "${missing}" = cmake ]; then os=macOS; fi
    RUNNER_OS="${os}" PATH="${bare}" run "${bare}/bash" "${SCRIPT}"
    [ "$status" -eq 2 ]
    [[ "$output" == *"${missing} is not installed"* ]]
  done
  [ ! -e "${PACK_LOG}" ]
}

@test "a cell that does not build the source pin of lilbee is refused before the build" {
  local setting
  for setting in UPSTREAM_REPO=ggml-org/llama.cpp UPSTREAM_TAG=b13614; do
    run env "${setting}" bash "${SCRIPT}"
    [ "$status" -eq 2 ]
    [[ "$output" == *"lilbee pins tobocop2/llama.cpp at ${ENGINE_LLAMA_CPP_REF}"* ]]
  done
  [ ! -e "${PACK_LOG}" ]
  [ ! -e "${OUT}" ]
}

@test "a macOS or Windows cell builds the server from the pinned source, and runs no container" {
  macos
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  grep -qxF "native backend=metal server_only=1 repo=https://github.com/tobocop2/llama.cpp.git ref=${ENGINE_LLAMA_CPP_REF}" "${PACK_LOG}"
  [ ! -e "${DOCKER_LOG}" ]
}

@test "a checkout that an earlier build used is refused" {
  local name
  for name in deps-build cuda-libs.sha256 license-expression.txt vs-licence.docx out pack-venv pack-root check-pack \
    packaging/engine-wheel/lilbee_engine_llama_cpp/bin; do
    mkdir "${ROOT}/${name}"
    run bash "${SCRIPT}"
    rmdir "${ROOT}/${name}"
    [ "$status" -eq 2 ]
    [[ "$output" == *"an earlier build used this checkout (${name} exists)"* ]]
  done
  [ ! -e "${PACK_LOG}" ]
}

@test "a Python other than 3.12 is refused before the build" {
  local name
  for name in python3.12 python3; do cp "${BIN}/python" "${BIN}/${name}"; done
  PYTHON_VERSION=3.13 run bash "${SCRIPT}"
  [ "$status" -ne 0 ]
  [[ "$output" == *"Python 3.12 is not on PATH"* ]]
  [ ! -e "${DOCKER_LOG}" ]
}

@test "a CPU, Vulkan or ROCm cell builds in the pinned image after the licences" {
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(cat "${DOCKER_LOG}")" = "run
--rm
-v
${ROOT}:/work
-w
/work
-e
BACKEND
-e
UPSTREAM_REPO
-e
UPSTREAM_TAG
-e
BIN_DIR=/work/packaging/engine-wheel/lilbee_engine_llama_cpp/bin
-e
LICENSE_DIR=/work/packaging/engine-wheel
-e
OWNER=$(id -u):$(id -g)
${MANYLINUX_IMAGE}
bash
/work/tools/wheel-build/llama_gpu_manylinux.sh" ]
  [ "$(pack_names bin)" = llama-server ]
}

@test "a CUDA cell builds in the pinned image before the licences" {
  cuda
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(cat "${DOCKER_LOG}")" = "run
--rm
-v
${ROOT}:/work
-w
/work
-e
UPSTREAM_REPO
-e
UPSTREAM_TAG
-e
ENGINE_CUDA_CCCL_VERSION=${ENGINE_CUDA_CCCL_VERSION}
-e
BIN_DIR=/work/packaging/engine-wheel/lilbee_engine_llama_cpp/bin
-e
SHA_FILE=/work/cuda-libs.sha256
-e
DEPS_DIR=/work/deps-build/_deps
-e
OWNER=$(id -u):$(id -g)
${MANYLINUX_IMAGE}
bash
/work/tools/wheel-build/llama_cuda_manylinux.sh" ]
  [ "$(sed -n 2p "${PACK_LOG}")" = "docker llama_cuda_manylinux.sh" ]
  [ "$(cat "${ROOT}/cuda-libs.sha256")" = "cuda digests" ]
  [ "$(pack_file licenses/THIRD-PARTY/llama.cpp/_deps/cccl/LICENSE)" = "CCCL licence" ]
  [ "$(pack_file licenses/NOTICE-NVIDIA-CUDA)" = "NVIDIA notice" ]
}

@test "each variable that a build script requires reaches the container" {
  local script name names count
  for script in llama_gpu_manylinux.sh:5 llama_cuda_manylinux.sh:7; do
    count="${script#*:}"
    script="${script%:*}"
    if [ "${script}" = llama_cuda_manylinux.sh ]; then export BACKEND=cuda; fi
    run_copy "${script}" OUT="${OUT}"
    [ "$status" -eq 0 ]
    names="$(grep -E '^: "' "${REPO_ROOT}/tools/wheel-build/${script}" | grep -oE '\$\{[A-Z_]+:\?\}' | tr -d '${}:?')"
    [ "$(wc -w <<< "${names}")" -eq "${count}" ]
    for name in ${names}; do grep -qE "^${name}(=|$)" "${DOCKER_LOG}"; done
  done
}

@test "a pack carries its notices in the order of the bytes, and no web UI" {
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(pack_file licenses/THIRD-PARTY/llama.cpp/MANIFEST)" = "vendor/miniaudio/miniaudio.h.NOTICE
vendor/nlohmann/json.hpp.NOTICE
vendor/stb/stb_image.h.NOTICE" ]
  [ "$(pack_file licenses/LICENSE-llama.cpp)" = "llama.cpp licence" ]
  grep -qxF "gh api -H Accept: application/vnd.github.raw repos/tobocop2/llama.cpp/contents/LICENSE?ref=${ENGINE_LLAMA_CPP_REF}" "${PACK_LOG}"
}

@test "the pack states the terms of the cell, then the vendored terms, each one time" {
  LICENSE_TERMS='MIT AND Z-Term' LICENSE_EXPRESSION=other run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  local terms='MIT AND Z-Term AND MIT-0 AND Unlicense'
  [[ "$(pack_file pack.json)" == *"\"license\": \"${terms}\""* ]]
  [ "$(cat "${ROOT}/license-expression.txt")" = "${terms}" ]
}

@test "the macOS cell lists its notices and terms in the English order" {
  macos
  # The host of the test needs no such locale: the stub of sort reads the name only.
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(pack_file licenses/THIRD-PARTY/llama.cpp/MANIFEST)" = "vendor/stb/stb_image.h.NOTICE
vendor/nlohmann/json.hpp.NOTICE
vendor/miniaudio/miniaudio.h.NOTICE" ]
  [ "$(cat "${ROOT}/license-expression.txt")" = "MIT AND Unlicense AND MIT-0" ]
}

@test "the Windows cell lists its notices and terms in the order of the bytes" {
  windows_cuda
  LANG=en_US.UTF-8 run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(pack_file licenses/THIRD-PARTY/llama.cpp/MANIFEST)" = "_deps/cccl/LICENSE
vendor/miniaudio/miniaudio.h.NOTICE
vendor/nlohmann/json.hpp.NOTICE
vendor/stb/stb_image.h.NOTICE" ]
  [ "$(cat "${ROOT}/license-expression.txt")" = "MIT AND LicenseRef-NVIDIA-CUDA-EULA AND MIT-0 AND Unlicense" ]
}

@test "a licence step that fails stops the pack" {
  each_stops GH_API_STATUS=3
}

@test "an empty licence file stops the pack" {
  EMPTY_LICENSE=1 run bash "${SCRIPT}"
  [ "$status" -eq 1 ]
  [[ "$output" == *"empty licence file"*"LICENSE-llama.cpp"* ]]
  [ ! -e "${OUT}" ]
}

@test "a licence collector that fails after it wrote the terms stops the pack" {
  echo 'exit 7' >> "${ROOT}/tools/wheel-build/collect_vendored_licences.sh"
  run bash "${SCRIPT}"
  [ "$status" -eq 7 ]
  [ ! -e "${ROOT}/out" ]
  [ ! -e "${OUT}" ]
}

@test "a server build that fails stops the pack" {
  each_stops DOCKER_FAIL=1
  cuda
  each_stops DOCKER_FAIL=2
}

@test "a Windows cell whose server build or runtime step fails stops the pack" {
  windows_cuda
  each_stops NATIVE_STATUS=5 RUNTIME_STATUS=9
  [ "$status" -eq 9 ]
}

@test "the archive carries the commit time of the cloned source, and a Linux cell installs no tool" {
  SOURCE_DATE_EPOCH=1 run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  ! grep -q -- '-m pip install' "${PYTHON_CALLS}"
  grep -q 'pack_archive.py write pack-root out .*| epoch=1700000000 ' "${PYTHON_CALLS}"
  [ "$(grep -E ' llama\.cpp$' "${PACK_LOG}")" = "git clone -q --depth 1 --branch ${ENGINE_LLAMA_CPP_REF} https://github.com/tobocop2/llama.cpp.git llama.cpp
git log llama.cpp" ]
}

@test "a source without a commit time stops the pack before the archive" {
  echo 'exit 6' >> "${ROOT}/tools/wheel-build/source_date_epoch.sh"
  run bash "${SCRIPT}"
  [ "$status" -eq 6 ]
  [ ! -e "${ROOT}/out" ]
  [ ! -e "${OUT}" ]
}

@test "a ROCm cell lists the gfx targets of its kernels, and no other cell writes a list" {
  rocm
  LC_ALL=C run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(LC_ALL=C ls "${OUT}")" = "$(printf '%s\n' lilbee-linux-x86_64-rocm.gfx.txt "${ARCHIVE}" "${ARCHIVE}.sha256")" ]
  [ "$(cat "${OUT}/lilbee-linux-x86_64-rocm.gfx.txt")" = "gfx1030
gfx90a" ]
  [ "$(pack_file licenses/LICENSE-ROCm-HIP)" = "ROCm licence" ]
}

@test "a ROCm cell without kernels stops the pack" {
  rocm
  NO_KERNELS=1 LC_ALL=C run bash "${SCRIPT}"
  [ "$status" -eq 1 ]
  [[ "$output" == *"the pack carries no rocBLAS kernels"* ]]
  [ ! -e "${OUT}" ]
}

@test "the Windows CUDA cell builds with CUDA 12.4 and carries the runtime, the notices and the CCCL licence" {
  windows_cuda
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  grep -qxF "native backend=cu124 server_only=1 repo=https://github.com/tobocop2/llama.cpp.git ref=${ENGINE_LLAMA_CPP_REF}" "${PACK_LOG}"
  [ "$(pack_names bin)" = "cudart64_12.dll ggml.dll llama-server.exe msvcp140.dll" ]
  grep -qxF "runtime packaging/engine-wheel/${MODULE}/bin packaging/engine-wheel/NOTICE-MICROSOFT-VC-RUNTIME vs-licence.docx" "${PACK_LOG}"
  [ "$(pack_file licenses/NOTICE-MICROSOFT-VC-RUNTIME)" = notice ]
  [ "$(pack_file licenses/NOTICE-NVIDIA-CUDA)" = "NVIDIA notice" ]
  [ "$(cat "${ROOT}/vs-licence.docx")" = docx ]
  [ ! -e "${DOCKER_LOG}" ]
  [ ! -e "${ROOT}/deps-build" ]
}

@test "the Windows CUDA build lets git write the long paths of the CCCL tree" {
  windows_cuda
  local build="${ROOT}/tools/wheel-build/build_llama_server.sh"
  printf '%s\n' 'echo "longpaths=${GIT_CONFIG_KEY_0-unset}:${GIT_CONFIG_VALUE_0-unset}" >> "${PACK_LOG}"' \
    | cat - "${build}" > "${BATS_TEST_TMPDIR}/native.sh"
  cp "${BATS_TEST_TMPDIR}/native.sh" "${build}"
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  grep -qxF "longpaths=core.longpaths:true" "${PACK_LOG}"
}

@test "the Windows cell prunes the runtime DLLs that nothing imports, after pefile is installed and before the archive" {
  windows_cuda
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(cat "${BATS_TEST_TMPDIR}/prune.log")" = "--prune-runtime packaging/engine-wheel/${MODULE}/bin" ]
  grep -qF -- "--require-hashes --force-reinstall -r tools/wheel-build/windows-bundle-tools.constraints |" "${PYTHON_CALLS}"
  local pip prune build
  pip="$(grep -n 'windows-bundle-tools.constraints |' "${PYTHON_CALLS}" | cut -d: -f1)"
  prune="$(grep -n 'assert_engine_bundle.py' "${PYTHON_CALLS}" | cut -d: -f1)"
  build="$(grep -n -- 'pack_archive.py write' "${PYTHON_CALLS}" | cut -d: -f1)"
  [ "${pip}" -lt "${prune}" ]
  [ "${prune}" -lt "${build}" ]
}

@test "a cell that is not for Windows prunes no runtime DLL" {
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ ! -e "${BATS_TEST_TMPDIR}/prune.log" ]
  ! grep -q windows-bundle-tools "${PYTHON_CALLS}"
}

@test "a prune that fails stops the Windows pack before the archive" {
  windows_cuda
  printf '%s\n' 'raise SystemExit(3)' > "${ROOT}/tools/qa/assert_engine_bundle.py"
  run bash "${SCRIPT}"
  [ "$status" -eq 3 ]
  [ ! -e "${ROOT}/out" ]
  [ ! -e "${OUT}" ]
}

@test "a Windows cell whose tool install fails stops the pack before the archive" {
  windows_cuda
  PIP_STATUS=5 run bash "${SCRIPT}"
  [ "$status" -eq 5 ]
  [ ! -e "${ROOT}/out" ]
  [ ! -e "${OUT}" ]
}

@test "the macOS cell archives its libraries beside the server" {
  macos
  run bash "${SCRIPT}"
  [ "$status" -eq 0 ]
  [ "$(pack_names bin)" = "libggml.0.dylib llama-server" ]
}

# Run one manylinux script of the copy with IMAGE in place of the root of the container, up to its first cmake call.
# cmake ends with status 9.
run_server_build() {  # script
  local script="${ROOT}/tools/wheel-build/$1"
  export IMAGE="${BATS_TEST_TMPDIR}/image" STEPS="${BATS_TEST_TMPDIR}/steps.log"
  mkdir -p "${IMAGE}/opt/python/cp312-cp312/bin" "${IMAGE}/opt/rh/gcc-toolset-13/root/usr/bin" "${IMAGE}/tmp"
  cp "${BIN}/python" "${IMAGE}/opt/python/cp312-cp312/bin/python"
  tool g++ 'echo "g++ 13"'
  cp "${BIN}/g++" "${IMAGE}/opt/rh/gcc-toolset-13/root/usr/bin/g++"
  tool nproc 'echo 1'
  tool curl 'exit 0'
  tool nvcc 'echo nvcc'
  tool dnf 'echo dnf >> "${STEPS}"'
  tool cmake 'echo "cmake ${PATH%%:*}" >> "${STEPS}"' 'exit 9'
  sed -e "s#=/tmp/#=${IMAGE}/tmp/#" -e "s#/opt/#${IMAGE}/opt/#g" "${REPO_ROOT}/tools/wheel-build/$1" > "${script}"
  BIN_DIR="${BATS_TEST_TMPDIR}/out-bin" SHA_FILE="${BATS_TEST_TMPDIR}/sha" DEPS_DIR="${BATS_TEST_TMPDIR}/deps" OWNER=1:1 run bash "${script}"
}

server_builds_with_pinned_tools() {  # script
  run_server_build "$1"
  [ "$status" -eq 9 ]
  [ "$(sed 's/ | epoch=.*//' "${PYTHON_CALLS}")" = "${IMAGE}/opt/python/cp312-cp312/bin/python -m venv ${IMAGE}/tmp/build-venv
${IMAGE}/tmp/build-venv/bin/python -m pip install --require-hashes --force-reinstall -r ${ROOT}/tools/wheel-build/llama-tools-linux.constraints" ]
  [ "$(cat "${STEPS}")" = "dnf
cmake ${IMAGE}/tmp/build-venv/bin" ]
}

server_refuses_an_old_venv() {  # script
  mkdir -p "${BATS_TEST_TMPDIR}/image/tmp/build-venv"
  run_server_build "$1"
  [ "$status" -eq 2 ]
  [[ "$output" == *"${1%.sh}: an earlier build used this container (${IMAGE}/tmp/build-venv exists)"* ]]
  [ ! -e "${PYTHON_CALLS}" ]
  [ ! -e "${STEPS}" ]
}

server_stops_without_tools() {  # script
  PIP_STATUS=5 run_server_build "$1"
  [ "$status" -eq 5 ]
  [ "$(cat "${STEPS}")" = dnf ]
}

@test "the GPU server builds with the pinned tools of a new venv first on PATH" {
  server_builds_with_pinned_tools llama_gpu_manylinux.sh
}

@test "the CUDA server builds with the pinned tools of a new venv first on PATH" {
  server_builds_with_pinned_tools llama_cuda_manylinux.sh
}

@test "a venv of an earlier build stops the GPU server build" {
  server_refuses_an_old_venv llama_gpu_manylinux.sh
}

@test "a venv of an earlier build stops the CUDA server build" {
  server_refuses_an_old_venv llama_cuda_manylinux.sh
}

@test "an install of the build tools that fails stops the GPU server build" {
  server_stops_without_tools llama_gpu_manylinux.sh
}

@test "an install of the build tools that fails stops the CUDA server build" {
  server_stops_without_tools llama_cuda_manylinux.sh
}

@test "only the llama.cpp pack and the build of the server read the llama tools" {
  local file users
  users="$(cd "${REPO_ROOT}/tools/wheel-build" && grep -lE 'llama_(cuda|gpu)_manylinux\.sh$' -- *.sh)"
  [ "${users}" = pack_llama.sh ]
  users="$(cd "${REPO_ROOT}/tools/wheel-build" && LC_ALL=C grep -l 'llama-tools-' -- *.sh)"
  [ "${users}" = "llama_cuda_manylinux.sh
llama_gpu_manylinux.sh" ]
  for file in linux macos; do [ -s "${REPO_ROOT}/tools/wheel-build/llama-tools-${file}.constraints" ]; done
}

@test "each requirements file pins its tools, each one time, to one version and one digest" {
  local hash='--hash=sha256:[0-9a-f]{64}' lines want
  lines="$(grep -v '^#' "${REPO_ROOT}/tools/wheel-build/llama-tools-linux.constraints")"
  printf -v want '^cmake==[0-9.]+ [\\]\n    %s\nninja==[0-9.]+ [\\]\n    %s$' "${hash}" "${hash}"
  [[ "${lines}" =~ ${want} ]]
  lines="$(grep -v '^#' "${REPO_ROOT}/tools/wheel-build/llama-tools-macos.constraints")"
  printf -v want '^altgraph==[0-9.]+ [\\]\n    %s\ndelocate==0\\.13\\.0 [\\]\n    %s\nmacholib==[0-9.]+ [\\]\n    %s\ntyping_extensions==[0-9.]+ [\\]\n    %s$' "${hash}" "${hash}" "${hash}" "${hash}"
  [[ "${lines}" =~ ${want} ]]
}
