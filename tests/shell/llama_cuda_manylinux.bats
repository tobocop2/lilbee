#!/usr/bin/env bats
# tools/wheel-build/llama_cuda_manylinux.sh up to its cmake call, on stubs, in a copy with the paths of the image moved.

@test "the Linux CUDA configure takes the CCCL tag of the variable" {
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  local bin="${BATS_TEST_TMPDIR}/bin" work="${BATS_TEST_TMPDIR}/work" script text name
  mkdir -p "${bin}" "${work}"
  cp -R "${REPO_ROOT}/tools/wheel-build" "${work}/wb"
  script="${work}/wb/llama_cuda_manylinux.sh"
  text="$(cat "${script}")"
  text="${text//\/opt\/python\/cp312-cp312\/bin\/python/${bin}\/python}"
  text="${text//\/tmp\/build-venv/${work}\/new-venv}"
  text="${text//\/opt\/rh\/gcc-toolset-13\/root\/usr\/bin/${bin}}"
  text="${text//\/tmp\/llama.cpp/${work}\/llama.cpp}"
  printf '%s\n' "${text}" > "${script}"
  for name in curl dnf git nvcc g++ gcc; do printf '#!/bin/sh\nexit 0\n' > "${bin}/${name}"; chmod +x "${bin}/${name}"; done
  printf '%s\n' '#!/usr/bin/env bash' \
    'mkdir -p "$3/bin"; printf "#!/bin/sh\nexit 0\n" > "$3/bin/python"; chmod +x "$3/bin/python"' > "${bin}/python"
  # The configure stops the script, so nothing after it runs.
  printf '%s\n' '#!/usr/bin/env bash' 'echo "$*" >> "${CMAKE_LOG}"' 'exit 9' > "${bin}/cmake"
  chmod +x "${bin}/python" "${bin}/cmake"
  export PATH="${bin}:${PATH}" CMAKE_LOG="${work}/cmake.log"
  export UPSTREAM_REPO=a/b UPSTREAM_TAG=t BIN_DIR="${work}/out" OWNER=1:1 SHA_FILE="${work}/sha" DEPS_DIR="${work}/deps"
  export ENGINE_CUDA_CCCL_VERSION=v9.9.9
  run bash "${script}"
  [ "$status" -eq 9 ]
  grep -qF -- "-DGGML_CUDA_CCCL_VERSION=v9.9.9" "${CMAKE_LOG}"
}
