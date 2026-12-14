#!/usr/bin/env bats
# tools/wheel-build/build_hipblas_without_solver.sh against stand-ins for git, cmake and readelf.
# The real build needs the ROCm SDK and a clone of rocm-libraries; these tests cover the exit code
# and the scratch folder, which the script removes in an EXIT trap.

bats_require_minimum_version 1.5.0

setup() {
  load helpers
  REPO_ROOT="$(cd "${BATS_TEST_DIRNAME}/../.." && pwd)"
  SCRIPT="${REPO_ROOT}/tools/wheel-build/build_hipblas_without_solver.sh"
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/engine-versions.env"
  STUBS="${BATS_TEST_TMPDIR}/bin"
  OUT="${BATS_TEST_TMPDIR}/out"
  mkdir -p "${STUBS}"

  # git: a clone makes its destination folder; rev-parse prints the pinned commit.
  cat > "${STUBS}/git" <<'STUB'
#!/usr/bin/env bash
case "$*" in
  clone*) for last; do :; done; mkdir -p "${last}" ;;
  *rev-parse*) echo "${ENGINE_ROCM_LIBRARIES_COMMIT}" ;;
esac
STUB
  # cmake: the configure call records the library folder; the build call writes the library there.
  cat > "${STUBS}/cmake" <<'STUB'
#!/usr/bin/env bash
[ -z "${STUB_CMAKE_RC:-}" ] || exit "${STUB_CMAKE_RC}"
if [ "$1" = "--build" ]; then
  lib_dir="$(cat "${BATS_TEST_TMPDIR}/lib_dir")"
  mkdir -p "${lib_dir}"
  echo "built hipblas" > "${lib_dir}/libhipblas.so.3"
else
  for arg; do
    case "${arg}" in -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=*) echo "${arg#*=}" > "${BATS_TEST_TMPDIR}/lib_dir" ;; esac
  done
fi
STUB
  printf '#!/bin/sh\necho " 0x000000000000000e (SONAME)  Library soname: [libhipblas.so.3]"\n' > "${STUBS}/readelf"
  printf '#!/bin/sh\necho 1\n' > "${STUBS}/nproc"
  chmod +x "${STUBS}/git" "${STUBS}/cmake" "${STUBS}/readelf" "${STUBS}/nproc"
  export ENGINE_ROCM_LIBRARIES_COMMIT
  PATH="${STUBS}:${PATH}"
}

@test "the library lands in the output folder under the SDK soname" {
  run bash "${SCRIPT}" libhipblas.so.3 "${OUT}"
  [ "$status" -eq 0 ]
  [ -f "${OUT}/libhipblas.so.3" ]
}

@test "a scratch folder that cannot be removed keeps the exit code of a pass" {
  stub_failing_rm "${BATS_TEST_TMPDIR}/failrm"
  PATH="${BATS_TEST_TMPDIR}/failrm:${PATH}"
  run --separate-stderr bash "${SCRIPT}" libhipblas.so.3 "${OUT}"
  [ "$status" -eq 0 ]
  [ -f "${OUT}/libhipblas.so.3" ]
  [[ "$stderr" == *"could not remove"* ]]
}

@test "a scratch folder that cannot be removed keeps the exit code of a failed build" {
  stub_failing_rm "${BATS_TEST_TMPDIR}/failrm"
  PATH="${BATS_TEST_TMPDIR}/failrm:${PATH}"
  STUB_CMAKE_RC=7 run --separate-stderr bash "${SCRIPT}" libhipblas.so.3 "${OUT}"
  [ "$status" -eq 7 ]
  [[ "$stderr" == *"could not remove"* ]]
}
