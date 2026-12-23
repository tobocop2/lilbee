#!/usr/bin/env bash
# Fail when the llama.cpp source files that mark a tensor for a read from disk are
# not the ones lilbee leaves out of its memory estimate.
# Usage: check_lazy_sources.sh <llama.cpp source tree>
set -euo pipefail

src="$1"
# Sorted model file names; the llama adapter lists the same architectures.
expected="deepseek41 gemma4 hy-v4-flash qwen4exp "

if [ ! -f "${src}/common/arg.cpp" ]; then
  echo "lazy tensor check: ${src}/common/arg.cpp is absent, so the flag cannot be read" >&2
  exit 1
fi

# A source without the flag reads no tensor from disk.
grep -q -- '--lazy-mode' "${src}/common/arg.cpp" || exit 0

found="$({ grep -l 'TENSOR_READ_LAZY' "${src}"/src/models/*.cpp || true; } \
  | sed 's|.*/||; s|\.cpp$||' | LC_ALL=C sort | tr '\n' ' ')"

if [ "${found}" != "${expected}" ]; then
  echo "lazy tensor sources changed: the engine marks [${found% }], lilbee lists [${expected% }]" >&2
  echo "Update the architectures in the llama adapter and in ${BASH_SOURCE[0]##*/}." >&2
  exit 1
fi
