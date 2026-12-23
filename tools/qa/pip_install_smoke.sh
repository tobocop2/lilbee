#!/usr/bin/env bash
# Release gate for `pip install --pre lilbee` on a computer with no engine: it
# installs the lilbee wheel alone in a venv, runs tools/qa/artifact_smoke.sh, and
# checks that the engine that serves is the one the first use downloaded.
#
# Reads:
#   WHEEL_DIR    folder that holds the built lilbee-*.whl (required)
#   MODELS_DIR   models dir holding the mirror set (default: platform dir)
#   VENV         venv to install into (default: a new temporary one)
#   PYTHON       interpreter that makes the venv (default: python)

set -euo pipefail

wheel_dir="${WHEEL_DIR:?WHEEL_DIR is required}"
here="$(dirname "${BASH_SOURCE[0]}")"
# shellcheck source=tools/qa/default_models_dir.sh
. "${here}/default_models_dir.sh"
export MODELS_DIR="${MODELS_DIR:-$(default_models_dir)}"
# The first use installs packs into the engines folder beside the models folder.
engines_dir="$(dirname "${MODELS_DIR}")/engines"

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

# Each check below refuses a start that would let the gate pass for the wrong reason.
if server=$(command -v llama-server); then
  fail "a llama-server is already on PATH: ${server}"
fi
[ -z "${LILBEE_LLAMA_SERVER_PATH:-}" ] || fail "LILBEE_LLAMA_SERVER_PATH is set: ${LILBEE_LLAMA_SERVER_PATH}"
if [ -d "${engines_dir}" ] && [ -n "$(ls -A "${engines_dir}")" ]; then
  fail "the engines folder is not empty at start: ${engines_dir}"
fi

wheels=("${wheel_dir}"/lilbee-*.whl)
[ -f "${wheels[0]}" ] || fail "no lilbee wheel in ${wheel_dir}"

work=$(mktemp -d)
# A delete that fails must not change the exit code.
trap 'rm -rf "${work}" || true' EXIT
venv="${VENV:-${work}/venv}"
"${PYTHON:-python}" -m venv "${venv}"
bin="${venv}/bin"
[ -d "${venv}/Scripts" ] && bin="${venv}/Scripts"
# The command of the install page. --pre resolves other dependency versions than
# a plain install does.
"${bin}/python" -m pip install --pre "${wheels[0]}"
"${bin}/python" -I "${here}/pip_engine_check.py" no-wheel

# An empty data folder. A native Windows executable needs a Windows path.
data_dir="${work}/data"
mkdir -p "${data_dir}"
if command -v cygpath > /dev/null; then
  data_dir=$(cygpath -m "${data_dir}")
fi
export LILBEE_DATA="${data_dir}"

# The wheel alone carries no crawler or other extra.
SKIP_CRAWL=1 LILBEE_EXE="${bin}/lilbee" bash "${here}/artifact_smoke.sh"

LILBEE_MODELS_DIR="${MODELS_DIR}" "${bin}/python" -I "${here}/pip_engine_check.py" pack
echo "PIP INSTALL SMOKE PASSED"
