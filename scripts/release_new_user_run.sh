#!/usr/bin/env bash
# Run the new-user scenario on a release executable: from an empty library to an answer.
# Usage: release_new_user_run.sh <executable> <evidence-dir>
set -euo pipefail

usage="usage: release_new_user_run.sh <executable> <evidence-dir>"
exe="${1:?${usage}}"
out="${2:?${usage}}"

if [[ ! -x "${exe}" ]]; then
    echo "::error::${exe} is not an executable file"
    exit 1
fi

# The terminal of the run is tmux on Linux and macOS, and a Windows pseudo console on Windows.
if [[ "${RUNNER_OS:-$(uname -s)}" != Windows ]] && ! command -v tmux >/dev/null; then
    if command -v dnf >/dev/null; then
        dnf install -y tmux
    elif command -v brew >/dev/null; then
        brew install tmux
    else
        echo "::error::tmux is not installed and there is no dnf or brew to install it"
        exit 1
    fi
fi

# Without a UTF-8 locale tmux replaces the box characters that the run reads.
export LANG="${LANG:-C.UTF-8}"
export LILBEE_E2E_INSTALL=frozen
export LILBEE_E2E_FROZEN="${exe}"
export LILBEE_E2E_SCENARIO='new-user:*'
export LILBEE_E2E_OUT="${out}"

# No --no-sync: the release cell has no dev group, so no pytest, until this syncs it.
uv run --extra providers pytest tests/e2e/test_scenarios_run.py --no-cov -p no:randomly -q
