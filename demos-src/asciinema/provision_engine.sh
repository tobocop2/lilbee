#!/usr/bin/env bash
# Canonical lilbee + engine provisioning for hosts. NO COMPILATION.
# Installs lilbee from PyPI, then the engine pack with `lilbee engine install`, the
# same two steps a user runs. Source this; do NOT set LILBEE_LLAMA_SERVER_PATH, it
# would hide the pack.
#
#   LILBEE_VERSION=0.6.90b694 VENV=/root/venv source provision_engine.sh   # reels (release candidate)
#   REF=fix/embed-429-cold-start-retry source provision_engine.sh          # test a branch
#
# LILBEE_VERSION: the version to install (default: the newest pre-release).
# ENGINE        : the engine to install (default llama.cpp).
# REF           : optional git ref whose python is overlaid on top of the release.
set -x
: "${VENV:=/root/venv}"
: "${ENGINE:=llama.cpp}"
: "${REPO:=https://github.com/tobocop2/lilbee}"

python3 -m venv "$VENV" && "$VENV/bin/pip" install -q --upgrade pip >/dev/null 2>&1
SPEC=lilbee
[ -n "${LILBEE_VERSION:-}" ] && SPEC="lilbee==${LILBEE_VERSION}"
for attempt in 1 2 3; do
  "$VENV/bin/pip" install -q --pre --retries 5 --timeout 120 "$SPEC" && break
  echo "lilbee install attempt $attempt failed; retrying" >&2; sleep 10
done
# Optional: overlay an unmerged branch's python while keeping the release deps.
if [ -n "${REF:-}" ]; then
  "$VENV/bin/pip" install -q --no-deps --force-reinstall "git+${REPO}@${REF}"
fi
export PATH="$VENV/bin:$PATH"

# The pack is a large download: retry it.
for attempt in 1 2 3; do
  lilbee engine install "$ENGINE" && break
  echo "engine install attempt $attempt failed; retrying" >&2; sleep 10
done

# Sanity: the engine must be listed as installed (proves the pack, not a stub).
if ! command -v lilbee >/dev/null \
   || ! lilbee --json engine list | "$VENV/bin/python" -c 'import json,sys; e=sys.argv[1]; sys.exit(0 if any(b["engine"]==e for b in json.load(sys.stdin)["builds"]) else 1)' "$ENGINE"; then
  echo "PROVISION_FAILED: lilbee=$(command -v lilbee) engine=$ENGINE ref=${REF:-none}" >&2
  return 1 2>/dev/null || exit 1
fi
echo "engine OK: $(lilbee --version 2>/dev/null | head -1) | $ENGINE | ref=${REF:-release}"
