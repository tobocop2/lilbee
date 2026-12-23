#!/usr/bin/env bash
# Publishes the npm launcher at a release tag, then lists it in the MCP
# Registry. A release candidate publishes under the dist-tag rc and is not
# listed, because the registry would rank it as the latest version. The tag's
# own package.json and server.json must be the release the
# tag names, so the check runs before anything is published. A version npm
# already holds is not published again, and the registry listing still runs, so
# a re-run after a failed listing lists it.
# The script exits 0 only when every registry it publishes to serves the
# version. An unset NPM_TRUSTED_PUBLISHING fails it.
# Usage: publish_npm.sh <tag>
# Env: NPM_TRUSTED_PUBLISHING must be 'enabled'.
set -euo pipefail

tag="${1:?usage: publish_npm.sh <tag>}"
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

cd "${root}"
bash scripts/release_version.sh check "${tag}"

version=$(jq -r '.version' packages/lilbee/package.json)
published=$(npm view lilbee versions --json | jq -r --arg v "${version}" '[.] | flatten | index($v) != null')
echo "lilbee ${version} on npm: ${published}"

if [ "${NPM_TRUSTED_PUBLISHING:-}" != "enabled" ]; then
  echo "The repository variable NPM_TRUSTED_PUBLISHING is not 'enabled', so lilbee ${version} did not publish to npm or the MCP Registry. Finish the one-time npmjs setup in packages/lilbee/docs/publishing.md, then set the variable." >&2
  exit 1
fi

dist_tag=latest
case "${version}" in *-rc.*) dist_tag=rc ;; esac

if [ "${published}" = "true" ]; then
  echo "Skipped the npm publish: lilbee ${version} is already on npm."
else
  (cd packages/lilbee && npm publish --access public --tag "${dist_tag}")
fi

if [ "${dist_tag}" = "rc" ]; then
  echo "lilbee ${version} is a release candidate, so it is not listed in the MCP Registry."
  exit 0
fi

# The registry reads mcpName from the published package, so this runs after the publish.
bash scripts/publish_mcp_registry.sh server.json
