"""The request headers of the tools that read the GitHub API."""

from __future__ import annotations

import os


def github_headers() -> dict[str, str]:
    """The headers of a GitHub API request; the token of GH_TOKEN raises the rate limit."""
    headers = {"User-Agent": "lilbee"}
    if token := os.environ.get("GH_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    return headers
