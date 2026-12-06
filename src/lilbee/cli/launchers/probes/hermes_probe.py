"""The probes that lilbee runs by path in hermes's interpreter, on the standard library only."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import sys

HTTP_MCP = "http-mcp"
"""Exit 0 when the interpreter can import the Streamable-HTTP MCP client, else exit 1."""
MCP_REQUIREMENTS = "mcp-requirements"
"""Print the pinned requirements of hermes's ``mcp`` extra as a JSON list."""


def has_http_mcp() -> bool:
    """Whether this interpreter can import the Streamable-HTTP MCP client of hermes."""
    try:
        importlib.import_module("mcp.client.streamable_http")
    except ImportError:
        return False
    return True


def mcp_requirements() -> list[str]:
    """The requirements that hermes's metadata pins for its ``mcp`` extra, or an empty list."""
    try:
        requirements = importlib.metadata.requires("hermes-agent") or []
    except (importlib.metadata.PackageNotFoundError, UnicodeDecodeError):
        return []
    pinned = []
    for requirement in requirements:
        name, _, marker = requirement.partition(";")
        if "extra" in marker and "mcp" in marker:
            pinned.append(name.strip())
    return pinned


def main(argv: list[str]) -> int:
    """Run the probe that *argv* names and return the exit code."""
    if argv == [HTTP_MCP]:
        return 0 if has_http_mcp() else 1
    if argv == [MCP_REQUIREMENTS]:
        print(json.dumps(mcp_requirements()))
        return 0
    print(f"usage: hermes_probe.py {HTTP_MCP}|{MCP_REQUIREMENTS}", file=sys.stderr)
    return 2


if __name__ == "__main__":  # pragma: no cover - process entry glue; the subprocess tests run it
    sys.exit(main(sys.argv[1:]))
