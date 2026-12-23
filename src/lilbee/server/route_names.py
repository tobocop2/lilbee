"""The REST route and the MCP tool that do what a command in an error message does.

The messages in the engine and model code name a lilbee command, because the CLI and the TUI
show them as they are. An HTTP caller has no command line, and an MCP client has none either.
The server adds the route where an error becomes an HTTP response, with `name_routes`. The MCP
server adds the tool where it returns an error or a notice, with `name_tools`. Both apply to
the warnings a client reads, with `name_warnings`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

from lilbee.core.health_warnings import HealthWarning


class _Route(NamedTuple):
    command: str
    method: str
    path: str
    note: str = ""
    tool: str = ""
    tool_note: str = ""
    http_tool_note: str = ""
    """The tool note when the MCP server is mounted on the HTTP server, if it differs."""


# There is no entry for `lilbee model rm`: the delete route takes one path segment, so it cannot
# remove a model whose ref holds a slash. The crawler setup has a route and no MCP tool.
# `lilbee rebuild` is the sync route and the sync tool with force_rebuild set.
_ROUTES: tuple[_Route, ...] = (
    _Route("lilbee model pull", "POST", "/api/models/pull", tool="model_pull"),
    _Route("lilbee model list", "GET", "/api/models/installed", tool="model_list"),
    _Route(
        "lilbee engine install",
        "POST",
        "/api/engines/install",
        ", which needs allow_http_engines",
        tool="engine_install",
        tool_note=", which needs mcp_engines_enabled",
        http_tool_note=", which needs mcp_engines_enabled and allow_http_engines",
    ),
    _Route(
        "lilbee engine list",
        "GET",
        "/api/engines",
        tool="engine_list",
        tool_note=", which needs mcp_engines_enabled",
    ),
    _Route(
        "lilbee engine update",
        "POST",
        "/api/engines/update",
        ", which needs allow_http_engines",
        tool="engine_update",
        tool_note=", which needs mcp_engines_enabled",
        http_tool_note=", which needs mcp_engines_enabled and allow_http_engines",
    ),
    _Route("lilbee setup crawler", "POST", "/setup/crawler"),
    _Route(
        "lilbee rebuild",
        "POST",
        "/api/sync",
        ", with force_rebuild true",
        tool="sync",
        tool_note=", with force_rebuild true",
    ),
)


def name_routes(text: str) -> str:
    """*text* with a sentence for each command it names, giving the route that does the same.

    A command whose route the text already names gets no sentence.
    """
    sentences = [
        f"Over HTTP, call {r.method} {r.path}{r.note} in place of '{r.command}'."
        for r in _ROUTES
        if r.command in text and r.path not in text
    ]
    return " ".join([text, *sentences])


def name_tools(text: str, *, http_mounted: bool = False) -> str:
    """*text* with a sentence for each command it names, giving the MCP tool that does the same.

    A command with no MCP tool, or whose tool the text already names, gets no sentence.
    *http_mounted* is True when the MCP server runs inside the HTTP server, where a tool can
    need more settings.
    """
    sentences = [
        f"Over MCP, call the {r.tool} tool"
        f"{(r.http_tool_note if http_mounted else '') or r.tool_note} in place of '{r.command}'."
        for r in _ROUTES
        if r.tool and r.command in text and r.tool not in text
    ]
    return " ".join([text, *sentences])


def name_warnings(
    warnings: Iterable[HealthWarning], namer: Callable[[str], str]
) -> list[HealthWarning]:
    """*warnings* with *namer* applied to the message and the remedy of each one."""
    return [
        w.model_copy(
            update={"message": namer(w.message), "remedy": namer(w.remedy) if w.remedy else None}
        )
        for w in warnings
    ]


def name_engine_list(payload: dict[str, Any], namer: Callable[[str], str]) -> dict[str, Any]:
    """The engine list *payload* with *namer* applied to each text that names a command."""
    build = payload["server_build"]
    if build is not None and build["remedy"] is not None:
        build = {**build, "remedy": namer(build["remedy"])}
    return {
        **payload,
        "damaged": [{**row, "error": namer(row["error"])} for row in payload["damaged"]],
        "server_build": build,
    }
