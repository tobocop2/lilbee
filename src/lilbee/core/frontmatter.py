"""Frontmatter of a markdown page: where it sits and the YAML fields it holds."""

from __future__ import annotations

from typing import Any

import yaml


def frontmatter_span(lines: list[str]) -> tuple[int, int] | None:
    """The line indexes of the frontmatter's opening and closing ``---``, or None without one.

    A draft carries its marker comments above the frontmatter (drift,
    collision, origin), so the leading marker run is skipped before the
    opening delimiter is looked for. The writers separate stacked markers with
    a blank line, so blank lines are consumed too once a marker has been seen,
    and never before one: a page with no marker still requires ``---`` on line
    zero. Scans line by line so ``---`` inside YAML content is not mistaken for
    the closing delimiter.
    """
    start = 0
    seen_marker = False
    while start < len(lines):
        stripped = lines[start].lstrip()
        is_marker = stripped.startswith("<!--")
        is_blank_after_marker = seen_marker and not stripped
        if not (is_marker or is_blank_after_marker):
            break
        seen_marker = seen_marker or is_marker
        start += 1
    if start >= len(lines) or lines[start].strip() != "---":
        return None
    for i in range(start + 1, len(lines)):
        if lines[i].strip() == "---":
            return start, i
    return None


def parse_frontmatter(text: str) -> dict[str, Any]:
    """Extract YAML frontmatter fields from a wiki page string; empty without frontmatter."""
    lines = text.splitlines()
    span = frontmatter_span(lines)
    if span is None:
        return {}
    start, end_idx = span
    block = "\n".join(lines[start + 1 : end_idx])
    try:
        return yaml.safe_load(block) or {}
    except yaml.YAMLError:
        return {}
