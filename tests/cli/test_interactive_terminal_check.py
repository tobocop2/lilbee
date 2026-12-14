"""One interactive-terminal check: every CLI site reads it from the shared helper."""

from __future__ import annotations

import ast
from pathlib import Path

import lilbee

# The only file under src/lilbee/cli allowed to call sys.stdin/stdout.isatty().
_SHARED_HOME = "helpers.py"


def _direct_terminal_checks() -> set[str]:
    """Every ``sys.stdin``/``sys.stdout`` ``isatty()`` call under cli/, as file:line."""
    cli_root = Path(lilbee.__file__).parent / "cli"
    hits: set[str] = set()

    def visit(node: ast.AST, label: str) -> None:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "isatty"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr in ("stdin", "stdout")
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id == "sys"
        ):
            hits.add(f"{label}:{node.lineno}")
        for child in ast.iter_child_nodes(node):
            visit(child, label)

    for path in sorted(cli_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        visit(tree, path.relative_to(cli_root).as_posix())
    return hits


def test_the_one_terminal_check_lives_in_the_shared_helper() -> None:
    hits = _direct_terminal_checks()
    assert any(hit.startswith(f"{_SHARED_HOME}:") for hit in hits), (
        "lilbee.cli.helpers no longer holds the interactive-terminal check"
    )


def test_no_command_checks_the_terminal_on_its_own() -> None:
    """Only the shared helper may read the streams; every command calls it."""
    outside = {hit for hit in _direct_terminal_checks() if not hit.startswith(f"{_SHARED_HOME}:")}
    assert not outside, "interactive-terminal checks that bypass lilbee.cli.helpers: " + ", ".join(
        sorted(outside)
    )
