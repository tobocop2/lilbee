"""A fresh interpreter imports each provider-layer entry point first without a cycle."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import lilbee.catalog
import lilbee.core

_CATALOG_DIR = Path(lilbee.catalog.__file__).parent
_SRC_ROOT = Path(lilbee.__file__).parent.parent
_CORE_DIR = Path(lilbee.core.__file__).parent


def test_config_import_leaves_the_app_services_unloaded(tmp_path: Path) -> None:
    """A model ref in config.toml runs the ref validator, which reaches the catalog, not app."""
    (tmp_path / "config.toml").write_text(
        'chat_model = "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf"\n', encoding="utf-8"
    )
    probe = (
        "import sys, lilbee.core.config as c; "
        "print(c.cfg.chat_model); print('lilbee.app.services' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        stdin=subprocess.DEVNULL,
        env={**os.environ, "LILBEE_DATA": str(tmp_path)},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf", "False"]


def _absolute_module(node: ast.ImportFrom, package: str) -> str:
    """The dotted module of a ``from`` import; a relative one resolves against *package*."""
    module = node.module or ""
    if not node.level:
        return module
    base = package.split(".")[: len(package.split(".")) - (node.level - 1)]
    return ".".join([*base, module] if module else base)


def _reaches(node: ast.AST, package: str, target: str) -> bool:
    """True for ``import lilbee.<target>``, ``from lilbee.<target> import x`` and the like.

    ``from lilbee import <target>`` counts too. A relative import counts when it
    resolves to the same place from *package*.
    """
    dotted = f"lilbee.{target}"
    if isinstance(node, ast.Import):
        return any(a.name.startswith(dotted) for a in node.names)
    if isinstance(node, ast.ImportFrom):
        module = _absolute_module(node, package)
        return module.startswith(dotted) or (
            module == "lilbee" and any(a.name == target for a in node.names)
        )
    return False


def _upward_import_lines(source: str, package: str, target: str = "app") -> list[int]:
    """Lines of every *target* import in *source*; every node counts, so a function body too."""
    return [node.lineno for node in ast.walk(ast.parse(source)) if _reaches(node, package, target)]


def _package_of(path: Path) -> str:
    """The dotted package a module file sits in, from its path under the source root."""
    return ".".join(path.relative_to(_SRC_ROOT).parent.parts)


@pytest.mark.parametrize(
    ("source", "package"),
    [
        ("import lilbee.app.search", "lilbee.core"),
        ("from lilbee.app.search import x", "lilbee.core"),
        ("from lilbee import app", "lilbee.core"),
        ("from lilbee import config, app", "lilbee.core"),
        ("def f():\n    from lilbee import app\n", "lilbee.core"),
        ("def f():\n    from lilbee.app.search import x\n", "lilbee.core"),
        ("def f():\n    from ..app import search\n", "lilbee.core"),
        ("def f():\n    from ...app import search\n", "lilbee.core.config"),
        ("def f():\n    from .. import app\n", "lilbee.core"),
    ],
)
def test_the_rule_catches_each_way_to_reach_app(source: str, package: str) -> None:
    assert _upward_import_lines(source, package) != []


@pytest.mark.parametrize(
    ("source", "package"),
    [
        ("from lilbee import config", "lilbee.core"),
        ("from lilbee.core import app", "lilbee.core"),
        ("import lilbee.catalog", "lilbee.core"),
        ("from .enums import ProfileScope", "lilbee.core.config"),
        ("from . import app", "lilbee.core.config"),
        ("from ..text import x", "lilbee.core.config"),
    ],
)
def test_the_rule_passes_imports_that_do_not_reach_app(source: str, package: str) -> None:
    assert _upward_import_lines(source, package) == []


@pytest.mark.parametrize("path", sorted(_CATALOG_DIR.glob("*.py")), ids=lambda p: p.name)
def test_catalog_module_imports_nothing_from_app(path: Path) -> None:
    """catalog is layer 1: app is layer 4, so a caller passes app's objects in.

    Every node counts, so an import inside a function is an upward import too.
    """
    assert _upward_import_lines(path.read_text(encoding="utf-8"), _package_of(path)) == []


@pytest.mark.parametrize("path", sorted(_CORE_DIR.rglob("*.py")), ids=lambda p: p.name)
def test_core_module_imports_nothing_from_app(path: Path) -> None:
    """core sits below app, so a caller passes app's objects in, also inside a function."""
    assert _upward_import_lines(path.read_text(encoding="utf-8"), _package_of(path)) == []


@pytest.mark.parametrize(
    ("source", "package"),
    [
        ("import lilbee.providers", "lilbee.core.config"),
        ("from lilbee.providers.roles import WorkerRole", "lilbee.core.config"),
        ("from lilbee import providers", "lilbee.core.config"),
        ("def f():\n    from lilbee.providers import model_ref\n", "lilbee.core.config"),
        ("def f():\n    from ...providers import roles\n", "lilbee.core.config"),
    ],
)
def test_the_rule_catches_each_way_to_reach_providers(source: str, package: str) -> None:
    assert _upward_import_lines(source, package, "providers") != []


@pytest.mark.parametrize("path", sorted(_CORE_DIR.rglob("*.py")), ids=lambda p: p.name)
def test_core_module_imports_nothing_from_providers(path: Path) -> None:
    """core sits below providers, so the package root hands core what it needs from them.

    Every node counts, so an import inside a function is an upward import too.
    """
    source = path.read_text(encoding="utf-8")
    assert _upward_import_lines(source, _package_of(path), "providers") == []


@pytest.mark.parametrize(
    ("source", "package"),
    [
        ("import lilbee.data", "lilbee.core"),
        ("from lilbee.data.store import SearchChunk", "lilbee.core"),
        ("from lilbee import data", "lilbee.core"),
        ("def f():\n    from lilbee.data.store import SearchChunk\n", "lilbee.core"),
        ("def f():\n    from ...data import store\n", "lilbee.core.config"),
    ],
)
def test_the_rule_catches_each_way_to_reach_data(source: str, package: str) -> None:
    assert _upward_import_lines(source, package, "data") != []


@pytest.mark.parametrize("path", sorted(_CORE_DIR.rglob("*.py")), ids=lambda p: p.name)
def test_core_module_imports_nothing_from_data(path: Path) -> None:
    """core sits below data, so a caller passes the store's rows in, also inside a function."""
    source = path.read_text(encoding="utf-8")
    assert _upward_import_lines(source, _package_of(path), "data") == []


def test_the_core_census_finds_the_config_modules() -> None:
    assert {p.name for p in _CORE_DIR.rglob("*.py")} >= {"model.py", "provider_rules.py"}


@pytest.mark.parametrize(
    "module",
    [
        "lilbee.providers.fleet.engine_reaper",
        "lilbee.providers.fleet.swap_manager",
        "lilbee.providers.roles",
        "lilbee.providers.reload_keys",
    ],
)
def test_module_imports_first_in_fresh_interpreter(module: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        stdin=subprocess.DEVNULL,
    )
    assert result.returncode == 0, result.stderr
