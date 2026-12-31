"""Guard dependency specifiers against known-broken resolutions.

Every lilbee release is a pre-release, so the documented install commands
pass --pre / --prerelease=allow. uv and pip apply that strategy to the whole
resolution, not just lilbee, so an unbounded extra can resolve to an untested
pre-release of a dependency. These tests pin down ranges that are known to
break when that happens.

Floors that exist to keep a vulnerable transitive package out of a resolve are
guarded here too.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from lilbee.providers.factory import sdk_library

SDK_DIST = sdk_library().dist
_PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"
_QA_REQUIREMENTS = Path(__file__).parents[1] / "tools" / "qa" / "requirements.txt"


def _base_requirement(name: str) -> Requirement:
    data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    reqs = (Requirement(r) for r in data["project"]["dependencies"])
    return next(r for r in reqs if r.name == name)


def _extra_requirement(extra: str, name: str) -> Requirement:
    data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    reqs = (Requirement(r) for r in data["project"]["optional-dependencies"][extra])
    return next(r for r in reqs if r.name == name)


def _qa_requirement(name: str) -> Requirement:
    lines = _QA_REQUIREMENTS.read_text(encoding="utf-8").splitlines()
    reqs = (Requirement(line) for line in lines if line.strip() and not line.startswith("#"))
    return next(r for r in reqs if r.name == name)


def test_providers_extra_stops_before_the_next_major() -> None:
    req = _extra_requirement("providers", SDK_DIST)
    assert not req.specifier.contains("4.0.0rc1", prereleases=True)
    assert not req.specifier.contains("4.0.0")


def test_providers_extra_admits_locked_stable() -> None:
    req = _extra_requirement("providers", SDK_DIST)
    assert req.specifier.contains("2.5.0")
    assert req.specifier.contains("3.0.7")
    assert not req.specifier.contains("2.4.1")


def test_mcp_rejects_the_line_without_the_mcpserver_module() -> None:
    # The tool server subclasses mcp.server.mcpserver.MCPServer and configures
    # streamable-http on the app factory. 1.x has neither (it shipped
    # mcp.server.fastmcp.FastMCP and a settings object), so it cannot run this.
    req = _base_requirement("mcp")
    for version in ("1.26.0", "1.28.1"):
        assert not req.specifier.contains(version), version


def test_mcp_admits_the_current_major_and_stops_below_the_next() -> None:
    # 2.2.0 bounds StreamableHTTP sessions (CVE-2026-59951). <3 also keeps the
    # next major's prereleases off the beta channel, which resolves with
    # --prerelease=allow.
    req = _base_requirement("mcp")
    assert not req.specifier.contains("2.1.0")
    assert req.specifier.contains("2.2.0")
    assert req.specifier.contains("2.3.0")
    assert not req.specifier.contains("3.0.0b1", prereleases=True)


def test_typer_floor_is_the_first_release_that_installs_and_runs_with_lilbee() -> None:
    # Resolved together with lilbee's other dependencies: huggingface-hub needs
    # click>=8.4.2, and Typer 0.15.4 and older cap click below 8.2, so they do not
    # install. 0.15.3 installs but `lilbee --help` fails (Parameter.make_metavar).
    # 0.12.x fails to build the options (Path | None). 0.16.0 installs, but
    # `lilbee preset add` with a missing argument crashes instead of a usage error.
    # 0.17.5 caps click below 8.3. The CLI tests stand in for a terminal through
    # typer.testing._NamedTextIOWrapper, which Typer has from 0.26.3; 0.26.2 and
    # older fail them.
    req = _base_requirement("typer")
    refused = ("0.12.0", "0.12.5", "0.13.0", "0.15.3", "0.15.4", "0.16.0", "0.17.5", "0.26.2")
    for version in refused:
        assert not req.specifier.contains(version), version
    assert req.specifier.contains("0.26.3")


@pytest.mark.parametrize(
    ("name", "below", "floor"),
    [
        # A finished server app stays alive on 2.24.0 (litestar-org/litestar#4876).
        ("litestar", "2.24.0", "2.25.0"),
        # 0.49.0 returns from a failed lifespan startup instead of exiting.
        ("uvicorn", "0.49.0", "0.50.0"),
        # 2.11.3 imports markupsafe.soft_unicode, which current markupsafe lacks.
        ("jinja2", "2.11.3", "3.0.0"),
        # 5.9.8 has no Process.net_connections().
        ("psutil", "5.9.8", "6.0.0"),
        # 4.15.0 loses a cancel in the turn a connection opens (agronholm/anyio#1214).
        ("anyio", "4.15.0", "4.16.0"),
    ],
)
def test_the_floor_is_the_first_release_the_minimum_versions_job_passes_on(
    name: str, below: str, floor: str
) -> None:
    req = _base_requirement(name)
    assert not req.specifier.contains(below)
    assert req.specifier.contains(floor)


def test_tree_sitter_pack_leaves_out_the_release_that_returns_a_dict() -> None:
    # process() of 1.16.1 returns a dict, so every code file fails.
    req = _base_requirement("tree-sitter-language-pack")
    assert not req.specifier.contains("1.16.1")
    for version in ("1.8.1", "1.16.2", "2.2.0"):
        assert req.specifier.contains(version), version


def test_pyarrow_floor_leaves_out_the_releases_of_the_advisory() -> None:
    # 26.0.1 fixes GHSA-9v8h-qqgm-4m35.
    req = _base_requirement("pyarrow")
    for version in ("25.0.0", "25.0.1", "26.0.0"):
        assert not req.specifier.contains(version), version
    assert req.specifier.contains("26.0.1")


def test_qa_matrix_excludes_vulnerable_anyio() -> None:
    # 4.14.2 fixes GHSA-82r6-8w77-94w6 and GHSA-5p39-cfhj-2xmp.
    req = _qa_requirement("anyio")
    assert not req.specifier.contains("4.9.0")
    assert req.specifier.contains("4.14.2")
