#!/usr/bin/env python3
"""Regenerate ``lilbee/_generated/engine_archs.py`` from the pinned engine.

The set of architectures lilbee will pull has to be the set the bundled engine can
actually load, so it is read from the engine's own arch table rather than from a
third-party package that happens to enumerate GGUF architecture names.

``engine-versions.env`` pins the engine as a repo plus ref
(``ENGINE_LLAMA_CPP_REPO`` / ``ENGINE_LLAMA_CPP_REF``), the same coordinates
``build_llama_server.sh`` clones and compiles llama-server from. This resolves that
ref's commit over the GitHub API, so the architectures below are the ones the shipped
binary was actually built with, then reads them from that commit's
``src/llama-arch.cpp``, which maps every ``LLM_ARCH_*`` to the
``general.architecture`` string a GGUF carries. Nothing here is imported at runtime,
and CI needs no llama.cpp checkout.

Run after bumping ``ENGINE_LLAMA_CPP_REF`` (``make engine-archs``); the check in
``tests/test_engine_archs.py`` fails when the generated file is left behind.
"""

from __future__ import annotations

import argparse
import base64
import re
import sys
from pathlib import Path

import httpx
from jinja2 import Template

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ENGINE_ENV = _REPO_ROOT / "engine-versions.env"
_OUT = _REPO_ROOT / "src" / "lilbee" / "_generated" / "engine_archs.py"
_README = _REPO_ROOT / "README.md"
_README_START = "<!-- supported-archs:start -->"
_README_END = "<!-- supported-archs:end -->"
_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
_TEMPLATE = "engine_archs.py.jinja"

_ARCH_TABLE_PATH = "src/llama-arch.cpp"

# { LLM_ARCH_LLAMA, "llama" } entries of llama.cpp's LLM_ARCH_NAMES table.
_ARCH_ENTRY_RE = re.compile(r'\{\s*LLM_ARCH_[A-Z0-9_]+\s*,\s*"([^"]+)"\s*\}')

# LLM_ARCH_UNKNOWN's name. A sentinel for "not recognised", never a loadable model.
_UNKNOWN_ARCH = "(unknown)"

def _get_json(url: str) -> dict:
    resp = httpx.get(
        url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "lilbee"},
        follow_redirects=True,
        timeout=30.0,
    )
    resp.raise_for_status()
    return dict(resp.json())


def engine_pin(env_path: Path) -> tuple[str, str]:
    """``(repo, ref)`` of the pinned llama.cpp source from engine-versions.env.

    The repo is returned as the GitHub API's ``owner/name`` slug, stripped from
    the clone URL the build script uses.
    """
    values: dict[str, str] = {}
    for line in env_path.read_text().splitlines():
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    try:
        repo_url, ref = values["ENGINE_LLAMA_CPP_REPO"], values["ENGINE_LLAMA_CPP_REF"]
    except KeyError as missing:
        raise SystemExit(f"{missing.args[0]} not found in {env_path}") from None
    return repo_url.removeprefix("https://github.com/").removesuffix(".git"), ref


def pinned_commit(repo: str, ref: str) -> str:
    """The commit *ref* resolves to in *repo*, through any annotated tag."""
    commit = _get_json(f"https://api.github.com/repos/{repo}/commits/{ref}")
    return str(commit["sha"])


def arch_names(repo: str, commit: str) -> frozenset[str]:
    """Every ``general.architecture`` string llama.cpp maps to an arch at *commit*."""
    url = f"https://api.github.com/repos/{repo}/contents/{_ARCH_TABLE_PATH}?ref={commit}"
    source = base64.b64decode(_get_json(url)["content"]).decode("utf-8", "replace")
    names = set(_ARCH_ENTRY_RE.findall(source))
    if not names:
        raise SystemExit(f"no LLM_ARCH entries parsed from {_ARCH_TABLE_PATH} at {commit}")
    return frozenset(names - {_UNKNOWN_ARCH})


def render_readme_block(archs: frozenset[str]) -> str:
    """The README's generated supported-architectures block, markers included.

    A four-column table of the sorted names."""
    names_list = sorted(archs)
    cols = 4
    rows = []
    for i in range(0, len(names_list), cols):
        cells = [f"`{a}`" for a in names_list[i : i + cols]]
        cells += [""] * (cols - len(cells))
        rows.append("| " + " | ".join(cells) + " |")
    header = "|" + " |" * cols + "\n" + "|" + "---|" * cols
    names = header + "\n" + "\n".join(rows)
    return (
        f"{_README_START}\n"
        "lilbee runs GGUF models on llama.cpp, its default engine, so it runs what "
        "llama.cpp runs: any GGUF model built on one of the architectures below. "
        "The list comes from the bundled engine itself and grows with every engine update.\n"
        "\n"
        "<details>\n"
        f"<summary><b>All {len(archs)} supported model architectures. Click to expand.</b></summary>\n"
        "\n"
        f"{names}\n"
        "\n"
        "</details>\n"
        f"{_README_END}"
    )


def readme_with_block(readme: str, block: str) -> str:
    """*readme* with the generated block replacing whatever sits between the markers."""
    start = readme.index(_README_START)
    end = readme.index(_README_END) + len(_README_END)
    return readme[:start] + block + readme[end:]


def render(ref: str, commit: str, archs: frozenset[str]) -> str:
    """The generated module, laid out as ``ruff format`` leaves it.

    A Python module rather than a data file on purpose: lilbee's standalone builds
    register package data one ``--include-data-files`` line at a time, so a JSON or
    TOML list would have to be added to every packaging path and would fail at
    runtime in whichever one got missed. A module needs no registration anywhere.
    """
    template = Template(
        (_TEMPLATE_DIR / _TEMPLATE).read_text(),
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    return template.render(ref=ref, commit=commit, archs=sorted(archs))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero if the generated file is out of date, writing nothing",
    )
    args = ap.parse_args()

    repo, ref = engine_pin(_ENGINE_ENV)
    commit = pinned_commit(repo, ref)
    archs = arch_names(repo, commit)
    rendered = render(ref, commit, archs)

    readme_new = readme_with_block(_README.read_text(), render_readme_block(archs))

    if args.check:
        current = _OUT.read_text() if _OUT.exists() else ""
        if current != rendered or _README.read_text() != readme_new:
            print(f"{_OUT} or the README arch block is out of date; run: make engine-archs", file=sys.stderr)
            return 1
        print(f"{_OUT} and the README arch block are up to date ({len(archs)} architectures)")
        return 0

    _OUT.write_text(rendered)
    _README.write_text(readme_new)
    print(f"wrote {_OUT} and the README arch block: {len(archs)} architectures from llama.cpp {commit[:12]} ({ref})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
