#!/usr/bin/env python3
"""Copy the licence texts of a frozen Python tree and name its terms.

Usage: collect_python_licences.py [--mpl <mpl>] [--allow-gnu-text <names>] [--index <index>]
                                  [--without <list>] <site-packages> <out> <terms> [<supplied>]
       collect_python_licences.py --interpreter <metadata> <tree> <out> <terms>

Each ``*.dist-info`` of <site-packages> is read. Its licence files (the ``licenses`` folder and the
licence, copying and notice files at the top of the dist-info) are copied to <out>/<package>/. A
package whose wheel ships no licence file takes the file that <supplied> names for it: one line per
package, ``<name>-<version> <path>``, with the path relative to the folder of <supplied>. A line
``<name>-<version> <path> replaces <file>`` writes the supplied text over <file> of the dist-info,
in the tree as well as in the copy, for a wheel whose own file covers libraries it does not hold. The
SPDX terms of every package are written to <terms>, one for each line. A package whose metadata
declares no licence takes the terms from the titles of its licence files, when every file opens with
a title that the script knows. The script stops when a
package names a GPL-family licence, names no licence that it can read, ships no licence file, or
holds a GNU licence heading. A licence file also stops it when its text anywhere holds the GNU
licence title that the engine store refuses, so a tree the store would refuse never becomes a
wheel. It also stops when the bundled interpreter licence, ``LICENSE.txt`` in
the parent of <site-packages>, is missing or is not the PSF licence. The term ``PSF-2.0`` joins the
terms for the interpreter. The script does not judge permissive against weak copyleft terms such as
MPL-2.0: the terms file states them, and the store reads the wheel metadata.

With ``--mpl <mpl>`` the script also writes the ``<name>-<version>`` of each package whose terms hold
MPL-2.0 to <mpl>, one for each line, for mpl_pypi_notice.py. The file is empty when no package does.

With ``--allow-gnu-text <names>`` a licence file of a package that <names> lists may hold a GNU
licence text: the file of a wheel that bundles libraries under a linking exception. A line of <names>
holds one package name, or one file as ``<distribution> <path in the dist-info> <sha256>``, and ``#``
starts a comment. A listed file stops the script when its sha256 changes. The hash is of the file with
LF line ends. The option does not touch the copyleft test of the declared licence, so a package that
names a GPL-family licence still stops the script.

With ``--without <list>`` the script neither reads nor copies the licence texts under
``licenses/<package>/`` of a distribution. <list> holds one ``<distribution> <package>`` for each
line: the packages that the build leaves out of the executable.

With ``--index <index>`` the script writes the ``<name>-<version>`` of each package that it collected
to <index>, one for each line, under a heading line.

The ``--interpreter`` mode reads the licences of the libraries that the bundled interpreter holds.
<metadata> is the ``python`` folder of the python-build-standalone ``full`` archive of the
interpreter: its ``PYTHON.json`` and its ``licenses`` folder. <tree> is the bundled interpreter that
the wheel copies. The script stops when the version in ``PYTHON.json`` is not the version of the tree
(``include/python3.N/patchlevel.h``, or ``include/patchlevel.h`` on Windows), when a library that
the interpreter links in has no licence text, or when a text is missing, is empty or is a GNU
licence. A library that the metadata marks as public domain needs no term. It copies each text, and
the licence of the interpreter itself, to <out> and adds the terms of the libraries to <terms>,
which must exist.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

COPYLEFT = re.compile(r"\b[AL]?GPL|GNU (Affero |Lesser |Library )?General Public", re.IGNORECASE)
GNU_HEADING = re.compile(r"GNU (AFFERO |LESSER |LIBRARY )?GENERAL PUBLIC LICENSE")
# The title test of the engine store (engine_store._COPYLEFT_TITLE), on the text with its spacing
# collapsed and its case folded.
STORE_TITLE = re.compile(r"gnu (?:(?:affero|lesser|library) )?general public license version")
PSF_TITLE = re.compile(r"PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2")
LICENCE_FILE = re.compile(r"(licen[cs]e|copying|notice)", re.IGNORECASE)
SHORT_FIELD = 200
HEADING_BYTES = 2000
INTERPRETER = "LICENSE.txt"
METADATA_FILE = "PYTHON.json"
PY_VERSION = re.compile(r'^#define\s+PY_VERSION\s+"([^"]+)"', re.MULTILINE)
MPL_TERM = "MPL-2.0"
JOINER = re.compile(r"\s+(?:AND|OR)\s+")
# Names that packages write in place of an SPDX identifier, in lower case.
NAMES = {
    "mit license": "MIT",
    "apache software license": "Apache-2.0",
    "apache 2.0 license": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache license, version 2.0": "Apache-2.0",
    "3-clause bsd license": "BSD-3-Clause",
    "2-clause bsd license": "BSD-2-Clause",
    "isc license": "ISC",
    "isc license (iscl)": "ISC",
    "mozilla public license 2.0 (mpl 2.0)": "MPL-2.0",
}
BSD_CLASSIFIER = "bsd license"
# The title that opens a licence text, read for a package whose metadata declares no licence.
TITLES = {"Apache-2.0": re.compile(r"\s*Apache License\s+Version 2\.0\b")}


def _fields(metadata: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for line in metadata.split("\n\n", 1)[0].splitlines():
        field, _, value = line.partition(": ")
        found.setdefault(field, []).append(value.strip())
    return found


def _bsd_term(texts: list[str]) -> str:
    """BSD-3-Clause when a licence text holds the clause that bars the use of the author's name."""
    return "BSD-3-Clause" if any("neither the name" in t.lower() for t in texts) else "BSD-2-Clause"


def _title_terms(texts: list[str]) -> list[str]:
    """The SPDX terms of the licence titles; empty when a text opens with no known title."""
    found = [next((term for term, title in TITLES.items() if title.match(t)), "") for t in texts]
    return sorted(set(found)) if all(found) else []


def _terms(fields: dict[str, list[str]], texts: list[str]) -> list[str]:
    """The SPDX terms of a package; empty when none can be read. A declared licence wins."""
    if expression := next(iter(fields.get("License-Expression", [])), ""):
        return [t.strip("() ") for t in JOINER.split(expression) if t.strip("() ")]
    short = next(iter(fields.get("License", [])), "")
    if short and len(short) <= SHORT_FIELD:
        if short.lower() in NAMES:
            return [NAMES[short.lower()]]
        if re.fullmatch(r"[A-Za-z0-9.+-]+( (AND|OR) [A-Za-z0-9.+-]+)*", short):
            return JOINER.split(short)
    classifiers = [c for c in fields.get("Classifier", []) if c.startswith("License ::")]
    if not short and not classifiers:
        return _title_terms(texts)
    found = []
    for classifier in classifiers:
        name = classifier.rsplit("::", 1)[-1].strip().lower()
        found.append(_bsd_term(texts) if name == BSD_CLASSIFIER else NAMES.get(name, ""))
    return [t for t in found if t]


def _licence_files(dist: Path, left_out: frozenset[str]) -> list[Path]:
    top = [p for p in dist.iterdir() if p.is_file() and LICENCE_FILE.search(p.name)]
    licences = dist / "licenses"
    folder = [
        p
        for p in licences.rglob("*")
        if p.is_file() and p.relative_to(licences).parts[0] not in left_out
    ]
    return sorted(top + folder)


def _supplied(path: Path | None) -> dict[str, tuple[Path, str | None]]:
    """The licence file that <supplied> names for each package, and the file it replaces, if any."""
    if path is None:
        return {}
    found: dict[str, tuple[Path, str | None]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        match line.split():
            case [package, text]:
                found[package] = (path.parent / text, None)
            case [package, text, "replaces", replaced]:
                found[package] = (path.parent / text, replaced)
            case _:
                raise SystemExit(f"collect_python_licences: cannot read the supplied line {line!r}")
    return found


def _store_refuses(path: Path) -> bool:
    """True when the text of *path* holds the GNU licence title anywhere, as the store reads it."""
    text = path.read_bytes().decode("utf-8", errors="replace")
    return STORE_TITLE.search(" ".join(text.split()).casefold()) is not None


def _target(dist: Path, out: Path, name: str, path: Path) -> Path:
    if path.is_relative_to(dist / "licenses"):
        return out / name / path.relative_to(dist / "licenses")
    if path.is_relative_to(dist):
        return out / name / path.relative_to(dist)
    return out / name / path.name


def _normal(name: str) -> str:
    """A package name in the form of PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _listed(path: Path | None) -> list[str]:
    """The lines of <path> without comments and blank lines."""
    if path is None:
        return []
    lines = (
        line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()
    )
    return [line for line in lines if line]


def _allowed(path: Path | None) -> tuple[frozenset[str], dict[str, dict[str, str]]]:
    """The package names that <path> lists, and the sha256 of each file it lists, by distribution."""
    names: set[str] = set()
    files: dict[str, dict[str, str]] = {}
    for line in _listed(path):
        match line.split():
            case [package]:
                names.add(_normal(package))
            case [package, inner, digest]:
                files.setdefault(_normal(package), {})[inner] = digest
            case _:
                raise SystemExit(f"collect_python_licences: cannot read the allowed line {line!r}")
    return frozenset(names), files


def _digest(path: Path) -> str:
    """The sha256 of <path> with LF line ends."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _gnu_problem(
    dist: Path, path: Path, head: str, whole_package: bool, pins: dict[str, str]
) -> str | None:
    """Why the GNU text rule stops <path>; None when it does not."""
    shown = path.relative_to(dist).as_posix() if path.is_relative_to(dist) else path.name
    if shown in pins:
        if _digest(path) == pins[shown]:
            return None
        return f"{shown} changed since it was read, read it before you change its sha256"
    if whole_package or not (GNU_HEADING.search(head) or _store_refuses(path)):
        return None
    return f"{shown} holds a GNU licence text"


def _left_out(path: Path | None) -> dict[str, frozenset[str]]:
    """The packages that <path> lists for each distribution name."""
    found: dict[str, set[str]] = {}
    for line in _listed(path):
        distribution, package = line.split()
        found.setdefault(_normal(distribution), set()).add(package)
    return {name: frozenset(packages) for name, packages in found.items()}


def _problems(
    dist: Path,
    out: Path,
    collected: list[str],
    terms: set[str],
    mpl: set[str],
    supplied: dict[str, tuple[Path, str | None]],
    allowed_gnu: frozenset[str],
    left_out: dict[str, frozenset[str]],
    pinned: dict[str, dict[str, str]],
) -> list[str]:
    name = dist.name.removesuffix(".dist-info")
    metadata = dist / "METADATA"
    fields = (
        _fields(metadata.read_text(encoding="utf-8", errors="replace"))
        if metadata.is_file()
        else {}
    )
    package = _normal(name.rsplit("-", 1)[0])
    files = _licence_files(dist, left_out.get(package, frozenset()))
    extra, replaced = supplied.pop(name, (None, None))
    copies = {path: _target(dist, out, name, path) for path in files}
    if extra is not None:
        if not extra.is_file():
            return [f"{name}: the supplied licence file {extra} does not exist"]
        if replaced is None and files:
            return [f"{name}: ships its own licence file, so the supplied one is not needed"]
        if replaced is not None:
            if dist / replaced not in copies:
                return [f"{name}: {replaced} is not a licence file of its dist-info"]
            copies[extra] = copies.pop(dist / replaced)
        else:
            copies[extra] = _target(dist, out, name, extra)
        files = sorted(copies)
    texts = [p.read_bytes()[:HEADING_BYTES].decode("utf-8", errors="replace") for p in files]
    found = _terms(fields, texts)
    problems = []
    declared = [
        v for k in ("License-Expression", "License", "Classifier") for v in fields.get(k, [])
    ]
    problems += [
        f"{name}: {v} is copyleft" for v in declared if COPYLEFT.search(v) and len(v) <= SHORT_FIELD
    ]
    if not found:
        problems.append(f"{name}: names no licence that this script reads")
    if not files:
        problems.append(f"{name}: ships no licence file")
    whole_package, pins = package in allowed_gnu, pinned.get(package, {})
    problems += [
        f"{name}: {problem}"
        for path, text in zip(files, texts, strict=True)
        if (problem := _gnu_problem(dist, path, text, whole_package, pins))
    ]
    if not problems:
        collected.append(name)
        terms.update(found)
        if MPL_TERM in found:
            mpl.add(name)
        if extra is not None and replaced is not None:
            shutil.copyfile(extra, dist / replaced)
        for path in files:
            target = copies[path]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    return problems


def _interpreter_problems(site: Path) -> list[str]:
    path = site.parent / INTERPRETER
    if not path.is_file():
        return [f"the interpreter ships no {INTERPRETER} beside {site.name}"]
    text = path.read_text(encoding="utf-8", errors="replace")
    if GNU_HEADING.search(text):
        return [f"interpreter: {INTERPRETER} holds a GNU licence text"]
    if not PSF_TITLE.search(text.upper()):
        return [f"interpreter: {INTERPRETER} is not the PSF licence"]
    return []


def collect(
    site: Path,
    out: Path,
    supplied: Path | None = None,
    allowed_gnu: frozenset[str] = frozenset(),
    left_out: dict[str, frozenset[str]] | None = None,
    pinned: dict[str, dict[str, str]] | None = None,
) -> tuple[set[str], set[str], list[str], list[str]]:
    """The terms, MPL-2.0 packages and collected packages of the tree, and the problems found.

    The copies are written only for clean packages.
    """
    dists = sorted(site.glob("*.dist-info"))
    if not dists:
        return set(), set(), [], [f"{site} holds no package"]
    terms: set[str] = set()
    mpl: set[str] = set()
    collected: list[str] = []
    named = _supplied(supplied)
    problems = [
        p
        for dist in dists
        for p in _problems(
            dist, out, collected, terms, mpl, named, allowed_gnu, left_out or {}, pinned or {}
        )
    ]
    problems += [
        f"{package}: a licence file is supplied for a package the tree does not hold"
        for package in named
    ]
    interpreter = _interpreter_problems(site)
    if not interpreter:
        terms.add("PSF-2.0")
    return terms, mpl, collected, problems + interpreter


def _tree_version(tree: Path) -> str | None:
    """The PY_VERSION of the interpreter tree, or None when its header is missing."""
    headers = [*sorted(tree.glob("include/python3.*/patchlevel.h")), tree / "include/patchlevel.h"]
    for header in (h for h in headers if h.is_file()):
        if found := PY_VERSION.search(header.read_text(encoding="utf-8", errors="replace")):
            return found.group(1)
    return None


def _bundled(variant: dict) -> list[str]:
    """The names of the libraries that an extension links from outside the system."""
    return [
        link["name"]
        for link in variant.get("links", [])
        if "path_static" in link or "path_dynamic" in link
    ]


def interpreter_licences(metadata: Path, tree: Path, out: Path) -> tuple[set[str], list[str]]:
    """The terms of the libraries in the interpreter tree and the problems found.

    The licence texts are copied to *out* only when nothing is wrong.
    """
    path = metadata / METADATA_FILE
    if not path.is_file():
        return set(), [f"{metadata} holds no {METADATA_FILE}"]
    info = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    version = _tree_version(tree)
    if version != info.get("python_version"):
        problems.append(
            f"the tree is Python {version} and the metadata is for {info.get('python_version')}"
        )
    terms: set[str] = set()
    texts: dict[str, Path] = {}

    def take(owner: str, name: str) -> None:
        text = metadata / name
        if not text.is_file() or not text.read_bytes().strip():
            problems.append(f"{owner}: the licence text {name} is missing or empty")
        elif GNU_HEADING.search(
            text.read_text(encoding="utf-8", errors="replace")
        ) or _store_refuses(text):
            problems.append(f"{owner}: {text.name} holds a GNU licence text")
        else:
            texts[text.name] = text

    take("the interpreter", info["license_path"])
    for module, variants in sorted(info["build_info"]["extensions"].items()):
        for variant in variants:
            names = variant.get("license_paths", [])
            if not names and (bundled := _bundled(variant)):
                problems.append(f"{module}: links {', '.join(bundled)} and names no licence text")
            for name in names:
                take(module, name)
            if names and not variant.get("licenses") and not variant.get("license_public_domain"):
                problems.append(f"{module}: names a licence text and no licence")
            terms.update(variant.get("licenses", []))
    if not problems:
        out.mkdir(parents=True, exist_ok=True)
        for name, text in texts.items():
            shutil.copy2(text, out / name)
    return terms, problems


OPTIONS = ("--mpl", "--allow-gnu-text", "--index", "--without")


def _take_options(argv: list[str]) -> tuple[dict[str, Path], list[str]]:
    """The values of the leading options, and the other arguments."""
    found: dict[str, Path] = {}
    while len(argv) >= 2 and argv[0] in OPTIONS:
        found[argv[0]] = Path(argv[1])
        argv = argv[2:]
    return found, argv


def _stop(problems: list[str]) -> None:
    for problem in problems:
        print(f"collect_python_licences: {problem}", file=sys.stderr)
    if problems:
        raise SystemExit(1)


def main(argv: list[str]) -> None:
    if argv[:1] == ["--interpreter"]:
        if len(argv) != 5:
            raise SystemExit(__doc__)
        metadata, tree, out, terms_file = map(Path, argv[1:])
        names, found = interpreter_licences(metadata, tree, out)
        _stop(found)
        names |= set(terms_file.read_text(encoding="utf-8").split())
        terms_text = "".join(f"{t}\n" for t in sorted(names))
        terms_file.write_text(terms_text, encoding="utf-8", newline="\n")
        print(f"interpreter libraries, terms: {' '.join(sorted(names))}")
        return
    options, argv = _take_options(argv)
    if len(argv) not in (3, 4):
        raise SystemExit(__doc__)
    site = Path(argv[0])
    allowed, pinned = _allowed(options.get("--allow-gnu-text"))
    names, mpl, collected, found = collect(
        site,
        Path(argv[1]),
        Path(argv[3]) if len(argv) == 4 else None,
        allowed,
        _left_out(options.get("--without")),
        pinned,
    )
    _stop(found)
    terms_text = "".join(f"{t}\n" for t in sorted(names))
    Path(argv[2]).write_text(terms_text, encoding="utf-8", newline="\n")
    if (mpl_file := options.get("--mpl")) is not None:
        mpl_file.write_text("".join(f"{p}\n" for p in sorted(mpl)), encoding="utf-8", newline="\n")
    if (index_file := options.get("--index")) is not None:
        heading = (
            "Third-party notices of the build environment of this executable, one folder each."
            " The executable holds some of these distributions, not all:\n"
        )
        index_file.write_text(
            heading + "".join(f"{p}\n" for p in sorted(collected)), encoding="utf-8", newline="\n"
        )
    print(f"{len(list(site.glob('*.dist-info')))} packages, terms: {' '.join(sorted(names))}")


if __name__ == "__main__":
    main(sys.argv[1:])
