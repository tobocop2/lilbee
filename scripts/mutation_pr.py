#!/usr/bin/env python3
"""Run mutmut on the functions that a change touches and print the mutation log.

usage: python scripts/mutation_pr.py BASE            (make mutation-pr MUTATION_BASE=origin/main)
       python scripts/mutation_pr.py --targets BASE

BASE is the branch or commit that the change targets. The run mutates each function under src/lilbee
that the diff from the merge base to the working tree changes, and judges the mutants with the tests
that name the changed modules. A new file that git does not track yet counts as all added. mutmut
does the mutating and the judging. This script picks the functions, writes the mutmut settings,
runs `mutmut run` and `mutmut results`, settles each timeout, and prints the log.

Only the mutants that sit on a changed line count. A function that the change only shortens counts
all its mutants. A mutant that times out runs once more under plain pytest: a failing test kills it
and a pass leaves it alive. The log has one result line, two lines for each surviving mutant, and an
end line:

    mutation-pr: applied=N killed=K lived=L timed_out=0
    finding: <file>:<line>: a mutant lived: <old text> => <new text>
    mutation-pr: lived <file>:<line> <mutant name>
    mutation-pr: end count=N printed=P

A changed line that no mutated function holds prints `mutation-pr: unmapped <file>:<first>-<last>
<kind> <name>` before the result line. A change with nothing to mutate prints `not applicable` or
`no candidate` in place of the counts line. The end line is the last line of a complete log. A run
that stops early prints no end line and exits non-zero. A surviving mutant, or a mutant that no run
judged, also exits non-zero. At most 50 surviving mutants are printed.

`--targets` prints the mutmut name globs on stdout, one for each line. It prints `targets=N
changed_hunks=H unmapped=U` and then each unmapped run of lines on stderr.
"""

from __future__ import annotations

import ast
import difflib
import fnmatch
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple

SOURCE = "src/lilbee"
MAX_PRINTED = 50
# The bar that mutmut puts between the class and the method in a mutant name.
BAR = "ǁ"
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
# mutmut mutates a method with no decorator and one bare staticmethod or classmethod.
PLAIN_WRAPPERS = ("staticmethod", "classmethod")
# A mutated method sits in a class at the top level, never in a class inside a class.
MAX_CLASS_DEPTH = 1
# The seconds that one plain pytest run of a timed-out mutant may take.
RERUN_SECONDS = 900
# The words of the mutmut output that tell the stats run from the mutant runs.
STATS_PHASE = "Running stats"
MUTANT_PHASE = "mutations/second"
# Tests that fail on the plain mutants tree, because they read the product source or the tree.
DESELECT = (
    "tests/test_settings_reference.py::TestReferenceIsCurrent"
    "::test_committed_file_matches_the_generator",
    "tests/test_settings_reference.py::TestGeneratedFileIsMachineIndependent",
    "tests/test_settings_reference.py::TestEnvironmentOnlyVariables",
    "tests/test_placement_properties.py",
    "tests/test_config_startup_gap.py"
    "::test_the_default_path_takes_a_write_made_before_the_product_started",
)
USAGE_ARGS = 2
TARGETS_ARGS = 3


class Status(StrEnum):
    """The status that `mutmut results` gives a mutant that a run judged."""

    KILLED = "killed"
    SEGFAULT = "segfault"
    TYPE_CHECK = "caught by type check"
    TIMEOUT = "timeout"
    SURVIVED = "survived"
    NO_TESTS = "no tests"
    SUSPICIOUS = "suspicious"


LIVED_STATUSES = frozenset({Status.SURVIVED, Status.NO_TESTS, Status.SUSPICIOUS})


class Kind(StrEnum):
    """Why a changed line has no mutant."""

    MODULE_LEVEL = "module-level"
    DECORATED = "decorated"
    PROPERTY = "property"
    NESTED_CLASS = "nested-class"
    DELETED_FUNCTION = "deleted-function"
    DELETED_FILE = "deleted-file"


class ToolError(Exception):
    """A failure of the run itself. It prints no end line."""


class Span(NamedTuple):
    """A function or class method: its lines, its mutant name part and why mutmut skips it."""

    first: int
    last: int
    def_line: int
    name: str
    qual: str
    kind: Kind | None


class Hunk(NamedTuple):
    """One hunk of a `git diff -U0`: the old and the new side."""

    path: str
    deleted: bool
    old_start: int
    old_count: int
    new_start: int
    new_count: int


class Mapping(NamedTuple):
    """What a change selects: the globs, the lines to score, and the lines no mutant covers."""

    paths: list[str]
    hunks: int
    globs: list[str]
    lines: dict[str, set[int]]
    unmapped: list[str]


class Change(NamedTuple):
    """The lines that one mutant changes, as mutmut generated them."""

    path: str
    first: int
    last: int
    old: str
    new: str


class Picks:
    """The functions, scored lines and unmapped lines of one file."""

    def __init__(self, module: str) -> None:
        self.module = module
        self.globs: list[str] = []
        self.lines: set[int] = set()
        self.marks: list[tuple[int, Kind, str]] = []

    def select(self, span: Span, whole: bool) -> None:
        glob = f"{self.module}.{span.name}__mutmut_*"
        if glob not in self.globs:
            self.globs.append(glob)
        if whole:
            self.lines.update(range(span.first, span.last + 1))


def say(text: str) -> None:
    print(f"mutation-pr: {text}", flush=True)


def git(*args: str) -> str:
    done = subprocess.run(  # noqa: S603
        ["git", *args],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise ToolError(f"git {' '.join(args[:2])} failed: {done.stderr.strip()}")
    return done.stdout


def module_of(path: str) -> str:
    module = path[len("src/") : -len(".py")].replace("/", ".")
    return module.removesuffix(".__init__")


def skip_kind(node: ast.FunctionDef | ast.AsyncFunctionDef, depth: int) -> Kind | None:
    """Why mutmut skips a function, or None when it mutates it."""
    decorators = node.decorator_list
    if decorators and not (
        len(decorators) == 1
        and isinstance(decorators[0], ast.Name)
        and decorators[0].id in PLAIN_WRAPPERS
    ):
        named = {d.id for d in decorators if isinstance(d, ast.Name)}
        return Kind.PROPERTY if "property" in named else Kind.DECORATED
    return Kind.NESTED_CLASS if depth > MAX_CLASS_DEPTH else None


def spans(tree: ast.Module) -> list[Span]:
    """Each top-level function and each class method of a module."""
    found: list[Span] = []

    def function(node: ast.FunctionDef | ast.AsyncFunctionDef, classes: list[str]) -> None:
        name = f"x{BAR}{BAR.join(classes)}{BAR}{node.name}" if classes else f"x_{node.name}"
        first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        qual = ".".join([*classes, node.name])
        kind = skip_kind(node, len(classes))
        found.append(Span(first, node.end_lineno or node.lineno, node.lineno, name, qual, kind))

    def walk(body: list[ast.stmt], classes: list[str]) -> None:
        for child in body:
            if isinstance(child, ast.ClassDef):
                walk(child.body, [*classes, child.name])
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                function(child, classes)

    walk(tree.body, [])
    return found


def holder(table: list[Span], line: int) -> Span | None:
    return next((s for s in table if s.first <= line <= s.last), None)


def hunk_count(text: str | None) -> int:
    """The line count of a hunk side: a header with no count means one line."""
    return 1 if text is None else int(text)


def diff_hunks(merge_base: str) -> list[Hunk]:
    """Each hunk of the .py files under src/lilbee that differ from the merge base."""
    diff = git("diff", "-U0", "--no-color", "--no-renames", merge_base, "--", SOURCE)
    found: list[Hunk] = []
    old = path = ""
    deleted = False
    for row in diff.splitlines():
        if row.startswith("--- "):
            old = row[6:] if row.startswith("--- a/") else ""
        elif row.startswith("+++ "):
            deleted = not row.startswith("+++ b/")
            path = old if deleted else row[6:]
        elif (match := HUNK.match(row)) and path.endswith(".py"):
            start, count, new_start, new_count = match.groups()
            found.append(
                Hunk(
                    path,
                    deleted,
                    int(start),
                    hunk_count(count),
                    int(new_start),
                    hunk_count(new_count),
                )
            )
    return found


def untracked_hunks() -> list[Hunk]:
    """One hunk for each untracked .py file under src/lilbee: all its lines are new."""
    listing = git("ls-files", "--others", "--exclude-standard", "-z", "--", SOURCE)
    found: list[Hunk] = []
    for path in sorted(p for p in listing.split("\0") if p.endswith(".py")):
        count = len(Path(path).read_text(encoding="utf-8").splitlines())
        if count:
            found.append(Hunk(path, False, 0, 0, 1, count))
    return found


def runs(marks: list[tuple[int, Kind, str]]) -> list[tuple[int, int, Kind, str]]:
    """Group the marked lines into runs of consecutive lines with the same kind and name."""
    out: list[tuple[int, int, Kind, str]] = []
    for line, kind, name in sorted(set(marks)):
        if out and out[-1][2:] == (kind, name) and line == out[-1][1] + 1:
            out[-1] = (out[-1][0], line, kind, name)
        else:
            out.append((line, line, kind, name))
    return out


def pick_added(hunk: Hunk, new_spans: list[Span], picks: Picks) -> None:
    """Select the function of each added line, and score the line."""
    for line in range(hunk.new_start, hunk.new_start + hunk.new_count):
        span = holder(new_spans, line)
        if span is None:
            picks.marks.append((line, Kind.MODULE_LEVEL, "-"))
        elif span.kind:
            picks.marks.append((line, span.kind, span.qual))
        else:
            picks.select(span, whole=False)
            picks.lines.add(line)


def pick_removed(hunk: Hunk, new_spans: list[Span], old_spans: list[Span], picks: Picks) -> None:
    """Select the function of each removed line. A pure deletion scores the whole function."""
    for line in range(hunk.old_start, hunk.old_start + hunk.old_count):
        span = holder(old_spans, line)
        if span is None:
            if not hunk.new_count:
                picks.marks.append((line, Kind.MODULE_LEVEL, "-"))
            continue
        now = next((s for s in new_spans if s.qual == span.qual), None)
        if now is None:
            picks.marks.append((line, Kind.DELETED_FUNCTION, span.qual))
        elif now.kind:
            if not any(mark[2] == span.qual for mark in picks.marks):
                picks.marks.append((line, now.kind, span.qual))
        else:
            picks.select(now, whole=not hunk.new_count)


def pick_file(path: str, group: list[Hunk], merge_base: str) -> Picks:
    picks = Picks(module_of(path))
    if group[0].deleted:
        picks.marks += [(h.old_start, Kind.DELETED_FILE, "-") for h in group]
        return picks
    new_spans = spans(ast.parse(Path(path).read_text(encoding="utf-8")))
    old_spans: list[Span] | None = None
    for hunk in group:
        pick_added(hunk, new_spans, picks)
        if hunk.old_count:
            if old_spans is None:
                old_spans = spans(ast.parse(git("show", f"{merge_base}:{path}")))
            pick_removed(hunk, new_spans, old_spans, picks)
    return picks


def map_changes(base: str) -> Mapping:
    """The one mapping from a change to mutmut name globs, scored lines and unmapped lines."""
    merge_base = git("merge-base", base, "HEAD").strip()
    hunks = [*diff_hunks(merge_base), *untracked_hunks()]
    by_path: dict[str, list[Hunk]] = {}
    for hunk in hunks:
        by_path.setdefault(hunk.path, []).append(hunk)
    globs: list[str] = []
    lines: dict[str, set[int]] = {}
    unmapped: list[str] = []
    for path, group in sorted(by_path.items()):
        picks = pick_file(path, group, merge_base)
        globs += picks.globs
        if picks.globs:
            lines[path] = picks.lines
        unmapped += [
            f"{path}:{first}-{last} {kind} {name}" for first, last, kind, name in runs(picks.marks)
        ]
    return Mapping(sorted(by_path), len(hunks), globs, lines, unmapped)


def test_files(paths: list[str]) -> list[str]:
    """The test files that name one of the changed modules."""
    patterns = []
    for path in paths:
        module = module_of(path)
        parent, _, leaf = module.rpartition(".")
        patterns.append(
            re.compile(
                rf"\b{re.escape(module)}\b|from\s+{re.escape(parent)}\s+import\s+[^\n]*\b{re.escape(leaf)}\b"
            )
        )
    hits = []
    for test in sorted(Path("tests").rglob("test_*.py")):
        if "integration" in test.parts:
            continue
        text = test.read_text(encoding="utf-8", errors="replace")
        if any(p.search(text) for p in patterns):
            hits.append(test.as_posix())
    return hits


def tracked_roots() -> list[str]:
    """Every top-level path that git tracks, except the two that mutmut copies by itself."""
    roots: dict[str, bool] = {}
    for path in git("ls-files", "-z").split("\0"):
        head, sep, _ = path.partition("/")
        if head and head not in ("src", "tests"):
            roots[head] = bool(sep) or roots.get(head, False)
    return sorted(name + "/" if is_dir else name for name, is_dir in roots.items())


def write_settings(tests: list[str]) -> None:
    rows = ["[mutmut]", "source_paths=", f"    {SOURCE}/", "also_copy="]
    rows += [f"    {p}" for p in tracked_roots()]
    rows += ["pytest_add_cli_args=", "    -p", "    no:cacheprovider", "    -q"]
    for node in DESELECT:
        rows += ["    --deselect", f"    {node}"]
    rows += ["pytest_add_cli_args_test_selection="]
    rows += [f"    {t}" for t in tests]
    rows += ["mutate_only_covered_lines=false"]
    Path("setup.cfg").write_text("\n".join(rows) + "\n", encoding="utf-8")


def mutmut(*args: str) -> subprocess.CompletedProcess[str]:
    exe = shutil.which("mutmut")
    if exe is None:
        raise ToolError("mutmut is not on the path: run it as `make mutation-pr`")
    done = subprocess.run(  # noqa: S603
        [exe, *args], capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False
    )
    if done.returncode != 0:
        text = (done.stdout + done.stderr).replace("\r", "\n")
        tail = " | ".join(text.strip().splitlines()[-3:])
        if args[0] == "run" and STATS_PHASE in text and MUTANT_PHASE not in text:
            raise ToolError(f"stats run ended with rc {done.returncode}: {tail}")
        raise ToolError(f"mutmut {args[0]} exited with {done.returncode}: {tail}")
    return done


def results(globs: list[str]) -> dict[str, Status]:
    """mutant name -> status, for the mutants that the globs select."""
    found: dict[str, Status] = {}
    unjudged: Counter[str] = Counter()
    for row in mutmut("results", "--all", "true").stdout.splitlines():
        name, sep, text = row.strip().rpartition(": ")
        if sep and any(fnmatch.fnmatchcase(name, g) for g in globs):
            try:
                found[name] = Status(text.strip())
            except ValueError:
                unjudged[text.strip()] += 1
    if unjudged:
        status = min(unjudged)
        raise ToolError(f"{unjudged[status]} selected mutant(s) have the status {status!r}")
    return found


def rerun(name: str, tests: list[str]) -> Status:
    """Run the tests once more, with no mutmut around them, under one mutant of the copy."""
    source = str(Path("mutants/src").resolve())
    env = {**os.environ, "MUTANT_UNDER_TEST": name, "PYTHONPATH": source}
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-x", *tests]
    try:
        done = subprocess.run(  # noqa: S603
            command,
            cwd="mutants",
            env=env,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=RERUN_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as err:
        raise ToolError(f"the rerun of {name} outlasted {RERUN_SECONDS} seconds") from err
    if done.returncode == 1:
        return Status.KILLED
    if done.returncode == 0:
        return Status.SURVIVED
    raise ToolError(f"the rerun of {name} ended with rc {done.returncode}, not 0 or 1")


def settle(found: dict[str, Status], tests: list[str]) -> dict[str, Status]:
    """Replace each timeout by the verdict of its rerun."""
    return {
        name: rerun(name, tests) if status is Status.TIMEOUT else status
        for name, status in sorted(found.items())
    }


def span_table(paths: list[str]) -> dict[str, tuple[str, Span]]:
    """Mutant name part (module and function) -> (file, span)."""
    table: dict[str, tuple[str, Span]] = {}
    for path in paths:
        for span in spans(ast.parse(Path(path).read_text(encoding="utf-8"))):
            table[f"{module_of(path)}.{span.name}"] = (path, span)
    return table


def generated(path: str, cache: dict[str, dict[str, list[str]]]) -> dict[str, list[str]]:
    """The lines of each function of the file that mutmut generated, with the name blanked."""
    if path not in cache:
        lines = Path("mutants", path).read_text(encoding="utf-8").splitlines()
        cache[path] = {
            node.name: [
                lines[node.lineno - 1].replace(node.name, ""),
                *lines[node.lineno : node.end_lineno],
            ]
            for node in ast.walk(ast.parse("\n".join(lines)))
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        }
    return cache[path]


def change_of(
    name: str, table: dict[str, tuple[str, Span]], cache: dict[str, dict[str, list[str]]]
) -> Change:
    """The old and new text of one mutant: the generated mutant against its generated original."""
    function, _, number = name.partition("__mutmut_")
    if function not in table:
        raise ToolError(f"mutant {name} names a function that the change does not hold")
    path, span = table[function]
    functions = generated(path, cache)
    old = functions.get(f"{span.name}__mutmut_orig")
    new = functions.get(f"{span.name}__mutmut_{number}")
    if old is None or new is None:
        raise ToolError(f"the generated file for {path} lacks the function of {name}")
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            first = span.def_line + i1
            last = span.def_line + max(i2, i1 + 1) - 1
            text_old = " ".join(row.strip() for row in old[i1:i2])
            text_new = " ".join(row.strip() for row in new[j1:j2])
            return Change(path, first, last, text_old, text_new)
    raise ToolError(f"mutant {name} differs from its original in no line")


def scored(found: dict[str, Status], mapping: Mapping) -> list[tuple[str, Status, Change]]:
    """The mutants that sit on a changed line, with their change."""
    table = span_table(sorted(mapping.lines))
    cache: dict[str, dict[str, list[str]]] = {}
    out = []
    for name, status in sorted(found.items()):
        change = change_of(name, table, cache)
        if any(n in mapping.lines[change.path] for n in range(change.first, change.last + 1)):
            out.append((name, status, change))
    return out


def print_findings(lived: list[tuple[str, Status, Change]]) -> None:
    shown = lived[:MAX_PRINTED]
    for _, _, change in shown:
        where = f"{change.path}:{change.first}"
        print(f"finding: {where}: a mutant lived: {change.old} => {change.new}")
    for name, _, change in shown:
        say(f"lived {change.path}:{change.first} {name}")
    say(f"end count={len(lived)} printed={len(shown)}")


def report(base: str) -> int:
    mapping = map_changes(base)
    if not mapping.hunks:
        say(f"not applicable: no Python change under {SOURCE} against {base}")
        say("end count=0 printed=0")
        return 0
    for row in mapping.unmapped:
        say(f"unmapped {row}")
    if not mapping.globs:
        say(
            "no candidate: no changed line of "
            f"{' '.join(mapping.paths)} sits in a function that mutmut mutates"
        )
        say("end count=0 printed=0")
        return 0
    tests = test_files(sorted(mapping.lines))
    if not tests:
        raise ToolError(
            f"no test file names {' '.join(sorted(mapping.lines))}, so no test would judge a mutant"
        )
    write_settings(tests)
    mutmut("run", "--max-children", os.environ.get("MUTATION_CHILDREN", "4"), *mapping.globs)
    found = settle(results(mapping.globs), tests)
    if not found:
        raise ToolError(f"no mutant ran for {len(mapping.globs)} selected function(s)")
    judged = scored(found, mapping)
    lived = [row for row in judged if row[1] in LIVED_STATUSES]
    killed = len(judged) - len(lived)
    # A timeout is settled by its rerun, so no mutant stays unjudged.
    say(f"applied={len(judged)} killed={killed} lived={len(lived)} timed_out=0")
    print_findings(lived)
    return 1 if lived else 0


def targets(base: str) -> int:
    """Print the globs on stdout and the unmapped lines on stderr, for another tool to run."""
    mapping = map_changes(base)
    print("\n".join(mapping.globs))
    count = f"targets={len(mapping.globs)} changed_hunks={mapping.hunks}"
    print(f"{count} unmapped={len(mapping.unmapped)}", file=sys.stderr)
    for row in mapping.unmapped:
        print(f"UNMAPPED {row}", file=sys.stderr)
    return 0


def main() -> int:
    args = sys.argv[1:]
    only_targets = len(sys.argv) == TARGETS_ARGS and args[0] == "--targets"
    if not only_targets and (len(sys.argv) != USAGE_ARGS or not args[0]):
        print(
            "usage: scripts/mutation_pr.py [--targets] BASE   (the branch that the change targets)",
            file=sys.stderr,
        )
        return 2
    os.chdir(git("rev-parse", "--show-toplevel").strip())
    try:
        return targets(args[1]) if only_targets else report(args[0])
    except ToolError as err:
        say(f"error: {err}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
