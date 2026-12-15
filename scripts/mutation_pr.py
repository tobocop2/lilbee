#!/usr/bin/env python3
"""Run mutmut on the functions that a change touches and print the mutation log.

usage: python scripts/mutation_pr.py BASE   (make mutation-pr MUTATION_BASE=origin/main)

BASE is the branch or commit that the change targets. The run mutates each function under src/lilbee
that the diff from the merge base to the working tree changes, and judges the mutants with the tests
that name the changed modules. A module under src/lilbee that git does not track yet is new in full,
so every line of it is a changed line. The run drops the mutmut cache in mutants/ first, so no
result of an earlier run survives into this one. mutmut does the mutating and the judging. This
script only picks the functions, writes the mutmut settings, runs `mutmut run` and `mutmut
results`, and prints the log.

The log has one result line, two lines for each surviving mutant, and an end line:

    mutation-pr: applied=N killed=K lived=L timed_out=T
    finding: <file>:<line>: a mutant lived: <mutator>
    mutation-pr: lived <file>:<line> <mutator>
    mutation-pr: end count=N printed=P

The mutator label is the name of the mutmut operator function that made the mutant (mutmut prints
no operator of its own), or MUTATION when the changed text fits no operator. Every count holds one
scope: a mutant counts only when it sits on a line the change touched.

A change with nothing to mutate prints `not applicable` or `no candidate` in place of the
counts line. The end line is the last line of a complete log. A run that stops early prints no
end line and exits non-zero. A surviving mutant, or a mutant that no run judged, also exits
non-zero. A mutant that times out is counted and reported when other mutants were killed. A run
where every counted mutant timed out, so no test killed one, prints the error line and no end
line, because it proved nothing. At most 50 surviving mutants are printed.
"""

from __future__ import annotations

import ast
import fnmatch
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

SOURCE = "src/lilbee"
MAX_PRINTED = 50
# The bar that mutmut puts between the class and the method in a mutant name.
BAR = "ǁ"
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
HUNK_ANY = re.compile(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@")
# mutmut mutates a method with no decorator and one bare staticmethod or classmethod.
PLAIN_WRAPPERS = ("staticmethod", "classmethod")
# A mutated method sits in a class at the top level, never in a class inside a class.
MAX_CLASS_DEPTH = 1
# The statuses of `mutmut results` for a mutant that the tests did not kill.
LIVED_STATUSES = ("survived", "no tests", "suspicious")
# The statuses of a mutant that a run judged and the tests (or the type check) killed.
KILLED_STATUSES = ("killed", "segfault", "caught by type check")
# Every status that counts in the log. Any other status is a mutant that no run judged.
JUDGED_STATUSES = (*KILLED_STATUSES, "timeout", *LIVED_STATUSES)
USAGE_ARGS = 2


class ToolError(Exception):
    """A failure of the run itself. It prints no end line."""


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


def spans(tree: ast.Module) -> list[tuple[int, int, str, bool]]:
    """(first line, last line, mutant name part, mutated) for each function and class method."""
    found: list[tuple[int, int, str, bool]] = []

    def function(node: ast.FunctionDef | ast.AsyncFunctionDef, classes: list[str]) -> None:
        decorators = node.decorator_list
        plain = not decorators or (
            len(decorators) == 1
            and isinstance(decorators[0], ast.Name)
            and decorators[0].id in PLAIN_WRAPPERS
        )
        name = f"x{BAR}{BAR.join(classes)}{BAR}{node.name}" if classes else f"x_{node.name}"
        first = min([node.lineno, *(d.lineno for d in decorators)])
        mutated = plain and len(classes) <= MAX_CLASS_DEPTH
        found.append((first, node.end_lineno or node.lineno, name, mutated))

    def walk(body: list[ast.stmt], classes: list[str]) -> None:
        for child in body:
            if isinstance(child, ast.ClassDef):
                walk(child.body, [*classes, child.name])
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                function(child, classes)

    walk(tree.body, [])
    return found


def changed_lines(base: str) -> dict[str, list[int]]:
    """For each changed .py file under src/lilbee, the new lines that the diff adds or sits on.

    An untracked module is new in full, so every line of it is a changed line.
    """
    merge_base = git("merge-base", base, "HEAD").strip()
    diff = git("diff", "-U0", "--no-color", "--no-renames", merge_base, "--", SOURCE)
    lines: dict[str, list[int]] = {}
    path = None
    for row in diff.splitlines():
        if row.startswith("+++ "):
            path = row[6:] if row.startswith("+++ b/") else None
        elif path and path.endswith(".py") and (found := HUNK.match(row)):
            start = int(found.group(1))
            count = 1 if found.group(2) is None else int(found.group(2))
            lines.setdefault(path, []).extend(range(start, start + max(count, 1)))
    for module in untracked_modules():
        count = len(Path(module).read_text(encoding="utf-8").splitlines())
        lines[module] = list(range(1, count + 1))
    return lines


def untracked_modules() -> list[str]:
    """The .py modules under src/lilbee that no git index holds and no ignore rule hides."""
    listed = git("ls-files", "--others", "--exclude-standard", "-z", "--", SOURCE)
    return sorted(row for row in listed.split("\0") if row.endswith(".py"))


def pick_globs(lines: dict[str, list[int]]) -> list[str]:
    """The mutmut name globs of the functions that hold a changed line."""
    globs: list[str] = []
    for path, wanted in sorted(lines.items()):
        if not Path(path).exists():
            continue
        for first, last, name, mutated in spans(ast.parse(Path(path).read_text(encoding="utf-8"))):
            glob = f"{module_of(path)}.{name}__mutmut_*"
            if mutated and any(first <= n <= last for n in wanted) and glob not in globs:
                globs.append(glob)
    return globs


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
    rows += ["pytest_add_cli_args_test_selection="]
    rows += [f"    {t}" for t in tests]
    rows += ["mutate_only_covered_lines=false"]
    Path("setup.cfg").write_text("\n".join(rows) + "\n", encoding="utf-8")


def clean_cache() -> None:
    """Drop the results cache in mutants/, so no run reuses an earlier run's judgment."""
    shutil.rmtree("mutants", ignore_errors=True)


def mutmut(*args: str) -> subprocess.CompletedProcess[str]:
    exe = shutil.which("mutmut")
    if exe is None:
        raise ToolError("mutmut is not on the path: run it as `make mutation-pr`")
    done = subprocess.run(  # noqa: S603
        [exe, *args], capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False
    )
    if done.returncode != 0:
        tail = (done.stdout + done.stderr).strip().splitlines()[-3:]
        raise ToolError(f"mutmut {args[0]} exited with {done.returncode}: {' | '.join(tail)}")
    return done


def results(globs: list[str]) -> dict[str, str]:
    """mutant name -> status, for the mutants that the globs select."""
    found: dict[str, str] = {}
    for row in mutmut("results", "--all", "true").stdout.splitlines():
        name, sep, status = row.strip().rpartition(": ")
        if sep and any(fnmatch.fnmatchcase(name, g) for g in globs):
            found[name] = status.strip()
    return found


# mutmut 3.8.1 names each operator with the function that applies it (mutation/mutators.py). A
# survivor's label is that name, read from the changed text against the operator's own tables.
TOKEN = re.compile(r"\w+|//=?|<<=?|>>=?|\*\*=?|<=|>=|==|!=|[+\-*/%&|^]=|~|[+\-*/%&|^<>]")
NUMBER = re.compile(r"\d+[jJ]?|\d+\.\d*[jJ]?")
AUGMENTED = re.compile(
    r"^(?P<target>[\w.\[\]'\"]+)\s*(?P<op>//|<<|>>|\*\*|[+\-*/%&|^])=(?P<value>.+)$"
)
# `is` to `is not` and `in` to `not in`: the phrase that appears, and the phrase it appears in.
KEYWORD_PHRASES = ((" is not ", " is "), (" not in ", " in "))
KEYWORD_STATEMENTS = (("break", "return"), ("continue", "break"))
UNARY_TOKENS = frozenset(("not", "-", "~"))
SWAP_PAIRS = frozenset(
    frozenset(pair)
    for pair in (
        ("+", "-"),
        ("*", "/"),
        ("//", "/"),
        ("%", "/"),
        ("<<", ">>"),
        ("&", "|"),
        ("^", "&"),
        ("**", "*"),
        ("<", "<="),
        (">", ">="),
        ("==", "!="),
        ("and", "or"),
        ("+=", "-="),
        ("*=", "/="),
        ("//=", "/="),
        ("%=", "/="),
        ("<<=", ">>="),
        ("&=", "|="),
        ("^=", "&="),
        ("**=", "*="),
    )
)
NAME_SWAPS = frozenset((frozenset(("True", "False")), frozenset(("deepcopy", "copy"))))
SYMMETRIC_METHOD_SWAPS = frozenset(
    frozenset(pair)
    for pair in (
        ("lower", "upper"),
        ("lstrip", "rstrip"),
        ("find", "rfind"),
        ("ljust", "rjust"),
        ("index", "rindex"),
        ("removeprefix", "removesuffix"),
        ("partition", "rpartition"),
    )
)
UNSYMMETRICAL_METHOD_SWAPS = frozenset((frozenset(("split", "rsplit")),))


def classify(old: str, new: str) -> str:
    """The name of the mutmut operator that made the change, or MUTATION for no operator."""
    for pattern, label in MUTATORS:
        if pattern(old, new):
            return label
    return "MUTATION"


def _delta(old: str, new: str) -> tuple[Counter[str], Counter[str]]:
    """The word and operator tokens the change lost and gained."""
    before = Counter(TOKEN.findall(old))
    after = Counter(TOKEN.findall(new))
    return before - after, after - before


def _pair(old: str, new: str) -> tuple[str, str] | None:
    """The one token the change lost and the one it gained, or None for any other shape."""
    lost, gained = _delta(old, new)
    if len(lost) != 1 or len(gained) != 1:
        return None
    return next(iter(lost)), next(iter(gained))


def _padded(text: str) -> str:
    """The text as one spaced line, so a phrase check sees the line ends too."""
    return f" {' '.join(text.split())} "


def _if_exp(old: str, new: str) -> bool:
    lost, gained = _delta(old, new)
    forced = (Counter({"and": 1, "False": 1}), Counter({"or": 1, "True": 1}))
    return not lost and gained in forced and " if " in old and " else " in old


def _keyword_phrase(old: str, new: str) -> bool:
    before, after = _padded(old), _padded(new)
    return any(
        abs(after.count(added) - before.count(added)) == 1
        and after.count(kept) == before.count(kept)
        for added, kept in KEYWORD_PHRASES
    )


def _keyword_statement(old: str, new: str) -> bool:
    return any(
        old.split()[:1] == [was] and new.split()[:1] == [now] for was, now in KEYWORD_STATEMENTS
    )


def _lambda_body(old: str, new: str) -> bool:
    lost, gained = _delta(old, new)
    return "lambda" in old and (
        (gained == Counter({"None": 1}) and "None" not in lost)
        or (lost == Counter({"None": 1}) and gained == Counter({"0": 1}))
    )


def _augmented_assignment(old: str, new: str) -> bool:
    found = AUGMENTED.match(old)
    if found is None:
        return False
    plain = f"{found.group('target')} = {found.group('value').strip()}"
    return " ".join(new.split()) == plain


def _assignment(old: str, new: str) -> bool:
    old_target, old_sep, old_value = old.partition(" = ")
    new_target, new_sep, new_value = new.partition(" = ")
    if not (old_sep and new_sep and old_target == new_target):
        return False
    return (new_value.strip() == "None" and old_value.strip() != "None") or (
        old_value.strip() == "None" and new_value.strip() == '""'
    )


def _dict_arguments(old: str, new: str) -> bool:
    pair = _pair(old, new)
    return pair is not None and "dict(" in old.replace(" ", "") and pair[1] == f"{pair[0]}XX"


def _string(old: str, new: str) -> bool:
    pair = _pair(old, new)
    if pair is None:
        return False
    was, now = pair
    return now == f"XX{was}XX" or (now != was and now in (was.lower(), was.upper()))


def _number(old: str, new: str) -> bool:
    pair = _pair(old, new)
    return pair is not None and all(NUMBER.fullmatch(token) for token in pair)


def _swaps(pairs: frozenset[frozenset[str]]) -> Callable[[str, str], bool]:
    def check(old: str, new: str) -> bool:
        pair = _pair(old, new)
        return pair is not None and frozenset(pair) in pairs

    return check


def _remove_unary(old: str, new: str) -> bool:
    lost, gained = _delta(old, new)
    return not gained and len(lost) == 1 and next(iter(lost)) in UNARY_TOKENS


def _arg_removal(old: str, new: str) -> bool:
    lost, gained = _delta(old, new)
    if "(" not in old:
        return False
    replaced = gained == Counter({"None": 1}) and len(lost) == 1 and "None" not in lost
    dropped = not gained and len(lost) == 1 and next(iter(lost)) not in UNARY_TOKENS
    return replaced or dropped


MUTATORS: tuple[tuple[Callable[[str, str], bool], str], ...] = (
    (_if_exp, "operator_if_exp"),
    (_keyword_phrase, "operator_keywords"),
    (_keyword_statement, "operator_keywords"),
    (_lambda_body, "operator_lambda"),
    (_augmented_assignment, "operator_augmented_assignment"),
    (_assignment, "operator_assignment"),
    (_dict_arguments, "operator_dict_arguments"),
    (_string, "operator_string"),
    (_swaps(SYMMETRIC_METHOD_SWAPS), "operator_symmetric_string_methods_swap"),
    (_swaps(UNSYMMETRICAL_METHOD_SWAPS), "operator_unsymmetrical_string_methods_swap"),
    (_swaps(NAME_SWAPS), "operator_name"),
    (_number, "operator_number"),
    (_swaps(SWAP_PAIRS), "operator_swap_op"),
    (_remove_unary, "operator_remove_unary_ops"),
    (_arg_removal, "operator_arg_removal"),
)


def where(name: str, table: dict[str, tuple[str, int, int]]) -> tuple[str, int, str]:
    """(file, line, mutator) of a mutant, read from the diff that `mutmut show` prints.

    The hunk counts lines from the first line of the function, so the line in the file is the
    first line of the function plus the offset of the first changed line in the hunk.
    """
    function, _, _ = name.partition("__mutmut_")
    path, first, last = table[function]
    start, offset, old, new = parse_show(mutmut("show", name).stdout)
    if not old:
        raise ToolError(f"mutmut show {name} printed no changed line")
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    line = first + start - 1 + offset
    if lines[line - 1] != old[0]:
        line = next((n for n in range(first, last + 1) if lines[n - 1] == old[0]), line)
    return path, line, classify(" ".join(old), " ".join(new))


def parse_show(text: str) -> tuple[int, int, list[str], list[str]]:
    """(hunk start, context lines before the first change, removed lines, added lines)."""
    start = 0
    context = 0
    old: list[str] = []
    new: list[str] = []
    for row in text.splitlines():
        if found := HUNK_ANY.match(row):
            start = start or int(found.group(1))
        elif start and row[:1] == " " and not old and not new:
            context += 1
        elif start and row[:1] == "-":
            old.append(row[1:])
        elif start and row[:1] == "+":
            new.append(row[1:])
    return start, context, old, new


def span_table(paths: list[str]) -> dict[str, tuple[str, int, int]]:
    """Mutant name part (module and function) -> (file, first line, last line)."""
    table: dict[str, tuple[str, int, int]] = {}
    for path in paths:
        for first, last, name, _ in spans(ast.parse(Path(path).read_text(encoding="utf-8"))):
            table[f"{module_of(path)}.{name}"] = (path, first, last)
    return table


def report(base: str) -> int:
    lines = changed_lines(base)
    if not lines:
        say(f"not applicable: no Python change under {SOURCE} against {base}")
        say("end count=0 printed=0")
        return 0
    globs = pick_globs(lines)
    if not globs:
        say(
            "no candidate: no changed line of "
            f"{' '.join(sorted(lines))} sits in a function that mutmut mutates"
        )
        say("end count=0 printed=0")
        return 0
    tests = test_files(sorted(lines))
    if not tests:
        raise ToolError(
            f"no test file names {' '.join(sorted(lines))}, so no test would judge a mutant"
        )
    write_settings(tests)
    clean_cache()
    mutmut("run", "--max-children", os.environ.get("MUTATION_CHILDREN", "4"), *globs)
    found = results(globs)
    counts = Counter(found.values())
    for status in sorted(counts):
        if status not in JUDGED_STATUSES:
            raise ToolError(f"{counts[status]} selected mutant(s) have the status {status!r}")
    table = span_table(sorted(lines))
    # mutmut mutates a whole function, so a mutant can sit on a line the change left alone.
    # Every count holds one scope: only a mutant on a changed line counts, whatever its status.
    located = [
        (status, spot)
        for name, status in sorted(found.items())
        if (spot := where(name, table))[1] in lines[spot[0]]
    ]
    counted = Counter(status for status, _ in located)
    killed = sum(counted[status] for status in KILLED_STATUSES)
    timed = counted["timeout"]
    lived = sum(counted[status] for status in LIVED_STATUSES)
    if not located:
        raise ToolError(f"no mutant ran for {len(globs)} selected function(s)")
    if killed == 0 and lived == 0 and timed:
        raise ToolError(
            f"no test killed a mutant: every one of the {timed} on the changed lines timed out"
        )
    say(f"applied={len(located)} killed={killed} lived={lived} timed_out={timed}")
    findings = [spot for status, spot in located if status in LIVED_STATUSES]
    shown = findings[:MAX_PRINTED]
    for file, line, mutator in shown:
        print(f"finding: {file}:{line}: a mutant lived: {mutator}")
    for file, line, mutator in shown:
        say(f"lived {file}:{line} {mutator}")
    say(f"end count={lived} printed={len(shown)}")
    return 1 if lived else 0


def main() -> int:
    if len(sys.argv) != USAGE_ARGS or not sys.argv[1]:
        print(
            "usage: scripts/mutation_pr.py BASE   (the branch that the change targets)",
            file=sys.stderr,
        )
        return 2
    os.chdir(git("rev-parse", "--show-toplevel").strip())
    try:
        return report(sys.argv[1])
    except ToolError as err:
        say(f"error: {err}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
