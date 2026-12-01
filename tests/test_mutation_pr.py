"""Tests for ``scripts/mutation_pr.py``, the log writer behind ``make mutation-pr``.

The script lives outside the ``lilbee`` package, so it is loaded by path. The mapping tests run
real git in a scratch repository. The report tests replace mutmut with a fake and read a
hand-written generated file, so they pin the log format, the scoring and the exit codes, not the
mutating.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "mutation_pr.py"


def _load():
    spec = importlib.util.spec_from_file_location("mutation_pr", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mp = _load()

SOURCE = '''\
"""Doc."""

CONSTANT = 1


def first(a):
    b = a + 1
    return b


def second(a):
    c = a * 2
    return c


@property
def decorated(self):
    return 1


class Outer:
    class Inner:
        def deep(self):
            return 2

    def meth(self):
        return 3
'''

MOD = "src/lilbee/mod.py"


class TestSpans:
    def test_names_follow_mutmut_and_each_skipped_function_names_its_reason(self):
        found = {s.qual: (s.name, s.kind) for s in mp.spans(ast.parse(SOURCE))}
        assert found == {
            "first": ("x_first", None),
            "second": ("x_second", None),
            "decorated": ("x_decorated", mp.Kind.PROPERTY),
            "Outer.Inner.deep": (f"x{mp.BAR}Outer{mp.BAR}Inner{mp.BAR}deep", mp.Kind.NESTED_CLASS),
            "Outer.meth": (f"x{mp.BAR}Outer{mp.BAR}meth", None),
        }

    def test_a_decorator_other_than_a_property_is_decorated(self):
        tree = ast.parse("@cache\ndef f():\n    return 1\n")
        assert [s.kind for s in mp.spans(tree)] == [mp.Kind.DECORATED]

    def test_a_decorated_method_starts_on_its_decorator_line_and_its_def_follows(self):
        tree = ast.parse("class A:\n    @staticmethod\n    def make():\n        return 2\n")
        assert [(s.first, s.last, s.def_line, s.kind) for s in mp.spans(tree)] == [(2, 4, 3, None)]

    def test_a_staticmethod_with_a_second_decorator_is_decorated(self):
        tree = ast.parse("class A:\n    @staticmethod\n    @cache\n    def make():\n        pass\n")
        assert [s.kind for s in mp.spans(tree)] == [mp.Kind.DECORATED]


class TestRuns:
    def test_consecutive_lines_of_one_kind_and_name_make_one_run(self):
        marks = [
            (4, mp.Kind.DELETED_FUNCTION, "f"),
            (3, mp.Kind.DELETED_FUNCTION, "f"),
            (3, mp.Kind.DELETED_FUNCTION, "f"),
            (5, mp.Kind.DELETED_FUNCTION, "g"),
            (7, mp.Kind.DELETED_FUNCTION, "g"),
        ]
        assert mp.runs(marks) == [
            (3, 4, mp.Kind.DELETED_FUNCTION, "f"),
            (5, 5, mp.Kind.DELETED_FUNCTION, "g"),
            (7, 7, mp.Kind.DELETED_FUNCTION, "g"),
        ]


def _git(*args):
    subprocess.run(["git", *args], check=True, capture_output=True)  # noqa: S603, S607


def _put(files):
    for name, text in files.items():
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _repo(tmp_path, monkeypatch, files):
    """A scratch repository with one commit. Returns the commit that a change runs against."""
    monkeypatch.chdir(tmp_path)
    for key in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        monkeypatch.setenv(key, "probe")
    for key in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        monkeypatch.setenv(key, "probe@example.invalid")
    _git("init", "-q")
    _put(files)
    _git("add", "--all")
    _git("-c", "commit.gpgsign=false", "commit", "-q", "-m", "base")
    done = subprocess.run(  # noqa: S603
        ["git", "rev-parse", "HEAD"],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def _edit(old, new, source=SOURCE):
    assert source.count(old) == 1
    Path(MOD).write_text(source.replace(old, new), encoding="utf-8")


class TestMapChanges:
    def test_a_replaced_line_selects_its_function_and_scores_that_line_only(
        self, tmp_path, monkeypatch
    ):
        base = _repo(tmp_path, monkeypatch, {MOD: SOURCE})
        _edit("    c = a * 2\n", "    c = a * 3\n")
        found = mp.map_changes(base)
        assert found.globs == ["lilbee.mod.x_second__mutmut_*"]
        assert found.lines == {MOD: {12}}
        assert found.unmapped == []
        assert (found.paths, found.hunks) == ([MOD], 1)

    def test_a_pure_deletion_scores_the_whole_function_that_lost_the_line(
        self, tmp_path, monkeypatch
    ):
        base = _repo(tmp_path, monkeypatch, {MOD: SOURCE})
        _edit("    c = a * 2\n", "")
        found = mp.map_changes(base)
        assert found.globs == ["lilbee.mod.x_second__mutmut_*"]
        assert found.lines == {MOD: {11, 12}}

    def test_a_deletion_of_blank_lines_after_a_function_selects_no_function(
        self, tmp_path, monkeypatch
    ):
        base = _repo(tmp_path, monkeypatch, {MOD: SOURCE})
        _edit("    return b\n\n\n", "    return b\n")
        found = mp.map_changes(base)
        assert found.globs == []
        assert found.unmapped == [f"{MOD}:9-10 {mp.Kind.MODULE_LEVEL} -"]

    def test_a_replaced_module_line_is_unmapped_and_selects_nothing(self, tmp_path, monkeypatch):
        base = _repo(tmp_path, monkeypatch, {MOD: SOURCE})
        _edit("CONSTANT = 1\n", "CONSTANT = 2\n")
        found = mp.map_changes(base)
        assert (found.globs, found.lines) == ([], {})
        assert found.unmapped == [f"{MOD}:3-3 module-level -"]

    def test_a_deleted_module_line_is_unmapped(self, tmp_path, monkeypatch):
        base = _repo(tmp_path, monkeypatch, {MOD: SOURCE})
        _edit("CONSTANT = 1\n", "")
        assert mp.map_changes(base).unmapped == [f"{MOD}:3-3 module-level -"]

    def test_a_replaced_line_of_a_property_is_unmapped_once(self, tmp_path, monkeypatch):
        base = _repo(tmp_path, monkeypatch, {MOD: SOURCE})
        _edit("    return 1\n", "    return 5\n")
        found = mp.map_changes(base)
        assert found.globs == []
        assert found.unmapped == [f"{MOD}:18-18 property decorated"]

    def test_a_deleted_line_of_a_property_is_unmapped(self, tmp_path, monkeypatch):
        source = "@property\ndef decorated(self):\n    x = 1\n    return x\n"
        base = _repo(tmp_path, monkeypatch, {MOD: source})
        _edit("    x = 1\n", "", source)
        assert mp.map_changes(base).unmapped == [f"{MOD}:3-3 property decorated"]

    def test_a_method_of_a_nested_class_is_unmapped_and_a_class_method_is_selected(
        self, tmp_path, monkeypatch
    ):
        base = _repo(tmp_path, monkeypatch, {MOD: SOURCE})
        _edit("            return 2\n", "            return 4\n")
        found = mp.map_changes(base)
        assert found.unmapped == [f"{MOD}:24-24 nested-class Outer.Inner.deep"]
        _edit("        return 3\n", "        return 6\n")
        assert mp.map_changes(base).globs == [f"lilbee.mod.x{mp.BAR}Outer{mp.BAR}meth__mutmut_*"]

    def test_a_deleted_function_is_unmapped_and_selects_no_function(self, tmp_path, monkeypatch):
        base = _repo(tmp_path, monkeypatch, {MOD: SOURCE})
        _edit("def second(a):\n    c = a * 2\n    return c\n\n\n", "")
        found = mp.map_changes(base)
        assert found.globs == []
        assert f"{MOD}:11-13 deleted-function second" in found.unmapped

    def test_a_deleted_file_is_unmapped(self, tmp_path, monkeypatch):
        base = _repo(tmp_path, monkeypatch, {MOD: SOURCE})
        Path(MOD).unlink()
        found = mp.map_changes(base)
        assert found.unmapped == [f"{MOD}:1-1 deleted-file -"]
        assert (found.globs, found.paths) == ([], [MOD])

    def test_two_hunks_with_removed_lines_in_one_file_select_each_function_once(
        self, tmp_path, monkeypatch
    ):
        base = _repo(tmp_path, monkeypatch, {MOD: SOURCE})
        both = SOURCE.replace("    b = a + 1\n", "    b = a\n")
        _edit("    c = a * 2\n", "    c = a * 3\n", both)
        found = mp.map_changes(base)
        assert found.globs == [
            "lilbee.mod.x_first__mutmut_*",
            "lilbee.mod.x_second__mutmut_*",
        ]
        assert found.lines == {MOD: {7, 12}}

    def test_an_untracked_module_counts_all_its_lines_and_names_its_unmapped_ones(
        self, tmp_path, monkeypatch
    ):
        base = _repo(tmp_path, monkeypatch, {MOD: SOURCE})
        fresh = "src/lilbee/fresh.py"
        _put({fresh: "LIMIT = 3\n\n\ndef grow(a):\n    return a + 1\n"})
        found = mp.map_changes(base)
        assert found.globs == ["lilbee.fresh.x_grow__mutmut_*"]
        assert found.lines == {fresh: {4, 5}}
        assert found.unmapped == [f"{fresh}:1-3 module-level -"]
        assert (found.paths, found.hunks) == ([fresh], 1)

    def test_an_untracked_module_and_a_tracked_change_are_both_counted(
        self, tmp_path, monkeypatch
    ):
        base = _repo(tmp_path, monkeypatch, {MOD: SOURCE})
        _put({"src/lilbee/fresh.py": "def grow(a):\n    return a + 1\n"})
        _edit("    c = a * 2\n", "    c = a * 3\n")
        found = mp.map_changes(base)
        assert found.globs == ["lilbee.fresh.x_grow__mutmut_*", "lilbee.mod.x_second__mutmut_*"]
        assert found.paths == ["src/lilbee/fresh.py", MOD]

    def test_an_empty_untracked_module_and_a_non_python_file_are_not_changes(
        self, tmp_path, monkeypatch
    ):
        base = _repo(tmp_path, monkeypatch, {MOD: SOURCE, "src/lilbee/data.txt": "a\n"})
        _put({"src/lilbee/empty.py": "", "src/lilbee/new.txt": "b\n", "src/lilbee/data.txt": "c\n"})
        found = mp.map_changes(base)
        assert (found.hunks, found.paths, found.globs) == (0, [], [])


DIFF_HEAD = "diff --git a/src/lilbee/a.py b/src/lilbee/a.py\n--- a/src/lilbee/a.py\n"


def _hunks(monkeypatch, diff):
    """Run diff_hunks on a canned `git diff -U0` text. Returns (hunks, the git calls)."""
    calls = []

    def fake_git(*args):
        calls.append(args)
        return diff

    monkeypatch.setattr(mp, "git", fake_git)
    return mp.diff_hunks("abc123"), calls


class TestDiffHunks:
    def test_the_diff_is_read_with_no_context_against_the_merge_base(self, monkeypatch):
        _, calls = _hunks(monkeypatch, "")
        expected = ("diff", "-U0", "--no-color", "--no-renames", "abc123", "--", "src/lilbee")
        assert calls == [expected]

    def test_each_hunk_keeps_both_sides(self, monkeypatch):
        diff = DIFF_HEAD + "+++ b/src/lilbee/a.py\n@@ -20,0 +21,3 @@\n@@ -9,2 +9,0 @@\n"
        found, _ = _hunks(monkeypatch, diff)
        assert found == [
            mp.Hunk("src/lilbee/a.py", False, 20, 0, 21, 3),
            mp.Hunk("src/lilbee/a.py", False, 9, 2, 9, 0),
        ]

    def test_a_one_line_hunk_with_no_count_is_one_line_on_each_side(self, monkeypatch):
        diff = DIFF_HEAD + "+++ b/src/lilbee/a.py\n@@ -3 +3 @@ def f():\n"
        found, _ = _hunks(monkeypatch, diff)
        assert found == [mp.Hunk("src/lilbee/a.py", False, 3, 1, 3, 1)]

    def test_files_stay_apart_and_a_new_file_has_no_old_side(self, monkeypatch):
        diff = (
            DIFF_HEAD
            + "+++ b/src/lilbee/a.py\n@@ -3 +3 @@\n"
            + "--- /dev/null\n+++ b/src/lilbee/new.py\n@@ -0,0 +1,2 @@\n"
        )
        found, _ = _hunks(monkeypatch, diff)
        assert found == [
            mp.Hunk("src/lilbee/a.py", False, 3, 1, 3, 1),
            mp.Hunk("src/lilbee/new.py", False, 0, 0, 1, 2),
        ]

    def test_a_non_python_file_has_no_hunk(self, monkeypatch):
        diff = "--- a/src/lilbee/data.txt\n+++ b/src/lilbee/data.txt\n@@ -1 +1 @@\n"
        assert _hunks(monkeypatch, diff)[0] == []

    def test_a_deleted_file_is_a_deleted_hunk_on_its_old_path(self, monkeypatch):
        diff = "--- a/src/lilbee/gone.py\n+++ /dev/null\n@@ -1,5 +0,0 @@\n"
        assert _hunks(monkeypatch, diff)[0] == [mp.Hunk("src/lilbee/gone.py", True, 1, 5, 0, 0)]


def _write_generated(bodies):
    """The file that mutmut generates for SOURCE's `first`... reduced to one function."""
    orig = ["    total = a + b", "    return total * 2"]
    text = ["def x_plain__mutmut_orig(a, b):", *orig, ""]
    for number, body in sorted(bodies.items()):
        text += [f"def x_plain__mutmut_{number}(a, b):", *body, ""]
    path = Path("mutants/src/lilbee/mod.py")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(text), encoding="utf-8")


PLAIN = (
    '"""Doc."""\n\nCONSTANT = 1\n\n\ndef plain(a, b):\n    total = a + b\n    return total * 2\n'
)
SWAP_ADD = ["    total = a - b", "    return total * 2"]
SWAP_MUL = ["    total = a + b", "    return total / 2"]
SWAP_NUM = ["    total = a + b", "    return total * 3"]
EXTRA = ["    total = a + b", "    total = total", "    return total * 2"]
PLAIN_VARIANTS = {1: SWAP_ADD, 2: SWAP_MUL, 3: SWAP_NUM}


def _results(**names):
    return "".join(f"    lilbee.mod.x_plain__mutmut_{n}: {status}\n" for n, status in names.items())


def _run(
    monkeypatch,
    capsys,
    tmp_path,
    *,
    lines,
    results,
    variants=None,
    tests=("tests/test_mod.py",),
    unmapped=(),
    calls=None,
    rerun=None,
):
    """Run the report with git, the tests and mutmut faked. Returns (exit code, printed lines)."""
    monkeypatch.chdir(tmp_path)
    _put({MOD: PLAIN})
    _write_generated(PLAIN_VARIANTS if variants is None else variants)
    mapping = mp.Mapping(
        [MOD], 1, ["lilbee.mod.x_plain__mutmut_*"], {MOD: set(lines)}, list(unmapped)
    )
    monkeypatch.setattr(mp, "map_changes", lambda base: mapping)
    monkeypatch.setattr(mp, "test_files", lambda paths: list(tests))
    monkeypatch.setattr(mp, "write_settings", lambda found: None)
    if rerun is not None:
        monkeypatch.setattr(mp, "rerun", rerun)

    def fake_mutmut(*args):
        if calls is not None:
            calls.append(args)
        text = results if args[0] == "results" else ""
        return subprocess.CompletedProcess(args, 0, text, "")

    monkeypatch.setattr(mp, "mutmut", fake_mutmut)
    code = mp.report("origin/main")
    return code, capsys.readouterr().out.splitlines()


class TestReport:
    def test_no_python_change_is_not_applicable(self, monkeypatch, capsys):
        monkeypatch.setattr(mp, "map_changes", lambda base: mp.Mapping([], 0, [], {}, []))
        assert mp.report("origin/main") == 0
        out = capsys.readouterr().out.splitlines()
        assert out[0].startswith("mutation-pr: not applicable: ")
        assert out[-1] == "mutation-pr: end count=0 printed=0"

    def test_a_change_outside_every_function_has_no_candidate_and_names_its_lines(
        self, monkeypatch, capsys
    ):
        mapping = mp.Mapping([MOD], 1, [], {}, [f"{MOD}:3-3 module-level -"])
        monkeypatch.setattr(mp, "map_changes", lambda base: mapping)
        assert mp.report("origin/main") == 0
        out = capsys.readouterr().out.splitlines()
        assert out[0] == f"mutation-pr: unmapped {MOD}:3-3 module-level -"
        assert out[1].startswith("mutation-pr: no candidate: ")
        assert out[-1] == "mutation-pr: end count=0 printed=0"

    def test_unmapped_lines_print_before_the_result_line(self, monkeypatch, capsys, tmp_path):
        _, out = _run(
            monkeypatch,
            capsys,
            tmp_path,
            lines={7},
            results=_results(**{"1": "killed"}),
            unmapped=[f"{MOD}:3-3 module-level -"],
        )
        assert out[0] == f"mutation-pr: unmapped {MOD}:3-3 module-level -"
        assert out[1].startswith("mutation-pr: applied=")

    def test_only_mutants_on_changed_lines_count_and_the_others_are_not_scored(
        self, monkeypatch, capsys, tmp_path
    ):
        code, out = _run(
            monkeypatch,
            capsys,
            tmp_path,
            lines={7},
            results=_results(**{"1": "killed", "2": "survived", "3": "survived"}),
        )
        assert code == 0
        assert out == [
            "mutation-pr: applied=1 killed=1 lived=0 timed_out=0",
            "mutation-pr: end count=0 printed=0",
        ]

    def test_a_lived_mutant_prints_its_old_and_new_text_and_fails(
        self, monkeypatch, capsys, tmp_path
    ):
        code, out = _run(
            monkeypatch,
            capsys,
            tmp_path,
            lines={7, 8},
            results=_results(**{"1": "survived", "2": "killed", "3": "killed"}),
        )
        assert code == 1
        assert out == [
            "mutation-pr: applied=3 killed=2 lived=1 timed_out=0",
            "finding: src/lilbee/mod.py:7: a mutant lived: total = a + b => total = a - b",
            "mutation-pr: lived src/lilbee/mod.py:7 lilbee.mod.x_plain__mutmut_1",
            "mutation-pr: end count=1 printed=1",
        ]

    def test_an_inserted_line_is_placed_on_the_line_after_the_insertion(
        self, monkeypatch, capsys, tmp_path
    ):
        code, out = _run(
            monkeypatch,
            capsys,
            tmp_path,
            lines={8},
            variants={4: EXTRA},
            results=_results(**{"4": "survived"}),
        )
        assert code == 1
        assert out[1] == "finding: src/lilbee/mod.py:8: a mutant lived:  => total = total"

    @pytest.mark.parametrize("status", ["no tests", "suspicious"])
    def test_a_mutant_that_no_test_killed_counts_as_lived(
        self, monkeypatch, capsys, tmp_path, status
    ):
        code, out = _run(
            monkeypatch,
            capsys,
            tmp_path,
            lines={7},
            results=_results(**{"1": status}),
        )
        assert code == 1
        assert out[0] == "mutation-pr: applied=1 killed=0 lived=1 timed_out=0"

    @pytest.mark.parametrize("status", ["segfault", "caught by type check"])
    def test_a_crash_or_a_type_error_kills_the_mutant(self, monkeypatch, capsys, tmp_path, status):
        code, out = _run(
            monkeypatch,
            capsys,
            tmp_path,
            lines={7},
            results=_results(**{"1": status}),
        )
        assert code == 0
        assert out[0] == "mutation-pr: applied=1 killed=1 lived=0 timed_out=0"

    def test_a_timed_out_mutant_is_decided_by_its_rerun(self, monkeypatch, capsys, tmp_path):
        reruns = []

        def fake_rerun(name, tests):
            reruns.append((name, tests))
            return mp.Status.KILLED if name.endswith("_1") else mp.Status.SURVIVED

        code, out = _run(
            monkeypatch,
            capsys,
            tmp_path,
            lines={7, 8},
            results=_results(**{"1": "timeout", "2": "timeout", "3": "killed"}),
            rerun=fake_rerun,
        )
        assert code == 1
        assert out[0] == "mutation-pr: applied=3 killed=2 lived=1 timed_out=0"
        assert out[1].startswith("finding: src/lilbee/mod.py:8: a mutant lived: return total * 2")
        assert reruns == [
            ("lilbee.mod.x_plain__mutmut_1", ["tests/test_mod.py"]),
            ("lilbee.mod.x_plain__mutmut_2", ["tests/test_mod.py"]),
        ]

    def test_the_log_is_valid_for_each_line_form(self, monkeypatch, capsys, tmp_path):
        _, out = _run(
            monkeypatch,
            capsys,
            tmp_path,
            lines={7},
            results=_results(**{"1": "survived"}),
        )
        ends = [row for row in out if row.startswith("mutation-pr:")]
        assert re.fullmatch(r"mutation-pr: end count=\d{1,9} printed=\d{1,9}", ends[-1])
        printed = sum(row.startswith("mutation-pr: lived ") for row in out)
        assert ends[-1] == f"mutation-pr: end count=1 printed={printed}"

    @pytest.mark.parametrize("status", ["not checked", "check was interrupted by user", "skipped"])
    def test_a_mutant_that_no_run_judged_is_a_tool_error_naming_the_status(
        self, monkeypatch, capsys, tmp_path, status
    ):
        with pytest.raises(mp.ToolError, match=f"1 selected mutant.*{status}"):
            _run(
                monkeypatch,
                capsys,
                tmp_path,
                lines={7},
                results=_results(**{"1": "killed", "2": status}),
            )

    def test_a_mutant_outside_the_selected_globs_is_not_counted(
        self, monkeypatch, capsys, tmp_path
    ):
        outside = "    lilbee.other.x_other__mutmut_1: skipped\n"
        code, out = _run(
            monkeypatch,
            capsys,
            tmp_path,
            lines={7},
            results=_results(**{"1": "killed"}) + outside,
        )
        assert code == 0
        assert out[0] == "mutation-pr: applied=1 killed=1 lived=0 timed_out=0"

    def test_a_change_with_no_naming_test_is_a_tool_error(self, monkeypatch, capsys, tmp_path):
        with pytest.raises(mp.ToolError, match="no test file names"):
            _run(monkeypatch, capsys, tmp_path, lines={7}, results="", tests=())

    def test_a_run_that_produced_no_mutant_is_a_tool_error(self, monkeypatch, capsys, tmp_path):
        with pytest.raises(mp.ToolError, match="no mutant ran"):
            _run(monkeypatch, capsys, tmp_path, lines={7}, results="")

    @pytest.mark.parametrize(("env", "children"), [(None, "4"), ("2", "2")])
    def test_the_run_uses_the_children_of_the_environment_or_four(
        self, monkeypatch, capsys, tmp_path, env, children
    ):
        if env is None:
            monkeypatch.delenv("MUTATION_CHILDREN", raising=False)
        else:
            monkeypatch.setenv("MUTATION_CHILDREN", env)
        calls = []
        _run(
            monkeypatch,
            capsys,
            tmp_path,
            lines={7},
            results=_results(**{"1": "killed"}),
            calls=calls,
        )
        assert calls[0] == ("run", "--max-children", children, "lilbee.mod.x_plain__mutmut_*")

    def test_at_most_fifty_survivors_are_printed_and_the_end_count_is_the_full_count(
        self, monkeypatch, capsys, tmp_path
    ):
        variants = {n: [f"    total = a + {n}", "    return total * 2"] for n in range(1, 56)}
        code, out = _run(
            monkeypatch,
            capsys,
            tmp_path,
            lines={7},
            variants=variants,
            results=_results(**{str(n): "survived" for n in range(1, 56)}),
        )
        assert code == 1
        assert sum(row.startswith("mutation-pr: lived ") for row in out) == 50
        assert sum(row.startswith("finding: ") for row in out) == 50
        assert out[0] == "mutation-pr: applied=55 killed=0 lived=55 timed_out=0"
        assert out[-1] == "mutation-pr: end count=55 printed=50"


class TestChangeOf:
    def _table(self):
        span = mp.Span(6, 8, 6, "x_plain", "plain", None)
        return {"lilbee.mod.x_plain": (MOD, span)}

    def test_a_function_that_the_change_does_not_hold_is_a_tool_error(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(mp.ToolError, match="names a function that the change does not hold"):
            mp.change_of("lilbee.other.x_f__mutmut_1", self._table(), {})

    def test_a_mutant_that_the_generated_file_lacks_is_a_tool_error(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        _write_generated({1: SWAP_ADD})
        with pytest.raises(mp.ToolError, match="lacks the function of .*mutmut_9"):
            mp.change_of("lilbee.mod.x_plain__mutmut_9", self._table(), {})

    def test_a_mutant_equal_to_its_original_is_a_tool_error(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        _write_generated({1: ["    total = a + b", "    return total * 2"]})
        with pytest.raises(mp.ToolError, match="differs from its original in no line"):
            mp.change_of("lilbee.mod.x_plain__mutmut_1", self._table(), {})

    def test_the_change_holds_the_line_in_the_source_file_and_both_texts(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        _write_generated({3: SWAP_NUM})
        found = mp.change_of("lilbee.mod.x_plain__mutmut_3", self._table(), {})
        assert found == mp.Change(MOD, 8, 8, "return total * 2", "return total * 3")

    def test_an_async_function_of_the_generated_file_is_read_like_a_function(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        path = Path("mutants/src/lilbee/mod.py")
        path.parent.mkdir(parents=True)
        path.write_text(
            "async def x_plain__mutmut_orig(a):\n    return a\n\n"
            "async def x_plain__mutmut_1(a):\n    return a + 1\n",
            encoding="utf-8",
        )
        table = {"lilbee.mod.x_plain": (MOD, mp.Span(1, 2, 1, "x_plain", "plain", None))}
        found = mp.change_of("lilbee.mod.x_plain__mutmut_1", table, {})
        assert (found.first, found.old, found.new) == (2, "return a", "return a + 1")


class TestRerun:
    def _fake(self, monkeypatch, code=None, error=None):
        seen = []

        def fake_run(command, **kwargs):
            seen.append((command, kwargs))
            if error is not None:
                raise error
            return subprocess.CompletedProcess(command, code, b"", b"")

        monkeypatch.setattr(mp.subprocess, "run", fake_run)
        return seen

    def test_a_failing_test_kills_the_mutant_and_the_run_names_the_mutant(self, monkeypatch):
        seen = self._fake(monkeypatch, code=1)
        assert mp.rerun("lilbee.mod.x_f__mutmut_2", ["tests/test_a.py"]) == mp.Status.KILLED
        command, kwargs = seen[0]
        assert command[-3:] == ["-q", "-x", "tests/test_a.py"]
        assert kwargs["cwd"] == "mutants"
        assert kwargs["env"]["MUTANT_UNDER_TEST"] == "lilbee.mod.x_f__mutmut_2"
        assert Path(kwargs["env"]["PYTHONPATH"]).parts[-2:] == ("mutants", "src")

    def test_a_pass_leaves_the_mutant_alive(self, monkeypatch):
        self._fake(monkeypatch, code=0)
        assert mp.rerun("lilbee.mod.x_f__mutmut_2", []) == mp.Status.SURVIVED

    def test_any_other_exit_code_fails_the_run(self, monkeypatch):
        self._fake(monkeypatch, code=2)
        with pytest.raises(mp.ToolError, match="ended with rc 2, not 0 or 1"):
            mp.rerun("lilbee.mod.x_f__mutmut_2", [])

    def test_a_rerun_that_outlasts_its_limit_fails_the_run(self, monkeypatch):
        self._fake(monkeypatch, error=subprocess.TimeoutExpired("pytest", 1))
        with pytest.raises(mp.ToolError, match="outlasted"):
            mp.rerun("lilbee.mod.x_f__mutmut_2", [])


class TestMain:
    def test_a_tool_error_prints_no_end_line_and_exits_non_zero(self, monkeypatch, capsys):
        monkeypatch.setattr(mp.sys, "argv", ["mutation_pr.py", "origin/main"])
        monkeypatch.setattr(mp, "git", lambda *args: "/tmp\n")
        monkeypatch.setattr(mp.os, "chdir", lambda path: None)

        def stop(base):
            raise mp.ToolError("mutmut run exited with 1: boom")

        monkeypatch.setattr(mp, "report", stop)
        assert mp.main() == 1
        out = capsys.readouterr().out
        assert "mutation-pr: error: mutmut run exited with 1" in out
        assert "mutation-pr: end" not in out

    def test_a_missing_base_is_a_usage_error(self, monkeypatch, capsys):
        monkeypatch.setattr(mp.sys, "argv", ["mutation_pr.py"])
        assert mp.main() == 2
        assert "usage:" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "argv",
        [["mutation_pr.py", "a", "b"], ["mutation_pr.py", ""], ["mutation_pr.py", "--no", "a"]],
    )
    def test_an_extra_or_empty_argument_is_a_usage_error(self, monkeypatch, capsys, argv):
        monkeypatch.setattr(mp.sys, "argv", argv)
        assert mp.main() == 2
        assert "usage:" in capsys.readouterr().err

    def test_the_run_starts_in_the_top_of_the_work_tree(self, monkeypatch):
        calls = []
        changed = []
        monkeypatch.setattr(mp.sys, "argv", ["mutation_pr.py", "origin/main"])
        monkeypatch.setattr(mp, "git", lambda *args: calls.append(args) or "/top\n")
        monkeypatch.setattr(mp.os, "chdir", changed.append)
        monkeypatch.setattr(mp, "report", lambda base: 0)
        assert mp.main() == 0
        assert calls == [("rev-parse", "--show-toplevel")]
        assert changed == ["/top"]

    def test_the_targets_flag_prints_the_globs_and_the_unmapped_lines(self, monkeypatch, capsys):
        mapping = mp.Mapping(
            [MOD], 2, ["lilbee.mod.x_f__mutmut_*"], {MOD: {1}}, [f"{MOD}:3-3 module-level -"]
        )
        monkeypatch.setattr(mp.sys, "argv", ["mutation_pr.py", "--targets", "origin/main"])
        monkeypatch.setattr(mp, "git", lambda *args: "/top\n")
        monkeypatch.setattr(mp.os, "chdir", lambda path: None)
        monkeypatch.setattr(mp, "map_changes", lambda base: mapping)
        assert mp.main() == 0
        captured = capsys.readouterr()
        assert captured.out == "lilbee.mod.x_f__mutmut_*\n"
        assert captured.err.splitlines() == [
            "targets=1 changed_hunks=2 unmapped=1",
            f"UNMAPPED {MOD}:3-3 module-level -",
        ]


class TestTestFiles:
    def test_only_tests_that_name_a_changed_module_are_chosen(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        files = {
            "tests/test_names.py": "import lilbee.mod\n",
            "tests/test_from.py": "from lilbee import other, mod\n",
            "tests/test_other.py": "import lilbee.other\n",
            "tests/test_longer.py": "import lilbee.module\n",
            "tests/integration/test_slow.py": "import lilbee.mod\n",
            "tests/helper.py": "import lilbee.mod\n",
        }
        for name, text in files.items():
            Path(name).parent.mkdir(parents=True, exist_ok=True)
            Path(name).write_text(text, encoding="utf-8")
        assert mp.test_files(["src/lilbee/mod.py"]) == [
            "tests/test_from.py",
            "tests/test_names.py",
        ]

    def test_a_package_init_is_named_by_the_package(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        Path("tests").mkdir()
        Path("tests/test_pkg.py").write_text("import lilbee.pkg\n", encoding="utf-8")
        assert mp.test_files(["src/lilbee/pkg/__init__.py"]) == ["tests/test_pkg.py"]


class _WindowsTest:
    """A test file path as Windows shows it: str() has backslashes, as_posix() has slashes."""

    def __init__(self, posix, text):
        self._posix = posix
        self._text = text
        self.parts = tuple(posix.split("/"))

    def __lt__(self, other):
        return self._posix < other._posix

    def __str__(self):
        return self._posix.replace("/", "\\")

    def as_posix(self):
        return self._posix

    def read_text(self, encoding=None, errors=None):
        return self._text


class TestTestFilesOnWindows:
    def test_the_paths_use_slashes_whatever_the_separator_of_the_system(self, monkeypatch):
        found = [
            _WindowsTest("tests/test_b.py", "import lilbee.mod\n"),
            _WindowsTest("tests/sub/test_a.py", "import lilbee.mod\n"),
            _WindowsTest("tests/test_c.py", "import lilbee.other\n"),
        ]

        class FakePath:
            def __init__(self, name):
                assert name == "tests"

            def rglob(self, pattern):
                return found

        monkeypatch.setattr(mp, "Path", FakePath)
        assert mp.test_files(["src/lilbee/mod.py"]) == ["tests/sub/test_a.py", "tests/test_b.py"]


class TestTrackedRoots:
    def test_roots_are_the_tracked_top_level_paths_without_src_and_tests(self, monkeypatch):
        listing = "src/a.py\0tests/t.py\0Makefile\0docs/a.md\0docs/b/c.md\0pyproject.toml\0"
        monkeypatch.setattr(mp, "git", lambda *args: listing if args == ("ls-files", "-z") else "")
        assert mp.tracked_roots() == ["Makefile", "docs/", "pyproject.toml"]


class TestWriteSettings:
    def test_the_settings_file_has_the_roots_the_deselects_and_the_tests(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(mp, "tracked_roots", lambda: ["Makefile", "docs/"])
        mp.write_settings(["tests/test_a.py", "tests/test_b.py"])
        reference = "tests/test_settings_reference.py"
        expected = [
            "[mutmut]",
            "source_paths=",
            "    src/lilbee/",
            "also_copy=",
            "    Makefile",
            "    docs/",
            "pytest_add_cli_args=",
            "    -p",
            "    no:cacheprovider",
            "    -q",
            "    --deselect",
            f"    {reference}::TestReferenceIsCurrent::test_committed_file_matches_the_generator",
            "    --deselect",
            f"    {reference}::TestGeneratedFileIsMachineIndependent",
            "    --deselect",
            f"    {reference}::TestEnvironmentOnlyVariables",
            "    --deselect",
            "    tests/test_placement_properties.py",
            "    --deselect",
            "    tests/test_config_startup_gap.py"
            "::test_the_default_path_takes_a_write_made_before_the_product_started",
            "pytest_add_cli_args_test_selection=",
            "    tests/test_a.py",
            "    tests/test_b.py",
            "mutate_only_covered_lines=false",
        ]
        assert Path("setup.cfg").read_text(encoding="utf-8").splitlines() == expected


class TestModuleOf:
    @pytest.mark.parametrize(
        ("path", "module"),
        [
            ("src/lilbee/a/b.py", "lilbee.a.b"),
            ("src/lilbee/pkg/__init__.py", "lilbee.pkg"),
        ],
    )
    def test_a_path_is_a_dotted_module_and_a_package_init_is_the_package(self, path, module):
        assert mp.module_of(path) == module


class TestGit:
    def test_a_failed_git_command_is_a_tool_error_with_its_message(self, monkeypatch):
        monkeypatch.setattr(
            mp.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess(args, 128, "", "bad ref\n"),
        )
        with pytest.raises(mp.ToolError, match="git merge-base origin/main failed: bad ref"):
            mp.git("merge-base", "origin/main", "HEAD")

    def test_a_git_command_returns_its_output(self, monkeypatch):
        monkeypatch.setattr(
            mp.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "out\n", ""),
        )
        assert mp.git("rev-parse", "HEAD") == "out\n"


class TestMutmutCall:
    def _fake(self, monkeypatch, code, out, err=""):
        monkeypatch.setattr(mp.shutil, "which", lambda name: "/bin/mutmut")
        monkeypatch.setattr(
            mp.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess(args, code, out, err),
        )

    def test_mutmut_off_the_path_is_a_tool_error(self, monkeypatch):
        monkeypatch.setattr(mp.shutil, "which", lambda name: None)
        with pytest.raises(mp.ToolError, match="mutmut is not on the path"):
            mp.mutmut("run")

    def test_a_failed_mutmut_command_is_a_tool_error_with_its_output(self, monkeypatch):
        self._fake(monkeypatch, 3, "out\n", "boom\n")
        with pytest.raises(mp.ToolError, match=r"mutmut run exited with 3: out \| boom"):
            mp.mutmut("run")

    def test_a_run_that_dies_in_the_stats_phase_says_so_with_its_exit_code(self, monkeypatch):
        self._fake(monkeypatch, 1, "Running stats\r\x1b[2K", "")
        with pytest.raises(mp.ToolError, match="stats run ended with rc 1"):
            mp.mutmut("run")

    def test_a_run_that_dies_after_the_stats_phase_is_a_plain_failure(self, monkeypatch):
        self._fake(monkeypatch, 1, "Running stats\n12/50 3.1 mutations/second\n", "")
        with pytest.raises(mp.ToolError, match="mutmut run exited with 1"):
            mp.mutmut("run")

    def test_a_failed_results_command_is_never_a_stats_failure(self, monkeypatch):
        self._fake(monkeypatch, 1, "Running stats\n", "")
        with pytest.raises(mp.ToolError, match="mutmut results exited with 1"):
            mp.mutmut("results")

    def test_a_mutmut_command_returns_its_result(self, monkeypatch):
        monkeypatch.setattr(mp.shutil, "which", lambda name: "/bin/mutmut")
        seen = []

        def fake_run(*args, **kwargs):
            seen.append(args[0])
            return subprocess.CompletedProcess(args, 0, "fine\n", "")

        monkeypatch.setattr(mp.subprocess, "run", fake_run)
        assert mp.mutmut("results", "--all", "true").stdout == "fine\n"
        assert seen == [["/bin/mutmut", "results", "--all", "true"]]
