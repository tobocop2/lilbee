"""Tests for ``scripts/mutation_pr.py``, the log writer behind ``make mutation-pr``.

The script lives outside the ``lilbee`` package, so it is loaded by path. mutmut and git are
replaced by fakes: the tests pin the log format and the exit codes, not the mutating.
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


def plain(a, b):
    return a + b


@property
def decorated():
    return 1


class Box:
    @staticmethod
    def make():
        return 2

    def size(self):
        return 3
'''

SHOW = """\
# lilbee.mod.x_plain__mutmut_1: survived
--- src/lilbee/mod.py
+++ src/lilbee/mod.py
@@ -1,3 +1,3 @@
 def plain(a, b):
-    return a + b
+    return a - b
"""

TWO_LINED = "def plain(a, b):\n    y = a + b\n    y = a - b\n"
ON_LINE_2 = "--- a\n+++ b\n@@ -1,2 +1,2 @@\n def plain(a, b):\n-    y = a + b\n+    y = a - b\n"
ON_LINE_3 = (
    "--- a\n+++ b\n@@ -1,3 +1,3 @@\n"
    " def plain(a, b):\n     y = a + b\n-    y = a - b\n+    y = a + b\n"
)


class TestSpans:
    def test_names_follow_mutmut_and_decorated_functions_are_skipped(self):
        found = {name: mutated for _, _, name, mutated in mp.spans(ast.parse(SOURCE))}
        assert found == {
            "x_plain": True,
            "x_decorated": False,
            f"x{mp.BAR}Box{mp.BAR}make": True,
            f"x{mp.BAR}Box{mp.BAR}size": True,
        }

    def test_a_method_of_a_nested_class_is_not_mutated(self):
        tree = ast.parse("class A:\n    class B:\n        def f(self):\n            return 1\n")
        assert [mutated for *_, mutated in mp.spans(tree)] == [False]


class TestPickGlobs:
    def test_only_functions_that_hold_a_changed_line_are_selected(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        Path("src/lilbee").mkdir(parents=True)
        Path("src/lilbee/mod.py").write_text(SOURCE, encoding="utf-8")
        picked = mp.pick_globs({"src/lilbee/mod.py": [7, 3]})
        assert picked == ["lilbee.mod.x_plain__mutmut_*"]

    def test_a_deleted_file_selects_nothing(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert mp.pick_globs({"src/lilbee/gone.py": [1]}) == []


class TestParseShow:
    def test_reads_the_hunk_start_the_context_and_the_changed_lines(self):
        assert mp.parse_show(SHOW) == (1, 1, ["    return a + b"], ["    return a - b"])


class TestClassify:
    @pytest.mark.parametrize(
        ("old", "new", "label"),
        [
            ("if a in b:", "if a not in b:", "operator_keywords"),
            ("if a is None:", "if a is not None:", "operator_keywords"),
            ("if a not in b:", "if a in b:", "operator_keywords"),
            ("if a is not None:", "if a is None:", "operator_keywords"),
            ("break", "return", "operator_keywords"),
            ("continue", "break", "operator_keywords"),
            ("f = lambda: a + 1", "f = lambda: None", "operator_lambda"),
            ("n += 1", "n = 1", "operator_augmented_assignment"),
            ("n += 1", "n -= 1", "operator_swap_op"),
            ("return -n", "return +n", "operator_swap_op"),
            ("if a and b:", "if a or b:", "operator_swap_op"),
            ("if a == b:", "if a != b:", "operator_swap_op"),
            ("if a < b:", "if a <= b:", "operator_swap_op"),
            ("return a + b", "return a - b", "operator_swap_op"),
            ("return True", "return False", "operator_name"),
            ("x = deepcopy(y)", "x = copy(y)", "operator_name"),
            ("x = 1", "x = 2", "operator_number"),
            ('x = "a"', 'x = "XXaXX"', "operator_string"),
            ('x = "Abc"', 'x = "abc"', "operator_string"),
            ("s = d.lower()", "s = d.upper()", "operator_symmetric_string_methods_swap"),
            (
                "parts = s.split(sep)",
                "parts = s.rsplit(sep)",
                "operator_unsymmetrical_string_methods_swap",
            ),
            ("d = dict(a=b)", "d = dict(aXX=b)", "operator_dict_arguments"),
            ("y = a if c else b", "y = a if (c) and False else b", "operator_if_exp"),
            ("if not a:", "if a:", "operator_remove_unary_ops"),
            ("return -n", "return n", "operator_remove_unary_ops"),
            ("x = f(a)", "x = None", "operator_assignment"),
            ("x = None", 'x = ""', "operator_assignment"),
            ("f(a, b)", "f(a)", "operator_arg_removal"),
            ("f(a, b)", "f(None, b)", "operator_arg_removal"),
            ("f(a)", "g(a)", "MUTATION"),
            ("if a:", "if not a:", "MUTATION"),
        ],
    )
    def test_names_the_mutmut_operator(self, old, new, label):
        assert mp.classify(old, new) == label


def _run(
    monkeypatch,
    capsys,
    *,
    lines,
    results,
    show=SHOW,
    shows=None,
    table=None,
    source=SOURCE,
    tests=("tests/test_mod.py",),
    calls=None,
    rmtree=None,
):
    """Run the report with git and mutmut faked. Returns (exit code, printed lines)."""
    monkeypatch.setattr(mp, "changed_lines", lambda base: lines)
    monkeypatch.setattr(
        mp, "pick_globs", lambda found: ["lilbee.mod.x_plain__mutmut_*"] if found else []
    )
    monkeypatch.setattr(mp, "test_files", lambda paths: list(tests))
    monkeypatch.setattr(mp, "write_settings", lambda found: None)
    monkeypatch.setattr(
        mp,
        "span_table",
        lambda paths: table or {"lilbee.mod.x_plain": ("src/lilbee/mod.py", 6, 7)},
    )
    monkeypatch.setattr(mp.Path, "read_text", lambda self, encoding=None: source)

    def fake_mutmut(*args, check=True):
        if calls is not None:
            calls.append(args)
        if args[0] == "show":
            text = (shows or {}).get(args[1].rpartition("__mutmut_")[2], show)
            return subprocess.CompletedProcess(args, 0, text, "")
        if args[0] == "results":
            return subprocess.CompletedProcess(args, 0, results, "")
        return subprocess.CompletedProcess(args, 0, "", "")

    def quiet_rmtree(path, ignore_errors=False):
        return None

    monkeypatch.setattr(mp, "mutmut", fake_mutmut)
    monkeypatch.setattr(mp.shutil, "rmtree", rmtree or quiet_rmtree)
    code = mp.report("origin/main")
    return code, capsys.readouterr().out.splitlines()


def _results(**names):
    return "".join(f"    lilbee.mod.x_plain__mutmut_{n}: {status}\n" for n, status in names.items())


class TestReport:
    def test_no_python_change_is_not_applicable(self, monkeypatch, capsys):
        code, out = _run(monkeypatch, capsys, lines={}, results="")
        assert code == 0
        assert out[0].startswith("mutation-pr: not applicable: ")
        assert out[-1] == "mutation-pr: end count=0 printed=0"

    def test_a_change_outside_every_function_has_no_candidate(self, monkeypatch, capsys):
        monkeypatch.setattr(mp, "changed_lines", lambda base: {"src/lilbee/mod.py": [3]})
        monkeypatch.setattr(mp, "pick_globs", lambda found: [])
        assert mp.report("origin/main") == 0
        out = capsys.readouterr().out.splitlines()
        assert out[0].startswith("mutation-pr: no candidate: ")
        assert out[-1] == "mutation-pr: end count=0 printed=0"

    def test_killed_mutants_pass_with_an_empty_end_line(self, monkeypatch, capsys):
        code, out = _run(
            monkeypatch,
            capsys,
            lines={"src/lilbee/mod.py": [7]},
            results=_results(**{"1": "killed", "2": "killed", "3": "timeout"}),
        )
        assert code == 0
        assert out == [
            "mutation-pr: applied=3 killed=2 lived=0 timed_out=1",
            "mutation-pr: end count=0 printed=0",
        ]

    def test_a_run_whose_mutants_all_sit_off_the_changed_lines_is_a_tool_error(
        self, monkeypatch, capsys
    ):
        with pytest.raises(mp.ToolError, match="no mutant ran"):
            _run(
                monkeypatch,
                capsys,
                lines={"src/lilbee/mod.py": [6]},
                results=_results(**{"1": "killed", "2": "survived"}),
            )

    def test_only_the_mutants_on_changed_lines_count_in_every_count(self, monkeypatch, capsys):
        code, out = _run(
            monkeypatch,
            capsys,
            lines={"src/lilbee/mod.py": [2]},
            results=_results(**{"1": "killed", "2": "killed", "3": "timeout", "4": "survived"}),
            shows={"1": ON_LINE_2, "2": ON_LINE_3, "3": ON_LINE_3, "4": ON_LINE_2},
            table={"lilbee.mod.x_plain": ("src/lilbee/mod.py", 1, 3)},
            source=TWO_LINED,
        )
        assert code == 1
        assert out == [
            "mutation-pr: applied=2 killed=1 lived=1 timed_out=0",
            "finding: src/lilbee/mod.py:2: a mutant lived: operator_swap_op",
            "mutation-pr: lived src/lilbee/mod.py:2 operator_swap_op",
            "mutation-pr: end count=1 printed=1",
        ]

    def test_a_run_where_every_mutant_timed_out_is_a_tool_error(self, monkeypatch, capsys):
        with pytest.raises(mp.ToolError, match="no test killed a mutant"):
            _run(
                monkeypatch,
                capsys,
                lines={"src/lilbee/mod.py": [7]},
                results=_results(**{"1": "timeout", "2": "timeout"}),
            )

    def test_the_run_drops_the_results_cache_before_any_mutant_runs(self, monkeypatch, capsys):
        events = []

        def fake_rmtree(path, ignore_errors=False):
            events.append(("rmtree", path, ignore_errors))

        monkeypatch.delenv("MUTATION_CHILDREN", raising=False)
        _run(
            monkeypatch,
            capsys,
            lines={"src/lilbee/mod.py": [7]},
            results=_results(**{"1": "killed"}),
            calls=events,
            rmtree=fake_rmtree,
        )
        assert events[0] == ("rmtree", "mutants", True)
        assert events[1] == ("run", "--max-children", "4", "lilbee.mod.x_plain__mutmut_*")

    def test_a_lived_mutant_prints_two_lines_and_fails(self, monkeypatch, capsys):
        code, out = _run(
            monkeypatch,
            capsys,
            lines={"src/lilbee/mod.py": [7]},
            results=_results(**{"1": "killed", "2": "survived"}),
        )
        assert code == 1
        assert out == [
            "mutation-pr: applied=2 killed=1 lived=1 timed_out=0",
            "finding: src/lilbee/mod.py:7: a mutant lived: operator_swap_op",
            "mutation-pr: lived src/lilbee/mod.py:7 operator_swap_op",
            "mutation-pr: end count=1 printed=1",
        ]

    @pytest.mark.parametrize("status", ["no tests", "suspicious"])
    def test_a_mutant_that_no_test_killed_counts_as_lived(self, monkeypatch, capsys, status):
        code, out = _run(
            monkeypatch,
            capsys,
            lines={"src/lilbee/mod.py": [7]},
            results=_results(**{"1": "killed", "2": status}),
        )
        assert code == 1
        assert out[0] == "mutation-pr: applied=2 killed=1 lived=1 timed_out=0"

    def test_the_log_is_valid_for_each_line_form(self, monkeypatch, capsys):
        _, out = _run(
            monkeypatch,
            capsys,
            lines={"src/lilbee/mod.py": [7]},
            results=_results(**{"1": "survived"}),
        )
        ends = [row for row in out if row.startswith("mutation-pr:")]
        assert re.fullmatch(r"mutation-pr: end count=\d{1,9} printed=\d{1,9}", ends[-1])
        printed = sum(row.startswith("mutation-pr: lived ") for row in out)
        assert ends[-1] == f"mutation-pr: end count=1 printed={printed}"

    def test_a_mutant_that_no_run_judged_is_a_tool_error(self, monkeypatch, capsys):
        with pytest.raises(mp.ToolError, match="not checked"):
            _run(
                monkeypatch,
                capsys,
                lines={"src/lilbee/mod.py": [7]},
                results=_results(**{"1": "killed", "2": "not checked"}),
            )

    def test_a_change_with_no_naming_test_is_a_tool_error(self, monkeypatch, capsys):
        with pytest.raises(mp.ToolError, match="no test file names"):
            _run(monkeypatch, capsys, lines={"src/lilbee/mod.py": [7]}, results="", tests=())

    def test_a_run_that_applied_nothing_is_a_tool_error(self, monkeypatch, capsys):
        with pytest.raises(mp.ToolError, match="no mutant ran"):
            _run(monkeypatch, capsys, lines={"src/lilbee/mod.py": [7]}, results="")


class TestWhere:
    def test_the_line_counts_the_context_before_the_change(self, monkeypatch):
        """Two lines read the same, so only the hunk offset tells which one the mutant changed."""
        source = "x = 0\n\n\ndef f(a, b):\n    y = a + b\n    y = a + b\n    return y\n"
        show = (
            "--- a\n+++ a\n@@ -1,4 +1,4 @@\n"
            " def f(a, b):\n     y = a + b\n-    y = a + b\n+    y = a - b\n     return y\n"
        )
        monkeypatch.setattr(mp.Path, "read_text", lambda self, encoding=None: source)
        monkeypatch.setattr(
            mp, "mutmut", lambda *args: subprocess.CompletedProcess(args, 0, show, "")
        )
        table = {"lilbee.mod.x_f": ("src/lilbee/mod.py", 4, 7)}
        assert mp.where("lilbee.mod.x_f__mutmut_1", table) == (
            "src/lilbee/mod.py",
            6,
            "operator_swap_op",
        )

    def test_a_diff_with_no_changed_line_is_a_tool_error(self, monkeypatch):
        monkeypatch.setattr(mp.Path, "read_text", lambda self, encoding=None: SOURCE)
        monkeypatch.setattr(
            mp, "mutmut", lambda *args: subprocess.CompletedProcess(args, 0, "", "")
        )
        with pytest.raises(mp.ToolError, match="no changed line"):
            mp.where("lilbee.mod.x_plain__mutmut_1", {"lilbee.mod.x_plain": ("p.py", 6, 7)})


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

    @pytest.mark.parametrize("argv", [["mutation_pr.py", "a", "b"], ["mutation_pr.py", ""]])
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


DIFF_HEAD = "diff --git a/src/lilbee/a.py b/src/lilbee/a.py\n--- a/src/lilbee/a.py\n"


def _changed(monkeypatch, diff, others=""):
    """Run changed_lines on a canned `git diff -U0` text. Returns (lines, the git calls)."""
    calls = []

    def fake_git(*args):
        calls.append(args)
        if args[0] == "merge-base":
            return "abc123\n"
        if args[0] == "ls-files":
            return others
        return diff

    monkeypatch.setattr(mp, "git", fake_git)
    return mp.changed_lines("origin/main"), calls


class TestChangedLines:
    def test_the_diff_is_read_with_no_context_and_the_untracked_are_listed(self, monkeypatch):
        _, calls = _changed(monkeypatch, "")
        assert calls == [
            ("merge-base", "origin/main", "HEAD"),
            ("diff", "-U0", "--no-color", "--no-renames", "abc123", "--", "src/lilbee"),
            ("ls-files", "--others", "--exclude-standard", "-z", "--", "src/lilbee"),
        ]

    def test_an_untracked_module_is_new_in_full_and_a_non_py_file_is_not(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        Path("src/lilbee").mkdir(parents=True)
        Path("src/lilbee/new.py").write_text("def f():\n    return 1\n", encoding="utf-8")
        listing = "src/lilbee/new.py\0src/lilbee/notes.txt\0"
        found, _ = _changed(monkeypatch, "", others=listing)
        assert found == {"src/lilbee/new.py": [1, 2]}

    def test_a_hunk_marks_each_line_it_adds(self, monkeypatch):
        diff = DIFF_HEAD + "+++ b/src/lilbee/a.py\n@@ -20,0 +21,3 @@\n"
        found, _ = _changed(monkeypatch, diff)
        assert found == {"src/lilbee/a.py": [21, 22, 23]}

    def test_a_pure_deletion_hunk_marks_the_line_it_sits_on(self, monkeypatch):
        diff = DIFF_HEAD + "+++ b/src/lilbee/a.py\n@@ -10,2 +9,0 @@\n"
        found, _ = _changed(monkeypatch, diff)
        assert found == {"src/lilbee/a.py": [9]}

    def test_a_one_line_hunk_with_no_count_is_one_line(self, monkeypatch):
        diff = DIFF_HEAD + "+++ b/src/lilbee/a.py\n@@ -3 +3 @@ def f():\n"
        found, _ = _changed(monkeypatch, diff)
        assert found == {"src/lilbee/a.py": [3]}

    def test_the_hunks_of_one_file_add_up_and_files_stay_apart(self, monkeypatch):
        diff = (
            DIFF_HEAD
            + "+++ b/src/lilbee/a.py\n@@ -3 +3 @@\n@@ -9,0 +10,2 @@\n"
            + "--- /dev/null\n+++ b/src/lilbee/new.py\n@@ -0,0 +1,2 @@\n"
        )
        found, _ = _changed(monkeypatch, diff)
        assert found == {"src/lilbee/a.py": [3, 10, 11], "src/lilbee/new.py": [1, 2]}

    def test_a_non_python_file_is_not_a_candidate(self, monkeypatch):
        diff = "--- a/src/lilbee/data.txt\n+++ b/src/lilbee/data.txt\n@@ -1 +1 @@\n"
        found, _ = _changed(monkeypatch, diff)
        assert found == {}

    def test_a_deleted_file_has_no_lines(self, monkeypatch):
        diff = "--- a/src/lilbee/gone.py\n+++ /dev/null\n@@ -1,5 +0,0 @@\n"
        found, _ = _changed(monkeypatch, diff)
        assert found == {}

    def test_a_path_without_the_new_side_prefix_is_ignored(self, monkeypatch):
        diff = "--- a/src/lilbee/odd.py\n+++ c/src/lilbee/odd.py\n@@ -1 +1 @@\n"
        found, _ = _changed(monkeypatch, diff)
        assert found == {}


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
    def test_the_settings_file_holds_the_roots_and_the_tests(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(mp, "tracked_roots", lambda: ["Makefile", "docs/"])
        mp.write_settings(["tests/test_a.py", "tests/test_b.py"])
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
            "pytest_add_cli_args_test_selection=",
            "    tests/test_a.py",
            "    tests/test_b.py",
            "mutate_only_covered_lines=false",
        ]
        assert Path("setup.cfg").read_text(encoding="utf-8").splitlines() == expected


class TestCleanCache:
    def test_a_missing_cache_directory_is_not_an_error(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        mp.clean_cache()
        assert not Path("mutants").exists()

    def test_an_existing_cache_directory_is_removed(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        Path("mutants/src/lilbee").mkdir(parents=True)
        Path("mutants/src/lilbee/mod.py").write_text("x = 1\n", encoding="utf-8")
        mp.clean_cache()
        assert not Path("mutants").exists()


class TestSpanLines:
    def test_a_decorated_method_starts_on_its_decorator_line(self):
        tree = ast.parse("class A:\n    @staticmethod\n    def make():\n        return 2\n")
        assert [(first, last) for first, last, *_ in mp.spans(tree)] == [(2, 4)]


class TestWhereLine:
    SOURCE = "x = 0\n\n\ndef f(a, b):\n    y = a + b\n    t = 0\n    y = a + b\n    return y\n"

    def _where(self, monkeypatch, source, show, first, last):
        monkeypatch.setattr(mp.Path, "read_text", lambda self, encoding=None: source)
        monkeypatch.setattr(
            mp, "mutmut", lambda *args: subprocess.CompletedProcess(args, 0, show, "")
        )
        table = {"lilbee.mod.x_f": ("src/lilbee/mod.py", first, last)}
        return mp.where("lilbee.mod.x_f__mutmut_1", table)

    def test_the_hunk_start_counts_from_the_first_line_of_the_function(self, monkeypatch):
        """Lines 5 and 7 read the same, so only the hunk start tells which one changed."""
        show = "--- a\n+++ a\n@@ -4 +4 @@\n-    y = a + b\n+    y = a - b\n"
        found = self._where(monkeypatch, self.SOURCE, show, 4, 8)
        assert found == ("src/lilbee/mod.py", 7, "operator_swap_op")

    def test_a_line_that_does_not_read_the_same_is_found_by_its_text(self, monkeypatch):
        source = "def f():\n    a = 1\n    return a\n"
        show = "--- a\n+++ a\n@@ -1 +1 @@\n-    return a\n+    return b\n"
        found = self._where(monkeypatch, source, show, 1, 3)
        assert found[1] == 3

    def test_a_line_with_no_match_keeps_the_computed_line(self, monkeypatch):
        source = "def f():\n    a = 1\n    return a\n"
        show = "--- a\n+++ a\n@@ -2 +2 @@\n-    nothing\n+    other\n"
        found = self._where(monkeypatch, source, show, 1, 3)
        assert found[1] == 2


class TestCap:
    def test_at_most_fifty_survivors_are_printed_and_the_end_count_is_the_full_count(
        self, monkeypatch, capsys
    ):
        names = {str(n): "survived" for n in range(1, 56)}
        code, out = _run(
            monkeypatch, capsys, lines={"src/lilbee/mod.py": [7]}, results=_results(**names)
        )
        assert code == 1
        assert sum(row.startswith("mutation-pr: lived ") for row in out) == 50
        assert sum(row.startswith("finding: ") for row in out) == 50
        assert out[0] == "mutation-pr: applied=55 killed=0 lived=55 timed_out=0"
        assert out[-1] == "mutation-pr: end count=55 printed=50"


class TestStatuses:
    @pytest.mark.parametrize("status", ["check was interrupted by user", "skipped"])
    def test_a_mutant_that_no_run_judged_is_a_tool_error_naming_the_status(
        self, monkeypatch, capsys, status
    ):
        with pytest.raises(mp.ToolError, match=status):
            _run(
                monkeypatch,
                capsys,
                lines={"src/lilbee/mod.py": [7]},
                results=_results(**{"1": "killed", "2": status}),
            )

    @pytest.mark.parametrize("status", ["segfault", "caught by type check"])
    def test_a_crash_or_a_type_error_kills_the_mutant(self, monkeypatch, capsys, status):
        code, out = _run(
            monkeypatch,
            capsys,
            lines={"src/lilbee/mod.py": [7]},
            results=_results(**{"1": status, "2": "survived"}),
        )
        assert code == 1
        assert out[0] == "mutation-pr: applied=2 killed=1 lived=1 timed_out=0"

    def test_a_mutant_outside_the_selected_globs_is_not_counted(self, monkeypatch, capsys):
        outside = "    lilbee.other.x_other__mutmut_1: survived\n"
        outside += "    lilbee.other.x_other__mutmut_2: skipped\n"
        code, out = _run(
            monkeypatch,
            capsys,
            lines={"src/lilbee/mod.py": [7]},
            results=_results(**{"1": "killed"}) + outside,
        )
        assert code == 0
        assert out == [
            "mutation-pr: applied=1 killed=1 lived=0 timed_out=0",
            "mutation-pr: end count=0 printed=0",
        ]


class TestPickBounds:
    def test_a_change_on_the_first_line_of_a_function_selects_it(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        Path("src/lilbee").mkdir(parents=True)
        Path("src/lilbee/mod.py").write_text(SOURCE, encoding="utf-8")
        assert mp.pick_globs({"src/lilbee/mod.py": [6]}) == ["lilbee.mod.x_plain__mutmut_*"]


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
    def test_mutmut_off_the_path_is_a_tool_error(self, monkeypatch):
        monkeypatch.setattr(mp.shutil, "which", lambda name: None)
        with pytest.raises(mp.ToolError, match="mutmut is not on the path"):
            mp.mutmut("run")

    def test_a_failed_mutmut_command_is_a_tool_error_with_its_output(self, monkeypatch):
        monkeypatch.setattr(mp.shutil, "which", lambda name: "/bin/mutmut")
        monkeypatch.setattr(
            mp.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess(args, 3, "out\n", "boom\n"),
        )
        with pytest.raises(mp.ToolError, match=r"mutmut run exited with 3: out \| boom"):
            mp.mutmut("run")

    def test_a_mutmut_command_returns_its_result(self, monkeypatch):
        monkeypatch.setattr(mp.shutil, "which", lambda name: "/bin/mutmut")
        seen = []

        def fake_run(*args, **kwargs):
            seen.append(args[0])
            return subprocess.CompletedProcess(args, 0, "fine\n", "")

        monkeypatch.setattr(mp.subprocess, "run", fake_run)
        assert mp.mutmut("results", "--all", "true").stdout == "fine\n"
        assert seen == [["/bin/mutmut", "results", "--all", "true"]]


class TestChildren:
    @pytest.mark.parametrize(("env", "children"), [(None, "4"), ("2", "2")])
    def test_the_run_uses_the_children_of_the_environment_or_four(
        self, monkeypatch, capsys, env, children
    ):
        if env is None:
            monkeypatch.delenv("MUTATION_CHILDREN", raising=False)
        else:
            monkeypatch.setenv("MUTATION_CHILDREN", env)
        calls = []
        _run(
            monkeypatch,
            capsys,
            lines={"src/lilbee/mod.py": [7]},
            results=_results(**{"1": "killed"}),
            calls=calls,
        )
        assert calls[0] == ("run", "--max-children", children, "lilbee.mod.x_plain__mutmut_*")
