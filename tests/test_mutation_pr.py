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
            ("x = f(a)", "x = None", "NONE_VALUE"),
            ("if a and b:", "if a or b:", "BOOLEAN_OPERATOR"),
            ("return True", "return False", "BOOLEAN_CONSTANT"),
            ("if a:", "if not a:", "NEGATION_ADDED"),
            ("if not a:", "if a:", "NEGATION_REMOVED"),
            ("if a == b:", "if a != b:", "COMPARISON"),
            ("return a + b", "return a - b", "ARITHMETIC"),
            ('x = "a"', 'x = "XXaXX"', "STRING"),
            ("x = 1", "x = 2", "NUMBER"),
            ("f(a)", "g(a)", "MUTATION"),
        ],
    )
    def test_names_the_change(self, old, new, label):
        assert mp.classify(old, new) == label


def _run(monkeypatch, capsys, *, lines, results, show=SHOW, tests=("tests/test_mod.py",)):
    """Run the report with git and mutmut faked. Returns (exit code, printed lines)."""
    monkeypatch.setattr(mp, "changed_lines", lambda base: lines)
    monkeypatch.setattr(
        mp, "pick_globs", lambda found: ["lilbee.mod.x_plain__mutmut_*"] if found else []
    )
    monkeypatch.setattr(mp, "test_files", lambda paths: list(tests))
    monkeypatch.setattr(mp, "write_settings", lambda found: None)
    monkeypatch.setattr(
        mp, "span_table", lambda paths: {"lilbee.mod.x_plain": ("src/lilbee/mod.py", 6, 7)}
    )
    monkeypatch.setattr(mp.Path, "read_text", lambda self, encoding=None: SOURCE)

    def fake_mutmut(*args, check=True):
        if args[0] == "show":
            return subprocess.CompletedProcess(args, 0, show, "")
        if args[0] == "results":
            return subprocess.CompletedProcess(args, 0, results, "")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(mp, "mutmut", fake_mutmut)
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

    def test_a_survivor_on_a_line_the_change_left_alone_is_not_a_finding(self, monkeypatch, capsys):
        code, out = _run(
            monkeypatch,
            capsys,
            lines={"src/lilbee/mod.py": [6]},
            results=_results(**{"1": "killed", "2": "survived"}),
        )
        assert code == 0
        assert out == [
            "mutation-pr: applied=1 killed=1 lived=0 timed_out=0",
            "mutation-pr: end count=0 printed=0",
        ]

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
            "finding: src/lilbee/mod.py:7: a mutant lived: ARITHMETIC",
            "mutation-pr: lived src/lilbee/mod.py:7 ARITHMETIC",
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
        assert mp.where("lilbee.mod.x_f__mutmut_1", table) == ("src/lilbee/mod.py", 6, "ARITHMETIC")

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
