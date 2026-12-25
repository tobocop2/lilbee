"""The executable leaves out each listed package, and only then skips its licence text."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

import pytest
import yaml

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_COLLECT = _ROOT / "tools/wheel-build/collect_python_licences.py"
_CHECK = _ROOT / "tools/qa/assert_executable_notices.py"
_BUILD = _ROOT / "tools/wheel-build/build_lilbee_binary.sh"
_WORKFLOWS = _ROOT / ".github/workflows"
_LIST = _ROOT / "packaging/lilbee-executable/excluded-packages.txt"
_LGPL = "GNU LESSER GENERAL PUBLIC LICENSE\nVersion 2.1, February 1999\n"
# The idle licence of pywin32 names the GPL without holding its text.
_IDLE = "Material previously distributed under the GNU General Public License (GPL), the law\n"
_REPORT = "build/nuitka-report.xml"

_spec = importlib.util.spec_from_file_location(_CHECK.stem, _CHECK)
assert _spec is not None and _spec.loader is not None
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def _distribution(site: pathlib.Path, name: str, texts: dict[str, str]) -> None:
    dist = site / f"{name}-1.0.dist-info"
    (dist / "licenses").mkdir(parents=True)
    (dist / "METADATA").write_text(f"Name: {name}\nLicense: PSF\n", encoding="utf-8")
    for path, text in texts.items():
        target = dist / "licenses" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def _collect(
    tmp: pathlib.Path, packages: dict[str, dict[str, str]], *options: str
) -> subprocess.CompletedProcess[str]:
    site = tmp / "python" / "site-packages"
    site.mkdir(parents=True)
    (site.parent / "LICENSE.txt").write_text(
        "PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2\n", encoding="utf-8"
    )
    for name, texts in packages.items():
        _distribution(site, name, texts)
    return subprocess.run(
        [
            sys.executable,
            "-I",
            str(_COLLECT),
            *options,
            str(site),
            str(tmp / "out"),
            str(tmp / "t"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


_PYWIN32 = {"adodbapi/license.txt": _LGPL, "pythonwin/pywin/idle/LICENSE.txt": _IDLE}


def test_the_licence_text_of_a_package_that_is_left_out_is_not_collected(
    tmp_path: pathlib.Path,
) -> None:
    done = _collect(tmp_path, {"pywin32": _PYWIN32}, "--without", str(_LIST))

    assert done.returncode == 0, done.stderr
    copied = tmp_path / "out" / "pywin32-1.0"
    assert (copied / "pythonwin/pywin/idle/LICENSE.txt").read_text(encoding="utf-8") == _IDLE
    assert not (copied / "adodbapi").exists()


def test_the_reader_stops_on_the_same_text_when_the_package_is_not_left_out(
    tmp_path: pathlib.Path,
) -> None:
    done = _collect(tmp_path, {"pywin32": _PYWIN32})

    assert done.returncode == 1
    assert "pywin32-1.0: licenses/adodbapi/license.txt holds a GNU licence text" in done.stderr


@pytest.mark.parametrize(
    ("distribution", "path"),
    [("pywin32", "win32/License.txt"), ("other", "adodbapi/license.txt")],
    ids=["another-text-of-the-same-distribution", "same-folder-of-another-distribution"],
)
def test_any_other_gnu_text_still_stops_the_reader(
    tmp_path: pathlib.Path, distribution: str, path: str
) -> None:
    packages = {"pywin32": dict(_PYWIN32)}
    packages.setdefault(distribution, {})[path] = _LGPL

    done = _collect(tmp_path, packages, "--without", str(_LIST))

    assert done.returncode == 1
    assert f"{distribution}-1.0: licenses/{path} holds a GNU" in done.stderr


def _built(tmp: pathlib.Path, *modules: str, files: tuple[str, ...] = ()) -> list[str]:
    """The checker's arguments for a tree with *files* and a report that names *modules*."""
    tree = tmp / "dist" / "__main__.dist"
    base = tree / "lilbee" / "third_party"
    base.mkdir(parents=True)
    (base / "NOTICES.txt").write_text("heading\n", encoding="utf-8")
    for name in files:
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text("x", encoding="utf-8")
    nodes = "".join(f'<module name="{name}" kind="PythonModule"/>' for name in modules)
    report = tmp / "report.xml"
    report.write_text(
        f"<nuitka-compilation-report>{nodes}</nuitka-compilation-report>", encoding="utf-8"
    )
    site = tmp / "site"
    (site / "pywin32-1.0.dist-info").mkdir(parents=True)
    return ["--without", str(_LIST), "--report", str(report), str(tree), str(site)]


def _refusals(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit) as stopped:
        check.main(argv)
    assert stopped.value.code == 1
    return capsys.readouterr().err


def test_a_tree_without_the_left_out_package_passes(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    check.main(_built(tmp_path, "lilbee", "adodbapi_other", "lilbee.adodbapi"))

    assert "bundled distributions" in capsys.readouterr().out


@pytest.mark.parametrize("module", ["adodbapi", "adodbapi.ado_consts"])
def test_a_compiled_module_of_a_left_out_package_is_refused(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], module: str
) -> None:
    errors = _refusals(_built(tmp_path, "lilbee", module), capsys)

    assert f"{module}: the executable compiles a module of a left-out package" in errors


@pytest.mark.parametrize("name", ["adodbapi/schema_table.py", "adodbapi.pyd"])
def test_a_file_of_a_left_out_package_is_refused(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    errors = _refusals(_built(tmp_path, "lilbee", files=(name,)), capsys)

    assert f"{name.split('/')[0]}: the built tree holds a left-out package" in errors


def test_a_report_that_names_no_module_is_refused(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    errors = _refusals(_built(tmp_path), capsys)

    assert "names no module" in errors


@pytest.mark.parametrize("options", [["--without", "list"], ["--report", "report.xml"]])
def test_the_list_and_the_report_go_together(options: list[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        check.main([*options, "tree"])

    assert stopped.value.code == check.__doc__


def test_the_build_leaves_out_what_the_reader_skips() -> None:
    script = _BUILD.read_text(encoding="utf-8")

    assert "EXCLUDED_LIST=packaging/lilbee-executable/excluded-packages.txt" in script
    assert 'EXCLUDED_FLAGS+=("--nofollow-import-to=$package")' in script
    assert '"${EXCLUDED_FLAGS[@]}"' in script
    assert '--without "$EXCLUDED_LIST"' in script
    assert f"--report={_REPORT}" in script


def test_each_workflow_checks_the_built_tree_against_the_same_list_and_report() -> None:
    steps = [
        (path.name, step)
        for path in sorted(_WORKFLOWS.glob("*.y*ml"))
        for job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].values()
        for step in job.get("steps", [])
        if _CHECK.name in step.get("run", "")
    ]
    flags = f"--without {_LIST.relative_to(_ROOT).as_posix()} --report {_REPORT}"

    assert [name for name, _ in steps] == [
        "build-gpu-executables.yml",
        "build-oldmac-executables.yml",
        "flatpak-validate.yml",
        "release.yml",
    ]
    for name, step in steps:
        assert flags in step["run"], name
        assert "continue-on-error" not in step, name
        assert "if" not in step, name
