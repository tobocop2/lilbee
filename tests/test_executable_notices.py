"""The executable notice tools stage a closure and refuse a built tree that lacks a notice."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_STAGE = _ROOT / "tools/wheel-build/stage_notice_closure.py"
_CHECK = _ROOT / "tools/qa/assert_executable_notices.py"


def _load(path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stage = _load(_STAGE)
check = _load(_CHECK)


def _run(script: Path, *args: Path | str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(script), *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _dist(site: Path, name: str, version: str, *, top: str | None = None, record: str = "") -> Path:
    """A dist-info that names its import folder in top_level.txt, or else in RECORD."""
    dist = site / f"{name}-{version}.dist-info"
    dist.mkdir(parents=True)
    if top is not None:
        (dist / "top_level.txt").write_text(top + "\n", encoding="utf-8")
    else:
        (dist / "RECORD").write_text(record, encoding="utf-8")
    return dist


def _tree(root: Path, *, notices: dict[str, str | None], index: str | None) -> Path:
    """A built tree whose notice folders hold the given files; None writes an empty file."""
    tree = root / "dist" / "__main__.dist"
    base = tree / "lilbee" / "third_party"
    base.mkdir(parents=True)
    for name, body in notices.items():
        (base / name).mkdir()
        (base / name / "LICENSE").write_text(body or "", encoding="utf-8")
    if index is not None:
        (base / "NOTICES.txt").write_text(index, encoding="utf-8")
    return tree


@pytest.fixture
def site(tmp_path: Path) -> Path:
    """A site-packages with two bundled distributions and one dev tool that the tree lacks."""
    folder = tmp_path / "site"
    folder.mkdir()
    _dist(folder, "alpha", "1.0", top="alpha")
    _dist(
        folder,
        "beta",
        "2.0",
        record="beta_mod/__init__.py,,\n_beta_ext.cpython-312-x86_64-linux-gnu.so,,\n"
        "../../bin/beta,,\nbeta-2.0.dist-info/RECORD,,\n",
    )
    _dist(folder, "devtool", "3.0", top="devtool")
    return folder


def _bundle(tree: Path) -> None:
    (tree / "alpha").mkdir()
    (tree / "_beta_ext.cpython-312-x86_64-linux-gnu.so").write_text("x", encoding="utf-8")


_FULL = {"alpha-1.0": "text", "beta-2.0": "text"}
_INDEX = "heading\nalpha-1.0\nbeta-2.0\n"


def test_a_tree_with_a_notice_for_each_bundled_distribution_passes(
    tmp_path: Path, site: Path
) -> None:
    tree = _tree(tmp_path, notices=_FULL, index=_INDEX)
    _bundle(tree)
    assert check.bundled(tree, site) == {"alpha-1.0", "beta-2.0"}
    assert check.problems(tree, site) == []
    done = _run(_CHECK, tree.parent, site)
    assert done.returncode == 0, done.stderr
    assert "2 bundled distributions" in done.stdout


def test_a_dist_info_in_the_tree_counts_as_bundled(tmp_path: Path, site: Path) -> None:
    tree = _tree(tmp_path, notices=_FULL, index=_INDEX)
    (tree / "devtool-3.0.dist-info").mkdir()
    assert "devtool-3.0" in check.bundled(tree, site)
    assert check.problems(tree, site) == [
        "devtool-3.0: no non-empty notice file under lilbee/third_party/devtool-3.0",
        "devtool-3.0: not named in lilbee/third_party/NOTICES.txt",
    ]


def test_an_empty_notice_file_is_refused(tmp_path: Path, site: Path) -> None:
    tree = _tree(tmp_path, notices={"alpha-1.0": None, "beta-2.0": "text"}, index=_INDEX)
    _bundle(tree)
    found = check.problems(tree, site)
    assert found == ["alpha-1.0: no non-empty notice file under lilbee/third_party/alpha-1.0"]
    assert _run(_CHECK, tree, site).returncode == 1


def test_a_missing_notice_folder_is_refused(tmp_path: Path, site: Path) -> None:
    tree = _tree(tmp_path, notices={"alpha-1.0": "text"}, index=_INDEX)
    _bundle(tree)
    found = check.problems(tree, site)
    assert found == ["beta-2.0: no non-empty notice file under lilbee/third_party/beta-2.0"]


def test_a_name_missing_from_the_index_is_refused(tmp_path: Path, site: Path) -> None:
    tree = _tree(tmp_path, notices=_FULL, index="heading\nalpha-1.0\nbeta-2.0.1\n")
    _bundle(tree)
    assert check.problems(tree, site) == ["beta-2.0: not named in lilbee/third_party/NOTICES.txt"]


@pytest.mark.parametrize("index", [None, "", "  \n"])
def test_a_missing_or_empty_index_is_refused(tmp_path: Path, site: Path, index: str | None) -> None:
    tree = _tree(tmp_path, notices=_FULL, index=index)
    _bundle(tree)
    assert check.problems(tree, site) == ["lilbee/third_party/NOTICES.txt is missing or empty"]


def test_a_distribution_that_the_tree_lacks_needs_no_notice(tmp_path: Path, site: Path) -> None:
    tree = _tree(tmp_path, notices={"alpha-1.0": "text"}, index="alpha-1.0\n")
    (tree / "alpha").mkdir()
    assert check.problems(tree, site) == []


def test_the_build_output_folder_must_hold_one_tree(tmp_path: Path, site: Path) -> None:
    tree = _tree(tmp_path, notices=_FULL, index=_INDEX)
    assert check.find_tree(tree) == tree
    (tree.parent / "other.dist").mkdir()
    done = _run(_CHECK, tree.parent, site)
    assert done.returncode == 1
    assert "holds 2 *.dist trees, not one" in done.stderr
    empty = _run(_CHECK, tmp_path / "missing", site)
    assert "holds 0 *.dist trees" in empty.stderr


def test_a_site_packages_with_no_dist_info_is_refused(tmp_path: Path) -> None:
    tree = _tree(tmp_path, notices=_FULL, index=_INDEX)
    empty = tmp_path / "empty"
    empty.mkdir()
    done = _run(_CHECK, tree, empty)
    assert done.returncode == 1
    assert "holds no dist-info" in done.stderr


def test_the_checker_reads_the_site_packages_of_the_running_interpreter_by_default(
    tmp_path: Path, site: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tree = _tree(tmp_path, notices=_FULL, index=_INDEX)
    _bundle(tree)
    monkeypatch.setattr(check.sysconfig, "get_path", lambda name: str(site))
    check.main([str(tree.parent)])
    assert "2 bundled distributions" in capsys.readouterr().out
    (tree / "lilbee" / "third_party" / "beta-2.0" / "LICENSE").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        check.main([str(tree.parent)])
    assert stopped.value.code == 1


def test_the_checker_prints_usage_with_the_wrong_argument_count() -> None:
    done = _run(_CHECK, "one", "two", "three")
    assert done.returncode != 0
    assert "Usage: assert_executable_notices.py" in done.stderr


@pytest.fixture
def psf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in for the licence of the running interpreter."""
    licence = tmp_path / "psf" / "LICENSE.txt"
    licence.parent.mkdir()
    licence.write_text("psf", encoding="utf-8")
    monkeypatch.setattr(stage, "interpreter_licence", lambda: licence)
    return licence


def test_the_stage_copies_every_installed_distribution_and_the_interpreter_licence(
    tmp_path: Path, site: Path, psf: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "stage"
    stage.main([str(site), str(target)])
    names = sorted(p.name for p in (target / "lib" / "site-packages").iterdir())
    assert names == ["alpha-1.0.dist-info", "beta-2.0.dist-info", "devtool-3.0.dist-info"]
    assert (target / "lib" / "LICENSE.txt").read_text(encoding="utf-8") == "psf"
    assert "staged 3 distributions" in capsys.readouterr().out


def test_the_stage_leaves_out_the_excluded_names_in_any_spelling(
    tmp_path: Path, site: Path, psf: Path
) -> None:
    target = tmp_path / "stage"
    assert stage.stage(site, target, ["DevTool", "beta"]) == []
    names = [p.name for p in (target / "lib" / "site-packages").iterdir()]
    assert names == ["alpha-1.0.dist-info"]


def test_the_stage_exits_with_the_problem_when_the_interpreter_ships_no_licence(
    tmp_path: Path, site: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(stage, "interpreter_licence", lambda: None)
    with pytest.raises(SystemExit) as stopped:
        stage.main([str(site), str(tmp_path / "stage")])
    assert stopped.value.code == 1
    assert "stage_notice_closure: the interpreter ships no LICENSE.txt" in capsys.readouterr().err
    assert not (tmp_path / "stage").exists()


def test_the_stage_removes_an_earlier_stage(tmp_path: Path, site: Path, psf: Path) -> None:
    target = tmp_path / "stage"
    (target / "lib" / "site-packages" / "stale-1.0.dist-info").mkdir(parents=True)
    assert stage.stage(site, target, ["beta", "devtool"]) == []
    names = [p.name for p in (target / "lib" / "site-packages").iterdir()]
    assert names == ["alpha-1.0.dist-info"]


def test_the_stage_prints_usage_with_too_few_arguments() -> None:
    done = _run(_STAGE, "only-one")
    assert done.returncode != 0
    assert "Usage: stage_notice_closure.py" in done.stderr


def test_the_interpreter_licence_is_found_in_the_stdlib_folder_or_the_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdlib, prefix = tmp_path / "stdlib", tmp_path / "prefix"
    stdlib.mkdir()
    prefix.mkdir()
    monkeypatch.setattr(stage.sysconfig, "get_path", lambda _name: str(stdlib))
    monkeypatch.setattr(stage.sys, "base_prefix", str(prefix))
    assert stage.interpreter_licence() is None
    (prefix / "LICENSE.txt").write_text("psf", encoding="utf-8")
    assert stage.interpreter_licence() == prefix / "LICENSE.txt"
    (stdlib / "LICENSE.txt").write_text("psf", encoding="utf-8")
    assert stage.interpreter_licence() == stdlib / "LICENSE.txt"


@pytest.fixture
def runtime_site(site: Path) -> Path:
    """The *site* plus a build tool whose runtime links two inline copies, one of them absent."""
    licences = site / "devtool-3.0.dist-info" / "licenses"
    licences.mkdir()
    (licences / "LICENSE.txt").write_text("the tool's own licence", encoding="utf-8")
    (licences / "LICENSE-RUNTIME.txt").write_text("runtime exception", encoding="utf-8")
    (licences / "NOTICE.txt").write_text("copyright", encoding="utf-8")
    build = site / "devtool" / "build"
    (build / "inline_copy" / "libone").mkdir(parents=True)
    (build / "inline_copy" / "libtwo").mkdir()
    (build / "inline_copy" / "unlinked").mkdir()
    (build / "inline_copy" / "libone" / "LICENSE").write_text("libone terms", encoding="utf-8")
    (build / "inline_copy" / "libtwo" / "LICENSE.txt").write_text("libtwo terms", encoding="utf-8")
    (build / "inline_copy" / "unlinked" / "LICENSE").write_text("not linked", encoding="utf-8")
    (build / "Link.scons").write_text(
        'x = getInlineCopyFolderIfExists("libtwo")\n', encoding="utf-8"
    )
    (build / "SconsCompilerSettings.py").write_text(
        'a = getInlineCopyFolderIfExists("libone")\nb = getInlineCopyFolderIfExists("absent")\n',
        encoding="utf-8",
    )
    return site


def _staged(target: Path) -> dict[str, str]:
    base = target / "runtime" / "devtool-runtime"
    return {
        p.relative_to(base).as_posix(): p.read_text(encoding="utf-8")
        for p in sorted(base.rglob("*"))
        if p.is_file()
    }


def test_the_stage_copies_the_runtime_notices_of_the_build_tool(
    tmp_path: Path, runtime_site: Path, psf: Path
) -> None:
    target = tmp_path / "stage"
    stage.main(["--runtime", "devtool", str(runtime_site), str(target), "devtool"])
    assert _staged(target) == {
        "LICENSE-RUNTIME.txt": "runtime exception",
        "NOTICE.txt": "copyright",
        "inline_copy/libone/LICENSE": "libone terms",
        "inline_copy/libtwo/LICENSE.txt": "libtwo terms",
    }


def test_the_stage_command_line_excludes_the_names_after_the_target_from_the_copy(
    tmp_path: Path, runtime_site: Path, psf: Path
) -> None:
    target = tmp_path / "stage"
    stage.main(["--runtime", "devtool", str(runtime_site), str(target), "devtool", "beta"])
    names = [p.name for p in (target / "lib" / "site-packages").iterdir()]
    assert names == ["alpha-1.0.dist-info"]
    other = tmp_path / "plain"
    stage.main([str(runtime_site), str(other), "devtool"])
    names = sorted(p.name for p in (other / "lib" / "site-packages").iterdir())
    assert names == ["alpha-1.0.dist-info", "beta-2.0.dist-info"]


def test_the_stage_command_line_prints_usage_when_the_runtime_option_has_no_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as stopped:
        stage.main(["--runtime", "devtool"])
    assert stopped.value.code == stage.__doc__
    assert list(tmp_path.iterdir()) == []


def test_the_stage_finds_a_runtime_tool_whose_dist_info_name_holds_a_hyphen(
    tmp_path: Path, runtime_site: Path, psf: Path
) -> None:
    (runtime_site / "devtool-3.0.dist-info").rename(runtime_site / "dev-tool-3.0.dist-info")
    (runtime_site / "devtool").rename(runtime_site / "dev-tool")
    target = tmp_path / "stage"
    assert stage.stage(runtime_site, target, [], runtime="dev-tool") == []
    base = target / "runtime" / "dev-tool-runtime"
    assert (base / "NOTICE.txt").read_text(encoding="utf-8") == "copyright"


def test_the_stage_stages_no_runtime_notice_without_the_option(
    tmp_path: Path, runtime_site: Path, psf: Path
) -> None:
    target = tmp_path / "stage"
    assert stage.stage(runtime_site, target, ["devtool"]) == []
    assert not (target / "runtime").exists()


def test_the_stage_stops_when_the_runtime_tool_is_not_installed(
    tmp_path: Path, site: Path, psf: Path
) -> None:
    problems = stage.stage(site, tmp_path / "stage", ["devtool"], runtime="absent-tool")
    assert problems == [f"absent-tool has no dist-info in {site}"]


def test_the_stage_stops_when_an_inline_copy_has_no_licence_file(
    tmp_path: Path, runtime_site: Path, psf: Path
) -> None:
    (runtime_site / "devtool" / "build" / "inline_copy" / "libone" / "LICENSE").unlink()
    problems = stage.stage(runtime_site, tmp_path / "stage", ["devtool"], runtime="devtool")
    assert problems == ["devtool: the inline copy libone has no licence file"]
    assert not (tmp_path / "stage" / "runtime").exists()


def test_the_stage_stops_when_the_runtime_names_no_inline_copy(
    tmp_path: Path, runtime_site: Path, psf: Path
) -> None:
    (runtime_site / "devtool" / "build" / "Link.scons").write_text("", encoding="utf-8")
    (runtime_site / "devtool" / "build" / "SconsCompilerSettings.py").unlink()
    problems = stage.stage(runtime_site, tmp_path / "stage", ["devtool"], runtime="devtool")
    assert problems == [
        "devtool: the runtime licence or the licences of its inline copies are missing"
    ]


@pytest.fixture
def driver_site(site: Path) -> Path:
    """The *site* plus a package that ships a driver folder with its notices and other files."""
    driver = site / "browserkit" / "driver"
    (driver / "package" / "lib").mkdir(parents=True)
    (driver / "LICENSE").write_text("terms of the node runtime", encoding="utf-8")
    (driver / "README.md").write_text("not a notice", encoding="utf-8")
    (driver / "node").write_text("binary", encoding="utf-8")
    (driver / "package" / "LICENSE").write_text("apache terms", encoding="utf-8")
    (driver / "package" / "NOTICE").write_text("copyright", encoding="utf-8")
    (driver / "package" / "ThirdPartyNotices.txt").write_text("npm packages", encoding="utf-8")
    (driver / "package" / "package.json").write_text("{}", encoding="utf-8")
    (driver / "package" / "lib" / "bundle.js.LICENSE").write_text("bundled", encoding="utf-8")
    (driver / "package" / "lib" / "bundle.js").write_text("code", encoding="utf-8")
    return site


def _driver_staged(target: Path) -> dict[str, str]:
    base = target / "runtime" / "browserkit-driver"
    return {
        p.relative_to(base).as_posix(): p.read_text(encoding="utf-8")
        for p in sorted(base.rglob("*"))
        if p.is_file()
    }


def test_the_stage_copies_the_notice_files_of_the_driver_and_nothing_else(
    tmp_path: Path, driver_site: Path, psf: Path
) -> None:
    target = tmp_path / "stage"
    stage.main(["--driver", "browserkit", str(driver_site), str(target), "devtool"])
    assert _driver_staged(target) == {
        "LICENSE": "terms of the node runtime",
        "package/LICENSE": "apache terms",
        "package/NOTICE": "copyright",
        "package/ThirdPartyNotices.txt": "npm packages",
        "package/lib/bundle.js.LICENSE": "bundled",
    }


def test_the_stage_takes_the_runtime_and_the_driver_options_in_either_order(
    tmp_path: Path, driver_site: Path, runtime_site: Path, psf: Path
) -> None:
    target = tmp_path / "stage"
    args = [str(driver_site), str(target), "devtool"]
    stage.main(["--driver", "browserkit", "--runtime", "devtool", *args])
    assert (target / "runtime" / "browserkit-driver" / "LICENSE").is_file()
    assert (target / "runtime" / "devtool-runtime" / "NOTICE.txt").is_file()


def test_the_stage_stages_no_driver_notice_without_the_option(
    tmp_path: Path, driver_site: Path, psf: Path
) -> None:
    target = tmp_path / "stage"
    stage.main([str(driver_site), str(target), "devtool"])
    assert not (target / "runtime").exists()


def test_the_stage_stops_when_the_driver_folder_holds_no_notice_file(
    tmp_path: Path, driver_site: Path, psf: Path
) -> None:
    bare = driver_site / "bare" / "driver"
    bare.mkdir(parents=True)
    (bare / "node").write_text("binary", encoding="utf-8")
    (bare / "README.md").write_text("not a notice", encoding="utf-8")
    problems = stage.stage(driver_site, tmp_path / "stage", ["devtool"], driver="bare")
    assert problems == [f"bare: the driver folder {bare} holds no notice file"]


def test_the_stage_stops_when_the_package_has_no_driver_folder(
    tmp_path: Path, site: Path, psf: Path
) -> None:
    problems = stage.stage(site, tmp_path / "stage", ["devtool"], driver="alpha")
    assert problems == [
        f"alpha: the driver folder {site / 'alpha' / 'driver'} holds no notice file"
    ]


def test_a_tree_that_holds_a_driver_without_its_notices_is_refused(
    tmp_path: Path, site: Path
) -> None:
    tree = _tree(tmp_path, notices=_FULL, index=_INDEX)
    _bundle(tree)
    (tree / "browserkit" / "driver").mkdir(parents=True)
    found = check.problems(tree, site)
    assert found == [
        "browserkit: the driver has no notice file under lilbee/third_party/browserkit-driver"
    ]
    done = _run(_CHECK, tree.parent, site)
    assert done.returncode == 1
    assert "browserkit-driver" in done.stderr


def test_a_tree_that_holds_a_driver_with_its_notices_passes(tmp_path: Path, site: Path) -> None:
    tree = _tree(tmp_path, notices=_FULL, index=_INDEX)
    _bundle(tree)
    (tree / "browserkit" / "driver").mkdir(parents=True)
    notices = tree / "lilbee" / "third_party" / "browserkit-driver" / "package"
    notices.mkdir(parents=True)
    (notices / "NOTICE").write_text("copyright", encoding="utf-8")
    assert check.problems(tree, site) == []


def test_a_tree_whose_driver_notice_files_are_empty_is_refused(tmp_path: Path, site: Path) -> None:
    tree = _tree(tmp_path, notices=_FULL, index=_INDEX)
    _bundle(tree)
    (tree / "browserkit" / "driver").mkdir(parents=True)
    notices = tree / "lilbee" / "third_party" / "browserkit-driver"
    notices.mkdir()
    (notices / "LICENSE").write_text("", encoding="utf-8")
    assert len(check.problems(tree, site)) == 1
