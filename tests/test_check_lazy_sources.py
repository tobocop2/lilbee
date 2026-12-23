"""The engine build refuses a source whose disk-read tensors differ from the adapter's."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from lilbee.providers.fleet.engines.llama import _LAZY_ARCHS

_TOOLS = Path(__file__).parents[1] / "tools" / "wheel-build"
_SCRIPT = _TOOLS / "check_lazy_sources.sh"
_BASH = shutil.which("bash")
_MARKED = "create_tensor(name, shape, TENSOR_READ_LAZY);\n"

pytestmark = pytest.mark.skipif(_BASH is None, reason="needs bash")


def _source(tmp_path: Path, marked: set[str], *, flag: bool = True) -> Path:
    models = tmp_path / "src" / "models"
    models.mkdir(parents=True)
    (tmp_path / "common").mkdir()
    flags = '{"--lazy-mode"}\n' if flag else "{}\n"
    (tmp_path / "common" / "arg.cpp").write_text(flags, encoding="utf-8")
    (models / "llama.cpp").write_text("create_tensor(name, shape, 0);\n", encoding="utf-8")
    for arch in marked:
        (models / f"{arch.replace('_', '-')}.cpp").write_text(_MARKED, encoding="utf-8")
    return tmp_path


def _check(source: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(_BASH), str(_SCRIPT), str(source)],
        capture_output=True,
        encoding="utf-8",
        timeout=30,
    )


def test_the_architectures_of_the_adapter_pass(tmp_path: Path) -> None:
    assert _check(_source(tmp_path, set(_LAZY_ARCHS))).returncode == 0


@pytest.mark.parametrize(
    "marked",
    [set(_LAZY_ARCHS) | {"newarch"}, set(_LAZY_ARCHS) - {"gemma4"}, set()],
    ids=["one-more", "one-fewer", "none"],
)
def test_any_other_set_of_marked_files_stops_the_build(tmp_path: Path, marked: set[str]) -> None:
    result = _check(_source(tmp_path, marked))
    assert result.returncode == 1
    assert "lazy tensor sources changed" in result.stderr


def test_a_source_without_the_flag_is_accepted(tmp_path: Path) -> None:
    assert _check(_source(tmp_path, set(), flag=False)).returncode == 0


@pytest.mark.parametrize(
    "listing",
    ["workflows/ci.yml", "workflows/build-multigpu.yml", "actions/bundle-llama-server/action.yml"],
)
def test_a_change_to_the_check_rebuilds_the_engine(listing: str) -> None:
    text = (_TOOLS.parents[1] / ".github" / listing).read_text(encoding="utf-8")
    assert "tools/wheel-build/check_lazy_sources.sh" in text


def test_the_engine_build_runs_the_check() -> None:
    build = (_TOOLS / "build_llama_server.sh").read_text(encoding="utf-8")
    assert '"${script_dir}/check_lazy_sources.sh" "${llama_src}"' in build
