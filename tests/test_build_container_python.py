"""The build scripts that the manylinux job container runs with its own Python 3.9."""

from __future__ import annotations

import importlib.util
import pathlib
import types

import pytest

_TOOLS = pathlib.Path(__file__).resolve().parents[1] / "tools/wheel-build"


def _load(name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, _TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def write_text_of_python_3_9(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give Path.write_text the 3.9 signature, which has no newline argument."""

    def write_text(
        path: pathlib.Path, data: str, encoding: str | None = None, errors: str | None = None
    ) -> int:
        return path.write_bytes(data.encode(encoding or "utf-8", errors or "strict"))

    monkeypatch.setattr(pathlib.Path, "write_text", write_text)


@pytest.mark.usefixtures("write_text_of_python_3_9")
def test_the_engine_wheel_is_stamped_on_python_3_9(tmp_path: pathlib.Path) -> None:
    project = tmp_path / "pyproject.toml"
    project.write_bytes(b'[project]\nversion = "0"\nrequires-python = ">=3.11"\n')
    _load("stamp_engine_wheel").main(["stamp_engine_wheel", str(project), "1.2.3", "MIT"])
    assert b'version = "1.2.3"\nlicense = "MIT"\n' in project.read_bytes()


@pytest.mark.usefixtures("write_text_of_python_3_9")
def test_the_web_page_notices_are_written_on_python_3_9(tmp_path: pathlib.Path) -> None:
    page = tmp_path / "bundle.js"
    page.write_bytes(b"/**\n * @license React\n */\n")
    output = tmp_path / "NOTICE-UI"
    _load("embedded_ui_notices").main(["embedded_ui_notices", str(page), str(output)])
    assert b"@license React" in output.read_bytes()
