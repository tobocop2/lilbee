"""tools/qa/pip_engine_check.py, the engine checks of the plain pip install smoke."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from lilbee.core.config import cfg
from lilbee.providers.fleet.binary import EngineSource

_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "qa" / "pip_engine_check.py"


def _load():
    spec = importlib.util.spec_from_file_location("pip_engine_check", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = _load()


def _installed(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    dists = [SimpleNamespace(metadata={"Name": name}) for name in names]
    monkeypatch.setattr(check, "distributions", lambda: dists)


def _launch_finds(monkeypatch: pytest.MonkeyPatch, found: tuple[EngineSource, Path] | None) -> None:
    monkeypatch.setattr("lilbee.providers.fleet.binary.llama_server_source", lambda: found)


@pytest.fixture
def engines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(cfg, "models_dir", tmp_path / "models")
    return tmp_path / "engines"


def test_an_install_with_no_engine_wheel_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    _installed(monkeypatch, "lilbee", "httpx")

    assert check.main(["no-wheel"]) == 0


def test_an_installed_engine_wheel_is_named(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _installed(monkeypatch, "lilbee", "lilbee_engine_llama_cpp")

    assert check.main(["no-wheel"]) == 1
    assert "lilbee-engine-llama-cpp" in capsys.readouterr().err


def test_a_pack_under_the_engines_folder_passes(
    monkeypatch: pytest.MonkeyPatch, engines: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server = engines / "llama.cpp" / "bin" / "llama-server"
    _launch_finds(monkeypatch, (EngineSource.PACK, server))

    assert check.main(["pack"]) == 0
    assert str(server) in capsys.readouterr().out


@pytest.mark.parametrize(
    ("source", "inside"),
    [(EngineSource.PATH, True), (EngineSource.WHEEL, True), (EngineSource.PACK, False)],
)
def test_an_engine_from_elsewhere_fails(
    monkeypatch: pytest.MonkeyPatch,
    engines: Path,
    capsys: pytest.CaptureFixture[str],
    source: EngineSource,
    inside: bool,
) -> None:
    folder = engines if inside else engines.parent / "other"
    _launch_finds(monkeypatch, (source, folder / "llama-server"))

    assert check.main(["pack"]) == 1
    assert f"source '{source.value}'" in capsys.readouterr().err


def test_no_engine_at_all_fails(
    monkeypatch: pytest.MonkeyPatch, engines: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _launch_finds(monkeypatch, None)

    assert check.main(["pack"]) == 1
    assert "no llama-server is installed" in capsys.readouterr().err
