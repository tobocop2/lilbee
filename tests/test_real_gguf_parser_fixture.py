"""The real_gguf_parser fixture reads the installed parser from the real engine store."""

from __future__ import annotations

from pathlib import Path

import pytest

import tests.conftest as suite_conftest
from lilbee._generated.engine_pins import GGUF_PARSER_VERSION
from lilbee.core.config import cfg
from lilbee.providers.fleet.binary import EngineTool
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.tool_install import TOOLS


def _plant_parser(folder: Path) -> Path:
    """Write a gguf-parser file in *folder*; return it."""
    folder.mkdir(parents=True)
    parser = folder / EngineTool.GGUF_PARSER.value
    parser.write_text("#!/bin/sh\n", encoding="utf-8")
    parser.chmod(0o755)
    return parser


def _outcome(
    request: pytest.FixtureRequest,
    real_models: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    required: bool,
) -> pytest.ExceptionInfo[BaseException]:
    """Run the fixture and return how it ended, a skip or a failure, so a test pins which."""
    monkeypatch.setattr(suite_conftest, "REAL_MODELS_DIR", real_models)
    if required:
        monkeypatch.setenv("LILBEE_REQUIRE_GGUF_PARSER", "1")
    else:
        monkeypatch.delenv("LILBEE_REQUIRE_GGUF_PARSER", raising=False)
    with pytest.raises((pytest.skip.Exception, pytest.fail.Exception)) as ended:
        request.getfixturevalue("real_gguf_parser")
    return ended


def test_the_fixture_returns_the_installed_parser_from_the_real_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    real_models = tmp_path / "real" / "models"
    pinned = TOOLS[EngineTool.GGUF_PARSER]
    planted = _plant_parser(real_models.parent / "engines" / pinned.folder / pinned.version)
    monkeypatch.setattr(suite_conftest, "REAL_MODELS_DIR", real_models)
    assert not (cfg.models_dir.parent / "engines").exists()

    try:
        found = request.getfixturevalue("real_gguf_parser")
    except pytest.skip.Exception as skipped:
        pytest.fail(f"the fixture skipped although the parser is planted: {skipped}")

    assert found == planted
    assert cfg.models_dir == real_models


def test_the_fixture_skips_with_the_missing_binary_named_when_none_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    ended = _outcome(request, tmp_path / "empty" / "models", monkeypatch, required=False)

    assert ended.type is pytest.skip.Exception
    assert "gguf-parser is not on PATH" in str(ended.value)


def test_the_fixture_fails_instead_of_skipping_when_the_parser_is_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    ended = _outcome(request, tmp_path / "empty" / "models", monkeypatch, required=True)

    assert ended.type is pytest.fail.Exception
    assert "gguf-parser is not on PATH" in str(ended.value)


def test_the_fixture_does_not_take_the_parser_of_an_installed_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    real_models = tmp_path / "real" / "models"
    pin = LLAMA.pack_pin()
    build = f"{pin['version']}-{pin['backend']}"
    _plant_parser(real_models.parent / "engines" / LLAMA.name.value / build / "bin")

    ended = _outcome(request, real_models, monkeypatch, required=False)

    assert ended.type is pytest.skip.Exception
    reason = str(ended.value)
    assert f"holds no gguf-parser {GGUF_PARSER_VERSION}" in reason
    assert str(real_models.parent / "engines") in reason
