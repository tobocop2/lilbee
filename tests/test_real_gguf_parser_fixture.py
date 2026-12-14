"""The real_gguf_parser fixture reads the engine pack from the real engine store."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import tests.conftest as suite_conftest
from lilbee.core.config import cfg
from lilbee.providers.fleet.engines import LLAMA


def _plant_build(models_dir: Path, version: str, backend: str, *, with_parser: bool = True) -> Path:
    """Write a complete llama.cpp build beside *models_dir*; return where its gguf-parser sits."""
    build = models_dir.parent / "engines" / LLAMA.name.value / f"{version}-{backend}"
    server = build / "bin" / "llama-server"
    server.parent.mkdir(parents=True)
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    server.chmod(0o755)
    parser = build / "bin" / "gguf-parser"
    if with_parser:
        parser.write_text("#!/bin/sh\n", encoding="utf-8")
        parser.chmod(0o755)
    record = {
        "engine": LLAMA.name.value,
        "version": version,
        "backend": backend,
        "sha256": "0" * 64,
        "licences": ["MIT"],
        "installed_at": "2026-01-01T00:00:00+00:00",
        "binary": "bin/llama-server",
    }
    (build / "ENGINE-RECORD.json").write_text(json.dumps(record), encoding="utf-8")
    return parser


def _plant_pack(models_dir: Path) -> Path:
    """Write a complete build of the pinned pack beside *models_dir*; return its gguf-parser."""
    pin = LLAMA.pack_pin()
    return _plant_build(models_dir, pin["version"], pin["backend"])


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


def _assert_names_the_pinned_pack(reason: str, real_models: Path) -> None:
    pin = LLAMA.pack_pin()
    assert f"{LLAMA.name.value} {pin['version']}-{pin['backend']}" in reason
    assert str(real_models.parent / "engines") in reason


def test_the_fixture_returns_the_parser_from_the_pack_in_the_real_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    real_models = tmp_path / "real" / "models"
    planted = _plant_pack(real_models)
    monkeypatch.setattr(suite_conftest, "REAL_MODELS_DIR", real_models)
    assert not (cfg.models_dir.parent / "engines").exists()

    try:
        found = request.getfixturevalue("real_gguf_parser")
    except pytest.skip.Exception as skipped:
        pytest.fail(f"the fixture skipped although the pack is planted: {skipped}")

    assert found == planted
    assert cfg.models_dir == real_models


def test_the_fixture_skips_with_the_missing_binary_named_when_no_pack_is_planted(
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


def test_the_skip_names_the_pinned_pack_and_the_other_build_that_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    real_models = tmp_path / "real" / "models"
    _plant_build(real_models, "9.0.0", "cpu")

    ended = _outcome(request, real_models, monkeypatch, required=False)

    assert ended.type is pytest.skip.Exception
    reason = str(ended.value)
    _assert_names_the_pinned_pack(reason, real_models)
    assert "(installed: llama.cpp 9.0.0-cpu)" in reason


def test_the_require_failure_names_the_pinned_pack_and_the_other_build_that_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    real_models = tmp_path / "real" / "models"
    _plant_build(real_models, "9.0.0", "cpu")

    ended = _outcome(request, real_models, monkeypatch, required=True)

    assert ended.type is pytest.fail.Exception
    reason = str(ended.value)
    _assert_names_the_pinned_pack(reason, real_models)
    assert "(installed: llama.cpp 9.0.0-cpu)" in reason


def test_the_skip_names_the_pinned_pack_and_no_installed_build_on_a_host_with_no_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    real_models = tmp_path / "real" / "models"

    ended = _outcome(request, real_models, monkeypatch, required=False)

    assert ended.type is pytest.skip.Exception
    reason = str(ended.value)
    _assert_names_the_pinned_pack(reason, real_models)
    assert "installed:" not in reason


def test_the_skip_names_the_pinned_pack_when_that_pack_holds_no_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    real_models = tmp_path / "real" / "models"
    pin = LLAMA.pack_pin()
    _plant_build(real_models, pin["version"], pin["backend"], with_parser=False)

    ended = _outcome(request, real_models, monkeypatch, required=False)

    assert ended.type is pytest.skip.Exception
    reason = str(ended.value)
    _assert_names_the_pinned_pack(reason, real_models)
    assert f"(installed: llama.cpp {pin['version']}-{pin['backend']})" in reason
