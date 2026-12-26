"""A failed gguf-parser run is remembered for the file, for the memory estimate too."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from lilbee.core.config.enums import KvCacheType
from lilbee.providers import gguf_meta
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import tool_install, vram
from lilbee.providers.fleet.binary import EngineTool

_ESTIMATE = json.dumps({"estimate": {"items": [{"ram": {"uma": 100, "nonuma": 50}, "vrams": []}]}})


class _Tool:
    """A stand-in parser program that counts its runs."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.path = tmp_path / "gguf-parser"
        self.path.write_bytes(b"first")
        self.runs: list[list[str]] = []
        self.answer: object = ("", 1)
        monkeypatch.setattr(vram, "resolve_gguf_parser", lambda: self.path)
        monkeypatch.setattr("lilbee.providers.fleet.binary.resolve_gguf_parser", lambda: self.path)
        monkeypatch.setattr("lilbee.providers.fleet.binary.present_helper", lambda _t: self.path)
        monkeypatch.setattr(vram, "run_bounded", self._run)
        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", self._run)

    def _run(self, argv, **_kwargs):
        self.runs.append(argv)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def tool(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Tool:
    monkeypatch.setattr("lilbee.core.system.default_cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setattr(gguf_meta, "_METADATA_CACHE", {})
    monkeypatch.setattr(gguf_meta, "_parser_search", gguf_meta._ParserSearch())
    gguf_meta.forget_failed_runs()
    vram._cached_footprint.cache_clear()
    return _Tool(monkeypatch, tmp_path)


@pytest.fixture
def model(tmp_path: Path) -> Path:
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUF" + b"x" * 28)
    return path


def _estimate(model: Path, ctx: int = 2048) -> vram.GgufVramEstimate:
    return vram.estimate_instance_footprint(
        model, ctx=ctx, slots=1, gpu_layers=-1, flash_attn=True, kv_cache_type=KvCacheType.F16
    )


def _ten_estimates(model: Path) -> None:
    for step in range(10):
        with pytest.raises(ProviderError, match="memory estimator failed to run"):
            _estimate(model, ctx=2048 + step)


def test_a_failed_estimate_runs_the_parser_once(tool: _Tool, model: Path) -> None:
    _ten_estimates(model)
    assert len(tool.runs) == 1


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(("", -9), id="killed"),
        pytest.param(OSError("cannot start"), id="cannot-start"),
        pytest.param(subprocess.TimeoutExpired("gguf-parser", 60), id="times-out"),
    ],
)
def test_a_failure_the_file_does_not_explain_runs_again(
    tool: _Tool, model: Path, failure
) -> None:
    tool.answer = failure
    _ten_estimates(model)
    assert len(tool.runs) == 10


def test_a_changed_model_file_is_estimated_again(tool: _Tool, model: Path) -> None:
    _ten_estimates(model)
    model.write_bytes(b"GGUF" + b"y" * 60)
    tool.answer = (_ESTIMATE, 0)
    assert _estimate(model).unified_bytes == 100


def test_a_changed_parser_program_is_asked_again(tool: _Tool, model: Path) -> None:
    _ten_estimates(model)
    tool.path.write_bytes(b"a repaired program")
    tool.answer = (_ESTIMATE, 0)
    assert _estimate(model).unified_bytes == 100


def test_an_install_makes_the_parser_run_again(
    tool: _Tool, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ten_estimates(model)
    tool.answer = (_ESTIMATE, 0)
    monkeypatch.setattr(tool_install, "installed_tool", lambda _tool: tool.path)
    tool_install.install_tool(EngineTool.GGUF_PARSER)
    assert _estimate(model).unified_bytes == 100


def test_a_failed_estimate_leaves_the_header_read_alone(tool: _Tool, model: Path) -> None:
    _ten_estimates(model)
    tool.answer = (
        json.dumps(
            {
                "header": {
                    "metadataKV": [
                        {"key": "general.architecture", "value": "llama", "valueType": 8}
                    ]
                }
            }
        ),
        0,
    )
    assert gguf_meta.read_gguf_metadata(model) == {"architecture": "llama"}


def test_a_failed_header_read_costs_the_estimate_one_run(tool: _Tool, model: Path) -> None:
    assert gguf_meta.read_gguf_metadata(model) is None
    runs = len(tool.runs)
    _ten_estimates(model)
    assert len(tool.runs) == runs + 1


def _repaired(tool: _Tool, model: Path, broken: Path, **sized) -> None:
    """Fail an estimate, rewrite *broken*, and check that the parser is asked again."""

    def estimate() -> vram.GgufVramEstimate:
        return vram.estimate_instance_footprint(
            model,
            ctx=2048,
            slots=1,
            gpu_layers=-1,
            flash_attn=True,
            kv_cache_type=KvCacheType.F16,
            **sized,
        )

    broken.write_bytes(b"GGUF" + b"half")
    for _ in range(3):
        with pytest.raises(ProviderError, match="memory estimator failed to run"):
            estimate()
    assert len(tool.runs) == 1
    broken.write_bytes(b"GGUF" + b"the whole file")
    tool.answer = (_ESTIMATE, 0)
    assert estimate().unified_bytes == 100


def test_a_repaired_split_part_is_estimated_again(tool: _Tool, tmp_path: Path) -> None:
    first = tmp_path / "m-00001-of-00002.gguf"
    first.write_bytes(b"GGUF" + b"x" * 28)
    _repaired(tool, first, tmp_path / "m-00002-of-00002.gguf")


def test_a_repaired_projector_is_estimated_again(tool: _Tool, model: Path) -> None:
    projector = model.with_name("mmproj.gguf")
    _repaired(tool, model, projector, mmproj_path=projector)


def test_a_projector_that_arrives_later_is_estimated_again(tool: _Tool, model: Path) -> None:
    projector = model.with_name("mmproj.gguf")

    def estimate() -> vram.GgufVramEstimate:
        return vram.estimate_instance_footprint(
            model,
            ctx=2048,
            slots=1,
            gpu_layers=-1,
            flash_attn=True,
            kv_cache_type=KvCacheType.F16,
            mmproj_path=projector,
        )

    with pytest.raises(ProviderError, match="memory estimator failed to run"):
        estimate()
    projector.write_bytes(b"GGUF" + b"the whole file")
    tool.answer = (_ESTIMATE, 0)
    assert estimate().unified_bytes == 100


def test_a_failed_tensor_read_is_not_repeated(tool: _Tool, model: Path) -> None:
    for _ in range(3):
        with pytest.raises(ProviderError, match="memory estimator failed to run"):
            vram.tensor_bytes(model, "per_layer_token_embd.weight")
    assert len(tool.runs) == 1
