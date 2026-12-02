"""The estimator's gguf-parser spawns check the GGUF magic first, in every caller."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from lilbee.core.config.enums import KvCacheType
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import vram as vram_mod


@pytest.fixture(autouse=True)
def _clear_caches() -> None:
    vram_mod._cached_footprint.cache_clear()
    vram_mod._cached_repacked_bytes.cache_clear()
    vram_mod._cached_attention_shape.cache_clear()


@pytest.fixture()
def spawns(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """A fake parser that records each spawn and answers with an empty header."""
    recorded: list[list[str]] = []

    def run(argv: list[str], **_kwargs: object) -> tuple[str, int]:
        recorded.append(argv)
        return "{}", 0

    monkeypatch.setattr(vram_mod, "resolve_gguf_parser", lambda: Path("/fake/gguf-parser"))
    monkeypatch.setattr(vram_mod, "run_bounded", run)
    return recorded


def _footprint(path: Path) -> object:
    return vram_mod.estimate_instance_footprint(
        path,
        ctx=4096,
        slots=1,
        gpu_layers=-1,
        flash_attn=True,
        kv_cache_type=KvCacheType.F16,
    )


_CALLERS: list[tuple[str, Callable[[Path], object]]] = [
    ("footprint", _footprint),
    ("repacked bytes", vram_mod.repacked_weight_bytes),
    ("attention shape", vram_mod.attention_shape),
]


@pytest.mark.parametrize(("name", "caller"), _CALLERS, ids=[name for name, _ in _CALLERS])
def test_a_file_that_is_no_gguf_is_named_and_no_parser_runs(
    name: str, caller: Callable[[Path], object], spawns: list[list[str]], tmp_path: Path
) -> None:
    page = tmp_path / "model.gguf"
    page.write_text("<html>login</html>", encoding="utf-8")
    with pytest.raises(ProviderError, match="not a GGUF file") as raised:
        caller(page)
    assert str(page) in str(raised.value)
    assert raised.value.kind == ProviderErrorKind.BAD_REQUEST
    assert spawns == []


def test_a_gguf_file_still_reaches_the_parser(spawns: list[list[str]], tmp_path: Path) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF" + b"\x00" * 16)
    with pytest.raises(ProviderError):
        vram_mod.attention_shape(model)
    assert len(spawns) == 1
