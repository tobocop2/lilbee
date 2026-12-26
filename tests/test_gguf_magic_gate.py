"""Every GGUF header read checks the magic bytes first, whichever caller asks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lilbee.providers import gguf_meta

_PAYLOAD = json.dumps(
    {
        "header": {
            "metadataKV": [
                {"key": "general.architecture", "valueType": 8, "value": "bert"},
                {"key": "clip.projector_type", "valueType": 8, "value": "ldp"},
            ]
        }
    }
)


@pytest.fixture()
def spawns(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[object]:
    """A stub parser that answers every file; the list records each spawn."""
    monkeypatch.setattr("lilbee.core.system.default_cache_dir", lambda: tmp_path / "cache")
    gguf_meta._METADATA_CACHE.clear()
    gguf_meta._NO_ANSWER.clear()
    recorded: list[object] = []

    def run(*args: object, **kwargs: object) -> tuple[str, int]:
        recorded.append(args)
        return _PAYLOAD, 0

    monkeypatch.setattr(
        "lilbee.providers.fleet.binary.resolve_gguf_parser", lambda: Path("/fake/gguf-parser")
    )
    monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", run)
    return recorded


def test_a_file_without_the_magic_is_not_given_to_the_parser(
    spawns: list[object], tmp_path: Path
) -> None:
    model = tmp_path / "html.gguf"
    model.write_bytes(b"<html>this is a login page, not a model</html>")
    assert gguf_meta.read_gguf_metadata(model) is None
    assert spawns == []


def test_a_file_without_the_magic_starts_no_parser_and_is_not_remembered(
    spawns: list[object], tmp_path: Path
) -> None:
    model = tmp_path / "html.gguf"
    model.write_bytes(b"<html>login</html>")
    assert gguf_meta.read_gguf_metadata(model) is None
    assert spawns == []
    assert not gguf_meta._NO_ANSWER
    assert not gguf_meta._METADATA_CACHE


def test_a_projector_without_the_magic_is_not_given_to_the_parser(
    spawns: list[object], tmp_path: Path
) -> None:
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"<html>nope</html>")
    assert gguf_meta.read_mmproj_projector_type(mmproj) is None
    assert spawns == []


def test_a_missing_file_is_not_given_to_the_parser(spawns: list[object], tmp_path: Path) -> None:
    assert gguf_meta.read_gguf_metadata(tmp_path / "gone.gguf") is None
    assert spawns == []


def test_a_file_with_the_magic_is_given_to_the_parser(spawns: list[object], tmp_path: Path) -> None:
    model = tmp_path / "ok.gguf"
    model.write_bytes(b"GGUF" + b"\x00" * 28)
    meta = gguf_meta.read_gguf_metadata(model)
    assert meta == {"architecture": "bert", "projector_type": "ldp"}
    assert len(spawns) == 1


def test_an_unreadable_stat_and_no_parser_is_asked_again_next_time(
    spawns: list[object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no cache key and no parser, the read is neither cached nor remembered."""
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF" + b"x" * 28)
    real_stat = Path.stat

    def stat(self: Path, *args: object, **kwargs: object) -> object:
        if self == model:
            raise OSError("stat refused")
        return real_stat(self, *args, **kwargs)

    def missing() -> Path:
        raise FileNotFoundError("no gguf-parser")

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr("lilbee.providers.fleet.binary.resolve_gguf_parser", missing)

    assert gguf_meta.read_gguf_metadata(model) is None
    assert not gguf_meta._NO_ANSWER
    assert spawns == []
