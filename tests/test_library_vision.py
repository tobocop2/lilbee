"""A library instance reads scanned pages with its own vision model and limits."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from lilbee.core.config import cfg
from tests._library_instance import instance_config, instance_provider


def _write_scan(docs_dir: Path, name: str) -> None:
    image = Image.new("RGB", (240, 80), "white")
    ImageDraw.Draw(image).text((10, 30), "scanned words", fill="black")
    docs_dir.mkdir(parents=True, exist_ok=True)
    image.save(docs_dir / name)


def _instance(root: Path, model: str):
    from lilbee import Lilbee

    provider = instance_provider(model)
    bee = Lilbee(config=instance_config(root, vision_model=model), provider=provider)
    _write_scan(bee.config.documents_dir, "scan.png")
    return bee, provider


@pytest.mark.parametrize("process_model", ["", "process/vision"])
def test_two_instances_each_read_with_their_own_model(tmp_path, monkeypatch, process_model):
    monkeypatch.setattr(cfg, "vision_model", process_model)
    first, first_provider = _instance(tmp_path / "first", "one/vision")
    second, second_provider = _instance(tmp_path / "second", "two/vision")

    for bee in (first, second):
        result = bee.sync()
        assert result.added == ["scan.png"], result.reasons

    assert [c.args[1] for c in first_provider.vision_ocr.call_args_list] == ["one/vision"]
    assert [c.args[1] for c in second_provider.vision_ocr.call_args_list] == ["two/vision"]
    first_provider.vision_slot_capacity.assert_called()
    second_provider.vision_slot_capacity.assert_called()
    first.close()
    second.close()


def test_an_instance_reads_after_another_one_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "vision_model", "")
    first, _ = _instance(tmp_path / "first", "one/vision")
    assert first.sync().added == ["scan.png"]
    first.close()
    second, second_provider = _instance(tmp_path / "second", "two/vision")

    assert second.sync().added == ["scan.png"]

    second_provider.vision_ocr.assert_called_once()
    second.close()
