"""A library instance reads scanned pages with its own vision model and limits."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

import lilbee.app.services as svc_mod
from lilbee.core.config import cfg
from tests._library_instance import instance_config, instance_provider
from tests.conftest import make_mock_services

_SCANS = 6
_PAGES = 20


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


def _write_scanned_pdf(docs_dir: Path, name: str) -> None:
    pages = []
    for number in range(_PAGES):
        image = Image.new("RGB", (400, 120), "white")
        ImageDraw.Draw(image).text((10, 50), f"scanned page {number} of {name}", fill="black")
        pages.append(image)
    docs_dir.mkdir(parents=True, exist_ok=True)
    pages[0].save(docs_dir / name, "PDF", save_all=True, append_images=pages[1:])


def test_no_page_is_read_by_another_provider_after_a_close(tmp_path, monkeypatch):
    from lilbee import InstanceClosedError, Lilbee

    monkeypatch.setattr(cfg, "vision_model", "process/vision")
    process_provider = instance_provider("process")
    svc_mod.set_services(make_mock_services(provider=process_provider))
    provider = instance_provider("own")
    reading = threading.Event()

    def read(*_args, **_kwargs):
        reading.set()
        time.sleep(0.3)
        return "Words that the own model read."

    provider.vision_ocr.side_effect = read
    config = instance_config(tmp_path / "bee", vision_model="own/vision")
    bee = Lilbee(config=config, provider=provider)
    for number in range(_SCANS):
        _write_scanned_pdf(bee.config.documents_dir, f"scan{number}.pdf")
    outcome: list[object] = []

    def run() -> None:
        try:
            outcome.append(bee.sync())
        except Exception as exc:
            outcome.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    assert reading.wait(90), "the sync never read a page"
    bee.close()
    worker.join(90)
    reads_at_close = provider.vision_ocr.call_count
    # xberg still sends pages of the ended sync from its own threads.
    time.sleep(10)

    assert isinstance(outcome[0], InstanceClosedError), outcome
    process_provider.vision_ocr.assert_not_called()
    assert provider.vision_ocr.call_count == reads_at_close
