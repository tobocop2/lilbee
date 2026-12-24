"""The vision requests one PDF costs when figures are captioned, through real xberg."""

from __future__ import annotations

import io
from collections.abc import Iterator
from dataclasses import dataclass

import pytest

from lilbee.app.services import set_services
from lilbee.core.config import cfg
from lilbee.core.config.enums import OcrMode
from lilbee.data.extract.backends.vision_ocr import VisionOcrBackend
from lilbee.data.extract.document import extract_batching
from lilbee.data.ingest import ingest_document
from lilbee.data.types import OcrBackendName
from lilbee.vision import FIGURE_CAPTION_PROMPT
from tests.conftest import make_mock_services

_PAGE = (595, 842)
_FIGURE_BOX = (90, 250, 400, 300)
_FULL_PAGE = (0, 0, *_PAGE)


@dataclass
class _Requests:
    page_ocr: int = 0
    caption: int = 0

    def answer(self, image_bytes: bytes, model: str, prompt: str, **_kwargs: object) -> str:
        if prompt == FIGURE_CAPTION_PROMPT:
            self.caption += 1
            return "a diagram of a pump"
        self.page_ocr += 1
        return "words read from an image"


@pytest.fixture
def requests(monkeypatch) -> Iterator[_Requests]:
    """A vision model with figure captions on, behind xberg's real OCR registry."""
    from xberg import register_ocr_backend, unregister_ocr_backend

    counted = _Requests()
    services = make_mock_services()
    services.provider.vision_ocr.side_effect = counted.answer
    services.provider.vision_slot_capacity.return_value = 1
    set_services(services)
    monkeypatch.setattr(cfg, "vision_model", "ollama/vision-model")
    monkeypatch.setattr(cfg, "figure_captions", True)
    monkeypatch.setattr(cfg, "ocr", OcrMode.AUTO)
    register_ocr_backend(
        VisionOcrBackend(
            ocr_fn=services.provider.vision_ocr,
            model_ref_fn=lambda: cfg.vision_model,
            slot_limit_fn=lambda: 1,
        )
    )
    try:
        yield counted
    finally:
        unregister_ocr_backend(OcrBackendName.LILBEE_VISION)
        set_services(None)


def _pdf(pages: list[tuple[bool, list[tuple[int, int, int, int]]]]) -> bytes:
    """One page per ``(has text, image boxes)`` pair; every image differs from the others."""
    from PIL import Image
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    page_canvas = canvas.Canvas(buffer, pagesize=_PAGE)
    shade = 0
    for number, (has_text, boxes) in enumerate(pages, 1):
        if has_text:
            for row in range(4):
                page_canvas.drawString(
                    60, 780 - 16 * row, f"Page {number} line {row} has a clean native text layer."
                )
        for x, y, width, height in boxes:
            shade += 40
            picture = Image.linear_gradient("L").point(lambda v, s=shade: (v + s) % 256)
            page_canvas.drawImage(ImageReader(picture), x, y, width, height)
        page_canvas.showPage()
    page_canvas.save()
    return buffer.getvalue()


_TEXT_WITH_FIGURES = [(True, [_FIGURE_BOX]), (True, [_FIGURE_BOX])]
_SCAN_WITH_FIGURE = [(False, [_FULL_PAGE, _FIGURE_BOX])]


async def _ingest(tmp_path, pages) -> None:
    source = tmp_path / "doc.pdf"
    source.write_bytes(_pdf(pages))
    await ingest_document(source, "doc.pdf", "pdf")


@pytest.mark.parametrize("batched", [False, True], ids=["one-call", "batched"])
@pytest.mark.parametrize(
    ("pages", "mode", "captions", "page_ocr", "caption"),
    [
        pytest.param(_TEXT_WITH_FIGURES, OcrMode.AUTO, True, 0, 2, id="text-figures"),
        pytest.param(_TEXT_WITH_FIGURES, OcrMode.ALL, True, 2, 2, id="all-reads-each-page"),
        pytest.param(_TEXT_WITH_FIGURES, OcrMode.OFF, True, 0, 2, id="off"),
        pytest.param(_TEXT_WITH_FIGURES, OcrMode.AUTO, False, 2, 0, id="captions-off"),
        pytest.param(_SCAN_WITH_FIGURE, OcrMode.AUTO, True, 1, 1, id="scan-with-figure"),
    ],
)
async def test_vision_requests_per_pdf(
    requests, monkeypatch, tmp_path, batched, pages, mode, captions, page_ocr, caption
):
    monkeypatch.setattr(cfg, "ocr", mode)
    monkeypatch.setattr(cfg, "figure_captions", captions)
    monkeypatch.setattr(cfg, "batch_extraction", batched)
    async with extract_batching():
        await _ingest(tmp_path, pages)
    assert (requests.page_ocr, requests.caption) == (page_ocr, caption)
