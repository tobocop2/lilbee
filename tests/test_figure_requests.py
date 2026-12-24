"""The vision requests one PDF costs when figures are captioned, through real xberg."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from lilbee.app.services import set_services
from lilbee.core.config import cfg
from lilbee.core.config.enums import OcrMode
from lilbee.data.extract.backends.vision_ocr import VisionOcrBackend
from lilbee.data.extract.document import extract_batching, ingest_archive
from lilbee.data.ingest import ingest_document
from lilbee.data.types import OcrBackendName
from lilbee.providers.base import ProviderError
from lilbee.vision import FIGURE_CAPTION_PROMPT
from tests.conftest import make_mock_services

_PAGE = (595, 842)
# name -> (pixel size, box on the page); the pixel size tells which image a request carries
_PICTURES = {
    "pump": ((220, 160), (90, 250, 220, 160)),
    "valve": ((230, 170), (90, 250, 230, 170)),
    "label": ((400, 30), (90, 450, 400, 30)),
    "badge": ((96, 64), (450, 40, 96, 64)),
    "fails": ((240, 180), (90, 250, 240, 180)),
    "scan": ((600, 850), (0, 0, *_PAGE)),
}
_NAMES = {size: name for name, (size, _box) in _PICTURES.items() if name != "scan"}


@dataclass
class _Requests:
    page_ocr: int = 0
    image_ocr: int = 0
    caption: int = 0

    def answer(self, image_bytes: bytes, model: str, prompt: str, **_kwargs: object) -> str:
        width, height = Image.open(io.BytesIO(image_bytes)).size
        name = _NAMES.get((width, height))
        if prompt == FIGURE_CAPTION_PROMPT:
            self.caption += 1
            if name == "fails":
                raise ProviderError("caption refused")
            return f"caption of {name}"
        if name is None:
            self.page_ocr += 1
            return "words read from the page"
        self.image_ocr += 1
        return f"words read from {name}"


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


def _pdf(pages: list[tuple[bool, list[str]]]) -> bytes:
    """One page per ``(has text, picture names)`` pair; a name is the same picture everywhere."""
    buffer = io.BytesIO()
    page_canvas = canvas.Canvas(buffer, pagesize=_PAGE)
    for number, (has_text, names) in enumerate(pages, 1):
        if has_text:
            for row in range(4):
                page_canvas.drawString(
                    60, 780 - 16 * row, f"Page {number} line {row} has a clean native text layer."
                )
        for name in names:
            size, (x, y, width, height) = _PICTURES[name]
            picture = Image.linear_gradient("L").resize(size)
            page_canvas.drawImage(ImageReader(picture), x, y, width, height)
        page_canvas.showPage()
    page_canvas.save()
    return buffer.getvalue()


_TEXT_WITH_FIGURES = [(True, ["pump"]), (True, ["valve"])]
_SCAN_WITH_FIGURE = [(False, ["scan", "pump"])]
_SCAN_WITH_SMALL_FIGURE = [(False, ["scan", "label"])]
_SCAN_WITH_FAILING_FIGURE = [(False, ["scan", "fails"])]
_SMALL_FIGURE = [(True, ["label"])]
_REPEATED_FIGURE = [(True, ["badge"]), (True, ["badge"])]
_FAILING_FIGURE = [(True, ["fails"])]


async def _ingest(tmp_path, pages) -> str:
    source = tmp_path / "doc.pdf"
    source.write_bytes(_pdf(pages))
    result = await ingest_document(source, "doc.pdf", "pdf")
    return "\n".join(record["chunk"] for record in result.records)


@pytest.mark.parametrize("batched", [False, True], ids=["one-call", "batched"])
@pytest.mark.parametrize(
    ("pages", "mode", "captions", "page_ocr", "image_ocr", "caption"),
    [
        pytest.param(_TEXT_WITH_FIGURES, OcrMode.AUTO, True, 0, 0, 2, id="text-figures"),
        pytest.param(_TEXT_WITH_FIGURES, OcrMode.ALL, True, 2, 0, 2, id="all-reads-each-page"),
        pytest.param(_TEXT_WITH_FIGURES, OcrMode.OFF, True, 0, 0, 2, id="off"),
        pytest.param(_TEXT_WITH_FIGURES, OcrMode.AUTO, False, 0, 2, 0, id="captions-off"),
        pytest.param(_SCAN_WITH_FIGURE, OcrMode.AUTO, True, 1, 0, 1, id="scan-with-figure"),
        pytest.param(_SCAN_WITH_SMALL_FIGURE, OcrMode.AUTO, True, 1, 0, 0, id="scan-small"),
        pytest.param(
            _SCAN_WITH_FAILING_FIGURE, OcrMode.AUTO, True, 1, 0, 1, id="scan-failed-caption"
        ),
        pytest.param(_SMALL_FIGURE, OcrMode.AUTO, True, 0, 1, 0, id="small-figure"),
        pytest.param(_SMALL_FIGURE, OcrMode.ALL, True, 1, 0, 0, id="small-figure-all"),
        pytest.param(_SMALL_FIGURE, OcrMode.OFF, True, 0, 0, 0, id="small-figure-off"),
        pytest.param(_REPEATED_FIGURE, OcrMode.AUTO, True, 0, 0, 1, id="repeated-figure"),
        pytest.param(_FAILING_FIGURE, OcrMode.AUTO, True, 0, 1, 1, id="failed-caption"),
        pytest.param(_FAILING_FIGURE, OcrMode.OFF, True, 0, 0, 1, id="failed-caption-off"),
    ],
)
async def test_vision_requests_per_pdf(
    requests, monkeypatch, tmp_path, batched, pages, mode, captions, page_ocr, image_ocr, caption
):
    monkeypatch.setattr(cfg, "ocr", mode)
    monkeypatch.setattr(cfg, "figure_captions", captions)
    monkeypatch.setattr(cfg, "batch_extraction", batched)
    async with extract_batching():
        await _ingest(tmp_path, pages)
    assert (requests.page_ocr, requests.image_ocr, requests.caption) == (
        page_ocr,
        image_ocr,
        caption,
    )


@pytest.mark.parametrize(
    ("pages", "expected"),
    [
        pytest.param(_SMALL_FIGURE, "words read from label", id="small-figure"),
        pytest.param(_FAILING_FIGURE, "words read from fails", id="failed-caption"),
    ],
)
async def test_a_figure_with_no_caption_keeps_its_text_in_the_index(
    requests, tmp_path, pages, expected
):
    assert expected in await _ingest(tmp_path, pages)


async def test_a_page_forced_to_ocr_keeps_the_text_of_its_small_figure(
    requests, monkeypatch, tmp_path
):
    monkeypatch.setattr(cfg, "force_ocr_pages", [1])
    text = await _ingest(tmp_path, _SMALL_FIGURE)
    assert (requests.page_ocr, requests.image_ocr) == (1, 1)
    assert "words read from label" in text


async def test_a_pdf_in_an_archive_reads_a_small_figure_once(requests, tmp_path):
    source = tmp_path / "bundle.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("doc.pdf", _pdf(_SMALL_FIGURE))
    members = await ingest_archive(source, "bundle.zip", "zip")
    text = "\n".join(record["chunk"] for member in members for record in member.records)
    assert requests.image_ocr == 1
    assert text.count("words read from label") == 1
