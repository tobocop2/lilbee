"""The vision requests one PDF costs when figures are captioned, and the words they index.

The requests are those of a plain extraction with image OCR, minus the image OCR request of
each picture that got a caption.
"""

from __future__ import annotations

import io
import zipfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

import pytest
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from lilbee.app.services import get_services, set_services
from lilbee.core.config import cfg
from lilbee.core.config.enums import OcrMode
from lilbee.data.export import (
    DatasetFormat,
    build_page_dataset,
    deserialize_dataset,
    import_dataset,
    serialize_dataset,
)
from lilbee.data.extract.backends.vision_ocr import VisionOcrBackend
from lilbee.data.extract.document import extract_batching, ingest_archive
from lilbee.data.ingest import ingest_document
from lilbee.data.store import ChunkWrite, PageTextRecord, SourceType, Store
from lilbee.data.types import OcrBackendName
from lilbee.providers.base import ProviderError
from lilbee.vision import FIGURE_CAPTION_PROMPT
from tests.conftest import make_mock_services

_PAGE = (595, 842)
_LOW = (90, 250)
# name -> (pixel size, box on the page); the pixel size tells which image a request carries
_PICTURES = {
    "pump": ((220, 160), (*_LOW, 220, 160)),
    "valve": ((230, 170), (*_LOW, 220, 160)),
    "label": ((400, 30), (90, 450, 400, 30)),
    "fails": ((240, 180), (*_LOW, 240, 180)),
    "blank": ((250, 190), (*_LOW, 250, 190)),
    "badge": ((96, 64), (450, 40, 96, 64)),
    "seal": ((260, 200), (*_LOW, 220, 160)),
    "wide": ((251, 191), (20, 20, 540, 778)),
    "whole": ((253, 193), (15, 30, 560, 770)),
    "scan": ((600, 850), (0, 0, *_PAGE)),
}
_NAMES = {size: name for name, (size, _box) in _PICTURES.items()}
_NO_CAPTION = {"fails", "wide", "whole"}


@dataclass
class _Requests:
    caption: list[str] = field(default_factory=list)
    image_ocr: list[str] = field(default_factory=list)
    page_ocr: int = 0
    page_answer: str = "words read from the page"

    def answer(self, image_bytes: bytes, model: str, prompt: str, **_kwargs: object) -> str:
        name = _NAMES.get(Image.open(io.BytesIO(image_bytes)).size)
        if prompt == FIGURE_CAPTION_PROMPT:
            self.caption.append(str(name))
            if name in _NO_CAPTION:
                raise ProviderError("caption refused")
            return "  " if name == "blank" else f"caption of {name}"
        if name is None:
            self.page_ocr += 1
            return self.page_answer
        self.image_ocr.append(name)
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
    monkeypatch.setattr(cfg, "force_ocr_pages", [])
    monkeypatch.setattr(cfg, "batch_extraction", False)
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


def _picture(name: str) -> ImageReader:
    size = _PICTURES[name][0]
    image = Image.new("RGB", size, "white")
    for x in range(10, size[0] - 10):
        image.putpixel((x, size[1] // 2), (0, 0, 0))
    if name == "seal":
        image.putalpha(Image.linear_gradient("L").resize(size))
    out = io.BytesIO()
    image.save(out, "PNG")
    return ImageReader(io.BytesIO(out.getvalue()))


# page kind -> (text lines, pictures under the pictures of the row)
_TEXT = [f"Line {n} of the native text layer on a page that has text." for n in range(40)]
_KINDS: dict[str, tuple[list[str], list[str]]] = {
    "text": (_TEXT, []),
    "scanned": ([], ["scan"]),
    "sparse": (["Stamped copy"], []),
    "stamped": (["Stamped copy"], ["scan"]),
    "bare": ([], []),
}


def _pdf(kind: str, pictures: list[str], copies: int) -> bytes:
    """A text page, then *copies* pages of *kind* that carry *pictures*."""
    out = io.BytesIO()
    pdf = canvas.Canvas(out, pagesize=_PAGE)
    lines, under = _KINDS[kind]
    for page_lines, placed in [(_TEXT, [])] + [(lines, [*under, *pictures])] * copies:
        for name in placed:
            pdf.drawImage(_picture(name), *_PICTURES[name][1], mask="auto")
        for row, line in enumerate(page_lines):
            pdf.drawString(60, 780 - 16 * row, line)
        pdf.showPage()
    pdf.save()
    return out.getvalue()


@dataclass(frozen=True)
class _Row:
    kind: str
    pictures: tuple[str, ...]
    caption: tuple[str, ...]
    image_ocr: tuple[str, ...]
    page_ocr: int
    ocr: OcrMode = OcrMode.AUTO
    forced: tuple[int, ...] = ()
    captions: bool = True
    batched: bool = False
    copies: int = 1


_P = ("pump",)
_PL = ("pump", "label")
_ALL = OcrMode.ALL
_OFF = OcrMode.OFF
_ROWS = {
    "text-captioned-auto": _Row("text", _P, _P, (), 0),
    "text-captioned-all": _Row("text", _P, _P, (), 2, ocr=_ALL),
    "text-captioned-off": _Row("text", _P, _P, (), 0, ocr=_OFF),
    "text-captioned-batched": _Row("text", _P, _P, (), 0, batched=True),
    "text-captions-off": _Row("text", _P, (), _P, 0, captions=False),
    "text-failed": _Row("text", ("fails",), ("fails",), ("fails",), 0),
    "text-failed-all": _Row("text", ("fails",), ("fails",), ("fails",), 2, ocr=_ALL),
    "text-failed-off": _Row("text", ("fails",), ("fails",), (), 0, ocr=_OFF),
    "text-empty-caption": _Row("text", ("blank",), ("blank",), ("blank",), 0),
    "text-tiny": _Row("text", _PL, _P, ("label",), 0),
    "text-tiny-all": _Row("text", _PL, _P, ("label",), 2, ocr=_ALL),
    "text-tiny-batched": _Row("text", _PL, _P, ("label",), 0, batched=True),
    "text-tiny-forced-listed": _Row("text", _PL, _P, ("label",), 1, forced=(2,)),
    "text-repeated": _Row("text", ("badge",), ("badge",), (), 0, copies=2),
    "text-repeated-tiny": _Row("text", ("label",), (), ("label",), 0, copies=2),
    "text-tiny-off": _Row("text", _PL, _P, (), 0, ocr=_OFF),
    "text-failed-84-percent": _Row("text", ("wide",), ("wide",), ("wide",), 0),
    "text-failed-86-percent": _Row("text", ("whole",), ("whole",), (), 0),
    "scanned-auto": _Row("scanned", _PL, _P, ("label",), 1),
    "scanned-forced-listed": _Row("scanned", _PL, _P, ("label",), 1, forced=(2,)),
    "scanned-forced-unlisted": _Row("scanned", _PL, _P, ("label", "scan"), 1, forced=(1,)),
    "scanned-forced-unlisted-batched": _Row(
        "scanned", _PL, _P, ("label", "scan"), 1, forced=(1,), batched=True
    ),
    "scanned-off": _Row("scanned", _PL, _P, (), 0, ocr=_OFF),
    "sparse-auto": _Row("sparse", _P, _P, (), 1),
    "sparse-forced-unlisted": _Row("sparse", _P, _P, (), 1, forced=(1,)),
    "stamped-auto": _Row("stamped", _P, _P, (), 1),
    "stamped-forced-unlisted": _Row("stamped", _P, _P, (), 1, forced=(1,)),
}


async def _ingest(tmp_path, data: bytes, batched: bool) -> list:
    path = tmp_path / "doc.pdf"
    path.write_bytes(data)
    if not batched:
        return (await ingest_document(path, path.name, "pdf")).records
    async with extract_batching():
        return (await ingest_document(path, path.name, "pdf")).records


def _words(records: list) -> str:
    return " ".join(record["chunk"] for record in records)


@pytest.mark.parametrize("row", _ROWS.values(), ids=_ROWS.keys())
async def test_requests_and_words(requests, monkeypatch, tmp_path, row: _Row) -> None:
    monkeypatch.setattr(cfg, "ocr", row.ocr)
    monkeypatch.setattr(cfg, "force_ocr_pages", list(row.forced))
    monkeypatch.setattr(cfg, "figure_captions", row.captions)
    monkeypatch.setattr(cfg, "batch_extraction", row.batched)

    records = await _ingest(tmp_path, _pdf(row.kind, list(row.pictures), row.copies), row.batched)

    assert Counter(requests.caption) == Counter(row.caption)
    assert Counter(requests.image_ocr) == Counter(row.image_ocr)
    assert requests.page_ocr == row.page_ocr
    words = _words(records)
    for name in row.caption:
        assert (f"caption of {name}" in words) == (name not in _NO_CAPTION | {"blank"})
    for name in row.image_ocr:
        assert f"words read from {name}" in words
    for name in set(row.pictures) - set(row.image_ocr):
        assert f"words read from {name}" not in words


@pytest.mark.parametrize(
    "pictures",
    [("pump", "valve"), ("pump", "seal")],
    ids=["second-in-box", "see-through-on-top"],
)
async def test_each_picture_of_one_box_is_read(requests, tmp_path, pictures) -> None:
    records = await _ingest(tmp_path, _pdf("text", list(pictures), 1), False)

    words = _words(records)
    assert len(requests.caption) == 1
    for name in pictures:
        assert f"caption of {name}" in words or f"words read from {name}" in words
    # the soft mask of the see-through picture is an image of its own
    assert len(requests.image_ocr) == (1 if "valve" in pictures else 2)


async def test_a_repeated_tiny_picture_keeps_its_words_on_each_page(requests, tmp_path) -> None:
    records = await _ingest(tmp_path, _pdf("text", ["label"], 2), False)

    pages = {
        page
        for record in records
        if "words read from label" in record["chunk"]
        for page in range(record["page_start"], record["page_end"] + 1)
    }
    assert {2, 3} <= pages
    assert requests.image_ocr == ["label"]


async def test_a_scan_that_page_ocr_leaves_empty_keeps_its_words(requests, tmp_path) -> None:
    requests.page_answer = ""

    records = await _ingest(tmp_path, _pdf("scanned", ["pump"], 1), False)

    assert "words read from scan" in _words(records)
    assert "caption of pump" in _words(records)


async def test_a_pdf_in_an_archive_reads_a_small_figure_once(requests, tmp_path) -> None:
    source = tmp_path / "bundle.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("doc.pdf", _pdf("text", ["label"], 1))

    members = await ingest_archive(source, "bundle.zip", "zip")

    words = _words([record for member in members for record in member.records])
    assert requests.image_ocr == ["label"]
    assert words.count("words read from label") == 1


async def test_an_imported_dataset_keeps_the_words_of_each_picture(requests, tmp_path) -> None:
    provider = get_services().provider
    embedder = make_mock_services().embedder
    embedder.embed_batch.side_effect = lambda texts, **_: [[0.1] * cfg.embedding_dim for _ in texts]
    origin = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "origin"}))
    copy = Store(cfg.model_copy(update={"lancedb_dir": tmp_path / "copy"}))
    set_services(make_mock_services(provider=provider, store=origin, embedder=embedder))
    path = tmp_path / "doc.pdf"
    path.write_bytes(_pdf("text", ["pump", "label"], 2))
    pages: list[PageTextRecord] = []
    records, meta, _, _ = await ingest_document(path, "doc.pdf", "pdf", page_texts_out=pages)
    write = ChunkWrite(
        source="doc.pdf",
        file_hash="",
        records=[dict(record) for record in records],
        needs_cleanup=False,
        page_texts=[dict(page) for page in pages],
        meta=meta,
    )
    origin.write_chunks_batch([write])

    data = serialize_dataset(build_page_dataset(origin).reader(), DatasetFormat.JSONL)
    set_services(make_mock_services(provider=provider, store=copy, embedder=embedder))
    await import_dataset(copy, deserialize_dataset(data, DatasetFormat.JSONL))

    imported = copy.get_chunks_by_source("doc.pdf", SourceType.IMPORTED)
    for page in (2, 3):
        words = " ".join(chunk.chunk for chunk in imported if chunk.page_start == page)
        assert "Line 0 of the native text layer" in words
        assert "caption of pump" in words
        assert "words read from label" in words


async def _page_rows(tmp_path, kind: str) -> dict[int, str]:
    path = tmp_path / "doc.pdf"
    path.write_bytes(_pdf(kind, ["pump"], 1))
    pages: list[PageTextRecord] = []
    await ingest_document(path, "doc.pdf", "pdf", page_texts_out=pages)
    return {page["page"]: page["text"] for page in pages}


async def test_the_stored_text_of_a_textless_page_is_the_caption(
    requests, monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(cfg, "ocr", OcrMode.OFF)

    rows = await _page_rows(tmp_path, "bare")

    assert rows[2] == "caption of pump"


async def test_the_stored_text_of_a_text_page_starts_with_its_own_text(requests, tmp_path) -> None:
    rows = await _page_rows(tmp_path, "text")

    assert rows[2].startswith("Line 0 of the native text layer")
    assert rows[2].endswith("caption of pump")
