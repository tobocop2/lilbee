"""Integration tests for PDF extraction: scanned documents, OCR fallbacks.

Uses a rasterized PDF fixture (no selectable text) to exercise the full
extraction pipeline including Tesseract OCR and vision model fallbacks.

Requires: xberg, Tesseract (for OCR tests), a vision model (for vision tests).
Skipped automatically when dependencies are not available.

Run with:
    uv run pytest tests/integration/test_pdf_integration.py -v -m slow
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from lilbee.app.services import get_services
from lilbee.app.services import reset_services as reset_provider
from lilbee.core.config import cfg
from lilbee.core.config.enums import OcrMode
from lilbee.data.ingest import sync
from lilbee.data.store import SourceType
from lilbee.providers.fleet.engines import LLAMA
from tests.integration.conftest import EMBED_ENTRY

pytestmark = pytest.mark.slow

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SCANNED_PDF = FIXTURES_DIR / "scanned_maintenance.pdf"


@pytest.fixture(scope="module")
def pdf_pipeline(tmp_path_factory, _integration_loop):
    """Set up a pipeline with the scanned PDF fixture.
    Module-scoped: creates temp dirs, copies fixture, runs sync, yields data.
    Uses the llama-server fleet with real models so the full RAG pipeline works.
    """
    from lilbee.app.services import reset_services
    from lilbee.catalog import download_model
    from tests.integration.conftest import _resolve_installed_ref

    snapshot = cfg.model_copy()
    tmp = tmp_path_factory.mktemp("pdf_integration")
    docs_dir = tmp / "documents"
    data_dir = tmp / "data"
    lancedb_dir = data_dir / "lancedb"

    docs_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    # Copy scanned PDF fixture
    shutil.copy2(SCANNED_PDF, docs_dir / "scanned_maintenance.pdf")

    # Configure lilbee for the local engine
    cfg.llm_provider = "auto"
    cfg.documents_dir = docs_dir
    cfg.data_dir = data_dir
    cfg.data_root = tmp
    cfg.lancedb_dir = lancedb_dir
    cfg.query_expansion_count = 0
    cfg.concept_graph = False
    cfg.hyde = False
    reset_provider()
    reset_services()

    # Download embedding model
    embed_entry = EMBED_ENTRY
    download_model(embed_entry, engine=LLAMA)
    cfg.embedding_model = _resolve_installed_ref(embed_entry.hf_repo)

    # Run sync (will use Tesseract OCR if available, otherwise skip PDF)
    _integration_loop.run_until_complete(sync(quiet=True))

    yield {
        "tmp": tmp,
        "docs_dir": docs_dir,
        "data_dir": data_dir,
        "lancedb_dir": lancedb_dir,
    }

    reset_provider()
    reset_services()
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


class TestPdfExtraction:
    """Verify scanned PDFs are extracted, indexed, and searchable."""

    @pytest.mark.skipif(
        not shutil.which("tesseract"),
        reason="Tesseract not installed",
    )
    def test_scanned_pdf_indexed(self, pdf_pipeline):
        """Scanned PDF is ingested and appears in the store."""
        pdf_rows = get_services().store.get_chunks_by_source(
            "scanned_maintenance.pdf", SourceType.DOCUMENT
        )
        assert len(pdf_rows) > 0, "No chunks from scanned PDF"

    @pytest.mark.skipif(
        not shutil.which("tesseract"),
        reason="Tesseract not installed",
    )
    def test_search_finds_pdf_content(self, pdf_pipeline):
        """Searching for 'oil change' returns results from the scanned PDF."""
        results = get_services().searcher.search("oil change", top_k=5)
        sources = [r.source for r in results]
        assert "scanned_maintenance.pdf" in sources, (
            f"Expected scanned_maintenance.pdf in sources, got {sources}"
        )

    @pytest.mark.skipif(
        not shutil.which("tesseract"),
        reason="Tesseract not installed",
    )
    def test_search_result_source_is_pdf(self, pdf_pipeline):
        """Search results from the PDF have the correct source filename."""
        results = get_services().searcher.search("vehicle maintenance", top_k=5)
        pdf_results = [r for r in results if r.source == "scanned_maintenance.pdf"]
        assert len(pdf_results) > 0
        for r in pdf_results:
            assert r.source == "scanned_maintenance.pdf"


class TestTesseractOcrFallback:
    """Verify Tesseract OCR extraction on scanned PDFs."""

    @pytest.mark.skipif(
        not shutil.which("tesseract"),
        reason="Tesseract not installed",
    )
    async def test_tesseract_extracts_text(self):
        """Tesseract OCR produces non-empty text from the scanned PDF fixture."""
        from xberg import ExtractionConfig, OcrConfig

        from lilbee.data.extract.xberg import aextract_document

        config = ExtractionConfig(
            ocr=OcrConfig(backend="tesseract", language=["eng"]), force_ocr=True
        )
        doc = await aextract_document(
            SCANNED_PDF.read_bytes(),
            mime_type="application/pdf",
            filename=SCANNED_PDF.name,
            config=config,
        )
        assert len(doc.content.strip()) > 0, "Tesseract produced empty text"

    @pytest.mark.skipif(
        not shutil.which("tesseract"),
        reason="Tesseract not installed",
    )
    async def test_tesseract_reads_the_numbered_list_as_a_list(self, monkeypatch):
        """The scanned list stays a list, and its text appears once.

        xberg 1.1.0 read the numbered list on this page as a three-column table
        and put the page text in the document twice. Both are fixed in 1.1.2,
        so lilbee's shipped OCR config carries no output_format workaround.
        """
        from lilbee.data.extract.xberg import aextract_document
        from lilbee.data.ingest import ExtractMode, extraction_config
        from lilbee.data.types import OcrBackendName

        # The Tesseract branch is the subject: a configured vision model would
        # route this page to lilbee's own backend instead.
        monkeypatch.setattr(cfg, "vision_model", "")
        config = extraction_config(ExtractMode.PAGINATED)
        assert config.ocr.backend == OcrBackendName.TESSERACT

        doc = await aextract_document(
            SCANNED_PDF.read_bytes(),
            mime_type="application/pdf",
            filename=SCANNED_PDF.name,
            config=config,
        )
        page = doc.pages[0].content
        assert "| --- |" not in page, f"Page read as a markdown table: {page}"
        assert not doc.tables, f"List page reported {len(doc.tables)} tables"
        repeated = [
            line for line in page.split("\n") if line.strip() and doc.content.count(line) > 1
        ]
        assert not repeated, f"Page lines repeated in document content: {repeated}"

    @pytest.mark.skipif(
        not shutil.which("tesseract"),
        reason="Tesseract not installed",
    )
    async def test_tesseract_extracts_known_phrases(self):
        """Tesseract OCR captures key phrases from the scanned document."""
        from xberg import ExtractionConfig, OcrConfig

        from lilbee.data.extract.xberg import aextract_document

        config = ExtractionConfig(
            ocr=OcrConfig(backend="tesseract", language=["eng"]), force_ocr=True
        )
        doc = await aextract_document(
            SCANNED_PDF.read_bytes(),
            mime_type="application/pdf",
            filename=SCANNED_PDF.name,
            config=config,
        )
        text_lower = doc.content.lower()
        # At least some of the rendered text should be recognized
        recognized = any(
            phrase in text_lower
            for phrase in ["oil", "maintenance", "filter", "quarts", "engine", "dipstick"]
        )
        assert recognized, f"No expected phrases found in OCR output: {text_lower[:200]}"


def _vision_model_available() -> bool:
    """Check if a vision model is configured and its file exists locally."""
    try:
        from lilbee.providers.engine_params import resolve_model_path

        if not cfg.vision_model:
            return False
        resolve_model_path(cfg.vision_model)
        return True
    except Exception:
        return False


class TestVisionOcrFallback:
    """Vision OCR through the registered lilbee-vision xberg backend."""

    async def _vision_extract(self) -> str:
        from xberg import ExtractionConfig, OcrConfig

        from lilbee.app.services import get_services
        from lilbee.data.extract.backends import BackendKind, sync_xberg_backend
        from lilbee.data.extract.xberg import aextract_document
        from lilbee.data.types import OcrBackendName

        sync_xberg_backend(BackendKind.OCR, get_services().provider)
        config = ExtractionConfig(
            ocr=OcrConfig(backend=OcrBackendName.LILBEE_VISION), force_ocr=True
        )
        doc = await aextract_document(
            SCANNED_PDF.read_bytes(),
            mime_type="application/pdf",
            filename=SCANNED_PDF.name,
            config=config,
        )
        return doc.content

    @pytest.mark.skipif(
        not _vision_model_available(),
        reason="No vision-capable model available locally",
    )
    async def test_vision_extracts_text(self):
        """Vision OCR via the registered backend produces non-empty text."""
        content = await self._vision_extract()
        assert len(content.strip()) > 0, "Vision OCR produced empty text"

    @pytest.mark.skipif(
        not _vision_model_available(),
        reason="No vision-capable model available locally",
    )
    async def test_vision_extracts_known_phrases(self):
        """Vision OCR via the registered backend captures key phrases."""
        text_lower = (await self._vision_extract()).lower()
        recognized = any(
            phrase in text_lower for phrase in ["oil", "maintenance", "filter", "quarts", "engine"]
        )
        assert recognized, f"No expected phrases found in vision output: {text_lower[:200]}"


def _image_only_pdf(page_texts: list[str]) -> bytes:
    """A PDF whose pages are images of *page_texts*, with no text layer."""
    import io

    from PIL import Image, ImageDraw, ImageFont

    images = []
    for text in page_texts:
        image = Image.new("L", (1275, 1650), 255)
        ImageDraw.Draw(image).text((100, 200), text, fill=0, font=ImageFont.load_default(48))
        images.append(image)
    buf = io.BytesIO()
    first, *rest = images
    first.save(buf, format="PDF", save_all=True, append_images=rest, resolution=150)
    return buf.getvalue()


@pytest.mark.skipif(not shutil.which("tesseract"), reason="Tesseract not installed")
class TestForceOcrPagesReplacesAutomaticOcr:
    """xberg page-OCRs only the listed pages; a scanned page outside the list keeps
    the text that OCR of its picture finds (xberg 1.3.8, GH#2068)."""

    PDF = _image_only_pdf(
        ["First page reads alpha bravo charlie", "Second page reads delta echo foxtrot"]
    )

    def _page_texts(self) -> list[str]:
        from lilbee.data.extract.document import extraction_config
        from lilbee.data.extract.xberg import extract_document
        from lilbee.data.types import ExtractMode

        doc = extract_document(
            self.PDF,
            "application/pdf",
            filename="scan.pdf",
            config=extraction_config(ExtractMode.PAGINATED),
        )
        return [page.content.strip() for page in doc.pages]

    @pytest.fixture(autouse=True)
    def _tesseract(self, monkeypatch):
        monkeypatch.setattr(cfg, "vision_model", "")
        monkeypatch.setattr(cfg, "ocr", OcrMode.AUTO)

    def test_default_settings_ocr_every_scanned_page(self, monkeypatch):
        monkeypatch.setattr(cfg, "force_ocr_pages", [])
        first, second = self._page_texts()
        assert "alpha" in first
        assert "delta" in second

    def test_force_ocr_pages_keeps_picture_text_of_unlisted_scanned_pages(self, monkeypatch):
        monkeypatch.setattr(cfg, "force_ocr_pages", [1])
        first, second = self._page_texts()
        assert "alpha" in first
        assert "delta" in second
