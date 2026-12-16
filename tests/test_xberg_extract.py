"""Tests for the xberg async-extract bridge (lilbee.data.extract.xberg)."""

from __future__ import annotations

import io
import logging
from types import SimpleNamespace
from unittest import mock

import pytest
from xberg import (
    ConcurrencyConfig,
    ExtractedDocument,
    ExtractionConfig,
    PdfBackend,
    PdfConfig,
    ProcessingWarning,
    ProgressEvent,
)

from lilbee.core.config import cfg
from lilbee.core.config.context import config_scope
from lilbee.data.extract import xberg as xberg_extract
from lilbee.data.store import FailedPage
from lilbee.data.types import failed_page_message


class _FakeResult:
    def __init__(self, results, errors=()):
        self.results = list(results)
        self.errors = list(errors)


class _FakeError:
    def __init__(self, index, message):
        self.index = index
        self.message = message


def test_first_returns_single_document():
    doc = object()
    assert xberg_extract._first(_FakeResult([doc]), ExtractionConfig()) is doc


def test_first_raises_with_the_error_message():
    """The failure reason reaches the caller, not the error object's repr.

    xberg's ExtractionErrorItem has no ``__str__``, so formatting the item
    itself yields ``<builtins.ExtractionErrorItem object at 0x...>`` and the
    real reason (a timeout, an unsupported format) never reaches the user.
    """
    err = _FakeError(0, "Extraction timed out after 601000ms (limit: 600000ms)")
    with pytest.raises(RuntimeError, match="timed out after 601000ms"):
        xberg_extract._first(_FakeResult([], errors=[err]), ExtractionConfig())


def test_first_raises_when_no_document():
    with pytest.raises(RuntimeError, match="no document"):
        xberg_extract._first(_FakeResult([]), ExtractionConfig())


@pytest.mark.asyncio
async def test_extract_document_offloads_when_a_loop_is_running():
    """Called from a thread with a live event loop, the sync bridge runs the
    coroutine on a worker thread instead of re-entering the running loop."""
    doc = object()

    async def fake_extract(_input, _config, _on_progress):
        return _FakeResult([doc])

    with mock.patch("xberg.progress.extract", fake_extract):
        out = xberg_extract.extract_document(b"data", "text/plain", config=ExtractionConfig())
    assert out is doc


def _items(n):
    return [
        xberg_extract.BatchItem(f"d{i}".encode(), "text/plain", f"f{i}", None) for i in range(n)
    ]


@pytest.mark.asyncio
async def test_aextract_batch_returns_one_document_per_input():
    docs = [object(), object(), object()]

    async def fake_batch(_inputs, _config, _on_progress):
        return _FakeResult(docs)

    with mock.patch("xberg.progress.extract_batch", fake_batch):
        out = await xberg_extract.aextract_batch(_items(3), ExtractionConfig())
    assert out == docs


@pytest.mark.asyncio
async def test_aextract_batch_maps_errors_back_to_their_input_slot():
    """xberg compacts results to successes; the failed input still gets its error."""
    ok0, ok2 = object(), object()

    async def fake_batch(_inputs, _config, _on_progress):
        # input 1 failed: results holds only the two successes, in input order
        return _FakeResult([ok0, ok2], errors=[_FakeError(1, "bad docx")])

    with mock.patch("xberg.progress.extract_batch", fake_batch):
        out = await xberg_extract.aextract_batch(_items(3), ExtractionConfig())
    assert out[0] is ok0
    assert out[2] is ok2
    assert isinstance(out[1], RuntimeError)
    assert "bad docx" in str(out[1])


@pytest.mark.asyncio
async def test_aextract_batch_passes_per_file_ocr_override():
    """Each item's OCR config rides on that input's FileExtractionConfig."""
    captured = {}
    ocr = object()

    async def fake_batch(inputs, _config, _on_progress):
        captured["configs"] = [inp.config for inp in inputs]
        return _FakeResult([object(), object()])

    items = [
        xberg_extract.BatchItem(b"a", "text/plain", "a", ocr),
        xberg_extract.BatchItem(b"b", "text/plain", "b", None),
    ]
    with mock.patch("xberg.progress.extract_batch", fake_batch):
        await xberg_extract.aextract_batch(items, ExtractionConfig())
    assert captured["configs"][0].ocr is ocr
    assert captured["configs"][1] is None


@pytest.mark.asyncio
async def test_aextract_batch_gives_xberg_each_inputs_bytes_mime_and_filename():
    captured = {}

    async def fake_batch(inputs, _config, _on_progress):
        captured["inputs"] = [(i.bytes, i.mime_type, i.filename) for i in inputs]
        return _FakeResult([object() for _ in inputs])

    items = [
        xberg_extract.BatchItem(b"a", "text/plain", "a.txt", None),
        xberg_extract.BatchItem(b"b", "application/pdf", "b.pdf", None),
    ]
    with mock.patch("xberg.progress.extract_batch", fake_batch):
        await xberg_extract.aextract_batch(items, ExtractionConfig())
    assert captured["inputs"] == [
        (b"a", "text/plain", "a.txt"),
        (b"b", "application/pdf", "b.pdf"),
    ]


@pytest.mark.asyncio
async def test_aextract_batch_refuses_a_result_count_that_differs_from_the_successes():
    """A document lost between xberg and the caller is an error, not a missing slot."""

    async def fake_batch(_inputs, _config, _on_progress):
        return _FakeResult([object(), object()])

    with (
        mock.patch("xberg.progress.extract_batch", fake_batch),
        pytest.raises(ValueError, match="shorter"),
    ):
        await xberg_extract.aextract_batch(_items(3), ExtractionConfig())


@pytest.mark.asyncio
async def test_aextract_document_gives_xberg_the_bytes_mime_and_filename():
    captured = {}

    async def fake_extract(inp, _config, _on_progress):
        captured["input"] = (inp.bytes, inp.mime_type, inp.filename)
        return _FakeResult([object()])

    with mock.patch("xberg.progress.extract", fake_extract):
        await xberg_extract.aextract_document(
            b"data", "text/markdown", filename="notes.md", config=ExtractionConfig()
        )
    assert captured["input"] == (b"data", "text/markdown", "notes.md")


def _page_event(page, input_index=None):
    return ProgressEvent("ocr_page", page, 9, page, "tesseract", input_index)


@pytest.mark.asyncio
async def test_aextract_document_hands_xberg_the_progress_callback():
    seen = []

    async def fake_extract(_input, _config, on_progress):
        on_progress(_page_event(1))
        return _FakeResult([object()])

    with mock.patch("xberg.progress.extract", fake_extract):
        await xberg_extract.aextract_document(
            b"x", config=ExtractionConfig(), on_progress=seen.append
        )
    assert seen == [_page_event(1)]


@pytest.mark.asyncio
async def test_aextract_batch_routes_each_progress_event_to_its_own_input():
    """An item's callback sees only its own input's events; an item without one sees none."""
    first, third = [], []

    async def fake_batch(inputs, _config, on_progress):
        for index in (2, 0, 1, 0):
            on_progress(_page_event(index + 1, index))
        return _FakeResult([object() for _ in inputs])

    items = [
        xberg_extract.BatchItem(b"a", None, "a", None, first.append),
        xberg_extract.BatchItem(b"b", None, "b", None),
        xberg_extract.BatchItem(b"c", None, "c", None, third.append),
    ]
    with mock.patch("xberg.progress.extract_batch", fake_batch):
        await xberg_extract.aextract_batch(items, ExtractionConfig())
    assert first == [_page_event(1, 0), _page_event(1, 0)]
    assert third == [_page_event(3, 2)]


@pytest.mark.asyncio
async def test_aextract_batch_sends_no_progress_callback_when_no_item_has_one():
    captured = {}

    async def fake_batch(inputs, _config, on_progress):
        captured["on_progress"] = on_progress
        return _FakeResult([object() for _ in inputs])

    with mock.patch("xberg.progress.extract_batch", fake_batch):
        await xberg_extract.aextract_batch(_items(2), ExtractionConfig())
    assert captured["on_progress"] is None


@pytest.mark.usefixtures("tessdata_ready")
@pytest.mark.asyncio
async def test_real_xberg_batch_reports_ocr_pages_per_input_under_per_file_ocr_overrides():
    """Real xberg: two PDFs with their own OCR configs each get only their own page events."""
    from xberg import OcrConfig, PageConfig

    from lilbee.data.types import OcrBackendName
    from tests.conftest import make_pdf

    ocr = OcrConfig(backend=OcrBackendName.TESSERACT, language=["eng"])
    two_pages, three_pages = [], []
    items = [
        xberg_extract.BatchItem(make_pdf(pages=2), None, "two.pdf", ocr, two_pages.append),
        xberg_extract.BatchItem(make_pdf(pages=3), None, "three.pdf", ocr, three_pages.append),
    ]
    config = ExtractionConfig(
        pages=PageConfig(extract_pages=True, insert_page_markers=False), force_ocr=True
    )
    docs = await xberg_extract.aextract_batch(items, config)
    assert not [doc for doc in docs if isinstance(doc, Exception)]
    assert sorted(event.completed for event in two_pages) == [1, 2]
    assert {event.total for event in two_pages} == {2}
    assert sorted(event.completed for event in three_pages) == [1, 2, 3]
    assert {event.total for event in three_pages} == {3}


def _capture_extract(captured):
    async def fake_extract(_input, config, _on_progress):
        captured["config"] = config
        return _FakeResult([object()])

    return fake_extract


def _capture_batch(captured):
    async def fake_batch(inputs, config, _on_progress):
        captured["config"] = config
        return _FakeResult([object() for _ in inputs])

    return fake_batch


@pytest.mark.asyncio
async def test_aextract_document_sends_the_configured_concurrency(monkeypatch):
    monkeypatch.setattr(cfg, "extraction_threads", 12)
    captured = {}
    with mock.patch("xberg.progress.extract", _capture_extract(captured)):
        await xberg_extract.aextract_document(
            b"x", "text/plain", config=ExtractionConfig(extraction_timeout_secs=45)
        )
    assert captured["config"].concurrency == ConcurrencyConfig(max_threads=12)
    assert captured["config"].extraction_timeout_secs == 45


@pytest.mark.asyncio
async def test_aextract_batch_sends_the_configured_concurrency(monkeypatch):
    monkeypatch.setattr(cfg, "extraction_threads", 6)
    captured = {}
    with mock.patch("xberg.progress.extract_batch", _capture_batch(captured)):
        await xberg_extract.aextract_batch(_items(2), ExtractionConfig())
    assert captured["config"].concurrency == ConcurrencyConfig(max_threads=6)


@pytest.mark.asyncio
async def test_a_caller_supplied_concurrency_is_replaced(monkeypatch):
    """xberg latches the first extraction's pools, so every call carries the config's."""
    monkeypatch.setattr(cfg, "extraction_threads", 4)
    captured = {}
    stale = ExtractionConfig(concurrency=ConcurrencyConfig(max_threads=1, max_concurrent_ocr=1))
    with mock.patch("xberg.progress.extract", _capture_extract(captured)):
        await xberg_extract.aextract_document(b"x", config=stale)
    assert captured["config"].concurrency == ConcurrencyConfig(max_threads=4)


def test_auto_threads_use_the_cpu_quota(monkeypatch):
    monkeypatch.setattr(cfg, "extraction_threads", 0)
    monkeypatch.setattr(xberg_extract, "cpu_quota", lambda: 32)
    assert xberg_extract._concurrency_config() == ConcurrencyConfig(max_threads=32)


@pytest.mark.asyncio
async def test_extract_document_in_a_running_loop_reads_the_scoped_config():
    """The worker thread that drives the coroutine sees the caller's config_scope."""
    captured = {}
    scoped = cfg.model_copy(update={"extraction_threads": 3})
    with mock.patch("xberg.progress.extract", _capture_extract(captured)), config_scope(scoped):
        xberg_extract.extract_document(b"x", "text/plain", config=ExtractionConfig())
    assert captured["config"].concurrency == ConcurrencyConfig(max_threads=3)


def _doc(failures):
    """A stand-in for xberg's ExtractedDocument carrying only its failed-page list."""
    return SimpleNamespace(ocr_page_failures=failures)


def _failure(page, error, recovered):
    """A stand-in for one xberg OcrPageFailure record."""
    return SimpleNamespace(page=page, error=error, recovered=recovered)


def test_failed_ocr_pages_copies_each_record_of_the_document_in_order():
    doc = _doc([_failure(3, "backend timed out", False), _failure(7, "no content", True)])
    assert xberg_extract.failed_ocr_pages(doc, "scan.pdf") == (
        FailedPage.ocr(3, recovered=False),
        FailedPage.ocr(7, recovered=True),
    )


def test_a_failed_page_carries_lilbees_message_and_the_log_gets_the_parsers(caplog):
    parser_text = "tesseract: image too small [cause chain: PyErr]"
    doc = _doc([_failure(12, parser_text, False)])
    with caplog.at_level("DEBUG", logger=xberg_extract.__name__):
        [page] = xberg_extract.failed_ocr_pages(doc, "manual.pdf")
    assert failed_page_message(page, name="manual.pdf") == (
        "Could not read page 12 of manual.pdf: OCR failed."
    )
    assert parser_text not in repr(page)
    assert caplog.messages == [f"OCR failed on page 12 of manual.pdf: {parser_text}"]


def test_the_parsers_text_stays_off_the_terminal_at_the_cli_log_level():
    """The CLI logs WARNING and above to stderr (cli/app.py); a failed page adds nothing there."""
    parser_text = "tesseract: image too small [cause chain: PyErr]"
    stderr = io.StringIO()
    handler = logging.StreamHandler(stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.WARNING)
    try:
        xberg_extract.failed_ocr_pages(_doc([_failure(12, parser_text, False)]), "manual.pdf")
    finally:
        root.removeHandler(handler)
        root.setLevel(level)
    assert parser_text not in stderr.getvalue()


def test_failed_ocr_pages_is_empty_when_the_document_lists_no_failed_page():
    assert xberg_extract.failed_ocr_pages(_doc(None), "scan.pdf") == ()


def test_failed_ocr_pages_is_empty_for_a_real_document_with_only_ocr_warnings():
    doc = ExtractedDocument(
        content="x",
        mime_type="text/plain",
        processing_warnings=[ProcessingWarning(source="ocr", message="OCR of page 3 failed")],
    )
    assert xberg_extract.failed_ocr_pages(doc, "notes.txt") == ()


def test_failed_ocr_pages_keeps_every_record_of_a_long_list():
    failures = [_failure(number, "boom", False) for number in range(1, 201)]
    pages = xberg_extract.failed_ocr_pages(_doc(failures), "scan.pdf")
    assert [page.page for page in pages] == list(range(1, 201))


def _pdfium_config():
    return ExtractionConfig(pdf_options=PdfConfig(backend=PdfBackend.PDFIUM))


def _pdfium_doc(*messages):
    return SimpleNamespace(
        processing_warnings=[ProcessingWarning("pdf", message) for message in messages]
    )


@pytest.mark.asyncio
async def test_a_pdfium_read_logs_each_processing_warning_of_the_document(caplog):
    doc = _pdfium_doc("the pdfium backend cannot apply pdf_options.extract_tables", "second")

    async def fake_extract(_input, _config, _on_progress):
        return _FakeResult([doc])

    with (
        mock.patch("xberg.progress.extract", fake_extract),
        caplog.at_level(logging.WARNING, logger=xberg_extract.log.name),
    ):
        await xberg_extract.aextract_document(
            b"%PDF", "application/pdf", filename="a.pdf", config=_pdfium_config()
        )
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert messages == [
        "PDF reader pdfium on a.pdf: the pdfium backend cannot apply pdf_options.extract_tables",
        "PDF reader pdfium on a.pdf: second",
    ]


@pytest.mark.asyncio
async def test_the_read_config_not_the_active_setting_decides_whether_warnings_log(caplog):
    """A pdfium config logs while the active setting is native; a native config does not."""
    doc = _pdfium_doc("a limit")

    async def fake_extract(_input, _config, _on_progress):
        return _FakeResult([doc])

    with (
        mock.patch("xberg.progress.extract", fake_extract),
        caplog.at_level(logging.WARNING, logger=xberg_extract.log.name),
    ):
        await xberg_extract.aextract_document(b"%PDF", filename="a.pdf", config=ExtractionConfig())
        assert caplog.records == []
        await xberg_extract.aextract_document(b"%PDF", filename="a.pdf", config=_pdfium_config())
    assert [r.getMessage() for r in caplog.records] == ["PDF reader pdfium on a.pdf: a limit"]


@pytest.mark.asyncio
async def test_a_read_that_asks_for_no_warnings_logs_none_under_pdfium(caplog):
    doc = _pdfium_doc("a limit")

    async def fake_extract(_input, _config, _on_progress):
        return _FakeResult([doc])

    with (
        mock.patch("xberg.progress.extract", fake_extract),
        caplog.at_level(logging.WARNING, logger=xberg_extract.log.name),
    ):
        await xberg_extract.aextract_document(
            b"%PDF", filename="a.pdf", config=_pdfium_config(), log_warnings=False
        )
    assert caplog.records == []


@pytest.mark.asyncio
async def test_a_native_read_with_pdf_options_logs_no_warning_and_adds_no_hint(caplog):
    """A native PdfConfig that carries a flag is not the pdfium reader."""
    config = ExtractionConfig(pdf_options=PdfConfig(backend=PdfBackend.NATIVE, extract_tables=True))
    doc = _pdfium_doc("a limit")

    async def fake_extract(_input, _config, _on_progress):
        return _FakeResult([doc])

    async def failing_extract(_input, _config, _on_progress):
        return _FakeResult([], errors=[_FakeError(0, "pdfium could not open the file")])

    with caplog.at_level(logging.WARNING, logger=xberg_extract.log.name):
        with mock.patch("xberg.progress.extract", fake_extract):
            await xberg_extract.aextract_document(b"%PDF", filename="a.pdf", config=config)
        with (
            mock.patch("xberg.progress.extract", failing_extract),
            pytest.raises(RuntimeError, match=r"^pdfium could not open the file$"),
        ):
            await xberg_extract.aextract_document(b"%PDF", filename="a.pdf", config=config)
    assert caplog.records == []


@pytest.mark.asyncio
async def test_a_pdfium_batch_logs_the_warnings_under_each_inputs_filename(caplog):
    docs = [_pdfium_doc("w0"), _pdfium_doc("w2")]

    async def fake_batch(_inputs, _config, _on_progress):
        return _FakeResult(docs, errors=[_FakeError(1, "bad")])

    with (
        mock.patch("xberg.progress.extract_batch", fake_batch),
        caplog.at_level(logging.WARNING, logger=xberg_extract.log.name),
    ):
        await xberg_extract.aextract_batch(_items(3), _pdfium_config())
    messages = [r.getMessage() for r in caplog.records]
    assert messages == ["PDF reader pdfium on f0: w0", "PDF reader pdfium on f2: w2"]


@pytest.mark.asyncio
async def test_a_missing_pdfium_library_failure_names_the_setting_to_change():
    from xberg.exceptions import MissingDependencyError

    async def fake_extract(_input, _config, _on_progress):
        raise MissingDependencyError("Missing dependency: pdfium: could not load the library")

    with (
        mock.patch("xberg.progress.extract", fake_extract),
        pytest.raises(RuntimeError, match=r"pdfium: could not load.*Set pdf_backend"),
    ):
        await xberg_extract.aextract_document(b"%PDF", config=_pdfium_config())


@pytest.mark.asyncio
async def test_a_missing_pdfium_library_fails_a_batch_naming_the_setting():
    from xberg.exceptions import MissingDependencyError

    async def fake_batch(_inputs, _config, _on_progress):
        raise MissingDependencyError("Missing dependency: pdfium")

    with (
        mock.patch("xberg.progress.extract_batch", fake_batch),
        pytest.raises(RuntimeError, match="Set pdf_backend to native"),
    ):
        await xberg_extract.aextract_batch(_items(1), _pdfium_config())


@pytest.mark.asyncio
async def test_a_pdfium_extraction_error_item_names_the_setting():
    err = _FakeError(0, "pdfium could not open the file")

    async def fake_extract(_input, _config, _on_progress):
        return _FakeResult([], errors=[err])

    with (
        mock.patch("xberg.progress.extract", fake_extract),
        pytest.raises(RuntimeError, match=r"open the file\. Set pdf_backend to native"),
    ):
        await xberg_extract.aextract_document(b"%PDF", config=_pdfium_config())


@pytest.mark.asyncio
async def test_a_batch_error_item_about_pdfium_names_the_setting():
    async def fake_batch(_inputs, _config, _on_progress):
        return _FakeResult([], errors=[_FakeError(0, "pdfium failed.")])

    with mock.patch("xberg.progress.extract_batch", fake_batch):
        result = await xberg_extract.aextract_batch(_items(1), _pdfium_config())
    assert str(result[0]) == "pdfium failed. Set pdf_backend to native to read PDFs without pdfium."


@pytest.mark.asyncio
async def test_a_failure_not_about_pdfium_keeps_its_text_under_either_reader():
    async def fake_extract(_input, _config, _on_progress):
        return _FakeResult([], errors=[_FakeError(0, "timed out")])

    with mock.patch("xberg.progress.extract", fake_extract):
        for config in (ExtractionConfig(), _pdfium_config()):
            with pytest.raises(RuntimeError, match=r"^timed out$"):
                await xberg_extract.aextract_document(b"x", config=config)


@pytest.mark.asyncio
async def test_a_pdfium_failure_under_the_native_reader_keeps_its_text():
    async def fake_extract(_input, _config, _on_progress):
        return _FakeResult([], errors=[_FakeError(0, "pdfium could not open the file")])

    with (
        mock.patch("xberg.progress.extract", fake_extract),
        pytest.raises(RuntimeError, match=r"^pdfium could not open the file$"),
    ):
        await xberg_extract.aextract_document(b"x", config=ExtractionConfig())
