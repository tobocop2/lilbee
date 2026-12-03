"""Tests for the progress callback protocol module."""

import pytest

from lilbee.runtime.progress import (
    BatchProgressEvent,
    CrawlDoneEvent,
    CrawlPageEvent,
    CrawlStartEvent,
    EmbedEvent,
    EventType,
    ExtractEvent,
    FileDoneEvent,
    FileStartEvent,
    OcrBackendUsed,
    OcrStartEvent,
    SseEvent,
    SyncDoneEvent,
    noop_callback,
)


class TestNoopCallback:
    def test_noop_accepts_model_event(self) -> None:
        ev = FileStartEvent(file="test.txt", total_files=1, current_file=1)
        noop_callback(EventType.FILE_START, ev)


class TestEventTypes:
    def test_core_event_types_exist(self) -> None:
        assert EventType.FILE_START == "file_start"
        assert EventType.FILE_DONE == "file_done"
        assert EventType.BATCH_PROGRESS == "batch_progress"
        assert EventType.PLAN_PROGRESS == "plan_progress"
        assert EventType.SYNC_DONE == "sync_done"
        assert EventType.EMBED == "embed"
        assert EventType.EXTRACT == "extract"

    def test_no_name_means_two_things_on_the_wire(self) -> None:
        """The SSE layer writes a progress event's value into the ``event:``
        field beside the stream protocol's own names, so a value in both
        enums would reach a client as one name with two meanings."""
        assert not ({e.value for e in EventType} & {e.value for e in SseEvent})

    def test_crawl_event_types(self) -> None:
        assert EventType.CRAWL_START == "crawl_start"
        assert EventType.CRAWL_PAGE == "crawl_page"
        assert EventType.CRAWL_DONE == "crawl_done"

    def test_crawl_error_removed(self) -> None:
        assert not hasattr(EventType, "CRAWL_ERROR")


class TestSseEvent:
    def test_sse_event_values(self) -> None:
        assert SseEvent.TOKEN == "token"
        assert SseEvent.REASONING == "reasoning"
        assert SseEvent.SOURCES == "sources"
        assert SseEvent.ERROR == "error"
        assert SseEvent.DONE == "done"
        assert SseEvent.PROGRESS == "progress"
        assert SseEvent.RETRY == "retry"

    def test_sse_event_is_str(self) -> None:
        assert isinstance(SseEvent.TOKEN, str)


class TestEventModels:
    def test_file_start_event(self) -> None:
        ev = FileStartEvent(file="doc.pdf", total_files=10, current_file=3)
        assert ev.file == "doc.pdf"
        assert ev.total_files == 10
        assert ev.current_file == 3

    def test_file_done_event(self) -> None:
        ev = FileDoneEvent(file="doc.pdf", status="ok", chunks=5)
        assert ev.file == "doc.pdf"
        assert ev.status == "ok"
        assert ev.chunks == 5

    def test_batch_progress_event(self) -> None:
        ev = BatchProgressEvent(file="a.txt", status="ingested", current=3, total=10)
        assert ev.current == 3
        assert ev.total == 10

    def test_extract_event(self) -> None:
        ev = ExtractEvent(file="scan.pdf", page=2, total_pages=8, ocr_backend=OcrBackendUsed.VISION)
        assert ev.page == 2
        assert ev.total_pages == 8
        assert ev.model_dump()["ocr_backend"] == "vision"

    @pytest.mark.parametrize(
        ("backend", "step"),
        [
            (OcrBackendUsed.VISION, "Vision OCR"),
            (OcrBackendUsed.TESSERACT, "Tesseract OCR"),
            (OcrBackendUsed.NONE, "Extracted"),
        ],
    )
    def test_extract_event_step_names_the_backend_that_ran(
        self, backend: OcrBackendUsed, step: str
    ) -> None:
        ev = ExtractEvent(file="a.pdf", page=1, total_pages=1, ocr_backend=backend)
        assert ev.step == step

    def test_ocr_start_status_text_names_the_file_page_count(self) -> None:
        ev = OcrStartEvent(file="mixed.pdf", total_pages=3)
        assert ev.status_text == "Tesseract OCR on mixed.pdf (3 pages in the file)"

    def test_embed_event(self) -> None:
        ev = EmbedEvent(file="notes.md", chunk=5, total_chunks=20)
        assert ev.file == "notes.md"
        assert ev.chunk == 5
        assert ev.total_chunks == 20

    def test_crawl_start_event(self) -> None:
        ev = CrawlStartEvent(url="https://example.com", depth=2)
        assert ev.url == "https://example.com"
        assert ev.depth == 2

    def test_crawl_page_event(self) -> None:
        ev = CrawlPageEvent(url="https://example.com/page", current=3, total=10)
        assert ev.url == "https://example.com/page"
        assert ev.current == 3
        assert ev.total == 10

    def test_crawl_done_event(self) -> None:
        ev = CrawlDoneEvent(pages_crawled=5, files_written=3)
        assert ev.pages_crawled == 5
        assert ev.files_written == 3

    def test_sync_done_event(self) -> None:
        ev = SyncDoneEvent(added=2, updated=1, removed=0, failed=0)
        assert ev.added == 2
        assert ev.updated == 1

    def test_model_dump_roundtrip(self) -> None:
        ev = EmbedEvent(file="f.txt", chunk=1, total_chunks=10)
        dumped = ev.model_dump()
        assert dumped == {"file": "f.txt", "chunk": 1, "total_chunks": 10}
        restored = EmbedEvent(**dumped)
        assert restored == ev


def test_analyze_event_type_and_payload() -> None:
    from lilbee.runtime.progress import AnalyzeEvent

    assert EventType.ANALYZE == "analyze"
    assert AnalyzeEvent(done=2, total=5, file="a.pdf").model_dump() == {
        "done": 2,
        "total": 5,
        "file": "a.pdf",
    }


class TestPartialStatuses:
    def test_file_done_status_decodes_a_wire_value_into_the_enum(self):
        from lilbee.runtime.progress import FileStatus

        event = FileDoneEvent(file="scan.pdf", status="partial", chunks=4)
        assert event.status is FileStatus.PARTIAL
        assert event.model_dump()["status"] == "partial"

    def test_file_done_rejects_a_status_outside_the_set(self):
        import pydantic

        with pytest.raises(pydantic.ValidationError):
            FileDoneEvent(file="scan.pdf", status="half", chunks=4)

    def test_sync_done_partial_count_defaults_to_zero(self):
        from lilbee.runtime.progress import SyncDoneEvent

        assert SyncDoneEvent(added=1, updated=0, removed=0, failed=0).partial == 0


def test_concept_event_type_and_payload() -> None:
    from lilbee.runtime.progress import ConceptEvent

    event = ConceptEvent(done=2, total=5)
    assert EventType.CONCEPT_PROGRESS == "concept_progress"
    assert event.model_dump() == {"done": 2, "total": 5}
    assert event.status_text == "Building the concept graph: 2 of 5 sources"
