"""The extraction trace: one parseable line per file, a vision line when OCR fired."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

from lilbee.data.extract.trace import (
    ExtractionTrace,
    configure_from_env,
    trace_extraction,
    trace_log,
    vision_log,
)
from lilbee.data.types import OcrReport
from lilbee.runtime.progress import OcrBackendUsed

_VISION = OcrBackendUsed.VISION


@pytest.fixture(autouse=True)
def _restore_logger_levels() -> Iterator[None]:
    """Give back the root, trace and vision logger levels that a test changes."""
    loggers = (logging.getLogger(), trace_log, vision_log)
    levels = [logger.level for logger in loggers]
    yield
    for logger, level in zip(loggers, levels, strict=True):
        logger.setLevel(level)


def _trace(ocr_pages: int = 0, backend: OcrBackendUsed = _VISION, **kw: object) -> ExtractionTrace:
    base: dict[str, object] = {
        "source": "docs/report.pdf",
        "content_type": "application/pdf",
        "elapsed_s": 1.234,
        "page_count": 10,
        "chunk_count": 42,
        "ocr": OcrReport(backend=backend, pages=ocr_pages),
    }
    base.update(kw)
    return ExtractionTrace(**base)  # type: ignore[arg-type]


def test_line_carries_filename_timing_and_counts() -> None:
    line = _trace().as_line()
    assert "source='docs/report.pdf'" in line
    assert "elapsed_ms=1234" in line
    assert "pages=10" in line
    assert "chunks=42" in line
    assert "ocr=vision" in line
    assert "ocr_pages=0" in line
    assert "vision=no" in line


def test_line_names_the_ocr_backend_that_ran() -> None:
    assert "ocr=none ocr_pages=0 vision=no" in _trace(backend=OcrBackendUsed.NONE).as_line()
    tesseract = _trace(ocr_pages=3, backend=OcrBackendUsed.TESSERACT).as_line()
    assert "ocr=tesseract ocr_pages=3 vision=no" in tesseract


def test_used_vision_requires_ocr_pages_and_the_vision_backend() -> None:
    assert _trace(ocr_pages=5).used_vision is True
    assert _trace(ocr_pages=5, backend=OcrBackendUsed.TESSERACT).used_vision is False
    assert _trace(ocr_pages=0).used_vision is False  # all native


def test_native_only_file_emits_no_vision_line(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="lilbee.ingest.vision")
    caplog.set_level(logging.INFO, logger="lilbee.ingest.trace")
    trace_extraction(_trace(ocr_pages=0))
    assert any(r.name == "lilbee.ingest.trace" for r in caplog.records)
    assert not any(r.name == "lilbee.ingest.vision" for r in caplog.records)


def test_scanned_file_emits_a_dedicated_vision_line(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="lilbee.ingest.vision")
    trace_extraction(_trace(ocr_pages=7))
    vision_records = [r for r in caplog.records if r.name == "lilbee.ingest.vision"]
    assert len(vision_records) == 1
    assert "ocr_pages=7" in vision_records[0].getMessage()
    assert "docs/report.pdf" in vision_records[0].getMessage()


def test_env_flag_enables_both_loggers(monkeypatch: pytest.MonkeyPatch) -> None:
    trace_log.setLevel(logging.WARNING)
    vision_log.setLevel(logging.WARNING)
    monkeypatch.setenv("LILBEE_INGEST_TRACE", "1")
    configure_from_env()
    assert trace_log.level == logging.DEBUG  # includes the extract-start debug line
    assert vision_log.level == logging.INFO  # vision lines are INFO, and emit


def test_trace_file_receives_records_when_host_handlers_filter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    # The TUI's root file handler is WARNING+; the dedicated trace file must
    # still receive every INFO line or the extraction report starves.
    from pathlib import Path

    target = Path(str(tmp_path)) / "trace.log"
    monkeypatch.setenv("LILBEE_INGEST_TRACE", "1")
    monkeypatch.setenv("LILBEE_INGEST_TRACE_FILE", str(target))
    configure_from_env()
    try:
        trace_extraction(_trace(ocr_pages=3))
        for handler in [*trace_log.handlers, *vision_log.handlers]:
            handler.flush()
        text = target.read_text()
        assert "extract source=" in text and "vision-ocr source=" in text
        configure_from_env()  # idempotent: same file re-configured adds no dup handler
        resolved = str(target.absolute())
        dups = [h for h in trace_log.handlers if getattr(h, "baseFilename", "") == resolved]
        assert len(dups) == 1
    finally:
        for logger in (trace_log, vision_log):
            for handler in list(logger.handlers):
                logger.removeHandler(handler)
                handler.close()


def test_trace_surfaces_under_a_warning_root(monkeypatch: pytest.MonkeyPatch) -> None:
    # The real failure mode: root at WARNING (lilbee's default) silently drops
    # INFO trace lines. The env flag must lift the named loggers so records emit.
    logging.getLogger().setLevel(logging.WARNING)
    trace_log.setLevel(logging.WARNING)
    vision_log.setLevel(logging.WARNING)
    monkeypatch.setenv("LILBEE_INGEST_TRACE", "1")
    configure_from_env()
    assert trace_log.isEnabledFor(logging.INFO)
    assert vision_log.isEnabledFor(logging.INFO)
