"""Tests for the lilbee vision OCR backend (xberg custom OCR plugin)."""

from __future__ import annotations

import threading

import pytest

from lilbee.data.extract.backends.vision_ocr import (
    VisionOcrBackend,
    backend_options_for,
    ocr_request,
    ocr_requests,
)
from lilbee.data.types import MARKDOWN_MIME, OcrBackendName
from lilbee.runtime.cancellation import TaskCancelledError


def _backend(ocr_fn=None, model="vendor/glm-ocr"):
    calls: list[tuple] = []

    def default_fn(image_bytes, model, prompt, *, timeout, cancel):
        calls.append((image_bytes, model, prompt, timeout, cancel))
        return "# extracted"

    be = VisionOcrBackend(
        ocr_fn=ocr_fn or default_fn, model_ref_fn=lambda: model, slot_limit_fn=lambda: 1
    )
    return be, calls


def _cfg(*, vlm_prompt=None, backend_options=None):
    """The native xberg OcrConfig object xberg hands process_image."""
    from xberg import OcrConfig

    return OcrConfig(
        backend=OcrBackendName.LILBEE_VISION,
        vlm_prompt=vlm_prompt,
        backend_options=backend_options,
    )


class TestProtocol:
    def test_name_is_enum_value(self):
        be, _ = _backend()
        assert be.name() == OcrBackendName.LILBEE_VISION == "lilbee-vision"

    def test_backend_type_is_custom(self):
        from xberg import OcrBackendType

        be, _ = _backend()
        assert be.backend_type() == OcrBackendType.CUSTOM

    def test_supports_all_languages(self):
        be, _ = _backend()
        assert be.supported_languages() == []
        assert be.supports_language("eng") is True
        assert be.supports_language("zho") is True

    def test_version_is_str(self):
        be, _ = _backend()
        assert isinstance(be.version(), str) and be.version()

    def test_version_falls_back_when_package_missing(self, monkeypatch):
        from importlib.metadata import PackageNotFoundError

        from lilbee.data.extract.backends import vision_ocr as mod

        def _raise(_name):
            raise PackageNotFoundError

        monkeypatch.setattr(mod, "version", _raise)
        be, _ = _backend()
        assert be.version() == "0"

    def test_initialize_shutdown_noop(self):
        be, _ = _backend()
        assert be.initialize() is None
        assert be.shutdown() is None

    def test_capability_flags_are_image_only(self):
        be, _ = _backend()
        assert be.supports_table_detection() is False
        assert be.supports_document_processing() is False
        assert be.emits_structured_markdown() is False

    def test_process_image_file_reads_bytes_and_delegates(self, tmp_path):
        be, calls = _backend()
        img = tmp_path / "scan.png"
        img.write_bytes(b"PNG-on-disk")
        out = be.process_image_file(str(img), _cfg())
        assert out.content == "# extracted"
        assert out.mime_type == MARKDOWN_MIME
        assert calls[0][0] == b"PNG-on-disk"

    def test_process_document_is_unsupported(self):
        import pytest

        be, _ = _backend()
        with pytest.raises(NotImplementedError):
            be.process_document("/tmp/doc.pdf", _cfg())


class TestProcessImage:
    def test_returns_extracted_document(self):
        """xberg expects a native ExtractedDocument back, with the OCR text as markdown."""
        from xberg import ExtractedDocument

        be, _ = _backend()
        out = be.process_image(b"PNG", _cfg())
        assert isinstance(out, ExtractedDocument)
        assert out.content == "# extracted"
        assert out.mime_type == MARKDOWN_MIME

    def test_passes_model_and_resolved_prompt(self):
        be, calls = _backend(model="vendor/glm-ocr")
        be.process_image(b"PNG", _cfg())
        _, model, prompt, _, _ = calls[0]
        assert model == "vendor/glm-ocr"
        # glm-ocr has a native prompt; resolve_ocr_prompt picks it, not the generic one.
        assert prompt == "OCR"

    def test_vlm_prompt_overrides_resolved(self):
        be, calls = _backend()
        be.process_image(b"PNG", _cfg(vlm_prompt="custom prompt"))
        assert calls[0][2] == "custom prompt"

    def test_request_context_supplies_timeout(self):
        be, calls = _backend()
        with ocr_request(timeout=12.5) as request:
            be.process_image(b"PNG", _cfg(backend_options=backend_options_for(request.token)))
        assert calls[0][3] == 12.5

    def test_a_set_cancel_stops_the_next_page_before_the_model_call(self):
        cancel = threading.Event()
        be, calls = _backend()
        with ocr_request(cancel=cancel) as request:
            options = _cfg(backend_options=backend_options_for(request.token))
            be.process_image(b"PAGE1", options)
            assert not request.cancel_refused.is_set()
            cancel.set()
            with pytest.raises(TaskCancelledError):
                be.process_image(b"PAGE2", options)
            assert request.cancel_refused.is_set()
        assert [(call[0], call[4]) for call in calls] == [(b"PAGE1", cancel)]

    @pytest.mark.parametrize("cancel_set", [True, False])
    def test_a_cancel_raised_by_the_ocr_function_is_recorded_only_under_a_set_cancel(
        self, cancel_set
    ):
        """The model call's own cancel counts as a refusal only when the cancel is set."""
        cancel = threading.Event()

        def _cancelling_fn(image_bytes, model, prompt, *, timeout, cancel):
            if cancel_set:
                cancel.set()
            raise TaskCancelledError

        be, _ = _backend(ocr_fn=_cancelling_fn)
        with ocr_request(cancel=cancel) as request, pytest.raises(TaskCancelledError):
            be.process_image(b"PNG", _cfg(backend_options=backend_options_for(request.token)))
        assert request.cancel_refused.is_set() is cancel_set

    @pytest.mark.parametrize("options", [None, "null", "{}", "not-json", "123"])
    def test_a_call_that_names_no_request_is_read_with_no_timeout(self, options):
        be, calls = _backend()
        with ocr_request(timeout=7.5):
            be.process_image(b"PNG", _cfg(backend_options=options))
        assert calls[0][3] == 0.0

    @pytest.mark.parametrize("options", [backend_options_for("unknown-token"), '{"req": 5}'])
    def test_a_page_of_an_unknown_request_is_refused(self, options):
        be, calls = _backend()
        with ocr_request(timeout=7.5), pytest.raises(TaskCancelledError, match="has ended"):
            be.process_image(b"PNG", _cfg(backend_options=options))
        assert calls == []

    def test_a_page_of_an_ended_request_is_refused(self):
        be, calls = _backend()
        with ocr_request() as request:
            options = _cfg(backend_options=backend_options_for(request.token))
        with pytest.raises(TaskCancelledError, match="has ended"):
            be.process_image(b"PNG", options)
        assert calls == []

    def test_set_cancel_signal_raises_without_calling_the_ocr_function(self):
        be, calls = _backend()
        cancel = threading.Event()
        cancel.set()
        with ocr_request(cancel=cancel) as request, pytest.raises(TaskCancelledError):
            be.process_image(b"PNG", _cfg(backend_options=backend_options_for(request.token)))
        assert calls == []
        assert request.cancel_refused.is_set()

    def test_unset_cancel_signal_calls_the_ocr_function(self):
        be, calls = _backend()
        with ocr_request(timeout=4.0, cancel=threading.Event()) as request:
            doc = be.process_image(b"PNG", _cfg(backend_options=backend_options_for(request.token)))
        assert doc.content == "# extracted"
        assert calls[0][3] == 4.0


class TestRegistry:
    def test_token_registered_within_scope_and_cleaned_after(self):
        with ocr_request(timeout=3.0) as request:
            ctx = ocr_requests.get(request.token)
            assert ctx is request and ctx.timeout == 3.0
            assert ctx.cancel is None
        assert ocr_requests.get(request.token) is None

    def test_get_none_token_returns_none(self):
        assert ocr_requests.get(None) is None

    def test_backend_options_round_trip(self):
        be, calls = _backend()
        with ocr_request(timeout=7.0) as request:
            be.process_image(b"PNG", _cfg(backend_options=backend_options_for(request.token)))
        assert calls[0][3] == 7.0
