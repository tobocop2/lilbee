"""Tests for the OpenAI-shaped error envelope."""

from __future__ import annotations

import pytest

from lilbee.core.client_text import for_client
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.server_registry import ConfigReadError
from lilbee.server.chat_completions_api.errors import (
    COMPLETIONS_ERROR_TYPES,
    CompletionsErrorCode,
    classify_provider_error,
    completions_error_body,
)
from lilbee.server.chat_dispatch.dispatch import (
    ModelDoesNotSupportToolsError,
    ModelNotFoundError,
)


class TestCompletionsErrorBody:
    def test_model_not_found_shape(self) -> None:
        body = completions_error_body(CompletionsErrorCode.MODEL_NOT_FOUND, "Model 'foo' not found")
        assert body == {
            "error": {
                "message": "Model 'foo' not found",
                "type": "invalid_request_error",
                "code": "model_not_found",
            }
        }

    def test_model_does_not_support_tools_is_invalid_request_error(self) -> None:
        body = completions_error_body(
            CompletionsErrorCode.MODEL_DOES_NOT_SUPPORT_TOOLS, "no tools for x"
        )
        assert body["error"]["type"] == "invalid_request_error"
        assert body["error"]["code"] == "model_does_not_support_tools"

    def test_authentication_error_type(self) -> None:
        body = completions_error_body(CompletionsErrorCode.INVALID_API_KEY, "Bad token")
        assert body["error"]["type"] == "authentication_error"
        assert body["error"]["code"] == "invalid_api_key"

    def test_rate_limit_exceeded_is_rate_limit_error(self) -> None:
        body = completions_error_body(CompletionsErrorCode.RATE_LIMIT_EXCEEDED, "Backend busy")
        assert body["error"]["type"] == "rate_limit_error"

    def test_internal_error_is_api_error(self) -> None:
        body = completions_error_body(CompletionsErrorCode.INTERNAL_ERROR, "boom")
        assert body["error"]["type"] == "api_error"


class TestCompletionsErrorCodeEnum:
    def test_codes_compare_equal_to_their_string_form(self) -> None:
        assert CompletionsErrorCode.MODEL_NOT_FOUND == "model_not_found"
        assert CompletionsErrorCode.INVALID_API_KEY == "invalid_api_key"

    def test_every_code_has_a_type_mapping(self) -> None:
        for code in CompletionsErrorCode:
            assert code in COMPLETIONS_ERROR_TYPES, code


class TestUnmappedCodeDegrades:
    def test_a_code_with_no_type_mapping_still_builds_a_body(self) -> None:
        """A bare subscript turned a handled 4xx into a 500 while building the
        error body. test_every_code_has_a_type_mapping guards completeness."""
        body = completions_error_body("zzz_unknown", "wat")  # type: ignore[arg-type]
        assert body["error"]["message"] == "wat"
        assert body["error"]["type"] == "invalid_request_error"


class TestClassifyProviderError:
    def test_model_not_found_error_maps_to_404(self) -> None:
        result = classify_provider_error(ModelNotFoundError("foo"))
        assert result is not None
        assert result.http_status == 404
        assert result.code == CompletionsErrorCode.MODEL_NOT_FOUND
        assert "foo" in result.message

    def test_no_tool_support_error_maps_to_400(self) -> None:
        result = classify_provider_error(ModelDoesNotSupportToolsError("foo"))
        assert result is not None
        assert result.http_status == 400
        assert result.code == CompletionsErrorCode.MODEL_DOES_NOT_SUPPORT_TOOLS
        assert result.message == (
            "Model 'foo' does not support tool calls. Pick a chat model "
            "with a tool-aware chat template, or remove tools from the request."
        )

    def test_an_unreadable_config_maps_to_503_internal_error_with_its_text(self) -> None:
        text = "Could not read config.toml: Permission denied"
        result = classify_provider_error(for_client(ConfigReadError(text)))
        assert result is not None
        assert result.http_status == 503
        assert result.code == CompletionsErrorCode.INTERNAL_ERROR
        assert result.message == text
        body = completions_error_body(result.code, result.message)
        assert body["error"]["code"] == "internal_error"

    def test_a_backend_failure_logs_one_warning_with_its_kind(self, caplog) -> None:
        error = ProviderError("upstream body", kind=ProviderErrorKind.CONNECTION)
        with caplog.at_level("WARNING"):
            classify_provider_error(error)
        assert len(caplog.records) == 1
        record = caplog.records[0]
        assert record.name == "lilbee.server.chat_completions_api.errors"
        assert record.levelname == "WARNING"
        assert record.getMessage() == "Chat backend failure (connection)"
        assert record.exc_info is not None
        assert record.exc_info[1] is error

    def test_context_overflow_maps_to_400(self) -> None:
        result = classify_provider_error(
            for_client(ProviderError("too long", kind=ProviderErrorKind.CONTEXT_OVERFLOW))
        )
        assert result is not None
        assert result.http_status == 400
        assert result.code == CompletionsErrorCode.CONTEXT_LENGTH_EXCEEDED
        assert result.message == "too long"

    def test_provider_not_found_maps_to_404(self) -> None:
        result = classify_provider_error(ProviderError("missing", kind=ProviderErrorKind.NOT_FOUND))
        assert result is not None
        assert result.http_status == 404
        assert result.code == CompletionsErrorCode.MODEL_NOT_FOUND

    @pytest.mark.parametrize(
        ("kind", "status", "code"),
        [
            (ProviderErrorKind.BAD_REQUEST, 400, CompletionsErrorCode.INVALID_REQUEST),
            (ProviderErrorKind.AUTH, 401, CompletionsErrorCode.INVALID_API_KEY),
            (ProviderErrorKind.RATE_LIMIT, 429, CompletionsErrorCode.RATE_LIMIT_EXCEEDED),
        ],
    )
    def test_client_input_kinds_keep_status_code_and_message(self, kind, status, code) -> None:
        """These describe the caller's own request, so the text helps them."""
        result = classify_provider_error(
            for_client(ProviderError("the original message", kind=kind))
        )
        assert result is not None
        assert result.http_status == status
        assert result.code == code
        assert result.message == "the original message"

    @pytest.mark.parametrize(
        ("kind", "status"),
        [(ProviderErrorKind.CONNECTION, 503), (ProviderErrorKind.SERVER, 502)],
    )
    def test_backend_failure_text_is_not_returned_to_the_caller(self, kind, status, caplog) -> None:
        """Backend failure text carries the upstream body and the dead
        server's stderr: loopback ports, engine paths, CUDA failures."""
        leak = "HTTP 502: bind 127.0.0.1:8137 failed, /opt/engine/llama-server died"
        with caplog.at_level("WARNING"):
            result = classify_provider_error(ProviderError(leak, kind=kind))
        assert result is not None
        assert result.http_status == status
        assert result.code == CompletionsErrorCode.INTERNAL_ERROR
        assert "127.0.0.1" not in result.message
        assert "/opt/engine" not in result.message
        assert leak in caplog.text

    def test_unknown_provider_kind_returns_none(self) -> None:
        assert classify_provider_error(ProviderError("x", kind=ProviderErrorKind.UNKNOWN)) is None

    def test_unrelated_exception_returns_none(self) -> None:
        assert classify_provider_error(ValueError("nope")) is None


def test_an_engine_the_cpu_cannot_run_is_a_503_with_no_engine_text() -> None:
    error = ProviderError("Xeon at 127.0.0.1", kind=ProviderErrorKind.CPU_UNSUPPORTED)
    result = classify_provider_error(error)
    assert result is not None
    assert result.http_status == 503
    assert "127.0.0.1" not in result.message


def test_an_engine_whose_gpu_did_not_start_is_a_503_with_no_engine_text() -> None:
    error = ProviderError("log at /opt/engine", kind=ProviderErrorKind.GPU_START_FAILED)
    result = classify_provider_error(error)
    assert result is not None
    assert result.http_status == 503
    assert "/opt/engine" not in result.message


def test_an_engine_missing_a_library_is_a_503_with_no_engine_text() -> None:
    error = ProviderError(
        "The engine needs the library libfoo.so.3 at /opt/engine",
        kind=ProviderErrorKind.MISSING_LIBRARY,
    )
    result = classify_provider_error(error)
    assert result is not None
    assert result.http_status == 503
    assert "/opt/engine" not in result.message


def test_an_unsupported_architecture_is_a_503_that_passes_its_plain_text_through() -> None:
    text = "The engine cannot load m: it uses the architecture 'fakearch'."
    result = classify_provider_error(
        for_client(ProviderError(text, kind=ProviderErrorKind.UNSUPPORTED_ARCHITECTURE))
    )
    assert result is not None
    assert result.http_status == 503
    assert result.code == CompletionsErrorCode.INTERNAL_ERROR
    assert result.message == text
