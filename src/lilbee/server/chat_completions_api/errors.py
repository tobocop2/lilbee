"""Error envelope and code/type taxonomy for the chat-completions surface."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from lilbee.core.client_text import client_text
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.server_registry import ConfigReadError
from lilbee.server.chat_dispatch.dispatch import (
    ModelDoesNotSupportToolsError,
    ModelNotFoundError,
)
from lilbee.server.provider_status import retry_after_headers
from lilbee.server.route_names import name_routes

log = logging.getLogger(__name__)


class CompletionsErrorCode(StrEnum):
    """Stable error-code vocabulary for the chat-completions surface."""

    INVALID_REQUEST = "invalid_request"
    MODEL_NOT_FOUND = "model_not_found"
    MODEL_DOES_NOT_SUPPORT_TOOLS = "model_does_not_support_tools"
    CONTEXT_LENGTH_EXCEEDED = "context_length_exceeded"
    INVALID_API_KEY = "invalid_api_key"
    RATE_LIMIT_EXCEEDED = "rate_limit_exceeded"
    INTERNAL_ERROR = "internal_error"
    ENGINE_MISSING = "engine_missing"


_FALLBACK_ERROR_TYPE = "invalid_request_error"

COMPLETIONS_ERROR_TYPES: dict[CompletionsErrorCode, str] = {
    CompletionsErrorCode.INVALID_REQUEST: "invalid_request_error",
    CompletionsErrorCode.MODEL_NOT_FOUND: "invalid_request_error",
    CompletionsErrorCode.MODEL_DOES_NOT_SUPPORT_TOOLS: "invalid_request_error",
    CompletionsErrorCode.CONTEXT_LENGTH_EXCEEDED: "invalid_request_error",
    CompletionsErrorCode.INVALID_API_KEY: "authentication_error",
    CompletionsErrorCode.RATE_LIMIT_EXCEEDED: "rate_limit_error",
    CompletionsErrorCode.INTERNAL_ERROR: "api_error",
    CompletionsErrorCode.ENGINE_MISSING: "api_error",
}


def completions_error_body(code: CompletionsErrorCode, message: str) -> dict[str, Any]:
    """Build the JSON body for an error response."""
    return {
        "error": {
            "message": message,
            # .get, not a subscript: this map is hand-maintained alongside the
            # enum, and a missing entry would turn a handled 4xx into a 500.
            "type": COMPLETIONS_ERROR_TYPES.get(code, _FALLBACK_ERROR_TYPE),
            "code": str(code),
        }
    }


@dataclass(frozen=True)
class ClassifiedError:
    """A typed provider/dispatch failure mapped to its client-facing shape."""

    http_status: int
    code: CompletionsErrorCode
    message: str
    headers: dict[str, str] = field(default_factory=dict)


# UNKNOWN stays unmapped on purpose: an unclassified failure keeps the callers'
# generic internal_error fallback instead of guessing a status.
_PROVIDER_KIND_CLASSIFICATIONS: dict[ProviderErrorKind, tuple[int, CompletionsErrorCode]] = {
    ProviderErrorKind.CONTEXT_OVERFLOW: (400, CompletionsErrorCode.CONTEXT_LENGTH_EXCEEDED),
    ProviderErrorKind.NOT_FOUND: (404, CompletionsErrorCode.MODEL_NOT_FOUND),
    ProviderErrorKind.BAD_REQUEST: (400, CompletionsErrorCode.INVALID_REQUEST),
    ProviderErrorKind.AUTH: (401, CompletionsErrorCode.INVALID_API_KEY),
    ProviderErrorKind.RATE_LIMIT: (429, CompletionsErrorCode.RATE_LIMIT_EXCEEDED),
    ProviderErrorKind.CONNECTION: (503, CompletionsErrorCode.INTERNAL_ERROR),
    ProviderErrorKind.SERVER: (502, CompletionsErrorCode.INTERNAL_ERROR),
    ProviderErrorKind.CAPACITY: (503, CompletionsErrorCode.INTERNAL_ERROR),
    ProviderErrorKind.PORT_CONFLICT: (503, CompletionsErrorCode.INTERNAL_ERROR),
    # Passes through: the text names the model and the fix, and holds no engine path.
    ProviderErrorKind.MODEL_FILE_BROKEN: (503, CompletionsErrorCode.INTERNAL_ERROR),
    ProviderErrorKind.CPU_UNSUPPORTED: (503, CompletionsErrorCode.INTERNAL_ERROR),
    ProviderErrorKind.GPU_START_FAILED: (503, CompletionsErrorCode.INTERNAL_ERROR),
    # Passes through: the text names the model and the architecture, and holds no engine path.
    ProviderErrorKind.UNSUPPORTED_ARCHITECTURE: (503, CompletionsErrorCode.INTERNAL_ERROR),
    ProviderErrorKind.MISSING_LIBRARY: (503, CompletionsErrorCode.INTERNAL_ERROR),
    ProviderErrorKind.STARTING: (503, CompletionsErrorCode.INTERNAL_ERROR),
    # Passes through: the text names the model and says it did not finish starting.
    ProviderErrorKind.WARM_TIMEOUT: (503, CompletionsErrorCode.INTERNAL_ERROR),
    # The text names the missing engine and how to install it. No retry hint: the
    # user has to install it.
    ProviderErrorKind.ENGINE_MISSING: (503, CompletionsErrorCode.ENGINE_MISSING),
}


def classify_provider_error(exc: BaseException) -> ClassifiedError | None:
    """Map a typed dispatch/provider failure to ``(status, code, message)``, or None.

    Returns None for any exception that isn't a recognized typed dispatch error
    or a ProviderError with a client-mappable kind; callers apply their own
    generic fallback (internal_error 500 / service-unavailable 503).
    """
    if isinstance(exc, ModelNotFoundError):
        return ClassifiedError(
            404, CompletionsErrorCode.MODEL_NOT_FOUND, name_routes(client_text(exc))
        )
    if isinstance(exc, ModelDoesNotSupportToolsError):
        return ClassifiedError(
            400, CompletionsErrorCode.MODEL_DOES_NOT_SUPPORT_TOOLS, client_text(exc)
        )
    if isinstance(exc, ConfigReadError):
        return ClassifiedError(503, CompletionsErrorCode.INTERNAL_ERROR, client_text(exc))
    if isinstance(exc, ProviderError):
        return _classify_provider_kind(exc)
    return None


def response_message(exc: ProviderError) -> str:
    """The words of *exc* that a client may get; the whole failure goes to the log."""
    log.warning("Chat backend failure (%s)", exc.kind, exc_info=exc)
    return exc.client_message


def reply_text(exc: BaseException) -> str:
    """The client words of *exc* in a tool or stream reply; the log keeps what they hide.

    A provider failure with its own words for a client is logged with its kind.
    """
    raw = str(exc)
    if isinstance(exc, ProviderError) and (
        exc.public_message is not None or exc.client_message != raw
    ):
        return response_message(exc)
    return client_text(exc)


def _classify_provider_kind(exc: ProviderError) -> ClassifiedError | None:
    """The classification of a provider failure; None when a response has no reason to give."""
    mapped = _PROVIDER_KIND_CLASSIFICATIONS.get(exc.kind)
    if mapped is None and exc.public_message is None:
        return None
    status, code = mapped or (500, CompletionsErrorCode.INTERNAL_ERROR)
    message = name_routes(response_message(exc))
    return ClassifiedError(status, code, message, retry_after_headers(exc.kind))
