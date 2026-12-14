"""liter-llm failures are classified into ``ProviderErrorKind`` by exception type.

liter-llm is an optional extra, so a stand-in module with its exception classes
is injected. The classifier only reads the class name, so the real classes are
not required to verify the table.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

from lilbee.providers.backends.liter_llm.backend import LiterLlmBackend
from lilbee.providers.backends.liter_llm.errors import (
    _ERROR_KINDS,
    _KIND_MESSAGES,
    PresetCall,
    _classify_error,
    _provider_error,
)
from lilbee.providers.base import ProviderError, ProviderErrorKind, StructuredOutputRefusedError
from lilbee.providers.model_ref import parse_model_ref
from lilbee.providers.roles import WorkerRole
from lilbee.providers.sdk_backend import CompletionRequest, EmbeddingRequest
from tests import _fake_sdk as fakes

# The kinds this backend can actually raise. Kinds that only a local engine can
# produce are excluded: a message for one here is unreachable text that reads as
# coverage, and the fleet surfaces those in its own words.
_SDK_KINDS = frozenset(
    {
        ProviderErrorKind.AUTH,
        ProviderErrorKind.NOT_FOUND,
        ProviderErrorKind.RATE_LIMIT,
        ProviderErrorKind.CONTEXT_OVERFLOW,
        ProviderErrorKind.BAD_REQUEST,
        ProviderErrorKind.CONNECTION,
        ProviderErrorKind.SERVER,
    }
)


def test_every_actionable_kind_has_a_user_message() -> None:
    # Adding a kind without a message would silently fall back to the raw error.
    for kind in _SDK_KINDS:
        assert kind in _KIND_MESSAGES, f"{kind} has no user-facing message"
        assert "{model}" in _KIND_MESSAGES[kind]
    assert ProviderErrorKind.UNKNOWN not in _KIND_MESSAGES


def test_the_table_carries_nothing_this_backend_cannot_raise() -> None:
    assert set(_KIND_MESSAGES) == set(_SDK_KINDS)


def test_every_table_entry_names_a_class_liter_llm_defines() -> None:
    assert _ERROR_KINDS
    assert set(_ERROR_KINDS) <= set(fakes.ERROR_NAMES)


@pytest.fixture
def sdk() -> Iterator[fakes.FakeSdk]:
    with fakes.installed(fakes.FakeSdk()) as fake:
        yield fake


@pytest.mark.parametrize(
    ("exc_name", "expected"),
    [
        ("AuthenticationError", ProviderErrorKind.AUTH),
        ("NotFoundError", ProviderErrorKind.NOT_FOUND),
        ("RateLimitedError", ProviderErrorKind.RATE_LIMIT),
        ("ProviderQuotaExceededError", ProviderErrorKind.RATE_LIMIT),
        ("ContextWindowExceededError", ProviderErrorKind.CONTEXT_OVERFLOW),
        ("BadRequestError", ProviderErrorKind.BAD_REQUEST),
        ("ContentPolicyError", ProviderErrorKind.BAD_REQUEST),
        ("EndpointNotSupportedError", ProviderErrorKind.BAD_REQUEST),
        ("LiterLlmTimeoutError", ProviderErrorKind.CONNECTION),
        ("NetworkError", ProviderErrorKind.CONNECTION),
        ("StreamingError", ProviderErrorKind.CONNECTION),
        ("ServiceUnavailableError", ProviderErrorKind.SERVER),
        ("ServerError", ProviderErrorKind.SERVER),
        ("InternalError", ProviderErrorKind.UNKNOWN),
    ],
)
def test_classifies_each_exception_type(
    sdk: fakes.FakeSdk, exc_name: str, expected: ProviderErrorKind
) -> None:
    assert _classify_error(sdk.error(exc_name)) == expected


def test_unrecognized_exception_is_unknown() -> None:
    assert _classify_error(RuntimeError("???")) == ProviderErrorKind.UNKNOWN


def test_provider_error_recognized_kind_drops_raw_blob(sdk: fakes.FakeSdk) -> None:
    # The raw SDK blob must not reach the user.
    blob = 'b\'{"error": {"code": 429, ...huge JSON dump...}}\''
    err = _provider_error(
        "Chat failed", sdk.error("RateLimitedError", blob), "gemini/gemini-3.1-pro"
    )
    assert err.kind == ProviderErrorKind.RATE_LIMIT
    assert "gemini-3.1-pro" in str(err)
    assert "quota" in str(err).lower() or "rate" in str(err).lower()
    assert "lilbee" in str(err).lower()
    assert "huge JSON dump" not in str(err)


def test_provider_error_unknown_keeps_raw_fallback() -> None:
    err = _provider_error("Embedding failed", RuntimeError("nope"), "openai/text-embedding-3-small")
    assert err.kind == ProviderErrorKind.UNKNOWN
    assert str(err) == "Embedding failed: nope"


def test_provider_error_is_a_provider_error(sdk: fakes.FakeSdk) -> None:
    err = _provider_error(
        "Rerank failed", sdk.error("AuthenticationError", "bad key"), "cohere/rerank"
    )
    assert isinstance(err, ProviderError)
    assert err.kind == ProviderErrorKind.AUTH


def test_complete_surfaces_classified_message_end_to_end(sdk: fakes.FakeSdk) -> None:
    # A Gemini quota error driven all the way through backend.complete. The user
    # must see the clean rate-limit message, never the raw blob.
    sdk.chat_error = sdk.error(
        "ProviderQuotaExceededError", 'b\'{"error": {"code": 429, ...blob...}}\''
    )
    req = CompletionRequest(
        ref=parse_model_ref("gemini/gemini-3.1-pro"),
        messages=[{"role": "user", "content": "test"}],
    )
    with pytest.raises(ProviderError) as caught:
        LiterLlmBackend().complete(req)
    assert caught.value.kind == ProviderErrorKind.RATE_LIMIT
    assert "gemini-3.1-pro" in str(caught.value)
    assert "blob" not in str(caught.value)


# The 400 body a local server returned for a prompt past its window, as recorded.
_OVERFLOW_400 = (
    '{"error":{"message":"Prompt sequence length is greater than 40960, '
    'perhaps consider using `truncate_sequence`?",'
    '"type":"invalid_request_error","param":null,"code":null}}'
)


def test_prompt_length_400_through_the_backend_is_a_context_overflow(sdk: fakes.FakeSdk) -> None:
    sdk.chat_error = sdk.error("BadRequestError", _OVERFLOW_400)
    req = CompletionRequest(
        ref=parse_model_ref("gemini/gemini-3.1-pro"),
        messages=[{"role": "user", "content": "test"}],
    )
    with pytest.raises(ProviderError) as caught:
        LiterLlmBackend().complete(req)
    assert caught.value.kind == ProviderErrorKind.CONTEXT_OVERFLOW
    assert "context window" in str(caught.value)


@pytest.mark.parametrize(
    "message",
    [
        '{"error":{"message":"Unknown field `foo`","type":"invalid_request_error"}}',
        '{"error":{"message":"Prompt sequence length is invalid"}}',
    ],
)
def test_unrelated_400_through_the_backend_stays_a_bad_request(
    sdk: fakes.FakeSdk, message: str
) -> None:
    sdk.chat_error = sdk.error("BadRequestError", message)
    req = CompletionRequest(
        ref=parse_model_ref("gemini/gemini-3.1-pro"),
        messages=[{"role": "user", "content": "test"}],
    )
    with pytest.raises(ProviderError) as caught:
        LiterLlmBackend().complete(req)
    assert caught.value.kind == ProviderErrorKind.BAD_REQUEST


def test_prompt_length_text_on_another_error_type_keeps_its_kind(sdk: fakes.FakeSdk) -> None:
    assert _classify_error(sdk.error("ServerError", _OVERFLOW_400)) == ProviderErrorKind.SERVER


def _embed_error(sdk: fakes.FakeSdk, exc: BaseException) -> ProviderError:
    sdk.embed_error = exc
    request = EmbeddingRequest(ref=parse_model_ref("openai/text-embedding-3-small"), inputs=["a"])
    with pytest.raises(ProviderError) as caught:
        LiterLlmBackend().embed(request)
    return caught.value


_PROMPT_TEXT = "private prompt words"
_MODEL = "openai/text-embedding-3-small"
_NO_REASON = (
    f"The server for {_MODEL} refused the request with HTTP 422 and gave no readable reason. "
    "Check the request limits of the server."
)


def _quoted(reason: str) -> str:
    return (
        f'The server for {_MODEL} refused the request with HTTP 422: "{reason}". '
        "Check the request limits of the server."
    )


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            '{"error":"batch size 33 > maximum allowed batch size 32","error_type":"Validation"}',
            _quoted("batch size 33 > maximum allowed batch size 32"),
            id="tei-string-error",
        ),
        pytest.param(
            "too many inputs", _quoted("too many inputs"), id="openai-reason-unwrapped-by-the-sdk"
        ),
        pytest.param(
            '{"error":{"message":"too many inputs","type":"invalid_request_error"}}',
            _quoted("too many inputs"),
            id="nested-error-object",
        ),
        pytest.param(
            '{"detail":[{"type":"too_long","loc":["body","input"],"msg":"List too long",'
            f'"input":["{_PROMPT_TEXT}"]}},"junk",{{"msg":"  "}},{{"msg":"Second reason"}}]}}',
            _quoted("List too long; Second reason"),
            id="fastapi-detail-list-with-input-echo",
        ),
        pytest.param(
            '{"error":"first","detail":"second","message":"third"}',
            _quoted("first"),
            id="error-beats-detail-and-message",
        ),
        pytest.param(
            '{"detail":"second","message":"third"}', _quoted("second"), id="detail-beats-message"
        ),
        pytest.param(
            '{"error":{"code":7},"detail":"second"}',
            _quoted("second"),
            id="error-without-text-falls-to-detail",
        ),
        pytest.param('{"error":"bad \\ud800 value"}', _quoted("bad ? value"), id="lone-surrogate"),
        pytest.param('{"detail":"too many inputs"}', _quoted("too many inputs"), id="detail-text"),
        pytest.param('{"message":"too many inputs"}', _quoted("too many inputs"), id="message"),
        pytest.param(
            '{"error":"line one\\n   line two"}', _quoted("line one line two"), id="whitespace"
        ),
        pytest.param(
            f"<html><body>502 {_PROMPT_TEXT}</body></html>", _NO_REASON, id="html-proxy-body"
        ),
        pytest.param(
            f"\n  <!DOCTYPE html><p>{_PROMPT_TEXT}</p>", _NO_REASON, id="html-after-whitespace"
        ),
        pytest.param(f'{{"input":"{_PROMPT_TEXT}"}}', _NO_REASON, id="unknown-json"),
        pytest.param('{"error":{"code":7},"detail":[]}', _NO_REASON, id="no-text-field"),
        pytest.param(f'["{_PROMPT_TEXT}"]', _NO_REASON, id="json-list"),
        pytest.param("", _NO_REASON, id="empty-body"),
        pytest.param("  \n ", _NO_REASON, id="blank-body"),
    ],
)
def test_a_422_shows_only_the_reason_of_the_reply(
    sdk: fakes.FakeSdk, body: str, expected: str
) -> None:
    error = _embed_error(sdk, sdk.error("BadRequestError", body, status=422))
    assert str(error) == expected
    assert _PROMPT_TEXT not in str(error)
    assert error.kind is ProviderErrorKind.BAD_REQUEST
    str(error).encode("utf-8")


def test_a_422_reason_hides_a_credential_the_server_echoed(sdk: fakes.FakeSdk) -> None:
    body = '{"error":"bad header Authorization: Token s3cr3tvalue9876 and ?key=AIzaSyD4mple"}'
    error = _embed_error(sdk, sdk.error("BadRequestError", body, status=422))
    assert str(error) == _quoted("bad header [redacted] and ?[redacted]")


def test_a_credential_at_the_cap_edge_is_hidden_before_the_cut(sdk: fakes.FakeSdk) -> None:
    """The cap leaves 15 characters of the key, too few to match once the text is cut."""
    body = "a" * 181 + " sk-" + "x" * 20
    error = _embed_error(sdk, sdk.error("BadRequestError", body, status=422))
    assert str(error) == _quoted("a" * 181 + " [redacted]")


def test_an_unreadable_reply_detail_hides_a_credential(sdk: fakes.FakeSdk) -> None:
    raw = "serialization error: expected value at line 1 near Bearer s3cr3tvalue9876"
    error = _provider_error("Chat failed", sdk.error("SerializationError", raw), "m")
    assert str(error) == (
        "lilbee could not read the reply of the server for m: "
        f"expected value at line 1 near [redacted]. {_OPENAI_FORMAT}"
    )


@pytest.mark.parametrize(
    ("length", "shown"),
    [(199, 199), (200, 200), (201, 203)],
    ids=["below-the-cap", "at-the-cap", "above-the-cap"],
)
def test_a_422_reason_is_capped_at_200_characters(
    sdk: fakes.FakeSdk, length: int, shown: int
) -> None:
    error = _embed_error(sdk, sdk.error("BadRequestError", "a" * length, status=422))
    expected = "a" * length if length <= 200 else "a" * 200 + "..."
    assert len(expected) == shown
    assert str(error) == _quoted(expected)


def test_a_422_reason_is_cut_at_a_word_edge_without_a_trailing_blank(sdk: fakes.FakeSdk) -> None:
    body = json.dumps({"error": "word " * 200})
    error = _embed_error(sdk, sdk.error("BadRequestError", body, status=422))
    assert str(error) == _quoted(("word " * 40).rstrip()[:200].rstrip() + "...")


def test_a_reason_that_echoes_the_request_shows_up_to_the_cap(sdk: fakes.FakeSdk) -> None:
    body = json.dumps({"detail": [{"msg": f"Invalid value {_PROMPT_TEXT} " * 20}]})
    error = _embed_error(sdk, sdk.error("BadRequestError", body, status=422))
    reason = str(error).split('"')[1]
    assert reason.startswith(f"Invalid value {_PROMPT_TEXT}")
    assert len(reason) <= 203


def test_a_400_bad_request_still_names_the_model(sdk: fakes.FakeSdk) -> None:
    body = '{"error":"batch size 33 > maximum allowed batch size 32"}'
    error = _embed_error(sdk, sdk.error("BadRequestError", body, status=400))
    assert "Check the model name and your settings" in str(error)
    assert "HTTP 422" not in str(error)


def test_a_422_that_names_the_prompt_length_stays_a_context_overflow(sdk: fakes.FakeSdk) -> None:
    error = _embed_error(sdk, sdk.error("BadRequestError", _OVERFLOW_400, status=422))
    assert error.kind is ProviderErrorKind.CONTEXT_OVERFLOW
    assert "HTTP 422" not in str(error)


def test_a_content_policy_refusal_keeps_the_bad_request_text(sdk: fakes.FakeSdk) -> None:
    error = _embed_error(sdk, sdk.error("ContentPolicyError", "blocked"))
    assert "Check the model name and your settings" in str(error)


_PRESET = PresetCall("http://box:8080/v1", WorkerRole.EMBED)


@pytest.mark.parametrize(
    ("exc_name", "preset", "expected_kind", "expected_text"),
    [
        pytest.param(
            "NotFoundError",
            _PRESET,
            ProviderErrorKind.NOT_FOUND,
            "The server for m answered 404 to the embed request at http://box:8080/v1. "
            "Check the base URL and the route prefix of the server. "
            "Check that the server has a model loaded for the embed role.",
            id="not-found-on-a-preset-names-role-and-url",
        ),
        pytest.param(
            "NotFoundError",
            None,
            ProviderErrorKind.NOT_FOUND,
            "The provider doesn't offer m on your account. "
            "Pick a different model or check the name.",
            id="not-found-without-a-preset",
        ),
        pytest.param(
            "RateLimitedError",
            _PRESET,
            ProviderErrorKind.RATE_LIMIT,
            _KIND_MESSAGES[ProviderErrorKind.RATE_LIMIT].format(model="m"),
            id="a-kind-message-names-the-model",
        ),
        pytest.param(
            "OutboundForbiddenError",
            None,
            ProviderErrorKind.BAD_REQUEST,
            "The server for m resolves to an address that a server preset cannot use. "
            "Fix the URL of the preset or pick a different model.",
            id="a-type-message-wins-over-the-kind-message",
        ),
        pytest.param(
            "InternalError",
            None,
            ProviderErrorKind.UNKNOWN,
            "Embedding failed: boom",
            id="an-unmapped-class-keeps-the-raw-error",
        ),
    ],
)
def test_the_error_text_and_kind_of_each_mapping(
    sdk: fakes.FakeSdk,
    exc_name: str,
    preset: PresetCall | None,
    expected_kind: ProviderErrorKind,
    expected_text: str,
) -> None:
    error = _provider_error("Embedding failed", sdk.error(exc_name), "m", preset=preset)
    assert str(error) == expected_text
    assert error.kind is expected_kind


_OPENAI_FORMAT = "Check that the server answers in the OpenAI reply format."


@pytest.mark.parametrize(
    ("raw", "expected_text"),
    [
        pytest.param(
            "serialization error: missing field `id`",
            f"The server for m sent a reply without the field `id`. {_OPENAI_FORMAT}",
            id="a-missing-field-names-the-field",
        ),
        pytest.param(
            "serialization error: expected value at line 1 column 1",
            "lilbee could not read the reply of the server for m: "
            f"expected value at line 1 column 1. {_OPENAI_FORMAT}",
            id="a-body-that-is-not-json",
        ),
        pytest.param(
            'serialization error: invalid type: string "x", expected f64 at line 1 column 9',
            "lilbee could not read the reply of the server for m: "
            f'invalid type: string "x", expected f64 at line 1 column 9. {_OPENAI_FORMAT}',
            id="a-field-of-the-wrong-type",
        ),
        pytest.param(
            "serialization error: EOF while parsing an object at line 1 column 5",
            "lilbee could not read the reply of the server for m: "
            f"EOF while parsing an object at line 1 column 5. {_OPENAI_FORMAT}",
            id="a-reply-cut-short",
        ),
        pytest.param(
            "",
            f"lilbee could not read the reply of the server for m: no detail. {_OPENAI_FORMAT}",
            id="no-detail",
        ),
        pytest.param(
            "serialization error: " + "x" * 300,
            "lilbee could not read the reply of the server for m: "
            f"{'x' * 200}.... {_OPENAI_FORMAT}",
            id="a-long-detail-is-capped",
        ),
    ],
)
def test_a_json_failure_of_the_client_gets_a_sentence_for_its_cause(
    sdk: fakes.FakeSdk, raw: str, expected_text: str
) -> None:
    error = _provider_error("Chat failed", sdk.error("SerializationError", raw), "m")
    assert str(error) == expected_text
    assert error.kind is ProviderErrorKind.UNKNOWN


def test_the_sentence_reads_the_message_of_the_client_error_not_its_tuple(
    sdk: fakes.FakeSdk,
) -> None:
    """The real client error carries the message first and then codes; the codes never show."""
    cls = type(sdk.error("SerializationError"))
    message = "serialization error: missing field `model`"
    raised = cls(message, 113, 0, False, "Serialization", None)
    error = _provider_error("Embedding failed", raised, "m")
    expected = f"The server for m sent a reply without the field `model`. {_OPENAI_FORMAT}"
    assert str(error) == expected


def test_a_422_error_names_the_remote_provider_and_the_bad_request_kind(
    sdk: fakes.FakeSdk,
) -> None:
    error = _provider_error(
        "Embedding failed", sdk.error("BadRequestError", "too many", status=422), "m"
    )
    assert error.kind is ProviderErrorKind.BAD_REQUEST


_SCHEMA_OPTIONS = {
    "response_format": {
        "type": "json_schema",
        "json_schema": {"name": "x", "strict": True, "schema": {"type": "object"}},
    }
}
_SCHEMA_400 = '{"error": {"message": "Invalid schema for response_format: unsupported keyword"}}'


def _schema_request(options: dict[str, object]) -> CompletionRequest:
    return CompletionRequest(
        ref=parse_model_ref("gemini/gemini-3.1-pro"),
        messages=[{"role": "user", "content": "test"}],
        options=options,
    )


def test_a_400_that_rejects_the_schema_is_a_structured_output_refusal(sdk: fakes.FakeSdk) -> None:
    sdk.chat_error = sdk.error("BadRequestError", _SCHEMA_400, status=400)
    with pytest.raises(StructuredOutputRefusedError) as caught:
        LiterLlmBackend().complete(_schema_request(_SCHEMA_OPTIONS))
    assert caught.value.kind == ProviderErrorKind.BAD_REQUEST
    assert "Invalid schema for response_format" in str(caught.value)


def test_a_422_that_rejects_the_schema_is_a_structured_output_refusal(sdk: fakes.FakeSdk) -> None:
    sdk.chat_error = sdk.error("BadRequestError", _SCHEMA_400, status=422)
    with pytest.raises(StructuredOutputRefusedError) as caught:
        LiterLlmBackend().complete(_schema_request(_SCHEMA_OPTIONS))
    assert caught.value.kind == ProviderErrorKind.BAD_REQUEST
    assert "Invalid schema for response_format" in str(caught.value)


def test_a_streamed_call_that_the_provider_refuses_over_the_schema_is_typed(
    sdk: fakes.FakeSdk,
) -> None:
    sdk.stream_open_error = sdk.error("BadRequestError", _SCHEMA_400, status=400)
    with pytest.raises(StructuredOutputRefusedError):
        LiterLlmBackend().complete_stream(_schema_request(_SCHEMA_OPTIONS))


@pytest.mark.parametrize(
    ("exc_name", "body", "status"),
    [
        ("ContentPolicyError", "The schema of your prompt broke the content policy", None),
        ("BadRequestError", "The model gemini-3.1-pro does not exist", 400),
        ("BadRequestError", "The server limits a request to 8 inputs", 422),
        ("BadRequestError", "Invalid schema for response_format", 413),
        ("OutboundForbiddenError", "response_format schema is blocked", None),
    ],
)
def test_other_400s_stay_plain_when_the_request_carried_a_schema(
    sdk: fakes.FakeSdk, exc_name: str, body: str, status: int | None
) -> None:
    sdk.chat_error = sdk.error(exc_name, body, status=status)
    with pytest.raises(ProviderError) as caught:
        LiterLlmBackend().complete(_schema_request(_SCHEMA_OPTIONS))
    assert not isinstance(caught.value, StructuredOutputRefusedError)


def test_a_streamed_422_that_rejects_the_schema_is_typed(sdk: fakes.FakeSdk) -> None:
    sdk.stream_open_error = sdk.error("BadRequestError", _SCHEMA_400, status=422)
    with pytest.raises(StructuredOutputRefusedError):
        LiterLlmBackend().complete_stream(_schema_request(_SCHEMA_OPTIONS))


@pytest.mark.parametrize("status", [400, 422])
@pytest.mark.parametrize(
    "options",
    [{}, {"response_format": {"type": "json_object"}}, {"response_format": "json_schema"}],
)
def test_a_schema_refusal_stays_plain_when_the_request_carried_no_schema(
    sdk: fakes.FakeSdk, options: dict[str, object], status: int
) -> None:
    sdk.chat_error = sdk.error("BadRequestError", _SCHEMA_400, status=status)
    with pytest.raises(ProviderError) as caught:
        LiterLlmBackend().complete(_schema_request(options))
    assert not isinstance(caught.value, StructuredOutputRefusedError)


def _refusal_of(sdk: fakes.FakeSdk, body: str) -> ProviderError:
    exc = sdk.error("BadRequestError", body, status=400)
    return _provider_error("Chat failed", exc, "model-x", schema_requested=True)


def test_a_schema_refusal_hides_a_credential_the_server_echoed(sdk: fakes.FakeSdk) -> None:
    error = _refusal_of(sdk, "schema refused for Bearer s3cr3tvalue9876")
    assert str(error) == "model-x refused the JSON schema: schema refused for [redacted]"


def test_the_fallback_message_of_an_unknown_error_hides_a_credential(sdk: fakes.FakeSdk) -> None:
    raised = sdk.error("InternalError", "sent Bearer s3cr3tvalue")
    error = _provider_error("Chat failed", raised, "m")
    assert error.kind is ProviderErrorKind.UNKNOWN
    assert str(error) == "Chat failed: sent [redacted]"


@pytest.mark.parametrize(
    "body",
    [
        "response_format is not supported here",
        "unsupported schema keyword in the request",
        "INVALID JSON SCHEMA",
    ],
    ids=["names only response_format", "names only schema", "upper case"],
)
def test_a_400_that_names_the_format_in_any_form_is_a_structured_output_refusal(
    sdk: fakes.FakeSdk, body: str
) -> None:
    error = _refusal_of(sdk, body)
    assert isinstance(error, StructuredOutputRefusedError)
    assert str(error) == f"model-x refused the JSON schema: {body}"


def test_a_refusal_with_no_readable_reason_says_no_reason_given(sdk: fakes.FakeSdk) -> None:
    error = _refusal_of(sdk, "<html>schema</html>")
    assert isinstance(error, StructuredOutputRefusedError)
    assert str(error) == "model-x refused the JSON schema: no reason given"


def test_a_refusal_message_names_the_model_and_the_reason(sdk: fakes.FakeSdk) -> None:
    error = _refusal_of(sdk, '{"error": {"message": "schema is too deep"}}')
    assert str(error) == "model-x refused the JSON schema: schema is too deep"


def test_a_status_400_on_another_error_class_stays_plain(sdk: fakes.FakeSdk) -> None:
    class ServerError(Exception):
        message = "Invalid schema for response_format"
        status = 400

    error = _provider_error("Chat failed", ServerError(), "model-x", schema_requested=True)
    assert not isinstance(error, StructuredOutputRefusedError)
    assert error.kind is ProviderErrorKind.SERVER


def test_a_bad_request_that_carries_no_status_stays_plain() -> None:
    class BadRequestError(Exception):
        message = "Invalid schema for response_format"

    error = _provider_error("Chat failed", BadRequestError(), "model-x", schema_requested=True)
    assert not isinstance(error, StructuredOutputRefusedError)
    assert error.kind is ProviderErrorKind.BAD_REQUEST


def test_a_call_that_does_not_say_it_sent_a_schema_gets_a_plain_error(sdk: fakes.FakeSdk) -> None:
    exc = sdk.error("BadRequestError", "Invalid schema for response_format", status=400)
    error = _provider_error("Chat failed", exc, "model-x")
    assert not isinstance(error, StructuredOutputRefusedError)
    assert str(error) == _KIND_MESSAGES[ProviderErrorKind.BAD_REQUEST].format(model="model-x")
