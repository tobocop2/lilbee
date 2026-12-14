"""A stand-in for the ``liter_llm`` module, injected where the extra is not installed.

It models the declared surface of liter-llm 2.5.0 (its type stub), never the adapter's
reading of it: reply objects carry the documented accessors and nothing the stub omits.
It has the async ``chat`` / ``chat_stream`` / ``embed`` / ``rerank`` functions, the
sync ``count_tokens``, the request and options types, and the typed exception hierarchy. Each call
records the fields it received so a test can assert what went on the wire.
"""

from __future__ import annotations

import ipaddress
import json
import types
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, ClassVar

from tests._sys_modules import inject_modules

# The literal name, not read from the code under test: a wrong name must fail the tests.
SDK_MODULE = "liter_llm"

# liter-llm's exception classes: every one subclasses LiterLlmError.
ERROR_NAMES = (
    "AuthenticationError",
    "BadRequestError",
    "ContentPolicyError",
    "ContextWindowExceededError",
    "EndpointNotSupportedError",
    "InternalError",
    "LiterLlmTimeoutError",
    "NetworkError",
    "NotFoundError",
    "OutboundForbiddenError",
    "ProviderQuotaExceededError",
    "RateLimitedError",
    "SerializationError",
    "ServerError",
    "ServiceUnavailableError",
    "StreamingError",
)


# The classes whose stub declares ``message`` and ``status``; a raised one carries the
# server's reply and its HTTP status.
STATUS_ERROR_NAMES = ("BadRequestError",)


def _status_error_init(self: Any, message: str, status: int = 400) -> None:
    """Set the reply text and status.

    The SDK sets ``message`` to the ``error.message`` of an OpenAI-style reply, as bare text,
    and to the raw body for any other reply.
    """
    Exception.__init__(self, message)
    self.message = message
    self.status = status


def _ns(**kwargs: Any) -> types.SimpleNamespace:
    return types.SimpleNamespace(**kwargs)


class AssistantContent:
    """Mirrors ``liter_llm.AssistantContent``: a text reply or a parts reply.

    ``text`` is a ``str`` for a text reply and ``None`` for a parts reply; ``parts`` is the
    reverse. Each part is a dict with ``type`` and a key named for it, as the library's
    stub declares. Like the library's stub, the reply declares no ``__str__`` and is not a
    ``str``.
    """

    def __init__(self, text: str | None, parts: list[Any] | None) -> None:
        self.text = text
        self.parts = parts

    @staticmethod
    def from_text(value: str) -> AssistantContent:
        return AssistantContent(value, None)

    @staticmethod
    def from_parts(value: list[tuple[str, str]]) -> AssistantContent:
        return AssistantContent(None, [{"type": kind, kind: text} for kind, text in value])


class _Enum:
    """A library enum member: compared and hashed by identity, with no ``__str__``."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"<{type(self).__name__}.{self.name}>"


class FinishReason(_Enum):
    """Mirrors ``liter_llm.FinishReason``: the members the stub lists and nothing else."""

    STOP: FinishReason
    LENGTH: FinishReason
    TOOL_CALLS: FinishReason
    CONTENT_FILTER: FinishReason
    FUNCTION_CALL: FinishReason
    OTHER: FinishReason


FINISH_WIRE = {
    "STOP": "stop",
    "LENGTH": "length",
    "TOOL_CALLS": "tool_calls",
    "CONTENT_FILTER": "content_filter",
    "FUNCTION_CALL": "function_call",
    "OTHER": "other",
}
for _member in FINISH_WIRE:
    setattr(FinishReason, _member, FinishReason(_member))


def finish_member(wire: str) -> FinishReason:
    """The ``FinishReason`` member whose wire string is *wire*."""
    return getattr(FinishReason, wire.upper())


class ReasoningEffort(_Enum):
    """Mirrors ``liter_llm.ReasoningEffort`` 2.5.0."""

    LOW: ReasoningEffort
    MEDIUM: ReasoningEffort
    HIGH: ReasoningEffort
    MINIMAL: ReasoningEffort
    MAX: ReasoningEffort
    NONE: ReasoningEffort
    _members: ClassVar[dict[str, ReasoningEffort]] = {}

    def __init__(self, value: str) -> None:
        """Keep the member's own name; ``__new__`` already picked the member."""

    def __new__(cls, value: str) -> ReasoningEffort:
        try:
            return cls._members[value.upper()]
        except KeyError:
            raise ValueError(
                f"invalid value for ReasoningEffort: {value!r}. "
                "Expected variant name (str) or discriminant (int)"
            ) from None


def _make_efforts() -> None:
    for name in ("LOW", "MEDIUM", "HIGH", "MINIMAL", "MAX", "NONE"):
        member = object.__new__(ReasoningEffort)
        member.name = name
        ReasoningEffort._members[name] = member
        setattr(ReasoningEffort, name, member)


_make_efforts()


class Usage:
    """Mirrors ``liter_llm.Usage``."""

    def __init__(
        self, prompt_tokens: int, completion_tokens: int, reasoning_tokens: int | None = None
    ) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens
        self.completion_tokens_details = (
            None if reasoning_tokens is None else _ns(reasoning_tokens=reasoning_tokens)
        )


def catalog_model(provider: str, model: str, mode: str | None = "chat") -> Any:
    """A catalog entry with the fields of the library's ``CatalogModel``."""
    return _ns(key=f"{provider}/{model}", provider=provider, model=model, mode=mode)


def text_response(
    content: str | None,
    *,
    model: str = "fake-model",
    finish: str = "stop",
    usage: Usage | None = None,
    parts: list[tuple[str, str]] | None = None,
    reasoning: str | None = None,
) -> Any:
    """A chat response whose first choice carries *content* (``None`` for no content).

    With *parts*, the reply is a parts reply and *content* is ignored. *reasoning* is the
    server-extracted reasoning text the message carries.
    """
    if parts is not None:
        body: Any = AssistantContent.from_parts(parts)
    else:
        body = None if content is None else AssistantContent.from_text(content)
    message = _ns(content=body, tool_calls=None, reasoning_content=reasoning)
    return _ns(
        model=model,
        choices=[_ns(message=message, finish_reason=finish_member(finish))],
        usage=usage,
    )


def tool_call_response(call_id: str, name: str, arguments: str) -> Any:
    """A chat response whose first choice asks for one tool call."""
    call = _ns(id=call_id, function=_ns(name=name, arguments=arguments))
    message = _ns(content=None, tool_calls=[call], reasoning_content=None)
    return _ns(
        model="fake-model",
        choices=[_ns(message=message, finish_reason=FinishReason.TOOL_CALLS)],
        usage=None,
    )


def chunk(
    content: str | None = None,
    *,
    finish: str | None = None,
    tool_calls: list[Any] | None = None,
    reasoning: str | None = None,
) -> Any:
    """A streaming chunk with one choice; *reasoning* is the extracted reasoning delta."""
    delta = _ns(content=content, tool_calls=tool_calls, reasoning_content=reasoning)
    reason = finish_member(finish) if finish is not None else None
    return _ns(choices=[_ns(delta=delta, finish_reason=reason)], usage=None)


def usage_chunk(usage: Usage) -> Any:
    """The closing stream chunk: no choices, the token totals."""
    return _ns(choices=[], usage=usage)


def tool_call_delta(
    index: int, *, call_id: str | None = None, name: str | None = None, arguments: str | None = None
) -> Any:
    """One streaming tool-call slot."""
    return _ns(index=index, id=call_id, function=_ns(name=name, arguments=arguments))


def embedding_response(
    vectors: list[tuple[int, list[float]]], model: str = "fake", *, as_given: bool = False
) -> Any:
    """An embedding response carrying ``(index, vector)`` items.

    The items arrive in reverse order, as a gateway may send them; ``as_given`` keeps the
    order of *vectors* for a test that scripts its own arrival order.
    """
    items = vectors if as_given else vectors[::-1]
    return _ns(data=[_ns(index=index, embedding=vector) for index, vector in items], model=model)


def rerank_response(scores: list[tuple[int, float]]) -> Any:
    """A rerank response carrying ``(index, score)`` results sorted by score, best first."""
    ranked = sorted(scores, key=lambda pair: pair[1], reverse=True)
    return _ns(results=[_ns(index=i, relevance_score=s) for i, s in ranked])


class _Fields:
    """A request type that keeps the keyword fields it was built with."""

    public_name = ""

    def __init__(self, **kwargs: Any) -> None:
        self.fields = kwargs


class _ClientOptions(_Fields):
    public_name = "ClientOptions"


class _ChatRequest(_Fields):
    public_name = "ChatCompletionRequest"


class _EmbedRequest(_Fields):
    public_name = "EmbeddingRequest"


class _RerankRequest(_Fields):
    public_name = "RerankRequest"


class _Tool:
    public_name = "ChatCompletionTool"

    def __init__(self, parsed: Any) -> None:
        self.parsed = parsed

    @staticmethod
    def from_json(text: str) -> _Tool:
        return _Tool(json.loads(text))


@dataclass
class FakeSdk:
    """Scripted liter-llm: set the result or error a call returns, read what it received."""

    chat_result: Any = None
    chat_error: BaseException | None = None
    require_key: bool = False
    stream_chunks: list[Any] = field(default_factory=list)
    stream_error: BaseException | None = None
    stream_open_error: BaseException | None = None
    streams: list[Any] = field(default_factory=list)
    stream_closes: int = 0
    close_error: BaseException | None = None
    embed_result: Any = None
    embed_error: BaseException | None = None
    rerank_result: Any = None
    rerank_error: BaseException | None = None
    catalog: list[Any] = field(default_factory=list)
    count_result: int = 0
    count_error: BaseException | None = None
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    clients: list[dict[str, Any]] = field(default_factory=list)
    # The address the endpoint resolves to; a chat call from a client that carries a
    # blocked-network rule covering it fails like the real client's connect check.
    server_address: str | None = None
    _module: types.ModuleType | None = field(default=None, repr=False)

    def last(self, name: str) -> dict[str, Any]:
        """The fields of the most recent call to *name*."""
        return [fields for call, fields in self.calls if call == name][-1]

    def module(self) -> types.ModuleType:
        """Build the module object to inject as the SDK module."""
        mod = types.ModuleType(SDK_MODULE)
        base = type("LiterLlmError", (Exception,), {})
        mod.LiterLlmError = base  # type: ignore[attr-defined]
        for name in ERROR_NAMES:
            body = {"__init__": _status_error_init} if name in STATUS_ERROR_NAMES else {}
            setattr(mod, name, type(name, (base,), body))
        for cls in (_ClientOptions, _ChatRequest, _EmbedRequest, _RerankRequest, _Tool):
            setattr(mod, cls.public_name, cls)
        mod.FinishReason = FinishReason  # type: ignore[attr-defined]
        mod.ReasoningEffort = ReasoningEffort  # type: ignore[attr-defined]
        mod.create_client_with_options = self._create_client  # type: ignore[attr-defined]
        mod.chat = self._chat  # type: ignore[attr-defined]
        mod.chat_stream = self._chat_stream  # type: ignore[attr-defined]
        mod.embed = self._embed  # type: ignore[attr-defined]
        mod.rerank = self._rerank  # type: ignore[attr-defined]
        mod.list_catalog_models = self._list_catalog_models  # type: ignore[attr-defined]
        mod.count_tokens = self._count_tokens  # type: ignore[attr-defined]
        return mod

    def _create_client(self, options: Any) -> Any:
        self.clients.append(options.fields)
        return _ns(options=options.fields)

    def _check_key(self, client: Any) -> None:
        """Refuse a hosted call with an empty key, like the real client with no env key."""
        options = client.options
        if self.require_key and not options["api_key"] and options["base_url"] is None:
            raise self.error("AuthenticationError", "no API key provided")

    def _check_connect(self, client: Any) -> None:
        """Refuse the connect when the client's blocked-network rule covers the server."""
        rule = client.options.get("blocked_networks")
        if self.server_address is None or not rule:
            return
        address = ipaddress.ip_address(self.server_address)
        if any(address in ipaddress.ip_network(network) for network in rule):
            raise self.error("OutboundForbiddenError", f"{address} is blocked")

    async def _chat(self, client: Any, req: Any) -> Any:
        self._check_key(client)
        self._check_connect(client)
        self.calls.append(("chat", req.fields))
        if self.chat_error is not None:
            raise self.chat_error
        return self.chat_result

    def _chat_stream(self, client: Any, req: Any) -> AsyncIterator[Any]:
        # Hold each stream: an unreferenced async generator is closed by the
        # event loop's garbage hook, which hides a caller that never closes it.
        stream = self._chat_stream_items(client, req)
        self.streams.append(stream)
        return stream

    async def _chat_stream_items(self, client: Any, req: Any) -> AsyncIterator[Any]:
        self._check_connect(client)
        self.calls.append(("chat_stream", req.fields))
        if self.stream_open_error is not None:
            raise self.stream_open_error
        try:
            for item in self.stream_chunks:
                yield item
            if self.stream_error is not None:
                raise self.stream_error
        finally:
            self.stream_closes += 1
            if self.close_error is not None:
                raise self.close_error

    async def _embed(self, client: Any, req: Any) -> Any:
        self.calls.append(("embed", req.fields))
        if self.embed_error is not None:
            raise self.embed_error
        return self.embed_result

    async def _rerank(self, client: Any, req: Any) -> Any:
        self.calls.append(("rerank", req.fields))
        if self.rerank_error is not None:
            raise self.rerank_error
        return self.rerank_result

    def _count_tokens(self, model: str, text: str) -> int:
        self.calls.append(("count_tokens", {"model": model, "text": text}))
        if self.count_error is not None:
            raise self.count_error
        return self.count_result

    def _list_catalog_models(self, provider: str | None = None) -> list[Any]:
        """Like the library: exact provider id, every provider when absent or empty."""
        self.calls.append(("list_catalog_models", {"provider": provider}))
        return [m for m in self.catalog if not provider or m.provider == provider]

    def error(
        self, name: str, message: str = "boom", *, status: int | None = None
    ) -> BaseException:
        """Build an instance of the fake module's exception class *name*.

        *status* is the HTTP status of the reply, for a class that carries one.
        """
        error_class: type[BaseException] = getattr(self.module_cached(), name)
        if status is None:
            return error_class(message)
        assert name in STATUS_ERROR_NAMES, f"{name} carries no status"
        return error_class(message, status)

    def module_cached(self) -> types.ModuleType:
        """The module injected by ``installed``; built once per fake."""
        if self._module is None:
            self._module = self.module()
        return self._module


@contextmanager
def installed(fake: FakeSdk) -> Iterator[FakeSdk]:
    """Inject *fake* as ``liter_llm`` and start with an empty client cache."""
    from lilbee.providers.backends.liter_llm import client as sdk_client

    sdk_client._client.cache_clear()
    with inject_modules({SDK_MODULE: fake.module_cached()}):
        try:
            yield fake
        finally:
            sdk_client._client.cache_clear()
