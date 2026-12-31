"""``LlmSdkBackend`` implementation backed by liter-llm."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Generator
from dataclasses import replace
from typing import Any

import httpx

from lilbee.core.client_text import for_client
from lilbee.core.config import DEFAULT_HTTP_TIMEOUT
from lilbee.providers import availability
from lilbee.providers.backends.liter_llm.client import _client, _require_sdk
from lilbee.providers.backends.liter_llm.config import (
    _chat_fields,
    _route_model,
    _wire_base_url,
    rerank_route,
)
from lilbee.providers.backends.liter_llm.errors import (
    _CHAT_FAILED,
    _EMBED_FAILED,
    _RERANK_FAILED,
    PresetCall,
    _preset_call,
    _provider_error,
    asks_for_schema,
)
from lilbee.providers.backends.liter_llm.events import (
    _finish_reason,
    _next_chunk,
    _reasoning,
    _text,
    _tool_call,
    _tool_call_delta,
    _usage,
)
from lilbee.providers.base import (
    NO_ANSWER_MESSAGE,
    ClosableIterator,
    ProviderError,
    ProviderErrorKind,
    ReasoningDelta,
    TokenUsage,
)
from lilbee.providers.local_servers import (
    OLLAMA,
    LocalServerSpec,
    detect_local_server,
    listing_entries,
    openai_models_url,
)
from lilbee.providers.model_ref import ProviderModelRef
from lilbee.providers.reasoning import ThinkTagSplitter, message_parts
from lilbee.providers.roles import WorkerRole
from lilbee.providers.sdk_backend import (
    CompletionRequest,
    CompletionResult,
    EmbeddingRequest,
    EmbeddingResult,
    RerankRequest,
    RerankResult,
    SdkToolCallDelta,
    StreamChunk,
)
from lilbee.providers.server_registry import is_loopback_url
from lilbee.runtime.asyncio_loop import request_loop
from lilbee.runtime.cancellation import CancelSignal, TaskCancelledError

log = logging.getLogger(__name__)

# The catalog's ``mode`` value for a chat model; embedding, image and audio models carry others.
_CHAT_MODE = "chat"
# lilbee provider key -> catalog provider id, where the two differ. The routing key
# ``gemini`` is the catalog's ``google``. Every other lilbee provider uses the same id.
_CATALOG_PROVIDER = {"gemini": "google"}
# The chat models liter-llm counts with their own tokenizer: OpenAI's o200k models, for
# which it loads Xenova/gpt-4o. A count under another model's tokenizer can read below
# the real count and make the provider refuse a request it was told fits, so every other
# model (Claude gets the Claude 2 tokenizer, gemini and llama gated repos, gpt-4 and
# gpt-3.5 are cl100k) keeps the byte estimate. Matched as name prefixes.
_OWN_TOKENIZER_PROVIDER = "openai"
_OWN_TOKENIZER = ("gpt-4o", "chatgpt-4o", "gpt-4.1", "gpt-4.5", "gpt-5", "o1", "o3", "o4")


def _entry_names(data: object, collection: str, key: str) -> list[str] | None:
    """Return each entry's string *key* from ``data[collection]``; None on a wrong-shape reply."""
    entries = listing_entries(data, collection, key)
    return None if entries is None else [e[key] for e in entries]


def _close_chunk_stream(stream: Any) -> None:
    """Close an async chunk stream so the SDK releases its connection.

    A failure to close is logged and dropped, so it never hides the error
    that ended the stream.
    """
    try:
        request_loop.run(stream.aclose())
    except Exception:
        log.debug("Closing the chat stream failed", exc_info=True)


class _OpenStream:
    """Chunk iterator that owns the SDK stream and closes it when it ends, fails or is closed."""

    def __init__(self, chunks: Generator[StreamChunk], stream: Any) -> None:
        self._chunks = chunks
        self._stream = stream

    def __iter__(self) -> _OpenStream:
        return self

    def __next__(self) -> StreamChunk:
        try:
            return next(self._chunks)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Close the chunk generator and the SDK stream, whether or not iteration began."""
        self._chunks.close()
        _close_chunk_stream(self._stream)


def _item_chunk(item: str | ReasoningDelta) -> StreamChunk:
    """The stream chunk that carries one split item: answer text or a reasoning delta."""
    if isinstance(item, ReasoningDelta):
        return StreamChunk(content="", reasoning=item.text)
    return StreamChunk(content=item)


def _delta_chunks(
    items: list[str | ReasoningDelta],
    finish_reason: str | None,
    tool_call_deltas: tuple[SdkToolCallDelta, ...],
    usage: TokenUsage | None,
) -> list[StreamChunk]:
    """The chunks of one engine delta; finish, tool-call and usage fields ride on the last text."""
    chunks = [_item_chunk(item) for item in items]
    if not (finish_reason or tool_call_deltas or usage is not None):
        return chunks
    if chunks and not chunks[-1].reasoning:
        last = replace(
            chunks[-1], finish_reason=finish_reason, tool_call_deltas=tool_call_deltas, usage=usage
        )
        return [*chunks[:-1], last]
    return [
        *chunks,
        StreamChunk(
            content="", finish_reason=finish_reason, tool_call_deltas=tool_call_deltas, usage=usage
        ),
    ]


def _message_parts(message: Any) -> tuple[tuple[str, ...], str]:
    """A reply message's reasoning parts and answer text; its field comes first."""
    if message is None:
        return (), ""
    extracted = _reasoning(message)
    return message_parts(extracted, _text(message.content))


class LiterLlmBackend:
    """``LlmSdkBackend`` adapter backed by the ``liter-llm`` SDK."""

    def __init__(self) -> None:
        # Model names whose token count raised a liter-llm error, almost always a
        # tokenizer that did not load. liter-llm keeps no record of a failed load and
        # holds a process-wide lock while it tries, so a retry on each count could
        # wait for a network timeout every time.
        self._failed_tokenizers: set[str] = set()

    def available(self) -> bool:
        """Return True if the underlying SDK is installed."""
        return availability.provider_sdk_available()

    def supports_tools(self, _model_ref: str) -> bool:
        """Optimistic: all SDK-routed refs report tool support.

        A model that lacks a tool template just returns an empty
        ``tool_calls`` array, which the dispatch handles as a normal
        end-of-turn.
        """
        return True

    def count_chat_tokens(self, ref: ProviderModelRef, text: str) -> int:
        """Count *text* with ``liter_llm.count_tokens`` for a model listed in ``_OWN_TOKENIZER``."""
        if ref.provider != _OWN_TOKENIZER_PROVIDER or not ref.name.startswith(_OWN_TOKENIZER):
            raise for_client(
                NotImplementedError(f"liter-llm has no tokenizer of {ref.for_display()}'s own")
            )
        if ref.name in self._failed_tokenizers:
            raise for_client(ProviderError(f"Token count for {ref.for_display()} failed earlier"))
        liter_llm = _require_sdk()
        try:
            return int(liter_llm.count_tokens(ref.name, text))
        except liter_llm.LiterLlmError as exc:
            self._failed_tokenizers.add(ref.name)
            raise for_client(
                ProviderError(f"Token count for {ref.for_display()} failed: {exc}")
            ) from exc

    def configure_logging(self, *, suppress_debug: bool) -> None:
        """Do nothing: liter-llm prints no debug banner, so there is nothing to suppress."""

    def complete(self, request: CompletionRequest) -> CompletionResult:
        """Run a single-shot completion through ``liter_llm.chat``."""
        liter_llm = _require_sdk()
        model = request.ref.for_display()
        preset = _preset_call(request.ref, request.api_base, request.role)
        try:
            fields = _chat_fields(request, stream=False)
            client = _client(
                fields["model"],
                _wire_base_url(fields["model"], request.api_base),
                request.api_key,
                request.ref.is_preset,
            )
            response = request_loop.run(
                liter_llm.chat(client, liter_llm.ChatCompletionRequest(**fields)), request.cancel
            )
        except TaskCancelledError:
            raise
        except Exception as exc:
            raise _provider_error(
                _CHAT_FAILED,
                exc,
                model,
                preset=preset,
                schema_requested=asks_for_schema(request.options),
            ) from exc
        choice = response.choices[0] if response.choices else None
        message = choice.message if choice is not None else None
        if request.role is WorkerRole.CHAT:
            reasoning, content = _message_parts(message)
        else:
            reasoning, content = (), _text(message.content) if message is not None else ""
        return CompletionResult(
            content=content,
            reasoning=reasoning,
            finish_reason=_finish_reason(choice.finish_reason) if choice is not None else None,
            usage=_usage(response.usage),
            model=response.model or None,
            tool_calls=tuple(_tool_call(c) for c in (message.tool_calls or []))
            if message is not None
            else (),
        )

    def complete_stream(self, request: CompletionRequest) -> ClosableIterator[StreamChunk]:
        """Stream a completion through ``liter_llm.chat_stream``.

        The first chunk is read before returning, so a connection or auth
        failure raises here, as it does for a single-shot call.
        """
        liter_llm = _require_sdk()
        model = request.ref.for_display()
        preset = _preset_call(request.ref, request.api_base, request.role)
        try:
            fields = _chat_fields(request, stream=True)
            client = _client(
                fields["model"],
                _wire_base_url(fields["model"], request.api_base),
                request.api_key,
                request.ref.is_preset,
            )
            stream = liter_llm.chat_stream(client, liter_llm.ChatCompletionRequest(**fields))
            first = request_loop.run(_next_chunk(stream), request.cancel)
        except TaskCancelledError:
            _close_chunk_stream(stream)
            raise
        except Exception as exc:
            raise _provider_error(
                _CHAT_FAILED,
                exc,
                model,
                preset=preset,
                schema_requested=asks_for_schema(request.options),
            ) from exc
        # The library drops an error line it does not read, which leaves no chunk at all.
        if first is None:
            raise ProviderError(
                NO_ANSWER_MESSAGE,
                kind=ProviderErrorKind.SERVER,
                public_message=NO_ANSWER_MESSAGE,
            )
        chunks = self._stream_chunks(
            stream, first, model, preset, request.role is WorkerRole.CHAT, request.cancel
        )
        return _OpenStream(chunks, stream)

    @staticmethod
    def _stream_chunks(
        stream: Any,
        first: Any,
        model: str,
        preset: PresetCall | None,
        lift: bool,
        cancel: CancelSignal | None,
    ) -> Generator[StreamChunk]:
        """Yield ``StreamChunk`` values from a liter-llm chunk stream.

        Exceptions raised mid-iteration are classified into ``ProviderError``
        so the semantic layer sees a consistent error type regardless of
        where the SDK failed.
        """
        chunk = first
        splitter = ThinkTagSplitter()
        try:
            while chunk is not None:
                choice = chunk.choices[0] if chunk.choices else None
                items: list[str | ReasoningDelta] = []
                finish_reason = None
                tool_call_deltas: tuple[SdkToolCallDelta, ...] = ()
                if choice is not None:
                    delta = choice.delta
                    items = (
                        splitter.feed_fields(_reasoning(delta), delta.content or "")
                        if lift
                        else ([delta.content] if delta.content else [])
                    )
                    finish_reason = _finish_reason(choice.finish_reason)
                    tool_call_deltas = tuple(_tool_call_delta(c) for c in delta.tool_calls or [])
                usage = _usage(chunk.usage) if chunk.usage is not None else None
                if finish_reason:
                    items += splitter.finish()
                yield from _delta_chunks(items, finish_reason, tool_call_deltas, usage)
                chunk = request_loop.run(_next_chunk(stream), cancel)
            yield from map(_item_chunk, splitter.finish())
        except TaskCancelledError:
            raise
        except Exception as exc:
            raise _provider_error(_CHAT_FAILED, exc, model, preset=preset) from exc

    def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        """Embed inputs through ``liter_llm.embed``."""
        liter_llm = _require_sdk()
        model = _route_model(request.ref, request.api_base)
        preset = _preset_call(request.ref, request.api_base, WorkerRole.EMBED)
        try:
            client = _client(
                model,
                _wire_base_url(model, request.api_base),
                request.api_key,
                request.ref.is_preset,
            )
            response = request_loop.run(
                liter_llm.embed(
                    client, liter_llm.EmbeddingRequest(model=model, input=request.inputs)
                )
            )
        except Exception as exc:
            raise _provider_error(
                _EMBED_FAILED, exc, request.ref.for_display(), preset=preset
            ) from exc
        # Order by the response's ``index`` rather than arrival order: a proxy or
        # gateway may return the batch out of order, and the consumer zips vectors
        # to inputs positionally, so a reorder would silently mis-pair every chunk
        # with the wrong vector.
        ordered = sorted(response.data, key=lambda item: item.index)
        # Reordering is not the only way the positional zip breaks. A gateway that
        # drops an item, or repeats an index, yields a batch that still sorts
        # cleanly but no longer corresponds one-to-one with the inputs. A
        # spec-conforming response carries exactly one item per input, indexed
        # 0..n-1, so anything else is refused rather than silently mis-paired.
        expected = len(request.inputs)
        if [item.index for item in ordered] != list(range(expected)):
            message = (
                f"Embedding response does not match the request: expected {expected} "
                f"vectors indexed 0-{expected - 1}, got {len(ordered)}. The endpoint "
                "returned an incomplete or misindexed batch."
            )
            raise ProviderError(message, kind=ProviderErrorKind.SERVER, public_message=message)
        return EmbeddingResult(
            vectors=[list(item.embedding) for item in ordered], model=response.model or None
        )

    def rerank(self, request: RerankRequest) -> RerankResult:
        """Rerank documents via ``liter_llm.rerank`` (Cohere, Voyage, Jina, Together, HF TEI).

        The SDK returns results sorted by relevance; we restore input
        order via each result's ``index`` so scores line up with the
        caller's ``candidates`` list.
        """
        if not request.candidates:
            return RerankResult(scores=[])
        liter_llm = _require_sdk()
        model, base_url = rerank_route(request.ref, request.api_base, request.rerank_wire)
        preset = _preset_call(request.ref, request.api_base, WorkerRole.RERANK, request.rerank_wire)
        try:
            client = _client(model, base_url, request.api_key, request.ref.is_preset)
            response = request_loop.run(
                liter_llm.rerank(
                    client,
                    liter_llm.RerankRequest(
                        model=model, query=request.query, documents=request.candidates
                    ),
                )
            )
        except Exception as exc:
            raise _provider_error(
                _RERANK_FAILED, exc, request.ref.for_display(), preset=preset
            ) from exc
        scores = [0.0] * len(request.candidates)
        for item in response.results:
            scores[item.index] = float(item.relevance_score)
        return RerankResult(scores=scores)

    def list_models(self, *, spec: LocalServerSpec, base_url: str, api_key: str) -> list[str]:
        """List models from Ollama (``/api/tags``) or an OpenAI-compatible ``/v1/models``.

        *spec* is the configured server being listed, so the kind never depends on the
        address. Ollama is listed without a key, as on the request path.
        """
        clean_base = base_url.rstrip("/")
        if spec is OLLAMA:
            return self._list_ollama_models(clean_base)
        return self._list_openai_models(clean_base, api_key)

    def list_chat_models(self, provider: str) -> list[str]:
        """Return the bare chat-model names liter-llm's built-in catalog holds for *provider*.

        The catalog is embedded, so the call needs no network and no key. Names
        come back without the ``provider/`` prefix, sorted; the routing layer adds
        the prefix back. A provider the catalog does not hold, or an empty one,
        gives an empty list: the library reads an empty id as "every provider".
        A library that is installed but cannot import also gives an empty list,
        so the model pickers show no hosted models instead of failing.
        """
        catalog_id = _CATALOG_PROVIDER.get(provider, provider)
        if not catalog_id:
            return []
        try:
            sdk = _require_sdk()
        except ProviderError:
            log.debug("Provider library unavailable; no hosted chat models", exc_info=True)
            return []
        models = sdk.list_catalog_models(catalog_id)
        return sorted({m.model for m in models if m.mode == _CHAT_MODE})

    @staticmethod
    def _list_ollama_models(base_url: str) -> list[str]:
        """List models via the Ollama ``/api/tags`` endpoint."""
        try:
            url = f"{base_url}/api/tags"
            resp = httpx.get(
                url,
                timeout=DEFAULT_HTTP_TIMEOUT,
                trust_env=not is_loopback_url(url),
                verify=httpx.create_ssl_context(),
            )
            resp.raise_for_status()
            names = _entry_names(resp.json(), "models", "name")
        except (httpx.HTTPError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise for_client(ProviderError(f"Cannot list models: {exc}")) from exc
        if names is None:
            raise for_client(ProviderError("Cannot list models: unexpected reply shape"))
        return names

    @staticmethod
    def _list_openai_models(base_url: str, api_key: str) -> list[str]:
        """List models via an OpenAI-compatible ``/v1/models`` endpoint."""
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            url = openai_models_url(base_url)
            resp = httpx.get(
                url,
                headers=headers,
                timeout=DEFAULT_HTTP_TIMEOUT,
                trust_env=not is_loopback_url(url),
                verify=httpx.create_ssl_context(),
            )
            resp.raise_for_status()
            names = _entry_names(resp.json(), "data", "id")
        except (httpx.HTTPError, json.JSONDecodeError, UnicodeDecodeError):
            log.debug("Failed to list models via /v1/models", exc_info=True)
            return []
        if names is None:
            log.debug("Unexpected reply shape from /v1/models")
            return []
        return names

    def pull_model(
        self,
        model: str,
        *,
        base_url: str,
        on_progress: Callable[..., Any] | None = None,
    ) -> None:
        """Refuse to pull: local servers (Ollama, LM Studio) are read-only.

        Their models are managed in their own app and surface here once
        present, so lilbee never downloads them over the network.
        """
        spec = detect_local_server(base_url.rstrip("/"))
        server = spec.display_name if spec is not None else "This server"
        raise for_client(
            ProviderError(
                f"{server} doesn't download models over the network. "
                f"Add the model in its own app, then pick it here.",
            )
        )

    def show_model(self, model: str, *, base_url: str) -> dict[str, Any] | None:
        """Get model info via the Ollama ``/api/show`` endpoint.

        Returns the raw ``parameters`` text and the ``capabilities`` list
        (newer Ollama versions) so callers can check for vision support.
        Returns ``None`` for servers without a metadata endpoint (LM Studio).
        """
        clean_base = base_url.rstrip("/")
        spec = detect_local_server(clean_base)
        if spec is None or not spec.supports_show:
            return None
        # Ollama's API uses bare model names; the routing-layer prefix has
        # to come off before the request goes out.
        ollama_name = model.removeprefix(OLLAMA.wire_prefix)
        try:
            resp = httpx.post(
                f"{clean_base}/api/show",
                json={"name": ollama_name},
                timeout=DEFAULT_HTTP_TIMEOUT,
                trust_env=not is_loopback_url(clean_base),
                verify=httpx.create_ssl_context(),
            )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, json.JSONDecodeError, UnicodeDecodeError):
            return None
        if not isinstance(data, dict):
            return None

        result: dict[str, Any] = {}

        params = data.get("parameters", "")
        if isinstance(params, str) and params:
            result["parameters"] = params
        elif params:
            result["parameters"] = str(params)

        capabilities = data.get("capabilities")
        if isinstance(capabilities, list):
            result["capabilities"] = capabilities

        return result or None
