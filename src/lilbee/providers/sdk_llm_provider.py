"""SDK-agnostic LLM provider implementing the public ``LLMProvider`` Protocol.

``SdkLLMProvider`` owns the semantic layer: the API key each request
carries, option translation, model-ref parsing, error wrapping, and lazy
one-shot backend initialization (``configure_logging`` on first use).
It speaks to the underlying SDK exclusively through an
``LlmSdkBackend``, so swapping SDKs is a one-file adapter change.

Zero direct SDK imports live here. The adapter owns SDK-specific
concerns like wire-format prefixes (``ollama/``) and OpenAI content-parts
schema for image inputs.
"""

from __future__ import annotations

import contextlib
import functools
import logging
from collections.abc import Callable
from typing import Any, Literal, overload

import numpy as np

from lilbee.core.client_text import for_client
from lilbee.core.config import active_config
from lilbee.core.vectors import Vector
from lilbee.providers.base import (
    REASONING_OPTION,
    VISION_CAPABILITY,
    ChatMessage,
    ChatResult,
    ChatStreamItem,
    ChatToolResult,
    ClosableIterator,
    FinishReason,
    LLMProvider,
    ProviderError,
    ReasoningDelta,
    StreamFinish,
    ToolCall,
    ToolCallDelta,
    byte_token_estimate,
    ocr_page_text,
    reply_of,
    require_role_ref,
)
from lilbee.providers.key_check import provider_api_key_in_use
from lilbee.providers.local_servers import LocalServerSpec, local_server_for_key
from lilbee.providers.local_servers.config_urls import (
    base_url_for,
    configured_local_servers,
    local_server_api_key,
)
from lilbee.providers.model_ref import ProviderModelRef, parse_model_ref, translate_options
from lilbee.providers.reasoning_limit import (
    cut_reasoning,
    reasoning_limit,
    recut_result,
    refuse_reasoning,
    refused_result,
)
from lilbee.providers.roles import WorkerRole
from lilbee.providers.sdk_backend import (
    CompletionRequest,
    EmbeddingRequest,
    LlmSdkBackend,
    RerankRequest,
)
from lilbee.providers.server_registry import RerankWire, ServerRoute, check_role
from lilbee.runtime.cancellation import CancelSignal, TaskCancelledError
from lilbee.runtime.daemon_call import DaemonCall

log = logging.getLogger(__name__)

# Most inputs one embedding request carries. A stock TEI server refuses more than
# 32 with HTTP 422; OpenAI-style servers allow far more, so this is the lowest limit.
EMBED_MAX_INPUTS = 32

_VISION_OCR_TIMEOUT_ERROR = "Vision OCR timed out after {timeout:g}s."


def _checked_route(ref: ProviderModelRef, role: WorkerRole) -> ServerRoute | None:
    """The route of a preset ref, checked for *role*; None for any other ref."""
    if not ref.is_preset:
        return None
    return check_role(ref, role)


def _api_base_for(ref: ProviderModelRef, route: ServerRoute | None = None) -> str | None:
    """Endpoint for a preset or local-server ref; ``None`` for hosted APIs (no base needed)."""
    if route is not None:
        return route.base_url
    if local_server_for_key(ref.provider) is not None:
        return base_url_for(ref.provider)
    return None


def _api_key_for(ref: ProviderModelRef, route: ServerRoute | None = None) -> str | None:
    """A preset sends its own key or none; a hosted ref sends only the key the key check tests.

    Ollama sends none. Other local-server refs send ``llm_api_key``.
    """
    if route is not None:
        return route.api_key
    if ref.is_api:
        return provider_api_key_in_use(ref.provider)
    spec = local_server_for_key(ref.provider)
    if spec is not None:
        return local_server_api_key(spec)
    return active_config().llm_api_key or None


class SdkLLMProvider(LLMProvider):
    """Provider that delegates SDK calls to an ``LlmSdkBackend``."""

    def __init__(self, backend: LlmSdkBackend) -> None:
        self._backend = backend
        self._initialized = False

    def _ensure_initialized(self) -> None:
        """Run ``configure_logging(suppress_debug=cfg.json_mode)`` once, before any SDK call."""
        if self._initialized:
            return
        try:
            self._backend.configure_logging(suppress_debug=active_config().json_mode)
        except (ImportError, AttributeError):
            log.debug("backend.configure_logging failed", exc_info=True)
        self._initialized = True

    def embed(self, texts: list[str]) -> list[Vector]:
        """Embed texts in requests of at most EMBED_MAX_INPUTS, returning vectors in input order."""
        self._ensure_initialized()
        ref = parse_model_ref(require_role_ref(active_config().embedding_model, WorkerRole.EMBED))
        route = _checked_route(ref, WorkerRole.EMBED)
        vectors: list[Vector] = []
        for start in range(0, len(texts), EMBED_MAX_INPUTS):
            request = EmbeddingRequest(
                ref=ref,
                inputs=texts[start : start + EMBED_MAX_INPUTS],
                api_base=_api_base_for(ref, route),
                api_key=_api_key_for(ref, route),
            )
            try:
                result = self._backend.embed(request)
            except ProviderError:
                raise
            except Exception as exc:
                raise for_client(ProviderError(f"Embedding failed: {exc}")) from exc
            vectors.extend(np.asarray(vec, dtype=np.float32) for vec in result.vectors)
        return vectors

    def count_tokens(self, text: str) -> int:
        """Cloud SDK backends expose no local tokenizer, so chunk sizing falls back
        to a character estimate (see LilbeeTokenizerBackend)."""
        raise NotImplementedError("SDK backends have no local tokenizer for chunk sizing")

    def count_chat_prompt_tokens(
        self,
        messages: list[ChatMessage],
        *,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> int:
        """Cloud SDK backends render no prompt locally, so an exact count is unavailable."""
        raise NotImplementedError("SDK backends have no tokenizer for chat prompt counts")

    def estimate_chat_tokens(self, text: str, *, model: str | None = None) -> int:
        """Count *text* with the model's own tokenizer where the SDK has one, else in bytes."""
        chat_model = model or active_config().chat_model
        ref = parse_model_ref(require_role_ref(chat_model, WorkerRole.CHAT))
        try:
            return self._backend.count_chat_tokens(ref, text)
        except (NotImplementedError, ProviderError):
            log.debug("No tokenizer count for %s; counting bytes", ref.for_display(), exc_info=True)
            return byte_token_estimate(text)

    @overload
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        stream: Literal[False] = False,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        role: WorkerRole = WorkerRole.CHAT,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ChatResult: ...

    @overload
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        stream: Literal[True],
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        role: WorkerRole = WorkerRole.CHAT,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ClosableIterator[ChatStreamItem]: ...

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        stream: bool = False,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        role: WorkerRole = WorkerRole.CHAT,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ChatResult | ClosableIterator[ChatStreamItem]:
        """Chat completion via the configured backend.

        Non-streaming returns a :class:`ChatResult` carrying the assistant
        text, any tool-call frames the model emitted, and a finish reason.
        Streaming yields :data:`ChatStreamItem` frames (text tokens, reasoning
        deltas and tool-call deltas). *role* is the role a server preset must serve: vision for OCR.
        *internal* marks a call that lilbee makes for itself. A hosted backend has no
        default to withhold, and a missing answer is not an error for such a call.
        """
        self._ensure_initialized()
        ref = parse_model_ref(require_role_ref(model or active_config().chat_model, role))
        route = _checked_route(ref, role)
        if tools and not self.supports_tools(model or active_config().chat_model):
            chosen = model or active_config().chat_model
            raise for_client(
                ProviderError(
                    f"Model '{chosen}' does not support tool calls. Pick a different "
                    f"chat model that advertises tool support, or remove tools from "
                    f"the request.",
                )
            )

        def request_for(
            sent: list[dict[str, str]], wanted: dict[str, Any] | None
        ) -> CompletionRequest:
            translated = translate_options(wanted, ref) if wanted else {}
            if tools is not None:
                translated["tools"] = tools
            if tool_choice is not None:
                translated["tool_choice"] = tool_choice
            return CompletionRequest(
                ref=ref,
                messages=list(sent),
                options=translated,
                api_base=_api_base_for(ref, route),
                api_key=_api_key_for(ref, route),
                role=role,
                cancel=cancel,
            )

        request = request_for(messages, options)
        # OCR is a transcription, which no reasoning rule applies to.
        if role is WorkerRole.VISION:
            return self._chat_stream(request) if stream else self._complete(request)
        given = options or {}
        thinks = given.get("think") is not False
        limit = functools.partial(
            reasoning_limit,
            ctx=None,
            prompt_tokens=0,
            max_tokens=given.get("num_predict"),
            request=given.get(REASONING_OPTION),
        )
        again = {**given, "think": False}
        spoken_model = model or active_config().chat_model

        def nudged(prompt: str, wanted: dict[str, Any]) -> CompletionRequest:
            return request_for([*messages, {"role": "user", "content": prompt}], wanted)

        if stream:
            frames = self._chat_stream(request)
            if not thinks:
                return refuse_reasoning(
                    frames,
                    resend=lambda prompt: self._chat_stream(nudged(prompt, given)),
                    resend_limit=lambda _prompt: limit(),
                    model=spoken_model,
                )
            return cut_reasoning(
                frames,
                limit=limit,
                resend=lambda prompt: self._chat_stream(nudged(prompt, again)),
                resend_limit=lambda _prompt: limit(),
                model=spoken_model,
            )
        completed = self._complete(request)
        if not thinks:
            finish = functools.partial(
                refused_result,
                completed,
                resend=lambda prompt: self._complete(nudged(prompt, given)),
                model=spoken_model,
            )
        else:
            finish = functools.partial(
                recut_result,
                completed,
                limit=limit,
                resend=lambda prompt: self._complete(nudged(prompt, again)),
                model=spoken_model,
            )
        return reply_of(finish, internal=internal)

    def _complete(self, request: CompletionRequest) -> ChatResult:
        """One finished chat call, with a backend failure reported as ``ProviderError``."""
        try:
            result = self._backend.complete(request)
        except (ProviderError, TaskCancelledError):
            raise
        except Exception as exc:
            raise for_client(ProviderError(f"Chat failed: {exc}")) from exc
        return ChatResult(
            text=result.content,
            tool_calls=tuple(
                ToolCall(id=tc.id, name=tc.name, arguments=tc.arguments) for tc in result.tool_calls
            ),
            finish_reason=FinishReason.coerce(result.finish_reason),
            usage=result.usage,
            reasoning=result.reasoning,
        )

    def supports_tools(self, model_ref: str) -> bool:
        """Delegate to the backend's ``supports_tools`` probe."""
        return self._backend.supports_tools(model_ref)

    def chat_with_tools(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[dict[str, Any]],
        tool_choice: str | dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ChatToolResult:
        """Tool-calling chat for remote/SDK models.

        The base stub raises, but this backend advertises tool support and ``chat``
        already forwards tools/tool_choice, so route through it instead of refusing.
        """
        result = self.chat(
            # Pass each message through whole: a tool conversation carries
            # ``tool_calls`` / ``tool_call_id`` / ``name`` that link an assistant
            # call to its result, and stripping to role+content breaks that chain.
            [dict(m) for m in messages],
            stream=False,
            options=options,
            model=model,
            tools=tools,
            tool_choice=tool_choice,
            internal=internal,
            cancel=cancel,
        )
        return ChatToolResult(content=result.text, tool_calls=list(result.tool_calls))

    def _chat_stream(self, request: CompletionRequest) -> ClosableIterator[ChatStreamItem]:
        """Yield content tokens and tool-call deltas from a streaming completion.

        Exceptions surfaced by the backend at either call time or during
        iteration are re-raised as ``ProviderError`` so callers always
        see a consistent error type. The backend stream closes on every exit.
        """
        try:
            with contextlib.closing(self._backend.complete_stream(request)) as stream:
                for chunk in stream:
                    if chunk.reasoning:
                        yield ReasoningDelta(text=chunk.reasoning)
                    if chunk.content:
                        yield chunk.content
                    for delta in chunk.tool_call_deltas:
                        yield ToolCallDelta(
                            index=delta.index,
                            id=delta.id,
                            name=delta.name,
                            arguments_delta=delta.arguments_delta,
                        )
                    if chunk.finish_reason is not None:
                        # The closing chunk's finish_reason lets the dispatch report
                        # length/stop, matching the non-streaming path.
                        yield StreamFinish(reason=FinishReason.coerce(chunk.finish_reason))
                    if chunk.usage is not None:
                        yield chunk.usage
        except (ProviderError, TaskCancelledError):
            raise
        except Exception as exc:
            raise for_client(ProviderError(f"Chat failed: {exc}")) from exc

    def vision_ocr(
        self,
        png_bytes: bytes,
        model: str,
        prompt: str = "",
        *,
        timeout: float | None = None,
        cancel: CancelSignal | None = None,
    ) -> str:
        """OCR via a multipart chat completion; ``timeout`` enforced on a daemon thread."""
        from lilbee.vision import build_vision_messages, resolve_ocr_prompt

        if cancel is not None and cancel.is_set():
            raise TaskCancelledError

        messages = build_vision_messages(prompt or resolve_ocr_prompt(model), png_bytes)
        if timeout and timeout > 0:
            # The caller is freed at the deadline; a wedged call's thread lives until
            # the backend httpx timeout, and exit does not wait for it.
            call = DaemonCall(
                lambda: self.chat(messages, stream=False, model=model, role=WorkerRole.VISION),
                name="vision-ocr",
            )
            if not call.wait(timeout):
                raise for_client(ProviderError(_VISION_OCR_TIMEOUT_ERROR.format(timeout=timeout)))
            result = call.result()
        else:
            result = self.chat(messages, stream=False, model=model, role=WorkerRole.VISION)
        if not isinstance(result, ChatResult):
            raise for_client(
                ProviderError(
                    f"Vision OCR returned non-text response ({type(result).__name__}).",
                )
            )
        return ocr_page_text(result)

    def vision_slot_capacity(self) -> int | None:
        """Hosted backends have no local OCR slots; the caller estimates."""
        return None

    def list_models(self, *, server: LocalServerSpec | None = None) -> list[str]:
        """List models across every configured local server, or of *server* alone.

        A single unreachable server is logged and skipped so its outage does not
        drop the models served by the other reachable servers.
        """
        names: list[str] = []
        for spec, base_url in configured_local_servers():
            if server not in (None, spec):
                continue
            try:
                api_key = active_config().llm_api_key
                names.extend(
                    self._backend.list_models(spec=spec, base_url=base_url, api_key=api_key)
                )
            except NotImplementedError:
                continue
            except Exception as exc:
                log.debug("Skipping unreachable local server %s: %s", spec.key, exc)
        return names

    def list_chat_models(self, provider: str) -> list[str]:
        """List frontier chat models known to the backend for *provider*.

        Initializes the backend first so ``cfg.json_mode`` suppression is
        applied before the SDK import inside the backend runs.
        """
        self._ensure_initialized()
        try:
            return self._backend.list_chat_models(provider)
        except NotImplementedError:
            return []
        except ProviderError:
            raise
        except Exception as exc:
            raise for_client(ProviderError(f"Listing chat models failed: {exc}")) from exc

    def pull_model(self, model: str, *, on_progress: Callable[..., Any] | None = None) -> None:
        """Pull a model via the backend."""
        try:
            base_url = _api_base_for(parse_model_ref(model)) or ""
            self._backend.pull_model(model, base_url=base_url, on_progress=on_progress)
        except NotImplementedError as exc:
            raise for_client(
                ProviderError(
                    f"Cannot pull model '{model}': backend does not support pulling",
                )
            ) from exc
        except ProviderError:
            raise
        except Exception as exc:
            raise for_client(ProviderError(f"Cannot pull model '{model}': {exc}")) from exc

    def show_model(self, model: str) -> dict[str, Any] | None:
        """Return model metadata, or None when unsupported or not found."""
        try:
            base_url = _api_base_for(parse_model_ref(model)) or ""
            return self._backend.show_model(model, base_url=base_url)
        except NotImplementedError:
            return None
        except ProviderError:
            raise
        except Exception as exc:
            raise for_client(ProviderError(f"Showing model '{model}' failed: {exc}")) from exc

    def get_capabilities(self, model: str) -> list[str]:
        """Return capability tags from ``show_model`` output, or ``[]``.

        The ``vision`` tag is left out: remote models do not get images.
        """
        info = self.show_model(model)
        if info is None:
            return []
        caps = info.get("capabilities", [])
        if not isinstance(caps, list):
            return []
        return [cap for cap in caps if cap != VISION_CAPABILITY]

    def rerank(self, query: str, candidates: list[str]) -> list[float]:
        """Rerank candidates via the SDK backend using ``cfg.reranker_model``."""
        if not candidates:
            return []
        self._ensure_initialized()
        ref = parse_model_ref(require_role_ref(active_config().reranker_model, WorkerRole.RERANK))
        route = _checked_route(ref, WorkerRole.RERANK)
        request = RerankRequest(
            ref=ref,
            query=query,
            candidates=candidates,
            api_base=_api_base_for(ref, route),
            api_key=_api_key_for(ref, route),
            rerank_wire=RerankWire.V1 if route is None else route.rerank_wire,
        )
        try:
            result = self._backend.rerank(request)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"Rerank failed: {exc}") from exc
        return result.scores

    def supports_rerank(self) -> bool:
        """SDK-backed rerank is available when the underlying SDK is importable."""
        return self._backend.available()

    def available(self) -> bool:
        """Return True when the configured SDK backend can service catalog calls."""
        return self._backend.available()

    def shutdown(self) -> None:
        """SDK-backed providers hold no lilbee-side resources."""
