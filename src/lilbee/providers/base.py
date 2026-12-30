"""Base protocol and exceptions for LLM providers."""

from __future__ import annotations

import re
from collections.abc import Callable, Hashable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    Protocol,
    Self,
    TypeVar,
    overload,
    runtime_checkable,
)

from pydantic import BaseModel

from lilbee.core.client_text import (
    UNEXPECTED_FAILURE_MESSAGE,
    ClientFacing,
    for_client,
    full_text,
    joined,
    mark_of,
    own_words,
    quotes,
    rewritten,
)
from lilbee.core.health_warnings import HealthWarning
from lilbee.core.remedy import Step, remedy
from lilbee.core.vectors import Vector
from lilbee.providers.fleet.redact import redact_output
from lilbee.providers.local_servers.spec import LocalServerSpec
from lilbee.providers.roles import RoleState, WorkerRole
from lilbee.runtime.cancellation import CancelSignal

if TYPE_CHECKING:
    from lilbee.providers.fleet.gpu_backends.process_memory import HeldMemory
    from lilbee.providers.fleet.launch import CtxStep
    from lilbee.providers.fleet.placement import LowFreeMemory
    from lilbee.providers.warm_progress import WarmProgress

T_co = TypeVar("T_co", covariant=True)

# What every provider holds back from the context window for the answer it is
# about to generate, plus a small margin for the chat template's own framing.
# One owner for both numbers: the fleet ENFORCES this default budget (rejecting a
# prompt that exceeds it), while retrieval FITS its context to it. An explicit
# over-large output reservation (num_predict past the default) is clamped back to
# this default rather than rejected, so an agent that over-reserves still fits.
# When the two disagreed, retrieval assembled prompts up to the margin larger than
# the engine would accept, and a grounded turn failed with a 400 the caller could
# do nothing about.
GENERATION_RESERVE_TOKENS = 1024
CONTEXT_WINDOW_MARGIN_TOKENS = 128
# Per-message tokens the chat template adds around each message. One owner:
# the chat windowing ENFORCES it and retrieval BUDGETS it, so a prompt
# retrieval assembles fits the check the provider runs.
CHAT_MESSAGE_OVERHEAD_TOKENS = 8

VISION_PAGE_CUT_ERROR = "Vision OCR stopped at the output token limit before the page ended."
VISION_PAGE_UNKNOWN_FINISH_ERROR = (
    "Vision OCR ended with a finish reason lilbee does not recognize, so the page may be cut."
)


def is_header_safe(secret: str) -> bool:
    """True when *secret* can travel in an HTTP header: printable ASCII only."""
    return secret.isascii() and secret.isprintable()


def prompt_token_budget(ctx: int, num_predict: int | None = None) -> int:
    """Tokens a prompt may occupy in a *ctx*-token window, reserve and margin removed."""
    return ctx - (num_predict or GENERATION_RESERVE_TOKENS) - CONTEXT_WINDOW_MARGIN_TOKENS


def byte_token_estimate(text: str) -> int:
    """UTF-8 bytes of *text*: no token encodes fewer than one byte, so this never reads low."""
    return len(text.encode("utf-8"))


THINK_OPEN_TAG = "<think>"
THINK_CLOSE_TAG = "</think>"


@runtime_checkable
class ClosableIterator(Iterator[T_co], Protocol[T_co]):
    """An iterator that releases resources when ``close()`` is called.

    Streaming chat responses use this to guarantee upstream resources (the
    fleet's in-flight request slot) are released even when callers truncate
    the stream before exhaustion. Generators satisfy this implicitly.
    """

    def close(self) -> None: ...


# The LLMOptions field a request's own reasoning limit travels in.
REASONING_OPTION = "reasoning_budget_tokens"


class LLMOptions(BaseModel):
    """Validated options passed to LLM providers.
    Only these fields are forwarded: everything else is rejected
    to prevent injection of sensitive parameters like api_base or api_key.
    """

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    seed: int | None = None
    num_predict: int | None = None
    repeat_penalty: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    num_ctx: int | None = None
    stop: list[str] | None = None
    # Thinking-template control for structured internal calls (schema
    # induction and similar): a small thinking model can burn its whole
    # token budget inside <think> and emit nothing. llama-server maps this
    # to chat_template_kwargs and Ollama to its think field; hosted-API translators drop it.
    think: bool | None = None
    # Structured-output request for the internal calls that want a bare JSON
    # value back. Must be listed here or the allowlist above silently drops it.
    response_format: dict[str, Any] | None = None
    # False makes llama-server evaluate the whole prompt, so a seeded reply does not
    # follow from what its slots hold. The SDK translator drops it for every other provider.
    cache_prompt: bool | None = None
    # The thinking budget one request asks for, in tokens. The fleet client sends it under
    # the engine's own name; no other translator forwards it.
    reasoning_budget_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return only non-None values as a dict."""
        return {k: v for k, v in self.model_dump().items() if v is not None}


class ChosenSeed(int):
    """A seed lilbee picked for an internal call, not one the user set.

    A provider with no seed field drops it and answers the call. A seed that is
    a plain ``int`` came from the user, and that provider refuses it.
    """


def filter_options(options: dict[str, Any]) -> dict[str, Any]:
    """Validate and filter generation options through LLMOptions model, keeping a ChosenSeed."""
    filtered = LLMOptions(**options).to_dict()
    if isinstance(options.get("seed"), ChosenSeed):
        filtered["seed"] = options["seed"]
    return filtered


def aux_options(num_predict: int, **extra: Any) -> dict[str, Any]:
    """Options for an internal call: a cap sized for its answer, with thinking off.

    A thinking model spends a small cap on reasoning, which the answer text
    leaves out, so the call returns nothing.
    """
    return {"num_predict": num_predict, "think": False, **extra}


def normalize_generation_options(options: dict[str, Any] | None) -> dict[str, Any]:
    """Validate options and map them to the per-call set an OpenAI/llama-server body takes.

    ``filter_options`` validates against :class:`LLMOptions`; ``num_predict`` then
    becomes ``max_tokens`` and ``num_ctx`` is dropped (a model-load param, not a
    per-call one). Shared by the fleet and SDK option translators so the mapping
    lives in one place.
    """
    if not options:
        return {}
    filtered = filter_options(options)
    if "num_predict" in filtered:
        filtered["max_tokens"] = filtered.pop("num_predict")
    filtered.pop("num_ctx", None)
    return filtered


SERVER_STOPPING_MESSAGE = "The server is stopping."
"""What a caller reads when a stop of the server ends its wait or its stream."""

PROVIDER_CLOSED_MESSAGE = (
    "lilbee closed the model engine before the request ended. Send the request again."
)
"""What a caller reads when a reload of the models or a close of lilbee ends its wait."""


class ProviderErrorKind(StrEnum):
    """Provider-agnostic category of a failed provider call.

    Classified by exception type at each backend boundary so callers can
    branch on the kind instead of matching message strings (which are
    provider-specific and drift between SDK versions).
    """

    AUTH = "auth"
    RATE_LIMIT = "rate_limit"
    CONTEXT_OVERFLOW = "context_overflow"
    NOT_FOUND = "not_found"
    BAD_REQUEST = "bad_request"
    CONNECTION = "connection"
    SERVER = "server"
    CAPACITY = "capacity"
    PORT_CONFLICT = "port_conflict"
    MODEL_FILE_BROKEN = "model_file_broken"
    CPU_UNSUPPORTED = "cpu_unsupported"
    GPU_START_FAILED = "gpu_start_failed"
    UNSUPPORTED_ARCHITECTURE = "unsupported_architecture"
    MISSING_LIBRARY = "missing_library"
    STARTING = "starting"
    # The engine did not finish starting within the waits: not retried, not rebuilt.
    WARM_TIMEOUT = "warm_timeout"
    ENGINE_MISSING = "engine_missing"
    UNKNOWN = "unknown"


# Kinds describing the backend, not the caller's request. Their text is built
# at the fleet boundary and carries up to 600 bytes of upstream body plus the
# dead server's stderr (loopback ports, engine paths), so it is logged rather
# than returned. The client-input kinds stay pass-through.
_INFRASTRUCTURE_KINDS = frozenset(
    {
        ProviderErrorKind.CONNECTION,
        ProviderErrorKind.SERVER,
        ProviderErrorKind.CAPACITY,
        ProviderErrorKind.PORT_CONFLICT,
        ProviderErrorKind.CPU_UNSUPPORTED,
        ProviderErrorKind.GPU_START_FAILED,
        ProviderErrorKind.MISSING_LIBRARY,
    }
)

BACKEND_FAILURE_MESSAGE = "The model backend is unavailable. Check the server logs for details."


class ProviderError(ClientFacing, Exception):
    """Raised when an LLM provider operation fails.

    ``kind`` is the provider-agnostic category; backends that can't classify a
    failure leave it ``UNKNOWN``. The message is redacted when the error is built.
    ``public_message`` is lilbee's own words for the failure, with nothing a server
    wrote; a response to a client sends it in place of the message. A client gets the
    message itself only when its class or its raise site marks it.
    """

    written_for_client: ClassVar[bool] = False

    def __init__(
        self,
        message: str,
        *,
        kind: ProviderErrorKind = ProviderErrorKind.UNKNOWN,
        public_message: str | None = None,
    ) -> None:
        self.kind = kind
        self._public_message = public_message
        # Kept unredacted: redaction can change a quoted cause past recognition.
        self._written = message
        super().__init__(rewritten(message, redact_output))

    @classmethod
    def around(cls, lead: str, cause: Exception, tail: str) -> Self:
        """The failure of a step that *cause* ended, in full and in words for a client."""
        return cls(
            joined(lead, str(cause).rstrip("."), tail),
            kind=cause.kind if isinstance(cause, ProviderError) else ProviderErrorKind.UNKNOWN,
            public_message=f"{lead}{client_message_of(cause).rstrip('.')}{tail}",
        )

    @property
    def public_message(self) -> str | None:
        """lilbee's own words for a client, when the error was built with them."""
        return self._public_message

    @property
    def client_message(self) -> str:
        """The words a client may get: no path or output of a server."""
        if self.public_message is not None:
            return self.public_message
        mark = mark_of(self)
        if isinstance(mark, str):
            return mark
        if mark or self.written_for_client:
            return self._words_around_cause()
        if self.kind in _INFRASTRUCTURE_KINDS:
            return BACKEND_FAILURE_MESSAGE
        return UNEXPECTED_FAILURE_MESSAGE

    def _words_around_cause(self) -> str:
        """This error's own words; the words of a provider cause that it does not quote."""
        cause = self.__cause__
        if isinstance(cause, ProviderError):
            said = str(cause).rstrip(".")
            differs = said and cause.client_message.rstrip(".") != said
            if differs and not quotes(full_text(self._written), cause):
                return cause.client_message
        return redact_output(own_words(self, self._written))

    @property
    def repeats_on_retry(self) -> bool:
        """Whether the same input fails the same way again, so a retry cannot help."""
        return self.kind is ProviderErrorKind.CONTEXT_OVERFLOW


def client_message_of(exc: BaseException) -> str:
    """The words a client may get for a model that did not load because of *exc*."""
    return exc.client_message if isinstance(exc, ProviderError) else BACKEND_FAILURE_MESSAGE


class EmbeddingModelChangedError(ProviderError):
    """No vector is returned: it would not come from the model the caller's Config names.

    The next call reads the new setting, so the failure clears by itself.
    """

    written_for_client = True

    def __init__(self, message: str) -> None:
        super().__init__(message, kind=ProviderErrorKind.STARTING)


class StructuredOutputRefusedError(ProviderError):
    """The engine refused the request over its ``response_format`` (a BAD_REQUEST)."""

    def __init__(self, message: str, *, public_message: str | None = None) -> None:
        super().__init__(message, kind=ProviderErrorKind.BAD_REQUEST, public_message=public_message)


class PromptTooLongError(ProviderError):
    """The engine refused a prompt past its window; *prompt_tokens* is its count, if named."""

    written_for_client = True

    def __init__(self, message: str, *, prompt_tokens: int | None = None) -> None:
        super().__init__(message, kind=ProviderErrorKind.CONTEXT_OVERFLOW)
        self.prompt_tokens = prompt_tokens


class CountUnavailableError(ProviderError):
    """The engine gave no usable token count, so the caller estimates."""


class EmbeddingOverflowError(ProviderError):
    """A context overflow raised by the embedding call."""


class WarmTimeoutError(ProviderError):
    """An engine that did not finish starting within *wait_s* seconds (None: not known)."""

    written_for_client = True

    def __init__(self, message: str, *, wait_s: float | None = None) -> None:
        super().__init__(message, kind=ProviderErrorKind.WARM_TIMEOUT)
        self.wait_s = wait_s


class EngineStalledError(WarmTimeoutError):
    """An engine that was stopped because its load made no progress."""


# The 400 message of a server that refuses a prompt longer than its window.
_PROMPT_LENGTH_OVERFLOW = re.compile(r"Prompt sequence length is greater than \d+")


def is_prompt_length_overflow(text: str) -> bool:
    """Whether *text* is the 400 message of a server refusing a prompt past its window."""
    return _PROMPT_LENGTH_OVERFLOW.search(text) is not None


# Tokens one image costs a prompt, whatever its bytes. An unmeasured over-estimate
# for window fitting; the engine's own count replaces it once the prompt is sent.
IMAGE_TOKEN_ESTIMATE = 1024

# Capability tag for image input. A local chat model reports it when its server
# runs a vision projector.
VISION_CAPABILITY = "vision"

# Human word per role for the not-configured error ("embedding model", not "embed model").
_ROLE_WORDS: dict[WorkerRole, str] = {
    WorkerRole.CHAT: "chat",
    WorkerRole.EMBED: "embedding",
    WorkerRole.RERANK: "reranker",
    WorkerRole.VISION: "vision",
}


def require_role_ref(ref: str, role: WorkerRole) -> str:
    """Reject an unconfigured role with a clean error instead of parsing ''."""
    if not ref:
        raise for_client(
            ProviderError(
                f"No {_ROLE_WORDS[role]} model is configured. "
                + remedy(
                    Step.PICK_MODEL,
                    "Pick one from the catalog or run 'lilbee model pull <model>'.",
                ),
                kind=ProviderErrorKind.NOT_FOUND,
            )
        )
    return ref


ChatMessage = dict[str, str]


@dataclass(frozen=True)
class ToolCall:
    """One tool/function call the model requested.

    ``arguments`` is the raw JSON-encoded argument object (OpenAI's shape), left
    as a string so the caller decides how to parse and validate it. ``id`` is the
    server-assigned call id, echoed back in the tool result message.
    """

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ChatToolResult:
    """A chat turn that may carry tool calls alongside (or instead of) text.

    ``tool_calls`` is empty for an ordinary text answer; ``content`` is empty when
    the model returned only tool calls. Both can be populated when a model emits
    commentary plus a call.
    """

    content: str
    tool_calls: list[ToolCall]


# Finish strings that engines other than the OpenAI wire send for "the output
# token limit was reached": Anthropic and Bedrock "max_tokens" (Gemini and
# Cohere send it in capitals), Anthropic "model_context_window_exceeded",
# Mistral "model_length".
_TOKEN_LIMIT_FINISH_STRINGS = frozenset(
    {"max_tokens", "model_context_window_exceeded", "model_length"}
)


class FinishReason(StrEnum):
    """Why a chat completion stopped, mirroring OpenAI's vocabulary."""

    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"
    UNKNOWN = "unknown"

    @classmethod
    def coerce(cls, raw: object) -> FinishReason:
        """Map a backend-supplied finish_reason to a member.

        Both the streaming and non-streaming paths read finish_reason from the
        backend. A non-string value (a model that omits it) is STOP. A string
        that names a token limit, in any case, is LENGTH. Any other string the
        enum does not list is UNKNOWN: chat dispatch reads it as an ordinary
        end-of-turn, and the vision OCR check treats the page as possibly cut.
        """
        if not isinstance(raw, str):
            return cls.STOP
        wire = raw.lower()
        if wire in _TOKEN_LIMIT_FINISH_STRINGS:
            return cls.LENGTH
        try:
            return cls(wire)
        except ValueError:
            return cls.UNKNOWN


@dataclass(frozen=True)
class TokenUsage:
    """Prompt / completion token counts for one chat call.

    Defaults to zero so a backend that reports no usage block still yields a
    well-formed result; the fleet populates these from llama-server's ``usage``.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    # Prompt tokens the engine served from cache, a subset of prompt_tokens.
    cached_prompt_tokens: int = 0
    # Completion tokens the engine spent on reasoning, a subset of completion_tokens.
    reasoning_tokens: int = 0


@dataclass(frozen=True)
class ChatResult:
    """Structured result from a chat call read to its end.

    ``tool_calls`` is empty for an ordinary text answer; ``text`` is empty when
    the model returned only tool calls. ``text`` holds the answer only: each
    reasoning block the model produced is one entry of ``reasoning``, in order.
    ``usage`` carries the backend's token counts (zero when unreported). The
    canonical chat dispatch reads these to build its OpenAI/Anthropic-shaped response.
    """

    text: str
    tool_calls: tuple[ToolCall, ...]
    finish_reason: FinishReason
    usage: TokenUsage = TokenUsage()
    reasoning: tuple[str, ...] = ()


NO_ANSWER_MESSAGE = "The model server stopped before it answered. Send your message again."


class NoAnswerError(ProviderError):
    """A model that lilbee asked twice and that gave no answer.

    *result* is the reply of a call read to its end, and None for a stream.
    """

    written_for_client = True

    def __init__(self, message: str, *, result: ChatResult | None = None) -> None:
        super().__init__(message, kind=ProviderErrorKind.BAD_REQUEST)
        self.result = result


def reply_of(call: Callable[[], ChatResult], *, internal: bool) -> ChatResult:
    """The reply of *call*; an *internal* call reads a missing answer as the reply sent."""
    try:
        return call()
    except NoAnswerError as exc:
        if not internal or exc.result is None:
            raise
        return exc.result


def ocr_page_text(result: ChatResult) -> str:
    """The text of a vision OCR reply; a cut or unverifiable reply is a failed page."""
    if result.finish_reason is FinishReason.LENGTH:
        raise for_client(ProviderError(VISION_PAGE_CUT_ERROR))
    if result.finish_reason is FinishReason.UNKNOWN:
        raise for_client(ProviderError(VISION_PAGE_UNKNOWN_FINISH_ERROR))
    return result.text


@dataclass(frozen=True)
class ToolCallDelta:
    """Partial tool-call delta in a streaming response, accumulated by ``index``.

    ``id`` and ``name`` arrive on the opener frame for a call; ``arguments_delta``
    accumulates across subsequent frames at the same ``index``.
    """

    index: int
    id: str | None
    name: str | None
    arguments_delta: str | None


@dataclass(frozen=True)
class ReasoningDelta:
    """One piece of the model's reasoning in a streaming chat call, apart from the answer text."""

    text: str


@dataclass(frozen=True)
class StreamFinish:
    """Terminal frame carrying why a streaming chat call stopped.

    Emitted once, near the end of the stream, so the dispatch can report the
    same finish_reason the non-streaming path already surfaces, notably
    ``length`` on a max_tokens truncation. Tool-call streams already infer
    TOOL_USE from their deltas, so a finish frame never downgrades that.
    """

    reason: FinishReason


ChatStreamItem = str | ReasoningDelta | ToolCallDelta | TokenUsage | StreamFinish
"""One frame yielded by a streaming chat call: answer text token, reasoning delta,
tool-call delta, the final token-usage summary, or the finish-reason terminator
(each of the last two emitted once, last, when the backend reports them)."""


class LLMProvider(Protocol):
    """Protocol for pluggable LLM backends."""

    def embed(self, texts: list[str]) -> list[Vector]:
        """Embed a batch of texts, return list of vectors."""
        ...

    def embed_count_key(self) -> Hashable | None:
        """Names what counts embed tokens now; None when a count must not be reused."""
        return None

    def count_tokens(self, text: str) -> int:
        """Exact token count of *text* under the embedding model's tokenizer.

        Raise ``NotImplementedError`` when the backend has no local tokenizer (cloud
        SDK backends); token-budgeted chunk sizing then falls back to a character
        estimate.
        """
        ...

    def count_chat_text_tokens(self, text: str, cancel: CancelSignal | None = None) -> int | None:
        """Tokens in *text* under the chat model's tokenizer, or None with no tokenize route.

        Retrieval budgets the prompt with this count. None and
        ``CountUnavailableError`` send it back to the character rule.
        """
        return None

    def count_chat_prompt_tokens(
        self,
        messages: list[ChatMessage],
        *,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> int:
        """Tokens the chat model prefills for the prompt :meth:`chat` would send.

        Takes the same arguments as :meth:`chat`. The model's chat template is
        applied first, so role markers and the tool-call preamble are counted.
        Assumes no warm state: a backend whose chat model is cold loads it, and
        the first call against a fresh replica may issue the same one-token
        template probe :meth:`chat` issues, so this can block for a cold start.
        Raise ``NotImplementedError`` when the backend cannot render or
        tokenize, and ``CountUnavailableError`` when it gave no count. In both
        cases the caller estimates instead with :meth:`estimate_chat_tokens`.
        """
        ...

    def estimate_chat_tokens(self, text: str, *, model: str | None = None) -> int:
        """Tokens *text* takes for the chat model *model*, never fewer than the real count.

        Called when :meth:`count_chat_prompt_tokens` raised ``NotImplementedError`` or
        ``CountUnavailableError``, for the request text without the chat template.
        *model* defaults to the configured chat model. A backend that has no tokenizer of
        the model's own, or whose tokenizer reports a load or count error, answers with
        the default, the UTF-8 byte count. Any other exception from the tokenizer is
        raised. A backend's first call for a model may load that model's tokenizer, so it
        can block.
        """
        return byte_token_estimate(text)

    @overload
    def chat(
        self,
        messages: list[ChatMessage],
        *,
        stream: Literal[False] = False,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ChatResult: ...

    @overload
    def chat(
        self,
        messages: list[ChatMessage],
        *,
        stream: Literal[True],
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ClosableIterator[ChatStreamItem]: ...

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        stream: bool = False,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ChatResult | ClosableIterator[ChatStreamItem]:
        """Chat completion.

        Non-streaming returns a :class:`ChatResult` (assistant text, any
        tool-call frames, and a finish reason). Streaming returns a
        :class:`ClosableIterator` of :data:`ChatStreamItem` (text tokens
        interleaved with :class:`ReasoningDelta` and :class:`ToolCallDelta` frames;
        reasoning arrives before the answer text it precedes, and the usage frame,
        with its ``reasoning_tokens``, arrives last). ``tools`` is the
        OpenAI function-tool list; ``tool_choice`` is ``"auto"`` / ``"none"`` /
        ``"required"`` or a ``{"type": "function", ...}`` selector. A model
        that lacks tool support returns an empty ``tool_calls`` / yields no
        tool deltas rather than erroring. ``internal`` is True for a call that
        lilbee makes for itself; a local server then sends no default sampling
        value of its own choosing. A set ``cancel`` ends this call alone, also a
        wait or a read in progress, and the call or its iterator raises
        ``TaskCancelledError``.
        """
        ...

    def supports_tools(self, model_ref: str) -> bool:
        """Return True iff the backend can route tool calls for *model_ref*.

        Default False so backends without a tool path are never offered tools;
        tool-capable backends override this with a real probe.
        """
        return False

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
        """Non-streaming chat that may return tool calls.

        ``tools`` is the OpenAI function-tool list; ``tool_choice`` is ``"auto"``
        / ``"none"`` / ``"required"`` or a specific ``{"type": "function", ...}``
        selector. Backends without tool support raise :class:`ProviderError`.
        """
        raise for_client(ProviderError("This backend does not support tool calling."))

    def vision_ocr(
        self,
        png_bytes: bytes,
        model: str,
        prompt: str = "",
        *,
        timeout: float | None = None,
        cancel: CancelSignal | None = None,
    ) -> str:
        """OCR one page image; ``timeout`` seconds, ``None``/``0`` = no cap.

        A set *cancel* raises ``TaskCancelledError`` instead of starting the page.
        """
        ...

    def vision_slot_capacity(self) -> int | None:
        """Fitted concurrent-OCR slots if the vision fleet is running, else None."""
        ...

    def list_models(self, *, server: LocalServerSpec | None = None) -> list[str]:
        """List available model identifiers, or with *server* the names it lists."""
        ...

    def list_chat_models(self, provider: str) -> list[str]:
        """List frontier chat models the provider is aware of for *provider*.

        Returns the unfiltered upstream catalog (whatever the SDK
        exposes for API providers; an empty list for local backends
        like the llama-server fleet that have no notion of external
        catalogs).
        """
        ...

    def pull_model(self, model: str, *, on_progress: Callable[..., Any] | None = None) -> None:
        """Download a model. Raises NotImplementedError if not supported."""
        ...

    def show_model(self, model: str) -> dict[str, Any] | None:
        """Return model metadata, or None if backend doesn't expose it."""
        ...

    def get_capabilities(self, model: str) -> list[str]:
        """Return capability tags (e.g. ``["completion", "vision"]``) for *model*.

        Returns an empty list when the backend does not support capability
        reporting or the model is not found.
        """
        ...

    def rerank(self, query: str, candidates: list[str]) -> list[float]:
        """Score *candidates* for their relevance to *query*, one float per candidate.

        The backend resolves the reranker model from ``cfg.reranker_model``.
        Callers MUST check ``cfg.reranker_model`` is non-empty before
        calling; use :meth:`supports_rerank` for UI-render decisions.

        Returns: list of floats in input order, higher = more relevant.
        Empty ``candidates`` returns ``[]``.
        Raises :class:`ProviderError` when the backend does not support
        reranking, ``cfg.reranker_model`` is empty, or the model scored no
        candidate. A backend must raise rather than return uniform scores,
        which would silently preserve the caller's input order.
        """
        ...

    def supports_rerank(self) -> bool:
        """Capability probe: can this backend rerank *if* a model is configured?

        Pure capability check, NOT "a reranker is currently active". An
        empty ``cfg.reranker_model`` returns ``True`` so the settings UI
        keeps the picker visible; callers that need to know whether
        reranking is actually configured must check ``bool(cfg.reranker_model)``
        separately. ``rerank()`` is the gated path that requires a
        non-empty value.
        """
        return False

    def shutdown(self) -> None:
        """Release resources (e.g. background threads). No-op if nothing to clean up."""
        ...

    def stop_waiting(self) -> None:
        """Answer the callers that wait on this provider's work now. No-op default."""
        return

    def warm_up_pool(self) -> None:
        """Eagerly start the configured role servers so the first call lands warm.

        Default no-op so providers without managed servers (SDK / routing
        wrappers) can be passed to ``Services`` unchanged. Implemented by
        :class:`FleetProvider` to spawn the chat / embed / rerank / vision
        servers whose model is configured.
        """
        return

    def reload_role(self, role: WorkerRole, *, wait: bool = False) -> None:
        """Drop and respawn just *role*'s model so it picks up changed cfg.

        Default no-op for providers without per-role model servers. The fleet
        respawns only that role's server; other roles and their in-flight work
        are left untouched. ``wait=True`` blocks until the respawn finishes (for a
        caller already off the event loop); the default returns immediately.
        """
        return

    def reload_notice(self) -> str | None:
        """What is true of the engines while a reload runs or after one failed; None here."""
        return None

    def chat_write_refusal(self) -> str | None:
        """Why the chat model of the config is not the one served; None here.

        The fleet answers after a running chat model switch ends, so a settings
        write calls it with no settings lock held.
        """
        return None

    def replan_fleet(self, *, wait: bool = False) -> None:
        """Re-plan the fleet from current cfg, restarting only moved roles.

        Default no-op for providers without GPU-placed servers. The fleet diffs
        the fresh plan against the running fleet and respawns only the roles
        whose launch changed, so an untouched role's loaded model stays
        resident. ``wait=True`` blocks until the restarted proxies are healthy.
        """
        return

    def role_ready(self, role: WorkerRole) -> bool:
        """Whether *role* has a healthy server now, without starting one.

        Default ``True``: providers without managed servers (SDK / routing
        wrappers) are always reachable. The fleet returns ``False`` while a role
        is still cold-starting so surfaces can show a warming state.
        """
        del role
        return True

    def role_state(self, role: WorkerRole) -> RoleState:
        """Where *role* stands now, without starting one. It may wait on a server."""
        return RoleState.RUNNING if self.role_ready(role) else RoleState.NOT_STARTED

    def max_concurrent_chats(self) -> int:
        """Upper bound on simultaneous chat generations this provider can serve.

        Default ``1``: a single in-process model cannot take concurrent generate
        calls, so chat is serialized. A server-backed provider that batches (the
        fleet) overrides this with its slot capacity, so the chat admission gate
        lets that many run at once instead of one at a time.
        """
        return 1

    def served_chat_ctx(self) -> int | None:
        """Per-slot context the active chat server runs with, or None if unknown.

        A client trims its conversation to this so a long agentic session fits
        the model's actual window instead of overflowing. Default ``None``:
        providers without a managed context (SDK wrappers) advertise nothing.
        """
        return None

    def served_chat_ctx_steps(self) -> tuple[CtxStep, ...]:
        """The steps that lowered the chat window below the settings; empty when none did."""
        return ()

    def served_chat_slots(self) -> int | None:
        """Batching slots the active chat server runs with, or None if unknown.

        Unlike :meth:`max_concurrent_chats` (an admission bound that must always
        yield a number), this reports the granted shape and stays ``None`` until
        a managed engine is up, so status surfaces can tell "one slot" apart
        from "no engine yet".
        """
        return None

    def embed_token_cap(self, *, known_only: bool = False) -> int | None:
        """Tokens the embedder truncates one input to, or None when it has no fixed cap.

        The chunker bounds its budget to this so no chunk loses text at embedding
        time. Default ``None``: a remote embedder advertises no window, and the
        embedder cuts its inputs to ``max_embed_chars`` instead. A provider that
        returns a cap bounds every input by that token count itself and reports
        each cut input through ``providers.truncation.note_cut_to_limit``. With
        *known_only* the provider sends no request and reports only a cap it knows.
        """
        return None

    def embed_train_window(self) -> int | None:
        """Tokens the embedding model reads per input by its own files, or None when unknown.

        Read from the model's metadata, so every process gets one answer with no engine
        running. Default ``None``: a remote embedder has no model files here.
        """
        return None

    def health_warnings(self) -> list[HealthWarning]:
        """Serving degradations a client should know about. Default: none."""
        return []

    def held_by_role(self) -> dict[WorkerRole, HeldMemory | None]:
        """What the OS says each running local engine role holds on the GPUs.

        A role with no engine has no entry; a role whose engine gave no reading maps to
        ``None``. Default: no entries, since a remote provider runs no local engine.
        """
        return {}

    def low_memory(self) -> dict[WorkerRole, LowFreeMemory]:
        """Each local role started past the memory free at that time. Default: none."""
        return {}

    def chat_prefill_progress(self) -> tuple[int, int] | None:
        """``(processed, total)`` prompt tokens of a chat prefill in flight, or None.

        A large model's first agent turn can spend minutes in prompt processing
        with no tokens streamed; status surfaces poll this to show the work.
        Default ``None``: providers without a managed engine report nothing.
        """
        return None

    def warm_pending(self) -> bool:
        """Whether a warm has been requested and has not finished.

        True from the moment ``warm_up_pool`` accepts a warm until its background
        work ends, so a surface can hold before the first phase is stamped. Default
        ``False``: providers without managed servers never warm.
        """
        return False

    def warm_progress(self) -> WarmProgress | None:
        """Snapshot of the chat model's cold-load progress, or None when idle.

        A launcher streams this to render a real progress bar while a large chat
        model loads. Default ``None``: providers without a managed load (SDK /
        routing wrappers) expose nothing, so a launcher falls back to a plain
        spinner. The fleet returns live read / engine-load state.
        """
        return None

    def add_spawn_listener(
        self,
        *,
        on_spawning: Callable[[WorkerRole], None] | None = None,
        on_spawned: Callable[[WorkerRole], None] | None = None,
    ) -> None:
        """Subscribe to server (re)spawn lifecycle events. No-op default.

        The fleet calls ``on_spawning`` before it loads a role's model and
        ``on_spawned`` when that load ends, so the TUI can show the load. Neither
        says where the role stands. Providers without managed servers ignore it.
        """
        return

    def add_low_memory_listener(
        self, listener: Callable[[WorkerRole, LowFreeMemory], None]
    ) -> None:
        """Hear of each start past the free memory, before its server loads. No-op default."""
        return
