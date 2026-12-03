"""Protocol and value types for SDK-backed LLM backends.

A backend hides one third-party SDK. The ``SdkLLMProvider`` speaks to
backends exclusively through the ``LlmSdkBackend`` Protocol and the
value types defined here, so SDK response objects never leak outside
the adapter.

This module is intentionally dependency-free (no SDK imports, no
lilbee provider imports beyond the shared base types).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

# Display name for the active backend the SDK is talking to. The
# adapter's own identity is exposed separately via provider_name.
from lilbee.providers.backend_names import BackendName
from lilbee.providers.base import ClosableIterator, TokenUsage
from lilbee.providers.local_servers import LocalServerSpec, detect_local_server
from lilbee.providers.roles import WorkerRole
from lilbee.providers.server_registry import RerankWire

if TYPE_CHECKING:
    # circular: sdk_backend -> model_ref -> types -> sdk_backend (annotation-only)
    from lilbee.providers.model_ref import ProviderModelRef

# Single source of truth for per-provider API key configuration.
# Maps (provider_name, config_field, env_var, display_label). Backend-agnostic:
# lilbee reads the env var, else the cfg field, and passes the key explicitly. Tuple order
# is the canonical display order downstream consumers (TUI grouping, catalog
# sections) honor when surfacing providers.
PROVIDER_KEYS: tuple[tuple[str, str, str, str], ...] = (
    ("openrouter", "openrouter_api_key", "OPENROUTER_API_KEY", "OpenRouter"),
    ("gemini", "gemini_api_key", "GEMINI_API_KEY", "Gemini"),
    ("anthropic", "anthropic_api_key", "ANTHROPIC_API_KEY", "Anthropic"),
    ("openai", "openai_api_key", "OPENAI_API_KEY", "OpenAI"),
    ("mistral", "mistral_api_key", "MISTRAL_API_KEY", "Mistral"),
    ("deepseek", "deepseek_api_key", "DEEPSEEK_API_KEY", "DeepSeek"),
)

# Provider name -> cfg attribute holding that provider's API key.
PROVIDER_API_KEY_FIELD: dict[str, str] = {prov: field for prov, field, *_ in PROVIDER_KEYS}


# Provider name -> the provider's env var, which wins over the cfg field when set.
PROVIDER_API_KEY_ENV: dict[str, str] = {prov: env for prov, _field, env, *_ in PROVIDER_KEYS}


def get_provider_api_key(provider: str) -> str | None:
    """Return the configured API key for *provider*, or ``None`` if unknown / unset.

    *provider* is the lowercase routing key from a parsed model ref (e.g.
    ``"openai"``). Returns ``None`` for unknown providers AND for known
    providers whose key is unconfigured; callers can distinguish via
    :data:`PROVIDER_API_KEY_FIELD`. Reads only the lilbee config field; the
    SDK's own env var is honored by :mod:`lilbee.providers.key_check`.
    """
    from lilbee.core.config import active_config

    field = PROVIDER_API_KEY_FIELD.get(provider.lower())
    if field is None:
        return None
    value = getattr(active_config(), field)
    return value or None


# Hosted API providers identified by URL substring. Local OpenAI-compatible
# servers (Ollama, LM Studio) are matched ahead of this table via the
# local-servers registry, so they are not listed here.
_REMOTE_API_URL_PATTERNS: tuple[tuple[str, BackendName], ...] = (
    ("openrouter", BackendName.OPENROUTER),
    ("openai", BackendName.OPENAI),
    ("anthropic", BackendName.ANTHROPIC),
    ("googleapis", BackendName.GEMINI),
    ("gemini", BackendName.GEMINI),
    ("mistral", BackendName.MISTRAL),
    ("deepseek", BackendName.DEEPSEEK),
)


def detect_backend_name(base_url: str) -> BackendName:
    """Return the display name of the backend behind ``base_url``.

    Adapter-agnostic; any SDK implementation can delegate to this helper.
    Checks the local-server registry (Ollama, LM Studio) first, then the
    hosted-API URL patterns, and falls back to ``BackendName.REMOTE``.
    """
    local = detect_local_server(base_url)
    if local is not None:
        return local.display_name
    url_lower = base_url.lower()
    for pattern, name in _REMOTE_API_URL_PATTERNS:
        if pattern in url_lower:
            return name
    return BackendName.REMOTE


@dataclass(frozen=True)
class SdkToolCall:
    """One tool call extracted from a non-streaming SDK chat response."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class SdkToolCallDelta:
    """One streaming tool-call delta from an SDK chat chunk.

    ``id`` and ``name`` arrive on the opener; ``arguments_delta`` accumulates
    across subsequent chunks at the same ``index``. Mirrors the per-frame
    shape that the dispatch's stream translator already understands.
    """

    index: int
    id: str | None = None
    name: str | None = None
    arguments_delta: str | None = None


@dataclass(frozen=True)
class CompletionResult:
    """Single-shot chat completion result returned by a backend."""

    content: str
    finish_reason: str | None = None
    model: str | None = None
    tool_calls: tuple[SdkToolCall, ...] = ()
    usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass(frozen=True)
class StreamChunk:
    """One delta yielded during a streaming chat completion."""

    content: str
    finish_reason: str | None = None
    tool_call_deltas: tuple[SdkToolCallDelta, ...] = ()
    usage: TokenUsage | None = None


@dataclass(frozen=True)
class EmbeddingResult:
    """Embedding vectors returned by a backend for a batch of inputs."""

    vectors: list[list[float]]
    model: str | None = None


@dataclass(frozen=True)
class CompletionRequest:
    """Backend-agnostic request for a single completion call.

    ``ref`` carries the parsed model reference; the adapter converts it
    to the wire format its SDK expects. ``messages`` is the raw lilbee
    message list (may contain ``images`` bytes); the adapter formats it
    for its SDK. ``api_base`` is populated for local/Ollama deployments
    and omitted for API-hosted models. ``role`` is the role the call serves:
    the adapter names it in an error and re-inlines server-extracted reasoning
    as ``<think>`` text for the chat role only.
    """

    ref: ProviderModelRef
    messages: list[dict[str, Any]]
    options: dict[str, Any] = field(default_factory=dict)
    api_base: str | None = None
    api_key: str | None = None
    role: WorkerRole = WorkerRole.CHAT


@dataclass(frozen=True)
class EmbeddingRequest:
    """Backend-agnostic request for an embedding call."""

    ref: ProviderModelRef
    inputs: list[str]
    api_base: str | None = None
    api_key: str | None = None


@dataclass(frozen=True)
class RerankRequest:
    """Backend-agnostic rerank request."""

    ref: ProviderModelRef
    query: str
    candidates: list[str]
    api_base: str | None = None
    api_key: str | None = None
    rerank_wire: RerankWire = RerankWire.V1


@dataclass(frozen=True)
class RerankResult:
    """Rerank scores returned by a backend, one per candidate in input order."""

    scores: list[float]
    model: str | None = None


class LlmSdkBackend(Protocol):
    """Protocol every LLM SDK adapter must satisfy.

    The provider calls these methods through the Protocol only; SDK
    response objects never cross the seam. Methods with a natural
    "not supported" signal are documented below.

    Lifecycle: ``available()`` is the cheap install check called before
    any other method; ``configure_logging`` runs once at first use.
    ``complete`` / ``complete_stream`` / ``embed`` are the hot-path
    operations. ``list_models`` / ``list_chat_models`` / ``pull_model``
    / ``show_model`` are catalog helpers and may raise
    ``NotImplementedError`` or return empty values when unsupported.

    Error contract: implementations must raise only ``ProviderError`` or
    ``NotImplementedError`` from any method. ``SdkLLMProvider`` wraps any
    other exception at the seam; adapters should translate SDK-specific
    errors (httpx errors, third-party SDK exceptions) into
    ``ProviderError`` so the provider can pass them through.
    """

    @property
    def provider_name(self) -> str:
        """Stable identifier used when wrapping errors in ``ProviderError``."""
        ...

    def active_backend_name(self, base_url: str) -> str:
        """Return the display name of the backend the adapter is talking to.

        ``"Ollama"`` for an Ollama URL, ``"OpenAI"`` for an OpenAI URL,
        etc.; unknown URLs fall back to ``"Remote"``. The adapter's own
        identity is exposed separately through ``provider_name``.
        """
        ...

    def available(self) -> bool:
        """Return True when the underlying SDK is importable."""
        ...

    def configure_logging(self, *, suppress_debug: bool) -> None:
        """Apply backend-level logging toggles (best-effort no-op if unsupported)."""
        ...

    def complete(self, request: CompletionRequest) -> CompletionResult:
        """Run a single-shot chat completion."""
        ...

    def complete_stream(self, request: CompletionRequest) -> ClosableIterator[StreamChunk]:
        """Run a streaming chat completion, yielding content chunks."""
        ...

    def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        """Embed a batch of inputs, returning one vector per input."""
        ...

    def rerank(self, request: RerankRequest) -> RerankResult:
        """Score *candidates* against *query*, returning one float per candidate.

        Raise ``NotImplementedError`` if the backend has no rerank API.
        An empty ``request.candidates`` returns ``RerankResult([])``
        without an SDK call.
        """
        ...

    def list_models(self, *, spec: LocalServerSpec, base_url: str, api_key: str) -> list[str]:
        """List model identifiers served by the local server *spec* at *base_url*.

        The server kind comes from *spec*, never from the address. A server
        that needs no key (Ollama) gets none. Return [] if unsupported.
        """
        ...

    def list_chat_models(self, provider: str) -> list[str]:
        """List chat-mode models from the SDK's catalog for *provider*.

        Returns the unfiltered upstream catalog. Backends without a
        notion of frontier providers return ``[]``.

        Unlike ``list_models``, this is a static pricing/capability table,
        not a runtime HTTP probe.
        """
        ...

    def pull_model(
        self,
        model: str,
        *,
        base_url: str,
        on_progress: Callable[..., Any] | None = None,
    ) -> None:
        """Pull a model. Raise NotImplementedError if unsupported."""
        ...

    def show_model(self, model: str, *, base_url: str) -> dict[str, Any] | None:
        """Return model metadata dict or None if unsupported / not found."""
        ...

    def supports_tools(self, model_ref: str) -> bool:
        """Return True iff the backend can route tool calls for *model_ref*."""
        ...

    def count_chat_tokens(self, ref: ProviderModelRef, text: str) -> int:
        """Tokens *text* encodes to under the chat model *ref*'s own tokenizer.

        Raise ``NotImplementedError`` when the SDK has no tokenizer of the model's
        own, because a count under another model's tokenizer can read low. Raise
        ``ProviderError`` when the tokenizer cannot load or count. The first call
        for a model may download its tokenizer, so it can block; after a failed
        load, the backend raises ``ProviderError`` for that model without a new try.
        """
        ...
