"""Engine-neutral parameter helpers: model-path resolution, context and GPU-layer
sizing, and chat-option translation.

These derive launch/generation parameters from cfg + a model's GGUF metadata
without loading the model, so both the local llama-server engine and any other
provider compute them identically. No native binding.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lilbee.catalog.content import drafter_refusal
from lilbee.core.client_text import for_client
from lilbee.core.remedy import Step, remedy

if TYPE_CHECKING:
    from lilbee.modelhub.registry import ModelRegistry
    from lilbee.providers.fleet.engines import EngineAdapter
from lilbee.core.config import DEFAULT_NUM_CTX, Config, active_config
from lilbee.core.config.enums import KV_CACHE_TYPE_BYTES, KvCacheType
from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.core.tokens import estimate_tokens
from lilbee.providers.base import (
    CONTEXT_WINDOW_MARGIN_TOKENS,
    GENERATION_RESERVE_TOKENS,
    ProviderError,
    ProviderErrorKind,
    normalize_generation_options,
)
from lilbee.providers.gguf_meta import read_gguf_metadata, train_ctx_from_meta
from lilbee.providers.model_cache import (
    compute_dynamic_ctx,
    get_available_memory,
    kv_bytes_per_token,
)
from lilbee.providers.model_ref import is_loose_model_file
from lilbee.retrieval.embedding_profiles import resolve_embedding_profile

log = logging.getLogger(__name__)

EMBED_FALLBACK_CTX = 2048
"""Context used for embed/rerank when a GGUF reports junk (e.g. context_length=0)."""

_SMALLEST_CHUNK_SIZE: int = 64
"""The smallest ``chunk_size`` the config accepts."""

# Sized above chunk_size so BOS re-added on re-tokenization doesn't overflow a full-chunk input.
_EMBED_CTX_MARGIN = 8


INPUT_HEADROOM_TOKENS = 128
"""Tokens an embed or rerank input carries beyond its chunk: a rerank query, or the title,
the situating sentence and the prefix of an embed input."""


def resolve_embed_ctx(meta: dict[str, str] | None, model_path: Path) -> int:
    """Embed/rerank context: a full chunk plus its headroom, capped by trained context.

    Every chunker cuts its chunks to ``chunk_size`` tokens of the embedder's own tokenizer,
    so that count, not a character count, bounds the input. A trained context below it
    caps the window: the title then gets only the room the window leaves after a full chunk,
    and ingest refuses a window smaller than one chunk (see :func:`embed_window_warning`)."""
    train_ctx = train_ctx_from_meta(meta, fallback=EMBED_FALLBACK_CTX, model_path=model_path)
    return min(train_ctx, active_config().chunk_size + INPUT_HEADROOM_TOKENS + _EMBED_CTX_MARGIN)


def embed_token_cap(ctx: int) -> int:
    """Tokens an embed server truncates one input to, given its per-slot context."""
    return max(1, ctx - _EMBED_CTX_MARGIN)


def embed_input_reserve(config: Config) -> int:
    """Tokens every embed input carries beside its chunk: the document prefix and the newline.

    Counted at one token a character, which no tokenizer exceeds on the ASCII prefixes, so
    the count needs no engine and the health route and ingest reach the same answer.
    """
    return len(resolve_embedding_profile(config.embedding_model).doc_prefix) + 1


def chunk_size_for(window: int | None, config: Config) -> int:
    """The chunk size in force for an embedding model that reads *window* tokens per input.

    The configured size, unless the user did not set one and it does not fit *window*.
    """
    size = config.chunk_size
    if window is None or chunk_size_is_set(config):
        return size
    if embed_token_cap(window) >= size + embed_input_reserve(config):
        return size
    return max(_SMALLEST_CHUNK_SIZE, window - INPUT_HEADROOM_TOKENS)


def chunk_size_is_set(config: Config) -> bool:
    """Whether the environment, config.toml, a profile or a caller sets chunk_size."""
    return "chunk_size" in config.model_fields_set


def embed_window_warning(cap: int, chunk_size: int) -> HealthWarning | None:
    """The warning that a chunk and :func:`embed_input_reserve` do not fit *cap*, else None.

    Ingest refuses on the same warning, so the health route shows it whenever ingest refuses.
    The remedy names the chunk size that leaves the full headroom.
    """
    if cap >= chunk_size + embed_input_reserve(active_config()):
        return None
    return HealthWarning(
        code=WarningCode.EMBED_WINDOW_BELOW_CHUNK,
        message=(
            f"The embedding model accepts {cap} tokens per input; "
            f"chunk_size {chunk_size} does not fit."
        ),
        remedy=f"Set chunk_size to {max(1, cap - INPUT_HEADROOM_TOKENS)} or lower.",
    )


_LLM_RERANK_HEADROOM = 512
"""Tokens reserved above chunk_size for an LLM reranker's query, prompt, and 1-token answer."""


def resolve_llm_rerank_ctx(meta: dict[str, str] | None, model_path: Path) -> int:
    """LLM-reranker context: a query+candidate pair, capped by the model's trained context."""
    train_ctx = train_ctx_from_meta(meta, fallback=EMBED_FALLBACK_CTX, model_path=model_path)
    return min(train_ctx, active_config().chunk_size + _LLM_RERANK_HEADROOM)


_VISION_FALLBACK_N_CTX = 4096
"""Context for a vision load when the GGUF reports no usable context_length."""

_VISION_PAGE_CTX_CAP = 32768
"""Per-page ceiling on a vision OCR server's context: covers a single high-res page's
image tokens plus prompt, while keeping a long-context VLM placeable beside a chat giant."""

N_GPU_LAYERS_AUTO = -1
"""llama.cpp's "fit as many layers as the device holds" value for n_gpu_layers.

The engine measures free VRAM at load and picks the count itself, spilling the
rest to system memory. That is a better answer than any number lilbee can
compute ahead of time, because it is taken on the real device after every other
tenant, so the planner passes this rather than a layer count of its own.
"""
# llama.cpp's "offload nothing"; the user's CPU-only opt-out rather than a budget.
_N_GPU_LAYERS_NONE = 0


def chat_options_to_kwargs(options: dict[str, Any] | None) -> dict[str, Any]:
    """Translate user-facing chat options into generation kwargs.

    The output keys (``temperature``/``top_p``/``top_k``/``seed``/``max_tokens``/
    ``repeat_penalty``) are accepted by llama-server's OpenAI body. ``top_k`` is
    kept (local llama.cpp honors it), unlike the SDK/API translator which drops it.
    ``think`` becomes ``chat_template_kwargs.enable_thinking``, which thinking
    templates honor and others ignore.
    """
    kwargs = normalize_generation_options(options)
    think = kwargs.pop("think", None)
    if think is not None:
        kwargs["chat_template_kwargs"] = {"enable_thinking": think}
    return kwargs


def resolve_model_path(model: str, registry: ModelRegistry | None = None) -> Path:
    """Resolve a model name to a .gguf file path.

    Resolution order: (1) registry (canonical source for installed models),
    (2) an absolute path to an existing file. Pass *registry* to resolve without
    reaching for ``get_services()`` (callers running inside its construction).
    """
    if not model:
        raise for_client(
            ProviderError(
                "No model is configured for this role. "
                + remedy(
                    Step.PICK_MODEL,
                    "Pick one from the catalog or run 'lilbee model pull <model>'.",
                ),
                kind=ProviderErrorKind.NOT_FOUND,
            )
        )
    if registry is None:
        # call-time import: keeps the app-layer container off this module's import graph
        from lilbee.app.services import get_services

        registry = get_services().registry
    try:
        path = registry.resolve(model)
    except (KeyError, ValueError):
        pass
    else:
        manifest = registry.get_manifest(model)
        if manifest is not None and manifest.task is None:
            raise for_client(
                ProviderError(drafter_refusal(manifest.ref), kind=ProviderErrorKind.NOT_FOUND)
            )
        return path

    if is_loose_model_file(model):
        return Path(model)
    if Path(model).is_absolute():
        raise for_client(
            ProviderError(
                f"Model file not found: {model}",
                kind=ProviderErrorKind.NOT_FOUND,
            ),
            "Model file not found. Check the server logs for details.",
        )

    raise for_client(
        ProviderError(
            f"Model '{model}' is not installed. "
            + remedy(Step.DOWNLOAD_IT, f"Run 'lilbee model pull {model}' to download it."),
            kind=ProviderErrorKind.NOT_FOUND,
        )
    )


def chat_kv_elem_bytes(engine: EngineAdapter) -> float:
    """Per-element byte cost of the K and V cache a chat launch allocates.

    Reads the flag the launch passes for both K and V
    (:func:`lilbee.providers.fleet.planning.chat_cache_type_flag`), so the
    granted window stays in step with the cache the engine allocates.
    """
    # call-time import: planning imports this module at load
    from lilbee.providers.fleet.planning import chat_cache_type_flag

    flag = chat_cache_type_flag(engine)
    return KV_CACHE_TYPE_BYTES[KvCacheType(flag) if flag else KvCacheType.F16]


def chat_ctx_ceiling(meta: dict[str, str] | None, model_path: Path) -> int:
    """Hard upper bound on a chat per-slot n_ctx: trained context, capped by ``cfg.num_ctx_max``."""
    training_ctx = train_ctx_from_meta(meta, fallback=DEFAULT_NUM_CTX, model_path=model_path)
    ceiling = active_config().num_ctx_max
    if ceiling is not None:
        return min(training_ctx, ceiling)
    return training_ctx


def chat_ctx_bound(meta: dict[str, str] | None, model_path: Path) -> int:
    """The unpinned chat context of a launch: the trained window and cap, within the target."""
    return min(chat_ctx_ceiling(meta, model_path), active_config().chat_n_ctx_target)


def resolve_chat_ctx(
    model_path: Path,
    meta: dict[str, str] | None,
    *,
    engine: EngineAdapter,
    available_bytes: int | None = None,
) -> int:
    """Pick a single-GPU chat n_ctx aiming for ``cfg.chat_n_ctx_target``, clamped to model + host.

    A gguf-parser fit answers first
    (:func:`lilbee.providers.fleet.planning.fit_chat_ctx`), because it prices the
    cache each layer of this architecture holds. Header math takes over when the
    estimator cannot answer; it charges every layer as dense attention over the
    whole window, which under-grants linear-attention, sliding-window and MLA
    models. Either way the window stops at the smallest of the trained context,
    ``cfg.num_ctx_max`` and the target. A fixed reserve takes that bound at once,
    because its figure does not follow the window.

    A multi-GPU tensor-split chat is sized separately by the fleet against its
    per-card budget (see :func:`lilbee.providers.fleet.ctx.fit_split_ctx`).
    ``available_bytes`` overrides the live host-memory read, and every caller
    that is sizing a real launch passes it: the fleet and the surfaces that
    mirror it hand over
    :func:`lilbee.providers.fleet.planning.plan_sizing_budget`, which reports the
    memory of the GPU that will run the model and holds a clean-box snapshot so
    a reload sizes ctx like the boot did.
    """
    # call-time import: planning imports this module at load
    from lilbee.providers.fleet.memory_types import MemoryKind
    from lilbee.providers.fleet.planning import fit_chat_ctx

    training_ctx = train_ctx_from_meta(meta, fallback=DEFAULT_NUM_CTX, model_path=model_path)
    ceiling = chat_ctx_ceiling(meta, model_path)
    upper = chat_ctx_bound(meta, model_path)
    if engine.memory_kind is MemoryKind.FIXED_RESERVE:
        return upper
    if available_bytes is None:
        available_bytes = get_available_memory(active_config().gpu_memory_fraction)

    try:
        return fit_chat_ctx(
            model_path, meta, available_bytes=available_bytes, ctx_ceiling=upper, engine=engine
        )
    except (ProviderError, OSError, ValueError):
        log.debug("gguf-parser ctx fit failed for %s, using header math", model_path, exc_info=True)
    return _header_math_chat_ctx(
        model_path,
        meta,
        engine=engine,
        available_bytes=available_bytes,
        training_ctx=training_ctx,
        ceiling=ceiling,
    )


def _header_math_chat_ctx(
    model_path: Path,
    meta: dict[str, str] | None,
    *,
    engine: EngineAdapter,
    available_bytes: int,
    training_ctx: int,
    ceiling: int,
) -> int:
    """Window from GGUF header arithmetic: weights plus a dense-attention cache."""
    try:
        model_bytes = model_path.stat().st_size
        elem_bytes = chat_kv_elem_bytes(engine)
        kv_per_tok = kv_bytes_per_token(meta, elem_bytes, elem_bytes)
        return compute_dynamic_ctx(
            model_bytes=model_bytes,
            available_bytes=available_bytes,
            training_ctx=training_ctx,
            kv_bytes_per_tok=kv_per_tok,
            ceiling=ceiling,
            target=active_config().chat_n_ctx_target,
        )
    except (OSError, ValueError):
        log.debug("dynamic ctx sizing failed for %s, using static cap", model_path, exc_info=True)
        return chat_ctx_bound(meta, model_path)


# Tokens the minimum grounded prompt allows for the question plus the context
# template's framing, beyond the system prompt and one retrieved source.
_GROUNDED_QUESTION_TOKENS = 128


def min_usable_chat_ctx() -> int:
    """Smallest chat window that serves one grounded answer: the system prompt,
    one retrieved source, the question, and the generation reserve plus margin."""
    return (
        estimate_tokens(active_config().rag_system_prompt)
        + active_config().chunk_size
        + _GROUNDED_QUESTION_TOKENS
        + GENERATION_RESERVE_TOKENS
        + CONTEXT_WINDOW_MARGIN_TOKENS
    )


def resolve_n_gpu_layers(*, embedding: bool) -> int:
    """Resolve ``cfg.n_gpu_layers`` (None=all) to llama.cpp's offload integer.

    Zero is honoured for every role. It is not a layer budget but the way a user
    says "run this on the CPU", and the search roles used to take the
    full-offload sentinel before the setting was read, so embed, rerank and
    vision kept loading onto the GPU that had just been excluded.

    Any other value is a chat-shaped budget and says nothing useful about a small
    embedding model, which still offloads fully.
    """
    layers = active_config().n_gpu_layers
    if layers == _N_GPU_LAYERS_NONE:
        return _N_GPU_LAYERS_NONE
    if embedding or layers is None:
        return N_GPU_LAYERS_AUTO
    return layers


def resolve_vision_ctx(model_path: Path) -> int:
    """Pick n_ctx for a vision OCR load: the model's training context, capped per page.

    Uses the model's ``<arch>.context_length`` (not the chat-tuned ``cfg.num_ctx``: a
    vision pass packs image-token embeddings plus the prompt, and a small chat ctx
    truncates OCR output) but caps it at ``_VISION_PAGE_CTX_CAP``. OCR processes one page
    per request, so a single page never exceeds the cap, yet a long-context VLM's full
    context would otherwise estimate too large to place alongside a chat giant.
    """
    try:
        meta = read_gguf_metadata(model_path)
    except Exception:
        log.debug("read_gguf_metadata failed for vision %s", model_path, exc_info=True)
        meta = None
    train_ctx = train_ctx_from_meta(meta, fallback=_VISION_FALLBACK_N_CTX, model_path=model_path)
    return min(train_ctx, _VISION_PAGE_CTX_CAP)
