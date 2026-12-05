"""Config-field key sets shared by the settings boundary and the engine."""

from __future__ import annotations

# API-key cfg field names: keep in sync with ``providers.sdk_backend.PROVIDER_KEYS``.
PROVIDER_API_KEYS: frozenset[str] = frozenset(
    {
        "llm_api_key",
        "openrouter_api_key",
        "gemini_api_key",
        "anthropic_api_key",
        "openai_api_key",
        "mistral_api_key",
        "deepseek_api_key",
    }
)

# Settings whose value is baked into a loaded model and only takes effect
# after the worker reloads.
LOAD_AFFECTING_KEYS: frozenset[str] = frozenset(
    {
        "num_ctx",
        "num_ctx_max",
        "chat_n_ctx_target",
        "kv_cache_type",
        # Baked into the llama-server argv (--n-gpu-layers, --override-tensor for the
        # experts, --flash-attn), so a change must re-plan the fleet.
        "n_gpu_layers",
        "cpu_moe",
        "n_cpu_moe",
        "flash_attention",
        "ngram_speculation",
        "mtp_speculation",
        "chat_model",
        "embedding_model",
        "vision_model",
        "reranker_model",
        "reranker_type",
        # The embed/rerank window and the chat floor are sized from the chunk budget.
        "chunk_size",
        # The chat window and the fleet plan are sized against it.
        "gpu_memory_fraction",
        # The placement budget: the share of a card a plan may fill, and the RAM
        # held back for the OS when it places against system memory.
        "usable_vram_fraction",
        "system_memory_reserve_gb",
    }
)

# Writes here require reconstructing the services singleton.
PROVIDER_SWITCHING_KEYS: frozenset[str] = frozenset({"llm_provider"})
