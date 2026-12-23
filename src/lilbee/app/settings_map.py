"""Shared settings map for interactive configuration."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum

from lilbee.app.themes import DARK_THEMES
from lilbee.core.config.model import CLEARABLE_MODEL_FIELDS
from lilbee.core.config.schema import field_value_set


class RenderStyle(StrEnum):
    """How a setting is displayed in /settings."""

    COMPACT = "compact"
    FULL = "full"
    MULTILINE = "multiline"


class SettingGroup(StrEnum):
    """Logical bucket names rendered by ``/settings`` and ``settings_list``."""

    MODELS = "Models"
    GENERATION = "Generation"
    RETRIEVAL = "Retrieval"
    INGEST = "Ingest"
    OCR_TUNING = "OCR-Tuning"
    WIKI = "Wiki"
    MEMORY = "Memory"
    CRAWLING = "Crawling"
    LOCAL_SERVERS = "Local-Servers"
    API_KEYS = "API-Keys"
    SYSTEM = "System"
    DISPLAY = "Display"


@dataclass(frozen=True)
class SettingDef:
    """Metadata for an interactive setting.

    ``writable`` is a TUI rendering hint: fields marked ``writable=False``
    (the model role slots) get a dedicated picker rather than an inline
    editor, and the ``/set`` slash command refuses them, except that it
    sets or clears a model role that can be off. The actual
    write contract for HTTP / MCP / programmatic surfaces lives in
    ``config_meta.WRITABLE_CONFIG_FIELDS`` + ``MODEL_ROLE_FIELDS`` and
    is enforced by ``app.settings.apply_settings_update``.

    ``choices`` is the closed value set a picker renders. It is read off
    the Config field's own type, so only a field whose value set lives
    outside that type declares one.

    ``hidden`` keeps the setting out of the TUI settings screen while
    leaving it reachable via ``lilbee settings set`` and the ``LILBEE_*`` env
    var: use it for transport/server knobs that aren't relevant to a
    typical TUI session.

    ``tab`` names the dedicated settings tab that shows a ``hidden``
    setting with its own control (the Engines tab, for example). The
    settings reference prints that tab in its TUI column.

    ``advanced`` keeps the setting shown, but folded into a collapsed
    section at the bottom of its tab: use it for a setting a normal
    user never needs to get good results (engine internals, timeouts,
    batch sizes, thresholds for internal heuristics, debug knobs).
    """

    type: type
    nullable: bool
    group: SettingGroup
    writable: bool = True
    render: RenderStyle = field(default=RenderStyle.COMPACT)
    help_text: str = ""
    choices: tuple[str, ...] | None = None
    hidden: bool = False
    tab: str | None = None
    advanced: bool = False
    # List editors validate each line as a regex only when this is set; flag-style
    # lists (e.g. crawl_browser_extra_args) would be wrongly rejected otherwise.
    validate_regex: bool = False
    # Credentials: the TUI masks the editor so the value is never on screen in
    # plain text, including while it is being pasted.
    secret: bool = False


CHUNK_LIMIT_KEY = "max_chunks_per_file"
_UNSET_SAMPLING = (
    "Unset leaves it to the engine: the model's value when the model file has one,"
    " else the engine's default"
)

SETTINGS_MAP: dict[str, SettingDef] = {
    "chat_model": SettingDef(
        str,
        nullable="chat_model" in CLEARABLE_MODEL_FIELDS,
        writable=False,
        group=SettingGroup.MODELS,
        help_text="LLM used for chat generation (vision and reranking are separate slots)",
    ),
    "vision_model": SettingDef(
        str,
        nullable="vision_model" in CLEARABLE_MODEL_FIELDS,
        writable=False,
        group=SettingGroup.MODELS,
        help_text=(
            "Picks the OCR engine: a set vision model reads scanned pages, an empty one "
            "(including an empty LILBEE_VISION_MODEL) leaves them to Tesseract. "
            "The ocr setting decides whether pages are read"
        ),
    ),
    "ocr": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text=(
            "Scanned pages: auto reads each page without usable text and keeps the text of "
            "every other page; all reads every page of every file on every future ingest; "
            "off skips them. vision_model picks the engine"
        ),
    ),
    "ocr_timeout": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.OCR_TUNING,
        help_text=(
            "Per-page timeout in seconds for vision OCR (0 = no limit; a wait for a"
            " reload of the vision model still ends at vision_load_budget_s)"
        ),
        advanced=True,
    ),
    "vision_load_budget_s": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.OCR_TUNING,
        help_text=(
            "Wall-clock seconds reserved for the vision worker to load the"
            " model. Total PDF-OCR budget = load_budget + ocr_timeout * pages."
            " With ocr_timeout 0, a page waits this long for a reload to bring the"
            " vision model back (0 = no wait)."
        ),
        advanced=True,
    ),
    "vision_ocr_max_tokens": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.OCR_TUNING,
        help_text=(
            "Hard cap on tokens generated per OCR page (bounds runaway repetition"
            " loops); raising it lengthens page generation, so give ocr_timeout headroom"
        ),
        advanced=True,
    ),
    "vision_ocr_concurrency": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.OCR_TUNING,
        help_text="Pages OCR'd concurrently per vision server; each slot adds KV cache memory",
        advanced=True,
    ),
    "extraction_timeout": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text=(
            "Wall-clock seconds one file gets to extract before ingest gives up"
            " on it (0 = no limit)"
        ),
        advanced=True,
    ),
    "ingest_workers": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text="Workers for discovering and hashing files (0 = auto, all available cores)",
        advanced=True,
    ),
    "ingest_processes": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text=(
            "Ingest worker processes, one GPU each (0 = auto, one per card). Used"
            " once the corpus is big enough to pay for them; 1 keeps ingest in this"
            " process"
        ),
        advanced=True,
    ),
    "mcp_tool_threads": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.LOCAL_SERVERS,
        help_text=(
            "Threads for synchronous MCP tool handlers; the ceiling on how many agents"
            " one daemon serves before retrieval calls queue"
        ),
        advanced=True,
    ),
    "auto_sync": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text="Run a sync before `lilbee ask` (disable on large static corpora)",
    ),
    "ingest_chat_images": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text="Add each image a chat request carries to the library",
    ),
    "entity_extraction": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text="Extract typed entities automatically at sync (schema induced on first run)",
    ),
    "semantic_chunking": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text=(
            "Opt-in topic-aware chunker (default off; may fragment numbered procedures) "
            "(changes invalidate the index)"
        ),
    ),
    "topic_threshold": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text=(
            "Topic-boundary similarity threshold, 0.0-1.0, used when semantic chunking "
            "is on (changes invalidate the index)"
        ),
        advanced=True,
    ),
    "table_extraction": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text="Index each extracted table as its own chunk (changes invalidate the index)",
    ),
    "figure_captions": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text=(
            "Caption each PDF figure with the vision model and index it as its own chunk; "
            "needs a vision model (changes invalidate the index)"
        ),
    ),
    "layout_detection": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text=(
            "Layout-aware PDF extraction: reading order plus header/footer "
            "stripping (changes invalidate the index)"
        ),
    ),
    "table_model": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text=(
            "Table structure model used when layout detection is on: slanet_auto "
            "(docling-parity default), other slanet variants, tatr, or disabled "
            "(changes invalidate the index)"
        ),
        advanced=True,
    ),
    "pdf_backend": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text=(
            "PDF reader: native (bundled) or pdfium (needs the pdfium library installed;"
            " it cannot apply table extraction, layout detection or OCR page options)"
            " (changes invalidate the index)"
        ),
    ),
    "batch_extraction": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text="Coalesce concurrent extractions into one xberg batch call",
    ),
    "batch_extraction_size": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text="Max files per extract_batch call when batch extraction is on",
        advanced=True,
    ),
    "analyze_max_files": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text=(
            "Most documents lilbee analyze reads; more are sampled evenly down to this many."
            " Code, image and archive files are counted, not read. Raise it to cover more"
            " documents for a slower run. The default is not yet measured on large corpora"
        ),
    ),
    "extraction_threads": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text=(
            "Threads xberg uses for PDF rendering, OCR and layout models, and the"
            " most Tesseract OCR sessions that run at once (0 = auto, half the"
            " available cores). Takes full effect after a restart."
        ),
        advanced=True,
    ),
    "embedding_model": SettingDef(
        str,
        nullable="embedding_model" in CLEARABLE_MODEL_FIELDS,
        writable=False,
        group=SettingGroup.MODELS,
        help_text="Model used to embed document chunks",
    ),
    "reranker_model": SettingDef(
        str,
        nullable="reranker_model" in CLEARABLE_MODEL_FIELDS,
        writable=False,
        group=SettingGroup.MODELS,
        help_text="Cross-encoder model for result reranking (empty = off)",
    ),
    "reranker_type": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.MODELS,
        help_text=(
            "Reranker serving mode: auto (detect cross-encoder vs LLM by model), "
            "cross_encoder, or llm"
        ),
        advanced=True,
    ),
    "reranker_prompt": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.MODELS,
        help_text="Relevance prompt for LLM rerankers (blank uses the built-in template)",
    ),
    "include_uncensored": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.MODELS,
        help_text=(
            "Recommend safety-stripped models in Picks and Discover"
            " (browse and search always list them)"
        ),
    ),
    "temperature": SettingDef(
        float,
        nullable=True,
        group=SettingGroup.GENERATION,
        help_text=f"Sampling temperature (higher = more creative). {_UNSET_SAMPLING}",
    ),
    "top_p": SettingDef(
        float,
        nullable=True,
        group=SettingGroup.GENERATION,
        help_text=f"Nucleus sampling cutoff probability. {_UNSET_SAMPLING}",
    ),
    "top_k_sampling": SettingDef(
        int,
        nullable=True,
        group=SettingGroup.GENERATION,
        help_text=f"Top-K sampling: number of tokens to consider. {_UNSET_SAMPLING}",
    ),
    "repeat_penalty": SettingDef(
        float,
        nullable=True,
        group=SettingGroup.GENERATION,
        help_text=(
            f"Penalty for repeating tokens. {_UNSET_SAMPLING}. A chat model under 3.5B "
            "parameters with no value in its file gets 1.1 instead."
        ),
    ),
    "num_ctx": SettingDef(
        int,
        nullable=True,
        group=SettingGroup.GENERATION,
        help_text=(
            "Context window size in tokens. Leave empty to size automatically "
            "(aims for chat_n_ctx_target, ceiling at num_ctx_max or training_ctx)."
        ),
    ),
    "num_ctx_max": SettingDef(
        int,
        nullable=True,
        group=SettingGroup.GENERATION,
        help_text=(
            "Explicit ceiling for the dynamic context picker. Leave empty to "
            "use the model's training_ctx from GGUF metadata as the only "
            "ceiling. Set to cap below training_ctx (saves KV memory)."
        ),
        advanced=True,
    ),
    "chat_n_ctx_target": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "Working context the dynamic picker aims for. Fits a RAG turn "
            "with reasoning headroom; raise for long-document chat."
        ),
        advanced=True,
    ),
    "flash_attention": SettingDef(
        bool,
        nullable=True,
        group=SettingGroup.GENERATION,
        help_text=(
            "Flash attention. Empty (auto) enables it; disable for backends or "
            "models where it misbehaves. Resolves the V-cache padding warning "
            "on models with uneven per-layer V dims. On Vulkan and SYCL lilbee "
            "sends auto, not on, even when this is true."
        ),
        advanced=True,
    ),
    "kv_cache_type": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "KV cache element type for both K and V. q8_0 / q4_0 halve or quarter "
            "cache memory and apply only where lilbee sends flash attention on. On "
            "Vulkan and SYCL lilbee sends auto, so the cache is f16 there; it is "
            "also f16 when flash attention is off."
        ),
        advanced=True,
    ),
    "n_gpu_layers": SettingDef(
        int,
        nullable=True,
        group=SettingGroup.GENERATION,
        help_text=(
            "Layers to offload to GPU. Empty = all (recommended), 0 = CPU only, "
            "positive int = partial offload for tight VRAM."
        ),
        advanced=True,
    ),
    "cpu_moe": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "Keep a mixture-of-experts model's expert weights in system memory so "
            "it fits a smaller GPU. No effect on dense models."
        ),
        advanced=True,
    ),
    "n_cpu_moe": SettingDef(
        int,
        nullable=True,
        group=SettingGroup.GENERATION,
        help_text=(
            "Offload only the first N layers' experts to system memory. Takes "
            "precedence over the offload-everything setting; smaller N stays faster."
        ),
        advanced=True,
    ),
    "ngram_speculation": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "Draft chat tokens from the text already in the context. Code that "
            "repeats its input runs faster; prose is unchanged. Applies to chat on "
            "llama.cpp, ik_llama.cpp and OpenVINO; other engines ignore it."
        ),
        advanced=True,
    ),
    "mtp_speculation": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "Draft chat tokens with the multi-token-prediction layers that some chat "
            "models carry. Code runs much faster and prose a little faster; the layers "
            "take extra memory, and the answer text can differ in near-tie words. "
            "Wins over ngram_speculation for such a model. Applies to chat on "
            "llama.cpp, ik_llama.cpp and OpenVINO; other engines ignore it. "
            "ik_llama.cpp drafts with one server slot only, so a launch with more "
            "slots uses no MTP."
        ),
        advanced=True,
    ),
    "fast_model_downloads": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "Warning: Hugging Face states this mode uses all available bandwidth "
            "and CPU cores, and buffers far more of the download in memory. "
            "Faster on a fast connection, at the cost of everything else running "
            "on the machine. Leave it off unless the machine can spare that. "
            "Requires a restart to take effect."
        ),
        advanced=True,
    ),
    "gpu_devices": SettingDef(
        str,
        nullable=True,
        group=SettingGroup.GENERATION,
        help_text=(
            "Restrict the engine to specific GPU indexes on dual-GPU machines "
            "(e.g. NVIDIA dGPU + integrated). Comma-separated, like '0' or '0,1'. "
            "Applies to Vulkan, CUDA, and ROCm. Requires a restart to take effect."
        ),
        advanced=True,
    ),
    "seed": SettingDef(
        int,
        nullable=True,
        group=SettingGroup.GENERATION,
        help_text=(
            "Random seed for reproducible output. On a local engine, the search steps that "
            "call the model (query expansion, hypothetical answers, history rewrite) use it "
            "too. A hosted provider can ignore it"
        ),
        advanced=True,
    ),
    "rag_system_prompt": SettingDef(
        str,
        nullable=False,
        render=RenderStyle.MULTILINE,
        group=SettingGroup.GENERATION,
        help_text="System prompt sent when answering with retrieved context",
    ),
    "general_system_prompt": SettingDef(
        str,
        nullable=False,
        render=RenderStyle.MULTILINE,
        group=SettingGroup.GENERATION,
        help_text="System prompt sent when there are no documents to ground the answer",
    ),
    "chat_compaction": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "Off (default): when a chat outgrows the model's context window the oldest "
            "turns are dropped. They stay on screen but the model stops seeing them, and "
            "the context chip by the prompt shows the window filling. Costs nothing. "
            "On: those turns are condensed into a short summary the model keeps reading, "
            "so it still knows roughly what was said. That costs one extra model call each "
            "time it fires, pausing the reply for a few seconds on a GPU and considerably "
            "longer on a CPU-only machine. Worth turning on if your hardware is quick."
        ),
    ),
    "sessions_enabled": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "On (default): conversations are saved automatically, and you can list, "
            "resume, rename, and delete them from the Sessions drawer (ctrl+o), the "
            "Sessions tab, and the /sessions command. Off: nothing is written to disk, "
            "the ctrl+o binding leaves the footer, and opening the Sessions view shows a "
            "notice that sessions are turned off. Turn it off if you would rather your "
            "chats not persist. Covers the TUI, the HTTP server, and the CLI; agent "
            "sessions have their own setting."
        ),
    ),
    "mcp_sessions_enabled": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "Off (default): the session tools are not offered over MCP, and a connected "
            "agent cannot create or read agent sessions. On: an agent can keep its own "
            "saved conversations, separate from yours. Most agent hosts already track "
            "their own history, and the tools cost context on every request, so this "
            "stays off unless you want an agent owning conversations."
        ),
    ),
    "mcp_profiles_enabled": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "Off (default): the profile tools are not offered over MCP. On: a connected "
            "agent can list, compare, apply, save and manage profiles. The tools cost "
            "context on every request, so this stays off unless you want an agent tuning "
            "a project's settings through profiles."
        ),
    ),
    "mcp_presets_enabled": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "Off (default): the server preset tools are not offered over MCP, and a "
            "connected agent cannot list or change presets. On: an agent can list, add, "
            "edit and remove server presets. A preset decides where requests and API "
            "keys go, and the tools cost context on every request, so this stays off "
            "unless you want an agent managing presets."
        ),
    ),
    "mcp_engines_enabled": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "Off (default): the engine tools are not offered over MCP, and a connected "
            "agent cannot read or change the engine of a model. On: an agent can list "
            "the engine of each role and choose engines. The tools cost context on "
            "every request, so this stays off unless you want an agent choosing engines."
        ),
    ),
    "chat_mode": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text="search runs every chat turn through document retrieval; chat skips it",
    ),
    "top_k": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Number of chunks returned by search",
    ),
    "rerank_candidates": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Candidate pool size for reranking",
        advanced=True,
    ),
    "rerank_blend": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Blend reranker scores with retrieval fusion (off = pure reranker order)",
    ),
    "rerank_min_score": SettingDef(
        float,
        nullable=True,
        group=SettingGroup.RETRIEVAL,
        help_text="Drop candidates whose raw reranker score is below this (unset = off)",
        advanced=True,
    ),
    "choose_engine_on_pick": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.MODELS,
        help_text=(
            "Ask which engine runs a model when you pick it in the model picker "
            "(off = the picked model uses its saved engine, or auto)"
        ),
        hidden=True,
        tab="Engines",
    ),
    "show_reasoning": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.DISPLAY,
        help_text="Show model reasoning/thinking tokens in output",
    ),
    "completions_reasoning": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "How /v1/chat/completions presents thinking: separate "
            "reasoning_content field, inline thinking as plain content text, "
            "or off (ask the model not to think)"
        ),
        advanced=True,
    ),
    "messages_reasoning": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "How /v1/messages presents thinking: separate thinking block, "
            "inline thinking as plain answer text, or off (ask the model not "
            "to think)"
        ),
        advanced=True,
    ),
    "lilbee_name": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.DISPLAY,
        help_text=(
            "Human-readable label for this lilbee, shown in the status bar. "
            "Empty falls back to 'global' for the platform default dir or "
            "to the project path (~-substituted and left-truncated)."
        ),
    ),
    "show_lilbee_path": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.DISPLAY,
        help_text=(
            "Show the full absolute path in the status bar: expands 'global' "
            "to its on-disk path and skips ~ substitution / truncation."
        ),
    ),
    "theme": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.DISPLAY,
        help_text="TUI color theme. Cycle with Ctrl+T; the active theme persists across sessions.",
        choices=tuple(DARK_THEMES),
    ),
    "wiki": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text=(
            "Enable the wiki layer (cited concept and entity pages). "
            "GPU-heavy: a build spends one LLM call per source document, "
            "so a large library takes hours. Enabling this generates nothing "
            "on its own: you wikify explicitly, or turn on wiki_auto_update"
        ),
    ),
    "wiki_auto_update": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text="Regenerate touched wiki pages after each sync (off: wikify explicitly)",
    ),
    "wiki_dir": SettingDef(
        str,
        nullable=False,
        writable=False,
        group=SettingGroup.WIKI,
        help_text=(
            "Directory under data_root where wiki pages live (set via env / config.toml only)"
        ),
    ),
    "wiki_prune_raw": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text="Delete raw chunks after summarizing into the wiki",
    ),
    "wiki_embedding_faithfulness_threshold": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text=(
            "Minimum cosine similarity (0-1) between a generated page and "
            "the mean of its source chunk vectors before publishing. "
            "Pages below the threshold route to drafts/."
        ),
        advanced=True,
    ),
    "wiki_stale_citation_threshold": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text="Fraction of stale citations before a page is flagged by wiki prune",
        advanced=True,
    ),
    "wiki_drift_threshold": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text="Max fraction of changed lines before regeneration requires review",
        advanced=True,
    ),
    "wiki_clusterer": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text="Synthesis clusterer backend (embedding or concepts)",
        advanced=True,
    ),
    "wiki_entity_mode": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text=(
            "Entity extraction strategy. ner_entities tags named entities by type. llm_tagged "
            "takes subjects in any language from the per-source wiki call and keeps "
            "those found in the source; it falls back to ner_entities with no chat model"
        ),
        advanced=True,
    ),
    "wiki_entity_min_mentions": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text="Minimum chunk mentions before an entity or concept gets its own page",
        advanced=True,
    ),
    "wiki_stub_max_chunk_refs": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text=(
            "How many source chunks a page kept for lazy generation draws on. "
            "Caps the browse index's size; already more than one page's context "
            "budget admits, so raising it rarely changes what a page says"
        ),
        advanced=True,
    ),
    "wiki_ingest_update_cap": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text=(
            "Touched-page cap for auto-update after sync. "
            "Beyond this count, run `lilbee wiki update` manually."
        ),
        advanced=True,
    ),
    "wiki_synthesis_prompt": SettingDef(
        str,
        nullable=False,
        render=RenderStyle.FULL,
        group=SettingGroup.WIKI,
        help_text=(
            "Prompt for cross-source synthesis pages. "
            "Must keep {topic}, {source_list}, and {chunks_text}."
        ),
    ),
    "wiki_entity_page_prompt": SettingDef(
        str,
        nullable=False,
        render=RenderStyle.FULL,
        group=SettingGroup.WIKI,
        help_text=(
            "Prompt for a single page generated on demand from one subject's "
            "chunks across every source naming it. "
            "Must keep {topic}, {source_list}, and {chunks_text}."
        ),
    ),
    "wiki_entity_batch_prompt": SettingDef(
        str,
        nullable=False,
        render=RenderStyle.FULL,
        group=SettingGroup.WIKI,
        help_text=(
            "Prompt for the per-source batched call. "
            "Must keep {source}, {entity_list}, {chunks_text}, and {concept_instruction}. "
            "Keep {format_instruction} to let the call ask for structured output; "
            "without it the call asks for markdown."
        ),
    ),
    "wiki_extract_concepts": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text=(
            "Whether the per-source batched call asks the LLM to curate concept pages "
            "alongside the pre-extracted entity list."
        ),
        advanced=True,
    ),
    "wiki_batch_min_chunks": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text=(
            "Minimum chunks a source must contribute before its batched call includes "
            "concept curation. Sources below the floor skip the concept-curation "
            "instruction; sources with zero entities AND below the floor are skipped entirely."
        ),
        advanced=True,
    ),
    "wiki_clusterer_k": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text="Mutual-kNN neighborhood size for the clusterer (0 = auto)",
        advanced=True,
    ),
    "memory_enabled": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.MEMORY,
        help_text="Master switch for long-term chat memory (off by default)",
    ),
    "memory_auto_extract": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.MEMORY,
        help_text="Auto-save durable facts and preferences from each TUI turn (needs memory on)",
    ),
    "memory_top_k": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.MEMORY,
        help_text="Maximum facts recalled into context per turn",
    ),
    "memory_max_distance": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.MEMORY,
        help_text="Recall cutoff distance, 0.0-1.0 (lower is stricter)",
        advanced=True,
    ),
    "memory_token_budget": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.MEMORY,
        help_text="Token cap on the recalled-memory block added to the prompt",
        advanced=True,
    ),
    "memory_max_per_owner": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.MEMORY,
        help_text="Soft cap before the oldest memories are evicted",
        hidden=True,
    ),
    "memory_dedup_distance": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.MEMORY,
        help_text="Near-duplicate distance below which a new memory updates the old",
        hidden=True,
    ),
    "crawl_max_depth": SettingDef(
        int,
        nullable=True,
        group=SettingGroup.CRAWLING,
        help_text="Optional recursion-depth cap, 0 to 100 (blank = no cap; per-crawl values win)",
    ),
    "crawl_render_mode": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text=(
            "How crawls fetch pages. http = lightweight, no browser (default, best "
            "for static and server-rendered sites). browser = Chromium with "
            "JavaScript enabled for client-rendered sites, at much higher memory cost."
        ),
    ),
    "crawl_browser_extra_args": SettingDef(
        list,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text=(
            "Browser mode: extra Chromium launch flags, one per line. "
            "Defaults trim shared-memory and GPU use."
        ),
        advanced=True,
    ),
    "crawl_browser_extra_wait_ms": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text=(
            "Browser mode: milliseconds to wait after a page has loaded and stopped changing, "
            "for sites that draw their text later. Raise it when a page's text is missing; "
            "0 = no extra wait, at most 600000 (ten minutes). http mode ignores it."
        ),
    ),
    "crawl_login_host": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text=(
            "The one host that gets the stored crawl login, as a bare host name such as "
            "wiki.example.com, with no scheme or path. The match ignores the "
            "scheme and the port of the crawled URL. A crawl of any other host sends "
            "no stored login. "
            "Blank = no stored login"
        ),
    ),
    "crawl_authorization": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.CRAWLING,
        secret=True,
        help_text=(
            "Authorization header value sent to the crawl login host. Use it or a "
            "username, not both. Stored in plain text in config.toml"
        ),
    ),
    "crawl_username": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text="Basic-auth username sent to the crawl login host. Blank = none",
    ),
    "crawl_password": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.CRAWLING,
        secret=True,
        help_text=(
            "Basic-auth password sent with the crawl login username. Stored in plain "
            "text in config.toml"
        ),
    ),
    "crawl_cookie": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.CRAWLING,
        secret=True,
        help_text=(
            "Cookie header value sent to the crawl login host. Stored in plain text in config.toml"
        ),
    ),
    "crawl_user_agent": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text=(
            "User agent of every crawl request, for a site that answers some clients "
            "differently. Blank = no override: browser mode sends Chrome's own, "
            "http mode sends crawlberg's, and the sitemap lookup sends its HTTP "
            "client's. A Chrome user agent also sets the matching "
            "client hints in browser mode."
        ),
    ),
    "crawl_respect_robots_txt": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text=(
            "Skip the pages a site's robots.txt disallows, and every page of a site "
            "whose robots.txt cannot be read (a server error, a rate limit or no answer). Turn off "
            "to crawl a site you own or have permission to crawl in full."
        ),
    ),
    "crawl_max_pages": SettingDef(
        int,
        nullable=True,
        group=SettingGroup.CRAWLING,
        help_text="Optional global cap on total pages per crawl, 1 to 10000000 (blank = no cap).",
    ),
    "crawl_safety_max_pages": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text="Default page bound for an unbounded crawl, so a hostile site cannot "
        "exhaust the disk, 1 to 10000000. An explicit max-pages overrides it; raise this "
        "to crawl larger sites unbounded.",
        advanced=True,
    ),
    "crawl_timeout": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text="Per-page fetch timeout in seconds, 1 to 3600",
        advanced=True,
    ),
    "crawl_sync_interval": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text="Seconds between periodic re-syncs during a crawl (0 = sync only at end)",
    ),
    "crawl_mean_delay": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text="Seconds each concurrent request waits between requests to a site, 0 to 3600",
        advanced=True,
    ),
    "crawl_max_delay_range": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text="Random jitter (seconds) added on top of mean delay, 0 to 3600",
        advanced=True,
    ),
    "crawl_concurrent_requests": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text="Concurrent in-flight URLs within one crawl, 1 to 256",
        advanced=True,
    ),
    "crawl_retry_on_rate_limit": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text="Retry a page that answers HTTP 429 or 503. Off: no retries",
    ),
    "crawl_retry_base_delay_min": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text=(
            "Base delay range, low end (seconds, 0 to 3600). The first retry waits halfway"
            " between the low and high end, and each later retry waits twice as long"
        ),
        advanced=True,
    ),
    "crawl_retry_base_delay_max": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text=(
            "Base delay range, high end (seconds, 0 to 3600). The first retry waits halfway"
            " between the low and high end, and each later retry waits twice as long"
        ),
        advanced=True,
    ),
    "crawl_retry_max_backoff": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text="Upper bound on any single backoff wait (seconds, 0 to 3600)",
        advanced=True,
    ),
    "crawl_retry_max_attempts": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.CRAWLING,
        help_text="Retries per page. A crawl makes at most 20, whatever the value",
        advanced=True,
    ),
    "crawl_exclude_patterns": SettingDef(
        list,
        nullable=False,
        group=SettingGroup.CRAWLING,
        validate_regex=True,
        help_text=(
            "Regex patterns that skip URLs at link-discovery time during "
            "recursive crawls. One per line."
        ),
    ),
    "openrouter_api_key": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.API_KEYS,
        secret=True,
        help_text="OpenRouter API key (enables frontier models in chat picker)",
    ),
    "gemini_api_key": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.API_KEYS,
        secret=True,
        help_text="Google Gemini API key (enables frontier models in chat picker)",
    ),
    "anthropic_api_key": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.API_KEYS,
        secret=True,
        help_text="Anthropic API key (enables frontier models in chat picker)",
    ),
    "openai_api_key": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.API_KEYS,
        secret=True,
        help_text="OpenAI API key (enables frontier models in chat picker)",
    ),
    "mistral_api_key": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.API_KEYS,
        secret=True,
        help_text="Mistral API key (enables frontier models in chat picker)",
    ),
    "deepseek_api_key": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.API_KEYS,
        secret=True,
        help_text="DeepSeek API key (enables frontier models in chat picker)",
    ),
    "llm_api_key": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.API_KEYS,
        secret=True,
        help_text=(
            "API key for the remote OpenAI-compatible endpoint and local model servers "
            "such as LM Studio. Ollama and hosted models never get this key; hosted "
            "models use their own provider key"
        ),
    ),
    "hf_token": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.SYSTEM,
        secret=True,
        help_text=(
            "HuggingFace access token. Avoids the unauthenticated download "
            "rate limit and unlocks gated repos. Stored in plain text in "
            "config.toml. Env vars (LILBEE_HF_TOKEN, HF_TOKEN) override."
        ),
    ),
    "chunk_size": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text="Document chunk size in tokens (changes invalidate the index)",
    ),
    "chunk_overlap": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text="Tokens of overlap between adjacent chunks (preserves context across boundaries)",
    ),
    CHUNK_LIMIT_KEY: SettingDef(
        int,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text=(
            "Most chunks one file can add to the index; a file over the limit is skipped, "
            "not embedded (0 = no limit). Raise it for a long document such as a "
            "thousand-page manual at a small chunk_size, then retry skipped files"
        ),
    ),
    "ocr_language": SettingDef(
        list,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text="Tesseract OCR languages when no vision model is set; '+'-join, e.g. eng+deu",
    ),
    "ocr_strategy": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.OCR_TUNING,
        help_text=(
            "PDF pages to OCR: auto (each page without usable text: its text layer is"
            " missing, garbled or under 32 non-blank characters) or scanned_pages (also every"
            " page that looks like a scan, e.g. a scanned page with a hidden text layer)"
        ),
        advanced=True,
    ),
    "ocr_scan_confidence": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.OCR_TUNING,
        help_text=(
            "How sure xberg must be that a page is a scan before it OCRs it (0-1)."
            " Applies only when ocr_strategy is scanned_pages. Lower it to 0.5 to"
            " also OCR slides with a full-page background image"
        ),
        advanced=True,
    ),
    "force_ocr_pages": SettingDef(
        list,
        nullable=False,
        group=SettingGroup.OCR_TUNING,
        help_text=(
            "PDF page numbers that lilbee OCRs in every PDF, comma-separated (e.g. 1,3)"
            " or one per line"
        ),
        advanced=True,
    ),
    "worker_pool_eager_start": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.INGEST,
        help_text=(
            "Spawn every configured role server at TUI startup instead of on first use. "
            "Trades cold-start time per role for first-call latency"
        ),
        advanced=True,
    ),
    "keep_engine_warm": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.SYSTEM,
        help_text=(
            "Keep models loaded while lilbee runs and the engine up for warm launches; "
            "after every lilbee process has exited, models unload after the idle time. "
            "Off stops the engine on last exit unless another lilbee asked to keep it. "
            "A change applies at the next engine start"
        ),
    ),
    "engine_idle_ttl_minutes": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.SYSTEM,
        help_text=(
            "Idle minutes before the engine unloads its weights; with keep_engine_warm, "
            "counted from the last lilbee exit; 0 keeps them loaded. "
            "A change applies at the next engine start"
        ),
        advanced=True,
    ),
    "agent_mcp_enabled": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.SYSTEM,
        help_text=(
            "Register lilbee's MCP search tool into agent launchers (opencode, hermes, pi). "
            "Disable to bring your own MCP servers; lilbee stays the model provider"
        ),
    ),
    "max_tokens": SettingDef(
        int,
        nullable=True,
        group=SettingGroup.GENERATION,
        help_text="Hard cap on generated tokens per response (blank = the model's context window)",
    ),
    "max_reasoning_tokens": SettingDef(
        int,
        nullable=True,
        group=SettingGroup.GENERATION,
        help_text=(
            "Most reasoning tokens in one turn (blank = the room left in the context, "
            "at most 64,000; 0 = only the room). A value also turns off the time limit"
        ),
        advanced=True,
    ),
    "max_reasoning_seconds": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "Most seconds of reasoning in one streamed turn when no token value is set "
            "(0 = no time limit)"
        ),
        advanced=True,
    ),
    "model_keep_alive": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text="Seconds the loaded model stays warm between calls (0 = unload immediately)",
        advanced=True,
    ),
    "gpu_memory_fraction": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text="Fraction of GPU memory used to size the context window (0.1-1.0)",
        advanced=True,
    ),
    "usable_vram_fraction": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "Share of a GPU placement may fill, leaving room for fragmentation and driver "
            "overhead (0.5-1.0). Raise it if a model that should fit is being refused; "
            "lower it if loads fail near the top of the card."
        ),
        advanced=True,
    ),
    "system_memory_reserve_gb": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text=(
            "RAM held back for the OS in GiB when serving from system memory (no discrete "
            "GPU), and when the catalog counts RAM for offloaded experts. Capped at a quarter "
            "of total RAM either way."
        ),
        advanced=True,
    ),
    "embed_replicas": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.GENERATION,
        help_text="Embedding servers in parallel (0 = auto, one per GPU; positive pins the count)",
        advanced=True,
    ),
    "vision_replicas": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.OCR_TUNING,
        help_text="Vision OCR servers in parallel (0 = auto, one per GPU; capped at one per GPU)",
        advanced=True,
    ),
    "candidate_multiplier": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Candidate-pool multiplier over top_k before reranking",
        advanced=True,
    ),
    "title_search": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Match queries against document titles as a third hybrid-search arm",
    ),
    "title_search_weight": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Title arm weight in rank fusion (1.0 = equal voice with the other arms)",
        advanced=True,
    ),
    "lexical_fusion_weight": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="BM25 arm weight in fusion (1.0 = equal to vector; lower to favor dense)",
        advanced=True,
    ),
    "adaptive_fusion": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Scale the BM25 weight per query by vector-arm confidence, not a fixed value",
    ),
    "adaptive_fusion_margin": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Vector-similarity margin at which adaptive fusion fully silences the BM25 arm",
        advanced=True,
    ),
    "filter_structural_chunks": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text=(
            "Drop tables of contents, indexes, running headers and classification-banner "
            "cover pages from results; neighbor expansion keeps running headers"
        ),
    ),
    "fts_language": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Stemmer/stop-word language for BM25 indexes (rebuild to apply)",
    ),
    "embed_titles": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Prefix document titles to chunk embeddings (rebuild to apply)",
    ),
    "contextual_enrichment": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="LLM context sentence per chunk embedding (slow ingest; rebuild to apply)",
    ),
    "history_rewrite": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text=(
            "Rewrite a follow-up that refers to earlier turns into a standalone "
            "retrieval query (one extra chat-model call on those turns)"
        ),
    ),
    "intent_routing": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Route document-name lookups to exact retrieval, count questions to a scan",
    ),
    "ann_index_threshold": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Chunk count to start building an ANN vector index (0 = always flat search)",
        advanced=True,
    ),
    "max_distance": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Maximum vector distance for retrieval matches (lower = stricter)",
    ),
    "min_relevance_score": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Minimum RRF relevance score for hybrid search results (0.0 = no filter)",
        advanced=True,
    ),
    "max_context_sources": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Maximum unique sources contributing chunks to a single answer",
    ),
    "neighbor_expansion": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Adjacent chunks merged into each retrieved passage per side (0 = off)",
        advanced=True,
    ),
    "diversity_max_per_source": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text=(
            "Maximum chunks accepted from any one source (caps source dominance). "
            "A query that names one document is not capped."
        ),
        advanced=True,
    ),
    "mmr_lambda": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text=(
            "MMR lambda balancing relevance vs diversity (0 = max diversity, 1 = max relevance)"
        ),
        advanced=True,
    ),
    "temporal_filtering": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text=(
            "Ask the chat model for the date range of a question and keep results from that range"
        ),
    ),
    "hyde": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Use HyDE (hypothetical answer expansion) to broaden retrieval",
    ),
    "hyde_weight": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Weight on the HyDE-generated query vector when blending with the original",
        advanced=True,
    ),
    "query_expansion_count": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Number of paraphrase expansions per query (0 disables expansion)",
        advanced=True,
    ),
    "expansion_similarity_threshold": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Minimum cosine similarity an expansion must keep with the original query",
        advanced=True,
    ),
    "expansion_short_query_tokens": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Queries at or below this token count skip expansion (saves a model call)",
        advanced=True,
    ),
    "expansion_guardrails": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Drop expansions that diverge from the original intent",
        advanced=True,
    ),
    "adaptive_threshold": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Widen the distance cutoff when too few results pass (vector-only fallback path)",
    ),
    "adaptive_threshold_step": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Step size for adaptive relevance-score relaxation when initial recall is empty",
        advanced=True,
    ),
    "concept_graph": SettingDef(
        bool,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Boost retrieval scores for chunks that share concepts with the query",
    ),
    "concept_boost_weight": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Maximum boost (0-1) the concept graph can add to a chunk's relevance",
        advanced=True,
    ),
    "concept_max_per_chunk": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.RETRIEVAL,
        help_text="Maximum concept tags stored per chunk (caps graph density)",
        advanced=True,
    ),
    "documents_dir": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.SYSTEM,
        help_text="Local documents root that lilbee sync ingests (blank = data_root/documents)",
    ),
    "vault_base": SettingDef(
        str,
        nullable=True,
        group=SettingGroup.SYSTEM,
        help_text="Markdown vault root; results carry a vault-relative path (blank = none)",
    ),
    "sse_heartbeat_interval": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.SYSTEM,
        help_text="Seconds between SSE keep-alive frames sent to idle HTTP stream clients",
        hidden=True,
    ),
    "llm_provider": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.API_KEYS,
        help_text=(
            "Inference provider: auto (default, runs models locally on the managed engine) "
            "or remote (external OpenAI-compatible endpoint)"
        ),
    ),
    "ollama_base_url": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.LOCAL_SERVERS,
        help_text="Ollama server URL (blank uses http://localhost:11434)",
    ),
    "lm_studio_base_url": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.LOCAL_SERVERS,
        help_text="LM Studio server URL (blank uses http://localhost:1234/v1)",
    ),
    "llama_server_path": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.API_KEYS,
        help_text="llama-server path (empty: bundled wheel, PATH, then the engine pack)",
        advanced=True,
    ),
    "engine_index_url": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.LOCAL_SERVERS,
        help_text="URL of the list of engine packs that engine update reads (empty: off)",
        advanced=True,
    ),
    "release_check_url": SettingDef(
        str,
        nullable=False,
        group=SettingGroup.LOCAL_SERVERS,
        help_text="URL that lilbee reads to find a newer release (empty: off)",
        advanced=True,
    ),
    "wiki_summary_max_tokens": SettingDef(
        int,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text="Maximum tokens generated per wiki page",
        advanced=True,
    ),
    "wiki_temperature": SettingDef(
        float,
        nullable=False,
        group=SettingGroup.WIKI,
        help_text="Temperature used for wiki page synthesis (low = stay close to sources)",
        advanced=True,
    ),
}


def _fill_value_sets(settings: dict[str, SettingDef]) -> None:
    """Give every setting the closed value set Config declares for it.

    An explicit ``choices`` wins, for a field whose value set lives outside
    its type (``theme``) and for a deliberate narrowing.
    """
    for key, definition in settings.items():
        if definition.choices is not None:
            continue
        declared = field_value_set(key)
        if declared is not None:
            settings[key] = replace(definition, choices=declared)


_fill_value_sets(SETTINGS_MAP)
