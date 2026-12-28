"""StrEnum types used by :mod:`lilbee.config`."""

from enum import IntEnum, StrEnum


class ReasoningMode(StrEnum):
    """How a chat API surface presents a reasoning model's thinking.

    ``separate`` reports thinking in the wire format's own reasoning channel:
    ``reasoning_content`` on ``/v1/chat/completions``, a ``thinking`` block on
    ``/v1/messages``. ``inline`` presents thinking as ordinary answer text with
    no markers, for clients that never render the
    reasoning channel. ``off`` asks the model not to think, which only reaches
    the template on a locally served model; ``/v1/messages`` also drops
    thinking a model produces anyway, ``/v1/chat/completions`` still reports it
    in ``reasoning_content``.
    """

    SEPARATE = "separate"
    INLINE = "inline"
    OFF = "off"


class EngineSetting(StrEnum):
    """The global engine preference: ``auto`` or the name of one engine."""

    AUTO = "auto"
    LLAMA = "llama.cpp"
    IK_LLAMA = "ik_llama.cpp"
    MISTRAL = "mistral.rs"
    TEI = "tei"
    MLX = "mlx"
    OPENVINO = "openvino"
    LEMONADE = "lemonade"
    OVMS = "ovms"


class FtsLanguage(StrEnum):
    """Snowball stemmer languages LanceDB's FTS accepts (lancedb.index.lang_mapping).

    Listed here so config validation does not import lancedb.
    """

    ARABIC = "Arabic"
    DANISH = "Danish"
    DUTCH = "Dutch"
    ENGLISH = "English"
    FINNISH = "Finnish"
    FRENCH = "French"
    GERMAN = "German"
    GREEK = "Greek"
    HUNGARIAN = "Hungarian"
    ITALIAN = "Italian"
    NORWEGIAN = "Norwegian"
    PORTUGUESE = "Portuguese"
    ROMANIAN = "Romanian"
    RUSSIAN = "Russian"
    SPANISH = "Spanish"
    SWEDISH = "Swedish"
    TAMIL = "Tamil"
    TURKISH = "Turkish"


class ChatMode(StrEnum):
    """How chat turns route through retrieval. ``search`` uses retrieval; ``chat`` skips it."""

    SEARCH = "search"
    CHAT = "chat"


class LlmProvider(StrEnum):
    """Inference backend that ``create_provider`` builds.

    ``auto`` prefix-routes: native GGUF refs to the local llama-server engine,
    remote-prefixed refs (``ollama/``, ``openai/``, ...) to the SDK backend.
    ``remote`` forces the SDK backend.
    """

    AUTO = "auto"
    REMOTE = "remote"


class RerankerType(StrEnum):
    """How the reranker GGUF is served. ``auto`` detects by architecture."""

    AUTO = "auto"
    CROSS_ENCODER = "cross_encoder"
    LLM = "llm"


class CrawlRenderMode(StrEnum):
    """How a crawl fetches pages. ``http`` uses no browser; ``browser`` runs Chromium with JS."""

    HTTP = "http"
    BROWSER = "browser"


class ClustererBackend(StrEnum):
    """Known wiki clusterer backends."""

    EMBEDDING = "embedding"
    CONCEPTS = "concepts"


class WikiEntityMode(StrEnum):
    """Strategy used to extract entities for the wiki.

    ``ner_entities`` emits typed NER entities. ``llm_tagged`` emits the subjects
    the per-source batched call in :mod:`lilbee.wiki.generation` declared.
    Concept pages come from that call in both modes.
    """

    NER_ENTITIES = "ner_entities"
    LLM_TAGGED = "llm_tagged"


class TableModel(StrEnum):
    """xberg's table structure recognition model, used when layout detection is on.

    The ``slanet_*`` variants are the docling-parity lineage; ``tatr`` is xberg's
    older default. ``disabled`` skips structure recognition.
    """

    DISABLED = "disabled"
    TATR = "tatr"
    SLANET_AUTO = "slanet_auto"
    SLANET_PLUS = "slanet_plus"
    SLANET_WIRED = "slanet_wired"
    SLANET_WIRELESS = "slanet_wireless"


class PdfBackend(StrEnum):
    """The PDF reader: ``native`` is bundled, ``pdfium`` needs the pdfium library installed."""

    NATIVE = "native"
    PDFIUM = "pdfium"


class OcrMode(StrEnum):
    """Which pages OCR reads."""

    AUTO = "auto"
    ALL = "all"
    OFF = "off"


class OcrPageStrategy(StrEnum):
    """Which PDF pages xberg OCRs: failed native text only, or also pages graded as scans."""

    AUTO = "auto"
    SCANNED_PAGES = "scanned_pages"


class KvCacheType(StrEnum):
    """KV cache element type. ``q8_0`` / ``q4_0`` require flash attention."""

    F16 = "f16"
    F32 = "f32"
    Q8_0 = "q8_0"
    Q4_0 = "q4_0"


class ProfileScope(StrEnum):
    """Which part of lilbee a profile-held setting tunes."""

    INGEST = "ingest"
    RETRIEVAL = "retrieval"


class SettingCaller(IntEnum):
    """Who changes a setting, ordered so that a larger member is trusted more."""

    AGENT = 1  # a model, over MCP
    CLIENT = 2  # an app that a person uses, over the HTTP API
    HOST = 3  # a person at the computer that runs lilbee


class SettingSource(StrEnum):
    """The layer that supplies a setting's effective value, highest precedence first."""

    ENV = "env"
    USER = "user"
    PROFILE = "profile"
    BUILT_IN = "built_in"
    AUTO = "auto"


# Bytes per KV element for memory budgeting, from llama.cpp's block layouts:
# q8_0 stores 32 elements in 34 bytes (2-byte scale + 32 data bytes) and q4_0
# stores 32 elements in 18 bytes (2-byte scale + 16 bytes of packed nibbles).
# Rounding q4_0 up to a whole byte charged its cache at almost twice the real
# size and nearly halved the context window the dynamic picker granted.
KV_CACHE_TYPE_BYTES: dict[KvCacheType, float] = {
    KvCacheType.F16: 2.0,
    KvCacheType.F32: 4.0,
    KvCacheType.Q8_0: 34 / 32,
    KvCacheType.Q4_0: 18 / 32,
}
