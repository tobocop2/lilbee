"""Display-name, quantization, and enrichment helpers."""

import re
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath

from lilbee.catalog.models import CatalogModel, CatalogResult
from lilbee.catalog.refs import (
    FORMAT_SEPARATOR,
    canonical_ref,
    hf_repo_from_ref,
    installed_keys,
    is_gguf_filename,
    is_native_gguf_shape,
    model_format,
    without_format,
)
from lilbee.catalog.types import ModelCompat, ModelFormat, ModelSource, ModelTask

PARAM_COUNT_RE = re.compile(r"(\d+\.?\d*B)", re.IGNORECASE)

# One alternation strips every kind of trailing noise from a display name:
# name suffixes (anywhere they precede ``-`` or end-of-string), trailing GGUF
# quant tokens (``-Q4_K_M``, ``-F16`` ...), and trailing date stamps (``-2507``).
_DISPLAY_NAME_NOISE = re.compile(
    r"-(?:GGUF|Instruct|Chat|Embedding|Embed|qat|it)(?=-|$)"
    r"|-(?:Q\d[A-Z0-9_]*|F16|F32)$"
    r"|-\d{4}$",
    re.IGNORECASE,
)
_DISPLAY_NAME_META_PREFIX = re.compile(r"^Meta-", re.IGNORECASE)
# A bare parameter-count word (``300m``, ``0.6b``); rendered uppercase.
_PARAM_COUNT_WORD = re.compile(r"\d+(?:\.\d+)?[bm]", re.IGNORECASE)


def _prettify_word(word: str) -> str:
    """Normalize one display-name word: uppercase param counts, capitalize lowercase words."""
    if _PARAM_COUNT_WORD.fullmatch(word):
        return word.upper()
    if word.isalpha() and word.islower():
        return word.capitalize()
    return word


def clean_display_name(repo_id: str) -> str:
    """Derive a human-friendly display name from a HuggingFace repo ID.

    Examples:
        "Qwen/Qwen2.5-7B-Instruct-GGUF"           -> "Qwen2.5 7B"
        "meta-llama/Meta-Llama-3-8B"              -> "Llama 3 8B"
        "unsloth/embeddinggemma-300m-qat-GGUF"    -> "Embeddinggemma 300M"
        "ggml-org/all-MiniLM-L6-v2-Embedding-Q8_0" -> "All MiniLM L6 v2"
    """
    name = repo_id.split("/")[-1]
    while True:
        stripped = _DISPLAY_NAME_NOISE.sub("", name)
        if stripped == name:
            break
        name = stripped
    name = _DISPLAY_NAME_META_PREFIX.sub("", name)
    name = name.replace("-", " ").strip()
    name = re.sub(r"\s+", " ", name)
    return " ".join(_prettify_word(w) for w in name.split(" "))


def download_task_name(ref: str) -> str:
    """Catalog display label for *ref*, matching ``CatalogModel.display_name``.

    Strips a trailing ``.gguf`` filename from native GGUF refs and runs
    :func:`clean_display_name` on the repo portion so the result is the
    exact string a queued or active DOWNLOAD task carries in
    ``Task.name``. Returns ``""`` for refs without an ``<owner>/<repo>``
    shape (empty, provider-prefixed without a slash, bare strings).
    """
    ref = canonical_ref(ref)
    if not ref or "/" not in ref:
        return ""
    # A ``.gguf`` ref needs ``<owner>/<repo>/<file>`` (two slashes) to be a valid
    # native ref; a one-slash ``<file>.gguf`` is malformed and has no repo label.
    if is_gguf_filename(ref) and not is_native_gguf_shape(ref):
        return ""
    # Every remaining ref has a ``<owner>/<repo>`` portion: a native ref keeps its
    # first two segments, a provider-prefixed/bare ref is returned unchanged.
    return clean_display_name(hf_repo_from_ref(ref))


def display_label_for_ref(ref: str) -> str:
    """Render any model ref as a short, human-friendly UI label.

    - Native HF ref (``<repo>/<file>.gguf``): cleaned repo name.
    - Provider-prefixed (``ollama/``, ``openai/`` ...): the part after the prefix.
    - Anything else: returned unchanged.

    A format qualifier such as ``#mlx`` never shows: the engine pill names the engine.
    """
    ref = without_format(canonical_ref(ref))
    if not ref:
        return ""
    if is_native_gguf_shape(ref):
        # hf_repo_from_ref keeps the first two segments, so a subdir-quant ref
        # (``unsloth/MiniMax-M2-GGUF/Q4_K_M/...gguf``) still yields the real repo.
        return clean_display_name(hf_repo_from_ref(ref))
    if "/" in ref:
        return ref.split("/", 1)[1]
    return ref


def agent_model_id(ref: str) -> str:
    """A clean, routable model id for agent configs, e.g. ``Qwen3-235B-A22B``.

    The display label with spaces folded to hyphens so it is a single token an
    agent can pin and send back as the ``model`` field. ``known_models.resolve``
    maps it back to the ref when it is unambiguous, so the agent shows and routes
    this id instead of the full GGUF path. An absolute path has no clean form
    the lookup could map back, so it stays the id and the chat routes resolve it
    as the file it names.
    """
    if PurePosixPath(ref).is_absolute() or PureWindowsPath(ref).is_absolute():
        return ref
    fmt = model_format(ref)
    qualifier = "" if fmt is ModelFormat.GGUF else f"{FORMAT_SEPARATOR}{fmt}"
    return display_label_for_ref(ref).replace(" ", "-") + qualifier


def extract_quant(filename: str) -> str:
    """Extract the GGUF quantization label (e.g. ``Q4_K_M``) from a filename."""
    m = re.search(r"(Q\d[A-Z0-9_]*)", filename, re.IGNORECASE)
    return m.group(1).upper() if m else ""


QUANT_TIERS: dict[str, str] = {
    "Q2_K": "compact",
    "Q3_K_S": "compact",
    "Q3_K_M": "compact",
    "Q3_K_L": "compact",
    "Q4_K_S": "balanced",
    "Q4_K_M": "balanced",
    "Q4_0": "balanced",
    "Q5_K_S": "high quality",
    "Q5_K_M": "high quality",
    "Q6_K": "high quality",
    "Q8_0": "full precision",
    "F16": "unquantized",
    "F32": "unquantized",
}


def quant_tier(quant: str) -> str:
    """Map a quantization label to a human-readable quality tier."""
    if not quant:
        return "--"
    return QUANT_TIERS.get(quant, "--")


def derive_param_count(model: CatalogModel) -> str:
    """Parse the ``7B``-style param count from the display name; ``""`` if absent."""
    match = PARAM_COUNT_RE.search(model.display_name)
    return match.group(1) if match else ""


@dataclass(frozen=True)
class EnrichedModel:
    """A catalog model enriched with display metadata and install status."""

    hf_repo: str
    gguf_filename: str
    size_gb: float
    min_ram_gb: float
    description: str
    featured: bool
    downloads: int
    task: ModelTask
    display_name: str
    param_count: str
    quality_tier: str
    installed: bool
    source: ModelSource
    architecture: str
    compat: ModelCompat
    safety_stripped: bool
    formats: frozenset[ModelFormat]


def enrich_catalog(result: CatalogResult, installed_refs: set[str]) -> list[EnrichedModel]:
    """Enrich catalog models with display names, quality tiers, and install status.

    *installed_refs* contains the ``hf_repo/filename`` refs returned by
    ``model_manager.list_installed()``. A repo is considered installed
    when at least one of its quants has a manifest in the row's own format.
    """
    keys = installed_keys(installed_refs)
    enriched: list[EnrichedModel] = []
    for m in result.models:
        enriched.append(
            EnrichedModel(
                hf_repo=m.hf_repo,
                gguf_filename=m.gguf_filename,
                size_gb=m.size_gb,
                min_ram_gb=m.min_ram_gb,
                description=m.description,
                featured=m.featured,
                downloads=m.downloads,
                task=m.task,
                display_name=m.display_name,
                param_count=derive_param_count(m),
                quality_tier=quant_tier(extract_quant(m.gguf_filename)),
                installed=(m.hf_repo, m.format) in keys,
                source=ModelSource.NATIVE,
                architecture=m.architecture,
                compat=m.compat,
                safety_stripped=m.safety_stripped,
                formats=m.formats,
            )
        )
    return enriched
