"""Model catalog. Discovers available GGUF models from HuggingFace.

Two levels:
1. Picks. The most popular models of each parameter tier, fetched live
2. HF API models. Fetched from HuggingFace API, paginated and filterable

The combined catalog puts picks first, then HF results.
"""

from lilbee.catalog.download import (
    DownloadConfig,
    disk_shortfall,
    download_mmproj,
    download_model,
    resolve_filename,
)
from lilbee.catalog.download_progress import ProgressCallback, make_download_callback
from lilbee.catalog.families import get_families
from lilbee.catalog.formatting import (
    PARAM_COUNT_RE,
    QUANT_TIERS,
    EnrichedModel,
    agent_model_id,
    clean_display_name,
    display_label_for_ref,
    enrich_catalog,
    extract_quant,
    quant_tier,
)
from lilbee.catalog.models import (
    CatalogModel,
    CatalogResult,
    DownloadProgress,
    ModelFamily,
    ModelVariant,
    PageWindow,
    page_window,
)
from lilbee.catalog.picks import (
    find_pick,
    get_picks,
    picks_for,
    reset_picks,
)
from lilbee.catalog.query import (
    build_adhoc_entry,
    get_catalog,
    is_rerank_ref,
    listed_models,
    resolve_pull_target,
    size_bucket,
    with_hub_data,
)
from lilbee.catalog.refs import DEFAULT_MMPROJ_PATTERN

__all__ = [
    "DEFAULT_MMPROJ_PATTERN",
    "PARAM_COUNT_RE",
    "QUANT_TIERS",
    "CatalogModel",
    "CatalogResult",
    "DownloadConfig",
    "DownloadProgress",
    "EnrichedModel",
    "ModelFamily",
    "ModelVariant",
    "PageWindow",
    "ProgressCallback",
    "agent_model_id",
    "build_adhoc_entry",
    "clean_display_name",
    "disk_shortfall",
    "display_label_for_ref",
    "download_mmproj",
    "download_model",
    "enrich_catalog",
    "extract_quant",
    "find_pick",
    "get_catalog",
    "get_families",
    "get_picks",
    "is_rerank_ref",
    "listed_models",
    "make_download_callback",
    "page_window",
    "picks_for",
    "quant_tier",
    "reset_picks",
    "resolve_filename",
    "resolve_pull_target",
    "size_bucket",
    "with_hub_data",
]
