"""Where a cited source lives on disk, by the source type of its row."""

from __future__ import annotations

from pathlib import Path

from lilbee.app.services import get_services
from lilbee.core.config import active_config
from lilbee.data.ingest.discovery import resolve_source_path_checked, wiki_page_paths


def cited_wiki_page(source: str) -> Path | None:
    """The page file of *source* when a source row of the wiki type holds it, else None.

    A key outside the wiki folder reads nothing, so a document never starts the
    services. The row's type decides: a document named like a page is not one.
    """
    config = active_config()
    if not source.startswith(f"{config.wiki_dir}/"):
        return None
    return wiki_page_paths([source], get_services().store, config).get(source)


def cited_source_path_checked(source: str) -> Path | None:
    """The file of *source*, in the wiki folder for a wiki page and else as a document.

    None when the path escapes its root.
    """
    page = cited_wiki_page(source)
    return page if page is not None else resolve_source_path_checked(source)
