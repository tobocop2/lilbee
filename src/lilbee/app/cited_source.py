"""Where a cited source lives on disk, by the source type of its row."""

from __future__ import annotations

from pathlib import Path

from lilbee.app.services import get_services
from lilbee.core.config import active_config
from lilbee.data.ingest.discovery import resolve_source_path_checked, wiki_page_paths
from lilbee.data.store import SourceType


def cited_wiki_lookup(source: str, source_type: SourceType | None = None) -> dict[str, Path | None]:
    """``{source: page file}`` when a source row of the wiki type holds *source*, else empty.

    The page is None when it climbs out of the wiki folder. A key outside the wiki
    folder reads nothing, so a document never starts the services. A *source_type* of
    document reads nothing either; None asks the store by the name alone.
    """
    config = active_config()
    if source_type == SourceType.DOCUMENT or not source.startswith(f"{config.wiki_dir}/"):
        return {}
    return wiki_page_paths([source], get_services().store, config)


def cited_source_path_checked(source: str, source_type: SourceType | None = None) -> Path | None:
    """The file of *source*, in the wiki folder for a wiki page and else as a document.

    None when the path escapes its root. A wiki row under the wiki folder never falls back
    to the documents folder. A key outside the wiki folder is a document key: wiki pages
    are stored under the wiki folder, and the lookup skips the store for any other key.
    """
    wiki = cited_wiki_lookup(source, source_type)
    return wiki[source] if source in wiki else resolve_source_path_checked(source)
