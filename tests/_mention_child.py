"""Second process of the cross-process mention test: it changes a source mid-rebuild."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path

from lilbee.core.config import cfg
from lilbee.data.store import SourceType, Store

_WAIT_S = 60.0


def _wait_for(path: Path) -> None:
    deadline = time.monotonic() + _WAIT_S
    while not path.exists():
        if time.monotonic() > deadline:
            sys.exit(f"timed out waiting for {path.name}")
        time.sleep(0.02)


def _mention(slug: str, count: int, indices: list[int]) -> dict:
    return {
        "slug": slug,
        "label": slug.title(),
        "kind": "entity",
        "type_hint": "ORG",
        "source": "doc1.md",
        "mention_count": count,
        "chunk_indices": indices,
    }


def _write(store: Store) -> None:
    store.replace_wiki_mentions_for_source("doc1.md", [_mention("other-process", 3, [0])])


def _empty(store: Store) -> None:
    store.replace_wiki_mentions_for_source("doc1.md", [])


def _rewrite_count(store: Store) -> None:
    store.replace_wiki_mentions_for_source("doc1.md", [_mention("old1", 7, [0])])


def _rewrite_indices(store: Store) -> None:
    store.replace_wiki_mentions_for_source("doc1.md", [_mention("old1", 2, [3])])


def _delete(store: Store) -> None:
    store.delete_by_source("doc3.md", SourceType.DOCUMENT)
    store.delete_source("doc3.md")


def _wipe(store: Store) -> None:
    assert store.delete_all_wiki_rows() is True


ACTIONS: dict[str, Callable[[Store], None]] = {
    "wipe": _wipe,
    "write": _write,
    "empty": _empty,
    "rewrite-count": _rewrite_count,
    "rewrite-indices": _rewrite_indices,
    "delete": _delete,
}


def main(lancedb_dir: str, barrier_dir: str, action: str) -> None:
    barrier = Path(barrier_dir)
    store = Store(cfg.model_copy(update={"lancedb_dir": Path(lancedb_dir)}))
    _wait_for(barrier / "extracting")
    ACTIONS[action](store)
    (barrier / "written").touch()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
