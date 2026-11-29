"""Second process of the cross-process mention test: write one source while the rebuild extracts."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from lilbee.core.config import cfg
from lilbee.data.store import Store

_WAIT_S = 60.0


def _wait_for(path: Path) -> None:
    deadline = time.monotonic() + _WAIT_S
    while not path.exists():
        if time.monotonic() > deadline:
            sys.exit(f"timed out waiting for {path.name}")
        time.sleep(0.02)


def main(lancedb_dir: str, barrier_dir: str, action: str) -> None:
    barrier = Path(barrier_dir)
    store = Store(cfg.model_copy(update={"lancedb_dir": Path(lancedb_dir)}))
    _wait_for(barrier / "extracting")
    rows = []
    if action == "write":
        rows = [
            {
                "slug": "other-process",
                "label": "Other Process",
                "kind": "entity",
                "type_hint": "ORG",
                "source": "doc1.md",
                "mention_count": 3,
                "chunk_indices": [0],
            }
        ]
    store.replace_wiki_mentions_for_source("doc1.md", rows)
    (barrier / "written").touch()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
