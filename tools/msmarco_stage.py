#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["ir_datasets"]
# ///
"""Write the ``msmarco-passage`` collection as one file per passage.

Each passage goes to ``<target>/<bucket>/<id>.txt``. The bucket is the passage id
divided by 1,000 (whole number), padded to five digits.

    uv run tools/msmarco_stage.py <target>
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

BUCKET_SIZE = 1000
DATASET = "msmarco-passage"


class Passage(Protocol):
    """A collection record: the passage id and its text."""

    doc_id: str
    text: str


def passage_path(target: Path, doc_id: str) -> Path:
    """The file for passage *doc_id* under *target*."""
    bucket = f"{int(doc_id) // BUCKET_SIZE:05d}"
    return target / bucket / f"{doc_id}.txt"


def stage(docs: Iterable[Passage], target: Path) -> int:
    """Write every passage in *docs* under *target* and return the file count."""
    count = 0
    for doc in docs:
        path = passage_path(target, doc.doc_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(doc.text, encoding="utf-8")
        count += 1
    return count


def load_dataset(name: str) -> Any:
    """The ir_datasets dataset called *name*."""
    import ir_datasets

    return ir_datasets.load(name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", type=Path, help="Folder that receives the buckets")
    args = parser.parse_args(argv)

    count = stage(load_dataset(DATASET).docs_iter(), args.target)
    print(f"{count} files written to {args.target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
