#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["ir_datasets", "ir_measures"]
# ///
"""Run the ``msmarco-passage/dev/small`` queries through ``lilbee --json search``.

Writes one gzip TREC run file per arm into the output folder: ``run.vec.trec.gz``
for the dense arm (``vec:`` prefix) and ``run.rerank.trec.gz`` for the full
pipeline. Run it inside the knowledge base folder. ``--score`` prints MRR@10 of
each run, computed by ir_measures.

    uv run tools/msmarco_run.py <out-dir> [--limit N] [--score]
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

DATASET = "msmarco-passage/dev/small"
TOP_K = 100


class Arm(NamedTuple):
    """One run: its name, the prefix put before each query and the field that ranks it."""

    name: str
    prefix: str
    score_field: str


ARMS = (Arm("vec", "vec: ", "score"), Arm("rerank", "", "rerank_score"))

Searcher = Callable[[str], list[dict[str, Any]]]


def passage_id(source: str) -> str:
    """The passage id in a result's ``source``: the file name without its folder or extension."""
    return Path(source).stem


def row_score(result: dict[str, Any], field: str) -> float:
    """The ranking score of a result: *field* when the row has it, else the fused ``score``."""
    return result[field] if field in result else result["score"]


def run_lines(query_id: str, results: Sequence[dict[str, Any]], arm: Arm) -> list[str]:
    """TREC run lines for one query, best score first. A passage keeps its best chunk only."""
    ranked = sorted(results, key=lambda r: row_score(r, arm.score_field), reverse=True)
    lines: list[str] = []
    seen: set[str] = set()
    for result in ranked:
        pid = passage_id(result["source"])
        if pid in seen:
            continue
        seen.add(pid)
        score = row_score(result, arm.score_field)
        lines.append(f"{query_id} Q0 {pid} {len(lines) + 1} {score:.6f} {arm.name}")
    return lines


def lilbee_search(query: str) -> list[dict[str, Any]]:
    """The ``results`` of ``lilbee --json search`` for *query*, at the top 100."""
    proc = subprocess.run(
        ["lilbee", "--json", "search", query, "--top-k", str(TOP_K)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return json.loads(proc.stdout)["results"]


def write_run(queries: Iterable[Any], arm: Arm, searcher: Searcher, out_dir: Path) -> Path:
    """Write the gzip run file of *arm* into *out_dir* and return its path."""
    path = out_dir / f"run.{arm.name}.trec.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for query in queries:
            for line in run_lines(query.query_id, searcher(arm.prefix + query.text), arm):
                fh.write(line + "\n")
    return path


def score_mrr10(run_path: Path, qrels: Iterable[Any]) -> float:
    """MRR@10 of the gzip run file, scored by ir_measures."""
    import ir_measures
    from ir_measures import RR

    with gzip.open(run_path, "rt", encoding="utf-8") as fh:
        run = list(ir_measures.read_trec_run(fh))
    return ir_measures.calc_aggregate([RR @ 10], qrels, run)[RR @ 10]


def load_dataset(name: str) -> Any:
    """The ir_datasets dataset called *name*."""
    import ir_datasets

    return ir_datasets.load(name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path, help="Folder that receives the run files")
    parser.add_argument("--limit", type=int, default=None, help="Use the first N queries only")
    parser.add_argument("--score", action="store_true", help="Print MRR@10 of each run")
    args = parser.parse_args(argv)

    dataset = load_dataset(DATASET)
    queries = list(dataset.queries_iter())[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        path = write_run(queries, arm, lilbee_search, args.out_dir)
        print(f"{path}")
        if args.score:
            ids = {q.query_id for q in queries}
            qrels = [r for r in dataset.qrels_iter() if r.query_id in ids]
            print(f"{arm.name} MRR@10 {score_mrr10(path, qrels):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
