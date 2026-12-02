#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["ir_datasets", "ir_measures"]
# ///
"""Run a query set through ``lilbee --json search`` and write TREC run files.

Writes one gzip TREC run file per arm into the output folder: ``run.vec.trec.gz``
for the dense arm (``vec:`` prefix) and ``run.rerank.trec.gz`` for the full
pipeline. Run it inside the knowledge base folder. ``--score`` prints MRR@10 of
each run, computed by ir_measures.

Without ``--queries`` the queries are those of ``msmarco-passage/dev/small`` and a
document id is the file name without its folder or extension. With ``--queries``
(a tab-separated ``id<TAB>text`` file) and ``--qrels`` (a TREC qrels file) the run
uses those files and a document id is the file path under the documents folder,
as ``tools/profile_stage.py`` writes it.

    uv run tools/msmarco_run.py <out-dir> [--limit N] [--score]
    uv run tools/msmarco_run.py <out-dir> --queries queries.tsv --qrels qrels.tsv
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

DATASET = "msmarco-passage/dev/small"
TOP_K = 100


class Arm(NamedTuple):
    """One run: its name and the prefix put before each query."""

    name: str
    prefix: str


ARMS = (Arm("vec", "vec: "), Arm("rerank", ""))

Searcher = Callable[[str], list[dict[str, Any]]]
DocIdOf = Callable[[str], str]


class Query(NamedTuple):
    """One query of a query file: its id and its text."""

    query_id: str
    text: str


def passage_id(source: str) -> str:
    """The passage id in a result's ``source``: the file name without its folder or extension."""
    return Path(source).stem


def path_id(source: str) -> str:
    """The document id in a result's ``source``: the file path under the documents folder."""
    return source


def run_lines(
    query_id: str,
    results: Sequence[dict[str, Any]],
    run_name: str,
    doc_id_of: DocIdOf = passage_id,
) -> list[str]:
    """TREC run lines for one query, in the order search returned them.

    Scorers sort by the score column, so the score is 1/rank: strictly decreasing, and the
    rerank pool and the rows after it share one scale. A passage keeps its first row only.
    """
    lines: list[str] = []
    seen: set[str] = set()
    for result in results:
        pid = doc_id_of(result["source"])
        if pid in seen:
            continue
        seen.add(pid)
        rank = len(lines) + 1
        lines.append(f"{query_id} Q0 {pid} {rank} {1 / rank:.6f} {run_name}")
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


def write_run(
    queries: Iterable[Any],
    arm: Arm,
    searcher: Searcher,
    out_dir: Path,
    doc_id_of: DocIdOf = passage_id,
) -> Path:
    """Write the gzip run file of *arm* into *out_dir* and return its path."""
    path = out_dir / f"run.{arm.name}.trec.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for query in queries:
            results = searcher(arm.prefix + query.text)
            for line in run_lines(query.query_id, results, arm.name, doc_id_of):
                fh.write(line + "\n")
    return path


def read_queries(path: Path) -> list[Query]:
    """The queries of a ``id<TAB>text`` file; a line without a tab or a repeated id is an error."""
    queries: list[Query] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        query_id, tab, text = line.partition("\t")
        if not tab or not query_id or not text.strip():
            raise ValueError(f"{path}:{number}: expected 'id<TAB>text'")
        if query_id in seen:
            raise ValueError(f"{path}:{number}: query id {query_id!r} appears twice")
        seen.add(query_id)
        queries.append(Query(query_id, text))
    return queries


def read_qrels(path: Path) -> list[Any]:
    """The judgments of a TREC qrels file, read by ir_measures."""
    import ir_measures

    return list(ir_measures.read_trec_qrels(str(path)))


def check_join(run_path: Path, qrels: Iterable[Any]) -> None:
    """Refuse a run in which no judged document is among the found documents."""
    with gzip.open(run_path, "rt", encoding="utf-8") as fh:
        found = {line.split()[2] for line in fh}
    judged = {rel.doc_id for rel in qrels}
    if judged and not judged & found:
        raise ValueError(
            f"none of the {len(judged)} judged documents is among the search results. "
            "The documents folder must hold the staged files at the same paths: copy the "
            "contents of staged/ into it and run `lilbee sync`. Do not `lilbee add` the "
            "staged folder, which prefixes every source with its name."
        )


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
    parser.add_argument("--queries", type=Path, help="Tab-separated id and text, one query a line")
    parser.add_argument("--qrels", type=Path, help="TREC qrels file for the queries")
    args = parser.parse_args(argv)
    if (args.queries is None) != (args.qrels is None):
        parser.error("--queries and --qrels go together")

    if args.queries is None:
        dataset = load_dataset(DATASET)
        all_queries: list[Any] = list(dataset.queries_iter())
        all_qrels: Callable[[], Iterable[Any]] = dataset.qrels_iter
        doc_id_of = passage_id
        join_check = False
    else:
        all_queries = read_queries(args.queries)
        all_qrels = partial(read_qrels, args.qrels)
        doc_id_of = path_id
        join_check = True
    queries = all_queries[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        path = write_run(queries, arm, lilbee_search, args.out_dir, doc_id_of)
        print(f"{path}")
        ids = {q.query_id for q in queries}
        if join_check:
            try:
                check_join(path, [r for r in all_qrels() if r.query_id in ids])
            except ValueError as exc:
                parser.exit(1, f"error: {exc}\n")
        if args.score:
            qrels = [r for r in all_qrels() if r.query_id in ids]
            print(f"{arm.name} MRR@10 {score_mrr10(path, qrels):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
