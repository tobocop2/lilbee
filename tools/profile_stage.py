#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["ir_datasets", "pyarrow", "pillow", "reportlab"]
# ///
"""Stage a public retrieval set as files plus ``queries.tsv`` and ``qrels.tsv``.

One corpus gives the documents for one built-in profile. Under ``<root>``:
``staged/`` holds the document files, ``queries.tsv`` holds ``id<TAB>text`` lines,
``qrels.tsv`` holds TREC qrels (``query 0 document relevance``) and ``strata.tsv`` holds
``id<TAB>stratum`` for a per-stratum score. A document id in a qrel is the file path
under ``staged/``, which is the ``source`` that ``lilbee --json search`` reports and the
id that ``tools/msmarco_run.py --queries --qrels`` reads. ``<root>/cache`` holds the
downloads and stays out of the knowledge base.

    code             SWE-bench Lite: repositories at each issue base commit, a bug report is the query
    papers           QASPER: arXiv PDFs, a question is the query, its own paper is the answer
    scanned          ViDoRe V3 pages as image-only PDFs among UCSF scans, human queries
    scanned-badtext  the same pages with a wrong hidden text layer
    notes            MS MARCO Document as .md, TREC DL 2019 and 2020 and dev queries (a proxy)

    uv run tools/profile_stage.py <corpus> <root>
"""

from __future__ import annotations

import argparse
import http.client
import io
import json
import random
import re
import shutil
import string
import subprocess
import tarfile
import textwrap
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from enum import StrEnum
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

SWE_LITE_REPO = "princeton-nlp/SWE-bench_Lite"
SWE_LITE_FILE = "data/test-00000-of-00001.parquet"
CODE_REPOS = ("matplotlib/matplotlib", "sphinx-doc/sphinx", "scikit-learn/scikit-learn")
QASPER_URLS = (
    "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
    "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz",
)
ARXIV_PDF_URL = "https://arxiv.org/pdf/{paper_id}"
HF_FILE_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
HF_API_URL = "https://huggingface.co/api/datasets/{repo}"
V3_REPO = "vidore/vidore_v3_{subset}"
UCSF_REPO = "vidore/docvqa_test_subsampled"
UCSF_FILE = "data/test-00000-of-00001.parquet"
NOTES_DOCS = "msmarco-document"
NOTES_QUERY_SETS = (
    ("dl2019", "msmarco-document/trec-dl-2019/judged"),
    ("dl2020", "msmarco-document/trec-dl-2020/judged"),
)
NOTES_DEV_SET = ("dev", "msmarco-document/dev")

USER_AGENT = "profile-stage/1 (research data staging)"
TIMEOUT_S = 120
DOWNLOAD_TRIES = 3
ARXIV_TRIES = 5
ARXIV_BACKOFF_S = 5.0
SCAN_DPI = 200
GARBLE_RATE = 0.4
HIDDEN_FONT = "Helvetica"
HIDDEN_FONT_SIZE = 8
HIDDEN_MARGIN = 20
HIDDEN_LINE_CHARS = 100
FLOAT_MARK = "FLOAT SELECTED"
SPACE = re.compile(r"\s+")
COMMIT_ID = re.compile(r"[0-9a-f]{40}")
GOLD_FILE = re.compile(r"^diff --git a/(\S+) b/", re.MULTILINE)


class Corpus(StrEnum):
    """The sets this tool stages."""

    CODE = "code"
    PAPERS = "papers"
    SCANNED = "scanned"
    SCANNED_BADTEXT = "scanned-badtext"
    NOTES = "notes"


class Query(NamedTuple):
    """One query: its id and its text."""

    query_id: str
    text: str


class Qrel(NamedTuple):
    """One judgment: the document is the file path under ``staged/``."""

    query_id: str
    doc: str
    relevance: int


class Judgments(NamedTuple):
    """What a loader returns once its documents are written."""

    queries: list[Query]
    qrels: list[Qrel]
    strata: dict[str, str]


class Options(NamedTuple):
    """Sizes and sources; a corpus reads the fields that concern it."""

    seed: int = 0
    max_papers: int = 1000
    max_pages: int = 500
    dev_queries: int = 1000
    distractors: int = 10_000
    v3_subset: str = "computer_science"
    clone_base: str = "https://github.com/"
    pause_s: float = 3.0


class Context(NamedTuple):
    """What a loader gets: the options, a cache folder and the one way to write a document."""

    opts: Options
    cache: Path
    write: Callable[[str, bytes], None]


Loader = Callable[[Context], Judgments]


def collapse(text: str) -> str:
    """*text* on one line: every run of whitespace becomes one space."""
    return SPACE.sub(" ", text).strip()


def safe_name(path: str) -> str:
    """A file path with no whitespace, which a qrels line cannot hold."""
    return SPACE.sub("_", path)


def open_url(url: str) -> Any:
    """An open HTTPS response for *url*."""
    if not url.startswith("https://"):
        raise ValueError(f"only https URLs are fetched: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=TIMEOUT_S)


def download(url: str, dest: Path) -> Path:
    """Save *url* at *dest* unless it is there, and retry a failed transfer."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, DOWNLOAD_TRIES + 1):
        try:
            with open_url(url) as src, part.open("wb") as out:
                shutil.copyfileobj(src, out)
            break
        except (urllib.error.URLError, TimeoutError):
            if attempt == DOWNLOAD_TRIES:
                raise
            time.sleep(attempt)
    part.replace(dest)
    return dest


def cached_download(url: str, cache: Path) -> Path:
    """Save the file at *url* in the cache under its own name."""
    return download(url, cache / url.rsplit("/", 1)[-1])


def fetch_arxiv_pdf(paper_id: str) -> bytes | None:
    """The arXiv PDF of *paper_id*, or None when arXiv has no PDF for it.

    HTTP 429, a server error and a dropped connection are retried with a growing
    wait. If they last, the error is raised: a limit must not read as "no PDF".
    """
    url = ARXIV_PDF_URL.format(paper_id=paper_id)
    for attempt in range(1, ARXIV_TRIES + 1):
        try:
            with open_url(url) as response:
                data: bytes = response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code != 429 and exc.code < 500:
                raise
            if attempt == ARXIV_TRIES:
                raise
        except (OSError, http.client.HTTPException):
            if attempt == ARXIV_TRIES:
                raise
        else:
            return data if data.startswith(b"%PDF") else None
        time.sleep(ARXIV_BACKOFF_S * 2 ** (attempt - 1))
    raise AssertionError("unreachable")


def cached_arxiv_pdf(ctx: Context, paper_id: str) -> bytes | None:
    """The arXiv PDF of *paper_id*, from the cache when an earlier run fetched it."""
    path = ctx.cache / "arxiv" / f"{paper_id}.pdf"
    if path.exists():
        return path.read_bytes()
    time.sleep(ctx.opts.pause_s)
    data = fetch_arxiv_pdf(paper_id)
    if data is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(data)
        part.replace(path)
    return data


def hf_files(repo: str) -> list[str]:
    """The file paths of the Hugging Face dataset *repo*."""
    with open_url(HF_API_URL.format(repo=repo)) as response:
        return [item["rfilename"] for item in json.load(response)["siblings"]]


def hf_download(repo: str, path: str, cache: Path) -> Path:
    """Save one file of the dataset *repo* into the cache and return its path."""
    dest = cache / repo.replace("/", "__") / path
    return download(HF_FILE_URL.format(repo=repo, path=path), dest)


def load_dataset(name: str) -> Any:
    """The ir_datasets dataset called *name*."""
    import ir_datasets

    return ir_datasets.load(name)


def parquet_rows(path: Path, batch_size: int = 16) -> Iterator[dict[str, Any]]:
    """The rows of a parquet file, a few at a time so a page image never piles up."""
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
        yield from batch.to_pylist()


def image_pdf(image: bytes, hidden_text: str | None) -> bytes:
    """A one-page PDF holding *image* and, when given, *hidden_text* as an invisible layer."""
    from PIL import Image
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    with Image.open(io.BytesIO(image)) as picture:
        width, height = (side * 72 / SCAN_DPI for side in picture.size)
    out = io.BytesIO()
    page = canvas.Canvas(out, pagesize=(width, height), invariant=True, pageCompression=0)
    page.drawImage(ImageReader(io.BytesIO(image)), 0, 0, width, height)
    if hidden_text:
        leading = HIDDEN_FONT_SIZE + 2
        layer = page.beginText(HIDDEN_MARGIN, height - HIDDEN_MARGIN)
        layer.setTextRenderMode(3)
        layer.setFont(HIDDEN_FONT, HIDDEN_FONT_SIZE, leading)
        room = max(int((height - 2 * HIDDEN_MARGIN) / leading), 1)
        for line in hidden_lines(hidden_text)[:room]:
            layer.textLine(line)
        page.drawText(layer)
    page.showPage()
    page.save()
    return out.getvalue()


def hidden_lines(text: str) -> list[str]:
    """*text* as lines of at most 100 characters that the PDF base font can encode."""
    latin = text.encode("latin-1", "replace").decode("latin-1")
    lines: list[str] = []
    for paragraph in latin.splitlines():
        lines.extend(textwrap.wrap(paragraph, HIDDEN_LINE_CHARS) or [""])
    return lines


def garble(text: str, rng: random.Random) -> str:
    """*text* with 40 percent of its letters and digits replaced by random letters."""
    return "".join(
        rng.choice(string.ascii_lowercase) if ch.isalnum() and rng.random() < GARBLE_RATE else ch
        for ch in text
    )


def gold_files(patch: str) -> list[str]:
    """The files a patch changes, in order and without repeats."""
    return list(dict.fromkeys(safe_name(path) for path in GOLD_FILE.findall(patch)))


def clone_repo(ctx: Context, repo: str) -> Path:
    """A bare clone of *repo* in the cache; an existing clone is reused."""
    dest = ctx.cache / "clones" / repo.replace("/", "__")
    if not dest.exists():
        url = f"{ctx.opts.clone_base}{repo}.git"
        subprocess.run(["git", "clone", "--quiet", "--bare", url, str(dest)], check=True)
    return dest


def archive_files(clone: Path, commit: str) -> Iterator[tuple[str, bytes]]:
    """Every regular file of *clone* at *commit* as a path and its bytes."""
    if not COMMIT_ID.fullmatch(commit):
        raise ValueError(f"not a full commit id: {commit!r}")
    proc = subprocess.run(
        ["git", "-C", str(clone), "archive", "--format=tar", commit],
        check=True,
        capture_output=True,
    )
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tar:
        for member in tar:
            handle = tar.extractfile(member) if member.isfile() else None
            if handle is not None:
                yield safe_name(member.name), handle.read()


def checkout_label(repo: str, version: str, commit: str) -> str:
    """The folder of one checkout, such as ``matplotlib__matplotlib-3.5-1a2b3c4d``."""
    return f"{repo.replace('/', '__')}-{version}-{commit[:8]}"


def load_code(ctx: Context) -> Judgments:
    """SWE-bench Lite instances of three repositories, each at its issue's base commit."""
    path = hf_download(SWE_LITE_REPO, SWE_LITE_FILE, ctx.cache)
    rows = [row for row in parquet_rows(path) if row["repo"] in CODE_REPOS]
    checkouts: dict[tuple[str, str, str], set[str]] = {}
    for repo, version, commit in sorted(
        {(r["repo"], r["version"], r["base_commit"]) for r in rows}
    ):
        label = checkout_label(repo, version, commit)
        files: set[str] = set()
        for name, data in archive_files(clone_repo(ctx, repo), commit):
            ctx.write(f"{label}/{name}", data)
            files.add(name)
        checkouts[(repo, version, commit)] = files
    queries: list[Query] = []
    qrels: list[Qrel] = []
    strata: dict[str, str] = {}
    for row in rows:
        gold = gold_files(row["patch"])
        key = (row["repo"], row["version"], row["base_commit"])
        if not gold or not all(name in checkouts[key] for name in gold):
            continue
        label = checkout_label(*key)
        queries.append(Query(row["instance_id"], collapse(row["problem_statement"])))
        qrels.extend(Qrel(row["instance_id"], f"{label}/{name}", 1) for name in gold)
        strata[row["instance_id"]] = row["repo"]
    print(f"code: {len(queries)} of {len(rows)} instances have every gold file at the checkout")
    return Judgments(queries, qrels, strata)


class Question(NamedTuple):
    """A QASPER question that a human answered with evidence."""

    paper_id: str
    query_id: str
    text: str
    stratum: str


def evidence_kind(evidence: str) -> str:
    """``text``, ``table`` or ``figure``: what one QASPER evidence string points at."""
    if not evidence.startswith(FLOAT_MARK):
        return "text"
    caption = evidence.removeprefix(FLOAT_MARK).lstrip(": ")
    return "table" if caption.startswith("Table") else "figure"


def question_stratum(answers: Sequence[dict[str, Any]]) -> str | None:
    """The evidence stratum of a question, or None when no annotator gave evidence."""
    kinds = {
        evidence_kind(text)
        for answer in answers
        if not answer["answer"]["unanswerable"]
        for text in answer["answer"]["evidence"]
        if text.strip()
    }
    if not kinds:
        return None
    return kinds.pop() if len(kinds) == 1 else "mixed"


def qasper_questions(papers: dict[str, dict[str, Any]]) -> list[Question]:
    """The questions of *papers* that carry evidence, with their stratum."""
    questions: list[Question] = []
    for paper_id, paper in papers.items():
        for qa in paper["qas"]:
            stratum = question_stratum(qa["answers"])
            if stratum is not None:
                questions.append(Question(paper_id, qa["question_id"], qa["question"], stratum))
    return questions


def qasper_papers(cache: Path) -> dict[str, dict[str, Any]]:
    """Every QASPER paper by arXiv id, from the train, dev and test files."""
    papers: dict[str, dict[str, Any]] = {}
    for url in QASPER_URLS:
        with tarfile.open(cached_download(url, cache)) as tar:
            for member in tar:
                handle = tar.extractfile(member) if member.name.endswith(".json") else None
                if handle is not None:
                    papers.update(json.load(handle))
    return papers


def load_papers(ctx: Context) -> Judgments:
    """QASPER papers as arXiv PDFs; a question's answer is its own paper."""
    questions = qasper_questions(qasper_papers(ctx.cache))
    ids = sorted({q.paper_id for q in questions})
    random.Random(ctx.opts.seed).shuffle(ids)
    kept: set[str] = set()
    for paper_id in ids:
        if len(kept) >= ctx.opts.max_papers:
            break
        data = cached_arxiv_pdf(ctx, paper_id)
        if data is not None:
            ctx.write(f"{paper_id}.pdf", data)
            kept.add(paper_id)
    chosen = [q for q in questions if q.paper_id in kept]
    print(f"papers: {len(kept)} of {len(ids)} PDFs fetched, {len(chosen)} questions")
    return Judgments(
        [Query(q.query_id, collapse(q.text)) for q in chosen],
        [Qrel(q.query_id, f"{q.paper_id}.pdf", 1) for q in chosen],
        {q.query_id: q.stratum for q in chosen},
    )


def human_english_queries(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The ViDoRe V3 queries that a person wrote, in English."""
    return [r for r in rows if r["query_generator"] == "human" and r["language"] == "english"]


def page_name(row: dict[str, Any]) -> str:
    """The file path of one ViDoRe V3 page."""
    return f"{row['doc_id']}/p{row['page_number_in_doc']:04d}.pdf"


def write_v3_pages(
    ctx: Context, shards: Sequence[Path], relevant: set[int], hidden_text: bool
) -> dict[int, str]:
    """Write the relevant pages and the first others up to the page limit; map id to file."""
    names: dict[int, str] = {}
    spare = max(ctx.opts.max_pages - len(relevant), 0)
    for shard in shards:
        for row in parquet_rows(shard, batch_size=4):
            corpus_id = row["corpus_id"]
            if corpus_id not in relevant:
                if spare == 0:
                    continue
                spare -= 1
            rng = random.Random(f"{ctx.opts.seed}:{corpus_id}")
            layer = garble(row["markdown"], rng) if hidden_text else None
            names[corpus_id] = page_name(row)
            ctx.write(names[corpus_id], image_pdf(row["image"]["bytes"], layer))
    return names


def write_ucsf_pages(ctx: Context) -> int:
    """Write the UCSF scans as image-only PDFs; return how many pages."""
    path = hf_download(UCSF_REPO, UCSF_FILE, ctx.cache)
    seen: set[str] = set()
    for row in parquet_rows(path, batch_size=4):
        name = f"ucsf/{row['image_filename']}-p{row['page']}.pdf"
        if name not in seen:
            seen.add(name)
            ctx.write(name, image_pdf(row["image"]["bytes"], None))
    return len(seen)


def load_scanned(ctx: Context, hidden_text: bool) -> Judgments:
    """ViDoRe V3 pages as scans among UCSF scans; the hidden layer is wrong or absent."""
    repo = V3_REPO.format(subset=ctx.opts.v3_subset)
    files = hf_files(repo)
    get = partial(hf_download, repo, cache=ctx.cache)
    queries = human_english_queries(parquet_rows(get(only_file(files, "queries/"))))
    wanted = {r["query_id"] for r in queries}
    qrels = [r for r in parquet_rows(get(only_file(files, "qrels/"))) if r["query_id"] in wanted]
    shards = [get(name) for name in sorted(f for f in files if f.startswith("corpus/"))]
    names = write_v3_pages(ctx, shards, {r["corpus_id"] for r in qrels}, hidden_text)
    scans = write_ucsf_pages(ctx)
    print(f"scanned: {len(names)} V3 pages, {scans} UCSF pages, {len(queries)} human queries")
    return Judgments(
        [Query(str(r["query_id"]), collapse(r["query"])) for r in queries],
        [
            Qrel(str(r["query_id"]), names[r["corpus_id"]], r["score"])
            for r in qrels
            if r["corpus_id"] in names
        ],
        {str(r["query_id"]): "+".join(sorted(r["content_type"])) or "none" for r in queries},
    )


def only_file(files: Sequence[str], prefix: str) -> str:
    """The single file of a dataset under *prefix*."""
    found = [name for name in files if name.startswith(prefix)]
    if len(found) != 1:
        raise ValueError(f"expected one file under {prefix}, found {found}")
    return found[0]


def select_docs(docs: Iterable[Any], keep: set[str], extra: int, seed: int) -> list[Any]:
    """Every doc whose id is in *keep*, plus a seeded random sample of *extra* other docs."""
    rng = random.Random(seed)
    kept: list[Any] = []
    pool: list[Any] = []
    seen = 0
    for doc in docs:
        if doc.doc_id in keep:
            kept.append(doc)
            continue
        seen += 1
        if len(pool) < extra:
            pool.append(doc)
        elif (slot := rng.randrange(seen)) < extra:
            pool[slot] = doc
    return kept + pool


def note_judgments(sets: Sequence[tuple[str, str, int | None]]) -> Judgments:
    """The queries and judgments of the named ir_datasets sets, at most *limit* queries each."""
    queries: list[Query] = []
    qrels: list[Qrel] = []
    strata: dict[str, str] = {}
    for stratum, name, limit in sets:
        dataset = load_dataset(name)
        judged: dict[str, list[Qrel]] = defaultdict(list)
        for rel in dataset.qrels_iter():
            judged[rel.query_id].append(Qrel(rel.query_id, f"{rel.doc_id}.md", rel.relevance))
        taken = [q for q in dataset.queries_iter() if q.query_id in judged][:limit]
        for query in taken:
            if query.query_id in strata:
                raise ValueError(f"query id {query.query_id} is in two sets")
            strata[query.query_id] = stratum
            queries.append(Query(query.query_id, collapse(query.text)))
            qrels.extend(judged[query.query_id])
    return Judgments(queries, qrels, strata)


def load_notes(ctx: Context) -> Judgments:
    """MS MARCO Document files with TREC DL 2019, 2020 and dev queries; a proxy for notes."""
    sets = [(*s, None) for s in NOTES_QUERY_SETS] + [(*NOTES_DEV_SET, ctx.opts.dev_queries)]
    judgments = note_judgments(sets)
    keep = {q.doc.removesuffix(".md") for q in judgments.qrels}
    chosen = select_docs(
        load_dataset(NOTES_DOCS).docs_iter(), keep, ctx.opts.distractors, ctx.opts.seed
    )
    for doc in chosen:
        title = f"# {collapse(doc.title)}\n\n" if doc.title.strip() else ""
        ctx.write(f"{doc.doc_id}.md", f"{title}{doc.body}\n".encode())
    print(f"notes: {len(chosen)} documents, {len(keep)} judged")
    return judgments


LOADERS: dict[Corpus, Loader] = {
    Corpus.CODE: load_code,
    Corpus.PAPERS: load_papers,
    Corpus.SCANNED: partial(load_scanned, hidden_text=False),
    Corpus.SCANNED_BADTEXT: partial(load_scanned, hidden_text=True),
    Corpus.NOTES: load_notes,
}


def consistent(judgments: Judgments, written: set[str]) -> Judgments:
    """Keep the judgments of staged documents, and the queries that keep a relevant one."""
    qrels = [q for q in judgments.qrels if q.doc in written]
    relevant = {q.query_id for q in qrels if q.relevance > 0}
    return Judgments(
        [q for q in judgments.queries if q.query_id in relevant],
        [q for q in qrels if q.query_id in relevant],
        {k: v for k, v in judgments.strata.items() if k in relevant},
    )


def write_judgments(root: Path, judgments: Judgments) -> None:
    """Write ``queries.tsv``, ``qrels.tsv`` and ``strata.tsv`` under *root*."""
    for query in judgments.queries:
        if not query.query_id or SPACE.search(query.query_id):
            raise ValueError(f"query id {query.query_id!r} holds whitespace or is empty")
    lines = {
        "queries.tsv": [f"{q.query_id}\t{q.text}" for q in judgments.queries],
        "qrels.tsv": [f"{q.query_id} 0 {q.doc} {q.relevance}" for q in judgments.qrels],
        "strata.tsv": [f"{k}\t{v}" for k, v in judgments.strata.items()],
    }
    for name, rows in lines.items():
        (root / name).write_text("".join(f"{row}\n" for row in rows), encoding="utf-8")


def stage(corpus: Corpus, root: Path, opts: Options) -> Judgments:
    """Write the documents and judgments of *corpus* under *root* and return the judgments."""
    staged = root / "staged"
    written: set[str] = set()

    def write(name: str, data: bytes) -> None:
        parts = PurePosixPath(name).parts
        if not name or SPACE.search(name) or ".." in parts or name.startswith("/"):
            raise ValueError(f"not a usable document name: {name!r}")
        if name in written:
            raise ValueError(f"document name appears twice: {name!r}")
        path = staged / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        written.add(name)

    root.mkdir(parents=True, exist_ok=True)
    judgments = consistent(LOADERS[corpus](Context(opts, root / "cache", write)), written)
    write_judgments(root, judgments)
    print(
        f"{corpus}: {len(written)} files, {len(judgments.queries)} queries, "
        f"{len(judgments.qrels)} qrels in {root}"
    )
    print(
        f"Copy the contents of {staged}/ into the documents folder of the knowledge base, "
        "then run `lilbee sync`. Do not `lilbee add` the staged folder: it prefixes every "
        "source with the folder name and no qrels document matches."
    )
    return judgments


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=Corpus, choices=list(Corpus))
    parser.add_argument("root", type=Path, help="Folder that receives staged/ and the query files")
    defaults = Options()
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--max-papers", type=int, default=defaults.max_papers)
    parser.add_argument("--max-pages", type=int, default=defaults.max_pages)
    parser.add_argument("--dev-queries", type=int, default=defaults.dev_queries)
    parser.add_argument("--distractors", type=int, default=defaults.distractors)
    parser.add_argument("--v3-subset", default=defaults.v3_subset)
    args = parser.parse_args(argv)
    opts = Options(
        seed=args.seed,
        max_papers=args.max_papers,
        max_pages=args.max_pages,
        dev_queries=args.dev_queries,
        distractors=args.distractors,
        v3_subset=args.v3_subset,
    )
    stage(args.corpus, args.root, opts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
