# Stage a corpus and run a benchmark

This page tells a contributor how to check a retrieval or ingest change against
the MS MARCO passage corpus. Follow the steps in order.

The benchmark reports are [Retrieval benchmark: MS MARCO
Passage](retrieval-msmarco.md) and [Multi-GPU ingest](multi-gpu-ingest.md). This
page gives the steps that produced them. The profile results are in [Profile
validation](profile-validation.md).

## What the repository provides

The repository has two scripts: `tools/msmarco_stage.py` builds the corpus, and
`tools/msmarco_run.py` sends the queries and writes the run files. Both use
[ir_datasets](https://ir-datasets.com/) for the collection, the queries and the
judgments, and `uv run` installs it for you. The query time and the query host
memory are not recorded. They are tracked in
[#1601](https://github.com/tobocop2/lilbee/issues/1601).

## Step 1: Choose the host

Choose the host from the run that you want to repeat. These are the runs on
record.

| Run | Corpus | Embedder | Host | Time on record |
|---|---|---|---|---|
| Behaviour check of a multi-GPU ingest | 20,000 passages | Qwen3-Embedding-0.6B, Q8_0, 1,024 dimensions | 2 GPUs of 24 GB each, 96 cores | 121 s for the first sync, 8 s for a second sync with no change |
| Throughput check of a multi-GPU ingest | 250,000 passages | Qwen3-Embedding-8B, Q8_0, 4,096 dimensions | 8 GPUs of 80 GB each, 224 cores | 639 s to 647 s per sync |
| Full ingest | 8,841,823 passages | Qwen3-Embedding-8B, Q8_0, 4,096 dimensions | 8 GPUs of 80 GB each, 160 vCPU, 1.5 TB RAM | 7 h 17 m for the sync, 7 h 27 m with the setup. `rows.csv` gives 6 h 10 m to embed, 48 min to merge and 17 min to the end. The merge is from before the merge change. See [Multi-GPU ingest](multi-gpu-ingest.md#what-the-full-88m-ingest-needs) |
| Retrieval quality | 8,841,823 passages, 6,980 queries | Qwen3-Embedding-8B, Q8_0, 4,096 dimensions | 1 GPU of 80 GB | About 2.5 s for a query. The record pairs it with the ANN scan at probe fraction 0.05, about 350 ms. The scan takes about 660 ms at 0.15. No timing record is committed. The RAM of the machine that ran the queries is not recorded. See [Retrieval benchmark](retrieval-msmarco.md#size-and-query-time) |

Use the smallest host that answers your question. A change to the ingest path
needs the 20,000-passage run first. A change to ranking needs a corpus large
enough to build the vector index.

To size a host for the full 8.8M corpus, use the figures of the full ingest run
(2026-07-31, 8x H100 SXM):

| Need | Figure on record |
|---|---|
| RAM | `MemAvailable` fell by about 318 GiB at its lowest, while embedding, on a pod with 1.5 TB. The peak per worker is not recorded. |
| Disk for the index | 146 GiB. |
| Disk for the shard stores | The `du` note says 147 GiB more, before the merge change. The dataset card has 147 GB (137 GiB) on the merge row. See [Disk](multi-gpu-ingest.md#disk). The current design writes one index. |
| Ingest time | 7 h 17 m for the sync and 7 h 27 m with the setup. The merge took 48 min by `rows.csv` and 59 min by the card, both from before the merge change. |

No run has measured the current design at this size. Measure the host memory and
the disk space on your first run, and add them to the report.

A corpus below `ann_index_threshold` chunks (50,000 by default) uses an exact
scan, with no approximate index. A ranking change measured on 20,000 passages
does not test the approximate index. See the
[search internals](../internals/search.md).

## Step 2: Install lilbee

Install lilbee with the steps in [Installing lilbee](../install.md). On an
NVIDIA host, use the CUDA build. Then check that the engine sees every card:

```bash
nvidia-smi
lilbee --version
```

## Step 3: Stage the corpus

Stage the MS MARCO passage collection, `msmarco-passage`, with the script:

```bash
uv run tools/msmarco_stage.py <target-folder>
```

The script writes each passage to its own file, with the passage id as the file
name and the `.txt` extension. It puts the files in buckets of 1,000. The bucket
name is the passage id divided by 1,000 (whole number), padded to five digits.
Passage 6949140 goes to `06949/6949140.txt`. The script prints the file count.

The file name matters. A run file names each result by its passage id, and the
scorers join on that id. If the names do not match the judgments, every metric
is zero.

Make the knowledge base, then copy the buckets into it:

```bash
mkdir msmarco-bench
cd msmarco-bench
lilbee init
```

`lilbee init` creates `.lilbee/documents/` and `.lilbee/data/`. Copy the buckets
into `.lilbee/documents/`.

The query script reads the `msmarco-passage/dev/small` queries and judgments
(6,980 queries and 7,437 judgments) from ir_datasets in step 6. Keep any copy
outside the `documents/` folder.

## Step 4: Select the models

Pull the models and give each one its role. The reports used these models:

| Role | Model in the report |
|---|---|
| Embedder, 20,000-passage ingest run | `Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf`, 1,024 dimensions |
| Embedder, 250,000-passage ingest run and retrieval run | Qwen3-Embedding-8B, Q8_0, 4,096 dimensions |
| Reranker, retrieval run | bge-reranker-v2-m3, Q8_0 |

Run these commands, with the reference for each model:

```bash
lilbee model pull <embedder-ref>
lilbee model use embed <embedder-ref>
lilbee model pull <reranker-ref>
lilbee model use rerank <reranker-ref>
```

For an ingest check, skip the reranker.

## Step 5: Ingest the corpus

Run the sync in the knowledge base folder. Set no other variable. When the corpus is
large enough, the sync starts one worker for each GPU.

```bash
lilbee sync
```

To repeat a run with a fixed worker count, use `--processes`:

```bash
lilbee sync --processes 8
```

Sample the GPUs during the run, every two seconds:

```bash
nvidia-smi --query-gpu=index,utilization.gpu --format=csv -l 2
```

Divide the number of passages by the wall-clock time of the sync. The result is
the throughput in documents each second.

For the retrieval run, build the search indexes after the sync. The command
builds the vector index and the full-text index:

```bash
lilbee index
```

## Step 6: Run the queries

Send each query to lilbee and keep the top 100 results. Two arms are in the
report.

| Arm | Query form | What it measures |
|---|---|---|
| Dense only | `vec: <query text>` | The embedder with the vector index |
| Full pipeline | `<query text>` | Dense search, full-text fusion, and the reranker |

For one query, the command is:

```bash
lilbee --json search "vec: <query text>" --top-k 100
```

The JSON output has a `results` list. Each result has a `source` field. The
bucket folder and the extension of `source` give the passage id.

Run the script in the knowledge base folder:

```bash
uv run tools/msmarco_run.py <out-dir>
```

For each query and each arm, the script calls the command above. It writes the
TREC run file lines (query id, `Q0`, passage id, rank, score, run name) to
`run.vec.trec.gz` and `run.rerank.trec.gz`. A passage that returns more than one
chunk keeps its first row only. The rows stay in the order that `lilbee search`
returns them, and the score column is 1 divided by the rank, so a scorer that
sorts by score sees the order of the product. Add `--limit <n>` to use the first
`n` queries. Add `--score` to print MRR@10 of each run, computed by ir_measures.
The repository tests check the MRR@10 call only where ir_measures is installed.

The `--top-k` option stops at 100. A larger value gives 100 results.

## Step 7: Score the run

Score the run file with the official tools.

```bash
gunzip -k run.rerank.trec.gz
awk '{print $1"\t"$3"\t"$4}' run.rerank.trec > run.rerank.msmarco
python ms_marco_eval.py qrels.dev.small.tsv run.rerank.msmarco
trec_eval -c -M 10 -m recip_rank -m ndcg_cut.10 -m recall.100 dev.qrels run.rerank.trec
```

The two scorers must agree on MRR@10. If they disagree, the run file has a
fault. The published run file gives MRR@10 0.3650 on both scorers.

Check your scorer setup against a published file first. The files
`retrieval-msmarco/run.rerank.trec.gz` and `retrieval-msmarco/run.vec.trec.gz`
are in this repository. Score them with the commands above before you trust
your scorer setup.

## Step 8: Read the result

| Result | How to read it |
|---|---|
| MRR@10 | How high the correct passage ranks. Compare it with 0.365 for the full pipeline and 0.347 for the dense arm. |
| nDCG@10 | The quality of the top 10. The reports give 0.437 and 0.398. |
| Recall@100 | The share of correct passages in the top 100. The reports give 0.90 and 0.67. |
| Throughput | Passages divided by seconds. The reports give 165 docs/s on 2 GPUs with the 0.6B embedder, and 387 docs/s on 8 GPUs with the 8B embedder. Compare a run only with a report that used the same embedder. |
| GPU utilisation | The cards must be close to each other. One card at 95% and the others at 0% is a fault, even if the index is correct. |

Run a second sync with no change. It must finish in seconds and leave the chunk
count the same. A second sync that re-embeds is a fault.

Write down the model, the host, the corpus, the number of runs and the limits,
as the existing reports do. Run an ingest check at least twice: two runs of the
same setup differ by about 1%.
